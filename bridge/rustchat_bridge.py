"""
rustchat_bridge.py —— RustChat 的常驻对话桥进程

rustchat 本身只提供一次性入口 scripts/chat_cli.py（每次启动都要重新加载模型）。
RustChat 为了让多轮聊天模型只加载一次，用这个脚本常驻：
- 启动：加载 checkpoint + 分词器 + Engine，然后在 stdout 发一行 JSON 就绪消息；
- 之后 stdin 每来一行 JSON 命令（chat / clear / quit），就生成回复并逐 token
  在 stdout 发 JSON 事件；模型加载日志、rustchat 的 print0/logging 全部改道 stderr，
  所以 stdout 只走协议（一行一个 JSON）。

协议（全部 UTF-8 JSON lines）：
  -> {"cmd": "chat", "prompt": "...", "max_tokens": 256, "temperature": 0.6, "top_k": 50}
  <- {"type": "status", "msg": "..."}
  <- {"type": "token", "text": "..."}
  <- {"type": "done", "tokens": 12}
  <- {"type": "error", "msg": "..."}
  -> {"cmd": "clear"}
  -> {"cmd": "quit"}
"""

import argparse
import json
import math
import os
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description="RustChat bridge")
    parser.add_argument("--project", type=str, required=True, help="rustChat project directory")
    parser.add_argument("--source", type=str, default="sft", help="base|sft|rl")
    parser.add_argument("--model-tag", type=str, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    # 协议通道单独留出：之后所有 Python 打印都改道 stderr，stdout 只发 JSON
    proto_out = sys.stdout
    proto_in = sys.stdin
    sys.stdout = sys.stderr

    def _clean(o):
        # json.dumps 默认会把 inf/nan 写成非标准的 Infinity/NaN（如 val_bpb=Infinity），
        # Rust 端 serde_json 严格解析会失败、事件丢失；统一清洗成 null
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        return o

    def emit(obj):
        proto_out.write(json.dumps(_clean(obj), ensure_ascii=False) + "\n")
        proto_out.flush()

    def fail(msg):
        emit({"type": "error", "msg": str(msg)})
        return 1

    try:
        sys.path.insert(0, os.path.abspath(args.project))
        os.chdir(args.project)

        from rustchat.common import compute_init, autodetect_device_type, get_base_dir
        from rustchat.checkpoint_manager import load_model, find_largest_model, find_last_step
        from rustchat.engine import Engine

        device_type = autodetect_device_type() if not args.device_type else args.device_type
        emit({"type": "status", "msg": f"初始化设备：{device_type}"})
        _ddp, _rank, _local_rank, _world, device = compute_init(device_type)

        ckpt_sub = {
            "base": "base_checkpoints",
            "sft": "chatsft_checkpoints",
            "rl": "chatrl_checkpoints",
        }[args.source]
        ckpt_root = os.path.join(get_base_dir(), ckpt_sub)
        tag = args.model_tag or find_largest_model(ckpt_root)
        step = args.step if (args.step is not None and args.step > 0) else find_last_step(os.path.join(ckpt_root, tag))
        emit({"type": "status", "msg": f"加载模型 {args.source}/{tag} step {step} …"})

        model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=tag, step=step)
        engine = Engine(model, tokenizer)

        bos = tokenizer.get_bos_token_id()
        user_start = tokenizer.encode_special("<|user_start|>")
        user_end = tokenizer.encode_special("<|user_end|>")
        assistant_start = tokenizer.encode_special("<|assistant_start|>")
        assistant_end = tokenizer.encode_special("<|assistant_end|>")
        # 所有特殊符号 id：采样到它们都不回显给界面（玩具模型很容易一上来就采样到 bos / assistant_end）
        special_ids = set(tokenizer.encode_special(s) for s in tokenizer.get_special_tokens())

        model_config = meta.get("model_config", {}) or {}
        emit({
            "type": "ready",
            "source": args.source,
            "tag": tag,
            "step": int(meta.get("step", step)),
            "device": str(device),
            "n_layer": model_config.get("n_layer"),
            "n_embd": model_config.get("n_embd"),
            "vocab_size": model_config.get("vocab_size"),
            "val_bpb": meta.get("val_bpb"),
        })
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        return fail(f"加载模型失败：{e}")

    conversation_tokens = [bos]

    while True:
        line = proto_in.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except Exception as e:
            emit({"type": "error", "msg": f"坏命令：{e}"})
            continue

        name = cmd.get("cmd")
        if name == "quit":
            break
        if name == "clear":
            conversation_tokens = [bos]
            emit({"type": "status", "msg": "对话已清空"})
            continue
        if name != "chat":
            emit({"type": "error", "msg": f"未知命令：{name}"})
            continue

        prompt = (cmd.get("prompt") or "").strip()
        if not prompt:
            emit({"type": "error", "msg": "空输入"})
            continue
        max_tokens = int(cmd.get("max_tokens") or 256)
        temperature = float(cmd.get("temperature") if cmd.get("temperature") is not None else 0.6)
        top_k = int(cmd.get("top_k") or 50)

        # 与 scripts/chat_cli.py 相同的对话拼法：
        # [bos] + user_start + prompt + user_end + assistant_start → 生成 → assistant_end 回写上下文
        conversation_tokens.append(user_start)
        conversation_tokens.extend(tokenizer.encode(prompt))
        conversation_tokens.append(user_end)
        conversation_tokens.append(assistant_start)

        response_tokens = []
        ended = False
        try:
            for token_column, _token_masks in engine.generate(
                conversation_tokens,
                num_samples=1,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
            ):
                token = token_column[0]
                if token == assistant_end:
                    response_tokens.append(token)
                    ended = True
                    break
                if token == bos:
                    # engine 把采样到 bos 当作"说完了"：这里同样停掉，且不把 <|bos|> 当回复回显
                    break
                response_tokens.append(token)
                if token in special_ids:
                    continue  # 其它特殊符号只进上下文，不发给界面
                text = tokenizer.decode([token])
                if text:
                    emit({"type": "token", "text": text})
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            emit({"type": "error", "msg": f"生成失败：{e}"})
            # 这轮对话上下文已半残，清回干净状态
            conversation_tokens = [bos]
            emit({"type": "done", "tokens": 0})
            continue

        if not ended:
            response_tokens.append(assistant_end)
        conversation_tokens.extend(response_tokens)
        emit({"type": "done", "tokens": len(response_tokens), "truncated": not ended})

    return 0


if __name__ == "__main__":
    sys.exit(main())
