"""
把一份文本（文件 / 粘贴文本）整理成预训练用的 parquet 数据集。

输出目录：<base_dir>/datasets/<name>/
  shard_00000.parquet  -> train（除最后一份外的 parquet 都算 train）
  shard_00001.parquet  -> val（按文件名排序的最后一份）
  input.txt            -> 原始文本（utf-8）
  meta.json            -> 统计信息

用法：
  python -u -m scripts.prepare_dataset --name <数据集名> --file <文本文件>
  python -u -m scripts.prepare_dataset --name <数据集名> --text-file <utf-8 文本文件>
"""
import argparse
try:  # 引擎端参数默认值总表（唯一来源，见 scripts/config.py；界面跑时以 src/params.rs 为准）
    from scripts.config import PREPARE_DATASET as CFG
except ImportError:  # 兼容 python scripts/xxx.py 直接运行
    from config import PREPARE_DATASET as CFG
import datetime
import json
import os
import re

import pyarrow as pa
import pyarrow.parquet as pq

from rustchat.dataset import datasets_root


def decode_text(raw: bytes):
    """优先 UTF-8，失败再试 GBK / Big5（中文 Windows 的 txt 经常是 GBK）"""
    for enc in ("utf-8", "gbk", "big5"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if text.startswith("\ufeff"):
            text = text[1:]
        return text, enc
    raise ValueError("无法识别编码（试过 UTF-8 / GBK / Big5），请先把它存成 UTF-8 再导入")


def garbled_reason(text: str):
    """粗略乱码检测，阈值与 rustGPT 保持一致"""
    n = max(len(text), 1)
    bad = 0
    latin = 0
    cjk = 0
    for ch in text:
        c = ord(ch)
        if ch == "\ufffd" or (c < 32 and c not in (9, 10, 13)):
            bad += 1
        elif 0x80 <= c <= 0xFF:
            latin += 1
        elif 0x4E00 <= c <= 0x9FFF:
            cjk += 1
    if bad * 100 // n > 2:
        return "里面有很多不可见控制字符，多半是把二进制文件当文本读进来了"
    if cjk == 0 and latin * 100 // n > 30:
        return "高位字符占比异常（像是 GBK 被当成 Latin-1 读），先确认文件编码"
    return None


def split_documents(text: str):
    """按空行分段；只有一段时从中间切成两段，保证 train / val 都有数据"""
    docs = [d.strip() for d in re.split(r"\n\s*\n", text.strip()) if d.strip()]
    if len(docs) >= 2:
        return docs
    body = text.strip()
    mid = len(body) // 2
    left = body[:mid].strip()
    right = body[mid:].strip()
    docs = [d for d in (left, right) if d]
    if len(docs) < 2:
        docs = [body]
    return docs


def main():
    parser = argparse.ArgumentParser(description="Prepare a custom pretraining dataset (parquet)")
    parser.add_argument("--name", type=str, required=True, help="数据集目录名")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=str, default=CFG["file"], help="文本文件路径（UTF-8 / GBK / Big5）")
    src.add_argument("--text-file", type=str, default=CFG["text_file"], help="已按 UTF-8 保存的文本文件（粘贴文本用）")
    args = parser.parse_args()

    name = args.name.strip()
    if not name or any(sep in name for sep in ("\\", "/")) or name in (".", ".."):
        raise SystemExit(f"非法数据集名：{args.name!r}")

    source_path = args.file or args.text_file
    with open(source_path, "rb") as f:
        raw = f.read()
    if not raw:
        raise SystemExit(f"文件是空的：{source_path}")

    try:
        text, encoding = decode_text(raw)
    except ValueError as e:
        raise SystemExit(str(e))

    why = garbled_reason(text)
    if why:
        raise SystemExit(f"内容看起来是乱码：{why}。请换一份文本再导入")

    body = text.strip()
    if len(body) < 100:
        raise SystemExit(f"文本太短（{len(body)} 字符，至少 100 字符），无法用于训练")

    docs = split_documents(text)
    if len(docs) >= 2:
        n_val = max(1, int(len(docs) * 0.1))
        n_val = min(n_val, len(docs) - 1)
    else:
        n_val = 1
    train_docs = docs[:-n_val] if len(docs) > n_val else docs
    val_docs = docs[-n_val:] if len(docs) > n_val else docs
    if not train_docs:
        train_docs = docs

    out_dir = os.path.join(datasets_root(), name)
    os.makedirs(out_dir, exist_ok=True)
    # 同名重建：先清掉旧的 parquet 分片（词表目录由 tok_train 负责，不在这里动）
    for f in os.listdir(out_dir):
        if f.endswith(".parquet") or f.endswith(".parquet.tmp"):
            os.remove(os.path.join(out_dir, f))

    train_path = os.path.join(out_dir, "shard_00000.parquet")
    val_path = os.path.join(out_dir, "shard_00001.parquet")
    pq.write_table(pa.table({"text": train_docs}), train_path)
    pq.write_table(pa.table({"text": val_docs}), val_path)
    with open(os.path.join(out_dir, "input.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

    meta = {
        "name": name,
        "source": os.path.basename(source_path),
        "kind": "paste" if args.text_file else "file",
        "encoding": encoding,
        "chars": len(text),
        "documents": len(docs),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"数据集: {name}")
    print(f"源文件: {source_path}（编码 {encoding}）")
    print(f"字符数: {len(text):,}")
    print(f"文档数: {len(docs):,}（train {len(train_docs):,} / val {len(val_docs):,}）")
    print(f"输出: {out_dir}\\{{shard_00000.parquet, shard_00001.parquet, input.txt, meta.json}}")
    print("✅ 数据集准备完成")


if __name__ == "__main__":
    main()
