# RustChat —— 训练与对话桌面控制台

RustChat 是一个独立的桌面应用（Rust + egui / eframe），自带完整的 Python 训练引擎（`rustchat` 包 + `scripts` + `tasks`）：在同一个窗口里完成 **数据下载 / 分词器 / 预训练 / 评估 / SFT / RL / 对话评测 / 推理基准**，并提供 **常驻的多轮对话面板**（模型只加载一次）。

界面分三栏：

- **左栏（固定宽度）**：顶部固定 8 个阶段标签页 + 一行环境摘要（点「环境…」打开配置窗）+ 各阶段表单；「连接与环境」配置只在独立窗口里摆一份，不再每个 tab 重复
- **中栏**：loss 曲线 + 实时运行日志（支持停止任务、清空日志、斑马纹与分级着色）
- **右栏（可拖宽）**：多轮对话面板（模型选择与删除、步数选择、temperature / top_k / max_tokens、流式输出、Stop / 清空）

## 快速开始

```powershell
cd E:\develop\server\python\rustChat
cargo run --release
```

构建产物：`target\release\rustchat.exe`（直接双击运行即可，路径会从 exe 向上查找 `Cargo.toml` 定位项目根目录）。

- 默认工程目录 = 项目根目录（自带 `rustchat/` Python 包、`scripts/`、`tasks/`、`pyproject.toml`），可在顶栏「环境」窗里点「浏览…」修改。
- 默认缓存目录 = `%USERPROFILE%\.cache\rustChat`（客户端可用 `RUSTCHAT_BASE_DIR` 覆盖；子进程同样通过 `RUSTCHAT_BASE_DIR` 接收该目录）。新缓存是空的，需要按顺序下载数据 / 训练词表 / 训练模型。
- Python 解析顺序：手填路径 > `<工程>\.venv\Scripts\python.exe`（非 Windows 为 `.venv/bin/python`）> `python`。
- 首次使用可在「环境」窗里点「安装依赖（uv sync）」创建项目自带的 `.venv`。
- 命令行：`rustchat.exe help` 打印简要说明。

## 使用顺序

界面里从左到右的标签页顺序即推荐顺序（每个页底部的主按钮 = 用当前参数把该阶段跑一遍；再点一次 = 重跑，预训练可用 `resume-from-step` 断点续训）：

| 阶段 | 标签页 | 入口 | 说明 |
| --- | --- | --- | --- |
| 安装依赖 | 环境窗 | `uv sync` | 可勾 `--extra cpu/gpu` 与 `--group dev`，生成项目内 `.venv` |
| 准备数据 | 数据 | 导入文件/文本 或 `python -m rustchat.dataset -n N -w W` | 导入生成 `datasets\<名字>`；都不填则下载官方 ClimbMix（客户端默认 8 片，脚本默认 -1 = 全量 6542 片） |
| 训练分词器 | 词表 | `scripts.tok_train` / `scripts.tok_eval` | 输出 `<base>/tokenizer` |
| 预训练 | 预训练 | `scripts.base_train` | 输出 `<base>/base_checkpoints/<model_tag 或 d{depth}>` |
| 基础评估 | 评估 | `scripts.base_eval` | core / bpb / sample 三种模式可分别勾选 |
| SFT | SFT | `scripts.chat_sft` | 读 base checkpoint，输出 `<base>/chatsft_checkpoints/...` |
| RL（GRPO） | RL | `scripts.chat_rl` | 读 sft checkpoint，输出 `<base>/chatrl_checkpoints/...` |
| 对话评测 | 评测 | `scripts.chat_eval` | ARC-Easy / ARC-Challenge / MMLU / GSM8K / HumanEval |
| 推理基准 | 基准 | `scripts.infer_bench` | **只支持 CUDA GPU**（脚本内 `assert device_type == "cuda"`） |
| 聊天 | 右栏 | `bridge/rustchat_bridge.py` | 加载 base / sft / rl 任意 checkpoint 做多轮对话 |

顶栏按钮：「停止」结束当前子进程；「刷新」重新扫描环境与 checkpoint；「环境」打开连接与环境配置窗（目录、Python、依赖、设备）；「参数说明」弹窗列出所有参数的中文解释与默认值；「重置参数」恢复各阶段默认值（不动环境项与当前对话模型）。

## 数据与目录（一次看懂）

所有产物都在**缓存根目录**下（默认 `%USERPROFILE%\.cache\rustChat`，「环境」窗可改），只分两类：**数据**与**输出**；同一类里有多个产物时就是该目录下的子目录。「环境」窗里每个目录都有「打开」按钮，数据页也有「打开数据目录 / 打开词表目录」。

| 类别 | 目录 | 内容 |
| --- | --- | --- |
| 数据 | `base_data_climbmix\` | 官方 ClimbMix 分片（排序最后一片当验证集） |
| 数据 | `datasets\<数据集名>\` | 自定义导入：`shard_00000.parquet`(train) + `shard_00001.parquet`(val) + `input.txt` + `meta.json` |
| 数据 | `tokenizer\` 与 `tokenizer\<数据集名>\` | 词表（`tokenizer.pkl` + `token_bytes.pt`），按数据集分开存 |
| 输出 | `base_checkpoints\<tag>\<step>\` | 预训练 checkpoint（tag 默认 `d{depth}`） |
| 输出 | `chatsft_checkpoints\<tag>\`、`chatrl_checkpoints\<tag>\` | SFT / RL checkpoint |
| 输出 | `base_eval\`、`task_data\` 等 | 评估 CSV、评测任务缓存 |

### 数据链路：导入 → 训练 → 直接用

1. **数据**：数据页选文件 / 粘贴文本 → 点「导入数据集」生成 `datasets\<名字>`；两者都不填时主按钮变成「下载官方数据（ClimbMix）」。下拉框切换当前数据集，行尾 `×` 删除（连对应词表一起删）。
2. **词表**：词表页 `tok_train` 只读当前选中的数据集，官方写 `tokenizer\`，自定义写 `tokenizer\<名字>\`。
3. **预训练**：`base_train` 用当前数据集分片 + 对应词表训练，checkpoint 的 meta 里记下 `dataset` 名字。
4. **SFT / RL / 评估 / 对话**：都从 checkpoint meta 读 `dataset`，自动对齐同一份数据与词表，不需要再手动选。

**多份文本 = 多个独立数据集：不会合并，也不会每份文本各训一个模型。** 训练永远只针对下拉框里当前选中的那一个数据集；想把几份文本一起训，先把它们合并成一个文件（或一段文本）再导入；想对比效果，就导入成多个数据集分别训。

训练完成后不用拷任何文件：右栏选 source（base / sft / rl）+ tag + step，点「加载模型」就能直接对话。

## 架构

```
rustChat/
├─ src/                      Rust 桌面端
│  ├─ main.rs      入口：help 或 gui::run()
│  ├─ env.rs       环境探测（工程目录 / venv / uv / 数据分片 / 分词器 / checkpoint 扫描 / 删除）
│  ├─ params.rs    全部参数结构与默认值（唯一默认值来源 Params::default）
│  ├─ jobs.rs      子进程构建与运行：Stage → 命令行 args，环境变量，流式读 stdout/stderr，进度解析，取消
│  ├─ bridge.rs    常驻对话桥进程 ChatProc：发送 chat/clear/quit，读取 JSON lines 事件
│  ├─ theme.rs     紫罗兰配色、样式、卡片/行控件/曲线绘制/日志行/下拉菜单
│  ├─ forms.rs     环境配置窗内容 + 8 个标签页的表单
│  ├─ gui.rs       主界面状态、事件循环、三栏布局、删除确认窗、环境窗、参数说明窗、聊天面板
│  └─ help.rs      「参数说明」窗的数据（全部参数中文说明）
├─ rustchat/                自带 Python 包（模型 / 优化器 / 分词器 / 引擎 / 评估 / 数据加载）
├─ scripts/                 训练与评测脚本（base_train / base_eval / chat_sft / chat_rl / chat_eval / infer_bench / tok_train / tok_eval）
├─ tasks/                   评测任务实现（ARC / MMLU / GSM8K / HumanEval / SmolTalk）
├─ bridge/
│  └─ rustchat_bridge.py    常驻 Python 对话桥
├─ pyproject.toml / uv.lock  Python 项目与依赖锁定
├─ README.md
└─ Cargo.toml
```

### 训练 / 评测子进程

- 每个阶段启动时由 `jobs::build_spec` 生成命令行（`python -u -m script ...`），工作目录 = 工程目录，环境变量统一带：
  - `RUSTCHAT_BASE_DIR`（缓存根目录）
  - `PYTHONIOENCODING=utf-8`、`PYTHONUTF8=1`、`PYTHONDONTWRITEBYTECODE=1`（不往源码目录写 `__pycache__`）
  - `TORCH_COMPILE_DISABLE=1`（界面勾选「禁用 torch.compile」时；Windows 无 MSVC `cl.exe` 必须开启）
- stdout / stderr 逐行读回到界面日志；stdout 中匹配 `step 00010/00100 (10.00%) | loss: ...` 等进度行驱动进度药丸与 loss 曲线。
- 「停止」通过共享 `AtomicBool` 杀子进程并回收退出码。
- Windows 上子进程用 `CREATE_NO_WINDOW` 隐藏控制台窗口。

### 对话桥协议（JSON lines）

`bridge/rustchat_bridge.py` 启动时加载 checkpoint（`load_model`）与 `Engine`，并在 stdout 发一行 JSON；之后 stdin 每条一行 JSON 命令，stdout 每个事件一行 JSON（模型加载日志改道 stderr）：

```
-> {"cmd": "chat", "prompt": "...", "max_tokens": 256, "temperature": 0.6, "top_k": 50}
<- {"type": "status", "msg": "..."}
<- {"type": "token", "text": "..."}
<- {"type": "done", "tokens": 12, "truncated": false}
<- {"type": "error", "msg": "..."}
-> {"cmd": "clear"}
-> {"cmd": "quit"}
```

对话上下文遵循 `scripts/chat_cli.py` 的拼法：`[bos] + <|user_start|> prompt <|user_end|> <|assistant_start|>` → 逐 token 生成（遇到 `<|assistant_end|>` 结束）→ 把生成的 token 回写上下文。`clear` 重置为 `[bos]`。生成出错时桥会重置上下文并回 `done{tokens:0}`。切换模型 / 清空对话 / 关窗口都会结束旧桥进程（关窗口空闲时发 `quit`，生成中直接 kill）。

## 参数与脚本默认的差异

界面里「参数说明」窗会列出每个参数的默认值和中文解释，并标注下列与脚本默认不同的地方（客户端默认按 CPU 小模型快速体验设置）：

| 参数 | 客户端默认 | 脚本默认 | 原因 |
| --- | --- | --- | --- |
| 数据 `num-files` | `8` | `-1`（全量 6542 片） | 省磁盘、快速体验 |
| 预训练 `depth` | `4` | `20` | CPU / 小显存可跑 |
| 预训练 `max-seq-len` | `512` | `2048` | 同上 |
| 预训练 `window-pattern` | `"L"` | `"SSSL"` | 无 FA3 时脚本建议 `L` |
| 预训练 `num-iterations` | `100` | `-1`（按预算自动） | 固定小步数快速出 checkpoint |
| 预训练 `device-batch-size` | `1` | `32` | CPU / 小显存 |
| 预训练 `total-batch-size` | `512` | `-1`（自动） | 必须是 `device-batch-size × max-seq-len` 的整数倍 |
| 预训练 `eval-tokens` | `512` | `41943040` | 快速验证 |
| 预训练 `core-metric-every` / `sample-every` | `-1`（关） | `2000` | 周期评估很耗时；注意最后一步总会评估 |
| 基础评估 `split-tokens` | `8192` | `20971520` | 快速验证 |
| SFT `num-iterations` | `20` | `-1`（完整 epoch） | 按 micro-batch 计数；快速体验 |
| SFT `eval-tokens` | `16384` | `20971520` | 快速验证 |
| SFT `chatcore-every` | `-1`（关） | `200` | 省时间；最后一步仍会触发 |
| RL `device-batch-size` / `examples-per-step` / `num-samples` | `2` / `2` / `4` | `8` / `16` / `16` | CPU 快速体验（`num-samples` 需是 `device-batch-size` 的整数倍） |
| RL `max-new-tokens` / `eval-examples` | `64` / `8` | `256` / `400` | 同上 |
| 对话评测 `max-new-tokens` / `batch-size` / `max-problems` | `64` / `2` / `20` | `512` / `8` / 全部 | 同上 |
| 基准 `prompt-tokens` / `decode-tokens` / `batch-sizes` | `512` / `32` / `"1"` | `2048` / `256` / `"1,8,32,128"` | 同上；且仅 CUDA 可用 |

其它容易踩的坑（界面里的 note 与参数说明也有写）：

- `base_train` 的步数优先级：`num-iterations > 0` 最高；否则看 `target-flops > 0`；再否则看 `target-param-data-ratio > 0`。
- `base_train` 的 `total-batch-size` 必须是 `device-batch-size × max-seq-len` 的整数倍（否则脚本 assert）。
- `base_train` 的 `--eval-every > 0` 才启用周期验证（最后一步总会评估）；`--core-metric-every > 0` 且最后一步或步数整除才触发；`--sample-every > 0` 同理；`--save-every -1` 时最后一步仍会保存。
- `chat_sft` 的 `--num-iterations` 按 micro-batch（数据取批）计数；`max-seq-len` / `device-batch-size` / `total-batch-size` / `embedding-lr` / `unembedding-lr` / `matrix-lr` 填 `0` 表示继承 base checkpoint（对应脚本里的 `None`）。
- `chat_rl` 的 `num-samples` 必须是 `device-batch-size` 的整数倍（`num_sampling_steps = num_samples // device_batch_size`）。
- `infer_bench` 没有 `--device-type` 参数，脚本内 `assert device_type == "cuda"`：界面在非 CUDA 机器上会显示警告，运行会直接失败。
- 训练时 `--run=dummy` 表示不启用 wandb；填别的名字需要已登录 wandb。
- 玩具模型（几十/几百步、小数据）对话回复为空或一步就停是**正常现象**：它还没学会对话格式，采样一上来就碰到 `<|assistant_end|>` / `<|bos|>` 这类停止符（界面已不再回显特殊符号，空回复会给出提示）。想看到像样回复：加大预训练 / SFT 步数与数据量，或先把 temperature 调到 0 贪心看看。
- Windows 上 `python` 容易被微软商店占位，请使用项目自带 `.venv\Scripts\python.exe` 或在界面里手填自定义 Python 路径。
- 各脚本参数**实际以 `scripts/` 内代码为准**。

## 测试与验证

项目带两类测试（`egui_kittest` 只作为 dev-dependency，不影响正常构建）：

```powershell
# 1) headless 渲染各界面状态到 PNG，人工确认布局
$env:SHOT_DIR="E:\develop\.qtmp"; cargo test --release snapshot -- --nocapture

# 2) 真实跑训练脚本的 E2E（需要本机已有 .venv 与 sft/d4 等 checkpoint）
$env:RUSTCHAT_E2E="1"; cargo test --release e2e_ -- --nocapture --test-threads=1
```

- `snapshot_main_ui`：用 egui_kittest + wgpu 离屏渲染 数据 / 预训练 / SFT / RL / 基准 / 环境窗 / 对话气泡 / 删除确认（模型与数据集）/ 参数说明 等页面并保存 PNG（未设置 `SHOT_DIR` 时自动跳过）。
- `e2e_stage_tok_eval`：通过 `App::start_stage` 真跑 `scripts.tok_eval`，验证 `jobs::run` 子进程、流式日志与退出码。
- `e2e_chat_bridge`：通过 `App::start_chat_load/send_chat` 真跑常驻对话桥（加载 sft/d4 → 流式 token → done）。
- 未设置 `RUSTCHAT_E2E=1` 时两个 E2E 用例自动跳过，可直接 `cargo test --release`。

## 卸载 / 清理

- 删除模型：在右栏对话面板的模型下拉列表里点行尾 `×`，确认后删除对应 `base_checkpoints` / `chatsft_checkpoints` / `chatrl_checkpoints` 下的 tag 目录（若该模型正被对话面板加载，会先停掉桥进程再删）。
- 缓存目录（数据分片、分词器、eval_bundle、task_data、各阶段 checkpoint）都在 `%USERPROFILE%\.cache\rustChat`（或 `RUSTCHAT_BASE_DIR`）下，可手动整体删除重来。
