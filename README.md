# RustChat —— 训练与对话桌面控制台

RustChat 是桌面应用（Rust + egui / eframe），自带 Python 训练引擎（`rustchat` 包 + `scripts` + `tasks`）：在同一窗口里完成 **工作区配置 / 数据下载 / 分词器 / 预训练 / 评估 / SFT / RL / 对话评测 / 推理基准**，并提供 **常驻的多轮对话面板**（模型只加载一次）。

界面分三栏：

- **左栏（固定宽度）**：顶部 9 个标签页 + 各阶段表单。第一个标签页「工作区」集中配置根目录、训练文件 / 文本导入、Python 环境与状态（数据 / 词表 / 模型数量）；其余标签页只放各自的参数和「执行」按钮，环境设置统一在顶栏「环境」窗里。
- **中栏**：loss 曲线 + 实时运行日志（支持停止任务、清空日志、斑马纹与分级着色）。
- **右栏（可拖宽）**：多轮对话面板（模型选择与删除、步数选择、temperature / top_k / max_tokens、流式输出、Stop / 清空）。

## 快速开始

```sh
cd rustChat
cargo run --release
```

构建产物：`target/release/rustchat`（Linux/macOS）/ `target\release\rustchat.exe`（Windows，可直接双击，路径会从 exe 向上查找 `Cargo.toml` 定位项目根目录）。

- 默认工程目录 = 项目根目录（自带 `rustchat/` Python 包、`scripts/`、`tasks/`、`pyproject.toml`），可在顶栏「环境」窗里点「浏览…」修改。
- **工作区根目录**（数据与模型的存放处）默认 = `~/.cache/rustChat`（Windows `%USERPROFILE%\.cache\rustChat`，可用 `RUSTCHAT_BASE_DIR` 覆盖），在「工作区」标签页里选目录点「应用」即可切换，6 个子目录会自动创建。
- Python 解析顺序：手填路径 > `<工程>/.venv` 里的 python（Windows `Scripts\python.exe`，其它平台 `bin/python`）> 系统 `python`（macOS/Linux 为 `python3`）。
- 首次使用：切到「工作区」页，点「安装依赖（uv sync）」创建项目自带的 `.venv` 并装齐依赖，然后按「导入数据 → 词表 → 预训练 → …」顺序走。
- **HuggingFace 下载太慢或被墙**（SFT 的 SmolTalk、ClimbMix 数据、MMLU/GSM8K 评测集都从 huggingface.co 下载）：用镜像启动应用，子进程会继承该环境变量：

  ```sh
  HF_ENDPOINT=https://hf-mirror.com cargo run --release
  ```

  下载中途断线会自动重试并从断点续传（保留 `.part` 文件）。
- 命令行：`rustchat help` 打印简要说明。

### Intel Mac（x86_64）说明

`pyproject.toml` 已带平台条件：Intel Mac 自动锁定 `torch 2.2.2` + `numpy<2`，其它平台为 `torch 2.9.1`。`uv sync --extra cpu` 在 Intel Mac 上可直接成功。无 CUDA / 无 MPS 时自动用 CPU 训练，`infer_bench` 仍需 CUDA。

## 使用顺序

标签页从左到右即推荐顺序（每个页底部的主按钮 = 用当前参数把该阶段跑一遍；再点一次 = 重跑，预训练可用 `resume-from-step` 断点续训）：

| 标签页 | 入口 | 说明 |
| --- | --- | --- |
| **工作区**（配置） | 目录 / 导入 / 安装依赖 | 选根目录（自动建 6 个子目录）；选训练文件（本地或 http 链接，会经 curl 下到 `downloads/`）或粘贴文本 →「导入为数据集」；一键 `uv sync` |
| 数据 | `rustchat.dataset -n N -w W` | 下载 ClimbMix（默认 8 片）；切换 / 删除数据集（含词表） |
| 词表 | `scripts.tok_train` / `tok_eval` | 分词器输出到 `tokenizer[/<数据集名>]` |
| 预训练 | `scripts.base_train` | 输出到 `base_checkpoints/<tag>`，可用 `resume-from-step` 续训 |
| 评估 | `scripts.base_eval` | core / bpb / sample 三种模式可分别勾选 |
| SFT | `scripts.chat_sft` | 读 base checkpoint，输出到 `chatsft_checkpoints/` |
| RL | `scripts.chat_rl` | 读 sft checkpoint，输出到 `chatrl_checkpoints/` |
| 评测 | `scripts.chat_eval` | ARC / MMLU / GSM8K / HumanEval 对话评测 |
| 基准 | `scripts.infer_bench` | **仅 CUDA GPU**，CPU 机器会直接失败 |
| 右栏聊天 | `rustchat_bridge.py` | 加载 base / sft / rl 任意 checkpoint 多轮对话 |

顶栏按钮：「停止」结束当前子进程；「刷新」重新扫描环境与 checkpoint；「环境」打开工程目录 / Python / 设备配置窗；「参数说明」弹窗列出所有参数的中文解释与默认值；「重置参数」恢复各阶段默认值（不动环境项与当前对话模型）。

## 训练到能聊天的推荐配置（按标签页顺序对照）

**先记住三件事**：

1. **预训练只教"续写"**——用《西游记》预训练出来的模型只会续写西游记风格的文字，**不会对话**；对话格式（问答）是 **SFT 阶段**教的（用 SmolTalk 英文对话数据）。**想聊天必须跑完 SFT，聊天时右栏要选 `sft` 的 checkpoint 加载**（选 base 聊只会复读/一步就停）。
2. **默认步数只是"流程验证"级别**（预训练 100 步、SFT 20 步），跑完全程没有效果属正常——要按下面表格把步数加上去。
3. 真正需要动脑配的只有前两步（**词表、预训练**）；从「评估」开始基本不用改参数，最重要的一步是 **SFT 必做**。表里写「保持默认」= 界面默认值不用动。

**操作顺序**：

```
工作区 → 词表 → 预训练 → 评估（可选）→ SFT（必做）→ 右栏加载 sft 模型聊天
（RL / 评测 / 基准 属于可选进阶或仅 CUDA，CPU 机器可跳过）
```

### 0. 工作区（导入 + 环境，不是参数表）

- 「环境与状态」卡片：Python 显示 `.venv/...` 即就绪；显示 `python3` 就先点「安装依赖（uv sync）」。
- 「训练数据导入」：训练文件 / 线上链接 / 训练文本 三选一 →「导入为数据集」，成功后数据集自动选中（字数在「数据」tab 的状态行能看到）。

### 1. 词表 tab（tok_train）——按导入字数调整

| 参数 | 少量文本（< 5 万字） | 一本书（50~100 万字） | 多本书合集（200 万字+） | 说明 |
| --- | --- | --- | --- | --- |
| `vocab-size` | **2048~4096** | **8192** | **16384~32768** | 语料小开太大词表大量闲置；语料大则词表要大（32768 是官方默认） |
| `doc-cap` | **100000** | **100000** | **100000** | 默认 10000 会截断长段落，调大无副作用 |
| `max-chars` | 保持默认 | 保持默认 | 保持默认 | 2B 足够覆盖任何本地文本 |

同页的「评测分词器 tok_eval」没有参数，可选；跑完词表随手点一下验证即可，不影响后续。

### 2. 预训练 tab（base_train）——按导入字数调整

| 参数 | 少量文本（< 5 万字） | 一本书（50~100 万字） | 多本书合集（200 万字+） | 说明 |
| --- | --- | --- | --- | --- |
| `num-iterations` | **150~300** | **300~800** | **800~2000** | 看中间 loss 曲线：明显不再下降就停；小文本开始胡言乱语=过拟合，也停 |
| `eval-every` | **50** | **100** | **250** | 每 N 步评估并存 checkpoint，中途停不白跑 |
| 其余全部参数 | 保持默认 | 保持默认 | 保持默认 | depth=4 / aspect-ratio=64 / head-dim=128 / max-seq-len=512 / window-pattern=L / fp8 不勾 / run=dummy / model-tag 留空 / target-flops=-1 / resume-from-step=-1 / eval-tokens=512 / core-metric-every=-1 / sample-every=-1 / save-every=-1 / device-batch-size=1 / total-batch-size=512 / 全部学习率与 warmup/warmdown |

### 3. 评估 tab（base_eval，可选）——与字数无关，用这一套

| 参数 | 推荐值 | 说明 |
| --- | --- | --- |
| 模式勾选 | **只勾 bpb + sample，不勾 core** | core 要下载 eval_bundle 且很慢 |
| 其他全部参数 | 保持默认 | model-tag 留空 / step=-1 / max-per-task=-1 / device-batch-size=1 / split-tokens=8192 |

不做评估不影响聊天，跳过直接去 SFT 也可以。

### 4. SFT tab（chat_sft）——必做！与字数无关，统一用这一套

| 参数 | 推荐值 | 说明 |
| --- | --- | --- |
| `num-iterations` | **200~400** | 默认 20 太少；这是"能聊天"的关键步数 |
| `mmlu-epochs` / `gsm8k-epochs` | **0 / 0** | 不掺选择题/数学数据，省下载、纯学对话 |
| `eval-tokens` | **4096** | 默认 16384 在 CPU 上评估太慢 |
| `eval-every` | 保持默认（200） | — |
| `chatcore-every` | 保持默认（-1） | 关闭周期对话评测，省时间 |
| `run` | 保持默认（dummy） | 不启用 wandb |
| `model-tag` / `model-step` | 保持默认（留空 / -1） | 自动选最新的 base checkpoint |
| `load-optimizer` | 保持默认（勾选） | — |
| `max-seq-len` / `device-batch-size` / `total-batch-size` / 三个 lr | 保持默认（0=继承） | 0 表示继承预训练配置 |
| `init-lr-frac` / `warmup-ratio` / `warmdown-ratio` / `final-lr-frac` | 保持默认 | 0.8 / 0 / 0.5 / 0 |
| `chatcore-max-cat` / `chatcore-max-sample` | 保持默认 | -1 / 24 |

### 5. RL tab（chat_rl，可选）——CPU 建议跳过，保持现有配置即可

默认就是 CPU 小配置（device-batch-size=2 / examples-per-step=2 / num-samples=4 / max-new-tokens=64 / eval-examples=8 …），**不用调整**。它读 sft checkpoint，不跑不影响任何功能。

### 6. 评测 tab（chat_eval 对话评测，可选）——与字数无关，保持默认

| 参数 | 推荐值 |
| --- | --- |
| `source` | 保持默认 **sft** |
| `task-name` | 保持默认 `ARC-Easy`（留空=全部任务，很大） |
| 其余全部参数 | 保持默认（temperature=0 / max-new-tokens=64 / num-samples=1 / top-k=50 / batch-size=2 / model-tag 留空 / step=-1 / max-problems=20） |

第一次跑会下载 ARC 等评估集（从 HuggingFace）。

### 7. 基准 tab（infer_bench）——仅 CUDA，Mac **跳过**

参数保持默认即可；此页在 Intel Mac（CPU）运行会直接失败（脚本内断言必须是 CUDA GPU）。

### 聊天（右栏，不算 tab）

| 项 | 推荐值 |
| --- | --- |
| 模型下拉 | 选 **sft / d4**（SFT 完成后点顶栏「刷新」再选） |
| temperature / top_k / max_tokens | 0.6 / 50 / 256 |

### 时间与效果预期（Intel Mac / 纯 CPU）

- 先跑 50 步看日志里的耗时（ms/step、tokens/s），再决定 `num-iterations` 加到多少。
- 第一次跑 SFT 会从 HuggingFace 下载 SmolTalk（几百 MB）；直连不稳时用 `HF_ENDPOINT=https://hf-mirror.com cargo run --release` 启动，断线会自动续传重试。
- 效果：CPU + 4 层小模型只是"勉强能对话"的玩具——回复短、常答非所问；**SmolTalk 是英文对话数据**，中文底座 + 英文 SFT 大概率中英混杂。想要明显更好的效果：搬到云 GPU 把 depth / 步数 / 数据量放大 10 倍以上；想要**中文对话**需要给 SFT 换中文对话数据（当前仓库只支持 SmolTalk/MMLU/GSM8K）。

## 数据与目录（一次看懂）

所有产物都在**工作区根目录**下（「工作区」页可改，默认 `~/.cache/rustChat`），6 个固定子目录各管一类：

| 目录 | 内容 |
| --- | --- |
| `base_data_climbmix/` | ClimbMix 分片（排序最后一片当验证集） |
| `datasets/<数据集名>/` | 自定义导入：`shard_00000.parquet`(train) + `shard_00001.parquet`(val) + `input.txt` + `meta.json` |
| `tokenizer/` 与 `tokenizer/<数据集名>/` | 词表（`tokenizer.pkl` + `token_bytes.pt`），按数据集分开存 |
| `base_checkpoints/<tag>/<step>/` | 预训练 checkpoint（tag 默认 `d{depth}`） |
| `chatsft_checkpoints/<tag>/` | SFT checkpoint |
| `chatrl_checkpoints/<tag>/` | RL checkpoint |

另有评估 CSV、评测任务缓存等（`base_eval/`、`task_data/`）由脚本按需自动创建。「工作区」页的每个子目录都可以点「打开」直接查看。

### 数据链路：导入 → 训练 → 直接用

1. **工作区**：选训练文件 / 粘贴文本 → 点「导入为数据集」生成 `datasets/<名字>` 并自动选中；也可到「数据」页下载 ClimbMix。下拉框切换当前数据集，行尾 `×` 删除（连对应词表一起删）。
   数据集命名规则：训练文件 = `文件名_hash前6位`（如 `三国演义_48922a`），线上链接同文件规则，粘贴文本 = `文本_hash前6位`（如 `文本_487b56`）。
2. **词表**：`tok_train` 只读当前选中的数据集，写 `tokenizer/` 或 `tokenizer/<名字>/`。
3. **预训练**：`base_train` 用当前数据集分片 + 对应词表训练，checkpoint 的 meta 里记下 `dataset` 名字。
4. **SFT / RL / 评估 / 对话**：都从 checkpoint meta 读 `dataset`，自动对齐同一份数据与词表。

**多份文本 = 多个独立数据集：不会合并，也不会每份文本各训一个模型。** 训练永远只针对当前选中的那个数据集；想把几份文本一起训，先合并成一个文件再导入；想对比效果，就分别导入为多个数据集。

训练完成后不用拷任何文件：右栏选 source（base / sft / rl）+ tag + step，点「加载模型」就能直接对话。

## 架构

```
rustChat/
├─ src/                      Rust 桌面端
│  ├─ main.rs      入口：help 或 gui::run()
│  ├─ env.rs       环境探测（工程目录 / venv / 数据分片 / 分词器 / checkpoint 扫描 / 删除 / 工作区子目录）
│  ├─ params.rs    全部参数结构与默认值（Params::default）+ 参数注册表 PARAM_SPECS
│  │               （key / 命令行 flag / 界面标签 / 范围 / 中文名 / 说明 / 分组，界面、命令行、参数说明窗都从这里取值）
│  ├─ jobs.rs      子进程构建与运行：Stage → 命令行 args，环境变量，流式读 stdout/stderr，进度解析，取消
│  ├─ bridge.rs    常驻对话桥进程 ChatProc：发送 chat/clear/quit，读取 JSON lines 事件
│  ├─ theme.rs     配色、样式、卡片/行控件/曲线绘制/日志行/下拉菜单
│  ├─ forms.rs     工作区页 + 8 个阶段表单 + 环境窗内容
│  ├─ gui.rs       主界面状态、事件循环、三栏布局、删除确认窗、环境窗、参数说明窗、聊天面板
│  └─ help.rs      「参数说明」窗的数据（全部参数中文说明）
├─ rustchat/                自带 Python 包（模型 / 优化器 / 分词器 / 引擎 / 评估 / 数据加载）
├─ scripts/                 训练与评测脚本（base_train / base_eval / chat_sft / chat_rl / chat_eval / infer_bench / tok_train / tok_eval）
│  └─ config.py            引擎端（Python）参数默认值总表（界面跑时以 src/params.rs 为准）
├─ tasks/                   评测任务实现（ARC / MMLU / GSM8K / HumanEval / SmolTalk）
├─ bridge/
│  └─ rustchat_bridge.py    常驻 Python 对话桥
├─ pyproject.toml / uv.lock  Python 项目与依赖锁定（含 Intel Mac 的 torch 2.2.2 分支）
├─ README.md
└─ Cargo.toml
```

### 训练 / 评测子进程

- 每个阶段由 `jobs::build_spec` 生成命令行（`python -u -m script ...`），工作目录 = 工程目录，环境变量统一带：
  - `RUSTCHAT_BASE_DIR`（工作区根目录）
  - `RUSTCHAT_DATASET`（当前数据集；空 = 官方 ClimbMix）
  - `PYTHONIOENCODING=utf-8`、`PYTHONUTF8=1`、`PYTHONDONTWRITEBYTECODE=1`
  - `TORCH_COMPILE_DISABLE=1` 与 `TORCHDYNAMO_DISABLE=1`（界面勾选「禁用 torch.compile」时）
- stdout / stderr 逐行读回到界面日志；`step 00010/00100 (10.00%) | loss: ...` 等进度行驱动进度药丸与 loss 曲线。
- 「停止」通过共享 `AtomicBool` 杀子进程并回收退出码。
- Windows 上子进程用 `CREATE_NO_WINDOW` 隐藏控制台窗口。

### 对话桥协议（JSON lines）

`bridge/rustchat_bridge.py` 启动时加载 checkpoint 与 `Engine`，并在 stdout 发一行 JSON；之后 stdin 每条一行 JSON 命令，stdout 每个事件一行 JSON（模型加载日志走 stderr）：

```
-> {"cmd": "chat", "prompt": "...", "max_tokens": 256, "temperature": 0.6, "top_k": 50}
<- {"type": "status", "msg": "..."}
<- {"type": "token", "text": "..."}
<- {"type": "done", "tokens": 12, "truncated": false}
<- {"type": "error", "msg": "..."}
-> {"cmd": "clear"}
-> {"cmd": "quit"}
```

上下文拼法：`[bos] + <|user_start|> prompt <|user_end|> <|assistant_start|>` → 逐 token 生成（遇到 `<|assistant_end|>` 结束）→ 把生成的 token 回写上下文。`clear` 重置为 `[bos]`。生成出错时桥重置上下文并回 `done{tokens:0}`。切换模型 / 清空对话 / 关窗口都会结束旧桥进程。

## 参数与脚本默认的差异

脚本（Python 引擎）的 argparse 默认值统一在 `scripts/config.py`；带界面运行时界面会显式传全部参数，以 `src/params.rs` 为准。下表是客户端默认与脚本默认的差异（客户端默认按 CPU 小模型快速体验设置）：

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

其它容易踩的坑：

- `base_train` 的步数优先级：`num-iterations > 0` 最高；否则看 `target-flops > 0`；再否则看 `target-param-data-ratio > 0`。
- `base_train` 的 `total-batch-size` 必须是 `device-batch-size × max-seq-len` 的整数倍（否则脚本 assert）。
- `base_train` 的 `--eval-every > 0` 才启用周期验证（最后一步总会评估）；`--save-every -1` 时最后一步仍会保存。
- `chat_sft` 的 `--num-iterations` 按 micro-batch 计数；`max-seq-len` / `device-batch-size` / `total-batch-size` / `embedding-lr` / `unembedding-lr` / `matrix-lr` 填 `0` 表示继承 base checkpoint（对应脚本里的 `None`）。
- `chat_rl` 的 `num-samples` 必须是 `device-batch-size` 的整数倍。
- `infer_bench` 没有 `--device-type` 参数，脚本内 `assert device_type == "cuda"`：非 CUDA 机器运行会直接失败。
- 训练时 `--run=dummy` 表示不启用 wandb；填别的名字需要已登录 wandb。
- 玩具模型（几十/几百步、小数据）对话回复为空或一步就停是正常现象：它还没学会对话格式，采样一上来就碰到 `<|assistant_end|>` / `<|bos|>` 这类停止符（空回复会给出提示）。想看到像样回复：加大预训练 / SFT 步数与数据量，或先把 temperature 调到 0。

## 测试与验证

### 跑自动测试（推荐先跑这个）

`cargo test --release` 运行 Rust 单元测试，几秒跑完、不需要任何环境变量；改过 `src/params.rs` 的默认配置后跑一下确认没写错：

```sh
cargo test --release
```

- `registry_is_consistent`（`src/params.rs`）：检查参数注册表（key 不重复、标签 / 中文名 / 说明非空、每个参数都能取到默认值）。单跑：`cargo test --release registry_is_consistent`。

### 其余两类测试（需设环境变量才会跑）

```sh
# 1) headless 渲染各界面状态到 PNG，人工确认布局
SHOT_DIR=/tmp/shots cargo test --release snapshot -- --nocapture

# 2) 真实跑训练脚本的 E2E（需要本机已有 .venv 与 sft/d4 等 checkpoint）
RUSTCHAT_E2E=1 cargo test --release e2e_ -- --nocapture --test-threads=1
```

- `snapshot_main_ui`：用 egui_kittest + wgpu 离屏渲染各页面并保存 PNG（未设置 `SHOT_DIR` 时自动跳过）。
- `e2e_stage_tok_eval`：通过 `App::start_stage` 真跑 `scripts.tok_eval`，验证 `jobs::run` 子进程、流式日志与退出码。
- `e2e_chat_bridge`：通过 `App::start_chat_load/send_chat` 真跑常驻对话桥（加载 sft/d4 → 流式 token → done）。
- 未设置 `RUSTCHAT_E2E=1` 时两个 E2E 用例自动跳过。

## 卸载 / 清理

- 删除模型：右栏对话面板的模型下拉列表里点行尾 `×`，确认后删除对应 `base_checkpoints` / `chatsft_checkpoints` / `chatrl_checkpoints` 下的 tag 目录（若该模型正被加载，会先停掉桥进程再删）。
- 删除数据集：数据页下拉框里点行尾 `×`，连它的词表一起删。
- 工作区目录（数据分片、分词器、各阶段 checkpoint、eval_bundle、task_data 等）可手动整体删除重来。
