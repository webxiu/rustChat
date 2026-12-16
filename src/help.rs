//! help.rs —— 「参数说明」窗的数据：全部脚本参数 + 默认值 + 中文解释
//!
//! 默认值从 `Params::default()` 动态格式化，界面改了默认值这里自动跟着变；
//! 说明里注明客户端默认与脚本默认的差异。

use crate::params::Params;

pub struct HelpRow {
    pub name: &'static str,
    pub cn: &'static str,
    pub val: String,
    pub desc: &'static str,
}

pub struct HelpGroup {
    pub title: &'static str,
    pub rows: Vec<HelpRow>,
}

fn r(name: &'static str, cn: &'static str, val: impl Into<String>, desc: &'static str) -> HelpRow {
    HelpRow {
        name,
        cn,
        val: val.into(),
        desc,
    }
}

fn def(v: impl ToString) -> String {
    format!("默认 {}", v.to_string())
}

pub fn groups(p: &Params) -> Vec<HelpGroup> {
    vec![
        HelpGroup {
            title: "通用 / 环境",
            rows: vec![
                r(
                    "device-type",
                    "设备类型",
                    format!(
                        "默认 {}",
                        if p.device.is_empty() {
                            "自动检测"
                        } else {
                            p.device.as_str()
                        }
                    ),
                    "cuda | cpu | mps，留空自动检测。base_train / base_eval / chat_sft / chat_rl / chat_eval / 对话桥会传；infer_bench 没有这个参数（固定要求 CUDA）",
                ),
                r(
                    "run",
                    "wandb 运行名",
                    def(&p.base.run),
                    "训练脚本通用：dummy = 不启用 wandb 记录（本机默认）；填别的名字需要已登录 wandb",
                ),
                r(
                    "model-tag",
                    "模型标签",
                    "默认留空",
                    "checkpoint 目录名。训练时留空 = d{深度}（如 d4）；加载时留空 = 自动选最大的 tag",
                ),
                r(
                    "model-step / step / -s",
                    "加载步数",
                    "默认留空（最新）",
                    "指定加载哪个 step 的 checkpoint；省略或负数 = 加载最后一步",
                ),
                r(
                    "uv sync --extra",
                    "依赖版本",
                    format!(
                        "默认 {}",
                        if p.uv_extra.is_empty() {
                            "不指定"
                        } else {
                            p.uv_extra.as_str()
                        }
                    ),
                    "cpu = CPU 版 PyTorch；gpu = CUDA 12.8 版；不指定 = 按 uv.lock 默认（仅「安装依赖」用）",
                ),
                r(
                    "uv sync --group dev",
                    "开发依赖",
                    def(if p.dev_group { "开启" } else { "关闭" }),
                    "额外安装 dev 依赖组（ipykernel / matplotlib / pytest / python-dotenv）",
                ),
                r(
                    "TORCH_COMPILE_DISABLE",
                    "禁用 torch.compile",
                    def(if p.torch_compile_disable { "1（开启）" } else { "0（关闭）" }),
                    "Windows 没有 MSVC cl.exe 时 torch.compile 会报 InductorError，必须禁用；子进程统一带上",
                ),
                r(
                    "RUSTCHAT_BASE_DIR",
                    "缓存根目录",
                    "默认 %USERPROFILE%\\.cache\\rustChat",
                    "所有数据分片 / 分词器 / eval_bundle / checkpoint 的根目录，子进程通过 RUSTCHAT_BASE_DIR 传入这个目录",
                ),
            ],
        },
        HelpGroup {
            title: "数据（python -m rustchat.dataset / scripts.prepare_dataset）",
            rows: vec![
                r(
                    "RUSTCHAT_DATASET",
                    "当前数据集",
                    "默认空 = 官方 ClimbMix",
                    "非空 = 使用 <缓存>\\datasets\\<名字> 的分片，词表也按 <缓存>\\tokenizer\\<名字> 隔离；所有 Python 子进程统一带上；训练得到的 checkpoint meta 会记录它，评估/对话自动对齐",
                ),
                r(
                    "prepare_dataset",
                    "导入数据集",
                    "选择文件或输入文本时启用",
                    "把文本文件（自动探测 UTF-8 / GBK / Big5）或粘贴文本转成 parquet 分片（shard_00000 train / shard_00001 val）、input.txt、meta.json，写到 datasets\\<名字>；文件与文本都为空时主按钮改为下载官方数据",
                ),
                r(
                    "命名规则",
                    "数据集名",
                    "",
                    "文件 = 文件名__内容sha256前10位；粘贴文本 = 文本_内容sha256前6位_YYYY-MM-DD HH_MM_SS（与 rustGPT 一致）；下拉框可选，自定义项行尾 × 可删除（同时删对应词表）",
                ),
                r(
                    "-n / num-files",
                    "下载分片数",
                    def(p.data.num_files),
                    "下载多少个训练 parquet 分片（每个约 500MB 级）；-1 = 全量 6542 片（官方默认，很占磁盘）；验证集分片恒取 6542。客户端默认 8 方便 quick 体验",
                ),
                r(
                    "-w / num-workers",
                    "并行下载数",
                    def(p.data.num_workers),
                    "同时下载的 worker 数量",
                ),
            ],
        },
        HelpGroup {
            title: "分词器（scripts.tok_train / scripts.tok_eval）",
            rows: vec![
                r(
                    "--max-chars",
                    "最大字符数",
                    def(p.tok.max_chars),
                    "训练分词器时最多读多少字符，限制语料规模",
                ),
                r(
                    "--doc-cap",
                    "单文档上限",
                    def(p.tok.doc_cap),
                    "单个文档最多贡献多少字符，超出截断",
                ),
                r(
                    "--vocab-size",
                    "词表大小",
                    def(p.tok.vocab_size),
                    "BPE 词表大小；必须与预训练模型记录的词表一致才能加载",
                ),
                r(
                    "tok_eval",
                    "分词器评测",
                    "无参数",
                    "不需要命令行参数：需已有数据分片和 tokenizer，评估分词器压缩率 / 往返编解码",
                ),
            ],
        },
        HelpGroup {
            title: "预训练（scripts.base_train）· 模型结构",
            rows: vec![
                r(
                    "--depth",
                    "层数",
                    format!("{}（官方默认 20）", def(p.base.depth)),
                    "Transformer 层数；model_dim = depth × aspect_ratio 再对齐到 head_dim 的整数倍",
                ),
                r(
                    "--aspect-ratio",
                    "宽度倍率",
                    def(p.base.aspect_ratio),
                    "model_dim = depth × aspect_ratio",
                ),
                r(
                    "--head-dim",
                    "注意力头维度",
                    def(p.base.head_dim),
                    "每个注意力头的维度，num_heads = model_dim / head_dim",
                ),
                r(
                    "--max-seq-len",
                    "上下文长度",
                    format!("{}（官方默认 2048）", def(p.base.max_seq_len)),
                    "最大上下文 token 数；CPU 体验默认 512",
                ),
                r(
                    "--window-pattern",
                    "滑窗模式",
                    def(&p.base.window_pattern),
                    "逐层滑窗模式：L = 全上下文，S = 半上下文，例如 SSSL（官方默认）；没有 FA3 时脚本建议用 L",
                ),
                r(
                    "--fp8",
                    "FP8 训练",
                    def(if p.base.fp8 { "开启" } else { "关闭" }),
                    "开启 FP8 训练（需 H100+）；CPU/CUDA 不满足时脚本会警告并忽略",
                ),
                r(
                    "--fp8-recipe",
                    "FP8 缩放方案",
                    def(&p.base.fp8_recipe),
                    "tensorwise（更快，推荐）或 rowwise（更准但更慢）",
                ),
            ],
        },
        HelpGroup {
            title: "预训练（scripts.base_train）· 预算、优化、评估",
            rows: vec![
                r(
                    "--num-iterations",
                    "训练步数",
                    def(p.base.num_iterations),
                    "显式优化步数；>0 时优先级最高，覆盖下面两个自动预算",
                ),
                r(
                    "--target-flops",
                    "目标 FLOPs",
                    format!("{}（官方默认 -1）", def(p.base.target_flops)),
                    "按目标 FLOPs 自动算步数；-1 关闭（需 num-iterations <= 0 才生效）",
                ),
                r(
                    "--target-param-data-ratio",
                    "参数数据比",
                    def(p.base.target_param_data_ratio),
                    "按 数据 token / 参数 比例自动算步数（Chinchilla≈20；-1 关闭）",
                ),
                r(
                    "--device-batch-size",
                    "单设备批大小",
                    format!("{}（官方默认 32）", def(p.base.device_batch_size)),
                    "每次前向/反向的序列条数；显存不够就从 16/8/4 往下减",
                ),
                r(
                    "--total-batch-size",
                    "总批 token 数",
                    format!("{}（官方默认 -1 自动）", def(p.base.total_batch_size)),
                    "一次优化步的总 token 数，必须是 device-batch-size × max-seq-len 的整数倍（否则脚本 assert）",
                ),
                r(
                    "--embedding-lr",
                    "embedding 学习率",
                    def(p.base.embedding_lr),
                    "token embedding 参数学习率（Adam）",
                ),
                r(
                    "--unembedding-lr",
                    "unembedding 学习率",
                    def(p.base.unembedding_lr),
                    "输出层 unembedding 参数学习率（Adam）",
                ),
                r(
                    "--matrix-lr",
                    "矩阵学习率",
                    def(p.base.matrix_lr),
                    "矩阵参数学习率（Muon 优化器）",
                ),
                r(
                    "--weight-decay",
                    "权重衰减",
                    def(p.base.weight_decay),
                    "Muon 矩阵参数的谨慎权重衰减",
                ),
                r(
                    "--scalar-lr",
                    "标量学习率",
                    def(p.base.scalar_lr),
                    "标量参数（resid_lambdas / x0_lambdas）学习率",
                ),
                r(
                    "--warmup-steps",
                    "预热步数",
                    def(p.base.warmup_steps),
                    "学习率线性预热步数",
                ),
                r(
                    "--warmdown-ratio",
                    "下降占比",
                    def(p.base.warmdown_ratio),
                    "学习率线性下降阶段占总步数的比例",
                ),
                r(
                    "--final-lr-frac",
                    "末期学习率比例",
                    def(p.base.final_lr_frac),
                    "训练结束时的学习率占初始学习率的比例",
                ),
                r(
                    "--resume-from-step",
                    "断点续训",
                    def(p.base.resume_from_step),
                    "从该步恢复训练（加载模型 + 优化器 + dataloader 状态）；-1 = 不恢复",
                ),
                r(
                    "--eval-every",
                    "评估间隔",
                    def(p.base.eval_every),
                    "每隔 N 步评估 val bpb（<=0 关闭；最后一步总会评估）；评估 token 数见 eval-tokens",
                ),
                r(
                    "--eval-tokens",
                    "评估 token 数",
                    format!("{}（官方默认 41943040）", def(p.base.eval_tokens)),
                    "验证评估总共跑多少 token（按 micro-batch 向上取整）；客户端默认 512 只为快速体验",
                ),
                r(
                    "--core-metric-every",
                    "CORE 间隔",
                    format!("{}（官方默认 2000）", def(p.base.core_metric_every)),
                    "每隔 N 步评估 CORE 指标（<=0 关闭；官方默认 2000 非常耗时，还会下载 eval_bundle）",
                ),
                r(
                    "--core-metric-max-per-task",
                    "CORE 每题数",
                    def(p.base.core_metric_max_per_task),
                    "CORE 每个任务的样本上限",
                ),
                r(
                    "--sample-every",
                    "采样间隔",
                    format!("{}（官方默认 2000）", def(p.base.sample_every)),
                    "每隔 N 步用固定提示词采样打印（<=0 关闭）",
                ),
                r(
                    "--save-every",
                    "保存间隔",
                    def(p.base.save_every),
                    "每隔 N 步保存 checkpoint（<=0 仅最后一步保存）",
                ),
            ],
        },
        HelpGroup {
            title: "基础评估（scripts.base_eval）",
            rows: vec![
                r(
                    "--eval",
                    "评估模式",
                    "默认勾选 bpb + sample（官方默认三种全跑）",
                    "core = ICL 任务 CORE 指标（会下载 eval_bundle）；bpb = train/val 的 bits per byte；sample = 打印采样文本；至少勾一种",
                ),
                r(
                    "--max-per-task",
                    "CORE 每题数",
                    def(p.eval.max_per_task),
                    "CORE 每个任务最多评多少条（-1 = 全部）",
                ),
                r(
                    "--device-batch-size",
                    "评估批大小",
                    format!("{}（官方默认 32）", def(p.eval.device_batch_size)),
                    "BPB 评估的批大小",
                ),
                r(
                    "--split-tokens",
                    "评估 token 数",
                    format!("{}（官方默认 20971520）", def(p.eval.split_tokens)),
                    "BPB 在 train / val 上各评估多少 token（会自动对齐到 batch×seq_len 的整数倍）",
                ),
                r(
                    "CSV 输出",
                    "CORE 结果",
                    "",
                    "勾选 core 后，每个任务的准确率与 CORE 总分写到 <缓存>\\base_eval\\base_model_<step>.csv",
                ),
            ],
        },
        HelpGroup {
            title: "SFT（scripts.chat_sft）",
            rows: vec![
                r(
                    "--model-tag / --model-step",
                    "base 来源",
                    "默认留空",
                    "从哪个 base checkpoint 加载（留空 = 自动选最大 tag / 最后一步）",
                ),
                r(
                    "--load-optimizer",
                    "加载优化器",
                    def(if p.sft.load_optimizer { "1（是）" } else { "0（否）" }),
                    "是否从 base checkpoint 加载优化器动量缓冲（学习率会重置为 SFT 的）",
                ),
                r(
                    "--num-iterations",
                    "SFT 步数",
                    format!("{}（官方默认 -1 跑完整 epoch）", def(p.sft.num_iterations)),
                    "SFT 迭代步数；注意按 micro-batch 计数（每取一批数据 +1），不是优化步",
                ),
                r(
                    "--max-seq-len",
                    "上下文长度",
                    def(if p.sft.max_seq_len > 0 { p.sft.max_seq_len.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练 checkpoint 的值",
                ),
                r(
                    "--device-batch-size",
                    "单设备批大小",
                    def(if p.sft.device_batch_size > 0 { p.sft.device_batch_size.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练 checkpoint 的值",
                ),
                r(
                    "--total-batch-size",
                    "总批 token 数",
                    def(if p.sft.total_batch_size > 0 { p.sft.total_batch_size.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练 checkpoint 的值；必须是 device-batch-size × max-seq-len 整数倍",
                ),
                r(
                    "--embedding-lr",
                    "embedding 学习率",
                    def(if p.sft.embedding_lr > 0.0 { p.sft.embedding_lr.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练用户的配置",
                ),
                r(
                    "--unembedding-lr",
                    "unembedding 学习率",
                    def(if p.sft.unembedding_lr > 0.0 { p.sft.unembedding_lr.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练用户的配置",
                ),
                r(
                    "--matrix-lr",
                    "矩阵学习率",
                    def(if p.sft.matrix_lr > 0.0 { p.sft.matrix_lr.to_string() } else { "0 = 继承".into() }),
                    "0 = 继承预训练用户的配置",
                ),
                r(
                    "--init-lr-frac",
                    "初始学习率比例",
                    def(p.sft.init_lr_frac),
                    "SFT 初始学习率相对 base 学习率的比例",
                ),
                r(
                    "--warmup-ratio",
                    "预热占比",
                    def(p.sft.warmup_ratio),
                    "学习率预热阶段占总进度的比例",
                ),
                r(
                    "--warmdown-ratio",
                    "下降占比",
                    def(p.sft.warmdown_ratio),
                    "学习率下降阶段占总进度的比例",
                ),
                r(
                    "--final-lr-frac",
                    "末期学习率比例",
                    def(p.sft.final_lr_frac),
                    "末期学习率占初始学习率的比例",
                ),
                r(
                    "--eval-every",
                    "评估间隔",
                    def(p.sft.eval_every),
                    "每隔 N 步评估 val bpb（<=0 关闭周期评估；最后一步总会评估）",
                ),
                r(
                    "--eval-tokens",
                    "评估 token 数",
                    format!("{}（官方默认 20971520）", def(p.sft.eval_tokens)),
                    "验证评估的总 token 数；客户端默认 16384 降低 CPU 等待",
                ),
                r(
                    "--chatcore-every",
                    "ChatCORE 间隔",
                    format!("{}（官方默认 200）", def(p.sft.chatcore_every)),
                    "每隔 N 步评估 ChatCORE（<=0 关闭；官方默认 200 且最后一步必触发，CPU 上很慢）",
                ),
                r(
                    "--chatcore-max-cat",
                    "分类题上限",
                    def(p.sft.chatcore_max_cat),
                    "ChatCORE 分类任务（ARC / MMLU）每题上限，-1 = 不限",
                ),
                r(
                    "--chatcore-max-sample",
                    "生成题上限",
                    def(p.sft.chatcore_max_sample),
                    "ChatCORE 生成任务（GSM8K / HumanEval）每题上限",
                ),
                r(
                    "--mmlu-epochs",
                    "MMLU 轮数",
                    def(p.sft.mmlu_epochs),
                    "SFT 训练混合数据里 MMLU 重复几轮（教选择题格式）",
                ),
                r(
                    "--gsm8k-epochs",
                    "GSM8K 轮数",
                    def(p.sft.gsm8k_epochs),
                    "GSM8K 重复几轮（教数学与工具调用）",
                ),
            ],
        },
        HelpGroup {
            title: "RL（scripts.chat_rl，GSM8K GRPO）",
            rows: vec![
                r(
                    "--model-tag / --model-step",
                    "sft 来源",
                    "默认留空",
                    "从哪个 sft checkpoint 加载（留空 = 自动选最大 tag / 最后一步）",
                ),
                r(
                    "--num-epochs",
                    "训练轮数",
                    def(p.rl.num_epochs),
                    "在 GSM8K 训练集上循环多少轮",
                ),
                r(
                    "--device-batch-size",
                    "采样批大小",
                    format!("{}（官方默认 8）", def(p.rl.device_batch_size)),
                    "单次前向 / 采样的最大批大小；num-samples 必须是它的整数倍",
                ),
                r(
                    "--examples-per-step",
                    "每步题数",
                    format!("{}（官方默认 16）", def(p.rl.examples_per_step)),
                    "每个优化步用几道题；总步数 = GSM8K 题数 / examples-per-step × num-epochs",
                ),
                r(
                    "--num-samples",
                    "每题采样数",
                    format!("{}（官方默认 16）", def(p.rl.num_samples)),
                    "每道题采样几个回答来计算 GRPO 优势",
                ),
                r(
                    "--max-new-tokens",
                    "采样长度",
                    format!("{}（官方默认 256）", def(p.rl.max_new_tokens)),
                    "每个回答最多生成多少 token",
                ),
                r(
                    "--temperature",
                    "采样温度",
                    def(p.rl.temperature),
                    "采样温度",
                ),
                r(
                    "--top-k",
                    "top-k",
                    def(p.rl.top_k),
                    "top-k 采样（0 = 关闭）",
                ),
                r(
                    "--embedding-lr",
                    "embedding 学习率",
                    def(p.rl.embedding_lr),
                    "embedding 参数学习率（Adam）",
                ),
                r(
                    "--unembedding-lr",
                    "unembedding 学习率",
                    def(p.rl.unembedding_lr),
                    "unembedding 参数学习率（Adam）",
                ),
                r(
                    "--matrix-lr",
                    "矩阵学习率",
                    def(p.rl.matrix_lr),
                    "矩阵参数学习率（Muon）",
                ),
                r(
                    "--weight-decay",
                    "权重衰减",
                    def(p.rl.weight_decay),
                    "embedding / unembedding 的权重衰减",
                ),
                r(
                    "--init-lr-frac",
                    "初始学习率比例",
                    def(p.rl.init_lr_frac),
                    "RL 初始学习率相对 base 学习率的比例",
                ),
                r(
                    "--eval-every",
                    "评估间隔",
                    def(p.rl.eval_every),
                    "每隔 N 步评估 pass@k",
                ),
                r(
                    "--eval-examples",
                    "评估题数",
                    format!("{}（官方默认 400）", def(p.rl.eval_examples)),
                    "pass@k 评估用多少道题；客户端默认 8 降低 CPU 等待",
                ),
                r(
                    "--save-every",
                    "保存间隔",
                    def(p.rl.save_every),
                    "每隔 N 步保存 checkpoint 到 chatrl_checkpoints/<tag>",
                ),
            ],
        },
        HelpGroup {
            title: "对话评测（scripts.chat_eval）",
            rows: vec![
                r(
                    "-i / --source",
                    "模型来源",
                    def(&p.chat_eval.source),
                    "sft | rl",
                ),
                r(
                    "-a / --task-name",
                    "评测任务",
                    def(&p.chat_eval.task_name),
                    "可选 ARC-Easy | ARC-Challenge | MMLU | GSM8K | HumanEval；多个用 | 分隔；留空 = 全部任务",
                ),
                r(
                    "-t / --temperature",
                    "采样温度",
                    def(p.chat_eval.temperature),
                    "0 = 贪心（分类题走 logits argmax，不用采样）",
                ),
                r(
                    "-m / --max-new-tokens",
                    "生成长度",
                    format!("{}（官方默认 512）", def(p.chat_eval.max_new_tokens)),
                    "生成任务（GSM8K / HumanEval）每个回答最多多少 token",
                ),
                r(
                    "-n / --num-samples",
                    "每题采样数",
                    def(p.chat_eval.num_samples),
                    "生成任务每题采样几个回答，任意一个对即算通过",
                ),
                r(
                    "-k / --top-k",
                    "top-k",
                    def(p.chat_eval.top_k),
                    "top-k 采样",
                ),
                r(
                    "-b / --batch-size",
                    "分类批大小",
                    format!("{}（官方默认 8）", def(p.chat_eval.batch_size)),
                    "分类任务（ARC-Easy / ARC-Challenge / MMLU）的批大小",
                ),
                r(
                    "-g / --model-tag",
                    "模型标签",
                    "默认留空",
                    "留空 = 自动选最大 tag",
                ),
                r(
                    "-s / --step",
                    "加载步数",
                    def(p.chat_eval.step),
                    "负数或省略 = 最后一步",
                ),
                r(
                    "-x / --max-problems",
                    "最多题数",
                    def(p.chat_eval.max_problems),
                    "最多评测多少道题；<=0 或留空 = 全部（客户端默认 20 便于快速体验）",
                ),
            ],
        },
        HelpGroup {
            title: "推理基准（scripts.infer_bench）",
            rows: vec![
                r(
                    "限制",
                    "仅 CUDA GPU",
                    "",
                    "脚本内 assert device_type == 'cuda'（要测 TTFT、显存、带宽），没有 device-type 参数；CPU 机器会直接失败",
                ),
                r(
                    "-i / --source",
                    "模型来源",
                    def(&p.bench.source),
                    "base | sft | rl",
                ),
                r(
                    "-g / --model-tag",
                    "模型标签",
                    "默认留空",
                    "留空 = 自动选最大 tag",
                ),
                r(
                    "-s / --step",
                    "加载步数",
                    def(p.bench.step),
                    "负数或省略 = 最后一步",
                ),
                r(
                    "--prompt-tokens",
                    "prompt 长度",
                    format!("{}（官方默认 2048）", def(p.bench.prompt_tokens)),
                    "prefill 阶段的提示词 token 数",
                ),
                r(
                    "--decode-tokens",
                    "decode 长度",
                    format!("{}（官方默认 256）", def(p.bench.decode_tokens)),
                    "每行解码生成多少个 token",
                ),
                r(
                    "--batch-sizes",
                    "批大小列表",
                    format!("{}（官方默认 1,8,32,128）", def(&p.bench.batch_sizes)),
                    "逗号分隔的 decode 批大小扫描列表",
                ),
                r(
                    "-t / --temperature",
                    "采样温度",
                    def(p.bench.temperature),
                    "0 = 贪心",
                ),
            ],
        },
        HelpGroup {
            title: "对话（右侧聊天面板 · 常驻 bridge）",
            rows: vec![
                r(
                    "source",
                    "模型来源",
                    def(&p.chat.source),
                    "sft / rl / base 都可以（按对话格式训练的 sft/rl 效果最好）",
                ),
                r(
                    "model-tag / step",
                    "模型与步数",
                    "默认 -1（最新）",
                    "选模型后可在「加载步数」里指定具体 step；点「加载模型」才真正启动 bridge 并加载 checkpoint",
                ),
                r(
                    "temperature",
                    "采样温度",
                    def(p.chat.temperature),
                    "0 = 贪心（稳定但可能重复）；0.6~0.9 更活泼；越高越容易胡说",
                ),
                r(
                    "top_k",
                    "top-k",
                    def(p.chat.top_k),
                    "只从概率最高的 K 个 token 里采样",
                ),
                r(
                    "max_tokens",
                    "单轮生成长度",
                    def(p.chat.max_tokens),
                    "每轮回复最多生成多少 token；到上限会被截断并在上下文里补上 assistant_end",
                ),
                r(
                    "上下文",
                    "多轮对话记忆",
                    "自动保留",
                    "按 scripts/chat_cli.py 相同拼法保存 [bos] + 历史轮次；点「清空对话」发送 clear 重置上下文",
                ),
                r(
                    "assistant_end",
                    "回复结束符",
                    "",
                    "生成到 <|assistant_end|> 立即结束不输出该符号；生成异常会清空上下文并回到干净状态",
                ),
                r(
                    "bridge 协议",
                    "JSON lines",
                    "",
                    "bridge/rustchat_bridge.py：stdout 一行一个 JSON（status/ready/token/done/error），stdin 收 chat/clear/quit 命令；加载日志走 stderr",
                ),
            ],
        },
    ]
}
