//! rustChat 全部脚本参数结构与默认值（默认值只在 `Params::default` 定义）。
//! 字段名对应各脚本的 argparse 参数名，界面、命令行与参数说明窗都从这里取值。

#[derive(Clone)]
pub struct DataParams {
    pub num_files: i64,
    pub num_workers: i64,
    /// 当前选中的数据集："" = 官方 ClimbMix，其余 = base_dir/datasets/<name>
    pub dataset: String,
    /// 数据页「训练文件」路径（导入数据集用）
    pub import_file: String,
    /// 工作区页「线上链接」（http(s) 下载后导入）
    pub import_url: String,
    /// 数据页「训练文本」粘贴内容（导入数据集用）
    pub import_text: String,
}

#[derive(Clone)]
pub struct TokParams {
    pub max_chars: i64,
    pub doc_cap: i64,
    pub vocab_size: i64,
}

#[derive(Clone)]
pub struct BaseParams {
    pub run: String,
    pub fp8: bool,
    pub fp8_recipe: String,
    pub depth: i64,
    pub aspect_ratio: i64,
    pub head_dim: i64,
    pub max_seq_len: i64,
    pub window_pattern: String,
    pub num_iterations: i64,
    pub target_flops: f64,
    pub target_param_data_ratio: f64,
    pub device_batch_size: i64,
    pub total_batch_size: i64,
    pub embedding_lr: f64,
    pub unembedding_lr: f64,
    pub weight_decay: f64,
    pub matrix_lr: f64,
    pub scalar_lr: f64,
    pub warmup_steps: i64,
    pub warmdown_ratio: f64,
    pub final_lr_frac: f64,
    pub resume_from_step: i64,
    pub eval_every: i64,
    pub eval_tokens: i64,
    pub core_metric_every: i64,
    pub core_metric_max_per_task: i64,
    pub sample_every: i64,
    pub save_every: i64,
    pub model_tag: String,
}

#[derive(Clone)]
pub struct BaseEvalParams {
    /// 三种模式分开勾，拼成 --eval core,bpb,sample
    pub do_core: bool,
    pub do_bpb: bool,
    pub do_sample: bool,
    pub model_tag: String,
    pub step: i64,
    pub max_per_task: i64,
    pub device_batch_size: i64,
    pub split_tokens: i64,
}

#[derive(Clone)]
pub struct SftParams {
    pub run: String,
    pub model_tag: String,
    pub model_step: i64,
    pub load_optimizer: bool,
    pub num_iterations: i64,
    /// 0 = 继承预训练 checkpoint
    pub max_seq_len: i64,
    pub device_batch_size: i64,
    pub total_batch_size: i64,
    /// 0 = 继承预训练 checkpoint
    pub embedding_lr: f64,
    pub unembedding_lr: f64,
    pub matrix_lr: f64,
    pub init_lr_frac: f64,
    pub warmup_ratio: f64,
    pub warmdown_ratio: f64,
    pub final_lr_frac: f64,
    pub eval_every: i64,
    pub eval_tokens: i64,
    pub chatcore_every: i64,
    pub chatcore_max_cat: i64,
    pub chatcore_max_sample: i64,
    pub mmlu_epochs: i64,
    pub gsm8k_epochs: i64,
}

#[derive(Clone)]
pub struct RlParams {
    pub run: String,
    pub model_tag: String,
    pub model_step: i64,
    pub num_epochs: i64,
    pub device_batch_size: i64,
    pub examples_per_step: i64,
    pub num_samples: i64,
    pub max_new_tokens: i64,
    pub temperature: f64,
    pub top_k: i64,
    pub embedding_lr: f64,
    pub unembedding_lr: f64,
    pub matrix_lr: f64,
    pub weight_decay: f64,
    pub init_lr_frac: f64,
    pub eval_every: i64,
    pub eval_examples: i64,
    pub save_every: i64,
}

#[derive(Clone)]
pub struct ChatEvalParams {
    pub source: String,
    pub task_name: String,
    pub temperature: f64,
    pub max_new_tokens: i64,
    pub num_samples: i64,
    pub top_k: i64,
    pub batch_size: i64,
    pub model_tag: String,
    pub step: i64,
    pub max_problems: i64,
}

#[derive(Clone)]
pub struct BenchParams {
    pub source: String,
    pub model_tag: String,
    pub step: i64,
    pub prompt_tokens: i64,
    pub decode_tokens: i64,
    pub batch_sizes: String,
    pub temperature: f64,
}

#[derive(Clone)]
pub struct ChatParams {
    pub source: String,
    pub model_tag: String,
    /// -1 = 最新步
    pub step: i64,
    pub temperature: f64,
    pub top_k: i64,
    pub max_tokens: i64,
}

#[derive(Clone)]
pub struct Params {
    // ---- 环境（「重置参数」不动这些）----
    /// 自定义 Python 路径；留空用工程 .venv 里的 python
    pub python_custom: String,
    /// "" = 自动 | cpu | cuda | mps
    pub device: String,
    /// uv sync --extra：cpu | gpu | ""（不指定）
    pub uv_extra: String,
    pub dev_group: bool,
    pub torch_compile_disable: bool,

    // ---- 各阶段 ----
    pub data: DataParams,
    pub tok: TokParams,
    pub base: BaseParams,
    pub eval: BaseEvalParams,
    pub sft: SftParams,
    pub rl: RlParams,
    pub chat_eval: ChatEvalParams,
    pub bench: BenchParams,
    pub chat: ChatParams,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            python_custom: String::new(),
            device: String::new(),
            uv_extra: "cpu".into(),
            dev_group: false,
            torch_compile_disable: true,

            data: DataParams {
                num_files: 8,
                num_workers: 4,
                dataset: String::new(),
                import_file: String::new(),
                import_url: String::new(),
                import_text: String::new(),
            },
            tok: TokParams {
                max_chars: 2_000_000_000,
                doc_cap: 10_000,
                vocab_size: 32768,
            },
            base: BaseParams {
                run: "dummy".into(),
                fp8: false,
                fp8_recipe: "tensorwise".into(),
                depth: 4,
                aspect_ratio: 64,
                head_dim: 128,
                max_seq_len: 512,
                window_pattern: "L".into(),
                num_iterations: 100,
                target_flops: -1.0,
                target_param_data_ratio: 12.0,
                device_batch_size: 1,
                total_batch_size: 512,
                embedding_lr: 0.3,
                unembedding_lr: 0.008,
                weight_decay: 0.28,
                matrix_lr: 0.02,
                scalar_lr: 0.5,
                warmup_steps: 40,
                warmdown_ratio: 0.65,
                final_lr_frac: 0.05,
                resume_from_step: -1,
                eval_every: 250,
                eval_tokens: 512,
                core_metric_every: -1,
                core_metric_max_per_task: 500,
                sample_every: -1,
                save_every: -1,
                model_tag: String::new(),
            },
            eval: BaseEvalParams {
                do_core: false,
                do_bpb: true,
                do_sample: true,
                model_tag: String::new(),
                step: -1,
                max_per_task: -1,
                device_batch_size: 1,
                split_tokens: 8_192,
            },
            sft: SftParams {
                run: "dummy".into(),
                model_tag: String::new(),
                model_step: -1,
                load_optimizer: true,
                num_iterations: 20,
                max_seq_len: 0,
                device_batch_size: 0,
                total_batch_size: 0,
                embedding_lr: 0.0,
                unembedding_lr: 0.0,
                matrix_lr: 0.0,
                init_lr_frac: 0.8,
                warmup_ratio: 0.0,
                warmdown_ratio: 0.5,
                final_lr_frac: 0.0,
                eval_every: 200,
                eval_tokens: 16_384,
                chatcore_every: -1,
                chatcore_max_cat: -1,
                chatcore_max_sample: 24,
                mmlu_epochs: 3,
                gsm8k_epochs: 4,
            },
            rl: RlParams {
                run: "dummy".into(),
                model_tag: String::new(),
                model_step: -1,
                num_epochs: 1,
                device_batch_size: 2,
                examples_per_step: 2,
                num_samples: 4,
                max_new_tokens: 64,
                temperature: 1.0,
                top_k: 50,
                embedding_lr: 0.2,
                unembedding_lr: 0.004,
                matrix_lr: 0.02,
                weight_decay: 0.0,
                init_lr_frac: 0.05,
                eval_every: 60,
                eval_examples: 8,
                save_every: 60,
            },
            chat_eval: ChatEvalParams {
                source: "sft".into(),
                task_name: "ARC-Easy".into(),
                temperature: 0.0,
                max_new_tokens: 64,
                num_samples: 1,
                top_k: 50,
                batch_size: 2,
                model_tag: String::new(),
                step: -1,
                max_problems: 20,
            },
            bench: BenchParams {
                source: "base".into(),
                model_tag: String::new(),
                step: -1,
                prompt_tokens: 512,
                decode_tokens: 32,
                batch_sizes: "1".into(),
                temperature: 0.0,
            },
            chat: ChatParams {
                source: "sft".into(),
                model_tag: String::new(),
                step: -1,
                temperature: 0.6,
                top_k: 50,
                max_tokens: 256,
            },
        }
    }
}

impl Params {
    /// 重置各阶段参数为默认值；环境项与当前对话模型保留不动
    pub fn reset_stages(&mut self) {
        let d = Params::default();
        // 数据集与导入来源不是脚本参数，重置时保留
        let (dataset, import_file, import_url, import_text) = (
            self.data.dataset.clone(),
            self.data.import_file.clone(),
            self.data.import_url.clone(),
            self.data.import_text.clone(),
        );
        self.data = d.data;
        self.data.dataset = dataset;
        self.data.import_file = import_file;
        self.data.import_url = import_url;
        self.data.import_text = import_text;
        self.tok = d.tok;
        self.base = d.base;
        self.eval = d.eval;
        self.sft = d.sft;
        self.rl = d.rl;
        self.chat_eval = d.chat_eval;
        self.bench = d.bench;
        self.chat.temperature = d.chat.temperature;
        self.chat.top_k = d.chat.top_k;
        self.chat.max_tokens = d.chat.max_tokens;
    }
}

// ============================================================================
// 参数注册表（单一配置源）：每个参数在这里登记 key / flag / 标签 / 中文名 / 说明 / 分组 / 控件类型，
// 界面、命令行和参数说明窗都从这里取值。
// ============================================================================

#[derive(Clone, Copy)]
pub enum Kind {
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
        max: f64,
        step: f64,
        decimals: usize,
    },
    /// 0..=1 的滑条
    Slider,
    Text {
        hint: &'static str,
    },
    Bool,
    /// 下拉选项 (值, 显示文案)
    Combo(&'static [(&'static str, &'static str)]),
}

pub struct ParamSpec {
    pub key: &'static str,
    /// 传给脚本的命令行参数名（如 "--depth"）；非 CLI 参数为空串
    pub flag: &'static str,
    /// 界面行左侧的短标签
    pub label: &'static str,
    /// 参数说明窗里的中文名
    pub cn: &'static str,
    /// 参数说明窗的分组标题
    pub group: &'static str,
    /// 中文说明
    pub desc: &'static str,
    pub kind: Kind,
}

const G_ENV: &str = "通用 / 环境";
const G_DATA: &str = "数据（python -m rustchat.dataset / scripts.prepare_dataset）";
const G_TOK: &str = "分词器（scripts.tok_train / scripts.tok_eval）";
const G_BASE1: &str = "预训练（scripts.base_train）· 模型结构";
const G_BASE2: &str = "预训练（scripts.base_train）· 预算、优化、评估";
const G_EVAL: &str = "基础评估（scripts.base_eval）";
const G_SFT: &str = "SFT（scripts.chat_sft）";
const G_RL: &str = "RL（scripts.chat_rl，GSM8K GRPO）";
const G_CE: &str = "对话评测（scripts.chat_eval）";
const G_BENCH: &str = "推理基准（scripts.infer_bench）";
const G_CHAT: &str = "对话（右侧聊天面板 · 常驻 bridge）";

const DEVICE_OPTS: &[(&str, &str)] = &[
    ("", "自动检测"),
    ("cpu", "cpu"),
    ("cuda", "cuda"),
    ("mps", "mps"),
];
const UV_EXTRA_OPTS: &[(&str, &str)] = &[
    ("cpu", "cpu（CPU 版 torch）"),
    ("gpu", "gpu（CUDA 12.8 版）"),
    ("", "不指定"),
];
const FP8_RECIPE_OPTS: &[(&str, &str)] = &[
    ("tensorwise", "tensorwise（更快，推荐）"),
    ("rowwise", "rowwise（更准，更慢）"),
];
const CE_SOURCE_OPTS: &[(&str, &str)] = &[("sft", "sft"), ("rl", "rl")];
const BENCH_SOURCE_OPTS: &[(&str, &str)] = &[("base", "base"), ("sft", "sft"), ("rl", "rl")];
const CHAT_SOURCE_OPTS: &[(&str, &str)] = &[("sft", "sft"), ("rl", "rl"), ("base", "base")];

macro_rules! p_int {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $min:expr, $max:expr, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Int { min: $min, max: $max },
        }
    };
}
macro_rules! p_float {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $step:expr, $min:expr, $max:expr, $dec:expr, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Float { min: $min, max: $max, step: $step, decimals: $dec },
        }
    };
}
macro_rules! p_slider {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Slider,
        }
    };
}
macro_rules! p_text {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $hint:literal, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Text { hint: $hint },
        }
    };
}
macro_rules! p_bool {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Bool,
        }
    };
}
macro_rules! p_combo {
    ($key:literal, $flag:literal, $label:literal, $cn:literal, $g:expr, $opts:expr, $desc:literal) => {
        ParamSpec {
            key: $key,
            flag: $flag,
            label: $label,
            cn: $cn,
            group: $g,
            desc: $desc,
            kind: Kind::Combo($opts),
        }
    };
}

pub static PARAM_SPECS: &[ParamSpec] = &[
    // ---------------- 通用 / 环境 ----------------
    p_text!("python_custom", "python", "python（留空用 .venv）", "Python 路径", G_ENV,
        "留空 = <rustChat>/.venv 里的 python，没有则用系统 python3",
        "手填 Python 解释器路径；留空自动用 <工程>/.venv 里的 python，没有则用系统 python3"),
    p_combo!("device", "--device-type", "device-type", "设备类型", G_ENV, DEVICE_OPTS,
        "cuda | cpu | mps，留空自动检测。base_train / base_eval / chat_sft / chat_rl / chat_eval / 对话桥会传；infer_bench 没有这个参数（固定要求 CUDA）"),
    p_combo!("uv_extra", "uv sync --extra", "uv sync --extra", "依赖版本", G_ENV, UV_EXTRA_OPTS,
        "cpu = CPU 版 PyTorch；gpu = CUDA 12.8 版；不指定 = 按 uv.lock 默认（仅「安装依赖」用）"),
    p_bool!("dev_group", "uv sync --group dev", "uv sync --group dev（开发依赖）", "开发依赖", G_ENV,
        "额外安装 dev 依赖组（ipykernel / matplotlib / pytest / python-dotenv）"),
    p_bool!("torch_compile_disable", "TORCH_COMPILE_DISABLE", "禁用 torch.compile（CPU / 无编译环境建议开启）", "禁用 torch.compile", G_ENV,
        "禁用 torch.compile（子进程带 TORCH_COMPILE_DISABLE=1 与 TORCHDYNAMO_DISABLE=1）；Windows 无 MSVC、CPU / mac 环境都建议开启"),

    // ---------------- 数据 ----------------
    p_int!("data.num_files", "-n", "num-files (-n)", "下载分片数", G_DATA, -1, 6543,
        "下载多少个训练 parquet 分片（每个约 500MB 级）；-1 = 全量 6542 片（官方默认，很占磁盘）；验证集分片恒取 6542。客户端默认 8 方便 quick 体验"),
    p_int!("data.num_workers", "-w", "num-workers (-w)", "并行下载数", G_DATA, 1, 16,
        "同时下载的 worker 数量"),

    // ---------------- 分词器 ----------------
    p_int!("tok.max_chars", "--max-chars", "max-chars", "最大字符数", G_TOK, 1_000_000, 10_000_000_000,
        "训练分词器时最多读多少字符，限制语料规模"),
    p_int!("tok.doc_cap", "--doc-cap", "doc-cap", "单文档上限", G_TOK, 100, 1_000_000,
        "单个文档最多贡献多少字符，超出截断"),
    p_int!("tok.vocab_size", "--vocab-size", "vocab-size", "词表大小", G_TOK, 256, 200_000,
        "BPE 词表大小；必须与预训练模型记录的词表一致才能加载"),

    // ---------------- 预训练 · 模型结构 ----------------
    p_text!("base.model_tag", "--model-tag", "model-tag", "模型标签", G_BASE1, "留空 = d{depth}",
        "checkpoint 目录名。训练时留空 = d{深度}（如 d4）；加载时留空 = 自动选最大的 tag"),
    p_int!("base.depth", "--depth", "depth", "层数", G_BASE1, 1, 64,
        "Transformer 层数；model_dim = depth × aspect_ratio 再对齐到 head_dim 的整数倍（官方默认 20，客户端默认 4 供 CPU 体验）"),
    p_int!("base.aspect_ratio", "--aspect-ratio", "aspect-ratio", "宽度倍率", G_BASE1, 8, 256,
        "model_dim = depth × aspect_ratio"),
    p_int!("base.head_dim", "--head-dim", "head-dim", "注意力头维度", G_BASE1, 16, 256,
        "每个注意力头的维度，num_heads = model_dim / head_dim"),
    p_int!("base.max_seq_len", "--max-seq-len", "max-seq-len", "上下文长度", G_BASE1, 64, 32768,
        "最大上下文 token 数；CPU 体验默认 512（官方默认 2048）"),
    p_text!("base.window_pattern", "--window-pattern", "window-pattern", "滑窗模式", G_BASE1, "L = 全上下文；或 SSSL 这类滑窗模式",
        "逐层滑窗模式：L = 全上下文，S = 半上下文，例如 SSSL（官方默认）；没有 FA3 时脚本建议用 L"),
    p_bool!("base.fp8", "--fp8", "fp8（需 H100+，CPU 自动忽略）", "FP8 训练", G_BASE1,
        "开启 FP8 训练（需 H100+）；CPU/CUDA 不满足时脚本会警告并忽略"),
    p_combo!("base.fp8_recipe", "--fp8-recipe", "fp8-recipe", "FP8 缩放方案", G_BASE1, FP8_RECIPE_OPTS,
        "tensorwise（更快，推荐）或 rowwise（更准但更慢）"),

    // ---------------- 预训练 · 预算、优化、评估 ----------------
    p_text!("base.run", "--run", "run（wandb）", "wandb 运行名", G_BASE2, "dummy = 关闭 wandb",
        "训练脚本通用：dummy = 不启用 wandb 记录（本机默认）；填别的名字需要已登录 wandb"),
    p_int!("base.num_iterations", "--num-iterations", "num-iterations", "训练步数", G_BASE2, 1, 10_000_000,
        "显式优化步数；>0 时优先级最高，覆盖下面两个自动预算"),
    p_float!("base.target_flops", "--target-flops", "target-flops", "目标 FLOPs", G_BASE2, 1e12, -1.0, 1e21, 0,
        "按目标 FLOPs 自动算步数；-1 关闭（需 num-iterations <= 0 才生效）"),
    p_float!("base.target_param_data_ratio", "--target-param-data-ratio", "target-param-data-ratio", "参数数据比", G_BASE2, 0.5, -1.0, 1000.0, 2,
        "按 数据 token / 参数 比例自动算步数（Chinchilla≈20；-1 关闭）"),
    p_int!("base.resume_from_step", "--resume-from-step", "resume-from-step", "断点续训", G_BASE2, -1, 10_000_000,
        "从该步恢复训练（加载模型 + 优化器 + dataloader 状态）；-1 = 不恢复"),
    p_int!("base.eval_every", "--eval-every", "eval-every", "评估间隔", G_BASE2, -1, 1_000_000,
        "每隔 N 步评估 val bpb（<=0 关闭；最后一步总会评估）；评估 token 数见 eval-tokens"),
    p_int!("base.eval_tokens", "--eval-tokens", "eval-tokens", "评估 token 数", G_BASE2, 1, 100_000_000,
        "验证评估总共跑多少 token（按 micro-batch 向上取整）；客户端默认 512 只为快速体验（官方默认 41943040）"),
    p_int!("base.core_metric_every", "--core-metric-every", "core-metric-every", "CORE 间隔", G_BASE2, -1, 1_000_000,
        "每隔 N 步评估 CORE 指标（<=0 关闭；官方默认 2000 非常耗时，还会下载 eval_bundle）"),
    p_int!("base.core_metric_max_per_task", "--core-metric-max-per-task", "core-metric-max-per-task", "CORE 每题数", G_BASE2, 1, 100_000,
        "CORE 每个任务的样本上限"),
    p_int!("base.sample_every", "--sample-every", "sample-every", "采样间隔", G_BASE2, -1, 1_000_000,
        "每隔 N 步用固定提示词采样打印（<=0 关闭；官方默认 2000）"),
    p_int!("base.save_every", "--save-every", "save-every", "保存间隔", G_BASE2, -1, 1_000_000,
        "每隔 N 步保存 checkpoint（<=0 仅最后一步保存）"),
    p_int!("base.device_batch_size", "--device-batch-size", "device-batch-size", "单设备批大小", G_BASE2, 1, 512,
        "每次前向/反向的序列条数；显存不够就从 16/8/4 往下减（官方默认 32，客户端默认 1）"),
    p_int!("base.total_batch_size", "--total-batch-size", "total-batch-size", "总批 token 数", G_BASE2, 1, 100_000_000,
        "一次优化步的总 token 数，必须是 device-batch-size × max-seq-len 的整数倍（否则脚本 assert；官方默认 -1 自动）"),
    p_float!("base.embedding_lr", "--embedding-lr", "embedding-lr", "embedding 学习率", G_BASE2, 0.01, 0.0, 10.0, 4,
        "token embedding 参数学习率（Adam）"),
    p_float!("base.unembedding_lr", "--unembedding-lr", "unembedding-lr", "unembedding 学习率", G_BASE2, 0.001, 0.0, 10.0, 4,
        "输出层 unembedding 参数学习率（Adam）"),
    p_float!("base.weight_decay", "--weight-decay", "weight-decay", "权重衰减", G_BASE2, 0.01, 0.0, 1.0, 2,
        "Muon 矩阵参数的谨慎权重衰减"),
    p_float!("base.matrix_lr", "--matrix-lr", "matrix-lr", "矩阵学习率", G_BASE2, 0.001, 0.0, 10.0, 4,
        "矩阵参数学习率（Muon 优化器）"),
    p_float!("base.scalar_lr", "--scalar-lr", "scalar-lr", "标量学习率", G_BASE2, 0.01, 0.0, 10.0, 4,
        "标量参数（resid_lambdas / x0_lambdas）学习率"),
    p_int!("base.warmup_steps", "--warmup-steps", "warmup-steps", "预热步数", G_BASE2, 0, 1_000_000,
        "学习率线性预热步数"),
    p_slider!("base.warmdown_ratio", "--warmdown-ratio", "warmdown-ratio", "下降占比", G_BASE2,
        "学习率线性下降阶段占总步数的比例"),
    p_slider!("base.final_lr_frac", "--final-lr-frac", "final-lr-frac", "末期学习率比例", G_BASE2,
        "训练结束时的学习率占初始学习率的比例"),

    // ---------------- 基础评估 ----------------
    p_bool!("eval.do_core", "--eval", "core（CORE 指标，需下载 eval_bundle，较慢）", "core 模式", G_EVAL,
        "core = ICL 任务 CORE 指标（会下载 eval_bundle）；三种模式至少勾一种"),
    p_bool!("eval.do_bpb", "--eval", "bpb（train/val bits per byte）", "bpb 模式", G_EVAL,
        "bpb = train/val 的 bits per byte"),
    p_bool!("eval.do_sample", "--eval", "sample（打印采样文本）", "sample 模式", G_EVAL,
        "sample = 打印采样文本"),
    p_text!("eval.model_tag", "--model-tag", "model-tag", "模型标签", G_EVAL, "留空 = 自动选最大 base tag",
        "从哪个 base checkpoint 评估（留空 = 自动选最大 tag）"),
    p_int!("eval.step", "--step", "step（-1=最新）", "加载步数", G_EVAL, -1, 1_000_000,
        "指定加载哪个 step 的 checkpoint；负数 = 加载最后一步"),
    p_int!("eval.max_per_task", "--max-per-task", "max-per-task", "CORE 每题数", G_EVAL, -1, 100_000,
        "CORE 每个任务最多评多少条（-1 = 全部）"),
    p_int!("eval.device_batch_size", "--device-batch-size", "device-batch-size", "评估批大小", G_EVAL, 1, 512,
        "BPB 评估的批大小（官方默认 32）"),
    p_int!("eval.split_tokens", "--split-tokens", "split-tokens", "评估 token 数", G_EVAL, 512, 100_000_000,
        "BPB 在 train / val 上各评估多少 token（会自动对齐到 batch×seq_len 的整数倍；官方默认 20971520）"),

    // ---------------- SFT ----------------
    p_text!("sft.run", "--run", "run（wandb）", "wandb 运行名", G_SFT, "dummy = 关闭 wandb",
        "训练脚本通用：dummy = 不启用 wandb 记录"),
    p_text!("sft.model_tag", "--model-tag", "model-tag", "base 来源 tag", G_SFT, "留空 = 自动选最大 base tag",
        "从哪个 base checkpoint 加载（留空 = 自动选最大 tag）"),
    p_int!("sft.model_step", "--model-step", "model-step（-1=最新）", "base 步数", G_SFT, -1, 1_000_000,
        "从哪个 step 的 base checkpoint 加载；负数或省略 = 最后一步"),
    p_bool!("sft.load_optimizer", "--load-optimizer", "load-optimizer（加载 base 优化器动量）", "加载优化器", G_SFT,
        "是否从 base checkpoint 加载优化器动量缓冲（学习率会重置为 SFT 的）"),
    p_int!("sft.num_iterations", "--num-iterations", "num-iterations", "SFT 步数", G_SFT, -1, 1_000_000,
        "SFT 迭代步数；注意按 micro-batch 计数（每取一批数据 +1），不是优化步（官方默认 -1 跑完整 epoch）"),
    p_int!("sft.max_seq_len", "--max-seq-len", "max-seq-len（0=继承）", "上下文长度", G_SFT, 0, 32768,
        "0 = 继承预训练 checkpoint 的值"),
    p_int!("sft.device_batch_size", "--device-batch-size", "device-batch-size（0=继承）", "单设备批大小", G_SFT, 0, 512,
        "0 = 继承预训练 checkpoint 的值"),
    p_int!("sft.total_batch_size", "--total-batch-size", "total-batch-size（0=继承）", "总批 token 数", G_SFT, 0, 100_000_000,
        "0 = 继承预训练 checkpoint 的值；必须是 device-batch-size × max-seq-len 整数倍"),
    p_int!("sft.mmlu_epochs", "--mmlu-epochs", "mmlu-epochs", "MMLU 轮数", G_SFT, 0, 100,
        "SFT 训练混合数据里 MMLU 重复几轮（教选择题格式）"),
    p_int!("sft.gsm8k_epochs", "--gsm8k-epochs", "gsm8k-epochs", "GSM8K 轮数", G_SFT, 0, 100,
        "GSM8K 重复几轮（教数学与工具调用）"),
    p_float!("sft.embedding_lr", "--embedding-lr", "embedding-lr", "embedding 学习率", G_SFT, 0.001, 0.0, 10.0, 4,
        "0 = 继承预训练用户的配置"),
    p_float!("sft.unembedding_lr", "--unembedding-lr", "unembedding-lr", "unembedding 学习率", G_SFT, 0.001, 0.0, 10.0, 4,
        "0 = 继承预训练用户的配置"),
    p_float!("sft.matrix_lr", "--matrix-lr", "matrix-lr", "矩阵学习率", G_SFT, 0.001, 0.0, 10.0, 4,
        "0 = 继承预训练用户的配置"),
    p_float!("sft.init_lr_frac", "--init-lr-frac", "init-lr-frac", "初始学习率比例", G_SFT, 0.01, 0.0, 1.0, 2,
        "SFT 初始学习率相对 base 学习率的比例"),
    p_slider!("sft.warmup_ratio", "--warmup-ratio", "warmup-ratio", "预热占比", G_SFT,
        "学习率预热阶段占总进度的比例"),
    p_slider!("sft.warmdown_ratio", "--warmdown-ratio", "warmdown-ratio", "下降占比", G_SFT,
        "学习率下降阶段占总进度的比例"),
    p_slider!("sft.final_lr_frac", "--final-lr-frac", "final-lr-frac", "末期学习率比例", G_SFT,
        "末期学习率占初始学习率的比例"),
    p_int!("sft.eval_every", "--eval-every", "eval-every", "评估间隔", G_SFT, -1, 1_000_000,
        "每隔 N 步评估 val bpb（<=0 关闭周期评估；最后一步总会评估）"),
    p_int!("sft.eval_tokens", "--eval-tokens", "eval-tokens", "评估 token 数", G_SFT, 1, 100_000_000,
        "验证评估的总 token 数；客户端默认 16384 降低 CPU 等待（官方默认 20971520）"),
    p_int!("sft.chatcore_every", "--chatcore-every", "chatcore-every", "ChatCORE 间隔", G_SFT, -1, 1_000_000,
        "每隔 N 步评估 ChatCORE（<=0 关闭；官方默认 200 且最后一步必触发，CPU 上很慢）"),
    p_int!("sft.chatcore_max_cat", "--chatcore-max-cat", "chatcore-max-cat", "分类题上限", G_SFT, -1, 100_000,
        "ChatCORE 分类任务（ARC / MMLU）每题上限，-1 = 不限"),
    p_int!("sft.chatcore_max_sample", "--chatcore-max-sample", "chatcore-max-sample", "生成题上限", G_SFT, -1, 100_000,
        "ChatCORE 生成任务（GSM8K / HumanEval）每题上限"),

    // ---------------- RL ----------------
    p_text!("rl.run", "--run", "run（wandb）", "wandb 运行名", G_RL, "dummy = 关闭 wandb",
        "训练脚本通用：dummy = 不启用 wandb 记录"),
    p_text!("rl.model_tag", "--model-tag", "model-tag", "sft 来源 tag", G_RL, "留空 = 自动选最大 sft tag",
        "从哪个 sft checkpoint 加载（留空 = 自动选最大 tag）"),
    p_int!("rl.model_step", "--model-step", "model-step（-1=最新）", "sft 步数", G_RL, -1, 1_000_000,
        "从哪个 step 的 sft checkpoint 加载；负数或省略 = 最后一步"),
    p_int!("rl.num_epochs", "--num-epochs", "num-epochs", "训练轮数", G_RL, 1, 100,
        "在 GSM8K 训练集上循环多少轮"),
    p_int!("rl.device_batch_size", "--device-batch-size", "device-batch-size", "采样批大小", G_RL, 1, 512,
        "单次前向 / 采样的最大批大小；num-samples 必须是它的整数倍（官方默认 8）"),
    p_int!("rl.examples_per_step", "--examples-per-step", "examples-per-step", "每步题数", G_RL, 1, 10_000,
        "每个优化步用几道题；总步数 = GSM8K 题数 / examples-per-step × num-epochs（官方默认 16）"),
    p_int!("rl.num_samples", "--num-samples", "num-samples", "每题采样数", G_RL, 1, 1024,
        "每道题采样几个回答来计算 GRPO 优势（官方默认 16）"),
    p_int!("rl.max_new_tokens", "--max-new-tokens", "max-new-tokens", "采样长度", G_RL, 1, 8192,
        "每个回答最多生成多少 token（官方默认 256）"),
    p_float!("rl.temperature", "--temperature", "temperature", "采样温度", G_RL, 0.05, 0.0, 2.0, 2,
        "采样温度"),
    p_int!("rl.top_k", "--top-k", "top-k（0=关闭）", "top-k", G_RL, 0, 5000,
        "top-k 采样（0 = 关闭）"),
    p_float!("rl.embedding_lr", "--embedding-lr", "embedding-lr", "embedding 学习率", G_RL, 0.001, 0.0, 10.0, 4,
        "embedding 参数学习率（Adam）"),
    p_float!("rl.unembedding_lr", "--unembedding-lr", "unembedding-lr", "unembedding 学习率", G_RL, 0.001, 0.0, 10.0, 4,
        "unembedding 参数学习率（Adam）"),
    p_float!("rl.matrix_lr", "--matrix-lr", "matrix-lr", "矩阵学习率", G_RL, 0.001, 0.0, 10.0, 4,
        "矩阵参数学习率（Muon）"),
    p_float!("rl.weight_decay", "--weight-decay", "weight-decay", "权重衰减", G_RL, 0.01, 0.0, 1.0, 2,
        "embedding / unembedding 的权重衰减"),
    p_float!("rl.init_lr_frac", "--init-lr-frac", "init-lr-frac", "初始学习率比例", G_RL, 0.01, 0.0, 1.0, 2,
        "RL 初始学习率相对 base 学习率的比例"),
    p_int!("rl.eval_every", "--eval-every", "eval-every", "评估间隔", G_RL, 0, 1_000_000,
        "每隔 N 步评估 pass@k"),
    p_int!("rl.eval_examples", "--eval-examples", "eval-examples", "评估题数", G_RL, 1, 100_000,
        "pass@k 评估用多少道题；客户端默认 8 降低 CPU 等待（官方默认 400）"),
    p_int!("rl.save_every", "--save-every", "save-every", "保存间隔", G_RL, 0, 1_000_000,
        "每隔 N 步保存 checkpoint 到 chatrl_checkpoints/<tag>"),

    // ---------------- 对话评测 ----------------
    p_combo!("chat_eval.source", "-i", "source (-i)", "模型来源", G_CE, CE_SOURCE_OPTS, "sft | rl"),
    p_text!("chat_eval.task_name", "-a", "task-name (-a)", "评测任务", G_CE,
        "留空=全部；多个用 | 分隔，如 ARC-Easy|MMLU",
        "可选 ARC-Easy | ARC-Challenge | MMLU | GSM8K | HumanEval；多个用 | 分隔；留空 = 全部任务"),
    p_float!("chat_eval.temperature", "-t", "temperature (-t)", "采样温度", G_CE, 0.05, 0.0, 2.0, 2,
        "0 = 贪心（分类题走 logits argmax，不用采样）"),
    p_int!("chat_eval.max_new_tokens", "-m", "max-new-tokens (-m)", "生成长度", G_CE, 1, 8192,
        "生成任务（GSM8K / HumanEval）每个回答最多多少 token（官方默认 512）"),
    p_int!("chat_eval.num_samples", "-n", "num-samples (-n)", "每题采样数", G_CE, 1, 64,
        "生成任务每题采样几个回答，任意一个对即算通过"),
    p_int!("chat_eval.top_k", "-k", "top-k (-k)", "top-k", G_CE, 0, 5000, "top-k 采样"),
    p_int!("chat_eval.batch_size", "-b", "batch-size (-b)", "分类批大小", G_CE, 1, 512,
        "分类任务（ARC-Easy / ARC-Challenge / MMLU）的批大小（官方默认 8）"),
    p_text!("chat_eval.model_tag", "-g", "model-tag (-g)", "模型标签", G_CE, "留空 = 自动选最大 tag",
        "留空 = 自动选最大 tag"),
    p_int!("chat_eval.step", "-s", "step (-s, -1=最新)", "加载步数", G_CE, -1, 1_000_000,
        "负数或省略 = 最后一步"),
    p_int!("chat_eval.max_problems", "-x", "max-problems (-x)", "最多题数", G_CE, -1, 100_000,
        "最多评测多少道题；<=0 或留空 = 全部（客户端默认 20 便于快速体验）"),

    // ---------------- 推理基准 ----------------
    p_combo!("bench.source", "-i", "source (-i)", "模型来源", G_BENCH, BENCH_SOURCE_OPTS, "base | sft | rl"),
    p_text!("bench.model_tag", "-g", "model-tag (-g)", "模型标签", G_BENCH, "留空 = 自动选最大 tag",
        "留空 = 自动选最大 tag"),
    p_int!("bench.step", "-s", "step (-s, -1=最新)", "加载步数", G_BENCH, -1, 1_000_000,
        "负数或省略 = 最后一步"),
    p_int!("bench.prompt_tokens", "--prompt-tokens", "prompt-tokens", "prompt 长度", G_BENCH, 1, 32768,
        "prefill 阶段的提示词 token 数（官方默认 2048）"),
    p_int!("bench.decode_tokens", "--decode-tokens", "decode-tokens", "decode 长度", G_BENCH, 1, 8192,
        "每行解码生成多少个 token（官方默认 256）"),
    p_text!("bench.batch_sizes", "--batch-sizes", "batch-sizes", "批大小列表", G_BENCH, "逗号分隔，如 1,8,32,128",
        "逗号分隔的 decode 批大小扫描列表（官方默认 1,8,32,128）"),
    p_float!("bench.temperature", "-t", "temperature (-t)", "采样温度", G_BENCH, 0.05, 0.0, 2.0, 2, "0 = 贪心"),

    // ---------------- 对话面板 ----------------
    p_combo!("chat.source", "", "source", "模型来源", G_CHAT, CHAT_SOURCE_OPTS,
        "sft / rl / base 都可以（按对话格式训练的 sft/rl 效果最好）"),
    p_text!("chat.model_tag", "", "model-tag", "模型与步数", G_CHAT, "留空 = 自动选",
        "选模型后可指定具体 step；点「加载模型」才真正启动 bridge 并加载 checkpoint"),
    p_int!("chat.step", "", "step", "加载步数", G_CHAT, -1, 1_000_000, "-1 = 最新一步"),
    p_float!("chat.temperature", "", "temperature", "采样温度", G_CHAT, 0.05, 0.0, 1.5, 2,
        "0 = 贪心（稳定但可能重复）；0.6~0.9 更活泼；越高越容易胡说"),
    p_int!("chat.top_k", "", "top_k", "top-k", G_CHAT, 1, 5000,
        "只从概率最高的 K 个 token 里采样"),
    p_int!("chat.max_tokens", "", "max_tokens", "单轮生成长度", G_CHAT, 16, 2048,
        "每轮回复最多生成多少 token；到上限会被截断并在上下文里补上 assistant_end"),
];

/// 非参数类补充说明：(分组标题, 名称, 中文名, 说明)
pub static EXTRA_HELP: &[(&str, &str, &str, &str)] = &[
    (G_ENV, "RUSTCHAT_BASE_DIR", "缓存根目录",
        "所有数据分片 / 分词器 / eval_bundle / checkpoint 的根目录，子进程通过 RUSTCHAT_BASE_DIR 传入；在「工作区」页切换"),
    (G_DATA, "RUSTCHAT_DATASET", "当前数据集",
        "非空 = 使用 <工作区>/datasets/<名字> 的分片，词表也按 <工作区>/tokenizer/<名字> 隔离；所有 Python 子进程统一带上；训练得到的 checkpoint meta 会记录它，评估/对话自动对齐"),
    (G_DATA, "prepare_dataset", "导入数据集",
        "把文本文件（本地路径或 http(s) 链接）或粘贴文本转成 parquet 分片（shard_00000 train / shard_00001 val）、input.txt、meta.json，写到 datasets/<名字>"),
    (G_DATA, "命名规则", "数据集名",
        "文件 = 文件名_内容sha256前6位（如 三国演义_48922a）；粘贴文本 = 文本_内容sha256前6位（如 文本_487b56）；下拉框可选，自定义项行尾 × 可删除（同时删对应词表）"),
    (G_TOK, "tok_eval", "分词器评测",
        "不需要命令行参数：需已有数据分片和 tokenizer，评估分词器压缩率 / 往返编解码"),
    (G_EVAL, "CSV 输出", "CORE 结果",
        "勾选 core 后，每个任务的准确率与 CORE 总分写到 <工作区>/base_eval/base_model_<step>.csv"),
    (G_BENCH, "限制", "仅 CUDA GPU",
        "脚本内 assert device_type == 'cuda'（要测 TTFT、显存、带宽），没有 device-type 参数；CPU 机器会直接失败"),
    (G_CHAT, "上下文", "多轮对话记忆",
        "按 scripts/chat_cli.py 相同拼法保存 [bos] + 历史轮次；点「清空对话」发送 clear 重置上下文"),
    (G_CHAT, "assistant_end", "回复结束符",
        "生成到 <|assistant_end|> 立即结束不输出该符号；生成异常会清空上下文并回到干净状态"),
    (G_CHAT, "bridge 协议", "JSON lines",
        "bridge/rustchat_bridge.py：stdout 一行一个 JSON（status/ready/token/done/error），stdin 收 chat/clear/quit 命令；加载日志走 stderr"),
];

/// 取注册表里某个参数的元数据（未注册直接 panic）
pub fn spec(key: &str) -> &'static ParamSpec {
    PARAM_SPECS
        .iter()
        .find(|s| s.key == key)
        .unwrap_or_else(|| panic!("未注册的参数 key：{key}（请加到 params.rs 的 PARAM_SPECS）"))
}

/// 该参数对应的命令行 flag
pub fn cli_flag(key: &str) -> &'static str {
    spec(key).flag
}

/// 默认值的显示文案（参数说明窗用）
pub fn default_str(p: &Params, key: &str) -> String {
    fn yn(b: bool) -> String {
        if b { "开启".into() } else { "关闭".into() }
    }
    fn or_empty(s: &str, empty_txt: &str) -> String {
        if s.trim().is_empty() { empty_txt.into() } else { s.to_string() }
    }
    match key {
        "python_custom" => or_empty(&p.python_custom, "留空（自动用 .venv）"),
        "device" => or_empty(&p.device, "自动检测"),
        "uv_extra" => or_empty(&p.uv_extra, "不指定"),
        "dev_group" => yn(p.dev_group),
        "torch_compile_disable" => if p.torch_compile_disable { "1（开启）".into() } else { "0（关闭）".into() },
        "data.num_files" => p.data.num_files.to_string(),
        "data.num_workers" => p.data.num_workers.to_string(),
        "tok.max_chars" => p.tok.max_chars.to_string(),
        "tok.doc_cap" => p.tok.doc_cap.to_string(),
        "tok.vocab_size" => p.tok.vocab_size.to_string(),
        "base.model_tag" => or_empty(&p.base.model_tag, "留空"),
        "base.depth" => p.base.depth.to_string(),
        "base.aspect_ratio" => p.base.aspect_ratio.to_string(),
        "base.head_dim" => p.base.head_dim.to_string(),
        "base.max_seq_len" => p.base.max_seq_len.to_string(),
        "base.window_pattern" => p.base.window_pattern.clone(),
        "base.fp8" => yn(p.base.fp8),
        "base.fp8_recipe" => p.base.fp8_recipe.clone(),
        "base.run" => p.base.run.clone(),
        "base.num_iterations" => p.base.num_iterations.to_string(),
        "base.target_flops" => p.base.target_flops.to_string(),
        "base.target_param_data_ratio" => p.base.target_param_data_ratio.to_string(),
        "base.resume_from_step" => p.base.resume_from_step.to_string(),
        "base.eval_every" => p.base.eval_every.to_string(),
        "base.eval_tokens" => p.base.eval_tokens.to_string(),
        "base.core_metric_every" => p.base.core_metric_every.to_string(),
        "base.core_metric_max_per_task" => p.base.core_metric_max_per_task.to_string(),
        "base.sample_every" => p.base.sample_every.to_string(),
        "base.save_every" => p.base.save_every.to_string(),
        "base.device_batch_size" => p.base.device_batch_size.to_string(),
        "base.total_batch_size" => p.base.total_batch_size.to_string(),
        "base.embedding_lr" => p.base.embedding_lr.to_string(),
        "base.unembedding_lr" => p.base.unembedding_lr.to_string(),
        "base.weight_decay" => p.base.weight_decay.to_string(),
        "base.matrix_lr" => p.base.matrix_lr.to_string(),
        "base.scalar_lr" => p.base.scalar_lr.to_string(),
        "base.warmup_steps" => p.base.warmup_steps.to_string(),
        "base.warmdown_ratio" => p.base.warmdown_ratio.to_string(),
        "base.final_lr_frac" => p.base.final_lr_frac.to_string(),
        "eval.do_core" => yn(p.eval.do_core),
        "eval.do_bpb" => yn(p.eval.do_bpb),
        "eval.do_sample" => yn(p.eval.do_sample),
        "eval.model_tag" => or_empty(&p.eval.model_tag, "留空"),
        "eval.step" => p.eval.step.to_string(),
        "eval.max_per_task" => p.eval.max_per_task.to_string(),
        "eval.device_batch_size" => p.eval.device_batch_size.to_string(),
        "eval.split_tokens" => p.eval.split_tokens.to_string(),
        "sft.run" => p.sft.run.clone(),
        "sft.model_tag" => or_empty(&p.sft.model_tag, "留空"),
        "sft.model_step" => p.sft.model_step.to_string(),
        "sft.load_optimizer" => if p.sft.load_optimizer { "1（是）".into() } else { "0（否）".into() },
        "sft.num_iterations" => p.sft.num_iterations.to_string(),
        "sft.max_seq_len" => p.sft.max_seq_len.to_string(),
        "sft.device_batch_size" => p.sft.device_batch_size.to_string(),
        "sft.total_batch_size" => p.sft.total_batch_size.to_string(),
        "sft.mmlu_epochs" => p.sft.mmlu_epochs.to_string(),
        "sft.gsm8k_epochs" => p.sft.gsm8k_epochs.to_string(),
        "sft.embedding_lr" => p.sft.embedding_lr.to_string(),
        "sft.unembedding_lr" => p.sft.unembedding_lr.to_string(),
        "sft.matrix_lr" => p.sft.matrix_lr.to_string(),
        "sft.init_lr_frac" => p.sft.init_lr_frac.to_string(),
        "sft.warmup_ratio" => p.sft.warmup_ratio.to_string(),
        "sft.warmdown_ratio" => p.sft.warmdown_ratio.to_string(),
        "sft.final_lr_frac" => p.sft.final_lr_frac.to_string(),
        "sft.eval_every" => p.sft.eval_every.to_string(),
        "sft.eval_tokens" => p.sft.eval_tokens.to_string(),
        "sft.chatcore_every" => p.sft.chatcore_every.to_string(),
        "sft.chatcore_max_cat" => p.sft.chatcore_max_cat.to_string(),
        "sft.chatcore_max_sample" => p.sft.chatcore_max_sample.to_string(),
        "rl.run" => p.rl.run.clone(),
        "rl.model_tag" => or_empty(&p.rl.model_tag, "留空"),
        "rl.model_step" => p.rl.model_step.to_string(),
        "rl.num_epochs" => p.rl.num_epochs.to_string(),
        "rl.device_batch_size" => p.rl.device_batch_size.to_string(),
        "rl.examples_per_step" => p.rl.examples_per_step.to_string(),
        "rl.num_samples" => p.rl.num_samples.to_string(),
        "rl.max_new_tokens" => p.rl.max_new_tokens.to_string(),
        "rl.temperature" => p.rl.temperature.to_string(),
        "rl.top_k" => p.rl.top_k.to_string(),
        "rl.embedding_lr" => p.rl.embedding_lr.to_string(),
        "rl.unembedding_lr" => p.rl.unembedding_lr.to_string(),
        "rl.matrix_lr" => p.rl.matrix_lr.to_string(),
        "rl.weight_decay" => p.rl.weight_decay.to_string(),
        "rl.init_lr_frac" => p.rl.init_lr_frac.to_string(),
        "rl.eval_every" => p.rl.eval_every.to_string(),
        "rl.eval_examples" => p.rl.eval_examples.to_string(),
        "rl.save_every" => p.rl.save_every.to_string(),
        "chat_eval.source" => p.chat_eval.source.clone(),
        "chat_eval.task_name" => or_empty(&p.chat_eval.task_name, "留空（全部任务）"),
        "chat_eval.temperature" => p.chat_eval.temperature.to_string(),
        "chat_eval.max_new_tokens" => p.chat_eval.max_new_tokens.to_string(),
        "chat_eval.num_samples" => p.chat_eval.num_samples.to_string(),
        "chat_eval.top_k" => p.chat_eval.top_k.to_string(),
        "chat_eval.batch_size" => p.chat_eval.batch_size.to_string(),
        "chat_eval.model_tag" => or_empty(&p.chat_eval.model_tag, "留空"),
        "chat_eval.step" => p.chat_eval.step.to_string(),
        "chat_eval.max_problems" => p.chat_eval.max_problems.to_string(),
        "bench.source" => p.bench.source.clone(),
        "bench.model_tag" => or_empty(&p.bench.model_tag, "留空"),
        "bench.step" => p.bench.step.to_string(),
        "bench.prompt_tokens" => p.bench.prompt_tokens.to_string(),
        "bench.decode_tokens" => p.bench.decode_tokens.to_string(),
        "bench.batch_sizes" => p.bench.batch_sizes.clone(),
        "bench.temperature" => p.bench.temperature.to_string(),
        "chat.source" => p.chat.source.clone(),
        "chat.model_tag" => or_empty(&p.chat.model_tag, "留空"),
        "chat.step" => p.chat.step.to_string(),
        "chat.temperature" => p.chat.temperature.to_string(),
        "chat.top_k" => p.chat.top_k.to_string(),
        "chat.max_tokens" => p.chat.max_tokens.to_string(),
        _ => panic!("default_str 未覆盖 key：{key}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_consistent() {
        // key 唯一
        let mut keys: Vec<&str> = PARAM_SPECS.iter().map(|s| s.key).collect();
        let n = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), n, "PARAM_SPECS 里有重复的 key");
        // 每个参数都能取到默认值，且必填字段非空
        let p = Params::default();
        for s in PARAM_SPECS {
            assert!(!s.key.is_empty() && !s.label.is_empty() && !s.cn.is_empty(), "空字段：{}", s.key);
            assert!(!s.desc.is_empty(), "缺少说明：{}", s.key);
            let _ = default_str(&p, s.key);
        }
    }
}
