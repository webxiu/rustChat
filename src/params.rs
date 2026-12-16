//! params.rs —— rustChat 全部脚本参数（默认值只写在 `Params::default` 这一处）
//!
//! 字段名对应各脚本的 argparse 参数名（去掉 -- 前缀），界面表单、参数说明窗里的
//! 参考值、子进程命令行全部从这一份结构取值，避免默认值散落多处。
//! 数值统一用 i64 / f64：脚本里大量 `-1 = 关闭/自动/最新` 的哨兵值，i64 不用绕无符号。
//! 默认值按本机（CPU、无 MSVC）能直接跑通的「小模型快速体验」设置，
//! 与脚本官方默认的差异写在参数说明里。

#[derive(Clone)]
pub struct DataParams {
    pub num_files: i64,
    pub num_workers: i64,
    /// 当前选中的数据集："" = 官方 ClimbMix，其余 = base_dir/datasets/<name>
    pub dataset: String,
    /// 数据页「训练文件」路径（导入数据集用）
    pub import_file: String,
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
    /// 0 = 继承预训练 checkpoint（脚本里 None）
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
    /// 自定义 python；留空 = rustChat\\.venv\\Scripts\\python.exe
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
            // Windows 没有 MSVC cl.exe 时 torch.compile 会直接报 InductorError
            torch_compile_disable: true,

            data: DataParams {
                num_files: 8,
                num_workers: 4,
                dataset: String::new(),
                import_file: String::new(),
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
    /// 重置各阶段参数为默认值；工程目录、设备、依赖选项这些环境项不动，
    /// 当前选中的对话模型也不动（重新挑模型不方便）
    pub fn reset_stages(&mut self) {
        let d = Params::default();
        // 当前数据集、训练文件、粘贴文本不是脚本参数，重置时不动（与 rustGPT 一致）
        let (dataset, import_file, import_text) = (
            self.data.dataset.clone(),
            self.data.import_file.clone(),
            self.data.import_text.clone(),
        );
        self.data = d.data;
        self.data.dataset = dataset;
        self.data.import_file = import_file;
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
