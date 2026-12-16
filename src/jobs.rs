//! jobs.rs —— 把「阶段 + 参数」翻译成脚本命令行，并用子进程流式执行
//!
//! RustChat 不重写训练器：每个阶段就是一条 `python -u -m scripts.xxx ...` 或 `uv sync ...`。
//! 子进程 stdout/stderr 逐行读取，进度行（`step N/T | loss: X` 等）解析成 Progress，
//! 界面拿它更新进度条和 loss 曲线；取消标志命中时直接 kill 子进程。

use crate::params::Params;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Install,
    Data,
    DataImport,
    TokTrain,
    TokEval,
    BaseTrain,
    BaseEval,
    Sft,
    Rl,
    ChatEval,
    Bench,
}

impl Stage {
    /// 日志与完成提示用的短名字
    pub fn label(self) -> &'static str {
        match self {
            Stage::Install => "安装依赖",
            Stage::Data => "下载数据",
            Stage::DataImport => "导入数据集",
            Stage::TokTrain => "训练分词器",
            Stage::TokEval => "评测分词器",
            Stage::BaseTrain => "预训练",
            Stage::BaseEval => "基础评估",
            Stage::Sft => "SFT 微调",
            Stage::Rl => "RL 强化学习",
            Stage::ChatEval => "对话评测",
            Stage::Bench => "推理基准",
        }
    }

    /// 顶栏状态药丸里「正在做什么」
    pub fn busy_label(self) -> &'static str {
        match self {
            Stage::Install => "安装依赖中",
            Stage::Data => "下载数据中",
            Stage::DataImport => "导入数据集中",
            Stage::TokTrain => "训练分词器中",
            Stage::TokEval => "评测分词器中",
            Stage::BaseTrain => "预训练中",
            Stage::BaseEval => "基础评估中",
            Stage::Sft => "SFT 微调中",
            Stage::Rl => "RL 强化学习中",
            Stage::ChatEval => "对话评测中",
            Stage::Bench => "推理基准中",
        }
    }

    /// 会输出 step/loss 进度、需要清空旧曲线的阶段
    pub fn has_curve(self) -> bool {
        matches!(self, Stage::BaseTrain | Stage::Sft | Stage::Rl)
    }
}

/// 一次子进程需要的环境路径
pub struct EnvPaths {
    pub project_dir: PathBuf,
    pub base_dir: PathBuf,
    pub python: PathBuf,
}

#[derive(Clone)]
pub struct RunSpec {
    pub stage: Stage,
    pub program: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub envs: Vec<(String, String)>,
    /// 日志里展示的完整命令
    pub display: String,
    /// 导入数据集阶段完成后自动选中的新数据集名
    pub pick: Option<String>,
}

/// 子进程统一环境：UTF-8 输出（Windows 默认 GBK，banner 会炸）、
/// 缓存根目录、当前选中的数据集、按需禁用 torch.compile
pub fn base_env(base_dir: &Path, compile_disable: bool, dataset: &str) -> Vec<(String, String)> {
    let mut v = vec![
        ("PYTHONIOENCODING".to_string(), "utf-8".to_string()),
        ("PYTHONUTF8".to_string(), "1".to_string()),
        ("PYTHONUNBUFFERED".to_string(), "1".to_string()),
        // 不往源码目录写 __pycache__
        ("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string()),
        (
            "RUSTCHAT_BASE_DIR".to_string(),
            base_dir.display().to_string(),
        ),
        // 空 = 官方 ClimbMix；非空 = base_dir/datasets/<name>
        ("RUSTCHAT_DATASET".to_string(), dataset.trim().to_string()),
    ];
    if compile_disable {
        v.push(("TORCH_COMPILE_DISABLE".to_string(), "1".to_string()));
    }
    v
}

/// Windows 子进程不带黑框
pub fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
}

fn push(args: &mut Vec<String>, flag: &str, v: impl ToString) {
    args.push(flag.to_string());
    args.push(v.to_string());
}

/// 非空字符串才追加
fn push_opt(args: &mut Vec<String>, flag: &str, v: &str) {
    let t = v.trim();
    if !t.is_empty() {
        push(args, flag, t);
    }
}

/// 正数才追加（脚本里 model_step / step 的 None 由省略表达）
fn push_pos(args: &mut Vec<String>, flag: &str, v: i64) {
    if v > 0 {
        push(args, flag, v);
    }
}

fn quote_arg(a: &str) -> String {
    if a.contains(' ') || a.is_empty() {
        format!("\"{a}\"")
    } else {
        a.to_string()
    }
}

pub fn build_spec(stage: Stage, p: &Params, e: &EnvPaths) -> Result<RunSpec, String> {
    let mut program = e.python.display().to_string();
    let mut args: Vec<String> = Vec::new();
    let cwd = e.project_dir.clone();
    let envs = base_env(&e.base_dir, p.torch_compile_disable, &p.data.dataset);
    let mut pick: Option<String> = None;

    if stage == Stage::Install {
        program = "uv".into();
        args.push("sync".into());
        if !p.uv_extra.is_empty() {
            args.push("--extra".into());
            args.push(p.uv_extra.clone());
        }
        if p.dev_group {
            args.push("--group".into());
            args.push("dev".into());
        }
    } else {
        if !e.project_dir.join("scripts").join("base_train.py").is_file() {
            return Err(format!(
                "rustChat 工程目录无效：{}（缺少 scripts/base_train.py）",
                e.project_dir.display()
            ));
        }
        args.push("-u".into());
        args.push("-m".into());
        match stage {
            Stage::Data => {
                args.push("rustchat.dataset".into());
                push(&mut args, "-n", p.data.num_files);
                push(&mut args, "-w", p.data.num_workers);
            }
            Stage::DataImport => {
                let path = p.data.import_file.trim();
                let text = p.data.import_text.as_str();
                let (name, flag, val) = if !path.is_empty() {
                    let pb = PathBuf::from(path);
                    let bytes = std::fs::read(&pb)
                        .map_err(|e| format!("读取训练文件失败：{}（{e}）", pb.display()))?;
                    if bytes.is_empty() {
                        return Err(format!("训练文件是空的：{}", pb.display()));
                    }
                    let base = file_base(&pb);
                    (
                        auto_dataset_name(&base, &bytes),
                        "--file".to_string(),
                        path.to_string(),
                    )
                } else if !text.trim().is_empty() {
                    // 粘贴文本按 UTF-8 落临时文件，命名用原始字节 hash（与 rustGPT 逐字节一致）
                    let bytes = text.as_bytes();
                    let name = pasted_dataset_name(bytes);
                    std::fs::create_dir_all(&e.base_dir)
                        .map_err(|err| format!("创建缓存目录失败：{}：{err}", e.base_dir.display()))?;
                    let tmp = e.base_dir.join("import_paste.txt");
                    std::fs::write(&tmp, bytes)
                        .map_err(|err| format!("写入粘贴文本失败：{}：{err}", tmp.display()))?;
                    (name, "--text-file".to_string(), tmp.display().to_string())
                } else {
                    return Err("请先选择训练文件，或输入训练文本".into());
                };
                args.push("scripts.prepare_dataset".into());
                push(&mut args, "--name", &name);
                push(&mut args, &flag, val);
                pick = Some(name);
            }
            Stage::TokTrain => {
                args.push("scripts.tok_train".into());
                push(&mut args, "--max-chars", p.tok.max_chars);
                push(&mut args, "--doc-cap", p.tok.doc_cap);
                push(&mut args, "--vocab-size", p.tok.vocab_size);
            }
            Stage::TokEval => {
                args.push("scripts.tok_eval".into());
            }
            Stage::BaseTrain => {
                let b = &p.base;
                args.push("scripts.base_train".into());
                if !b.run.trim().is_empty() {
                    push(&mut args, "--run", b.run.trim());
                }
                if !p.device.is_empty() {
                    push(&mut args, "--device-type", &p.device);
                }
                if b.fp8 {
                    args.push("--fp8".into());
                }
                push(&mut args, "--fp8-recipe", &b.fp8_recipe);
                push(&mut args, "--depth", b.depth);
                push(&mut args, "--aspect-ratio", b.aspect_ratio);
                push(&mut args, "--head-dim", b.head_dim);
                push(&mut args, "--max-seq-len", b.max_seq_len);
                push(&mut args, "--window-pattern", b.window_pattern.trim());
                push(&mut args, "--num-iterations", b.num_iterations);
                push(&mut args, "--target-flops", b.target_flops);
                push(&mut args, "--target-param-data-ratio", b.target_param_data_ratio);
                push(&mut args, "--device-batch-size", b.device_batch_size);
                push(&mut args, "--total-batch-size", b.total_batch_size);
                push(&mut args, "--embedding-lr", b.embedding_lr);
                push(&mut args, "--unembedding-lr", b.unembedding_lr);
                push(&mut args, "--weight-decay", b.weight_decay);
                push(&mut args, "--matrix-lr", b.matrix_lr);
                push(&mut args, "--scalar-lr", b.scalar_lr);
                push(&mut args, "--warmup-steps", b.warmup_steps);
                push(&mut args, "--warmdown-ratio", b.warmdown_ratio);
                push(&mut args, "--final-lr-frac", b.final_lr_frac);
                push(&mut args, "--resume-from-step", b.resume_from_step);
                push(&mut args, "--eval-every", b.eval_every);
                push(&mut args, "--eval-tokens", b.eval_tokens);
                push(&mut args, "--core-metric-every", b.core_metric_every);
                push(
                    &mut args,
                    "--core-metric-max-per-task",
                    b.core_metric_max_per_task,
                );
                push(&mut args, "--sample-every", b.sample_every);
                push(&mut args, "--save-every", b.save_every);
                push_opt(&mut args, "--model-tag", &b.model_tag);
            }
            Stage::BaseEval => {
                let ev = &p.eval;
                let mut modes = Vec::new();
                if ev.do_core {
                    modes.push("core");
                }
                if ev.do_bpb {
                    modes.push("bpb");
                }
                if ev.do_sample {
                    modes.push("sample");
                }
                if modes.is_empty() {
                    return Err("基础评估至少要勾选 core / bpb / sample 其中一种模式".into());
                }
                args.push("scripts.base_eval".into());
                push(&mut args, "--eval", modes.join(","));
                push_opt(&mut args, "--model-tag", &ev.model_tag);
                push_pos(&mut args, "--step", ev.step);
                push(&mut args, "--max-per-task", ev.max_per_task);
                push(&mut args, "--device-batch-size", ev.device_batch_size);
                push(&mut args, "--split-tokens", ev.split_tokens);
                if !p.device.is_empty() {
                    push(&mut args, "--device-type", &p.device);
                }
            }
            Stage::Sft => {
                let s = &p.sft;
                args.push("scripts.chat_sft".into());
                if !s.run.trim().is_empty() {
                    push(&mut args, "--run", s.run.trim());
                }
                if !p.device.is_empty() {
                    push(&mut args, "--device-type", &p.device);
                }
                push_opt(&mut args, "--model-tag", &s.model_tag);
                push_pos(&mut args, "--model-step", s.model_step);
                push(&mut args, "--load-optimizer", if s.load_optimizer { 1 } else { 0 });
                push(&mut args, "--num-iterations", s.num_iterations);
                push_pos(&mut args, "--max-seq-len", s.max_seq_len);
                push_pos(&mut args, "--device-batch-size", s.device_batch_size);
                push_pos(&mut args, "--total-batch-size", s.total_batch_size);
                if s.embedding_lr > 0.0 {
                    push(&mut args, "--embedding-lr", s.embedding_lr);
                }
                if s.unembedding_lr > 0.0 {
                    push(&mut args, "--unembedding-lr", s.unembedding_lr);
                }
                if s.matrix_lr > 0.0 {
                    push(&mut args, "--matrix-lr", s.matrix_lr);
                }
                push(&mut args, "--init-lr-frac", s.init_lr_frac);
                push(&mut args, "--warmup-ratio", s.warmup_ratio);
                push(&mut args, "--warmdown-ratio", s.warmdown_ratio);
                push(&mut args, "--final-lr-frac", s.final_lr_frac);
                push(&mut args, "--eval-every", s.eval_every);
                push(&mut args, "--eval-tokens", s.eval_tokens);
                push(&mut args, "--chatcore-every", s.chatcore_every);
                push(&mut args, "--chatcore-max-cat", s.chatcore_max_cat);
                push(&mut args, "--chatcore-max-sample", s.chatcore_max_sample);
                push(&mut args, "--mmlu-epochs", s.mmlu_epochs);
                push(&mut args, "--gsm8k-epochs", s.gsm8k_epochs);
            }
            Stage::Rl => {
                let r = &p.rl;
                args.push("scripts.chat_rl".into());
                if !r.run.trim().is_empty() {
                    push(&mut args, "--run", r.run.trim());
                }
                if !p.device.is_empty() {
                    push(&mut args, "--device-type", &p.device);
                }
                push_opt(&mut args, "--model-tag", &r.model_tag);
                push_pos(&mut args, "--model-step", r.model_step);
                push(&mut args, "--num-epochs", r.num_epochs);
                push(&mut args, "--device-batch-size", r.device_batch_size);
                push(&mut args, "--examples-per-step", r.examples_per_step);
                push(&mut args, "--num-samples", r.num_samples);
                push(&mut args, "--max-new-tokens", r.max_new_tokens);
                push(&mut args, "--temperature", r.temperature);
                push(&mut args, "--top-k", r.top_k);
                push(&mut args, "--embedding-lr", r.embedding_lr);
                push(&mut args, "--unembedding-lr", r.unembedding_lr);
                push(&mut args, "--matrix-lr", r.matrix_lr);
                push(&mut args, "--weight-decay", r.weight_decay);
                push(&mut args, "--init-lr-frac", r.init_lr_frac);
                push(&mut args, "--eval-every", r.eval_every);
                push(&mut args, "--eval-examples", r.eval_examples);
                push(&mut args, "--save-every", r.save_every);
            }
            Stage::ChatEval => {
                let c = &p.chat_eval;
                args.push("scripts.chat_eval".into());
                push(&mut args, "-i", &c.source);
                push_opt(&mut args, "-a", &c.task_name);
                push(&mut args, "-t", c.temperature);
                push(&mut args, "-m", c.max_new_tokens);
                push(&mut args, "-n", c.num_samples);
                push(&mut args, "-k", c.top_k);
                push(&mut args, "-b", c.batch_size);
                push_opt(&mut args, "-g", &c.model_tag);
                push_pos(&mut args, "-s", c.step);
                push_pos(&mut args, "-x", c.max_problems);
                if !p.device.is_empty() {
                    push(&mut args, "--device-type", &p.device);
                }
            }
            Stage::Bench => {
                let b = &p.bench;
                args.push("scripts.infer_bench".into());
                push(&mut args, "-i", &b.source);
                push_opt(&mut args, "-g", &b.model_tag);
                push_pos(&mut args, "-s", b.step);
                push(&mut args, "--prompt-tokens", b.prompt_tokens);
                push(&mut args, "--decode-tokens", b.decode_tokens);
                push(&mut args, "--batch-sizes", b.batch_sizes.trim());
                push(&mut args, "-t", b.temperature);
            }
            Stage::Install => unreachable!(),
        }
    }

    let display = format!(
        "{} {}",
        quote_arg(&program),
        args.iter().map(|a| quote_arg(a)).collect::<Vec<_>>().join(" ")
    );
    Ok(RunSpec {
        stage,
        program,
        args,
        cwd,
        envs,
        display,
        pick,
    })
}

/// 文件数据集目录名 = `文件名__内容 sha256 前 10 位`（与 rustGPT 完全同一条规则）
pub fn auto_dataset_name(base: &str, raw: &[u8]) -> String {
    format!("{}__{}", sanitize_base(base), &crate::hash::sha256_hex(raw)[..10])
}

/// 粘贴文本建的数据集目录名：`文本_<内容 sha256 前 6 位>_<导入时间>`，
/// 时间用本地时间 `YYYY-MM-DD HH_MM_SS`（冒号在 Windows 目录名里非法）
pub fn pasted_dataset_name(raw: &[u8]) -> String {
    format!("文本_{}_{}", &crate::hash::sha256_hex(raw)[..6], local_timestamp())
}

/// 本地时间 `YYYY-MM-DD HH_MM_SS`。Windows 直接调 kernel32 的 GetLocalTime
#[cfg(windows)]
fn local_timestamp() -> String {
    #[repr(C)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        ms: u16,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(t: *mut SystemTime);
    }
    let mut t = SystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        ms: 0,
    };
    unsafe { GetLocalTime(&mut t) };
    format!(
        "{:04}-{:02}-{:02} {:02}_{:02}_{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}

/// 非 Windows 退回 UTC
#[cfg(not(windows))]
fn local_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (days, rem) = (secs / 86400, secs % 86400);
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!(
        "{:04}-{:02}-{:02} {:02}_{:02}_{:02}",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// 文件名 -> 目录名前缀：去扩展名、非法字符 / 空白换成 `-`、
/// 掐掉首尾的 `-.`、最长 28 字符（与 rustGPT 同款）
fn file_base(src: &Path) -> String {
    sanitize_base(
        &src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
    )
}

fn sanitize_base(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_whitespace()
        {
            out.push('-');
        } else {
            out.push(ch);
        }
    }
    let trimmed: String = out
        .trim_matches(|c| c == '-' || c == '.')
        .chars()
        .take(28)
        .collect();
    if trimmed.is_empty() {
        "data".to_string()
    } else {
        trimmed
    }
}

/// 进度行解析结果：total=0 表示脚本只输出百分比不输出总步数（SFT）；
/// 三个字段都可能缺，缺的就不更新
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub step: u64,
    pub total: u64,
    pub pct: Option<f32>,
    pub loss: Option<f32>,
}

pub enum JobEvent {
    /// (是否来自 stderr, 行内容)
    Line(bool, String),
    Prog(Progress),
}

fn parse_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let idx = s.find(key)? + key.len();
    let tail = &s[idx..];
    let end = tail
        .find(|c: char| c == ' ' || c == '|' || c == ',' || c == '%')
        .unwrap_or(tail.len());
    Some(&tail[..end])
}

/// 识别训练输出里的进度行：
/// - base_train: `step 00010/00100 (10.00%) | loss: 10.36 | ...`
/// - chat_sft:   `step 00001 (0.32%) | loss: 1.23 | ...`
/// - chat_rl:    `Step 3/300 | Example step 0 | Pass 0 | loss: 0.12 | Average reward: ...`
pub fn parse_progress(line: &str) -> Option<Progress> {
    let s = line.trim();
    let rest = s
        .strip_prefix("step ")
        .or_else(|| s.strip_prefix("Step "))?;
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let step: u64 = rest[..i].parse().ok()?;
    let mut total = 0u64;
    let mut j = i;
    if j < bytes.len() && bytes[j] == b'/' {
        j += 1;
        let st = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > st {
            total = rest[st..j].parse().unwrap_or(0);
        }
    }
    let mut pct = None;
    if let Some(p) = rest.find('(') {
        if let Some(q) = rest[p..].find("%)") {
            if let Ok(v) = rest[p + 1..p + q].trim().parse::<f32>() {
                pct = Some(v);
            }
        }
    }
    let loss = parse_field(rest, "loss: ").and_then(|x| x.parse::<f32>().ok());
    // 只有步号、既没有总数也没有 loss 的（如 RL 评估行 Step 0 | Pass@1）不算进度
    if total == 0 && loss.is_none() && pct.is_none() {
        return None;
    }
    Some(Progress {
        step,
        total,
        pct,
        loss,
    })
}

fn spawn_reader<R: Read + Send + 'static>(
    pipe: R,
    is_err: bool,
    tx: mpsc::Sender<(bool, String)>,
) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(pipe);
        let mut buf: Vec<u8> = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    while matches!(buf.last(), Some(b'\n') | Some(b'\r')) {
                        buf.pop();
                    }
                    let text = String::from_utf8_lossy(&buf).into_owned();
                    if tx.send((is_err, text)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
}

/// 同步阻塞跑完一个 RunSpec，边跑边通过 emit 抛事件；返回进程退出码（-1 = 没跑起来/异常）
pub fn run(spec: &RunSpec, cancel: Arc<AtomicBool>, mut emit: impl FnMut(JobEvent)) -> i32 {
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in &spec.envs {
        cmd.env(k, v);
    }
    hide_window(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            emit(JobEvent::Line(
                true,
                format!("启动失败：{}（{e}）", spec.program),
            ));
            return -1;
        }
    };
    let stdout = child.stdout.take().expect("stdout piped");
    let stderr = child.stderr.take().expect("stderr piped");
    let (tx, rx) = mpsc::channel::<(bool, String)>();
    spawn_reader(stdout, false, tx.clone());
    spawn_reader(stderr, true, tx.clone());
    drop(tx);

    let mut killed = false;
    let code = loop {
        if cancel.load(Ordering::Relaxed) && !killed {
            killed = true;
            let _ = child.kill();
            emit(JobEvent::Line(
                true,
                "已请求停止，正在结束当前进程…".to_string(),
            ));
        }
        match rx.recv_timeout(Duration::from_millis(120)) {
            Ok((is_err, text)) => {
                if !is_err {
                    if let Some(p) = parse_progress(&text) {
                        emit(JobEvent::Prog(p));
                    }
                }
                emit(JobEvent::Line(is_err, text));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(Some(st)) = child.try_wait() {
                    break st.code().unwrap_or(-1);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let st = child.wait().ok();
                break st.and_then(|s| s.code()).unwrap_or(-1);
            }
        }
    };
    // 进程已退出：读线程很快读到 EOF 把剩余行送过来，给一小段时间收尾
    while let Ok((is_err, text)) = rx.recv_timeout(Duration::from_millis(200)) {
        if !is_err {
            if let Some(p) = parse_progress(&text) {
                emit(JobEvent::Prog(p));
            }
        }
        emit(JobEvent::Line(is_err, text));
    }
    if killed {
        emit(JobEvent::Line(
            false,
            format!("已停止（进程退出码 {code}）"),
        ));
    }
    code
}
