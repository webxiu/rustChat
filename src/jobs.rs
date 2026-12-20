//! 把「阶段 + 参数」翻译成脚本命令行，并用子进程流式执行。
//! 子进程输出逐行读取，进度行解析为 Progress 供界面更新进度条与 loss 曲线。

use crate::params::{cli_flag, Params};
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

    /// 对应的 Python 模块（-m 后面那个名字）
    fn module(self) -> &'static str {
        match self {
            Stage::Data => "rustchat.dataset",
            Stage::DataImport => "scripts.prepare_dataset",
            Stage::TokTrain => "scripts.tok_train",
            Stage::TokEval => "scripts.tok_eval",
            Stage::BaseTrain => "scripts.base_train",
            Stage::BaseEval => "scripts.base_eval",
            Stage::Sft => "scripts.chat_sft",
            Stage::Rl => "scripts.chat_rl",
            Stage::ChatEval => "scripts.chat_eval",
            Stage::Bench => "scripts.infer_bench",
            Stage::Install => "",
        }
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

/// 子进程统一环境：UTF-8 输出、工作区根目录、当前数据集、按需禁用 torch.compile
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
        v.push(("TORCHDYNAMO_DISABLE".to_string(), "1".to_string()));
    }
    v
}

/// Windows 子进程隐藏控制台窗口；其它平台无此步骤
pub fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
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

/// 正数才追加
fn push_pos(args: &mut Vec<String>, flag: &str, v: i64) {
    if v > 0 {
        push(args, flag, v);
    }
}

fn push_device(args: &mut Vec<String>, device: &str) {
    if !device.is_empty() {
        push(args, cli_flag("device"), device);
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
    let envs = base_env(&e.base_dir, p.torch_compile_disable, &p.data.dataset);
    let mut args: Vec<String> = Vec::new();
    let mut program = e.python.display().to_string();
    let mut pick: Option<String> = None;

    if stage == Stage::Install {
        program = "uv".into();
        args.push("sync".into());
        if !p.uv_extra.is_empty() {
            push(&mut args, "--extra", &p.uv_extra);
        }
        if p.dev_group {
            push(&mut args, "--group", "dev");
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
        args.push(stage.module().to_string());
        match stage {
            Stage::Data => args_data(&mut args, p),
            Stage::DataImport => pick = Some(args_data_import(&mut args, p, &e.base_dir)?),
            Stage::TokTrain => args_tok_train(&mut args, p),
            Stage::TokEval => {}
            Stage::BaseTrain => args_base_train(&mut args, p),
            Stage::BaseEval => args_base_eval(&mut args, p)?,
            Stage::Sft => args_sft(&mut args, p),
            Stage::Rl => args_rl(&mut args, p),
            Stage::ChatEval => args_chat_eval(&mut args, p),
            Stage::Bench => args_bench(&mut args, p),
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
        cwd: e.project_dir.clone(),
        envs,
        display,
        pick,
    })
}

/* ---------------- 各阶段命令行参数 ---------------- */

fn args_data(args: &mut Vec<String>, p: &Params) {
    push(args, cli_flag("data.num_files"), p.data.num_files);
    push(args, cli_flag("data.num_workers"), p.data.num_workers);
}

/// 训练文件字段是不是 http(s) 链接
pub fn is_url(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("http://") || t.starts_with("https://")
}

/// URL 路径最后一段的文件名（percent-decode 后），空则用 download.txt
pub fn url_filename(url: &str) -> String {
    let path = url
        .trim()
        .split("://")
        .nth(1)
        .and_then(|r| r.find('/').map(|i| &r[i..]))
        .unwrap_or("");
    let path = path.split(['?', '#']).next().unwrap_or("");
    let seg = path.rsplit('/').next().unwrap_or("");
    let name = percent_decode(seg);
    if name.trim().is_empty() {
        "download.txt".to_string()
    } else {
        name
    }
}

/// 把 %XX 还原成 UTF-8
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// 用系统 curl 下载链接内容到 <工作区>/downloads/<文件名>，返回 (落盘路径, 字节)
fn download_to_workspace(url: &str, base_dir: &Path) -> Result<(PathBuf, Vec<u8>), String> {
    let dir = base_dir.join("downloads");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建下载目录失败：{}：{e}", dir.display()))?;
    let out = dir.join(url_filename(url));
    let result = Command::new("curl")
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "15",
            "--max-time",
            "300",
            "-o",
        ])
        .arg(&out)
        .arg(url)
        .output();
    match result {
        Ok(o) if o.status.success() => {
            let bytes = std::fs::read(&out)
                .map_err(|e| format!("读取下载文件失败：{}（{e}）", out.display()))?;
            Ok((out, bytes))
        }
        Ok(o) => Err(format!(
            "下载失败：{url}（curl：{}）",
            String::from_utf8_lossy(&o.stderr).trim()
        )),
        Err(e) => Err(format!("无法运行 curl 下载（{e}），请改用本地文件")),
    }
}

fn args_data_import(
    args: &mut Vec<String>,
    p: &Params,
    base_dir: &Path,
) -> Result<String, String> {
    let path = p.data.import_file.trim();
    let url_field = p.data.import_url.trim();
    let text = p.data.import_text.as_str();
    // 线上来源优先级：训练文件里的链接 > 线上链接字段 > 粘贴文本
    let url_src: Option<&str> = if is_url(path) {
        Some(path)
    } else if !url_field.is_empty() {
        if is_url(url_field) {
            Some(url_field)
        } else {
            return Err("线上链接需要以 http:// 或 https:// 开头".into());
        }
    } else {
        None
    };
    let (name, flag, val) = if let Some(url) = url_src {
        // 先下载到工作区 downloads/，再按本地文件导入
        let (pb, bytes) = download_to_workspace(url, base_dir)?;
        if bytes.is_empty() {
            return Err(format!("下载到的文件是空的：{url}"));
        }
        let base = file_base(&pb);
        (
            auto_dataset_name(&base, &bytes),
            "--file".to_string(),
            pb.display().to_string(),
        )
    } else if !path.is_empty() {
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
        // 粘贴文本落成临时文件，命名用原始字节的 hash
        let bytes = text.as_bytes();
        let name = pasted_dataset_name(bytes);
        std::fs::create_dir_all(base_dir)
            .map_err(|err| format!("创建缓存目录失败：{}：{err}", base_dir.display()))?;
        let tmp = base_dir.join("import_paste.txt");
        std::fs::write(&tmp, bytes)
            .map_err(|err| format!("写入粘贴文本失败：{}：{err}", tmp.display()))?;
        (name, "--text-file".to_string(), tmp.display().to_string())
    } else {
        return Err("请先选择训练文件，或输入训练文本".into());
    };
    push(args, "--name", &name);
    push(args, &flag, val);
    Ok(name)
}

fn args_tok_train(args: &mut Vec<String>, p: &Params) {
    push(args, cli_flag("tok.max_chars"), p.tok.max_chars);
    push(args, cli_flag("tok.doc_cap"), p.tok.doc_cap);
    push(args, cli_flag("tok.vocab_size"), p.tok.vocab_size);
}

fn args_base_train(args: &mut Vec<String>, p: &Params) {
    let b = &p.base;
    push_opt(args, cli_flag("base.run"), &b.run);
    push_device(args, &p.device);
    if b.fp8 {
        args.push(cli_flag("base.fp8").into());
    }
    push(args, cli_flag("base.fp8_recipe"), &b.fp8_recipe);
    push(args, cli_flag("base.depth"), b.depth);
    push(args, cli_flag("base.aspect_ratio"), b.aspect_ratio);
    push(args, cli_flag("base.head_dim"), b.head_dim);
    push(args, cli_flag("base.max_seq_len"), b.max_seq_len);
    push(args, cli_flag("base.window_pattern"), b.window_pattern.trim());
    push(args, cli_flag("base.num_iterations"), b.num_iterations);
    push(args, cli_flag("base.target_flops"), b.target_flops);
    push(args, cli_flag("base.target_param_data_ratio"), b.target_param_data_ratio);
    push(args, cli_flag("base.device_batch_size"), b.device_batch_size);
    push(args, cli_flag("base.total_batch_size"), b.total_batch_size);
    push(args, cli_flag("base.embedding_lr"), b.embedding_lr);
    push(args, cli_flag("base.unembedding_lr"), b.unembedding_lr);
    push(args, cli_flag("base.weight_decay"), b.weight_decay);
    push(args, cli_flag("base.matrix_lr"), b.matrix_lr);
    push(args, cli_flag("base.scalar_lr"), b.scalar_lr);
    push(args, cli_flag("base.warmup_steps"), b.warmup_steps);
    push(args, cli_flag("base.warmdown_ratio"), b.warmdown_ratio);
    push(args, cli_flag("base.final_lr_frac"), b.final_lr_frac);
    push(args, cli_flag("base.resume_from_step"), b.resume_from_step);
    push(args, cli_flag("base.eval_every"), b.eval_every);
    push(args, cli_flag("base.eval_tokens"), b.eval_tokens);
    push(args, cli_flag("base.core_metric_every"), b.core_metric_every);
    push(args, cli_flag("base.core_metric_max_per_task"), b.core_metric_max_per_task);
    push(args, cli_flag("base.sample_every"), b.sample_every);
    push(args, cli_flag("base.save_every"), b.save_every);
    push_opt(args, cli_flag("base.model_tag"), &b.model_tag);
}

fn args_base_eval(args: &mut Vec<String>, p: &Params) -> Result<(), String> {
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
    push(args, cli_flag("eval.do_bpb"), modes.join(","));
    push_opt(args, cli_flag("eval.model_tag"), &ev.model_tag);
    push_pos(args, cli_flag("eval.step"), ev.step);
    push(args, cli_flag("eval.max_per_task"), ev.max_per_task);
    push(args, cli_flag("eval.device_batch_size"), ev.device_batch_size);
    push(args, cli_flag("eval.split_tokens"), ev.split_tokens);
    push_device(args, &p.device);
    Ok(())
}

fn args_sft(args: &mut Vec<String>, p: &Params) {
    let s = &p.sft;
    push_opt(args, cli_flag("sft.run"), &s.run);
    push_device(args, &p.device);
    push_opt(args, cli_flag("sft.model_tag"), &s.model_tag);
    push_pos(args, cli_flag("sft.model_step"), s.model_step);
    push(args, cli_flag("sft.load_optimizer"), if s.load_optimizer { 1 } else { 0 });
    push(args, cli_flag("sft.num_iterations"), s.num_iterations);
    push_pos(args, cli_flag("sft.max_seq_len"), s.max_seq_len);
    push_pos(args, cli_flag("sft.device_batch_size"), s.device_batch_size);
    push_pos(args, cli_flag("sft.total_batch_size"), s.total_batch_size);
    if s.embedding_lr > 0.0 {
        push(args, cli_flag("sft.embedding_lr"), s.embedding_lr);
    }
    if s.unembedding_lr > 0.0 {
        push(args, cli_flag("sft.unembedding_lr"), s.unembedding_lr);
    }
    if s.matrix_lr > 0.0 {
        push(args, cli_flag("sft.matrix_lr"), s.matrix_lr);
    }
    push(args, cli_flag("sft.init_lr_frac"), s.init_lr_frac);
    push(args, cli_flag("sft.warmup_ratio"), s.warmup_ratio);
    push(args, cli_flag("sft.warmdown_ratio"), s.warmdown_ratio);
    push(args, cli_flag("sft.final_lr_frac"), s.final_lr_frac);
    push(args, cli_flag("sft.eval_every"), s.eval_every);
    push(args, cli_flag("sft.eval_tokens"), s.eval_tokens);
    push(args, cli_flag("sft.chatcore_every"), s.chatcore_every);
    push(args, cli_flag("sft.chatcore_max_cat"), s.chatcore_max_cat);
    push(args, cli_flag("sft.chatcore_max_sample"), s.chatcore_max_sample);
    push(args, cli_flag("sft.mmlu_epochs"), s.mmlu_epochs);
    push(args, cli_flag("sft.gsm8k_epochs"), s.gsm8k_epochs);
}

fn args_rl(args: &mut Vec<String>, p: &Params) {
    let r = &p.rl;
    push_opt(args, cli_flag("rl.run"), &r.run);
    push_device(args, &p.device);
    push_opt(args, cli_flag("rl.model_tag"), &r.model_tag);
    push_pos(args, cli_flag("rl.model_step"), r.model_step);
    push(args, cli_flag("rl.num_epochs"), r.num_epochs);
    push(args, cli_flag("rl.device_batch_size"), r.device_batch_size);
    push(args, cli_flag("rl.examples_per_step"), r.examples_per_step);
    push(args, cli_flag("rl.num_samples"), r.num_samples);
    push(args, cli_flag("rl.max_new_tokens"), r.max_new_tokens);
    push(args, cli_flag("rl.temperature"), r.temperature);
    push(args, cli_flag("rl.top_k"), r.top_k);
    push(args, cli_flag("rl.embedding_lr"), r.embedding_lr);
    push(args, cli_flag("rl.unembedding_lr"), r.unembedding_lr);
    push(args, cli_flag("rl.matrix_lr"), r.matrix_lr);
    push(args, cli_flag("rl.weight_decay"), r.weight_decay);
    push(args, cli_flag("rl.init_lr_frac"), r.init_lr_frac);
    push(args, cli_flag("rl.eval_every"), r.eval_every);
    push(args, cli_flag("rl.eval_examples"), r.eval_examples);
    push(args, cli_flag("rl.save_every"), r.save_every);
}

fn args_chat_eval(args: &mut Vec<String>, p: &Params) {
    let c = &p.chat_eval;
    push(args, cli_flag("chat_eval.source"), &c.source);
    push_opt(args, cli_flag("chat_eval.task_name"), &c.task_name);
    push(args, cli_flag("chat_eval.temperature"), c.temperature);
    push(args, cli_flag("chat_eval.max_new_tokens"), c.max_new_tokens);
    push(args, cli_flag("chat_eval.num_samples"), c.num_samples);
    push(args, cli_flag("chat_eval.top_k"), c.top_k);
    push(args, cli_flag("chat_eval.batch_size"), c.batch_size);
    push_opt(args, cli_flag("chat_eval.model_tag"), &c.model_tag);
    push_pos(args, cli_flag("chat_eval.step"), c.step);
    push_pos(args, cli_flag("chat_eval.max_problems"), c.max_problems);
    push_device(args, &p.device);
}

fn args_bench(args: &mut Vec<String>, p: &Params) {
    let b = &p.bench;
    push(args, cli_flag("bench.source"), &b.source);
    push_opt(args, cli_flag("bench.model_tag"), &b.model_tag);
    push_pos(args, cli_flag("bench.step"), b.step);
    push(args, cli_flag("bench.prompt_tokens"), b.prompt_tokens);
    push(args, cli_flag("bench.decode_tokens"), b.decode_tokens);
    push(args, cli_flag("bench.batch_sizes"), b.batch_sizes.trim());
    push(args, cli_flag("bench.temperature"), b.temperature);
}

/* ---------------- 数据集命名 ---------------- */

/// 文件数据集目录名 = `文件名_内容 sha256 前 6 位`
pub fn auto_dataset_name(base: &str, raw: &[u8]) -> String {
    format!("{}_{}", sanitize_base(base), &crate::hash::sha256_hex(raw)[..6])
}

/// 粘贴文本建的数据集目录名：`文本_<内容 sha256 前 6 位>`
pub fn pasted_dataset_name(raw: &[u8]) -> String {
    format!("文本_{}", &crate::hash::sha256_hex(raw)[..6])
}

/// 文件名 -> 目录名前缀：去扩展名、非法字符与空白换成 `-`、去首尾 `-.`、最长 28 字符
fn file_base(src: &Path) -> String {
    sanitize_base(
        &src.file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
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

/* ---------------- 子进程执行与进度解析 ---------------- */

/// 进度行解析结果：total=0 表示脚本只输出百分比；缺的字段不更新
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

/// 识别训练输出里的进度行（base_train / chat_sft / chat_rl），解析 step / total / pct / loss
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
    // 只有步号、没有总数也没有 loss 的（如 RL 评估行）不算进度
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

/// 同步阻塞跑完一个 RunSpec，边跑边通过 emit 抛事件；返回退出码（-1 = 没跑起来/异常）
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
    // 进程已退出：再收一下读线程里的剩余输出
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_helpers() {
        assert!(is_url("https://example.com/a.txt"));
        assert!(is_url("http://example.com/a.txt"));
        assert!(!is_url("/tmp/a.txt"));
        assert_eq!(
            url_filename("https://raw.githubusercontent.com/tennessine/corpus/refs/heads/master/%E4%B8%89%E5%9B%BD%E6%BC%94%E4%B9%89.txt"),
            "三国演义.txt"
        );
        assert_eq!(url_filename("https://example.com/data.txt?raw=1#top"), "data.txt");
        assert_eq!(url_filename("https://example.com/"), "download.txt");
    }
}
