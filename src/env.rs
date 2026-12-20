//! 环境探测：工程目录、Python / venv、工作区目录，以及数据集 / 分词器 / checkpoint 扫描。

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

/// 从 exe 往上找带 Cargo.toml 的目录 = 项目根目录
pub fn default_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        while let Some(d) = dir {
            if d.join("Cargo.toml").is_file() {
                return d.to_path_buf();
            }
            dir = d.parent();
        }
    }
    PathBuf::from(".")
}

/// 默认工程目录 = 项目根目录
pub fn default_project_dir(root: &Path) -> PathBuf {
    root.to_path_buf()
}

/// 默认缓存根目录：RUSTCHAT_BASE_DIR，否则 ~/.cache/rustChat
pub fn default_base_dir() -> PathBuf {
    if let Ok(v) = std::env::var("RUSTCHAT_BASE_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v.trim());
        }
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    if home.is_empty() {
        PathBuf::from(".cache").join("rustChat")
    } else {
        PathBuf::from(home).join(".cache").join("rustChat")
    }
}

/// 选 Python：自定义路径 > 工程 .venv > 系统 python / python3
pub fn resolve_python(project_dir: &Path, custom: &str) -> PathBuf {
    let c = custom.trim();
    if !c.is_empty() {
        return PathBuf::from(c);
    }
    let win = project_dir.join(".venv").join("Scripts").join("python.exe");
    if win.is_file() {
        return win;
    }
    let unix = project_dir.join(".venv").join("bin").join("python");
    if unix.is_file() {
        return unix;
    }
    if cfg!(windows) {
        PathBuf::from("python")
    } else {
        PathBuf::from("python3")
    }
}

/// 工作区固定的 6 个子目录（目录名, 说明）
pub const WORKSPACE_DIRS: [(&str, &str); 6] = [
    ("base_data_climbmix", "官方数据分片"),
    ("datasets", "自定义数据集"),
    ("tokenizer", "词表"),
    ("base_checkpoints", "预训练 checkpoint"),
    ("chatsft_checkpoints", "SFT checkpoint"),
    ("chatrl_checkpoints", "RL checkpoint"),
];

/// 一次性建好工作区的 6 个子目录
pub fn ensure_workspace(base_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(base_dir)
        .map_err(|e| format!("创建工作区失败：{}：{e}", base_dir.display()))?;
    for (sub, _) in WORKSPACE_DIRS {
        let p = base_dir.join(sub);
        std::fs::create_dir_all(&p).map_err(|e| format!("创建目录失败：{}：{e}", p.display()))?;
    }
    Ok(())
}

/// 聊天桥脚本路径：<项目根>/bridge/rustchat_bridge.py
pub fn bridge_script(root: &Path) -> PathBuf {
    root.join("bridge").join("rustchat_bridge.py")
}

#[derive(Clone, Default)]
pub struct EnvStatus {
    pub project_ok: bool,
    pub python_path: String,
    pub python_ok: bool,
    pub uv_ok: bool,
    /// 当前选中的数据集（"" = 官方 ClimbMix）
    pub dataset: String,
    pub shards: usize,
    pub tokenizer_ok: bool,
    pub task_dirs: usize,
    pub base_tags: usize,
    pub sft_tags: usize,
    pub rl_tags: usize,
}

fn has_uv() -> bool {
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;
    let mut c = Command::new("uv");
    c.arg("--version");
    #[cfg(windows)]
    {
        c.creation_flags(0x08000000);
    }
    c.output().map(|o| o.status.success()).unwrap_or(false)
}

pub fn probe(
    project_dir: &Path,
    base_dir: &Path,
    python_custom: &str,
    dataset: &str,
) -> EnvStatus {
    let py = resolve_python(project_dir, python_custom);
    let python_ok = if py.is_absolute() {
        py.is_file()
    } else {
        true
    };
    let ds = dataset.trim();
    let data_dir = if ds.is_empty() {
        base_dir.join("base_data_climbmix")
    } else {
        dataset_dir(base_dir, ds)
    };
    let shards = count_files(&data_dir, "parquet");
    let tok_dir = tokenizer_dir_for(base_dir, ds);
    let tokenizer_ok =
        tok_dir.join("tokenizer.pkl").is_file() && tok_dir.join("token_bytes.pt").is_file();
    let task_dirs = subdirs(&base_dir.join("task_data"));

    EnvStatus {
        project_ok: project_dir.join("scripts").join("base_train.py").is_file(),
        python_path: py.display().to_string(),
        python_ok,
        uv_ok: has_uv(),
        dataset: ds.to_string(),
        shards,
        tokenizer_ok,
        task_dirs,
        base_tags: tags_in(&base_dir.join("base_checkpoints")),
        sft_tags: tags_in(&base_dir.join("chatsft_checkpoints")),
        rl_tags: tags_in(&base_dir.join("chatrl_checkpoints")),
    }
}

/// 自定义数据集根目录：base_dir/datasets
pub fn datasets_root(base_dir: &Path) -> PathBuf {
    base_dir.join("datasets")
}

/// 某个自定义数据集的目录：data
pub fn dataset_dir(base_dir: &Path, name: &str) -> PathBuf {
    datasets_root(base_dir).join(name)
}

/// 词表目录：官方 → base_dir/tokenizer；自定义数据集 → base_dir/tokenizer/<name>
pub fn tokenizer_dir_for(base_dir: &Path, dataset: &str) -> PathBuf {
    let d = dataset.trim();
    if d.is_empty() {
        base_dir.join("tokenizer")
    } else {
        base_dir.join("tokenizer").join(d)
    }
}

/// 用系统文件管理器打开目录（不存在则先创建）
pub fn open_dir(path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(path).map_err(|e| format!("创建目录失败：{}：{e}", path.display()))?;
    #[cfg(target_os = "windows")]
    let spawned = std::process::Command::new("explorer").arg(path).spawn();
    #[cfg(target_os = "macos")]
    let spawned = std::process::Command::new("open").arg(path).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let spawned = std::process::Command::new("xdg-open").arg(path).spawn();
    spawned
        .map(|_| ())
        .map_err(|e| format!("打开目录失败：{}：{e}", path.display()))
}

/// 一个自定义数据集的信息
#[derive(Clone)]
pub struct DatasetInfo {
    pub name: String,
    pub chars: usize,
    pub documents: usize,
    pub shards: usize,
    pub tokenizer_ok: bool,
}

/// 扫描 base_dir/datasets 下已导入的数据集（只列带 parquet 分片的目录），按名字排序
pub fn scan_datasets(base_dir: &Path) -> Vec<DatasetInfo> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(datasets_root(base_dir)) else {
        return out;
    };
    for e in rd.flatten() {
        let path = e.path();
        if !path.is_dir() {
            continue;
        }
        let name = e.file_name().to_string_lossy().to_string();
        let shards = count_files(&path, "parquet");
        if shards == 0 {
            continue;
        }
        let mut chars = 0usize;
        let mut documents = 0usize;
        if let Ok(raw) = std::fs::read_to_string(path.join("meta.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                chars = v.get("chars").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                documents = v.get("documents").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            }
        }
        let tok_dir = tokenizer_dir_for(base_dir, &name);
        let tokenizer_ok =
            tok_dir.join("tokenizer.pkl").is_file() && tok_dir.join("token_bytes.pt").is_file();
        out.push(DatasetInfo {
            name,
            chars,
            documents,
            shards,
            tokenizer_ok,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// 删除一个自定义数据集：datasets/<name> 及其词表 tokenizer/<name>
pub fn delete_dataset(base_dir: &Path, name: &str) -> Result<Vec<PathBuf>, String> {
    let n = name.trim();
    if n.is_empty() || n.contains('\\') || n.contains('/') || n == "." || n == ".." {
        return Err(format!("非法数据集名：{name}"));
    }
    let mut removed = Vec::new();
    for dir in [dataset_dir(base_dir, n), tokenizer_dir_for(base_dir, n)] {
        if dir.exists() {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}：{e}", dir.display()))?;
            removed.push(dir);
        }
    }
    Ok(removed)
}

fn count_files(dir: &Path, ext: &str) -> usize {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    e.path()
                        .extension()
                        .map(|x| x.eq_ignore_ascii_case(ext))
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

fn subdirs(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).count())
        .unwrap_or(0)
}

fn tags_in(dir: &Path) -> usize {
    subdirs(dir)
}

/// 一个模型的信息（按 source + tag 聚合所有 step）
#[derive(Clone)]
pub struct ModelInfo {
    /// base | sft | rl
    pub source: String,
    pub tag: String,
    pub latest_step: u64,
    pub val_bpb: Option<f64>,
}

pub fn checkpoints_root(base_dir: &Path, source: &str) -> PathBuf {
    let sub = match source {
        "base" => "base_checkpoints",
        "rl" => "chatrl_checkpoints",
        _ => "chatsft_checkpoints",
    };
    base_dir.join(sub)
}

/// 扫描所有 checkpoint 目录：每个 source/tag 一条，latest_step 取最大步数
pub fn scan_models(base_dir: &Path) -> Vec<ModelInfo> {
    let mut out = Vec::new();
    for source in ["base", "sft", "rl"] {
        let root = checkpoints_root(base_dir, source);
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        for e in rd.flatten() {
            if !e.path().is_dir() {
                continue;
            }
            let tag = e.file_name().to_string_lossy().to_string();
            let (latest, bpb) = read_tag_meta(&e.path());
            if latest == 0 {
                continue;
            }
            out.push(ModelInfo {
                source: source.to_string(),
                tag,
                latest_step: latest,
                val_bpb: bpb,
            });
        }
    }
    out
}

/// 读 tag 目录下的 meta_<step>.json：取最大 step 及其 val_bpb
fn read_tag_meta(dir: &Path) -> (u64, Option<f64>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (0, None);
    };
    let mut steps: Vec<(u64, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if let Some(rest) = name.strip_prefix("meta_") {
            if let Some(digits) = rest.strip_suffix(".json") {
                if let Ok(step) = digits.parse::<u64>() {
                    steps.push((step, e.path()));
                }
            }
        }
    }
    steps.sort_by_key(|(s, _)| *s);
    let Some((latest, path)) = steps.last() else {
        return (0, None);
    };
    let bpb = std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.get("val_bpb").and_then(|x| x.as_f64()));
    (*latest, bpb)
}

/// 某个 tag 下所有可用 step（升序）
pub fn list_steps(base_dir: &Path, source: &str, tag: &str) -> Vec<u64> {
    let dir = checkpoints_root(base_dir, source).join(tag);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut steps: Vec<u64> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.strip_prefix("meta_")
                .and_then(|r| r.strip_suffix(".json"))
                .and_then(|d| d.parse::<u64>().ok())
        })
        .collect();
    steps.sort();
    steps
}

/// 删除某个 source 下的某个 tag 目录，返回删除的路径
pub fn delete_model(base_dir: &Path, source: &str, tag: &str) -> Result<PathBuf, String> {
    let dir = checkpoints_root(base_dir, source).join(tag);
    if !dir.exists() {
        return Err(format!("目录不存在：{}", dir.display()));
    }
    std::fs::remove_dir_all(&dir)
        .map_err(|e| format!("{}：{e}", dir.display()))?;
    Ok(dir)
}

/// 规范化路径输入（去首尾空白）
pub fn norm_path(p: &str) -> PathBuf {
    PathBuf::from(p.trim())
}

/// 模型下拉框里的一项显示文案
pub fn model_label(m: &ModelInfo) -> String {
    let bpb = m
        .val_bpb
        .map(|b| format!(" · bpb {b:.3}"))
        .unwrap_or_default();
    format!("{} / {} · step {}{}", m.source, m.tag, m.latest_step, bpb)
}
