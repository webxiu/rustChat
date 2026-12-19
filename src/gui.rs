//! gui.rs —— RustChat 主界面：状态、后台事件、三栏布局、删除确认 / 参数说明窗、聊天面板
//!
//! 三栏结构：
//! - 顶栏：标题、运行状态药丸、停止 / 刷新 / 参数说明 / 重置参数
//! - 左栏（固定 480）：连接与环境卡片 + 8 个阶段标签页表单（表单在 forms.rs）
//! - 中栏：loss 曲线 + 实时运行日志
//! - 右栏（可拖宽）：多轮对话面板（常驻 Python 桥，模型只加载一次）

use crate::bridge::{ChatEvent, ChatInfo, ChatProc};
use crate::env::{self, DatasetInfo, EnvStatus, ModelInfo};
use crate::help;
use crate::jobs::{self, JobEvent, Progress, Stage};
use crate::params::Params;
use crate::theme::{self, Level};
use eframe::egui::{self, RichText, ScrollArea};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

const MAX_LOG_LINES: usize = 2500;
const LOG_VIEW: usize = 800;
const SIDE_W: f32 = 480.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StageTab {
    Data,
    Tok,
    Base,
    Eval,
    Sft,
    Rl,
    ChatEval,
    Bench,
}

impl StageTab {
    pub(crate) const ALL: [StageTab; 8] = [
        StageTab::Data,
        StageTab::Tok,
        StageTab::Base,
        StageTab::Eval,
        StageTab::Sft,
        StageTab::Rl,
        StageTab::ChatEval,
        StageTab::Bench,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            StageTab::Data => "数据",
            StageTab::Tok => "词表",
            StageTab::Base => "预训练",
            StageTab::Eval => "评估",
            StageTab::Sft => "SFT",
            StageTab::Rl => "RL",
            StageTab::ChatEval => "评测",
            StageTab::Bench => "基准",
        }
    }
}

/// 后台线程发回界面的消息
pub(crate) enum Msg {
    Line(Level, String),
    Prog(Progress),
    Finished { ok: bool, what: String },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    User,
    Assistant,
}

pub(crate) struct Message {
    pub role: Role,
    pub text: String,
}

pub struct App {
    pub(crate) root: PathBuf,
    pub(crate) project_dir: PathBuf,
    pub(crate) project_draft: String,
    pub(crate) base_dir: PathBuf,
    pub(crate) base_dir_draft: String,
    /// 各阶段 + 环境参数，默认值只在 `Params::default`
    pub(crate) params: Params,
    pub(crate) env_status: EnvStatus,
    pub(crate) models: Vec<ModelInfo>,
    pub(crate) datasets: Vec<DatasetInfo>,
    pub(crate) tab: StageTab,
    /// 数字参数框的文本草稿（同 rustGPT：边打边回写，失焦回填真值）
    pub(crate) num_drafts: HashMap<String, String>,

    // 输出
    pub(crate) log: Vec<(Level, String)>,
    pub(crate) curve: Vec<f32>,
    pub(crate) progress: (u64, u64),
    pub(crate) prog_pct: Option<f32>,
    pub(crate) prog_loss: Option<f32>,
    pub(crate) running: Option<Stage>,
    cancel: Arc<AtomicBool>,
    /// 待确认删除的 (source, tag)
    del_target: Option<(String, String)>,
    /// 待确认删除的数据集名
    pub(crate) del_dataset: Option<String>,
    /// 导入数据集完成后要自动选中的新数据集名
    pending_dataset: Option<String>,
    /// 左栏「连接与环境」卡片是否展开（环境健康时默认收起，把空间留给阶段表单）
    pub(crate) env_open: bool,
    help_open: bool,
    help_pin: u8,
    pub(crate) pin_side_top: u8,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,

    // 聊天
    chat: Option<ChatProc>,
    chat_loading: bool,
    chat_generating: bool,
    chat_ready: Option<ChatInfo>,
    messages: Vec<Message>,
    streaming: String,
    input: String,
    /// 当前选中模型可选的 step（升序）
    pub(crate) chat_steps: Vec<u64>,
}

impl Drop for App {
    fn drop(&mut self) {
        // 关窗口时收掉常驻对话桥：空闲就礼貌退出，正在生成就直接杀，避免留孤儿 python
        if let Some(mut c) = self.chat.take() {
            if self.chat_generating {
                c.kill();
            } else {
                c.shutdown();
            }
        }
    }
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> App {
        App::from_ctx(&cc.egui_ctx)
    }

    /// 不依赖 eframe 的初始化（headless 渲染测试也走这里）
    pub(crate) fn from_ctx(ctx: &egui::Context) -> App {
        theme::apply_style(ctx);
        let (tx, rx) = channel();
        let root = env::default_root();
        let project_dir = env::default_project_dir(&root);
        let base_dir = env::default_base_dir();
        let mut app = App {
            project_draft: project_dir.display().to_string(),
            base_dir_draft: base_dir.display().to_string(),
            root,
            project_dir,
            base_dir,
            params: Params::default(),
            env_status: EnvStatus::default(),
            models: Vec::new(),
            datasets: Vec::new(),
            tab: StageTab::Data,
            num_drafts: HashMap::new(),
            log: Vec::new(),
            curve: Vec::new(),
            progress: (0, 0),
            prog_pct: None,
            prog_loss: None,
            running: None,
            cancel: Arc::new(AtomicBool::new(false)),
            del_target: None,
            del_dataset: None,
            pending_dataset: None,
            env_open: true,
            help_open: false,
            help_pin: 0,
            pin_side_top: 4,
            tx,
            rx,
            chat: None,
            chat_loading: false,
            chat_generating: false,
            chat_ready: None,
            messages: Vec::new(),
            streaming: String::new(),
            input: String::new(),
            chat_steps: Vec::new(),
        };
        app.refresh_env();
        app.env_open = !(app.env_status.project_ok
            && app.env_status.python_ok
            && app.env_status.uv_ok);
        app.line(Level::Muted, &format!("RustChat 工程：{}", app.root.display()));
        app.line(
            Level::Muted,
            &format!("工程目录：{}", app.project_dir.display()),
        );
        app.line(
            Level::Muted,
            &format!("rustChat 缓存：{}", app.base_dir.display()),
        );
        if !app.env_status.project_ok {
            app.line(
                Level::Err,
                "工程目录无效：请在「连接与环境」里选到带 scripts/base_train.py 的目录",
            );
        }
        if app.env_status.shards == 0 {
            app.line(
                Level::Warn,
                "缓存里还没有数据分片，先在「数据」页下载（少量分片即可体验）",
            );
        }
        if !app.env_status.tokenizer_ok {
            app.line(Level::Warn, "缓存里还没有分词器，先在「词表」页训练 tok_train");
        }
        if app.models.is_empty() {
            app.line(
                Level::Muted,
                "还没有任何 checkpoint：按 数据 → 词表 → 预训练 → SFT 的顺序跑完，右侧「对话」就能加载模型",
            );
        } else {
            app.line(
                Level::Ok,
                &format!(
                    "发现 {} 个 checkpoint 模型，右侧「对话」可直接加载",
                    app.models.len()
                ),
            );
        }
        app
    }

    /* ---------------- 小工具 ---------------- */

    pub(crate) fn busy(&self) -> bool {
        self.running.is_some()
    }

    pub(crate) fn line(&mut self, level: Level, s: &str) {
        if self.log.len() >= MAX_LOG_LINES {
            let drop = self.log.len() - MAX_LOG_LINES + 1;
            self.log.drain(..drop);
            self.log
                .insert(0, (Level::Muted, format!("…（前面 {} 行已截断）", drop)));
        }
        for sub in s.lines() {
            if sub.trim().is_empty() {
                continue;
            }
            self.log.push((level, sub.to_string()));
        }
    }

    pub(crate) fn refresh_env(&mut self) {
        let dataset = self.params.data.dataset.clone();
        self.env_status = env::probe(
            &self.project_dir,
            &self.base_dir,
            &self.params.python_custom,
            &dataset,
        );
        self.models = env::scan_models(&self.base_dir);
        self.datasets = env::scan_datasets(&self.base_dir);
        // 选中的自定义数据集不在了（被删 / 换了缓存目录）→ 回退官方数据
        if !dataset.trim().is_empty() && !self.datasets.iter().any(|d| d.name == dataset.trim()) {
            self.params.data.dataset.clear();
            self.env_status = env::probe(
                &self.project_dir,
                &self.base_dir,
                &self.params.python_custom,
                "",
            );
        }
        let cur_ok = self
            .models
            .iter()
            .any(|m| m.source == self.params.chat.source && m.tag == self.params.chat.model_tag);
        if !cur_ok {
            // 优先选 sft 的最后一个，没有就第一个
            let pick = self
                .models
                .iter()
                .rev()
                .find(|m| m.source == "sft")
                .or_else(|| self.models.first());
            match pick {
                Some(m) => {
                    self.params.chat.source = m.source.clone();
                    self.params.chat.model_tag = m.tag.clone();
                    self.params.chat.step = -1;
                }
                None => {
                    self.params.chat.model_tag.clear();
                    self.params.chat.step = -1;
                }
            }
        }
        self.reload_chat_steps();
    }

    pub(crate) fn reload_chat_steps(&mut self) {
        self.chat_steps = if self.params.chat.model_tag.trim().is_empty() {
            Vec::new()
        } else {
            env::list_steps(
                &self.base_dir,
                &self.params.chat.source,
                &self.params.chat.model_tag,
            )
        };
        if self.params.chat.step > 0 && !self.chat_steps.contains(&(self.params.chat.step as u64)) {
            self.params.chat.step = -1;
        }
    }

    pub(crate) fn selected_model(&self) -> Option<&ModelInfo> {
        self.models.iter().find(|m| {
            m.source == self.params.chat.source && m.tag == self.params.chat.model_tag
        })
    }

    fn reset_params(&mut self) {
        self.params.reset_stages();
        self.num_drafts.clear();
        self.reload_chat_steps();
        self.line(
            Level::Muted,
            "各阶段参数已重置为默认值（环境项与当前对话模型保留）",
        );
    }

    /* ---------------- 阶段任务 ---------------- */

    pub(crate) fn start_stage(&mut self, stage: Stage) {
        if self.running.is_some() {
            self.line(Level::Warn, "已有任务在跑：先等它结束，或点顶栏「停止」");
            return;
        }
        let paths = jobs::EnvPaths {
            project_dir: self.project_dir.clone(),
            base_dir: self.base_dir.clone(),
            python: env::resolve_python(&self.project_dir, &self.params.python_custom),
        };
        let spec = match jobs::build_spec(stage, &self.params, &paths) {
            Ok(s) => s,
            Err(e) => {
                self.line(Level::Err, &format!("无法启动{}：{}", stage.label(), e));
                return;
            }
        };
        self.cancel.store(false, Ordering::Relaxed);
        self.running = Some(stage);
        self.pending_dataset = spec.pick.clone();
        if stage.has_curve() {
            self.curve.clear();
            self.progress = (0, 0);
            self.prog_pct = None;
            self.prog_loss = None;
        }
        self.line(Level::Info, &format!("$ {}", spec.display));

        let tx = self.tx.clone();
        let cancel = Arc::clone(&self.cancel);
        std::thread::spawn(move || {
            let code = jobs::run(&spec, cancel, |ev| match ev {
                JobEvent::Line(is_err, s) => {
                    let level = classify_line(is_err, &s);
                    let _ = tx.send(Msg::Line(level, s));
                }
                JobEvent::Prog(p) => {
                    let _ = tx.send(Msg::Prog(p));
                }
            });
            let ok = code == 0;
            let _ = tx.send(Msg::Line(
                if ok { Level::Ok } else { Level::Err },
                format!("{}：进程结束，退出码 {}", spec.stage.label(), code),
            ));
            let _ = tx.send(Msg::Finished {
                ok,
                what: spec.stage.label().to_string(),
            });
        });
    }

    fn drain(&mut self) {
        let mut msgs = Vec::new();
        while let Ok(m) = self.rx.try_recv() {
            msgs.push(m);
        }
        for msg in msgs {
            match msg {
                Msg::Line(level, s) => self.line(level, &s),
                Msg::Prog(p) => {
                    self.progress = (p.step, p.total);
                    if p.pct.is_some() {
                        self.prog_pct = p.pct;
                    }
                    if let Some(l) = p.loss {
                        self.prog_loss = Some(l);
                        self.curve.push(l);
                    }
                }
                Msg::Finished { ok, what } => {
                    self.running = None;
                    if ok {
                        // 导入数据集成功：自动选中新数据集，并清空训练文件 / 粘贴文本
                        if let Some(name) = self.pending_dataset.take() {
                            self.params.data.dataset = name;
                            self.params.data.import_file.clear();
                            self.params.data.import_text.clear();
                        }
                    } else {
                        self.pending_dataset = None;
                    }
                    self.refresh_env();
                    if ok {
                        self.line(Level::Ok, &format!("「{}」完成", what));
                    }
                }
            }
        }
    }

    /* ---------------- 对话桥事件 ---------------- */

    fn drain_chat(&mut self) {
        let events = match self.chat.as_mut() {
            Some(p) => p.poll(),
            None => return,
        };
        for ev in events {
            match ev {
                ChatEvent::Status(msg) => self.line(Level::Muted, &format!("[对话] {msg}")),
                ChatEvent::Ready(info) => {
                    self.chat_loading = false;
                    let mut desc = format!(
                        "[对话] 模型已加载：{}/{} · step {} · {}",
                        info.source, info.tag, info.step, info.device
                    );
                    if let (Some(l), Some(e)) = (info.n_layer, info.n_embd) {
                        desc.push_str(&format!(" · {l} 层 / {e} 维"));
                    }
                    if let Some(v) = info.vocab_size {
                        desc.push_str(&format!(" · 词表 {v}"));
                    }
                    if let Some(b) = info.val_bpb {
                        desc.push_str(&format!(" · val bpb {b:.4}"));
                    }
                    self.line(Level::Ok, &desc);
                    self.chat_ready = Some(info);
                }
                ChatEvent::Token(t) => {
                    // 特殊符号（<|bos|> 之类）不当回复显示；桥进程已过滤，这里再补一道保险
                    let s = t.trim();
                    if !(s.starts_with("<|") && s.ends_with("|>")) {
                        self.streaming.push_str(&t);
                    }
                }
                ChatEvent::Done {
                    tokens,
                    truncated,
                } => {
                    if self.chat_generating {
                        let text = std::mem::take(&mut self.streaming);
                        let shown = if text.trim().is_empty() {
                            "（空回复：模型一步就停了，多半是还没学会对话格式——加大 SFT/预训练步数与数据量，或把 temperature 调低再试）".to_string()
                        } else {
                            text
                        };
                        self.messages.push(Message {
                            role: Role::Assistant,
                            text: shown,
                        });
                        self.chat_generating = false;
                        let tail = if truncated {
                            "（达到 max_tokens 截断）"
                        } else {
                            ""
                        };
                        self.line(
                            Level::Muted,
                            &format!("[对话] 生成完成：{tokens} tokens{tail}"),
                        );
                    }
                }
                ChatEvent::Error(msg) => {
                    self.line(Level::Err, &format!("[对话] {msg}"));
                    if self.chat_loading {
                        self.chat_loading = false;
                        self.chat_ready = None;
                    }
                    if self.chat_generating {
                        let text = std::mem::take(&mut self.streaming);
                        if !text.trim().is_empty() {
                            self.messages.push(Message {
                                role: Role::Assistant,
                                text: format!("{text}（生成中断）"),
                            });
                        }
                        self.chat_generating = false;
                    }
                }
                ChatEvent::Stderr(s) => self.line(Level::Muted, &s),
                ChatEvent::Exited(code) => {
                    if let Some(mut proc) = self.chat.take() {
                        proc.kill();
                    }
                    self.chat_loading = false;
                    self.chat_generating = false;
                    self.chat_ready = None;
                    let text = std::mem::take(&mut self.streaming);
                    if !text.trim().is_empty() {
                        self.messages.push(Message {
                            role: Role::Assistant,
                            text: format!("{text}（进程已退出）"),
                        });
                    }
                    let code_s = code
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "未知".to_string());
                    self.line(
                        Level::Warn,
                        &format!("[对话] 对话进程已退出（退出码 {code_s}）"),
                    );
                }
            }
        }
    }

    fn start_chat_load(&mut self) {
        if let Some(mut proc) = self.chat.take() {
            proc.kill();
        }
        self.chat_loading = false;
        self.chat_generating = false;
        self.chat_ready = None;
        self.messages.clear();
        self.streaming.clear();
        if self.params.chat.model_tag.trim().is_empty() {
            self.line(
                Level::Warn,
                "[对话] 先在上面选一个模型（训练出 checkpoint 后这里会出现）",
            );
            return;
        }
        if !self.env_status.project_ok {
            self.line(
                Level::Err,
                "[对话] 工程目录无效：先在「连接与环境」里设好目录",
            );
            return;
        }
        let bridge = env::bridge_script(&self.root);
        match ChatProc::spawn(
            &bridge,
            &self.project_dir,
            &self.base_dir,
            &self.params.python_custom,
            self.params.torch_compile_disable,
            &self.params.device,
            &self.params.chat,
        ) {
            Ok(proc) => {
                self.chat = Some(proc);
                self.chat_loading = true;
                let step_txt = if self.params.chat.step > 0 {
                    format!("step {}", self.params.chat.step)
                } else {
                    "最新 step".to_string()
                };
                self.line(
                    Level::Info,
                    &format!(
                        "[对话] 启动对话桥：{}/{} · {}",
                        self.params.chat.source, self.params.chat.model_tag, step_txt
                    ),
                );
            }
            Err(e) => self.line(Level::Err, &format!("[对话] {e}")),
        }
    }

    fn send_chat(&mut self) {
        if self.chat_generating {
            return;
        }
        if self.chat_ready.is_none() {
            self.line(Level::Warn, "[对话] 模型还没加载好，先点「加载模型」");
            return;
        }
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        let res = match self.chat.as_mut() {
            Some(p) => p.send_chat(
                &text,
                self.params.chat.max_tokens,
                self.params.chat.temperature,
                self.params.chat.top_k,
            ),
            None => Err("对话进程不在了，请重新加载模型".to_string()),
        };
        match res {
            Ok(()) => {
                self.messages.push(Message {
                    role: Role::User,
                    text,
                });
                self.input.clear();
                self.streaming.clear();
                self.chat_generating = true;
            }
            Err(e) => self.line(Level::Err, &format!("[对话] {e}")),
        }
    }

    fn stop_chat(&mut self) {
        let Some(mut proc) = self.chat.take() else {
            return;
        };
        proc.kill();
        let was_gen = self.chat_generating;
        self.chat_loading = false;
        self.chat_generating = false;
        self.chat_ready = None;
        let text = std::mem::take(&mut self.streaming);
        if !text.trim().is_empty() {
            self.messages.push(Message {
                role: Role::Assistant,
                text: format!("{text}（已停止）"),
            });
        }
        self.line(
            Level::Warn,
            if was_gen {
                "[对话] 已停止生成并断开对话进程"
            } else {
                "[对话] 已断开对话进程"
            },
        );
    }

    fn clear_chat(&mut self) {
        if let Some(proc) = self.chat.as_mut() {
            if self.chat_ready.is_some() {
                let _ = proc.send_clear();
            }
        }
        self.messages.clear();
        self.streaming.clear();
        self.line(Level::Muted, "[对话] 对话已清空（模型上下文一起重置）");
    }

    /* ---------------- 弹窗 ---------------- */

    fn ui_delete_dataset_dialog(&mut self, ctx: &egui::Context) {
        let Some(name) = self.del_dataset.clone() else {
            return;
        };
        let dir = env::dataset_dir(&self.base_dir, &name);
        let tok_dir = env::tokenizer_dir_for(&self.base_dir, &name);
        let is_current = self.params.data.dataset.trim() == name.trim();
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("删除确认")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(460.0);
                ui.label(
                    RichText::new(format!("删除数据集「{name}」？"))
                        .color(theme::TEXT)
                        .size(15.0),
                );
                ui.add_space(6.0);
                let body = format!(
                    "会整个删掉：\n{}\n{}\n（数据集分片、input.txt、meta.json 与对应词表）",
                    dir.display(),
                    tok_dir.display()
                );
                ui.label(RichText::new(body).color(theme::MUTED).size(13.0));
                ui.add_space(4.0);
                ui.label(RichText::new("删掉就找不回来了").color(theme::ERR).size(13.0));
                if is_current {
                    ui.label(
                        RichText::new("这是当前选中的数据集，删除后会切回官方数据（ClimbMix）")
                            .color(theme::WARN)
                            .size(13.0),
                    );
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("删除").color(theme::ERR))
                                .min_size(egui::Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        confirm = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("取消").color(theme::MUTED))
                                .min_size(egui::Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });
        if confirm {
            self.del_dataset = None;
            match env::delete_dataset(&self.base_dir, &name) {
                Ok(dirs) => {
                    let list = dirs
                        .iter()
                        .map(|d| d.display().to_string())
                        .collect::<Vec<_>>()
                        .join("，");
                    self.line(Level::Ok, &format!("已删除数据集「{name}」：{list}"));
                }
                Err(e) => self.line(Level::Err, &format!("删除数据集失败：{e}")),
            }
            if is_current {
                self.params.data.dataset.clear();
            }
            self.refresh_env();
        } else if cancel {
            self.del_dataset = None;
        }
    }

    fn ui_delete_dialog(&mut self, ctx: &egui::Context) {
        let Some((source, tag)) = self.del_target.clone() else {
            return;
        };
        let dir = env::checkpoints_root(&self.base_dir, &source).join(&tag);
        let loaded_same = self
            .chat_ready
            .as_ref()
            .map(|c| c.source == source && c.tag == tag)
            .unwrap_or(false)
            || (self.chat_loading && self.params.chat.source == source && self.params.chat.model_tag == tag);
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("删除确认")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(460.0);
                ui.label(
                    RichText::new(format!("删除模型「{source}/{tag}」？"))
                        .color(theme::TEXT)
                        .size(15.0),
                );
                ui.add_space(6.0);
                let body = format!(
                    "会整个删掉这个目录（含所有步数）：\n{}\nmodel_*.pt / meta_*.json / optim_*_rank*.pt",
                    dir.display()
                );
                ui.label(RichText::new(body).color(theme::MUTED).size(13.0));
                ui.add_space(4.0);
                ui.label(RichText::new("删掉就找不回来了").color(theme::ERR).size(13.0));
                if loaded_same {
                    ui.label(
                        RichText::new("这个模型正在对话面板里使用，建议先点「停止」")
                            .color(theme::WARN)
                            .size(13.0),
                    );
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("删除").color(theme::ERR))
                                .min_size(egui::Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        confirm = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("取消").color(theme::MUTED))
                                .min_size(egui::Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });
        if confirm {
            self.del_target = None;
            if loaded_same {
                self.stop_chat();
            }
            match env::delete_model(&self.base_dir, &source, &tag) {
                Ok(dir) => self.line(Level::Ok, &format!("已删除模型目录：{}", dir.display())),
                Err(e) => self.line(Level::Err, &format!("删除失败：{e}")),
            }
            self.refresh_env();
        } else if cancel {
            self.del_target = None;
        }
    }

    /// 「连接与环境」独立窗口：配置不再每个 tab 重复摆，顶栏「环境」或左栏摘要行「环境…」打开
    fn ui_env_window(&mut self, ctx: &egui::Context) {
        if !self.env_open {
            return;
        }
        let mut open = true;
        egui::Window::new(RichText::new("连接与环境").size(16.0).strong().color(theme::TEXT))
            .open(&mut open)
            .default_size(egui::Vec2::new(600.0, 660.0))
            .min_size(egui::Vec2::new(440.0, 320.0))
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("env_scroll")
                    .auto_shrink([false; 2])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        self.ui_env(ui);
                    });
            });
        if !open {
            self.env_open = false;
        }
    }

    fn ui_help(&mut self, ctx: &egui::Context) {
        if !self.help_open {
            return;
        }
        let scr = ctx.content_rect();
        let w = (scr.width() * 0.62).clamp(620.0, 860.0);
        let h = (scr.height() * 0.70).clamp(360.0, 760.0);
        let mut open = true;
        egui::Window::new(RichText::new("参数说明").size(16.0).strong().color(theme::TEXT))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .fixed_size(egui::Vec2::new(w, h))
            .frame(
                egui::Frame::new()
                    .fill(theme::CARD)
                    .corner_radius(egui::CornerRadius::same(theme::R_CARD))
                    .stroke(egui::Stroke::new(1.0, theme::LINE_C))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(
                        "紫字是参数名，绿字是默认值；默认值按本机 CPU 小模型体验设过，与脚本默认的差异写在说明里",
                    )
                    .size(13.0)
                    .color(theme::MUTED),
                );
                ui.add_space(8.0);
                let mut sa = ScrollArea::vertical().auto_shrink([false; 2]);
                if self.help_pin > 0 {
                    self.help_pin -= 1;
                    sa = sa.scroll_offset(egui::Vec2::ZERO);
                }
                sa.show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let def = Params::default();
                    for g in help::groups(&def) {
                        theme::help_section(ui, g.title);
                        for row in &g.rows {
                            theme::help_line(ui, row.name, row.cn, &row.val, row.desc);
                        }
                    }
                });
            });
        if !open {
            self.help_open = false;
        }
    }

    /* ---------------- 中间日志 / 曲线 ---------------- */

    fn ui_log(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(egui::CornerRadius::same(theme::R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new("训练曲线 / loss")
                        .size(15.0)
                        .strong()
                        .color(theme::TEXT),
                );
                ui.add_space(8.0);
                if self.curve.len() < 2 {
                    ui.label(
                        RichText::new("跑「预训练 / SFT / RL」时这里实时画 loss 走势。")
                            .color(theme::MUTED)
                            .size(13.0),
                    );
                } else {
                    theme::draw_curve(ui, &self.curve);
                }
            });
        ui.add_space(12.0);

        let lines = std::mem::take(&mut self.log);
        let mut cleared = false;
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(egui::CornerRadius::same(theme::R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("运行日志")
                            .size(15.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::ghost(ui, "清空").clicked() {
                            cleared = true;
                        }
                        ui.label(
                            RichText::new(format!("{} 行", lines.len()))
                                .color(theme::MUTED)
                                .size(13.0),
                        );
                    });
                });
                ui.add_space(8.0);
                let skip = lines.len().saturating_sub(LOG_VIEW);
                ScrollArea::vertical()
                    .id_salt("log_scroll")
                    .auto_shrink([false; 2])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if skip > 0 {
                            ui.label(
                                RichText::new(format!(
                                    "（上面 {} 行没画，只留最近 {} 行）",
                                    skip, LOG_VIEW
                                ))
                                .color(theme::MUTED)
                                .size(12.5),
                            );
                        }
                        for (i, (level, text)) in lines[skip..].iter().enumerate() {
                            theme::log_row(ui, *level, text, i % 2 == 1);
                        }
                    });
            });
        self.log = lines;
        if cleared {
            self.log.clear();
        }
    }

    /* ---------------- 右侧聊天面板 ---------------- */

    fn ui_chat(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(egui::CornerRadius::same(theme::R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_width((avail.x - 24.0).max(200.0));
                ui.set_min_height((avail.y - 24.0).max(300.0));
                ui.set_width(ui.available_width());

                // 标题 + 状态
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("对话")
                            .size(15.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    if self.chat_loading {
                        ui.spinner();
                        ui.label(RichText::new("加载模型中…").size(12.5).color(theme::MUTED));
                    } else if self.chat_generating {
                        ui.spinner();
                        ui.label(RichText::new("生成中…").size(12.5).color(theme::ACCENT));
                    } else if let Some(info) = &self.chat_ready {
                        ui.label(
                            RichText::new(format!("{}/{} · step {}", info.source, info.tag, info.step))
                                .size(12.5)
                                .color(theme::OK),
                        );
                    } else {
                        ui.label(RichText::new("未加载").size(12.5).color(theme::MUTED));
                    }
                });
                ui.add_space(6.0);

                // 模型下拉（每行尾带 × 删除）
                let selected_label = self
                    .selected_model()
                    .map(env::model_label)
                    .unwrap_or_else(|| "（没有 checkpoint）".to_string());
                let mut pick_model: Option<usize> = None;
                let mut ask_delete: Option<(String, String)> = None;
                let combo_w = (ui.available_width() - 12.0).max(160.0);
                theme::dropdown_ui(ui, &selected_label, combo_w, |ui| {
                    if self.models.is_empty() {
                        ui.label(
                            RichText::new("还没有 checkpoint：先跑预训练 / SFT")
                                .size(13.0)
                                .color(theme::MUTED),
                        );
                    }
                    for (i, m) in self.models.iter().enumerate() {
                        let is_sel = m.source == self.params.chat.source
                            && m.tag == self.params.chat.model_tag;
                        let label = env::model_label(m);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let btn_w = 20.0;
                            let name_w = (ui.available_width() - theme::scroll_reserve(ui) - btn_w - 4.0)
                                .max(80.0);
                            let picked = ui
                                .allocate_ui_with_layout(
                                    egui::Vec2::new(name_w, 22.0),
                                    egui::Layout::left_to_right(egui::Align::Center),
                                    |ui| {
                                        ui.add(egui::Button::selectable(
                                            is_sel,
                                            RichText::new(&label).size(13.5),
                                        ))
                                        .clicked()
                                    },
                                )
                                .inner;
                            if picked {
                                pick_model = Some(i);
                                ui.close();
                            }
                            let del = ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("×").color(theme::ERR).size(15.0),
                                    )
                                    .frame(false)
                                    .min_size(egui::Vec2::new(btn_w, btn_w)),
                                )
                                .on_hover_text("删除这个模型目录（全部步数）");
                            if del.clicked() {
                                ask_delete = Some((m.source.clone(), m.tag.clone()));
                                ui.close();
                            }
                        });
                    }
                });
                if let Some(i) = pick_model {
                    if let Some(m) = self.models.get(i) {
                        self.params.chat.source = m.source.clone();
                        self.params.chat.model_tag = m.tag.clone();
                        self.params.chat.step = -1;
                        self.reload_chat_steps();
                    }
                }
                if let Some(t) = ask_delete {
                    self.del_target = Some(t);
                }

                // 选中模型 / 已加载模型的信息行
                let mut info_parts: Vec<String> = Vec::new();
                if let Some(m) = self.selected_model() {
                    if let Some(b) = m.val_bpb {
                        info_parts.push(format!("val bpb {b:.3}"));
                    }
                    info_parts.push(format!("最新 step {}", m.latest_step));
                }
                if let Some(ci) = &self.chat_ready {
                    info_parts.push(format!("已加载 step {}", ci.step));
                    info_parts.push(ci.device.clone());
                    if let (Some(l), Some(e)) = (ci.n_layer, ci.n_embd) {
                        info_parts.push(format!("{l}层/{e}维"));
                    }
                    if let Some(v) = ci.vocab_size {
                        info_parts.push(format!("词表 {v}"));
                    }
                }
                if !info_parts.is_empty() {
                    // 拆成多个 label 用 horizontal_wrapped 排，换行只落在分隔符处，不会把“维”拆到下一行
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        for (i, part) in info_parts.iter().enumerate() {
                            if i > 0 {
                                ui.label(RichText::new(" · ").size(12.5).color(theme::LINE_C));
                            }
                            ui.label(RichText::new(part).size(12.5).color(theme::MUTED));
                        }
                    });
                }
                ui.add_space(4.0);

                // 加载步数下拉
                let mut pick_step: Option<i64> = None;
                {
                    let latest = self.selected_model().map(|m| m.latest_step).unwrap_or(0);
                    let cur = if self.params.chat.step > 0 {
                        format!("step {}", self.params.chat.step)
                    } else if latest > 0 {
                        format!("最新步（step {latest}）")
                    } else {
                        "最新步".to_string()
                    };
                    let steps = self.chat_steps.clone();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        theme::label_cell(ui, "加载步数");
                        let w = (ui.available_width() - theme::scroll_reserve(ui)).max(120.0);
                        theme::dropdown_ui(ui, &cur, w, |ui| {
                            if ui
                                .add(egui::Button::selectable(
                                    self.params.chat.step <= 0,
                                    RichText::new("最新步（自动）").size(14.0),
                                ))
                                .clicked()
                            {
                                pick_step = Some(-1);
                                ui.close();
                            }
                            for &s in &steps {
                                if ui
                                    .add(egui::Button::selectable(
                                        self.params.chat.step == s as i64,
                                        RichText::new(format!("step {s}")).size(14.0),
                                    ))
                                    .clicked()
                                {
                                    pick_step = Some(s as i64);
                                    ui.close();
                                }
                            }
                        });
                    });
                }
                if let Some(s) = pick_step {
                    self.params.chat.step = s;
                }

                // 生成参数
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.spacing_mut().slider_width = 86.0;
                    ui.label(RichText::new("temperature").size(12.5).color(theme::MUTED));
                    ui.add(
                        egui::Slider::new(&mut self.params.chat.temperature, 0.0..=1.5)
                            .fixed_decimals(2),
                    );
                    ui.label(RichText::new("top_k").size(12.5).color(theme::MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.params.chat.top_k)
                            .speed(1.0)
                            .range(1..=5000),
                    );
                    ui.label(RichText::new("max_tokens").size(12.5).color(theme::MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.params.chat.max_tokens)
                            .speed(4.0)
                            .range(16..=2048),
                    );
                });
                ui.add_space(4.0);

                // 操作按钮
                ui.horizontal(|ui| {
                    let can_load = !self.chat_loading
                        && !self.chat_generating
                        && self.selected_model().is_some();
                    let load_text = if self.chat.is_some() { "重新加载" } else { "加载模型" };
                    if theme::accent_btn(ui, load_text, can_load).clicked() {
                        self.start_chat_load();
                    }
                    let can_stop = self.chat.is_some();
                    if ui
                        .add_enabled(
                            can_stop,
                            egui::Button::new(RichText::new("停止").color(if can_stop {
                                theme::ERR
                            } else {
                                theme::MUTED
                            })),
                        )
                        .clicked()
                    {
                        self.stop_chat();
                    }
                    if theme::ghost(ui, "清空对话").clicked() {
                        self.clear_chat();
                    }
                });
                ui.add_space(6.0);

                // 消息区
                let msg_h = (ui.available_height() - 112.0).max(140.0);
                ScrollArea::vertical()
                    .id_salt("chat_scroll")
                    .max_height(msg_h)
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if self.messages.is_empty()
                            && self.streaming.is_empty()
                            && !self.chat_loading
                        {
                            ui.add_space(12.0);
                            ui.label(
                                RichText::new(
                                    "先选一个 checkpoint 点「加载模型」，加载好后在这里输入消息。\n模型只加载一次，之后每轮对话都复用这个常驻进程。",
                                )
                                .size(13.0)
                                .color(theme::MUTED),
                            );
                        }
                        if self.chat_loading {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(
                                    RichText::new("正在加载模型与分词器，首次加载需要几秒…")
                                        .size(13.0)
                                        .color(theme::MUTED),
                                );
                            });
                        }
                        for m in &self.messages {
                            bubble(ui, m.role, &m.text);
                            ui.add_space(4.0);
                        }
                        if self.chat_generating && !self.streaming.is_empty() {
                            let live = format!("{}▌", self.streaming);
                            bubble(ui, Role::Assistant, &live);
                        }
                    });

                ui.add_space(6.0);

                // 输入框
                let resp = ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .hint_text("输入消息，Enter 发送，Shift+Enter 换行")
                        .desired_rows(2)
                        .desired_width(ui.available_width())
                        .frame(theme::field_frame()),
                );
                let enter = resp.has_focus()
                    && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                let can_send = self.chat_ready.is_some()
                    && !self.chat_generating
                    && !self.input.trim().is_empty();
                ui.horizontal(|ui| {
                    if self.chat_generating {
                        ui.label(RichText::new("生成中…").size(12.5).color(theme::ACCENT));
                    } else if self.chat_loading {
                        ui.label(RichText::new("模型加载中…").size(12.5).color(theme::MUTED));
                    } else if self.chat_ready.is_none() {
                        ui.label(RichText::new("加载模型后可发送").size(12.5).color(theme::MUTED));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::accent_btn(ui, "发送", can_send).clicked() {
                            self.send_chat();
                        }
                    });
                });
                if enter && can_send {
                    self.send_chat();
                }
            });
    }
}

/// 聊天气泡：用户靠右（紫底），助手靠左（卡其底），自动换行
fn bubble(ui: &mut egui::Ui, role: Role, text: &str) {
    let user = role == Role::User;
    let fill = if user {
        theme::BUBBLE_USER
    } else {
        theme::CARD_ALT
    };
    let max_w = (ui.available_width() * 0.84).max(140.0);
    let draw = |ui: &mut egui::Ui| {
        egui::Frame::new()
            .fill(fill)
            .corner_radius(egui::CornerRadius::same(10))
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_max_width(max_w);
                ui.add(
                    egui::Label::new(RichText::new(text).size(14.5).color(theme::TEXT)).wrap(),
                );
            });
    };
    if user {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| draw(ui));
    } else {
        draw(ui);
    }
}

/// 子进程输出行按关键字分个颜色档
fn classify_line(is_err: bool, s: &str) -> Level {
    let lower = s.to_lowercase();
    if lower.contains("traceback")
        || lower.contains("error")
        || lower.contains("assertion")
        || s.contains("失败")
    {
        Level::Err
    } else if lower.contains("warning") || lower.contains("warn") {
        Level::Warn
    } else if s.contains("Saved")
        || s.contains("saved")
        || s.contains("✅")
        || lower.contains("successfully")
        || lower.contains("complete")
    {
        Level::Ok
    } else if is_err {
        Level::Warn
    } else {
        Level::Info
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain();
        self.drain_chat();
        ctx.request_repaint_after(std::time::Duration::from_millis(80));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.ui_body(ui);
    }
}

impl App {
    pub(crate) fn ui_body(&mut self, ui: &mut egui::Ui) {
        if ui.ctx().global_style().visuals.panel_fill != theme::BG {
            theme::apply_look(ui.ctx());
        }

        // 顶栏
        egui::Panel::top("head")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("RustChat")
                            .size(19.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.label(
                        RichText::new("训练 · 对话控制台")
                            .size(13.0)
                            .color(theme::MUTED),
                    );
                    ui.add_space(12.0);
                    theme::status_pill(
                        ui,
                        self.running.map(|s| s.busy_label()),
                        self.progress.0,
                        self.progress.1,
                        self.prog_pct,
                        self.prog_loss,
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_stop = self.running.is_some();
                        if ui
                            .add_enabled(
                                can_stop,
                                egui::Button::new(RichText::new("停止").color(if can_stop {
                                    theme::ERR
                                } else {
                                    theme::MUTED
                                })),
                            )
                            .clicked()
                        {
                            self.cancel.store(true, Ordering::Relaxed);
                            self.line(Level::Warn, "已请求停止：正在结束当前子进程…");
                        }
                        if theme::ghost(ui, "刷新").clicked() {
                            self.refresh_env();
                            self.line(Level::Muted, "环境与模型列表已刷新");
                        }
                        ui.add_space(4.0);
                        if theme::ghost(ui, "环境").clicked() {
                            self.env_open = !self.env_open;
                        }
                        ui.add_space(4.0);
                        if theme::ghost(ui, "参数说明").clicked() {
                            self.help_open = !self.help_open;
                            if self.help_open {
                                self.help_pin = 4;
                            }
                        }
                        ui.add_space(4.0);
                        if theme::ghost(ui, "重置参数").clicked() {
                            self.reset_params();
                        }
                    });
                });
            });

        // 左栏：环境 + 阶段表单
        egui::Panel::left("side")
            .resizable(false)
            .default_size(SIDE_W)
            .min_size(SIDE_W)
            .max_size(SIDE_W)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| {
                self.ui_tab_bar(ui);
                let mut scroll = ScrollArea::vertical().auto_shrink([false; 2]);
                if self.pin_side_top > 0 {
                    self.pin_side_top -= 1;
                    scroll = scroll.scroll_offset(egui::Vec2::ZERO);
                }
                scroll.show(ui, |ui| {
                    self.ui_env_strip(ui);
                    match self.tab {
                        StageTab::Data => self.ui_tab_data(ui),
                        StageTab::Tok => self.ui_tab_tok(ui),
                        StageTab::Base => self.ui_tab_base(ui),
                        StageTab::Eval => self.ui_tab_eval(ui),
                        StageTab::Sft => self.ui_tab_sft(ui),
                        StageTab::Rl => self.ui_tab_rl(ui),
                        StageTab::ChatEval => self.ui_tab_chat_eval(ui),
                        StageTab::Bench => self.ui_tab_bench(ui),
                    }
                });
            });

        // 右栏：聊天
        egui::Panel::right("chat")
            .resizable(true)
            .default_size((ui.max_rect().width() - SIDE_W) / 2.0)
            .min_size(340.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| self.ui_chat(ui));

        // 中栏：曲线 + 日志
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| self.ui_log(ui));

        // 弹窗叠在最上层：先删除确认（数据集 / 模型），再环境窗、参数说明
        self.ui_delete_dataset_dialog(ui.ctx());
        self.ui_delete_dialog(ui.ctx());
        self.ui_env_window(ui.ctx());
        self.ui_help(ui.ctx());
    }
}

pub fn run() -> anyhow::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1320.0, 820.0])
            .with_min_inner_size([1040.0, 660.0])
            .with_title("RustChat · 训练与对话控制台"),
        ..Default::default()
    };
    eframe::run_native(
        "RustChat",
        opts,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
    .map_err(|e| anyhow::anyhow!("界面启动失败: {}", e))
}

#[cfg(test)]
mod ui_snapshot_tests {
    use super::*;

    /// headless 渲染主界面各状态并保存 png，供人工确认布局
    /// 运行：SHOT_DIR=E:\develop\.qtmp cargo test --release snapshot -- --nocapture
    #[test]
    fn snapshot_main_ui() {
        let Some(dir) = std::env::var("SHOT_DIR").ok().filter(|s| !s.trim().is_empty()) else {
            eprintln!("skip snapshot: SHOT_DIR 未设置");
            return;
        };
        let app = App::from_ctx(&egui::Context::default());
        let mut h = egui_kittest::Harness::builder()
            .with_size(egui::vec2(1320.0, 820.0))
            .with_pixels_per_point(1.0)
            .with_context_setup(|ctx| theme::apply_style(ctx))
            .with_accessibility_check(false)
            .build_ui_state(
                |ui, app: &mut App| {
                    app.ui_body(ui);
                },
                app,
            );

        let save = |h: &mut egui_kittest::Harness<'_, App>, name: &str| {
            h.run_steps(2);
            let img = h.render().expect("render");
            let path = std::path::Path::new(&dir).join(name);
            img.save(&path).expect("save png");
            eprintln!("saved {}", path.display());
        };

        save(&mut h, "ui_data.png");

        h.state_mut().tab = StageTab::Base;
        save(&mut h, "ui_base.png");

        h.state_mut().tab = StageTab::Sft;
        save(&mut h, "ui_sft.png");

        h.state_mut().tab = StageTab::Rl;
        save(&mut h, "ui_rl.png");

        h.state_mut().tab = StageTab::Bench;
        save(&mut h, "ui_bench.png");

        h.state_mut().tab = StageTab::Data;
        h.state_mut().env_open = true;
        save(&mut h, "ui_env_open.png");
        h.state_mut().env_open = false;

        h.state_mut().messages = vec![
            Message {
                role: Role::User,
                text: "你好，介绍一下你自己".into(),
            },
            Message {
                role: Role::Assistant,
                text: "我是 nano 小模型，刚完成 SFT，还在继续学习中。".into(),
            },
        ];
        h.state_mut().chat_ready = Some(ChatInfo {
            source: "sft".into(),
            tag: "d4".into(),
            step: 150,
            device: "cpu".into(),
            n_layer: Some(4),
            n_embd: Some(256),
            vocab_size: Some(32768),
            val_bpb: Some(3.595),
        });
        save(&mut h, "ui_chat.png");

        h.state_mut().del_target = Some(("sft".into(), "d4".into()));
        save(&mut h, "ui_delete.png");
        h.state_mut().del_target = None;

        h.state_mut().del_dataset = Some("文本_a5d0b6_2026-12-05 12_23_56".into());
        save(&mut h, "ui_delete_dataset.png");
        h.state_mut().del_dataset = None;

        h.state_mut().help_open = true;
        h.state_mut().help_pin = 4;
        save(&mut h, "ui_help.png");
    }

    fn e2e_enabled() -> bool {
        std::env::var("RUSTCHAT_E2E").map(|v| v == "1").unwrap_or(false)
    }

    /// 真跑一轮 tok_eval：验证 jobs::run 子进程 + 流式日志 + 退出码 + drain
    /// 运行：RUSTCHAT_E2E=1 cargo test --release e2e_stage -- --nocapture
    #[test]
    fn e2e_stage_tok_eval() {
        if !e2e_enabled() {
            eprintln!("skip e2e: RUSTCHAT_E2E != 1");
            return;
        }
        let mut app = App::from_ctx(&egui::Context::default());
        app.start_stage(Stage::TokEval);
        assert!(app.busy(), "应该进入运行态");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while app.busy() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(80));
            app.drain();
        }
        assert!(!app.busy(), "tok_eval 超时");
        let tail: Vec<String> = app
            .log
            .iter()
            .rev()
            .take(8)
            .rev()
            .map(|(_, s)| s.clone())
            .collect();
        eprintln!("---- tok_eval 日志尾部 ----\n{}", tail.join("\n"));
        assert!(
            app.log.iter().any(|(_, s)| s.contains("退出码 0")),
            "tok_eval 应该退出码 0"
        );
    }

    /// 真跑一次对话桥：加载 sft/d4 → 发一轮 → 收流式 token → done
    /// 运行：RUSTCHAT_E2E=1 cargo test --release e2e_chat -- --nocapture
    #[test]
    fn e2e_chat_bridge() {
        if !e2e_enabled() {
            eprintln!("skip e2e: RUSTCHAT_E2E != 1");
            return;
        }
        let mut app = App::from_ctx(&egui::Context::default());
        assert!(
            app.selected_model().is_some(),
            "需要本机已有 checkpoint（如 sft/d4）"
        );
        app.params.chat.max_tokens = 8;
        app.params.chat.temperature = 0.0;
        app.start_chat_load();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
        while app.chat_ready.is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(80));
            app.drain_chat();
            if app.chat.is_none() {
                break;
            }
        }
        assert!(app.chat_ready.is_some(), "对话桥没有 ready");
        eprintln!("ready: {:?}", app.chat_ready.as_ref().map(|i| (&i.source, &i.tag, i.step)));

        app.input = "你好".into();
        app.send_chat();
        assert!(app.chat_generating, "应该进入生成态");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while app.chat_generating && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(50));
            app.drain_chat();
        }
        assert!(!app.chat_generating, "生成超时");
        let reply = app
            .messages
            .iter()
            .rev()
            .find(|m| matches!(m.role, Role::Assistant))
            .expect("应有助手回复");
        eprintln!("回复：{}", reply.text);
        assert!(!reply.text.trim().is_empty(), "回复不应为空");
        app.stop_chat();
    }
}
