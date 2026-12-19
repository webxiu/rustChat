//! forms.rs —— 左侧「连接与环境」卡片 + 8 个阶段标签页表单
//!
//! 这里只管摆控件和收集参数；具体启动子进程都走 `App::start_stage`（gui.rs），
//! 参数默认值和 CLI 翻译分别在 params.rs / jobs.rs。

use crate::env;
use crate::gui::{App, StageTab};
use crate::jobs::Stage;
use crate::theme;
use eframe::egui::{self, RichText};
use std::path::PathBuf;

fn kv(ui: &mut egui::Ui, key: &str, val: &str, color: egui::Color32) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(RichText::new(key).size(12.5).color(theme::MUTED));
        ui.label(RichText::new(val).size(12.5).color(color));
    });
}

/// 千分位计数（1234567 → 1,234,567）
fn human(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

impl App {
    /* ---------------- 环境 ---------------- */

    /// 左栏顶部一行环境摘要：配置全部收进顶栏「环境」窗口，不再每个 tab 重复摆卡片
    pub(crate) fn ui_env_strip(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(egui::CornerRadius::same(theme::R_CARD))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    let e = self.env_status.clone();
                    let ok = |b: bool| if b { theme::OK } else { theme::ERR };
                    let chip = |ui: &mut egui::Ui, k: &str, v: &str, c: egui::Color32| {
                        ui.label(RichText::new(k).size(12.0).color(theme::MUTED));
                        ui.label(RichText::new(v).size(12.0).color(c));
                    };
                    chip(
                        ui,
                        "环境 ",
                        if e.project_ok && e.python_ok {
                            "就绪"
                        } else {
                            "异常"
                        },
                        ok(e.project_ok && e.python_ok),
                    );
                    chip(
                        ui,
                        "  ·  数据 ",
                        &format!("{} 片", e.shards),
                        if e.shards > 0 { theme::OK } else { theme::WARN },
                    );
                    chip(
                        ui,
                        "  ·  词表 ",
                        if e.tokenizer_ok { "就绪" } else { "缺失" },
                        if e.tokenizer_ok { theme::OK } else { theme::WARN },
                    );
                    ui.label(
                        RichText::new(format!(
                            "  ·  模型 base {} / sft {} / rl {}",
                            e.base_tags, e.sft_tags, e.rl_tags
                        ))
                        .size(12.0)
                        .color(theme::MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::ghost(ui, "环境…").clicked() {
                            self.env_open = !self.env_open;
                        }
                    });
                });
            });
        ui.add_space(10.0);
    }

    pub(crate) fn apply_env(&mut self) {
        if self.busy() {
            self.line(theme::Level::Warn, "任务跑着的时候不能切目录，等它结束或点「停止」");
            return;
        }
        let nc = env::norm_path(&self.project_draft);
        if !nc.join("scripts").join("base_train.py").is_file() {
            self.line(
                theme::Level::Err,
                &format!(
                    "rustChat 工程目录无效：{}（缺少 scripts/base_train.py）",
                    nc.display()
                ),
            );
            self.project_draft = self.project_dir.display().to_string();
            return;
        }
        let bd = env::norm_path(&self.base_dir_draft);
        if bd.as_os_str().is_empty() {
            self.line(theme::Level::Err, "缓存目录不能为空");
            self.base_dir_draft = self.base_dir.display().to_string();
            return;
        }
        if let Err(e) = std::fs::create_dir_all(&bd) {
            self.line(
                theme::Level::Err,
                &format!("创建缓存目录失败：{}：{e}", bd.display()),
            );
            return;
        }
        self.project_dir = nc;
        self.base_dir = bd;
        self.project_draft = self.project_dir.display().to_string();
        self.base_dir_draft = self.base_dir.display().to_string();
        self.refresh_env();
        self.line(
            theme::Level::Ok,
            &format!(
                "已切换：工程 = {}，缓存 = {}",
                self.project_dir.display(),
                self.base_dir.display()
            ),
        );
    }

    pub(crate) fn ui_env(&mut self, ui: &mut egui::Ui) {
        // --- 工程目录 ---
        ui.label(RichText::new("rustChat 工程目录").size(12.5).color(theme::MUTED));
        let mut browse_nc = false;
        let mut apply_nc = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.project_draft)
                    .desired_width((ui.available_width() - 126.0).max(140.0))
                    .frame(theme::field_frame()),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
                let applied = self.project_dir.display().to_string();
                let can_apply = !self.busy() && self.project_draft.trim() != applied.trim();
                if ui
                    .add_enabled(
                        can_apply,
                        egui::Button::new(RichText::new("应用").color(theme::ACCENT))
                            .min_size(egui::Vec2::new(48.0, 30.0)),
                    )
                    .clicked()
                {
                    apply_nc = true;
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("浏览…").color(theme::MUTED))
                            .min_size(egui::Vec2::new(64.0, 30.0)),
                    )
                    .clicked()
                {
                    browse_nc = true;
                }
            });
        });
        if browse_nc {
            if let Some(p) = rfd::FileDialog::new()
                .set_directory(&self.project_dir)
                .pick_folder()
            {
                self.project_draft = p.display().to_string();
                self.apply_env();
            }
        } else if apply_nc {
            self.apply_env();
        }

        // --- 缓存根目录 ---
        ui.label(RichText::new("rustChat 缓存目录（RUSTCHAT_BASE_DIR）").size(12.5).color(theme::MUTED));
        let mut browse_bd = false;
        let mut apply_bd = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.base_dir_draft)
                    .desired_width((ui.available_width() - 126.0).max(140.0))
                    .frame(theme::field_frame()),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
                let applied = self.base_dir.display().to_string();
                let can_apply = !self.busy() && self.base_dir_draft.trim() != applied.trim();
                if ui
                    .add_enabled(
                        can_apply,
                        egui::Button::new(RichText::new("应用").color(theme::ACCENT))
                            .min_size(egui::Vec2::new(48.0, 30.0)),
                    )
                    .clicked()
                {
                    apply_bd = true;
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("浏览…").color(theme::MUTED))
                            .min_size(egui::Vec2::new(64.0, 30.0)),
                    )
                    .clicked()
                {
                    browse_bd = true;
                }
            });
        });
        if browse_bd {
            if let Some(p) = rfd::FileDialog::new()
                .set_directory(&self.base_dir)
                .pick_folder()
            {
                self.base_dir_draft = p.display().to_string();
                self.apply_env();
            }
        } else if apply_bd {
            self.apply_env();
        }

        let nc_dirty = self.project_draft.trim() != self.project_dir.display().to_string().trim();
        let bd_dirty = self.base_dir_draft.trim() != self.base_dir.display().to_string().trim();
        if self.busy() {
            ui.label(RichText::new("任务跑完再切目录").color(theme::MUTED).size(12.5));
        } else if nc_dirty || bd_dirty {
            ui.label(RichText::new("改了路径，未应用").color(theme::WARN).size(12.5));
        }

        // --- Python 与依赖 ---
        theme::sub_head(ui, "Python 与依赖");
        theme::text_row(
            ui,
            "python（留空用 .venv）",
            &mut self.params.python_custom,
            "留空 = <rustChat>\\.venv\\Scripts\\python.exe",
        );
        theme::combo_row(
            ui,
            "device-type",
            &mut self.params.device,
            &[
                ("", "自动检测"),
                ("cpu", "cpu"),
                ("cuda", "cuda"),
                ("mps", "mps"),
            ],
            170.0,
        );
        theme::combo_row(
            ui,
            "uv sync --extra",
            &mut self.params.uv_extra,
            &[
                ("cpu", "cpu（CPU 版 torch）"),
                ("gpu", "gpu（CUDA 12.8 版）"),
                ("", "不指定"),
            ],
            200.0,
        );
        theme::check_row(ui, "uv sync --group dev（开发依赖）", &mut self.params.dev_group);
        theme::check_row(
            ui,
            "禁用 torch.compile（Windows 无 MSVC 需要）",
            &mut self.params.torch_compile_disable,
        );
        ui.add_space(6.0);
        if theme::primary(ui, "安装依赖（uv sync）", !self.busy()).clicked() {
            self.start_stage(Stage::Install);
        }

        // --- 环境状态 ---
        ui.add_space(6.0);
        theme::sub_head(ui, "环境状态");
        let e = self.env_status.clone();
        let ok_c = |b: bool| if b { theme::OK } else { theme::ERR };
        kv(
            ui,
            "rustChat 工程：",
            if e.project_ok {
                "有效"
            } else {
                "无效（缺 scripts/base_train.py）"
            },
            ok_c(e.project_ok),
        );
        let py_val = if e.python_path.is_empty() {
            "未找到".to_string()
        } else {
            e.python_path.clone()
        };
        kv(ui, "Python：", &py_val, ok_c(e.python_ok));
        kv(
            ui,
            "uv：",
            if e.uv_ok {
                "可用"
            } else {
                "未找到（安装依赖需要 uv）"
            },
            ok_c(e.uv_ok),
        );
        kv(
            ui,
            "当前数据集：",
            if e.dataset.trim().is_empty() {
                "官方数据（ClimbMix）"
            } else {
                e.dataset.as_str()
            },
            theme::MUTED,
        );
        kv(
            ui,
            "数据分片：",
            &format!("{} 个 parquet", e.shards),
            if e.shards > 0 { theme::OK } else { theme::WARN },
        );
        kv(
            ui,
            "分词器：",
            if e.tokenizer_ok {
                "已就绪"
            } else {
                "缺失（需先跑 tok_train）"
            },
            if e.tokenizer_ok { theme::OK } else { theme::WARN },
        );
        kv(
            ui,
            "任务缓存：",
            &format!("{} 个任务目录（task_data）", e.task_dirs),
            theme::MUTED,
        );
        kv(
            ui,
            "checkpoints：",
            &format!("base {} · sft {} · rl {} 个 tag", e.base_tags, e.sft_tags, e.rl_tags),
            if e.base_tags + e.sft_tags + e.rl_tags > 0 {
                theme::OK
            } else {
                theme::MUTED
            },
        );

        // --- 目录：数据 / 输出 都能一键打开 ---
        ui.add_space(6.0);
        theme::sub_head(ui, "目录（数据 / 输出，点「打开」用资源管理器查看）");
        let bd = self.base_dir.clone();
        let rows: Vec<(&str, PathBuf)> = vec![
            ("数据·官方", bd.join("base_data_climbmix")),
            ("数据·自定义", env::datasets_root(&bd)),
            ("词表", env::tokenizer_dir_for(&bd, "")),
            ("输出·预训练", env::checkpoints_root(&bd, "base")),
            ("输出·SFT", env::checkpoints_root(&bd, "sft")),
            ("输出·RL", env::checkpoints_root(&bd, "rl")),
        ];
        let mut open_dir: Option<PathBuf> = None;
        for (label, p) in &rows {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.allocate_ui_with_layout(
                    egui::Vec2::new(76.0, 20.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(RichText::new(*label).size(12.5).color(theme::MUTED));
                    },
                );
                let pw = (ui.available_width() - 56.0).max(80.0);
                ui.allocate_ui_with_layout(
                    egui::Vec2::new(pw, 20.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(RichText::new(p.display().to_string()).size(12.0).color(theme::TEXT));
                    },
                );
                if ui
                    .add(
                        egui::Button::new(RichText::new("打开").color(theme::ACCENT))
                            .min_size(egui::Vec2::new(48.0, 24.0)),
                    )
                    .clicked()
                {
                    open_dir = Some(p.clone());
                }
            });
        }
        if let Some(p) = open_dir {
            if let Err(msg) = env::open_dir(&p) {
                self.line(theme::Level::Err, &msg);
            }
        }
    }

    /* ---------------- 阶段标签栏 ---------------- */

    pub(crate) fn ui_tab_bar(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(egui::CornerRadius::same(theme::R_CARD))
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::Vec2::new(6.0, 6.0);
                    ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 5.0);
                    for t in StageTab::ALL {
                        if ui
                            .add(egui::Button::selectable(
                                self.tab == t,
                                RichText::new(t.label()).size(13.5),
                            ))
                            .clicked()
                        {
                            self.tab = t;
                            self.pin_side_top = 4;
                        }
                    }
                });
            });
        ui.add_space(12.0);
    }

    /* ---------------- 数据 ---------------- */

    pub(crate) fn ui_tab_data(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "1", "训练数据", |ui| {
            // --- 数据集下拉（官方 ClimbMix + 自定义导入的；自定义行尾 × 可删）---
            let selected_ds = self.params.data.dataset.clone();
            let sel_label = if selected_ds.trim().is_empty() {
                "官方数据（ClimbMix）".to_string()
            } else {
                selected_ds.clone()
            };
            let mut pick_ds: Option<String> = None;
            let mut ask_del: Option<String> = None;
            let datasets = self.datasets.clone();
            let busy = self.busy();
            let combo_w = (ui.available_width() - 16.0).max(160.0);
            theme::dropdown_ui(ui, &sel_label, combo_w, |ui| {
                if ui
                    .add(egui::Button::selectable(
                        selected_ds.trim().is_empty(),
                        RichText::new("官方数据（ClimbMix）").size(14.0),
                    ))
                    .clicked()
                {
                    pick_ds = Some(String::new());
                    ui.close();
                }
                for d in &datasets {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let btn_w = 20.0;
                        let name_w = (ui.available_width() - theme::scroll_reserve(ui) - btn_w - 4.0)
                            .max(80.0);
                        let is_sel = selected_ds == d.name;
                        let picked = ui
                            .allocate_ui_with_layout(
                                egui::Vec2::new(name_w, 22.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.add(egui::Button::selectable(
                                        is_sel,
                                        RichText::new(&d.name).size(13.5),
                                    ))
                                    .clicked()
                                },
                            )
                            .inner;
                        if picked {
                            pick_ds = Some(d.name.clone());
                            ui.close();
                        }
                        let del = ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(
                                    RichText::new("×").color(theme::ERR).size(15.0),
                                )
                                .frame(false)
                                .min_size(egui::Vec2::new(btn_w, btn_w)),
                            )
                            .on_hover_text("删除数据集（datasets 目录 + 对应词表）");
                        if del.clicked() {
                            ask_del = Some(d.name.clone());
                            ui.close();
                        }
                    });
                }
            });
            if let Some(v) = pick_ds {
                self.params.data.dataset = v;
                self.refresh_env();
            }
            if let Some(n) = ask_del {
                self.del_dataset = Some(n);
            }

            // --- 当前数据集状态 ---
            let cur = self.params.data.dataset.trim().to_string();
            let bd = self.base_dir.clone();
            let cur_for_dir = cur.clone();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let data_dir = if cur_for_dir.is_empty() {
                    bd.join("base_data_climbmix")
                } else {
                    env::dataset_dir(&bd, &cur_for_dir)
                };
                if theme::ghost(ui, "打开数据目录").clicked() {
                    if let Err(msg) = env::open_dir(&data_dir) {
                        self.line(theme::Level::Err, &msg);
                    }
                }
                let tok_dir = env::tokenizer_dir_for(&bd, &cur_for_dir);
                if theme::ghost(ui, "打开词表目录").clicked() {
                    if let Err(msg) = env::open_dir(&tok_dir) {
                        self.line(theme::Level::Err, &msg);
                    }
                }
            });
            if cur.is_empty() {
                let st = format!(
                    "已缓存 {} 个数据分片（{}）",
                    self.env_status.shards,
                    self.base_dir.join("base_data_climbmix").display()
                );
                theme::note(
                    ui,
                    &st,
                    if self.env_status.shards > 0 {
                        theme::MUTED
                    } else {
                        theme::WARN
                    },
                );
            } else if let Some(d) = self.datasets.iter().find(|d| d.name == cur) {
                let st = format!(
                    "{} 字符 / {} 文档 · {} 个分片 · 词表 {}",
                    human(d.chars),
                    human(d.documents),
                    d.shards,
                    if d.tokenizer_ok {
                        "已就绪"
                    } else {
                        "缺失（需先跑 tok_train 训练本数据集词表）"
                    }
                );
                theme::note(
                    ui,
                    &st,
                    if d.tokenizer_ok {
                        theme::MUTED
                    } else {
                        theme::WARN
                    },
                );
                theme::note(
                    ui,
                    &format!(
                        "目录：{}",
                        env::dataset_dir(&self.base_dir, &d.name).display()
                    ),
                    theme::MUTED,
                );
            } else {
                theme::note(
                    ui,
                    &format!(
                        "目录：{}（缺少 parquet 分片）",
                        env::dataset_dir(&self.base_dir, &cur).display()
                    ),
                    theme::WARN,
                );
            }

            // --- 训练文件 ---
            ui.add_space(4.0);
            ui.label(RichText::new("训练文件").size(13.0).color(theme::MUTED));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.params.data.import_file)
                        .hint_text("文本文件路径（.txt / .md）")
                        .desired_width((ui.available_width() - 76.0).max(140.0))
                        .frame(theme::field_frame()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("浏览…").color(theme::MUTED))
                                .min_size(egui::Vec2::new(64.0, 30.0)),
                        )
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("文本", &["txt", "md", "text"])
                            .pick_file()
                        {
                            self.params.data.import_file = p.display().to_string();
                        }
                    }
                });
            });

            // --- 训练文本（粘贴框限高，超了框内滚动）---
            ui.label(RichText::new("训练文本").size(13.0).color(theme::MUTED));
            let line_h = ui.text_style_height(&egui::TextStyle::Body);
            egui::ScrollArea::vertical()
                .id_salt("paste_scroll")
                .max_height(line_h * 8.0 + 32.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.params.data.import_text)
                            .hint_text("直接粘贴一段文本导入为新数据集…")
                            .desired_rows(4)
                            .desired_width(ui.available_width())
                            .frame(theme::field_frame()),
                    );
                });
            theme::note(
                ui,
                "命名：文件 = 文件名__内容sha256前10位；文本 = 文本_内容sha256前6位_YYYY-MM-DD HH_MM_SS（与 rustGPT 一致）",
                theme::MUTED,
            );
            theme::note(
                ui,
                "多份文本想一起训：先合并成一个文件（空行分隔段落）再导入；界面不会自动合并多个数据集，每次导入都是独立一份",
                theme::MUTED,
            );

            // --- 官方下载参数 ---
            ui.add_space(4.0);
            theme::int_row(
                ui,
                "data.num_files",
                "num-files (-n)",
                &mut self.params.data.num_files,
                -1..=6543,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "data.num_workers",
                "num-workers (-w)",
                &mut self.params.data.num_workers,
                1..=16,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "num-files = -1 会下载全量 6542 个训练分片（官方默认，很占磁盘）；客户端默认 8 供快速体验",
                theme::MUTED,
            );
            ui.add_space(6.0);
            let has_src = !self.params.data.import_file.trim().is_empty()
                || !self.params.data.import_text.trim().is_empty();
            if has_src {
                if theme::primary(ui, "导入数据集", !self.busy()).clicked() {
                    self.start_stage(Stage::DataImport);
                }
            } else if theme::primary(ui, "下载官方数据（ClimbMix）", !self.busy()).clicked() {
                self.params.data.dataset.clear();
                self.refresh_env();
                self.start_stage(Stage::Data);
            }
            theme::note(
                ui,
                "选择文件或输入文本 → 导入为自定义数据集；都没填 → 下载官方 ClimbMix 数据。词表 / 预训练 / 评估都使用当前选中的数据",
                theme::MUTED,
            );
        });
    }

    /* ---------------- 词表 ---------------- */

    pub(crate) fn ui_tab_tok(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "2", "训练分词器 tok_train", |ui| {
            theme::int_row(
                ui,
                "tok.max_chars",
                "max-chars",
                &mut self.params.tok.max_chars,
                1_000_000..=10_000_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "tok.doc_cap",
                "doc-cap",
                &mut self.params.tok.doc_cap,
                100..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "tok.vocab_size",
                "vocab-size",
                &mut self.params.tok.vocab_size,
                256..=200_000,
                &mut self.num_drafts,
            );
            let out = format!(
                "分词器输出：{}（当前数据集：{} · {}）",
                env::tokenizer_dir_for(&self.base_dir, &self.params.data.dataset).display(),
                if self.params.data.dataset.trim().is_empty() {
                    "官方 ClimbMix".to_string()
                } else {
                    self.params.data.dataset.clone()
                },
                if self.env_status.tokenizer_ok { "已就绪" } else { "缺失" }
            );
            theme::note(
                ui,
                &out,
                if self.env_status.tokenizer_ok {
                    theme::MUTED
                } else {
                    theme::WARN
                },
            );
            theme::note(ui, "需要先准备当前数据集的分片；BPE 词表大小要与模型词表一致", theme::MUTED);
            ui.add_space(6.0);
            if theme::primary(ui, "训练分词器", !self.busy()).clicked() {
                self.start_stage(Stage::TokTrain);
            }
        });

        theme::card(ui, "3", "评测分词器 tok_eval", |ui| {
            let st = format!(
                "需要已有数据分片（当前 {} 个）和分词器（{}）",
                self.env_status.shards,
                if self.env_status.tokenizer_ok { "已就绪" } else { "缺失" }
            );
            theme::note(
                ui,
                &st,
                if self.env_status.shards > 0 && self.env_status.tokenizer_ok {
                    theme::MUTED
                } else {
                    theme::WARN
                },
            );
            theme::note(ui, "tok_eval 没有命令行参数：评估分词器在验证集上的压缩与往返编解码表现", theme::MUTED);
            ui.add_space(6.0);
            if theme::primary(ui, "运行 tok_eval", !self.busy()).clicked() {
                self.start_stage(Stage::TokEval);
            }
        });
    }

    /* ---------------- 预训练 ---------------- */

    pub(crate) fn ui_tab_base(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "4", "预训练 · 模型结构", |ui| {
            theme::text_row(
                ui,
                "model-tag",
                &mut self.params.base.model_tag,
                "留空 = d{depth}",
            );
            theme::int_row(
                ui,
                "base.depth",
                "depth",
                &mut self.params.base.depth,
                1..=64,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.aspect_ratio",
                "aspect-ratio",
                &mut self.params.base.aspect_ratio,
                8..=256,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.head_dim",
                "head-dim",
                &mut self.params.base.head_dim,
                16..=256,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.max_seq_len",
                "max-seq-len",
                &mut self.params.base.max_seq_len,
                64..=32768,
                &mut self.num_drafts,
            );
            theme::text_row(
                ui,
                "window-pattern",
                &mut self.params.base.window_pattern,
                "L = 全上下文；或 SSSL 这类滑窗模式",
            );
            theme::check_row(ui, "fp8（需 H100+，CPU 自动忽略）", &mut self.params.base.fp8);
            theme::combo_row(
                ui,
                "fp8-recipe",
                &mut self.params.base.fp8_recipe,
                &[
                    ("tensorwise", "tensorwise（更快，推荐）"),
                    ("rowwise", "rowwise（更准，更慢）"),
                ],
                210.0,
            );
            theme::note(
                ui,
                "本机体验小模型：depth=4 / aspect-ratio=64 / head-dim=128 / max-seq-len=512（官方默认 depth=20, max-seq-len=2048）",
                theme::MUTED,
            );
        });

        theme::card(ui, "5", "预训练 · 训练预算与评估", |ui| {
            theme::text_row(ui, "run（wandb）", &mut self.params.base.run, "dummy = 关闭 wandb");
            theme::int_row(
                ui,
                "base.num_iterations",
                "num-iterations",
                &mut self.params.base.num_iterations,
                1..=10_000_000,
                &mut self.num_drafts,
            );
            theme::float_row(
                ui,
                "target-flops",
                &mut self.params.base.target_flops,
                1e12,
                -1.0..=1e21,
                0,
            );
            theme::float_row(
                ui,
                "target-param-data-ratio",
                &mut self.params.base.target_param_data_ratio,
                0.5,
                -1.0..=1000.0,
                2,
            );
            theme::note(
                ui,
                "步数优先级：num-iterations > 0 优先；否则 target-flops；再否则 target-param-data-ratio",
                theme::MUTED,
            );
            theme::int_row(
                ui,
                "base.resume_from_step",
                "resume-from-step",
                &mut self.params.base.resume_from_step,
                -1..=10_000_000,
                &mut self.num_drafts,
            );
            theme::sub_head(ui, "评估与保存（-1 = 关闭周期任务，最后一步仍会评估/保存）");
            theme::int_row(
                ui,
                "base.eval_every",
                "eval-every",
                &mut self.params.base.eval_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.eval_tokens",
                "eval-tokens",
                &mut self.params.base.eval_tokens,
                1..=100_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.core_metric_every",
                "core-metric-every",
                &mut self.params.base.core_metric_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.core_metric_max_per_task",
                "core-metric-max-per-task",
                &mut self.params.base.core_metric_max_per_task,
                1..=100_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.sample_every",
                "sample-every",
                &mut self.params.base.sample_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.save_every",
                "save-every",
                &mut self.params.base.save_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "官方 core/sample 每 2000 步一次很耗时，客户端默认 -1 关闭；eval-tokens 默认 512（官方 41943040）",
                theme::MUTED,
            );
        });

        theme::card(ui, "6", "预训练 · 批次与优化", |ui| {
            theme::int_row(
                ui,
                "base.device_batch_size",
                "device-batch-size",
                &mut self.params.base.device_batch_size,
                1..=512,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.total_batch_size",
                "total-batch-size",
                &mut self.params.base.total_batch_size,
                1..=100_000_000,
                &mut self.num_drafts,
            );
            theme::float_row(
                ui,
                "embedding-lr",
                &mut self.params.base.embedding_lr,
                0.01,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "unembedding-lr",
                &mut self.params.base.unembedding_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "weight-decay",
                &mut self.params.base.weight_decay,
                0.01,
                0.0..=1.0,
                2,
            );
            theme::float_row(
                ui,
                "matrix-lr",
                &mut self.params.base.matrix_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "scalar-lr",
                &mut self.params.base.scalar_lr,
                0.01,
                0.0..=10.0,
                4,
            );
            theme::int_row(
                ui,
                "base.warmup_steps",
                "warmup-steps",
                &mut self.params.base.warmup_steps,
                0..=1_000_000,
                &mut self.num_drafts,
            );
            theme::slider_row(
                ui,
                "warmdown-ratio",
                &mut self.params.base.warmdown_ratio,
                0.0..=1.0,
            );
            theme::slider_row(
                ui,
                "final-lr-frac",
                &mut self.params.base.final_lr_frac,
                0.0..=1.0,
            );
            let tag = if self.params.base.model_tag.trim().is_empty() {
                format!("d{}", self.params.base.depth)
            } else {
                self.params.base.model_tag.trim().to_string()
            };
            let out = format!(
                "输出目录：{}\\{}",
                env::checkpoints_root(&self.base_dir, "base").display(),
                tag
            );
            theme::note(ui, &out, theme::MUTED);
            theme::note(
                ui,
                "total-batch-size 必须是 device-batch-size × max-seq-len 的整数倍",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始预训练", !self.busy()).clicked() {
                self.start_stage(Stage::BaseTrain);
            }
        });
    }

    /* ---------------- 基础评估 ---------------- */

    pub(crate) fn ui_tab_eval(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "7", "基础模型评估 base_eval", |ui| {
            theme::check_row(
                ui,
                "core（CORE 指标，需下载 eval_bundle，较慢）",
                &mut self.params.eval.do_core,
            );
            theme::check_row(
                ui,
                "bpb（train/val bits per byte）",
                &mut self.params.eval.do_bpb,
            );
            theme::check_row(
                ui,
                "sample（打印采样文本）",
                &mut self.params.eval.do_sample,
            );
            theme::text_row(
                ui,
                "model-tag",
                &mut self.params.eval.model_tag,
                "留空 = 自动选最大 base tag",
            );
            theme::int_row(
                ui,
                "eval.step",
                "step（-1=最新）",
                &mut self.params.eval.step,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.max_per_task",
                "max-per-task",
                &mut self.params.eval.max_per_task,
                -1..=100_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.device_batch_size",
                "device-batch-size",
                &mut self.params.eval.device_batch_size,
                1..=512,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.split_tokens",
                "split-tokens",
                &mut self.params.eval.split_tokens,
                512..=100_000_000,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "bpb 在 train / val 上各评估 split-tokens 个 token；core 的 CSV 写到 <缓存>\\base_eval\\",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始评估", !self.busy()).clicked() {
                self.start_stage(Stage::BaseEval);
            }
        });
    }

    /* ---------------- SFT ---------------- */

    pub(crate) fn ui_tab_sft(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "8", "SFT · 模型与数据", |ui| {
            theme::text_row(ui, "run（wandb）", &mut self.params.sft.run, "dummy = 关闭 wandb");
            theme::text_row(
                ui,
                "model-tag",
                &mut self.params.sft.model_tag,
                "留空 = 自动选最大 base tag",
            );
            theme::int_row(
                ui,
                "sft.model_step",
                "model-step（-1=最新）",
                &mut self.params.sft.model_step,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::check_row(
                ui,
                "load-optimizer（加载 base 优化器动量）",
                &mut self.params.sft.load_optimizer,
            );
            theme::int_row(
                ui,
                "sft.num_iterations",
                "num-iterations",
                &mut self.params.sft.num_iterations,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.max_seq_len",
                "max-seq-len（0=继承）",
                &mut self.params.sft.max_seq_len,
                0..=32768,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.device_batch_size",
                "device-batch-size（0=继承）",
                &mut self.params.sft.device_batch_size,
                0..=512,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.total_batch_size",
                "total-batch-size（0=继承）",
                &mut self.params.sft.total_batch_size,
                0..=100_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.mmlu_epochs",
                "mmlu-epochs",
                &mut self.params.sft.mmlu_epochs,
                0..=100,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.gsm8k_epochs",
                "gsm8k-epochs",
                &mut self.params.sft.gsm8k_epochs,
                0..=100,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "从 base checkpoint 加载，保存到 chatsft_checkpoints/<tag 或 d{depth}>",
                theme::MUTED,
            );
        });

        theme::card(ui, "9", "SFT · 优化与评估", |ui| {
            theme::sub_head(ui, "学习率（0 = 继承预训练）");
            theme::float_row(
                ui,
                "embedding-lr",
                &mut self.params.sft.embedding_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "unembedding-lr",
                &mut self.params.sft.unembedding_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "matrix-lr",
                &mut self.params.sft.matrix_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::sub_head(ui, "学习率调度");
            theme::float_row(
                ui,
                "init-lr-frac",
                &mut self.params.sft.init_lr_frac,
                0.01,
                0.0..=1.0,
                2,
            );
            theme::slider_row(
                ui,
                "warmup-ratio",
                &mut self.params.sft.warmup_ratio,
                0.0..=1.0,
            );
            theme::slider_row(
                ui,
                "warmdown-ratio",
                &mut self.params.sft.warmdown_ratio,
                0.0..=1.0,
            );
            theme::slider_row(
                ui,
                "final-lr-frac",
                &mut self.params.sft.final_lr_frac,
                0.0..=1.0,
            );
            theme::sub_head(ui, "评估");
            theme::int_row(
                ui,
                "sft.eval_every",
                "eval-every",
                &mut self.params.sft.eval_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.eval_tokens",
                "eval-tokens",
                &mut self.params.sft.eval_tokens,
                1..=100_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_every",
                "chatcore-every",
                &mut self.params.sft.chatcore_every,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_max_cat",
                "chatcore-max-cat",
                &mut self.params.sft.chatcore_max_cat,
                -1..=100_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_max_sample",
                "chatcore-max-sample",
                &mut self.params.sft.chatcore_max_sample,
                -1..=100_000,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "num-iterations 按 micro-batch 计数；eval-every / chatcore-every 填 -1 关闭周期评估",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始 SFT", !self.busy()).clicked() {
                self.start_stage(Stage::Sft);
            }
        });
    }

    /* ---------------- RL ---------------- */

    pub(crate) fn ui_tab_rl(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "10", "RL · 采样与训练", |ui| {
            theme::text_row(ui, "run（wandb）", &mut self.params.rl.run, "dummy = 关闭 wandb");
            theme::text_row(
                ui,
                "model-tag",
                &mut self.params.rl.model_tag,
                "留空 = 自动选最大 sft tag",
            );
            theme::int_row(
                ui,
                "rl.model_step",
                "model-step（-1=最新）",
                &mut self.params.rl.model_step,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.num_epochs",
                "num-epochs",
                &mut self.params.rl.num_epochs,
                1..=100,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.device_batch_size",
                "device-batch-size",
                &mut self.params.rl.device_batch_size,
                1..=512,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.examples_per_step",
                "examples-per-step",
                &mut self.params.rl.examples_per_step,
                1..=10_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.num_samples",
                "num-samples",
                &mut self.params.rl.num_samples,
                1..=1024,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.max_new_tokens",
                "max-new-tokens",
                &mut self.params.rl.max_new_tokens,
                1..=8192,
                &mut self.num_drafts,
            );
            theme::float_row(
                ui,
                "temperature",
                &mut self.params.rl.temperature,
                0.05,
                0.0..=2.0,
                2,
            );
            theme::int_row(
                ui,
                "rl.top_k",
                "top-k（0=关闭）",
                &mut self.params.rl.top_k,
                0..=5000,
                &mut self.num_drafts,
            );
        });

        theme::card(ui, "11", "RL · 优化与保存", |ui| {
            theme::float_row(
                ui,
                "embedding-lr",
                &mut self.params.rl.embedding_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "unembedding-lr",
                &mut self.params.rl.unembedding_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "matrix-lr",
                &mut self.params.rl.matrix_lr,
                0.001,
                0.0..=10.0,
                4,
            );
            theme::float_row(
                ui,
                "weight-decay",
                &mut self.params.rl.weight_decay,
                0.01,
                0.0..=1.0,
                2,
            );
            theme::float_row(
                ui,
                "init-lr-frac",
                &mut self.params.rl.init_lr_frac,
                0.01,
                0.0..=1.0,
                2,
            );
            theme::int_row(
                ui,
                "rl.eval_every",
                "eval-every",
                &mut self.params.rl.eval_every,
                0..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.eval_examples",
                "eval-examples",
                &mut self.params.rl.eval_examples,
                1..=100_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.save_every",
                "save-every",
                &mut self.params.rl.save_every,
                0..=1_000_000,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "输入 sft checkpoint，输出 chatrl_checkpoints/<tag 或 d{depth}>；num-samples 需是 device-batch-size 的整数倍",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始 RL", !self.busy()).clicked() {
                self.start_stage(Stage::Rl);
            }
        });
    }

    /* ---------------- 对话评测 ---------------- */

    pub(crate) fn ui_tab_chat_eval(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "12", "对话评估 chat_eval", |ui| {
            theme::combo_row(
                ui,
                "source (-i)",
                &mut self.params.chat_eval.source,
                &[("sft", "sft"), ("rl", "rl")],
                160.0,
            );
            theme::text_row(
                ui,
                "task-name (-a)",
                &mut self.params.chat_eval.task_name,
                "留空=全部；多个用 | 分隔，如 ARC-Easy|MMLU",
            );
            theme::float_row(
                ui,
                "temperature (-t)",
                &mut self.params.chat_eval.temperature,
                0.05,
                0.0..=2.0,
                2,
            );
            theme::int_row(
                ui,
                "ce.max_new_tokens",
                "max-new-tokens (-m)",
                &mut self.params.chat_eval.max_new_tokens,
                1..=8192,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "ce.num_samples",
                "num-samples (-n)",
                &mut self.params.chat_eval.num_samples,
                1..=64,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "ce.top_k",
                "top-k (-k)",
                &mut self.params.chat_eval.top_k,
                0..=5000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "ce.batch_size",
                "batch-size (-b)",
                &mut self.params.chat_eval.batch_size,
                1..=512,
                &mut self.num_drafts,
            );
            theme::text_row(
                ui,
                "model-tag (-g)",
                &mut self.params.chat_eval.model_tag,
                "留空 = 自动选最大 tag",
            );
            theme::int_row(
                ui,
                "ce.step",
                "step (-s, -1=最新)",
                &mut self.params.chat_eval.step,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "ce.max_problems",
                "max-problems (-x)",
                &mut self.params.chat_eval.max_problems,
                -1..=100_000,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "可选任务：ARC-Easy | ARC-Challenge | MMLU | GSM8K | HumanEval；max-problems <= 0 表示全部",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始对话评估", !self.busy()).clicked() {
                self.start_stage(Stage::ChatEval);
            }
        });
    }

    /* ---------------- 推理基准 ---------------- */

    pub(crate) fn ui_tab_bench(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "13", "推理基准 infer_bench", |ui| {
            theme::note(
                ui,
                "infer_bench 只支持 CUDA GPU（脚本内 assert device_type == 'cuda'），CPU 机器运行会直接失败",
                theme::WARN,
            );
            theme::combo_row(
                ui,
                "source (-i)",
                &mut self.params.bench.source,
                &[("base", "base"), ("sft", "sft"), ("rl", "rl")],
                160.0,
            );
            theme::text_row(
                ui,
                "model-tag (-g)",
                &mut self.params.bench.model_tag,
                "留空 = 自动选最大 tag",
            );
            theme::int_row(
                ui,
                "bench.step",
                "step (-s, -1=最新)",
                &mut self.params.bench.step,
                -1..=1_000_000,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "bench.prompt_tokens",
                "prompt-tokens",
                &mut self.params.bench.prompt_tokens,
                1..=32768,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "bench.decode_tokens",
                "decode-tokens",
                &mut self.params.bench.decode_tokens,
                1..=8192,
                &mut self.num_drafts,
            );
            theme::text_row(
                ui,
                "batch-sizes",
                &mut self.params.bench.batch_sizes,
                "逗号分隔，如 1,8,32,128",
            );
            theme::float_row(
                ui,
                "temperature (-t)",
                &mut self.params.bench.temperature,
                0.05,
                0.0..=2.0,
                2,
            );
            theme::note(
                ui,
                "输出人读卡片 + 表格，最后一行是包含全部数据的紧凑 JSON",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "开始基准测试", !self.busy()).clicked() {
                self.start_stage(Stage::Bench);
            }
        });
    }
}
