//! 左侧各标签页表单：工作区页、8 个阶段表单与环境窗内容（只摆控件、收集参数）。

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

/// 路径输入行：文本框 + 浏览… + 应用。返回 (浏览选到的目录, 是否点了应用)
fn path_row(
    ui: &mut egui::Ui,
    draft: &mut String,
    applied: &str,
    busy: bool,
) -> (Option<PathBuf>, bool) {
    let mut picked: Option<PathBuf> = None;
    let mut apply = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
        ui.add(
            egui::TextEdit::singleline(draft)
                .desired_width((ui.available_width() - 126.0).max(140.0))
                .frame(theme::field_frame()),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
            let can_apply = !busy && draft.trim() != applied.trim();
            if ui
                .add_enabled(
                    can_apply,
                    egui::Button::new(RichText::new("应用").color(theme::ACCENT))
                        .min_size(egui::Vec2::new(48.0, 30.0)),
                )
                .clicked()
            {
                apply = true;
            }
            if ui
                .add(
                    egui::Button::new(RichText::new("浏览…").color(theme::MUTED))
                        .min_size(egui::Vec2::new(64.0, 30.0)),
                )
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new().set_directory(applied).pick_folder() {
                    picked = Some(p);
                }
            }
        });
    });
    (picked, apply)
}

impl App {
    /* ---------------- 环境 ---------------- */

    pub(crate) fn apply_env(&mut self) {
        if self.busy() {
            self.line(
                theme::Level::Warn,
                "任务跑着的时候不能切目录，等它结束或点「停止」",
            );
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
            self.line(theme::Level::Err, "工作区目录不能为空");
            self.base_dir_draft = self.base_dir.display().to_string();
            return;
        }
        if let Err(e) = env::ensure_workspace(&bd) {
            self.line(theme::Level::Err, &e);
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
                "已切换：工程 = {}，工作区 = {}（6 个子目录已就绪）",
                self.project_dir.display(),
                self.base_dir.display()
            ),
        );
    }

    /// 环境窗口内容：工程目录、Python 与依赖、环境状态
    pub(crate) fn ui_env(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("rustChat 工程目录（rustchat 包 / scripts / tasks 所在处）")
                .size(12.5)
                .color(theme::MUTED),
        );
        let applied = self.project_dir.display().to_string();
        let busy = self.busy();
        let (picked, apply) = path_row(ui, &mut self.project_draft, &applied, busy);
        if let Some(p) = picked {
            self.project_draft = p.display().to_string();
            self.apply_env();
        } else if apply {
            self.apply_env();
        }
        if self.project_draft.trim() != applied.trim() && !self.busy() {
            theme::note(ui, "改了路径，未应用", theme::WARN);
        }
        theme::note(
            ui,
            "工作区（数据与模型存放目录）在左侧「工作区」页配置",
            theme::MUTED,
        );

        theme::sub_head(ui, "Python 与依赖");
        theme::text_row(ui, "python_custom", &mut self.params.python_custom);
        theme::combo_row(ui, "device", &mut self.params.device);
        theme::combo_row(ui, "uv_extra", &mut self.params.uv_extra);
        theme::check_row(
            ui,
            "uv sync --group dev（开发依赖）",
            &mut self.params.dev_group,
        );
        theme::check_row(
            ui,
            "禁用 torch.compile（CPU / 无编译环境建议开启）",
            &mut self.params.torch_compile_disable,
        );
        ui.add_space(6.0);
        if theme::primary(ui, "安装依赖（uv sync）", !self.busy()).clicked() {
            self.start_stage(Stage::Install);
        }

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
            if e.tokenizer_ok {
                theme::OK
            } else {
                theme::WARN
            },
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
            &format!(
                "base {} · sft {} · rl {} 个 tag",
                e.base_tags, e.sft_tags, e.rl_tags
            ),
            if e.base_tags + e.sft_tags + e.rl_tags > 0 {
                theme::OK
            } else {
                theme::MUTED
            },
        );
    }

    /* ---------------- 工作区（第一个 tab：路径配置 + 数据导入） ---------------- */

    pub(crate) fn ui_tab_workspace(&mut self, ui: &mut egui::Ui) {
        theme::card(
            ui,
            "1",
            "工作区目录（数据与模型的统一存放位置）",
            |ui| {
                ui.label(
                RichText::new("选根目录（默认 ~/.cache/rustChat），自动创建 数据/词表/预训练/评估/SFT/RL子目录")
                .size(13.0)
                .color(theme::MUTED),
            );
                ui.add_space(4.0);
                let applied = self.base_dir.display().to_string();
                let busy = self.busy();
                let (picked, apply) = path_row(ui, &mut self.base_dir_draft, &applied, busy);
                if let Some(p) = picked {
                    self.base_dir_draft = p.display().to_string();
                    self.apply_env();
                } else if apply {
                    self.apply_env();
                }
                let dirty =
                    self.base_dir_draft.trim() != self.base_dir.display().to_string().trim();
                if self.busy() {
                    theme::note(ui, "任务跑完再切目录", theme::MUTED);
                } else if dirty {
                    theme::note(ui, "改了路径，点「应用」生效", theme::WARN);
                }

                ui.add_space(8.0);
                let bd = self.base_dir.clone();
                let mut open_dir: Option<PathBuf> = None;
                for (sub, desc) in env::WORKSPACE_DIRS {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(190.0, 20.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.label(RichText::new(sub).size(12.5).color(theme::TEXT));
                            },
                        );
                        let w = (ui.available_width() - 56.0).max(80.0);
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(w, 20.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.label(RichText::new(desc).size(12.0).color(theme::MUTED));
                            },
                        );
                        if ui
                            .add(
                                egui::Button::new(RichText::new("打开").color(theme::ACCENT))
                                    .min_size(egui::Vec2::new(48.0, 24.0)),
                            )
                            .clicked()
                        {
                            open_dir = Some(bd.join(sub));
                        }
                    });
                }
                if let Some(p) = open_dir {
                    if let Err(msg) = env::open_dir(&p) {
                        self.line(theme::Level::Err, &msg);
                    }
                }
            },
        );

        theme::card(ui, "2", "训练数据导入", |ui| {
            ui.label(RichText::new("① 训练文件").size(13.0).color(theme::MUTED));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.params.data.import_file)
                        .hint_text("本地文件路径（.txt / .md）")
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

            ui.label(RichText::new("② 线上链接").size(13.0).color(theme::MUTED));
            let mut import_url_now = false;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = egui::Vec2::new(10.0, 4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.params.data.import_url)
                        .hint_text("粘贴 http(s) 文本链接")
                        .desired_width((ui.available_width() - 112.0).max(140.0))
                        .frame(theme::field_frame()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let can = !self.busy() && !self.params.data.import_url.trim().is_empty();
                    let color = if can { theme::ACCENT } else { theme::MUTED };
                    if ui
                        .add_enabled(
                            can,
                            egui::Button::new(RichText::new("下载并导入").color(color))
                                .min_size(egui::Vec2::new(100.0, 30.0)),
                        )
                        .clicked()
                    {
                        import_url_now = true;
                    }
                });
            });
            if import_url_now {
                self.start_stage(Stage::DataImport);
            }

            ui.label(RichText::new("③ 训练文本").size(13.0).color(theme::MUTED));
            let line_h = ui.text_style_height(&egui::TextStyle::Body);
            // 固定 4 行高：不管有没有内容都一样高；+18 = 输入框内边距 7×2 + 边框 1×2 + 2px 富余，
            // 内容超出 4 行才出滚动条
            let rows = 4usize;
            egui::ScrollArea::vertical()
                .id_salt("paste_scroll")
                .max_height(line_h * rows as f32 + 18.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.params.data.import_text)
                            .hint_text("粘贴一段文本导入为新数据集…")
                            .desired_rows(rows)
                            .desired_width(ui.available_width())
                            .frame(theme::field_frame()),
                    );
                });
            theme::note(ui, "命名：文件名/文本 + 6位内容hash", theme::MUTED);
            theme::note(
                ui,
                "线上链接：curl 下载到 downloads/ 再导入（优先于文件/文本）",
                theme::MUTED,
            );
            theme::note(
                ui,
                "导入后自动选中新数据集（存进 datasets/）；多份文本请先合并再导入",
                theme::MUTED,
            );
            ui.add_space(6.0);
            let has_src = !self.params.data.import_file.trim().is_empty()
                || !self.params.data.import_url.trim().is_empty()
                || !self.params.data.import_text.trim().is_empty();
            if theme::primary(ui, "导入为数据集", !self.busy() && has_src).clicked() {
                self.start_stage(Stage::DataImport);
            }
        });

        // 数据 tab 已合并到工作区：放在「环境与状态」上面，逻辑不变
        self.ui_tab_data(ui);

        theme::card(ui, "4", "环境与状态", |ui| {
            let e = self.env_status.clone();
            let ok = |b: bool| if b { theme::OK } else { theme::ERR };
            let py_val = if e.python_path.is_empty() {
                "未找到".to_string()
            } else {
                e.python_path.clone()
            };
            kv(ui, "Python：", &py_val, ok(e.python_ok));
            kv(
                ui,
                "uv：",
                if e.uv_ok {
                    "可用"
                } else {
                    "未找到（安装依赖需要 uv）"
                },
                ok(e.uv_ok),
            );
            theme::sub_head(ui, "当前状态");
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                let chip = |ui: &mut egui::Ui, k: &str, v: &str, c: egui::Color32| {
                    ui.label(RichText::new(k).size(12.0).color(theme::MUTED));
                    ui.label(RichText::new(v).size(12.0).color(c));
                };
                chip(
                    ui,
                    "数据 ",
                    &format!("{} 片", e.shards),
                    if e.shards > 0 { theme::OK } else { theme::WARN },
                );
                chip(
                    ui,
                    "  ·  词表 ",
                    if e.tokenizer_ok { "就绪" } else { "缺失" },
                    if e.tokenizer_ok {
                        theme::OK
                    } else {
                        theme::WARN
                    },
                );
                ui.label(
                    RichText::new(format!(
                        "  ·  模型 base {} / sft {} / rl {}",
                        e.base_tags, e.sft_tags, e.rl_tags
                    ))
                    .size(12.0)
                    .color(theme::MUTED),
                );
            });
            theme::note(
                ui,
                "第一次使用先点「安装依赖（uv sync）」：会用 uv 建好项目独立的 .venv 并装齐依赖，之后各阶段按钮才能工作",
                theme::MUTED,
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if theme::accent_btn(ui, "安装依赖（uv sync）", !self.busy()).clicked() {
                    self.start_stage(Stage::Install);
                }
                if theme::ghost(ui, "环境设置…").clicked() {
                    self.env_open = true;
                }
            });
        });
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
        theme::card(ui, "3", "选择数据", |ui| {
            // 数据集下拉（官方 ClimbMix + 自定义导入的）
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
                        let name_w =
                            (ui.available_width() - theme::scroll_reserve(ui) - btn_w - 4.0)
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
                                egui::Button::new(RichText::new("×").color(theme::ERR).size(15.0))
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

            let cur = self.params.data.dataset.trim().to_string();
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

            ui.add_space(4.0);
            theme::int_row(
                ui,
                "data.num_files",
                &mut self.params.data.num_files,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "data.num_workers",
                &mut self.params.data.num_workers,
                &mut self.num_drafts,
            );
            theme::note(
                ui,
                "num-files = -1 下载全量 6542 片（很占磁盘）；默认 8 供快速体验",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "下载官方数据（ClimbMix）", !self.busy()).clicked() {
                self.params.data.dataset.clear();
                self.refresh_env();
                self.start_stage(Stage::Data);
            }
        });
    }

    /* ---------------- 词表 ---------------- */

    pub(crate) fn ui_tab_tok(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "2", "训练分词器 tok_train", |ui| {
            theme::int_row(
                ui,
                "tok.max_chars",
                &mut self.params.tok.max_chars,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "tok.doc_cap",
                &mut self.params.tok.doc_cap,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "tok.vocab_size",
                &mut self.params.tok.vocab_size,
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
                if self.env_status.tokenizer_ok {
                    "已就绪"
                } else {
                    "缺失"
                }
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
            theme::note(
                ui,
                "需要先准备当前数据集的分片；BPE 词表大小要与模型词表一致",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "训练分词器", !self.busy()).clicked() {
                self.start_stage(Stage::TokTrain);
            }
        });

        theme::card(ui, "3", "评测分词器 tok_eval", |ui| {
            let st = format!(
                "需要已有数据分片（当前 {} 个）和分词器（{}）",
                self.env_status.shards,
                if self.env_status.tokenizer_ok {
                    "已就绪"
                } else {
                    "缺失"
                }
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
            theme::note(
                ui,
                "tok_eval 没有命令行参数：评估分词器在验证集上的压缩与往返编解码表现",
                theme::MUTED,
            );
            ui.add_space(6.0);
            if theme::primary(ui, "运行 tok_eval", !self.busy()).clicked() {
                self.start_stage(Stage::TokEval);
            }
        });
    }

    /* ---------------- 预训练 ---------------- */

    pub(crate) fn ui_tab_base(&mut self, ui: &mut egui::Ui) {
        theme::card(ui, "4", "预训练 · 模型结构", |ui| {
            theme::text_row(ui, "base.model_tag", &mut self.params.base.model_tag);
            theme::int_row(
                ui,
                "base.depth",
                &mut self.params.base.depth,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.aspect_ratio",
                &mut self.params.base.aspect_ratio,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.head_dim",
                &mut self.params.base.head_dim,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.max_seq_len",
                &mut self.params.base.max_seq_len,
                &mut self.num_drafts,
            );
            theme::text_row(
                ui,
                "base.window_pattern",
                &mut self.params.base.window_pattern,
            );
            theme::check_row(
                ui,
                "fp8（需 H100+，CPU 自动忽略）",
                &mut self.params.base.fp8,
            );
            theme::combo_row(ui, "base.fp8_recipe", &mut self.params.base.fp8_recipe);
            theme::note(
                ui,
                "本机体验小模型：depth=4 / aspect-ratio=64 / head-dim=128 / max-seq-len=512（官方默认 depth=20, max-seq-len=2048）",
                theme::MUTED,
            );
        });

        theme::card(ui, "5", "预训练 · 训练预算与评估", |ui| {
            theme::text_row(ui, "base.run", &mut self.params.base.run);
            theme::int_row(
                ui,
                "base.num_iterations",
                &mut self.params.base.num_iterations,
                &mut self.num_drafts,
            );
            theme::float_row(ui, "base.target_flops", &mut self.params.base.target_flops);
            theme::float_row(
                ui,
                "base.target_param_data_ratio",
                &mut self.params.base.target_param_data_ratio,
            );
            theme::note(
                ui,
                "步数优先级：num-iterations > 0 优先；否则 target-flops；再否则 target-param-data-ratio",
                theme::MUTED,
            );
            theme::int_row(
                ui,
                "base.resume_from_step",
                &mut self.params.base.resume_from_step,
                &mut self.num_drafts,
            );
            theme::sub_head(ui, "评估与保存（-1 = 关闭周期任务，最后一步仍会评估/保存）");
            theme::int_row(
                ui,
                "base.eval_every",
                &mut self.params.base.eval_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.eval_tokens",
                &mut self.params.base.eval_tokens,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.core_metric_every",
                &mut self.params.base.core_metric_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.core_metric_max_per_task",
                &mut self.params.base.core_metric_max_per_task,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.sample_every",
                &mut self.params.base.sample_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.save_every",
                &mut self.params.base.save_every,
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
                &mut self.params.base.device_batch_size,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "base.total_batch_size",
                &mut self.params.base.total_batch_size,
                &mut self.num_drafts,
            );
            theme::float_row(ui, "base.embedding_lr", &mut self.params.base.embedding_lr);
            theme::float_row(
                ui,
                "base.unembedding_lr",
                &mut self.params.base.unembedding_lr,
            );
            theme::float_row(ui, "base.weight_decay", &mut self.params.base.weight_decay);
            theme::float_row(ui, "base.matrix_lr", &mut self.params.base.matrix_lr);
            theme::float_row(ui, "base.scalar_lr", &mut self.params.base.scalar_lr);
            theme::int_row(
                ui,
                "base.warmup_steps",
                &mut self.params.base.warmup_steps,
                &mut self.num_drafts,
            );
            theme::slider_row(
                ui,
                "base.warmdown_ratio",
                &mut self.params.base.warmdown_ratio,
            );
            theme::slider_row(
                ui,
                "base.final_lr_frac",
                &mut self.params.base.final_lr_frac,
            );
            theme::note(
                ui,
                "checkpoint 存入工作区的 base_checkpoints/<model-tag 或 d{depth}>/；total-batch-size 必须是 device-batch-size × max-seq-len 的整数倍",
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
            theme::text_row(ui, "eval.model_tag", &mut self.params.eval.model_tag);
            theme::int_row(
                ui,
                "eval.step",
                &mut self.params.eval.step,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.max_per_task",
                &mut self.params.eval.max_per_task,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.device_batch_size",
                &mut self.params.eval.device_batch_size,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "eval.split_tokens",
                &mut self.params.eval.split_tokens,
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
            theme::text_row(ui, "sft.run", &mut self.params.sft.run);
            theme::text_row(ui, "sft.model_tag", &mut self.params.sft.model_tag);
            theme::int_row(
                ui,
                "sft.model_step",
                &mut self.params.sft.model_step,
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
                &mut self.params.sft.num_iterations,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.max_seq_len",
                &mut self.params.sft.max_seq_len,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.device_batch_size",
                &mut self.params.sft.device_batch_size,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.total_batch_size",
                &mut self.params.sft.total_batch_size,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.mmlu_epochs",
                &mut self.params.sft.mmlu_epochs,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.gsm8k_epochs",
                &mut self.params.sft.gsm8k_epochs,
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
            theme::float_row(ui, "sft.embedding_lr", &mut self.params.sft.embedding_lr);
            theme::float_row(
                ui,
                "sft.unembedding_lr",
                &mut self.params.sft.unembedding_lr,
            );
            theme::float_row(ui, "sft.matrix_lr", &mut self.params.sft.matrix_lr);
            theme::sub_head(ui, "学习率调度");
            theme::float_row(ui, "sft.init_lr_frac", &mut self.params.sft.init_lr_frac);
            theme::slider_row(ui, "sft.warmup_ratio", &mut self.params.sft.warmup_ratio);
            theme::slider_row(
                ui,
                "sft.warmdown_ratio",
                &mut self.params.sft.warmdown_ratio,
            );
            theme::slider_row(ui, "sft.final_lr_frac", &mut self.params.sft.final_lr_frac);
            theme::sub_head(ui, "评估");
            theme::int_row(
                ui,
                "sft.eval_every",
                &mut self.params.sft.eval_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.eval_tokens",
                &mut self.params.sft.eval_tokens,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_every",
                &mut self.params.sft.chatcore_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_max_cat",
                &mut self.params.sft.chatcore_max_cat,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "sft.chatcore_max_sample",
                &mut self.params.sft.chatcore_max_sample,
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
            theme::text_row(ui, "rl.run", &mut self.params.rl.run);
            theme::text_row(ui, "rl.model_tag", &mut self.params.rl.model_tag);
            theme::int_row(
                ui,
                "rl.model_step",
                &mut self.params.rl.model_step,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.num_epochs",
                &mut self.params.rl.num_epochs,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.device_batch_size",
                &mut self.params.rl.device_batch_size,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.examples_per_step",
                &mut self.params.rl.examples_per_step,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.num_samples",
                &mut self.params.rl.num_samples,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.max_new_tokens",
                &mut self.params.rl.max_new_tokens,
                &mut self.num_drafts,
            );
            theme::float_row(ui, "rl.temperature", &mut self.params.rl.temperature);
            theme::int_row(
                ui,
                "rl.top_k",
                &mut self.params.rl.top_k,
                &mut self.num_drafts,
            );
        });

        theme::card(ui, "11", "RL · 优化与保存", |ui| {
            theme::float_row(ui, "rl.embedding_lr", &mut self.params.rl.embedding_lr);
            theme::float_row(ui, "rl.unembedding_lr", &mut self.params.rl.unembedding_lr);
            theme::float_row(ui, "rl.matrix_lr", &mut self.params.rl.matrix_lr);
            theme::float_row(ui, "rl.weight_decay", &mut self.params.rl.weight_decay);
            theme::float_row(ui, "rl.init_lr_frac", &mut self.params.rl.init_lr_frac);
            theme::int_row(
                ui,
                "rl.eval_every",
                &mut self.params.rl.eval_every,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.eval_examples",
                &mut self.params.rl.eval_examples,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "rl.save_every",
                &mut self.params.rl.save_every,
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
            theme::combo_row(ui, "chat_eval.source", &mut self.params.chat_eval.source);
            theme::text_row(
                ui,
                "chat_eval.task_name",
                &mut self.params.chat_eval.task_name,
            );
            theme::float_row(
                ui,
                "chat_eval.temperature",
                &mut self.params.chat_eval.temperature,
            );
            theme::int_row(
                ui,
                "chat_eval.max_new_tokens",
                &mut self.params.chat_eval.max_new_tokens,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "chat_eval.num_samples",
                &mut self.params.chat_eval.num_samples,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "chat_eval.top_k",
                &mut self.params.chat_eval.top_k,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "chat_eval.batch_size",
                &mut self.params.chat_eval.batch_size,
                &mut self.num_drafts,
            );
            theme::text_row(
                ui,
                "chat_eval.model_tag",
                &mut self.params.chat_eval.model_tag,
            );
            theme::int_row(
                ui,
                "chat_eval.step",
                &mut self.params.chat_eval.step,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "chat_eval.max_problems",
                &mut self.params.chat_eval.max_problems,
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
            theme::combo_row(ui, "bench.source", &mut self.params.bench.source);
            theme::text_row(ui, "bench.model_tag", &mut self.params.bench.model_tag);
            theme::int_row(
                ui,
                "bench.step",
                &mut self.params.bench.step,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "bench.prompt_tokens",
                &mut self.params.bench.prompt_tokens,
                &mut self.num_drafts,
            );
            theme::int_row(
                ui,
                "bench.decode_tokens",
                &mut self.params.bench.decode_tokens,
                &mut self.num_drafts,
            );
            theme::text_row(ui, "bench.batch_sizes", &mut self.params.bench.batch_sizes);
            theme::float_row(ui, "bench.temperature", &mut self.params.bench.temperature);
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
