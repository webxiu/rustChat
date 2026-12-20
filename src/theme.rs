//! 视觉主题：深色 + 圆角卡片 + 统一控件，颜色 / 字体 / 间距都集中在这里。

use eframe::egui::{self, Color32, FontData, FontFamily, RichText, ScrollArea, Stroke, Vec2};
use std::collections::HashMap;

pub const BG: Color32 = Color32::from_rgb(18, 18, 26);
pub const CARD: Color32 = Color32::from_rgb(27, 27, 39);
pub const CARD_ALT: Color32 = Color32::from_rgb(34, 34, 49);
pub const FIELD: Color32 = Color32::from_rgb(12, 12, 19);
pub const LINE_C: Color32 = Color32::from_rgb(54, 54, 76);
pub const TEXT: Color32 = Color32::from_rgb(238, 236, 248);
pub const MUTED: Color32 = Color32::from_rgb(160, 158, 186);
pub const ACCENT: Color32 = Color32::from_rgb(154, 136, 255);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(58, 48, 112);
pub const ON_ACCENT: Color32 = Color32::from_rgb(14, 12, 24);
pub const WARN: Color32 = Color32::from_rgb(240, 190, 110);
pub const ERR: Color32 = Color32::from_rgb(245, 130, 130);
pub const OK: Color32 = Color32::from_rgb(112, 202, 148);
/// 用户聊天气泡底色
pub const BUBBLE_USER: Color32 = Color32::from_rgb(62, 52, 124);

pub const R_CARD: u8 = 14;
pub const R_WIDGET: u8 = 8;
/// 参数行左标签宽
pub const LABEL_W: f32 = 172.0;
pub const ROW_H: f32 = 32.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Ok,
    Warn,
    Err,
    Muted,
}

impl Level {
    pub fn color(self) -> Color32 {
        match self {
            Level::Ok => OK,
            Level::Warn => WARN,
            Level::Err => ERR,
            Level::Muted => MUTED,
            Level::Info => TEXT,
        }
    }
}

/// 应用深色主题的入口
pub fn apply_style(ctx: &egui::Context) {
    apply_look(ctx);
    apply_fonts(ctx);
}

/// 设置颜色、圆角、间距与字号（可能被反复调用）
pub fn apply_look(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.window_fill = BG;
    v.panel_fill = BG;
    v.extreme_bg_color = FIELD;
    v.faint_bg_color = CARD;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ACCENT;
    v.window_corner_radius = egui::CornerRadius::same(R_CARD);
    v.menu_corner_radius = egui::CornerRadius::same(R_WIDGET);
    v.slider_trailing_fill = true;
    v.widgets.noninteractive.bg_fill = CARD;
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE_C);
    v.widgets.inactive.bg_fill = Color32::from_rgb(64, 62, 88);
    v.widgets.inactive.weak_bg_fill = FIELD;
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, LINE_C);
    v.widgets.hovered.bg_fill = Color32::from_rgb(82, 78, 112);
    v.widgets.hovered.weak_bg_fill = CARD_ALT;
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.fg_stroke = Stroke::new(1.0, ON_ACCENT);
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.open.weak_bg_fill = ACCENT_DIM;
    v.widgets.open.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = egui::CornerRadius::same(R_WIDGET);
    }
    ctx.set_theme(egui::Theme::Dark);
    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        ctx.set_visuals_of(theme, v.clone());
    }
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = Vec2::new(10.0, 8.0);
        s.spacing.button_padding = Vec2::new(14.0, 7.0);
        s.spacing.menu_margin = egui::Margin::same(8);
        s.spacing.slider_width = 140.0;
        s.spacing.slider_rail_height = 7.0;
        s.spacing.combo_width = 190.0;
        s.spacing.icon_width = 17.0;
        s.spacing.icon_width_inner = 10.0;
        s.spacing.icon_spacing = 7.0;
        s.spacing.extra_text_line_spacing = 3.0;
        s.spacing.scroll.bar_width = 10.0;
        for (style, size) in [
            (egui::TextStyle::Small, 13.0),
            (egui::TextStyle::Body, 15.0),
            (egui::TextStyle::Button, 14.5),
            (egui::TextStyle::Heading, 19.0),
        ] {
            s.text_styles
                .insert(style, egui::FontId::proportional(size));
        }
        s.text_styles
            .insert(egui::TextStyle::Monospace, egui::FontId::monospace(13.5));
    });
}

fn apply_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    // 按平台依次尝试系统 CJK 字体，第一个能读到的生效
    for candidate in [
        // Windows
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/NotoSansSC-VF.ttf",
        "C:/Windows/Fonts/STZHONGS.TTF",
        "C:/Windows/Fonts/simsun.ttc",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        // Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ] {
        if let Ok(bytes) = std::fs::read(candidate) {
            fonts.font_data.insert(
                "hei".to_owned(),
                std::sync::Arc::new(FontData::from_owned(bytes)),
            );
            for fam in [FontFamily::Proportional, FontFamily::Monospace] {
                let list = fonts.families.entry(fam).or_default();
                if !list.iter().any(|n| n == "hei") {
                    list.push("hei".to_owned());
                }
            }
            break;
        }
    }
    ctx.set_fonts(fonts);
}

/// 分组卡片：圆角 + 标题行「序号小块 + 标题」
pub fn card(ui: &mut egui::Ui, badge: &str, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(CARD)
        .corner_radius(egui::CornerRadius::same(R_CARD))
        .inner_margin(egui::Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(ACCENT_DIM)
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(badge).size(13.0).strong().color(ACCENT));
                    });
                ui.label(RichText::new(title).size(16.0).strong().color(TEXT));
            });
            ui.add_space(12.0);
            add(ui);
        });
    ui.add_space(12.0);
}

/// 同一张卡片里的小节标题
pub fn sub_head(ui: &mut egui::Ui, title: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(title).size(13.0).strong().color(ACCENT));
    ui.add_space(2.0);
}

/// 输入框外框
pub fn field_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(FIELD)
        .corner_radius(egui::CornerRadius::same(R_WIDGET))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .stroke(Stroke::new(1.0, LINE_C))
}

/// 卡片主按钮：居中、定宽、强调色实心
pub fn primary(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    let (fill, fg) = if enabled {
        (ACCENT, ON_ACCENT)
    } else {
        (CARD_ALT, MUTED)
    };
    let w = (ui.available_width() - 24.0).min(320.0);
    let mut resp = None;
    ui.vertical_centered(|ui| {
        resp = Some(
            ui.add_enabled(
                enabled,
                egui::Button::new(RichText::new(text).size(15.0).strong().color(fg))
                    .fill(fill)
                    .min_size(Vec2::new(w, 32.0))
                    .stroke(Stroke::NONE),
            ),
        );
    });
    resp.unwrap()
}

/// 行内小号强调按钮
pub fn accent_btn(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    let (fill, fg) = if enabled {
        (ACCENT, ON_ACCENT)
    } else {
        (CARD_ALT, MUTED)
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).size(14.0).strong().color(fg))
            .fill(fill)
            .stroke(Stroke::NONE),
    )
}

/// 次要按钮：不填色
pub fn ghost(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(text).color(MUTED)))
}

/// 说明窗小节标题（琥珀色）
pub fn help_section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(9.0);
    ui.label(RichText::new(title).size(12.5).strong().color(WARN));
    ui.add_space(4.0);
}

/// 说明窗一条参数：`名字（中文）：默认值｜说明`
pub fn help_line(ui: &mut egui::Ui, name: &str, cn: &str, val: &str, desc: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(RichText::new(name).monospace().size(13.0).color(ACCENT));
        ui.label(RichText::new(format!("（{cn}）：")).size(13.0).color(MUTED));
        if !val.is_empty() {
            ui.label(RichText::new(val).size(13.0).color(OK));
            ui.label(RichText::new("｜").size(13.0).color(MUTED));
        }
        ui.label(RichText::new(desc).size(13.0).color(TEXT));
    });
    ui.add_space(3.0);
}

/// 下拉行右侧给滚动条让出来的宽度
pub fn scroll_reserve(ui: &egui::Ui) -> f32 {
    const GAP: f32 = 2.0;
    let s = ui.spacing().scroll;
    if s.floating {
        s.bar_width + s.bar_inner_margin + GAP
    } else {
        s.bar_outer_margin + GAP
    }
}

/// 自绘下拉：定宽按钮 + 弹层列表
pub fn dropdown_ui(
    ui: &mut egui::Ui,
    selected: &str,
    combo_w: f32,
    contents: impl FnOnce(&mut egui::Ui),
) -> Option<egui::InnerResponse<()>> {
    let btn = egui::Button::new(RichText::new(selected).size(14.5))
        .shortcut_text(RichText::new("▼").size(10.0))
        .min_size(Vec2::new(combo_w, 30.0));
    let resp = ui.add(btn);
    let frame = egui::Frame::popup(ui.style()).inner_margin(egui::Margin {
        left: 6,
        right: 4,
        top: 6,
        bottom: 6,
    });
    egui::Popup::menu(&resp)
        .width(combo_w)
        .frame(frame)
        .show(|ui| {
            egui::ScrollArea::vertical()
                .max_height(240.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    contents(ui)
                });
        })
}

/// 顶部状态药丸：空闲灰底；跑起来紫底 + spinner + 进度 + loss
pub fn status_pill(
    ui: &mut egui::Ui,
    busy_name: Option<&str>,
    step: u64,
    total: u64,
    pct: Option<f32>,
    loss: Option<f32>,
) {
    let busy = busy_name.is_some();
    let name = busy_name.unwrap_or("空闲");
    egui::Frame::new()
        .fill(if busy { ACCENT_DIM } else { CARD })
        .corner_radius(egui::CornerRadius::same(99))
        .inner_margin(egui::Margin::symmetric(12, 5))
        .stroke(Stroke::new(1.0, if busy { ACCENT } else { LINE_C }))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if busy {
                    ui.spinner();
                }
                ui.label(
                    RichText::new(name)
                        .size(13.5)
                        .color(if busy { ACCENT } else { MUTED }),
                );
                if busy {
                    if total > 0 {
                        ui.label(
                            RichText::new(format!("{step} / {total}"))
                                .monospace()
                                .size(13.0)
                                .color(TEXT),
                        );
                        ui.add(
                            egui::ProgressBar::new(step as f32 / total as f32)
                                .desired_width(150.0)
                                .desired_height(8.0)
                                .fill(ACCENT),
                        );
                    } else if let Some(p) = pct {
                        ui.label(
                            RichText::new(format!("{p:.1}%"))
                                .monospace()
                                .size(13.0)
                                .color(TEXT),
                        );
                        ui.add(
                            egui::ProgressBar::new((p / 100.0).clamp(0.0, 1.0))
                                .desired_width(150.0)
                                .desired_height(8.0)
                                .fill(ACCENT),
                        );
                    }
                    if let Some(l) = loss {
                        // NaN / inf 显示成占位符
                        let (text, color) = if l.is_finite() {
                            (format!("loss {l:.4}"), ACCENT)
                        } else {
                            ("loss —".to_string(), ERR)
                        };
                        ui.label(RichText::new(text).monospace().size(13.0).color(color));
                    }
                }
            });
        });
}

/// 参数行左标签：定宽定高，过长截断（悬停可看完整名）
pub fn label_cell(ui: &mut egui::Ui, text: &str) {
    let resp = ui.add_sized(
        Vec2::new(LABEL_W, ROW_H),
        egui::Label::new(RichText::new(text).size(13.0).color(MUTED))
            .truncate()
            .selectable(false),
    );
    if resp.hovered() {
        resp.on_hover_text(text);
    }
}

/// 数字行：按 key 取注册表标签与范围，实时回写，失焦回填真值
pub fn int_row(
    ui: &mut egui::Ui,
    key: &str,
    v: &mut i64,
    drafts: &mut HashMap<String, String>,
) {
    let spec = crate::params::spec(key);
    let crate::params::Kind::Int { min, max } = spec.kind else {
        panic!("int_row 用在了非 Int 参数上：{key}");
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        label_cell(ui, spec.label);
        let draft = drafts
            .entry(key.to_string())
            .or_insert_with(|| v.to_string());
        let resp = ui.add_sized(
            Vec2::new(150.0, ROW_H),
            egui::TextEdit::singleline(draft)
                .hint_text(format!("范围 {min}~{max}"))
                .frame(field_frame()),
        );
        if let Ok(n) = draft.trim().parse::<i64>() {
            *v = n.clamp(min, max);
        }
        if resp.lost_focus() {
            *draft = v.to_string();
        }
    });
}

/// 浮点行：按 key 取注册表标签 / 范围 / 步长 / 小数位
pub fn float_row(ui: &mut egui::Ui, key: &str, v: &mut f64) {
    let spec = crate::params::spec(key);
    let crate::params::Kind::Float {
        min,
        max,
        step,
        decimals,
    } = spec.kind
    else {
        panic!("float_row 用在了非 Float 参数上：{key}");
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        label_cell(ui, spec.label);
        ui.add_sized(
            Vec2::new(150.0, ROW_H),
            egui::DragValue::new(v)
                .speed(step)
                .range(min..=max)
                .max_decimals(decimals),
        );
    });
}

/// 比例滑条行：按 key 取注册表标签，范围 0..=1
pub fn slider_row(ui: &mut egui::Ui, key: &str, v: &mut f64) {
    let spec = crate::params::spec(key);
    let crate::params::Kind::Slider = spec.kind else {
        panic!("slider_row 用在了非 Slider 参数上：{key}");
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        label_cell(ui, spec.label);
        ui.add_sized(
            Vec2::new(200.0, ROW_H),
            egui::Slider::new(v, 0.0..=1.0).max_decimals(2),
        );
    });
}

/// 文本行：按 key 取注册表标签与 hint
pub fn text_row(ui: &mut egui::Ui, key: &str, v: &mut String) {
    let spec = crate::params::spec(key);
    let crate::params::Kind::Text { hint } = spec.kind else {
        panic!("text_row 用在了非 Text 参数上：{key}");
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        label_cell(ui, spec.label);
        ui.add(
            egui::TextEdit::singleline(v)
                .hint_text(hint)
                .desired_width((ui.available_width() - 6.0).max(80.0))
                .frame(field_frame()),
        );
    });
}

/// 下拉选择行：按 key 取注册表标签与选项
pub fn combo_row(ui: &mut egui::Ui, key: &str, selected: &mut String) {
    let spec = crate::params::spec(key);
    let crate::params::Kind::Combo(options) = spec.kind else {
        panic!("combo_row 用在了非 Combo 参数上：{key}");
    };
    let width = 210.0;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        label_cell(ui, spec.label);
        let cur_label = options
            .iter()
            .find(|(v, _)| *v == selected.as_str())
            .map(|(_, l)| *l)
            .unwrap_or(selected.as_str());
        let mut chosen: Option<String> = None;
        dropdown_ui(ui, cur_label, width, |ui| {
            for (val, text) in options {
                if ui
                    .add(egui::Button::selectable(
                        selected == *val,
                        RichText::new(*text).size(14.0),
                    ))
                    .clicked()
                {
                    chosen = Some((*val).to_string());
                    ui.close();
                }
            }
        });
        if let Some(c) = chosen {
            *selected = c;
        }
    });
}

/// 复选行
pub fn check_row(ui: &mut egui::Ui, label: &str, v: &mut bool) {
    ui.add(egui::Checkbox::new(
        v,
        RichText::new(label).size(14.0).color(MUTED),
    ));
}

/// 提示小字行
pub fn note(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(RichText::new(text).size(12.5).color(color));
}

/// `step 12: loss …` 里的序号补齐到 4 位，等宽字体下对齐
pub fn align_log_line(text: &str) -> String {
    for key in ["step ", "Step ", "iter "] {
        if let Some(rest) = text.strip_prefix(key) {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                if let Some(tail) = rest.get(digits.len()..) {
                    return format!("{key}{digits:>4}{tail}");
                }
            }
        }
    }
    text.to_owned()
}

/// 一行日志：等宽、超长截断可悬停看全文，step/Step 行提亮加粗
pub fn log_row(ui: &mut egui::Ui, level: Level, text: &str, striped: bool) {
    let is_step = text.starts_with("step ") || text.starts_with("Step ");
    let color = if is_step { ACCENT } else { level.color() };
    let line = align_log_line(text);
    let mut rt = RichText::new(line).monospace().size(13.0).color(color);
    if is_step {
        rt = rt.strong();
    }
    let h = ui.text_style_height(&egui::TextStyle::Monospace) + 5.0;
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), h),
        egui::Layout::top_down(egui::Align::LEFT),
        |ui| {
            if striped {
                ui.painter().rect_filled(
                    ui.max_rect().expand2(Vec2::new(8.0, 1.0)),
                    egui::CornerRadius::same(5),
                    CARD_ALT,
                );
            }
            ui.add(
                egui::Label::new(rt)
                    .truncate()
                    .show_tooltip_when_elided(true),
            );
        },
    );
}

/// loss 曲线：painter 手绘折线
pub fn draw_curve(ui: &mut egui::Ui, curve: &[f32]) {
    if curve.len() < 2 {
        return;
    }
    let w = ui.available_width();
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(w, 132.0), egui::Sense::hover());
    let painter = ui.painter();
    let min = curve.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = curve.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let span = (max - min).max(1e-3);
    painter.rect_filled(rect, egui::CornerRadius::same(R_WIDGET), FIELD);
    for i in 1..4 {
        let y = rect.top() + rect.height() * i as f32 / 4.0;
        painter.line_segment(
            [
                egui::pos2(rect.left() + 1.0, y),
                egui::pos2(rect.right() - 1.0, y),
            ],
            Stroke::new(1.0, LINE_C),
        );
    }
    // 点多时按宽度抽稀
    let max_pts = 400usize;
    let pts: Vec<egui::Pos2> = if curve.len() <= max_pts {
        curve
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let x = rect.left() + rect.width() * i as f32 / (curve.len() - 1) as f32;
                let y = rect.bottom() - rect.height() * (l - min) / span;
                egui::pos2(x, y)
            })
            .collect()
    } else {
        (0..max_pts)
            .map(|k| {
                let i = k * (curve.len() - 1) / (max_pts - 1);
                let l = curve[i];
                let x = rect.left() + rect.width() * i as f32 / (curve.len() - 1) as f32;
                let y = rect.bottom() - rect.height() * (l - min) / span;
                egui::pos2(x, y)
            })
            .collect()
    };
    painter.add(egui::Shape::line(pts, Stroke::new(2.0, ACCENT)));
    let font = egui::FontId::monospace(12.5);
    painter.text(
        rect.left_bottom() + egui::vec2(6.0, -6.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{min:.2}"),
        font.clone(),
        MUTED,
    );
    painter.text(
        rect.left_top() + egui::vec2(6.0, 6.0),
        egui::Align2::LEFT_TOP,
        format!("{max:.2}"),
        font.clone(),
        MUTED,
    );
    painter.text(
        rect.right_top() + egui::vec2(-6.0, 6.0),
        egui::Align2::RIGHT_TOP,
        format!("{} 个点 · 当前 {:.4}", curve.len(), *curve.last().unwrap()),
        font,
        ACCENT,
    );
}

/// 空纵向滚动区（占位）
#[allow(dead_code)]
pub fn vertical_scroll() -> ScrollArea {
    ScrollArea::vertical()
}
