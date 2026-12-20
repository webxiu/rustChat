//! 「参数说明」窗的数据：从 params.rs 注册表生成分组参数行（默认值动态取 `Params::default`）。

use crate::params::{self, Params};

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

fn push_row(groups: &mut Vec<HelpGroup>, title: &'static str, row: HelpRow) {
    match groups.iter_mut().find(|g| g.title == title) {
        Some(g) => g.rows.push(row),
        None => groups.push(HelpGroup {
            title,
            rows: vec![row],
        }),
    }
}

pub fn groups(p: &Params) -> Vec<HelpGroup> {
    let mut out: Vec<HelpGroup> = Vec::new();

    // 参数行：来自注册表
    for spec in params::PARAM_SPECS {
        let name = if spec.flag.is_empty() {
            spec.key
        } else {
            spec.flag
        };
        let row = HelpRow {
            name,
            cn: spec.cn,
            val: format!("默认 {}", params::default_str(p, spec.key)),
            desc: spec.desc,
        };
        push_row(&mut out, spec.group, row);
    }

    // 非参数类补充说明
    for (title, name, cn, desc) in params::EXTRA_HELP {
        let row = HelpRow {
            name,
            cn,
            val: String::new(),
            desc,
        };
        push_row(&mut out, title, row);
    }

    out
}
