//! RustChat —— 训练 && 对话桌面控制台
//!
//! RustChat 自带 Python 引擎（rustchat 包 / scripts / tasks），基于 PyTorch 实现分词 / 预训练 / SFT / RL / 评测 / 聊天，
//! 桌面端把全部脚本和配置搬到一个窗口：
//! 左侧切换阶段、填参数、一键启动；中间实时日志 + loss 曲线；
//! 右侧直接加载 checkpoint 做多轮对话（常驻 Python 桥进程，模型只加载一次）。
//!
//! 用法：
//!   cargo run            # 打开界面
//!   cargo run -- help    # 命令行帮助

mod bridge;
mod env;
mod forms;
mod gui;
mod hash;
mod help;
mod jobs;
mod params;
mod theme;

use anyhow::Result;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        println!(
            "RustChat —— 训练与对话桌面控制台\n\n\
             无参数启动图形界面。\n\
             默认工程目录 = 项目根目录（可在界面「连接与环境」里改）。\n\
             缓存目录默认 = %USERPROFILE%\\.cache\\rustChat，可用 RUSTCHAT_BASE_DIR 覆盖。\n\
             界面内可操作：安装依赖 / 下载数据 / 训练分词器 / 预训练 / 基础评估 / SFT / RL / 对话评测 / 推理基准 / 多轮聊天。"
        );
        return Ok(());
    }
    gui::run()
}
