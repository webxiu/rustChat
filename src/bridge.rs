//! 常驻 Python 对话桥 ChatProc 的管理：stdin 写 JSON 命令，stdout 读 JSON 事件。

use crate::env;
use crate::jobs;
use crate::params::ChatParams;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};

#[derive(Clone, Default)]
pub struct ChatInfo {
    pub source: String,
    pub tag: String,
    pub step: i64,
    pub device: String,
    pub n_layer: Option<i64>,
    pub n_embd: Option<i64>,
    pub vocab_size: Option<i64>,
    pub val_bpb: Option<f64>,
}

pub enum ChatEvent {
    Status(String),
    Ready(ChatInfo),
    Token(String),
    Done { tokens: usize, truncated: bool },
    Error(String),
    Stderr(String),
    Exited(Option<i32>),
}

pub struct ChatProc {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<ChatEvent>,
    exited: bool,
}

fn s(v: &serde_json::Value, key: &str) -> String {
    v.get(key)
        .and_then(|x| x.as_str())
        .unwrap_or_default()
        .to_string()
}

fn opt_i64(v: &serde_json::Value, key: &str) -> Option<i64> {
    v.get(key).and_then(|x| x.as_i64())
}

fn spawn_reader<R: Read + Send + 'static>(
    pipe: R,
    event_tx: mpsc::Sender<ChatEvent>,
    is_stdout: bool,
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
                    if text.trim().is_empty() {
                        continue;
                    }
                    if !is_stdout {
                        let _ = event_tx.send(ChatEvent::Stderr(text));
                        continue;
                    }
                    // 非 JSON 行当普通日志转发；Infinity/NaN 替换成 null 后重试解析
                    let v = match serde_json::from_str::<serde_json::Value>(&text) {
                        Ok(v) => v,
                        Err(_) => {
                            let fixed = text
                                .replace(": Infinity", ": null")
                                .replace(": -Infinity", ": null")
                                .replace(": NaN", ": null");
                            match serde_json::from_str::<serde_json::Value>(&fixed) {
                                Ok(v) => v,
                                Err(_) => {
                                    let _ = event_tx.send(ChatEvent::Stderr(text));
                                    continue;
                                }
                            }
                        }
                    };
                    let ev = match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "status" => ChatEvent::Status(s(&v, "msg")),
                        "ready" => ChatEvent::Ready(ChatInfo {
                            source: s(&v, "source"),
                            tag: s(&v, "tag"),
                            step: v.get("step").and_then(|x| x.as_i64()).unwrap_or(0),
                            device: s(&v, "device"),
                            n_layer: opt_i64(&v, "n_layer"),
                            n_embd: opt_i64(&v, "n_embd"),
                            vocab_size: opt_i64(&v, "vocab_size"),
                            val_bpb: v.get("val_bpb").and_then(|x| x.as_f64()),
                        }),
                        "token" => ChatEvent::Token(s(&v, "text")),
                        "done" => ChatEvent::Done {
                            tokens: v.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                            truncated: v
                                .get("truncated")
                                .and_then(|x| x.as_bool())
                                .unwrap_or(false),
                        },
                        "error" => ChatEvent::Error(s(&v, "msg")),
                        _ => ChatEvent::Stderr(text),
                    };
                    if event_tx.send(ev).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
}

impl ChatProc {
    /// 启动常驻桥进程并开始加载模型（完成后发 ChatEvent::Ready）
    pub fn spawn(
        bridge_script: &Path,
        project_dir: &Path,
        base_dir: &Path,
        python_custom: &str,
        compile_disable: bool,
        device: &str,
        chat: &ChatParams,
    ) -> Result<ChatProc, String> {
        if !bridge_script.is_file() {
            return Err(format!("找不到对话桥脚本：{}", bridge_script.display()));
        }
        let python = env::resolve_python(project_dir, python_custom);
        let mut cmd = Command::new(&python);
        cmd.arg("-u")
            .arg(bridge_script)
            .arg("--project")
            .arg(project_dir)
            .arg("--source")
            .arg(&chat.source);
        if !chat.model_tag.trim().is_empty() {
            cmd.arg("--model-tag").arg(chat.model_tag.trim());
        }
        if chat.step > 0 {
            cmd.arg("--step").arg(chat.step.to_string());
        }
        if !device.is_empty() {
            cmd.arg("--device-type").arg(device);
        }
        cmd.current_dir(project_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in jobs::base_env(base_dir, compile_disable, "") {
            cmd.env(k, v);
        }
        jobs::hide_window(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("启动对话桥失败：{}（{e}）", python.display()))?;
        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");
        let stdin = child.stdin.take();
        let (tx, rx) = mpsc::channel::<ChatEvent>();
        spawn_reader(stdout, tx.clone(), true);
        spawn_reader(stderr, tx.clone(), false);
        Ok(ChatProc {
            child,
            stdin,
            rx,
            exited: false,
        })
    }

    fn write_cmd(&mut self, v: serde_json::Value) -> Result<(), String> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("对话进程已关闭输入".into());
        };
        let line = format!("{v}\n");
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("写入对话进程失败：{e}"))
    }

    pub fn send_chat(
        &mut self,
        prompt: &str,
        max_tokens: i64,
        temperature: f64,
        top_k: i64,
    ) -> Result<(), String> {
        self.write_cmd(serde_json::json!({
            "cmd": "chat",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
        }))
    }

    pub fn send_clear(&mut self) -> Result<(), String> {
        self.write_cmd(serde_json::json!({ "cmd": "clear" }))
    }

    /// 礼貌退出：发 quit 并关闭 stdin
    pub fn shutdown(&mut self) {
        let _ = self.write_cmd(serde_json::json!({ "cmd": "quit" }));
        self.stdin = None;
    }

    /// 强杀子进程
    pub fn kill(&mut self) {
        self.stdin = None;
        if !self.exited {
            let _ = self.child.kill();
        }
    }

    pub fn poll(&mut self) -> Vec<ChatEvent> {
        let mut out = Vec::new();
        loop {
            match self.rx.try_recv() {
                Ok(ev) => out.push(ev),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    // 读线程结束 = 子进程管道已关闭，回收退出码
                    if !self.exited {
                        self.exited = true;
                        let code = self
                            .child
                            .try_wait()
                            .ok()
                            .flatten()
                            .and_then(|st| st.code());
                        out.push(ChatEvent::Exited(code));
                    }
                    break;
                }
            }
        }
        out
    }
}
