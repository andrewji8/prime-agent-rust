//! Native toolset for Prime Agent.
//!
//! Rust port of `prime_agent/tools`. Tools the agent can invoke:
//! - `shell` - execute commands, capture stdout/stderr
//! - `fs`    - sandboxed read / write / search / list within a workspace
//! - `web`   - HTTP GET/POST via reqwest
//! - A2A message bus - in-memory agent-to-agent channels

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::process::Command;

use crate::now_iso;

/// Execute shell commands and return stdout/stderr.
pub struct ShellTool {
    cwd: PathBuf,
    timeout_secs: u64,
}

impl ShellTool {
    pub const NAME: &'static str = "shell";
    pub const DESCRIPTION: &'static str = "Execute a shell command and return stdout/stderr";

    pub fn new(cwd: Option<&std::path::Path>, timeout_secs: u64) -> Self {
        let cwd = cwd
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        Self { cwd, timeout_secs }
    }

    /// Run a command line through the platform shell.
    pub async fn run(&self, command: &str) -> Value {
        let mut cmd = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        if cfg!(windows) {
            cmd.arg("/C");
        } else {
            cmd.arg("-c");
        }
        cmd.arg(command);
        let fut = cmd.current_dir(&self.cwd).output();
        let out = match tokio::time::timeout(std::time::Duration::from_secs(self.timeout_secs), fut)
            .await
        {
            Ok(Ok(o)) => {
                let rc = o.status.code().unwrap_or(-1);
                json!({
                    "ok": rc == 0,
                    "returncode": rc,
                    "stdout": String::from_utf8_lossy(&o.stdout),
                    "stderr": String::from_utf8_lossy(&o.stderr),
                })
            }
            Ok(Err(e)) => json!({
                "ok": false, "returncode": -1, "stdout": "",
                "stderr": format!("{e}")
            }),
            Err(_) => json!({
                "ok": false, "returncode": -1, "stdout": "",
                "stderr": format!("Command timed out after {}s", self.timeout_secs)
            }),
        };
        out
    }
}

/// Filesystem operations sandboxed to a workspace root.
pub struct FileSystemTool {
    cwd: PathBuf,
}

impl FileSystemTool {
    pub const NAME: &'static str = "fs";
    pub const DESCRIPTION: &'static str = "Read, write, and search files";

    pub fn new(cwd: Option<&std::path::Path>) -> Self {
        let cwd = cwd
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
            .canonicalize()
            .unwrap_or_else(|_| PathBuf::from("."));
        Self { cwd }
    }

    /// Resolve `path` relative to the workspace, refusing escapes outside it.
    ///
    /// Uses lexical normalization (handles `..` segments) so that paths
    /// that do not exist yet (e.g. files being written) still resolve.
    fn resolve(&self, path: &str) -> Result<PathBuf, String> {
        let joined = self.cwd.join(path);
        let mut normalized = PathBuf::new();
        for component in joined.components() {
            match component {
                std::path::Component::ParentDir => {
                    if !normalized.pop() {
                        return Err("Path outside workspace".into());
                    }
                }
                c => normalized.push(c),
            }
        }
        if !normalized.starts_with(&self.cwd) {
            return Err("Path outside workspace".into());
        }
        Ok(normalized)
    }

    /// Read a file (UTF-8, lossy), truncated at `max_bytes`.
    pub fn read(&self, path: &str, max_bytes: usize) -> Value {
        match self.resolve(path) {
            Ok(p) => match std::fs::read_to_string(&p) {
                Ok(mut text) => {
                    let mut truncated = false;
                    if text.len() > max_bytes {
                        let mut boundary = max_bytes;
                        while boundary > 0 && !text.is_char_boundary(boundary) {
                            boundary -= 1;
                        }
                        text.truncate(boundary);
                        truncated = true;
                    }
                    if truncated {
                        text.push_str(&format!("\n... [truncated at {max_bytes} bytes]"));
                    }
                    json!({ "ok": true, "path": p.display().to_string(), "content": text })
                }
                Err(e) => json!({ "ok": false, "error": format!("{e}") }),
            },
            Err(e) => json!({ "ok": false, "error": e }),
        }
    }

    /// Write a file (creating parents) inside the workspace.
    pub fn write(&self, path: &str, content: &str) -> Value {
        match self.resolve(path) {
            Ok(p) => {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match std::fs::write(&p, content) {
                    Ok(()) => json!({ "ok": true, "path": p.display().to_string() }),
                    Err(e) => json!({ "ok": false, "error": format!("{e}") }),
                }
            }
            Err(e) => json!({ "ok": false, "error": e }),
        }
    }

    /// Case-insensitive substring search across files matching a glob.
    pub fn search(&self, pattern: &str, glob: &str) -> Value {
        use glob::Pattern;
        let pat = match Pattern::new(glob) {
            Ok(p) => p,
            Err(e) => return json!({ "ok": false, "error": format!("bad glob: {e}") }),
        };
        let mut files: Vec<String> = Vec::new();
        walk(self.cwd.as_path(), self.cwd.as_path(), &pat, &mut files, 0);
        let needle = pattern.to_lowercase();
        let mut matches: Vec<Value> = Vec::new();
        for rel in files.into_iter().take(500) {
            let full = self.cwd.join(&rel);
            if let Ok(text) = std::fs::read_to_string(&full) {
                if text.to_lowercase().contains(&needle) {
                    matches.push(json!(rel));
                    if matches.len() >= 50 {
                        break;
                    }
                }
            }
        }
        json!({ "ok": true, "pattern": pattern, "files": matches })
    }

    /// List a directory (subdirs first, then files, case-insensitive).
    pub fn list_dir(&self, path: &str) -> Value {
        match self.resolve(path) {
            Ok(p) => match std::fs::read_dir(&p) {
                Ok(rd) => {
                    let mut items: Vec<Value> = rd
                        .flatten()
                        .map(|e| {
                            let is_dir = e.path().is_dir();
                            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                            json!({
                                "name": e.file_name().to_string_lossy(),
                                "type": if is_dir { "dir" } else { "file" },
                                "size": size,
                            })
                        })
                        .collect();
                    items.sort_by(|a, b| {
                        let ta = a["type"].as_str() == Some("dir");
                        let tb = b["type"].as_str() == Some("dir");
                        if ta != tb {
                            tb.cmp(&ta)
                        } else {
                            a["name"]
                                .as_str()
                                .map(|s| s.to_lowercase())
                                .cmp(&b["name"].as_str().map(|s| s.to_lowercase()))
                        }
                    });
                    json!({ "ok": true, "path": p.display().to_string(), "entries": items })
                }
                Err(e) => json!({ "ok": false, "error": format!("{e}") }),
            },
            Err(e) => json!({ "ok": false, "error": e }),
        }
    }
}

/// Recursive directory walk collecting root-relative file paths matching a glob.
fn walk(
    root: &std::path::Path,
    dir: &std::path::Path,
    pat: &glob::Pattern,
    out: &mut Vec<String>,
    depth: u32,
) {
    if depth > 12 {
        return;
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().and_then(|f| f.to_str()) == Some(".git") {
                continue;
            }
            walk(root, &p, pat, out, depth + 1);
        } else if let Some(base) = p.file_name().and_then(|f| f.to_str()) {
            if pat.matches(base) {
                if let Ok(rel) = p.strip_prefix(root) {
                    out.push(
                        rel.to_string_lossy()
                            .replace(std::path::MAIN_SEPARATOR, "/"),
                    );
                }
            }
        }
    }
}

/// HTTP request tool.
pub struct WebTool;

impl WebTool {
    pub const NAME: &'static str = "web";
    pub const DESCRIPTION: &'static str = "Make HTTP GET/POST requests";

    fn client() -> Result<reqwest::Client, Value> {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::limited(10))
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| json!({ "ok": false, "error": format!("{e}") }))
    }

    /// GET a URL; returns status + headers + body (capped at 100k chars).
    pub async fn get(&self, url: &str) -> Value {
        let c = match Self::client() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match c.get(url).send().await {
            Ok(r) => {
                let status = r.status().as_u16();
                let headers: HashMap<String, String> = r
                    .headers()
                    .iter()
                    .filter_map(|(k, v)| Some((k.to_string(), v.to_str().ok()?.to_string())))
                    .collect();
                let body = cap_body(r.text().await.unwrap_or_default());
                json!({ "ok": true, "status": status, "headers": headers, "body": body })
            }
            Err(e) => json!({ "ok": false, "error": format!("{e}") }),
        }
    }

    /// POST JSON to a URL.
    pub async fn post(&self, url: &str, data: Option<&Value>) -> Value {
        let c = match Self::client() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let mut req = c.post(url);
        if let Some(d) = data {
            req = req.json(d);
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let body = cap_body(resp.text().await.unwrap_or_default());
                json!({ "ok": true, "status": status, "body": body })
            }
            Err(e) => json!({ "ok": false, "error": format!("{e}") }),
        }
    }
}

fn cap_body(mut s: String) -> String {
    const MAX: usize = 100_000;
    if s.len() > MAX {
        let mut b = MAX;
        while b > 0 && !s.is_char_boundary(b) {
            b -= 1;
        }
        s.truncate(b);
    }
    s
}

/// A handle to one agent's inbound messages.
#[derive(Clone, Debug)]
pub struct AgentInbox {
    bus: Arc<Mutex<HashMap<String, Mutex<tokio::sync::mpsc::UnboundedReceiver<Value>>>>>,
    id: String,
}

impl AgentInbox {
    /// Non-blocking receive of the next pending message.
    pub fn try_recv(&self) -> Option<Value> {
        let map = self.bus.lock().unwrap();
        let mut inbox = map.get(&self.id)?.lock().unwrap();
        inbox.try_recv().ok()
    }
}

/// Agent-to-agent message bus backed by in-memory mpsc channels.
///
/// In production this could be backed by Redis or SQLite pub/sub.
#[derive(Debug, Clone)]
pub struct A2AMessageBus {
    inbound: Arc<Mutex<HashMap<String, tokio::sync::mpsc::UnboundedSender<Value>>>>,
    outboxes: Arc<Mutex<HashMap<String, Mutex<tokio::sync::mpsc::UnboundedReceiver<Value>>>>>,
}

impl Default for A2AMessageBus {
    fn default() -> Self {
        Self {
            inbound: Arc::new(Mutex::new(HashMap::new())),
            outboxes: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl A2AMessageBus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an agent; returns its inbox handle. Re-registering an id
    /// replaces its channel.
    pub fn register_agent(&self, agent_id: &str) -> AgentInbox {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.inbound
            .lock()
            .unwrap()
            .insert(agent_id.to_string(), tx);
        self.outboxes
            .lock()
            .unwrap()
            .insert(agent_id.to_string(), Mutex::new(rx));
        AgentInbox {
            bus: self.outboxes.clone(),
            id: agent_id.to_string(),
        }
    }

    /// Unregister an agent.
    pub fn unregister_agent(&self, agent_id: &str) {
        self.inbound.lock().unwrap().remove(agent_id);
        self.outboxes.lock().unwrap().remove(agent_id);
    }

    /// Send a directed message; true only when both the sender and the
    /// receiver are registered.
    pub fn send(
        &self,
        sender_id: &str,
        receiver_id: &str,
        content: &str,
        message_type: &str,
    ) -> bool {
        let txs = self.inbound.lock().unwrap();
        if !txs.contains_key(sender_id) || !txs.contains_key(receiver_id) {
            return false;
        }
        let msg = json!({
            "sender_id": sender_id,
            "content": content,
            "message_type": message_type,
            "timestamp": now_iso(),
        });
        txs.get(receiver_id).unwrap().send(msg).is_ok()
    }

    /// Broadcast a message to every registered agent; returns recipient count.
    pub fn broadcast(&self, sender_id: &str, content: &str) -> usize {
        let txs = self.inbound.lock().unwrap();
        let msg = json!({
            "sender_id": sender_id,
            "content": content,
            "message_type": "broadcast",
            "timestamp": now_iso(),
        });
        txs.values().filter(|t| t.send(msg.clone()).is_ok()).count()
    }

    /// List registered agent ids.
    pub fn agents(&self) -> Vec<String> {
        self.inbound.lock().unwrap().keys().cloned().collect()
    }
}

/// Registry of the concrete tools available to the agent.
pub struct ToolRegistry {
    shell: ShellTool,
    fs: FileSystemTool,
    web: WebTool,
    a2a_bus: A2AMessageBus,
}

impl ToolRegistry {
    /// Build a registry rooted at `cwd`.
    pub fn new(cwd: Option<&std::path::Path>) -> Self {
        Self {
            shell: ShellTool::new(cwd, 120),
            fs: FileSystemTool::new(cwd),
            web: WebTool,
            a2a_bus: A2AMessageBus::new(),
        }
    }

    pub fn shell(&self) -> &ShellTool {
        &self.shell
    }

    pub fn fs(&self) -> &FileSystemTool {
        &self.fs
    }

    pub fn web(&self) -> &WebTool {
        &self.web
    }

    pub fn a2a(&self) -> &A2AMessageBus {
        &self.a2a_bus
    }

    /// Metadata list of available tools (name + description).
    pub fn list_tools(&self) -> Vec<Value> {
        vec![
            json!({ "name": ShellTool::NAME, "description": ShellTool::DESCRIPTION }),
            json!({ "name": FileSystemTool::NAME, "description": FileSystemTool::DESCRIPTION }),
            json!({ "name": WebTool::NAME, "description": WebTool::DESCRIPTION }),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_ws() -> PathBuf {
        let p = std::env::temp_dir().join(format!("prime_ws_{}", crate::short_id()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn fs_write_read_search() {
        let ws = tmp_ws();
        let ws2 = ws.clone();
        let fs = FileSystemTool::new(Some(ws2.as_path()));
        let w = fs.write("a/hello.py", "def hi():\n    print('hello')\n");
        assert!(w["ok"].as_bool().unwrap());
        let r = fs.read("a/hello.py", 1000);
        assert!(r["ok"].as_bool().unwrap());
        let s = fs.search("hello", "*.py");
        assert!(s["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f.as_str().map(|x| x.contains("hello.py")).unwrap_or(false)));
    }

    #[test]
    fn fs_escape_blocked() {
        let ws = tmp_ws();
        let fs = FileSystemTool::new(Some(ws.as_path()));
        let r = fs.read("../etc/passwd", 100);
        assert!(!r["ok"].as_bool().unwrap_or(false));
    }

    #[test]
    fn a2a_bus_directed_and_broadcast() {
        let bus = A2AMessageBus::new();
        let _rx = bus.register_agent("alpha");
        let _rx2 = bus.register_agent("beta");
        assert!(bus.send("alpha", "beta", "hi", "text"));
        assert!(!bus.send("alpha", "gamma", "hi", "text"));
        assert_eq!(bus.broadcast("alpha", "to all"), 2);
    }
}
