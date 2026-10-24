//! Core Agent Session runtime.
//!
//! Rust port of `prime_agent/agent`. Manages the agent's execution loop:
//! - Receives prompts and queues them
//! - Calls an LLM provider (OpenRouter-compatible, or a simulated fallback)
//! - Writes JSONL transcripts
//! - Tracks goals and heartbeats

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::rlm::RlmRuntime;
use crate::{now_iso, short_id};

/// Configuration for an agent session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentSessionConfig {
    pub agent_id: String,
    pub system_prompt: Option<String>,
    pub max_turns: u32,
    pub max_tokens: u32,
    pub model: Option<String>,
    pub cwd: Option<String>,
    pub session_dir: Option<String>,
}

impl Default for AgentSessionConfig {
    fn default() -> Self {
        Self {
            agent_id: short_id(),
            system_prompt: None,
            max_turns: 50,
            max_tokens: 80_000,
            model: None,
            cwd: None,
            session_dir: None,
        }
    }
}

/// A single conversation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnResult {
    pub role: String, // "user" | "assistant" | "system" | "tool"
    pub content: String,
    pub turn_number: u32,
    pub tool_calls: Vec<serde_json::Value>,
    pub metadata: serde_json::Value,
    pub timestamp: String,
}

impl TurnResult {
    fn new(role: &str, content: String) -> Self {
        Self {
            role: role.into(),
            content,
            turn_number: 0,
            tool_calls: Vec::new(),
            metadata: serde_json::json!({}),
            timestamp: now_iso(),
        }
    }
}

/// A LLM chat message (OpenAI/OpenRouter-compatible shape).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Trait abstracting the LLM backend so it can be swapped or faked in tests.
#[async_trait::async_trait]
pub trait LlmBackend: Send + Sync {
    /// Issue a chat completion and return the assistant content.
    ///
    /// `max_tokens` is forwarded to the provider when `> 0`; `0` means the
    /// provider default.
    async fn complete(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: u32,
    ) -> Result<String, String>;
}

/// OpenRouter-compatible HTTP backend (uses `PRIME_AGENT_API_KEY`).
pub struct OpenRouterBackend {
    client: reqwest::Client,
}

impl OpenRouterBackend {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }
}

impl Default for OpenRouterBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl LlmBackend for OpenRouterBackend {
    async fn complete(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: u32,
    ) -> Result<String, String> {
        let key = std::env::var("PRIME_AGENT_API_KEY")
            .map_err(|_| "PRIME_AGENT_API_KEY not set".to_string())?;
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": false,
        });
        if max_tokens > 0 {
            body["max_tokens"] = serde_json::json!(max_tokens);
        }
        let resp = self
            .client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .bearer_auth(&key)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("request failed: {e}"))?;

        let status = resp.status();
        if !status.is_success() {
            let body_text = resp.text().await.unwrap_or_default();
            return Err(format!(
                "OpenRouter returned HTTP {status}: {}",
                body_text.chars().take(500).collect::<String>()
            ));
        }

        let v: serde_json::Value = resp.json().await.map_err(|e| format!("bad json: {e}"))?;
        if let Some(err) = v.get("error") {
            return Err(format!("LLM API error: {err}"));
        }
        Ok(v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string())
    }
}

/// Fallback backend used when no API key is configured; echoes a simulated
/// acknowledgement (mirrors the Python `ImportError` path).
pub struct SimulatedBackend;

#[async_trait::async_trait]
impl LlmBackend for SimulatedBackend {
    async fn complete(
        &self,
        _model: &str,
        messages: &[ChatMessage],
        _max_tokens: u32,
    ) -> Result<String, String> {
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let truncated: String = last_user.chars().take(200).collect();
        Ok(format!(
            "[SIMULATED] Received prompt: {truncated}...\n\
             No LLM API key is configured; set PRIME_AGENT_API_KEY for real calls."
        ))
    }
}

/// Choose a backend: real OpenRouter if a key is present, else simulated.
pub fn default_backend() -> Box<dyn LlmBackend> {
    if std::env::var("PRIME_AGENT_API_KEY").is_ok() {
        Box::new(OpenRouterBackend::new())
    } else {
        Box::new(SimulatedBackend)
    }
}

/// Main agent session execution loop.
///
/// Owns:
/// - provider calls
/// - the prompt queue (a tokio unbounded mpsc channel, drain semantics)
/// - transcript writing (JSONL)
/// - goal / heartbeat state
pub struct AgentSession {
    runtime: RlmRuntime,
    config: AgentSessionConfig,
    backend: Box<dyn LlmBackend>,
    turns: std::sync::Mutex<Vec<TurnResult>>,
    prompt_tx: tokio::sync::mpsc::UnboundedSender<String>,
    /// The receiver lives in a short-lived `std::sync::Mutex` so it can be
    /// mutated through `&self`; the guard is never held across an await,
    /// so this does not block the async executor.
    prompt_rx: std::sync::Mutex<tokio::sync::mpsc::UnboundedReceiver<String>>,
    turn_count: std::sync::atomic::AtomicU32,
    running: std::sync::atomic::AtomicBool,
    current_goal: std::sync::Mutex<Option<String>>,
    goal_progress: std::sync::Mutex<String>,
    session_dir: PathBuf,
    transcript_path: PathBuf,
}

impl AgentSession {
    /// Build a session with the default LLM backend.
    pub fn new(runtime: RlmRuntime, config: AgentSessionConfig) -> Self {
        Self::with_backend(runtime, config, default_backend())
    }

    /// Build a session with an explicit backend (useful for tests).
    pub fn with_backend(
        runtime: RlmRuntime,
        config: AgentSessionConfig,
        backend: Box<dyn LlmBackend>,
    ) -> Self {
        let session_dir = config
            .session_dir
            .clone()
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                crate::prime_agent_dir()
                    .join("sessions")
                    .join(&config.agent_id)
            });
        let _ = std::fs::create_dir_all(&session_dir);
        let transcript_path = session_dir.join("transcript.jsonl");

        let (prompt_tx, prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            runtime,
            config,
            backend,
            turns: std::sync::Mutex::new(Vec::new()),
            prompt_tx,
            prompt_rx: std::sync::Mutex::new(prompt_rx),
            turn_count: std::sync::atomic::AtomicU32::new(0),
            running: std::sync::atomic::AtomicBool::new(false),
            current_goal: std::sync::Mutex::new(None),
            goal_progress: std::sync::Mutex::new(String::new()),
            session_dir,
            transcript_path,
        }
    }

    /// Run the session loop with an optional initial prompt.
    ///
    /// Uses drain semantics: it enqueues the prompt (if any) plus anything
    /// queued so far, processes each one as a turn, and returns once the
    /// queue is empty. Returns the final assistant answer.
    pub async fn run(&self, initial_prompt: Option<&str>) -> Result<String, String> {
        self.running
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(p) = initial_prompt {
            self.enqueue_prompt(p)?;
        }

        let system_prompt = self
            .config
            .system_prompt
            .clone()
            .unwrap_or_else(|| self.runtime.get_base_system_prompt());
        self.append_turn(TurnResult::new("system", system_prompt));

        // Drain the mpsc channel: each call to run() consumes all pending
        // prompts and returns. The channel is persistent across run() calls,
        // so future enqueues between runs are still delivered.
        while self.is_running() && self.turn_count() < self.config.max_turns {
            // Guard is dropped at the end of this statement (try_recv is
            // non-blocking), so it is never held across an await point.
            let user_input = match self.prompt_rx.lock().unwrap().try_recv() {
                Ok(m) => m,
                Err(_) => break, // queue drained
            };

            let lower = user_input.to_lowercase();
            if lower == "exit" || lower == "quit" || lower == "/quit" {
                self.stop();
                break;
            }

            self.turn_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let n = self.turn_count();
            self.append_turn(TurnResult::new("user", user_input.clone()));

            match self.execute_turn(&user_input).await {
                Ok(response) => {
                    self.append_turn(TurnResult {
                        turn_number: n,
                        role: "assistant".into(),
                        content: response,
                        tool_calls: Vec::new(),
                        metadata: serde_json::json!({}),
                        timestamp: now_iso(),
                    });
                }
                Err(e) => {
                    let msg = format!("[ERROR] Turn {n} failed: {e}");
                    self.append_turn(TurnResult::new("system", msg));
                }
            }
        }

        self.running
            .store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(self.get_final_answer())
    }

    /// One turn: build messages and call the LLM backend.
    async fn execute_turn(&self, user_input: &str) -> Result<String, String> {
        let messages = self.build_messages(user_input);
        let model = self
            .config
            .model
            .clone()
            .or_else(|| std::env::var("PRIME_AGENT_MODEL").ok())
            .unwrap_or_else(|| crate::DEFAULT_MODEL.to_string());
        self.backend
            .complete(&model, &messages, self.config.max_tokens)
            .await
    }

    /// Assemble the rolling context window (last 20 turns) plus the new input.
    fn build_messages(&self, user_input: &str) -> Vec<ChatMessage> {
        let turns = self.turns.lock().unwrap();
        let start = turns.len().saturating_sub(20);
        let mut messages: Vec<ChatMessage> = turns[start..]
            .iter()
            .filter(|t| matches!(t.role.as_str(), "user" | "assistant" | "system"))
            .map(|t| ChatMessage {
                role: t.role.clone(),
                content: t.content.clone(),
            })
            .collect();
        // Wire in the active goal, when set: the goal template is injected
        // as a system message right before the new user input.
        if let Some(goal) = self.current_goal.lock().unwrap().clone() {
            let progress = self.goal_progress.lock().unwrap().clone();
            messages.push(ChatMessage {
                role: "system".into(),
                content: crate::prompts::goal_prompt(&goal, &progress),
            });
        }
        messages.push(ChatMessage {
            role: "user".into(),
            content: user_input.to_string(),
        });
        messages
    }

    fn append_turn(&self, turn: TurnResult) {
        self.turns.lock().unwrap().push(turn.clone());
        // Write one JSONL line; transcript failures are non-fatal.
        let mut entry = serde_json::json!({
            "turn": self.turn_count(),
            "role": turn.role,
            "content": turn.content,
            "timestamp": turn.timestamp,
        });
        if !turn.tool_calls.is_empty() {
            entry["tool_calls"] = serde_json::json!(turn.tool_calls);
        }
        if let Ok(line) = serde_json::to_string(&entry) {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.transcript_path)
            {
                let _ = f.write_all(format!("{line}\n").as_bytes());
            }
        }
    }

    /// Last non-empty assistant turn, or empty string.
    pub fn get_final_answer(&self) -> String {
        let turns = self.turns.lock().unwrap();
        turns
            .iter()
            .rev()
            .find(|t| t.role == "assistant" && !t.content.trim().is_empty())
            .map(|t| t.content.clone())
            .unwrap_or_default()
    }

    /// Queue a prompt for the next turn.
    pub fn enqueue_prompt(&self, prompt: &str) -> Result<(), String> {
        self.prompt_tx
            .send(prompt.to_string())
            .map_err(|_| "prompt channel closed".to_string())?;
        Ok(())
    }

    pub fn stop(&self) {
        self.running
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// The RLM runtime this session runs on (for sub-agent / harness access).
    pub fn runtime(&self) -> &RlmRuntime {
        &self.runtime
    }

    /// Shared access to the session's harness.
    pub fn harness(&self) -> &std::sync::Arc<std::sync::Mutex<crate::harness::ContinualHarness>> {
        self.runtime.harness()
    }

    pub fn turn_count(&self) -> u32 {
        self.turn_count.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn is_running(&self) -> bool {
        self.running.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn set_goal(&self, goal: &str) {
        *self.current_goal.lock().unwrap() = Some(goal.to_string());
    }

    pub fn current_goal(&self) -> Option<String> {
        self.current_goal.lock().unwrap().clone()
    }

    /// Record progress toward the active goal (surfaced in goal prompts).
    pub fn set_progress(&self, progress: &str) {
        *self.goal_progress.lock().unwrap() = progress.to_string();
    }

    pub fn current_progress(&self) -> String {
        self.goal_progress.lock().unwrap().clone()
    }

    /// Build the heartbeat prompt (resume after a pause) and enqueue it as
    /// the next turn. The subsequent `run(None)` processes it.
    pub fn resume_heartbeat(&self) {
        let goal = self
            .current_goal()
            .unwrap_or_else(|| "the active goal".to_string());
        let progress = self.current_progress();
        let msg = crate::prompts::heartbeat_prompt(&goal, &progress);
        let _ = self.prompt_tx.send(format!("[HEARTBEAT] {msg}"));
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    pub fn turns(&self) -> Vec<TurnResult> {
        self.turns.lock().unwrap().clone()
    }

    /// Rehydrate this session's context from its JSONL transcript
    /// (`--session` resume / crash recovery). Replays stored user and
    /// assistant turns; the auto system prompt is not re-added.
    pub fn rehydrate_from_transcript(&self) -> usize {
        let path = &self.transcript_path;
        let Ok(raw) = std::fs::read_to_string(path) else {
            return 0;
        };
        let mut restored = 0usize;
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let role = v.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if !matches!(role, "user" | "assistant") {
                continue;
            }
            let content = v
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            let turn_number = v.get("turn").and_then(|t| t.as_u64()).unwrap_or(0) as u32;
            let ts = v
                .get("timestamp")
                .and_then(|t| t.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(now_iso);
            let mut entry = TurnResult::new(role, content);
            entry.turn_number = turn_number;
            entry.timestamp = ts;
            self.turns.lock().unwrap().push(entry);
            restored += 1;
        }
        restored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoBackend;

    #[async_trait::async_trait]
    impl LlmBackend for EchoBackend {
        async fn complete(
            &self,
            _model: &str,
            messages: &[ChatMessage],
            _max_tokens: u32,
        ) -> Result<String, String> {
            Ok(format!("echo: {} messages", messages.len()))
        }
    }

    fn make_session() -> AgentSession {
        let p = std::env::temp_dir().join(format!("harness_agent_{}.db", short_id()));
        let h = crate::harness::ContinualHarness::open(Some(p), crate::harness::Scope::Local)
            .expect("harness open");
        let rt = RlmRuntime::with_harness(Some("test".into()), h, None, 3, 0);
        AgentSession::with_backend(rt, AgentSessionConfig::default(), Box::new(EchoBackend))
    }

    #[tokio::test]
    async fn run_echo_turn() {
        let s = make_session();
        let out = s.run(Some("hello")).await.unwrap();
        assert!(out.contains("echo:"));
        assert_eq!(s.turn_count(), 1);
        let transcript = s.session_dir().join("transcript.jsonl");
        let lines = std::fs::read_to_string(&transcript).unwrap();
        assert!(lines.lines().count() >= 2); // system + user + assistant
    }

    #[tokio::test]
    async fn quit_stops_loop() {
        let s = make_session();
        let out = s.run(Some("quit")).await.unwrap();
        assert!(out.is_empty());
        assert!(!s.is_running());
    }

    #[test]
    fn prompt_template_helpers() {
        let g = crate::prompts::goal_prompt("goal", "50%");
        assert!(g.contains("goal") && g.contains("50%"));
    }
}
