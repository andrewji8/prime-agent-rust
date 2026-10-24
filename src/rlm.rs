//! RLM (Recursive Language Model) Runtime.
//!
//! Rust port of `prime_agent/rlm`. Provides the agent-side API:
//! - `rlm(task, ...)` - spawn a bounded-depth sub-agent
//! - `send_message(...)` - send a message into the inter-agent queue
//! - `harness` - access to persistent state
//! - base system prompt assembly

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::harness::ContinualHarness;
use crate::prompts;
use crate::{now_iso, short_id};

/// Handle returned when spawning a sub-agent via `rlm()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubAgentHandle {
    pub rlm_child_id: String,
    pub name: String,
    pub session_dir: String,
    pub model: Option<String>,
    pub status: String,
    /// The child's final assistant answer, set once execution completes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Set when the child agent's run failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at: String,
}

/// Message sent between agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentMessage {
    pub sender_id: String,
    pub receiver_role: String, // "parent" | "child" | "sibling"
    pub receiver_name: Option<String>,
    pub content: String,
    pub message_type: String,
    pub created_at: String,
}

impl Default for AgentMessage {
    fn default() -> Self {
        Self {
            sender_id: String::new(),
            receiver_role: "parent".into(),
            receiver_name: None,
            content: String::new(),
            message_type: "text".into(),
            created_at: now_iso(),
        }
    }
}

/// Recursive Language Model Runtime.
///
/// Owns the kernel-side API the agent interacts with:
/// - spawning sub-agents with a recursion depth limit
/// - a message queue for inter-agent communication
/// - the shared `ContinualHarness`
pub struct RlmRuntime {
    agent_id: String,
    harness: ArcHarness,
    parent_id: Option<String>,
    max_depth: u32,
    current_depth: u32,
    subagents: std::sync::Mutex<HashMap<String, SubAgentHandle>>,
    message_tx: tokio::sync::mpsc::UnboundedSender<AgentMessage>,
    message_rx: std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<AgentMessage>>>,
}

use std::sync::{Arc, Mutex};

/// Shared-arc wrapper so a runtime can be handed to a child without
/// duplicating the SQLite handle (which is `Sync` but not cheap to clone).
type ArcHarness = Arc<Mutex<ContinualHarness>>;

impl RlmRuntime {
    /// Build a runtime with a fresh local-scope harness.
    pub fn new(agent_id: Option<String>) -> Self {
        Self::with_harness(
            agent_id,
            ContinualHarness::local().expect("harness open"),
            None,
            3,
            0,
        )
    }

    /// Build a runtime with an explicit harness (e.g. a temp DB in tests).
    pub fn with_harness(
        agent_id: Option<String>,
        harness: ContinualHarness,
        parent_id: Option<String>,
        max_depth: u32,
        current_depth: u32,
    ) -> Self {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            agent_id: agent_id.unwrap_or_else(short_id),
            harness: Arc::new(Mutex::new(harness)),
            parent_id,
            max_depth,
            current_depth,
            subagents: Mutex::new(HashMap::new()),
            message_tx: tx,
            message_rx: Mutex::new(Some(rx)),
        }
    }

    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    /// Shared access to the harness (SQLite handle is locked on each call).
    pub fn harness(&self) -> &Arc<Mutex<ContinualHarness>> {
        &self.harness
    }

    pub fn parent_id(&self) -> Option<&str> {
        self.parent_id.as_deref()
    }

    pub fn current_depth(&self) -> u32 {
        self.current_depth
    }

    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Spawn a child agent for parallel or background work.
    ///
    /// Executes the child's task synchronously to completion, then returns
    /// its handle (mirroring the Python semantics: `rlm()` awaits the child).
    ///
    /// # Errors
    /// Returns `Err` when the max recursion depth has been reached.
    pub async fn rlm(
        &self,
        task: &str,
        name: Option<&str>,
        model: Option<&str>,
        system_prompt: Option<&str>,
    ) -> Result<SubAgentHandle, String> {
        if self.current_depth >= self.max_depth {
            return Err(format!(
                "Max recursion depth {} reached. Cannot spawn child at depth {}.",
                self.max_depth, self.current_depth
            ));
        }

        let child_name: String = match name {
            Some(n) => n.to_string(),
            None => {
                let n = self.subagents.lock().unwrap().len() + 1;
                format!("sub_{n}")
            }
        };
        let child_id = short_id();
        let session_dir = crate::prime_agent_dir().join("sessions").join(&child_id);
        std::fs::create_dir_all(&session_dir).ok();

        let handle = SubAgentHandle {
            rlm_child_id: child_id.clone(),
            name: child_name,
            session_dir: session_dir.display().to_string(),
            model: model.map(|s| s.to_string()),
            status: "spawned".into(),
            result: None,
            error: None,
            created_at: now_iso(),
        };
        self.subagents
            .lock()
            .unwrap()
            .insert(child_id.clone(), handle.clone());

        // Child gets its own harness (fresh local DB), matching Python.
        let child_harness = ContinualHarness::local().map_err(|e| format!("child harness: {e}"))?;
        let child = Self::with_harness(
            Some(child_id),
            child_harness,
            Some(self.agent_id.clone()),
            self.max_depth,
            self.current_depth + 1,
        );

        let child_outcome = self.execute_child(&child, task, model, system_prompt).await;

        let mut updated = handle.clone();
        let mut subs = self.subagents.lock().unwrap();
        match &child_outcome {
            Ok(result) => {
                updated.status = "completed".into();
                updated.result = Some(result.clone());
            }
            Err(e) => {
                updated.status = "error".into();
                updated.error = Some(e.clone());
            }
        }
        if let Some(stored) = subs.get_mut(&handle.rlm_child_id) {
            *stored = updated.clone();
        }
        drop(subs);

        child_outcome.map(|_| updated)
    }

    /// Run a child agent's task loop.
    async fn execute_child(
        &self,
        child: &RlmRuntime,
        task: &str,
        model: Option<&str>,
        custom_system_prompt: Option<&str>,
    ) -> Result<String, String> {
        use crate::agent::{AgentSession, AgentSessionConfig};

        let config = AgentSessionConfig {
            agent_id: child.agent_id.clone(),
            system_prompt: Some(
                custom_system_prompt
                    .unwrap_or(&self.default_child_prompt(task))
                    .to_string(),
            ),
            max_turns: 10,
            model: model.map(|s| s.to_string()),
            ..Default::default()
        };
        let session = AgentSession::new(child.clone(), config);
        session.run(Some(task)).await
    }

    /// Default sub-agent system prompt for a spawned child.
    pub fn default_child_prompt(&self, task: &str) -> String {
        prompts::subagent_prompt(task)
    }

    /// List all spawned sub-agents.
    pub fn list_subagents(&self) -> Vec<SubAgentHandle> {
        self.subagents.lock().unwrap().values().cloned().collect()
    }

    /// Delete a spawned sub-agent handle.
    pub fn delete_subagent(&self, child_id: &str) -> bool {
        self.subagents.lock().unwrap().remove(child_id).is_some()
    }

    /// Send a message into the inter-agent queue.
    pub fn send_message(
        &self,
        message: &str,
        receiver_role: &str,
        receiver_name: Option<&str>,
    ) -> String {
        let msg = AgentMessage {
            sender_id: self.agent_id.clone(),
            receiver_role: receiver_role.to_string(),
            receiver_name: receiver_name.map(|s| s.to_string()),
            content: message.to_string(),
            ..AgentMessage::default()
        };
        let ack = self.message_tx.send(msg).is_ok();
        let target = if let Some(n) = receiver_name {
            format!("{receiver_role}/{n}")
        } else {
            receiver_role.to_string()
        };
        if ack {
            format!("[message sent to {target}]")
        } else {
            "[message dropped: queue closed]".into()
        }
    }

    /// Non-blocking receive of the next pending message (if any).
    pub fn receive_message(&self) -> Option<AgentMessage> {
        let mut rx = self.message_rx.lock().unwrap();
        rx.as_mut()?.try_recv().ok()
    }

    /// Base system prompt for the agent.
    pub fn get_base_system_prompt(&self) -> String {
        let mut p = prompts::default_system_prompt().to_string();
        // Layer any prompt notes from the harness onto the base prompt.
        if let Ok(h) = self.harness.lock() {
            if let Ok(notes) = h.list(Some(crate::harness::EntityKind::Prompt), None, 50, 0) {
                for note in notes {
                    p.push_str("\n\n[NOTICE] ");
                    p.push_str(&note.content);
                }
            }
        }
        p
    }

    /// Shut down: clear tracked sub-agent handles.
    pub fn shutdown(&self) {
        self.subagents.lock().unwrap().clear();
    }
}

impl Clone for RlmRuntime {
    fn clone(&self) -> Self {
        Self {
            agent_id: self.agent_id.clone(),
            harness: self.harness.clone(),
            parent_id: self.parent_id.clone(),
            max_depth: self.max_depth,
            current_depth: self.current_depth,
            subagents: std::sync::Mutex::new(self.subagents.lock().unwrap().clone()),
            message_tx: self.message_tx.clone(),
            message_rx: std::sync::Mutex::new(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::Scope;

    fn tmp_harness() -> ContinualHarness {
        let p = std::env::temp_dir().join(format!("harness_rlm_{}.db", short_id()));
        ContinualHarness::open(Some(p), Scope::Local).unwrap()
    }

    #[test]
    fn depth_limit_enforced() {
        let rt = RlmRuntime::with_harness(
            Some("a".into()),
            tmp_harness(),
            None,
            1,
            1, // already at max depth
        );
        let out = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(rt.rlm("do it", None, None, None));
        assert!(out.is_err());
        assert!(out.unwrap_err().contains("Max recursion depth"));
    }

    #[test]
    fn message_roundtrip() {
        let rt = RlmRuntime::with_harness(Some("a".into()), tmp_harness(), None, 3, 0);
        let ack = rt.send_message("hello", "parent", None);
        assert!(ack.contains("message sent"));
        let m = rt.receive_message().unwrap();
        assert_eq!(m.content, "hello");
        assert!(rt.receive_message().is_none());
    }
}
