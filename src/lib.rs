//! Prime Agent Rust - a self-improving RLM agent framework.
//!
//! Rust refactor of `prime-agent-py`, built around:
//! - A durable SQLite-backed **Continual Harness** (memories, skills, prompt notes, subagent specs)
//! - An **RLM runtime** that spawns bounded sub-agents
//! - An **agent session** execution loop with JSONL transcripts
//! - A **toolset** (shell, filesystem, web, agent-to-agent bus)
//! - A **daemon** layer that persists and recovers session state

pub mod agent;
pub mod daemon;
pub mod harness;
pub mod prompts;
pub mod refine;
pub mod rlm;
pub mod tools;

pub use agent::{AgentSession, AgentSessionConfig};
pub use daemon::{DaemonSupervisor, SessionManager, SessionRecord, SessionState};
pub use harness::{ContinualHarness, EntityKind, HarnessEntity, Scope};
pub use refine::{refine_trajectory, RefinementChange, RefinementReport};
pub use rlm::{AgentMessage, RlmRuntime, SubAgentHandle};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default LLM model used when neither config nor `PRIME_AGENT_MODEL` set it.
pub const DEFAULT_MODEL: &str = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free";

/// Root data directory for the agent: `~/.prime/agent`
pub fn prime_agent_dir() -> std::path::PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join(".prime").join("agent")
}

/// Current UTC timestamp in RFC-3339 format, used for entity/record bookkeeping.
pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Random 8-char id (uuid4 prefix), mirroring the Python layout.
pub fn short_id() -> String {
    uuid::Uuid::new_v4().to_string()[..8].to_string()
}
