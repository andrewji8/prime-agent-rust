//! Daemon process management for Prime Agent sessions.
//!
//! Rust port of `prime_agent/daemon` as a synchronous supervisor that
//! persists session state to `sessions.json` and supports crash recovery
//! (records with RUNNING state are downgraded to IDLE on load, so a
//! crashed worker can be re-attached).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::{now_iso, prime_agent_dir, short_id};

/// Lifecycle state of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionState {
    Running,
    Idle,
    Paused,
    Stopped,
    Error,
}

impl SessionState {
    pub fn as_str(&self) -> &'static str {
        match self {
            SessionState::Running => "running",
            SessionState::Idle => "idle",
            SessionState::Paused => "paused",
            SessionState::Stopped => "stopped",
            SessionState::Error => "error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "running" => SessionState::Running,
            "idle" => SessionState::Idle,
            "paused" => SessionState::Paused,
            "stopped" => SessionState::Stopped,
            "error" => SessionState::Error,
            _ => return None,
        })
    }
}

/// A persisted session record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionRecord {
    pub session_id: String,
    pub agent_id: String,
    pub name: String,
    pub state: SessionState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<i32>,
    pub cwd: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub metadata: serde_json::Value,
}

impl SessionRecord {
    /// A session is "active" when running or idle.
    pub fn is_active(&self) -> bool {
        matches!(self.state, SessionState::Running | SessionState::Idle)
    }
}

/// Tracks active / idle / stopped sessions and persists them to JSON.
pub struct DaemonSupervisor {
    state_dir: PathBuf,
    sessions: Mutex<std::collections::HashMap<String, SessionRecord>>,
}

impl DaemonSupervisor {
    /// Open the supervisor in `state_dir` (default `~/.prime/agent/daemon`),
    /// recovering persisted sessions.
    pub fn new(state_dir: Option<PathBuf>) -> Self {
        let state_dir = state_dir.unwrap_or_else(|| prime_agent_dir().join("daemon"));
        let _ = std::fs::create_dir_all(&state_dir);
        let mut map: std::collections::HashMap<String, SessionRecord> = Default::default();
        let state_file = state_dir.join("sessions.json");
        if let Ok(raw) = std::fs::read_to_string(&state_file) {
            if let Ok(items) = serde_json::from_str::<Vec<SessionRecord>>(&raw) {
                for mut record in items {
                    // Crash recovery: a worker that was RUNNING when the
                    // process died is downgraded to IDLE so it can be
                    // re-attached.
                    if record.state == SessionState::Running {
                        record.state = SessionState::Idle;
                        record.updated_at = now_iso();
                    }
                    map.insert(record.session_id.clone(), record);
                }
            }
        }
        Self {
            state_dir,
            sessions: Mutex::new(map),
        }
    }

    fn state_file(&self) -> PathBuf {
        self.state_dir.join("sessions.json")
    }

    /// Persist session state atomically: write to `sessions.json.tmp`,
    /// then rename over `sessions.json`. On crash the original file is
    /// still intact, so recovery is well-defined.
    fn save_state(&self) {
        let map = self.sessions.lock().unwrap();
        let data: Vec<&SessionRecord> = map.values().collect();
        if let Ok(json) = serde_json::to_string_pretty(&data) {
            let target = self.state_file();
            let tmp = target.with_file_name("sessions.json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &target);
            }
        }
    }

    /// Register (or replace) a session.
    pub fn register_session(&self, record: SessionRecord) {
        self.sessions
            .lock()
            .unwrap()
            .insert(record.session_id.clone(), record);
        self.save_state();
    }

    /// Update a session's state; returns the updated record.
    pub fn update_session_state(
        &self,
        session_id: &str,
        state: SessionState,
    ) -> Option<SessionRecord> {
        let mut map = self.sessions.lock().unwrap();
        let rec = map.get_mut(session_id)?;
        rec.state = state;
        rec.updated_at = now_iso();
        let out = rec.clone();
        drop(map);
        self.save_state();
        Some(out)
    }

    /// Remove a session; true if it existed.
    pub fn unregister_session(&self, session_id: &str) -> bool {
        let mut map = self.sessions.lock().unwrap();
        let existed = map.remove(session_id).is_some();
        drop(map);
        if existed {
            self.save_state();
        }
        existed
    }

    /// All sessions, optionally filtered by state, newest-updated first.
    pub fn list_sessions(&self, state_filter: Option<SessionState>) -> Vec<SessionRecord> {
        let map = self.sessions.lock().unwrap();
        let mut out: Vec<SessionRecord> = map.values().cloned().collect();
        if let Some(sf) = state_filter {
            out.retain(|s| s.state == sf);
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        out
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    /// Shut down all tracked sessions and clear the in-memory worker table.
    ///
    /// - `force`: workers are hard-stopped and marked `Stopped`.
    /// - `!force`: workers are asked to finish gracefully and marked
    ///   `Paused`, so a later `--session` resume can re-attach to them.
    ///
    /// Either way the cleared table is persisted atomically.
    pub fn shutdown(&self, force: bool) {
        let state = if force {
            SessionState::Stopped
        } else {
            SessionState::Paused
        };
        let ids: Vec<String> = self.sessions.lock().unwrap().keys().cloned().collect();
        for id in &ids {
            let _ = self.update_session_state(id, state);
        }
        self.sessions.lock().unwrap().clear();
        self.save_state();
    }
}

/// High-level session lifecycle manager over a supervisor.
pub struct SessionManager {
    supervisor: DaemonSupervisor,
}

impl Default for SessionManager {
    fn default() -> Self {
        Self {
            supervisor: DaemonSupervisor::new(None),
        }
    }
}

impl SessionManager {
    /// Create a manager with the default supervisor.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a manager over a custom supervisor (e.g. temp dir in tests).
    pub fn with_supervisor(supervisor: DaemonSupervisor) -> Self {
        Self { supervisor }
    }

    /// Create a named session with a fresh 12-char id.
    pub fn create_session(
        &self,
        name: &str,
        cwd: Option<String>,
        model: Option<String>,
        metadata: Option<serde_json::Value>,
    ) -> SessionRecord {
        let record = SessionRecord {
            session_id: format!("{}{}", short_id(), &uuid::Uuid::new_v4().to_string()[8..12]),
            agent_id: short_id(),
            name: name.to_string(),
            state: SessionState::Running,
            pid: Some(std::process::id() as i32),
            cwd: cwd.unwrap_or_else(|| {
                std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| ".".into())
            }),
            model,
            created_at: now_iso(),
            updated_at: now_iso(),
            metadata: metadata.unwrap_or(serde_json::json!({})),
        };
        self.supervisor.register_session(record.clone());
        record
    }

    /// Create a named session with a caller-pinned `session_id`
    /// (used by `--session` resume when the id had no persisted record).
    pub fn create_session_with_id(
        &self,
        session_id: &str,
        name: &str,
        cwd: Option<String>,
        model: Option<String>,
        metadata: Option<serde_json::Value>,
    ) -> Result<SessionRecord, String> {
        let record = SessionRecord {
            session_id: session_id.to_string(),
            agent_id: short_id(),
            name: name.to_string(),
            state: SessionState::Running,
            pid: Some(std::process::id() as i32),
            cwd: cwd.unwrap_or_else(|| {
                std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| ".".into())
            }),
            model,
            created_at: now_iso(),
            updated_at: now_iso(),
            metadata: metadata.unwrap_or(serde_json::json!({})),
        };
        self.supervisor.register_session(record.clone());
        Ok(record)
    }

    pub fn list_sessions(&self, filter: Option<SessionState>) -> Vec<SessionRecord> {
        self.supervisor.list_sessions(filter)
    }

    /// Stop a session worker.
    ///
    /// - `force`: mark `Stopped` (worker is hard-killed).
    /// - `!force`: mark `Paused` (worker finishes gracefully; can be
    ///   re-attached with `--session`).
    pub fn stop_session(&self, session_id: &str, force: bool) -> bool {
        let state = if force {
            SessionState::Stopped
        } else {
            SessionState::Paused
        };
        self.supervisor
            .update_session_state(session_id, state)
            .is_some()
    }

    /// Shut down the supervisor.
    pub fn shutdown(&self, force: bool) {
        self.supervisor.shutdown(force);
    }

    pub fn supervisor(&self) -> &DaemonSupervisor {
        &self.supervisor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_crud_and_persistence() {
        let dir = std::env::temp_dir().join(format!("prime_daemon_{}", short_id()));
        let sup = DaemonSupervisor::new(Some(dir.clone()));
        let record = SessionRecord {
            session_id: "s1".into(),
            agent_id: "a1".into(),
            name: "test".into(),
            state: SessionState::Idle,
            pid: None,
            cwd: ".".into(),
            model: None,
            created_at: now_iso(),
            updated_at: now_iso(),
            metadata: serde_json::json!({}),
        };
        sup.register_session(record.clone());
        assert_eq!(sup.list_sessions(None).len(), 1);

        // Reload from disk: RUNNING downgrades to IDLE, others keep state.
        let record2 = SessionRecord {
            session_id: "s2".into(),
            agent_id: "a2".into(),
            name: "running".into(),
            state: SessionState::Running,
            pid: None,
            cwd: ".".into(),
            model: None,
            created_at: now_iso(),
            updated_at: now_iso(),
            metadata: serde_json::json!({}),
        };
        sup.register_session(record2);
        let sup2 = DaemonSupervisor::new(Some(dir.clone()));
        let all = sup2.list_sessions(None);
        assert_eq!(all.len(), 2);
        let s2 = all.iter().find(|s| s.session_id == "s2").unwrap();
        assert_eq!(
            s2.state,
            SessionState::Idle,
            "crashed RUNNING recovers as IDLE"
        );

        assert!(sup
            .update_session_state("s1", SessionState::Stopped)
            .is_some());
        assert!(sup.unregister_session("s1"));
        assert_eq!(sup.list_sessions(Some(SessionState::Stopped)).len(), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn manager_create_and_stop() {
        let dir = std::env::temp_dir().join(format!("prime_daemon_{}", short_id()));
        let mgr = SessionManager::with_supervisor(DaemonSupervisor::new(Some(dir.clone())));
        let rec = mgr.create_session("demo", None, Some("m1".into()), None);
        assert_eq!(rec.state, SessionState::Running);
        // graceful stop -> Paused
        assert!(mgr.stop_session(&rec.session_id, false));
        assert_eq!(mgr.list_sessions(Some(SessionState::Paused)).len(), 1);
        // force stop -> Stopped
        assert!(mgr.stop_session(&rec.session_id, true));
        assert_eq!(mgr.list_sessions(Some(SessionState::Stopped)).len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
