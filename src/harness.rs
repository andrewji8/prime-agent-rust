//! Continual Harness - SQLite-backed durable state for Prime Agent.
//!
//! Rust port of `prime_agent/harness`. The harness stores four entity
//! types (plus refinement events) in a single SQLite table:
//! - **prompt** notes: supplemental prompt instructions
//! - **memory**: factual memories learned during execution
//! - **skill**: reusable code blocks / workflows
//! - **subagent** specs: reusable sub-agent configurations
//!
//! Records carry `local` (session) or `global` scope.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rusqlite::{params, Connection, ToSql};
use serde::{Deserialize, Serialize};

use crate::{now_iso, prime_agent_dir};

/// Error type for harness operations (wraps SQLite + I/O failures).
#[derive(Debug)]
pub enum HarnessError {
    /// A SQLite-level failure (open, query, constraint, etc.).
    Db(String),
    /// The harness connection was explicitly closed.
    Closed,
}

impl std::fmt::Display for HarnessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HarnessError::Db(msg) => write!(f, "harness db error: {msg}"),
            HarnessError::Closed => write!(f, "harness connection is closed"),
        }
    }
}

impl std::error::Error for HarnessError {}

impl From<rusqlite::Error> for HarnessError {
    fn from(e: rusqlite::Error) -> Self {
        HarnessError::Db(e.to_string())
    }
}

/// The kind of a harness entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntityKind {
    Prompt,
    Memory,
    Skill,
    Subagent,
    Refinement,
}

impl EntityKind {
    /// The stored SQL string value.
    pub fn as_str(&self) -> &'static str {
        match self {
            EntityKind::Prompt => "prompt",
            EntityKind::Memory => "memory",
            EntityKind::Skill => "skill",
            EntityKind::Subagent => "subagent",
            EntityKind::Refinement => "refinement",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "prompt" => EntityKind::Prompt,
            "memory" => EntityKind::Memory,
            "skill" => EntityKind::Skill,
            "subagent" => EntityKind::Subagent,
            "refinement" => EntityKind::Refinement,
            _ => return None,
        })
    }
}

/// Persistence scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    Local,
    Global,
}

impl Scope {
    pub fn as_str(&self) -> &'static str {
        match self {
            Scope::Local => "local",
            Scope::Global => "global",
        }
    }
}

/// A single harness row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarnessEntity {
    pub id: Option<i64>,
    pub kind: String,
    pub scope: String,
    pub name: String,
    pub content: String,
    pub metadata: serde_json::Value,
    pub created_at: String,
    pub updated_at: String,
}

fn row_to_entity(r: &rusqlite::Row) -> rusqlite::Result<HarnessEntity> {
    let metadata_raw: String = r.get(5)?;
    Ok(HarnessEntity {
        id: Some(r.get(0)?),
        kind: r.get(1)?,
        scope: r.get(2)?,
        name: r.get(3)?,
        content: r.get(4)?,
        metadata: serde_json::from_str(&metadata_raw)
            .unwrap_or(serde_json::Value::Object(Default::default())),
        created_at: r.get(6)?,
        updated_at: r.get(7)?,
    })
}

/// SQLite-backed persistent state store for Prime Agent.
pub struct ContinualHarness {
    conn: Option<Connection>,
    db_path: PathBuf,
    scope: Scope,
}

impl ContinualHarness {
    fn conn(&self) -> Result<&Connection, HarnessError> {
        self.conn.as_ref().ok_or(HarnessError::Closed)
    }

    /// Open (creating if needed) the harness DB for a scope.
    ///
    /// `db_path` of `None` resolves to `~/.prime/agent/harness_{local|global}.db`.
    pub fn open(db_path: Option<PathBuf>, scope: Scope) -> Result<Self, HarnessError> {
        let db_path = match db_path {
            Some(p) => p,
            None => {
                let suffix = match scope {
                    Scope::Local => "local",
                    Scope::Global => "global",
                };
                let dir = prime_agent_dir();
                std::fs::create_dir_all(&dir).map_err(|e| {
                    HarnessError::Db(format!("cannot create {}: {e}", dir.display()))
                })?;
                dir.join(format!("harness_{suffix}.db"))
            }
        };
        let conn = Connection::open(&db_path)?;
        let h = Self {
            conn: Some(conn),
            scope,
            db_path,
        };
        h.init_db()?;
        Ok(h)
    }

    /// Default local-scope harness in the standard location.
    pub fn local() -> Result<Self, HarnessError> {
        Self::open(None, Scope::Local)
    }

    fn init_db(&self) -> Result<(), HarnessError> {
        self.conn()?.execute_batch(
            "CREATE TABLE IF NOT EXISTS harness_entities (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 kind TEXT NOT NULL CHECK(kind IN ('prompt', 'memory', 'skill', 'subagent', 'refinement')),
                 scope TEXT NOT NULL DEFAULT 'local',
                 name TEXT NOT NULL,
                 content TEXT NOT NULL,
                 metadata TEXT DEFAULT '{}',
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_harness_kind ON harness_entities(kind);
             CREATE INDEX IF NOT EXISTS idx_harness_scope ON harness_entities(scope);
             CREATE INDEX IF NOT EXISTS idx_harness_name ON harness_entities(name);",
        )?;
        Ok(())
    }

    pub fn db_path(&self) -> &std::path::Path {
        &self.db_path
    }

    pub fn scope(&self) -> Scope {
        self.scope
    }

    /// Insert a new entity and return it (with assigned id).
    pub fn create(
        &self,
        kind: EntityKind,
        name: &str,
        content: &str,
        metadata: Option<serde_json::Value>,
    ) -> Result<HarnessEntity, HarnessError> {
        let conn = self.conn()?;
        let now = now_iso();
        let meta_value = metadata.clone().unwrap_or_else(|| serde_json::json!({}));
        let meta_json = serde_json::to_string(&meta_value).unwrap_or_else(|_| "{}".into());
        let n = self.scope.as_str();
        conn.execute(
            "INSERT INTO harness_entities (kind, scope, name, content, metadata, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![kind.as_str(), n, name, content, meta_json, now.clone(), now],
        )?;
        let id = conn.last_insert_rowid();
        Ok(HarnessEntity {
            id: Some(id),
            kind: kind.as_str().to_string(),
            scope: n.to_string(),
            name: name.to_string(),
            content: content.to_string(),
            metadata: meta_value,
            created_at: now.clone(),
            updated_at: now,
        })
    }

    /// Convenience: create a memory.
    pub fn create_memory(&self, fact: &str) -> Result<HarnessEntity, HarnessError> {
        self.create(EntityKind::Memory, fact, fact, None)
    }

    /// Convenience: create a reusable skill.
    pub fn create_skill(
        &self,
        name: &str,
        code: &str,
        description: &str,
    ) -> Result<HarnessEntity, HarnessError> {
        let meta = serde_json::json!({ "description": description });
        self.create(EntityKind::Skill, name, code, Some(meta))
    }

    /// Convenience: create a prompt note.
    pub fn create_prompt_note(&self, note: &str) -> Result<HarnessEntity, HarnessError> {
        self.create(EntityKind::Prompt, note, note, None)
    }

    /// All skills in scope, newest first.
    pub fn list_skills(&self, limit: i64) -> Result<Vec<HarnessEntity>, HarnessError> {
        self.list(Some(EntityKind::Skill), None, limit, 0)
    }

    /// Fetch by id (id is global, not scope-filtered, mirroring Python).
    pub fn get(&self, entity_id: i64) -> Result<Option<HarnessEntity>, HarnessError> {
        let mut st = self
            .conn()?
            .prepare("SELECT * FROM harness_entities WHERE id = ?1")?;
        let mut it = st.query_map(params![entity_id], row_to_entity)?;
        match it.next() {
            Some(Ok(e)) => Ok(Some(e)),
            Some(Err(e)) => Err(HarnessError::Db(e.to_string())),
            None => Ok(None),
        }
    }

    /// Fetch by kind + name within scope.
    pub fn get_by_name(
        &self,
        kind: EntityKind,
        name: &str,
    ) -> Result<Option<HarnessEntity>, HarnessError> {
        let mut st = self.conn()?.prepare(
            "SELECT * FROM harness_entities WHERE kind = ?1 AND name = ?2 AND scope = ?3",
        )?;
        let n = self.scope.as_str();
        let mut it = st.query_map(params![kind.as_str(), name, n], row_to_entity)?;
        match it.next() {
            Some(Ok(e)) => Ok(Some(e)),
            Some(Err(e)) => Err(HarnessError::Db(e.to_string())),
            None => Ok(None),
        }
    }

    /// List entities, optionally filtered by kind and name substring.
    pub fn list(
        &self,
        kind: Option<EntityKind>,
        name_pattern: Option<&str>,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<HarnessEntity>, HarnessError> {
        let conn = self.conn()?;
        let n = self.scope.as_str();
        let mut sql = String::from("SELECT * FROM harness_entities WHERE scope = ?1");
        let mut bindings: Vec<Box<dyn ToSql>> = vec![Box::new(n.to_string())];
        if let Some(k) = kind {
            sql.push_str(" AND kind = ?2");
            bindings.push(Box::new(k.as_str().to_string()));
        }
        if let Some(p) = name_pattern {
            sql.push_str(&format!(" AND name LIKE ?{}", bindings.len() + 1));
            bindings.push(Box::new(format!("%{p}%")));
        }
        sql.push_str(&format!(
            " ORDER BY updated_at DESC LIMIT ?{} OFFSET ?{}",
            bindings.len() + 1,
            bindings.len() + 2
        ));
        bindings.push(Box::new(limit));
        bindings.push(Box::new(offset));
        let refs: Vec<&dyn ToSql> = bindings.iter().map(|b| b.as_ref()).collect();
        let mut st = conn.prepare(&sql)?;
        let out = st.query_map(&refs[..], row_to_entity)?;
        out.collect::<Result<Vec<_>, _>>()
            .map_err(|e| HarnessError::Db(e.to_string()))
    }

    /// Update content / metadata of an existing entity.
    pub fn update(
        &self,
        entity_id: i64,
        content: Option<&str>,
        metadata: Option<serde_json::Value>,
    ) -> Result<Option<HarnessEntity>, HarnessError> {
        let existing = match self.get(entity_id)? {
            Some(e) => e,
            None => return Ok(None),
        };
        let now = now_iso();
        let new_content = content.unwrap_or(&existing.content);
        let new_meta = metadata.unwrap_or_else(|| existing.metadata.clone());
        let meta_json = serde_json::to_string(&new_meta).unwrap_or_else(|_| "{}".into());
        self.conn()?.execute(
            "UPDATE harness_entities SET content = ?1, metadata = ?2, updated_at = ?3 WHERE id = ?4",
            params![new_content, meta_json, now, entity_id],
        )?;
        self.get(entity_id)
    }

    /// Delete by id; returns true if a row was removed.
    pub fn delete(&self, entity_id: i64) -> Result<bool, HarnessError> {
        let removed = self.conn()?.execute(
            "DELETE FROM harness_entities WHERE id = ?1",
            params![entity_id],
        )?;
        Ok(removed > 0)
    }

    /// Record a refinement event (a JSON blob of summary + changes).
    pub fn log_refinement(
        &self,
        summary: &str,
        changes: &serde_json::Value,
        trajectory_turns: i64,
    ) -> Result<HarnessEntity, HarnessError> {
        let content = serde_json::json!({
            "summary": summary,
            "changes": changes,
            "trajectory_turns": trajectory_turns,
        });
        let ts = now_iso().replace(':', "-");
        self.create(
            EntityKind::Refinement,
            &format!("refine_{ts}"),
            &content.to_string(),
            None,
        )
    }

    /// Most recent refinement events.
    pub fn get_recent_refinements(&self, limit: i64) -> Result<Vec<HarnessEntity>, HarnessError> {
        self.list(Some(EntityKind::Refinement), None, limit, 0)
    }

    /// Case-insensitive substring search over name + content.
    pub fn search(&self, query: &str, limit: i64) -> Result<Vec<HarnessEntity>, HarnessError> {
        let n = self.scope.as_str();
        let like = format!("%{query}%");
        let mut st = self.conn()?.prepare(
            "SELECT * FROM harness_entities WHERE scope = ?1 AND (name LIKE ?2 OR content LIKE ?3)
             ORDER BY updated_at DESC LIMIT ?4",
        )?;
        let out = st.query_map(params![n, like.clone(), like, limit], row_to_entity)?;
        out.collect::<Result<Vec<_>, _>>()
            .map_err(|e| HarnessError::Db(e.to_string()))
    }

    /// Export every entity in scope, grouped by kind.
    pub fn export_all(&self) -> Result<BTreeMap<String, Vec<serde_json::Value>>, HarnessError> {
        let n = self.scope.as_str();
        let mut st = self
            .conn()?
            .prepare("SELECT * FROM harness_entities WHERE scope = ?1")?;
        let entities = st
            .query_map(params![n], |r| {
                let metadata_raw: String = r.get(5)?;
                Ok(serde_json::json!({
                    "id": r.get::<_, Option<i64>>(0)?,
                    "kind": r.get::<_, String>(1)?,
                    "scope": r.get::<_, String>(2)?,
                    "name": r.get::<_, String>(3)?,
                    "content": r.get::<_, String>(4)?,
                    "metadata": serde_json::from_str(&metadata_raw).unwrap_or(serde_json::Value::Null),
                    "created_at": r.get::<_, String>(6)?,
                    "updated_at": r.get::<_, String>(7)?,
                }))
            })?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| HarnessError::Db(e.to_string()))?;
        let mut by_kind: BTreeMap<String, Vec<serde_json::Value>> = Default::default();
        for v in entities {
            let kind = v["kind"].as_str().unwrap_or("unknown").to_string();
            by_kind.entry(kind).or_default().push(v);
        }
        Ok(by_kind)
    }

    /// Import entities (JSON objects) into this scope; returns count imported.
    pub fn import_entities(&self, entities: &[serde_json::Value]) -> Result<i64, HarnessError> {
        let mut count = 0i64;
        for ent in entities {
            let result = (|| -> Result<(), HarnessError> {
                let kind_s = ent["kind"]
                    .as_str()
                    .ok_or_else(|| HarnessError::Db("missing kind".into()))?;
                let kind = EntityKind::parse(kind_s)
                    .ok_or_else(|| HarnessError::Db(format!("bad kind {kind_s}")))?;
                let name = ent["name"].as_str().unwrap_or_default();
                let content = ent["content"].as_str().unwrap_or_default();
                let meta = ent.get("metadata").cloned();
                self.create(kind, name, content, meta)?;
                Ok(())
            })();
            if result.is_ok() {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Delete entities by kind (or all in scope); returns rows removed.
    pub fn clear(&self, kind: Option<EntityKind>) -> Result<i64, HarnessError> {
        let n = self.scope.as_str();
        let removed = match kind {
            Some(k) => self.conn()?.execute(
                "DELETE FROM harness_entities WHERE kind = ?1 AND scope = ?2",
                params![k.as_str(), n],
            )?,
            None => self
                .conn()?
                .execute("DELETE FROM harness_entities WHERE scope = ?1", params![n])?,
        };
        Ok(removed as i64)
    }

    /// Explicitly close the connection (idempotent).
    pub fn close(&mut self) {
        if let Some(conn) = self.conn.take() {
            let _ = conn.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_db() -> ContinualHarness {
        let dir = std::env::temp_dir();
        let p = dir.join(format!("harness_test_{}.db", crate::short_id()));
        ContinualHarness::open(Some(p), Scope::Local).unwrap()
    }

    #[test]
    fn crud_roundtrip() {
        let h = tmp_db();
        let e = h.create_memory("the earth is round").unwrap();
        assert!(e.id.is_some());
        let fetched = h.get(e.id.unwrap()).unwrap().unwrap();
        assert_eq!(fetched.content, "the earth is round");
        let updated = h
            .update(e.id.unwrap(), Some("now: the earth is a sphere"), None)
            .unwrap()
            .unwrap();
        assert_eq!(updated.content, "now: the earth is a sphere");
        assert!(h.delete(e.id.unwrap()).unwrap());
        assert!(h.get(e.id.unwrap()).unwrap().is_none());
    }

    #[test]
    fn search_and_list() {
        let h = tmp_db();
        h.create_skill("greet", "print('hi')", "say hello").unwrap();
        h.create_skill("farewell", "print('bye')", "say bye")
            .unwrap();
        let skills = h.list_skills(10).unwrap();
        assert_eq!(skills.len(), 2);
        let found = h.search("greet", 10).unwrap();
        assert!(found.iter().any(|e| e.name == "greet"));
    }

    #[test]
    fn refinement_events() {
        let h = tmp_db();
        let c = serde_json::json!([{"op": "create", "kind": "memory"}]);
        h.log_refinement("trimmed noise", &c, 5).unwrap();
        let recent = h.get_recent_refinements(10).unwrap();
        assert_eq!(recent.len(), 1);
        assert!(recent[0].content.contains("trimmed noise"));
    }
}
