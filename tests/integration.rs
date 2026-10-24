//! Integration tests mirroring the Python test suite
//! (tests/test_tools.py, test_harness.py, test_rlm.py, test_daemon.py, test_prompts.py).

use prime_agent::harness::{ContinualHarness, EntityKind, Scope};
use prime_agent::rlm::{RlmRuntime, SubAgentHandle};
use prime_agent::tools::{A2AMessageBus, FileSystemTool, ShellTool};

fn tmp_harness() -> ContinualHarness {
    let p = std::env::temp_dir().join(format!("harness_it_{}.db", prime_agent::short_id()));
    ContinualHarness::open(Some(p), Scope::Local).unwrap()
}

// ---- tools ----

#[test]
fn shell_tool_roundtrip() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let shell = ShellTool::new(None, 30);
    let out = rt.block_on(shell.run("echo hello"));
    assert!(out["ok"].as_bool().unwrap());
    assert!(out["stdout"].as_str().unwrap().contains("hello"));
}

#[test]
fn fs_tool_write_read_list_search() {
    let ws = std::env::temp_dir().join(format!("prime_it_ws_{}", prime_agent::short_id()));
    std::fs::create_dir_all(&ws).unwrap();
    let fs = FileSystemTool::new(Some(&ws));
    let w = fs.write("src/app.py", "print('hi')");
    assert!(w["ok"].as_bool().unwrap());
    let r = fs.read("src/app.py", 10_000);
    assert!(r["content"].as_str().unwrap().contains("hi"));
    let d = fs.list_dir("src");
    assert!(d["entries"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["name"].as_str() == Some("app.py")));
    let s = fs.search("hi", "*.py");
    assert!(s["files"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f.as_str().map(|x| x.contains("app.py")).unwrap_or(false)));
    let _ = std::fs::remove_dir_all(ws);
}

#[test]
fn a2a_register_unregister() {
    let bus = A2AMessageBus::new();
    let _inbox_a1 = bus.register_agent("a1");
    let _inbox_a2 = bus.register_agent("a2");
    assert!(bus.send("a1", "a2", "ping", "text"));
    // a3 is not registered, so send fails
    assert!(!bus.send("a1", "a3", "ping", "text"));
    // Unregister a1 (the sender); sends from a1 now fail
    bus.unregister_agent("a1");
    assert!(!bus.send("a1", "a2", "ping", "text"));
}

// ---- harness ----

#[test]
fn harness_scopes_are_isolated() {
    let p = std::env::temp_dir().join(format!("harness_scope_{}.db", prime_agent::short_id()));
    let local = ContinualHarness::open(Some(p.clone()), Scope::Local).unwrap();
    local.create_memory("local fact").unwrap();
    // Same DB file, different scope: entities are scope-partitioned.
    let global = ContinualHarness::open(Some(p.clone()), Scope::Global).unwrap();
    assert_eq!(
        global
            .list(Some(EntityKind::Memory), None, 10, 0)
            .unwrap()
            .len(),
        0
    );
    let _ = std::fs::remove_file(p);
}

#[test]
fn harness_export_import_roundtrip() {
    let src = tmp_harness();
    src.create_skill("s1", "code", "desc").unwrap();
    src.create_prompt_note("note").unwrap();
    let exported = src.export_all().unwrap();
    let flat: Vec<serde_json::Value> = exported.values().flatten().cloned().collect();
    assert_eq!(flat.len(), 2);

    let dst = tmp_harness();
    let n = dst.import_entities(&flat).unwrap();
    assert_eq!(n, 2);
    assert_eq!(
        dst.list(Some(EntityKind::Skill), None, 10, 0)
            .unwrap()
            .len(),
        1
    );
}

// ---- rlm ----

#[test]
fn subagent_handle_shape() {
    let h: SubAgentHandle =
        RlmRuntime::with_harness(Some("root".into()), tmp_harness(), None, 3, 0)
            .list_subagents()
            .into_iter()
            .next()
            .unwrap_or(SubAgentHandle {
                rlm_child_id: "x".into(),
                name: "n".into(),
                session_dir: "d".into(),
                model: None,
                status: "spawned".into(),
                result: None,
                error: None,
                created_at: prime_agent::now_iso(),
            });
    let _ = h;
    // Just verify the type constructs / serializes.
    let json = serde_json::to_string(&h).unwrap();
    assert!(json.contains("rlm_child_id"));
}

// ---- daemon ----

#[test]
fn daemon_recovery_downgrades_running() {
    let dir = std::env::temp_dir().join(format!("prime_it_daemon_{}", prime_agent::short_id()));
    let sup = prime_agent::daemon::DaemonSupervisor::new(Some(dir.clone()));
    let rec = prime_agent::daemon::SessionRecord {
        session_id: "r1".into(),
        agent_id: "a".into(),
        name: "n".into(),
        state: prime_agent::daemon::SessionState::Running,
        pid: None,
        cwd: ".".into(),
        model: None,
        created_at: prime_agent::now_iso(),
        updated_at: prime_agent::now_iso(),
        metadata: serde_json::json!({}),
    };
    sup.register_session(rec);
    // Reload: persisted RUNNING must recover as IDLE.
    let sup2 = prime_agent::daemon::DaemonSupervisor::new(Some(dir));
    let s = sup2
        .list_sessions(None)
        .into_iter()
        .find(|x| x.session_id == "r1")
        .unwrap();
    assert_eq!(s.state, prime_agent::daemon::SessionState::Idle);
}
