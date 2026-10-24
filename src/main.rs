//! CLI entry point for Prime Agent Rust.
//!
//! Commands:
//! - `prime-agent [PROMPT]` : start an interactive or one-shot session
//! - `prime-agent agents`   : list sessions
//! - `prime-agent status`   : show daemon status
//! - `prime-agent shutdown` : stop all sessions

use std::io::{BufRead, Write};

use prime_agent::daemon::{DaemonSupervisor, SessionManager, SessionRecord, SessionState};
use prime_agent::harness::ContinualHarness;
use prime_agent::rlm::RlmRuntime;
use prime_agent::{refine_trajectory, AgentSession, AgentSessionConfig, DEFAULT_MODEL, VERSION};

struct CliArgs {
    prompt: Option<String>,
    model: Option<String>,
    session: Option<String>,
    no_session: bool,
    verbose: bool,
}

fn usage() -> &'static str {
    "prime-agent - A self-improving RLM agent (Rust)\n\
     \n\
     Usage:\n\
     \x20 prime-agent [PROMPT] [--model M] [--session ID] [--no-session] [--verbose]\n\
     \x20 prime-agent agents [--all]\n\
     \x20 prime-agent status\n\
     \x20 prime-agent shutdown [--force]\n\
     \n\
     Subcommands:\n\
     \x20 agents      List running, idle, and saved sessions\n\
     \x20 status      Show daemon and session status\n\
     \x20 shutdown    Stop all agents and background services\n"
}

fn parse_args(args: &[String]) -> (Option<String>, CliArgs) {
    let mut sub: Option<String> = None;
    let mut a = CliArgs {
        prompt: None,
        model: None,
        session: None,
        no_session: false,
        verbose: false,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "agents" | "status" | "shutdown" => sub = Some(arg.to_string()),
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "--all" | "-a" => {}
            "--force" | "-f" => {}
            "--no-session" => a.no_session = true,
            "--verbose" | "-v" => a.verbose = true,
            "--model" | "-m" => a.model = it.next().cloned(),
            "--session" | "-s" => a.session = it.next().cloned(),
            s if s.starts_with('-') => {}
            s => {
                if sub.is_none() {
                    a.prompt = Some(s.to_string());
                }
            }
        }
    }
    (sub, a)
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (sub, a) = parse_args(&args);

    match sub.as_deref() {
        Some("agents") => cmd_agents(args.iter().any(|x| x == "--all" || x == "-a")),
        Some("status") => cmd_status(),
        Some("shutdown") => {
            let force = args.iter().any(|x| x == "--force" || x == "-f");
            cmd_shutdown(force);
        }
        _ => cmd_main(&a).await,
    }
}

async fn cmd_main(a: &CliArgs) {
    println!("{}", header());

    let mgr = SessionManager::new();

    // --session: resume the session with this id, otherwise create a new one.
    let record: SessionRecord = if let Some(sess_id) = &a.session {
        // Look up a previously persisted session record.
        let found = mgr
            .list_sessions(None)
            .into_iter()
            .find(|s| s.session_id == *sess_id);
        match found {
            Some(rec) => {
                if a.verbose {
                    println!("[resume] reattaching to persisted session {sess_id}");
                }
                rec
            }
            None => {
                // Unknown session id: create a fresh record pinned to that id.
                if a.verbose {
                    println!("[resume] no record for {sess_id}; creating a new session");
                }
                mgr.create_session_with_id(sess_id, "default", None, a.model.clone(), None)
                    .unwrap_or_else(|e| {
                        eprintln!("[error] {e}");
                        std::process::exit(1);
                    })
            }
        }
    } else if a.no_session {
        SessionRecord {
            session_id: format!("ephemeral-{}", prime_agent::short_id()),
            agent_id: prime_agent::short_id(),
            name: "ephemeral".into(),
            state: SessionState::Idle,
            pid: Some(std::process::id() as i32),
            cwd: std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| ".".into()),
            model: a.model.clone(),
            created_at: prime_agent::now_iso(),
            updated_at: prime_agent::now_iso(),
            metadata: serde_json::json!({ "mode": "interactive", "ephemeral": true }),
        }
    } else {
        mgr.create_session("default", None, a.model.clone(), None)
    };

    println!(
        "Session: {}\nModel: {}\nType /help for commands, /quit to exit.\n",
        record.session_id,
        a.model.as_deref().unwrap_or(DEFAULT_MODEL)
    );

    let harness = ContinualHarness::local().expect("harness open");
    let runtime = RlmRuntime::with_harness(Some(record.session_id.clone()), harness, None, 3, 0);
    let config = AgentSessionConfig {
        agent_id: record.session_id.clone(),
        system_prompt: None,
        max_turns: 50,
        max_tokens: 80_000,
        model: a.model.clone(),
        cwd: None,
        session_dir: None,
    };
    let session = AgentSession::new(runtime, config);

    // If this is a resume, rehydrate the context window from the transcript.
    let replayed = session.rehydrate_from_transcript();
    if replayed > 0 {
        println!("[resume] replayed {replayed} stored turn(s) into context");
    }

    if let Some(prompt) = &a.prompt {
        if a.verbose {
            println!("[verbose] enqueuing prompt: {prompt}");
        }
        match session.run(Some(prompt)).await {
            Ok(result) => println!("\nResult:\n{result}"),
            Err(e) => println!("[ERROR] {e}"),
        }
        return;
    }

    // Interactive loop: read a line, process it (drain semantics), repeat.
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("> ");
        let _ = std::io::stdout().flush();
        let line = match lines.next() {
            Some(Ok(l)) => l,
            _ => break,
        };
        let trimmed = line.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if matches!(lower.as_str(), "/quit" | "exit" | "quit") {
            session.stop();
            break;
        }
        if trimmed.starts_with('/') {
            handle_command(&trimmed, &session, a.verbose).await;
            if lower == "/quit" {
                break;
            }
            continue;
        }
        if a.verbose {
            println!("[verbose] enqueuing: {trimmed}");
        }
        if let Err(e) = session.enqueue_prompt(&trimmed) {
            println!("[ERROR] {e}");
            break;
        }
        match session.run(Some(&trimmed)).await {
            Ok(result) => {
                if !result.is_empty() {
                    println!("{result}");
                }
            }
            Err(e) => println!("[ERROR] {e}"),
        }
    }
}

async fn handle_command(command: &str, session: &AgentSession, verbose: bool) {
    let lowered = command.to_lowercase();
    let cmd = lowered
        .trim_start_matches('/')
        .split_whitespace()
        .next()
        .unwrap_or("");
    match cmd {
        "help" => println!(
            "Commands:\n\
             \x20 /help      - Show this help\n\
             \x20 /goal <t>  - Set active goal (injected into every turn)\n\
             \x20 /goal      - Show active goal\n\
             \x20 /progress <text> - Record progress toward the goal\n\
             \x20 /refine    - Analyze trajectory, store avoidance notes\n\
             \x20 /resume    - Send a heartbeat and continue from last progress\n\
             \x20 /agents    - List spawned sub-agents\n\
             \x20 /quit      - Exit Prime Agent"
        ),
        "quit" => {
            session.stop();
            println!("Stopping session.");
        }
        "goal" => {
            let rest = command
                .split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ");
            if rest.is_empty() {
                let goal = session
                    .current_goal()
                    .unwrap_or_else(|| "(none)".to_string());
                let progress = session.current_progress();
                println!("Current goal: {goal}");
                if !progress.is_empty() {
                    println!("Progress: {progress}");
                }
            } else {
                session.set_goal(&rest);
                println!("Goal set (will be injected into every turn): {rest}");
            }
        }
        "progress" => {
            let rest = command
                .split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .join(" ");
            if rest.is_empty() {
                println!("Progress: {}", session.current_progress());
            } else {
                session.set_progress(&rest);
                println!("Progress recorded: {rest}");
            }
        }
        "refine" => {
            let turns = session.turns();
            let harness = session.harness();
            let guard = harness.lock().unwrap();
            let report = match refine_trajectory(&guard, &turns) {
                Ok(r) => r,
                Err(e) => {
                    println!("[ERROR] refinement failed: {e}");
                    return;
                }
            };
            if verbose {
                println!("[verbose] refinement turn_count = {}", session.turn_count());
            }
            println!(
                "Refinement: {} ({} event(s) logged in total)",
                report.summary,
                guard
                    .get_recent_refinements(100)
                    .map(|v| v.len())
                    .unwrap_or(0)
            );
            for c in &report.changes {
                println!("  [{op}] {name}", op = c.op, name = c.target);
            }
        }
        "resume" => {
            session.resume_heartbeat();
            println!("Heartbeat queued; running next turn...");
            match session.run(None).await {
                Ok(result) => {
                    if !result.is_empty() {
                        println!("{result}");
                    }
                }
                Err(e) => println!("[ERROR] {e}"),
            }
        }
        "agents" => {
            let children = session.runtime().list_subagents();
            if verbose {
                println!("[verbose] {} sub-agent handle(s)", children.len());
            }
            if children.is_empty() {
                println!("  No spawned sub-agents.");
            } else {
                for c in children {
                    println!(
                        "  {} ({}) - {} result={:?} error={:?}",
                        c.name, c.rlm_child_id, c.status, c.result, c.error
                    );
                }
            }
        }
        _ => println!("Unknown command: /{cmd}"),
    }
}

fn cmd_agents(all: bool) {
    let mgr = SessionManager::new();
    let mut sessions = mgr.list_sessions(None);
    if !all {
        sessions.retain(|s| s.is_active());
    }
    if sessions.is_empty() {
        println!("No sessions found.");
        return;
    }
    println!("Sessions:");
    for s in sessions {
        let marker = if s.state == SessionState::Running {
            "+"
        } else {
            " "
        };
        println!(
            "  [{marker}] {:<8} {} - {} (model: {})",
            s.state.as_str(),
            s.session_id,
            s.name,
            s.model.as_deref().unwrap_or("default")
        );
    }
}

fn cmd_status() {
    let sup = DaemonSupervisor::new(None);
    let sessions = sup.list_sessions(None);
    let active = sessions.iter().filter(|s| s.is_active()).count();
    println!("Prime Agent Status");
    println!("Active sessions: {active}");
    println!("Total tracked: {}", sessions.len());
    println!("State dir: {}", sup.state_dir().display());
}

fn cmd_shutdown(force: bool) {
    let mgr = SessionManager::new();
    mgr.shutdown(force);
    println!("Shutdown complete.");
}

fn header() -> String {
    format!("=== Prime Agent Rust v{VERSION} ===\nSelf-Improving RLM Agent\n")
}
