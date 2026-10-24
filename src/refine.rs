//! Refinement engine: the deterministic self-improvement loop.
//!
//! The Python original exposed a refinement *prompt* but its CLI `/refine`
//! command only counted stored events. This Rust port closes the loop:
//!
//! 1. Scan the recent trajectory for repeated failures (`[ERROR] ...` turns).
//! 2. For every repeated failure signature, write a deduplicated **prompt
//!    note** into the harness, so the next session's base system prompt
//!    warns about it (injected by `RlmRuntime::get_base_system_prompt`).
//! 3. Log a `refinement` event describing the changes, keeping the loop
//!    auditable.
//!
//! The engine is deterministic and LLM-free: it runs even without an API key.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::agent::TurnResult;
use crate::harness::{ContinualHarness, EntityKind, HarnessError};

/// A single harness modification produced by a refinement run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefinementChange {
    /// `"create_prompt_note"` when a new note was written,
    /// `"skip_duplicate"` when an equivalent note already existed.
    pub op: String,
    /// Harness entity kind the change targets.
    pub kind: String,
    /// The note name used for deduplication.
    pub target: String,
    /// Human-readable detail.
    pub detail: String,
}

/// The outcome of one refinement run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefinementReport {
    /// True when at least one new prompt note was created.
    pub refined: bool,
    pub summary: String,
    pub changes: Vec<RefinementChange>,
    /// True when a `refinement` event was logged to the harness.
    pub event_logged: bool,
}

/// Minimum occurrences before a failure signature counts as "repeated".
pub const MIN_REPEATS: usize = 2;

/// Normalise a failure turn's content into a stable signature.
///
/// `"[ERROR] Turn 3 failed: No such file"` becomes `"No such file"`, so the
/// same underlying failure across different turns collapses to one bucket.
fn failure_signature(content: &str) -> Option<String> {
    let c = content.trim();
    let rest = c.strip_prefix("[ERROR]")?;
    // Drop the volatile "Turn N failed:" prefix when present.
    let body = match rest.find(" failed: ") {
        Some(i) => &rest[i + " failed: ".len()..],
        None => rest.trim_start(),
    };
    let sig: String = body.chars().take(80).collect();
    if sig.is_empty() {
        None
    } else {
        Some(sig)
    }
}

/// Count repeated failure signatures across the trajectory.
fn repeated_failures(turns: &[TurnResult]) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in turns {
        if matches!(t.role.as_str(), "system" | "assistant" | "user") {
            if let Some(sig) = failure_signature(&t.content) {
                *counts.entry(sig).or_insert(0) += 1;
            }
        }
    }
    let mut out: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(_, n)| *n >= MIN_REPEATS)
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

/// Run the refinement loop over `turns`, writing results into `harness`.
///
/// Returns the report; a `refinement` event is always logged so every run is
/// auditable, even when nothing new was found.
pub fn refine_trajectory(
    harness: &ContinualHarness,
    turns: &[TurnResult],
) -> Result<RefinementReport, HarnessError> {
    let repeated = repeated_failures(turns);
    let repeated_count = repeated.len();
    let mut changes: Vec<RefinementChange> = Vec::new();

    for (sig, count) in repeated {
        let note_name = format!("avoid: {sig}");
        if harness
            .get_by_name(EntityKind::Prompt, &note_name)?
            .is_some()
        {
            changes.push(RefinementChange {
                op: "skip_duplicate".into(),
                kind: EntityKind::Prompt.as_str().to_string(),
                target: note_name,
                detail: format!("note already recorded (failure seen {count}x)"),
            });
            continue;
        }
        let note_content = format!(
            "A previous run failed {count} times with: '{sig}'. \
             Before acting, check why this failed last time and choose an alternative approach."
        );
        harness.create(EntityKind::Prompt, &note_name, &note_content, None)?;
        changes.push(RefinementChange {
            op: "create_prompt_note".into(),
            kind: EntityKind::Prompt.as_str().to_string(),
            target: note_name,
            detail: format!("recorded failure signature seen {count}x"),
        });
    }

    let refined = changes.iter().any(|c| c.op == "create_prompt_note");
    let summary = if refined {
        format!(
            "Refinement recorded {} new prompt note(s) from {} repeated failure signature(s).",
            changes
                .iter()
                .filter(|c| c.op == "create_prompt_note")
                .count(),
            repeated_count
        )
    } else if repeated_count == 0 {
        "No repeated failures in the trajectory; no harness changes made.".into()
    } else {
        "Repeated failures already covered by existing notes; no new changes.".into()
    };

    harness.log_refinement(
        &summary,
        &serde_json::json!({ "changes": changes }),
        turns.len() as i64,
    )?;

    Ok(RefinementReport {
        refined,
        summary,
        changes,
        event_logged: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{HarnessEntity, Scope};
    use crate::rlm::RlmRuntime;

    fn make_turn(role: &str, content: &str) -> TurnResult {
        TurnResult {
            role: role.into(),
            content: content.into(),
            turn_number: 0,
            tool_calls: Vec::new(),
            metadata: serde_json::json!({}),
            timestamp: crate::now_iso(),
        }
    }

    fn tmp_harness() -> ContinualHarness {
        let p = std::env::temp_dir().join(format!("harness_refine_{}.db", crate::short_id()));
        ContinualHarness::open(Some(p), Scope::Local).unwrap()
    }

    #[test]
    fn repeated_failure_creates_note_once() {
        let h = tmp_harness();
        let turns = vec![
            make_turn(
                "assistant",
                "[ERROR] Turn 1 failed: No such file or directory",
            ),
            make_turn(
                "assistant",
                "[ERROR] Turn 2 failed: No such file or directory",
            ),
            make_turn("user", "hello"),
        ];
        let r1 = refine_trajectory(&h, &turns).unwrap();
        assert!(r1.refined, "first run must create a note");
        assert_eq!(r1.changes.len(), 1);
        assert_eq!(r1.changes[0].op, "create_prompt_note");

        // Second run over the same trajectory must dedupe.
        let r2 = refine_trajectory(&h, &turns).unwrap();
        assert!(!r2.refined, "second run must not duplicate the note");
        assert_eq!(r2.changes[0].op, "skip_duplicate");

        // And both runs logged an event.
        assert_eq!(h.get_recent_refinements(10).unwrap().len(), 2);
    }

    #[test]
    fn clean_trajectory_makes_no_changes() {
        let h = tmp_harness();
        let turns = vec![make_turn("assistant", "all good"), make_turn("user", "hi")];
        let r = refine_trajectory(&h, &turns).unwrap();
        assert!(!r.refined);
        assert!(r.changes.is_empty());
        assert!(r.summary.contains("No repeated failures"));
        assert!(r.event_logged);
    }

    #[test]
    fn single_failure_is_not_repeated() {
        let h = tmp_harness();
        let turns = vec![make_turn("assistant", "[ERROR] Turn 1 failed: boom")];
        let r = refine_trajectory(&h, &turns).unwrap();
        assert!(!r.refined);
    }

    /// The closed loop: a note written by refinement must surface in the
    /// next session's base system prompt.
    #[test]
    fn note_surfaces_in_next_base_prompt() {
        let h = tmp_harness();
        let turns = vec![
            make_turn("assistant", "[ERROR] Turn 1 failed: port 8080 in use"),
            make_turn("assistant", "[ERROR] Turn 2 failed: port 8080 in use"),
        ];
        refine_trajectory(&h, &turns).unwrap();

        let rt = RlmRuntime::with_harness(Some("loop".into()), h, None, 3, 0);
        let prompt = rt.get_base_system_prompt();
        assert!(
            prompt.contains("port 8080 in use"),
            "refined note must be injected: {prompt}"
        );
        let _ = prompt;
    }

    #[test]
    fn notes_are_harness_entities() {
        let h = tmp_harness();
        let turns = vec![
            make_turn("assistant", "[ERROR] failed: x"),
            make_turn("assistant", "[ERROR] failed: x"),
        ];
        refine_trajectory(&h, &turns).unwrap();
        let notes: Vec<HarnessEntity> = h.list(Some(EntityKind::Prompt), None, 10, 0).unwrap();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].name.starts_with("avoid: "));
    }
}
