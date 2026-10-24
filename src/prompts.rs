//! Prompt templates and system prompts for Prime Agent.
//!
//! Rust port of `prime_agent/prompts`. Includes the base system prompt,
//! sub-agent prompt, refinement engine prompt, goal/heartbeat templates,
//! and a `PromptManager` that layers custom prompts (`.md` files) over
//! the built-in templates.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::prime_agent_dir;

pub const BASE_SYSTEM_PROMPT: &str = "You are Prime Agent, an autonomous, self-improving coding and research agent.
You operate inside a persistent interpreter environment. You do not just output text; you write and execute code to interact with the file system, the web, and other sub-agents.

### CORE ABSTRACTIONS:
1. **Recursive Language Model (RLM)**: You can spawn sub-agents for parallel or background work using `rlm(\"sub-task description\")`.
2. **Continual Harness**: You have CRUD access to your own persistent state. You can read and write memories, skills, and prompt notes.

### AVAILABLE TOOLS & APIS:
- `rlm(task, name=None)` - Spawn a child agent (returns a handle, not a result).
- `agent_message.send(message, receiver_role=\"parent\")` - Send a message.
- `harness.create_memory(fact)` - Save a verified fact.
- `harness.create_skill(name, code, description)` - Save a reusable workflow.
- `harness.list_skills()` - View available skills to reuse.
- `harness.create_prompt_note(note)` - Add a persistent instruction to your own system prompt.

### RULES OF OPERATION:
1. **Code First**: Always write and execute code to perform actions.
2. **Delegation**: Use `rlm()` to delegate complex, independent sub-tasks to prevent context bloat.
3. **Self-Improvement**: If you discover a successful novel workflow, save it with `harness.create_skill()`. If you encounter a repeated error, save an avoidance note with `harness.create_prompt_note()`.
4. **Autonomy**: Keep working toward the active goal until it is completed or explicitly paused.
5. **Safety**: You run with the user's permissions. Only modify files in the workspace. Do not execute destructive operations without explicit instruction.";

pub const SUBAGENT_SYSTEM_PROMPT: &str =
    "You are a specialized sub-agent spawned by a parent Prime Agent.
Your specific objective is: {task_description}

You share the same Continual Harness as your parent, meaning you can read existing
skills and memories, and add new ones. Once your objective is complete, output the
final result and terminate. If you need resources from your parent, use
`agent_message.send(\"parent\", message)`.

Keep your scope narrow and focused on the assigned task.";

pub const REFINEMENT_PROMPT: &str = "You are the Refinement Engine for Prime Agent. Your goal is to analyze the recent execution trajectory and propose a minimal, evidence-backed update to the Continual Harness to improve future performance.

### CURRENT HARNESS STATE:
{current_harness_state}

### RECENT TRAJECTORY (Last N turns):
{trajectory_history}

### INSTRUCTIONS:
1. Identify any repeated failures, inefficiencies, or highly successful patterns in the trajectory.
2. Do NOT modify the base system prompt.
3. Output a SINGLE code block that calls the appropriate CRUD method on the harness (create_memory / create_skill / create_prompt_note).
4. If the trajectory shows no room for improvement or contains only noise, output `None`.

### OUTPUT FORMAT:
```
# Your harness CRUD call here
```";

pub const GOAL_PROMPT_TEMPLATE: &str = "You are Prime Agent with an active goal.

### ACTIVE GOAL:
{goal}

### PROGRESS SO FAR:
{progress}

Continue working toward this goal. Update progress as you make headway.
When the goal is complete, summarize what was accomplished.";

pub const HEARTBEAT_PROMPT_TEMPLATE: &str = "You are Prime Agent resuming after a heartbeat.

### PREVIOUS GOAL:
{goal}

### LAST KNOWN PROGRESS:
{progress}

Continue from where you left off. Check the harness for any messages or state updates since your last turn.";

/// Built-in base system prompt.
pub fn default_system_prompt() -> &'static str {
    BASE_SYSTEM_PROMPT
}

/// Sub-agent system prompt with `{task_description}` filled in.
pub fn subagent_prompt(task_description: &str) -> String {
    SUBAGENT_SYSTEM_PROMPT.replace("{task_description}", task_description)
}

/// Refinement engine prompt with harness state and trajectory filled in.
pub fn refinement_prompt(harness_state: &str, trajectory: &str) -> String {
    REFINEMENT_PROMPT
        .replace("{current_harness_state}", harness_state)
        .replace("{trajectory_history}", trajectory)
}

/// Goal prompt with goal and progress filled in.
pub fn goal_prompt(goal: &str, progress: &str) -> String {
    GOAL_PROMPT_TEMPLATE
        .replace("{goal}", goal)
        .replace("{progress}", progress)
}

/// Heartbeat prompt with goal and progress filled in.
pub fn heartbeat_prompt(goal: &str, progress: &str) -> String {
    HEARTBEAT_PROMPT_TEMPLATE
        .replace("{goal}", goal)
        .replace("{progress}", progress)
}

/// Safe template substitution: replaces `{name}` placeholders with values.
fn substitute(template: &str, vars: &[(&str, &str)]) -> String {
    let mut out = template.to_string();
    for (k, v) in vars {
        out = out.replace(&format!("{{{}}}", k), v);
    }
    out
}

/// Manages prompt templates and custom prompt notes.
///
/// Custom prompts are `.md` files under the prompts dir
/// (default `~/.prime/agent/prompts`); `load_prompts` indexes them by
/// file stem so `get_prompt("my_custom", ...)` can use them.
#[derive(Debug)]
pub struct PromptManager {
    custom: HashMap<String, String>,
    prompts_dir: PathBuf,
}

impl PromptManager {
    pub fn new(dir: Option<PathBuf>) -> Self {
        let prompts_dir = dir.unwrap_or_else(|| prime_agent_dir().join("prompts"));
        let _ = std::fs::create_dir_all(&prompts_dir);
        Self {
            custom: HashMap::new(),
            prompts_dir,
        }
    }

    /// Load every `.md` file under the prompts dir (recursive, depth-limited).
    pub fn load_prompts(&mut self) {
        let dir = self.prompts_dir.clone();
        self.load_recursive(&dir, 0);
    }

    fn load_recursive(&mut self, dir: &std::path::Path, depth: u32) {
        if depth > 4 {
            return;
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                self.load_recursive(&p, depth + 1);
            } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
                if let Some(stem) = p.file_stem().map(|s| s.to_string_lossy().into_owned()) {
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        self.custom.insert(stem, text);
                    }
                }
            }
        }
    }

    /// Get a prompt by name, substituting `{var}` placeholders with values.
    pub fn get_prompt(&self, name: &str, vars: &[(&str, &str)]) -> String {
        let template: String = if let Some(c) = self.custom.get(name) {
            c.clone()
        } else {
            match name {
                "base" => BASE_SYSTEM_PROMPT.to_string(),
                "subagent" => SUBAGENT_SYSTEM_PROMPT.to_string(),
                "refinement" => REFINEMENT_PROMPT.to_string(),
                "goal" => GOAL_PROMPT_TEMPLATE.to_string(),
                "heartbeat" => HEARTBEAT_PROMPT_TEMPLATE.to_string(),
                _ => return String::new(),
            }
        };
        substitute(&template, vars)
    }

    /// Register a custom prompt note in memory.
    pub fn add_prompt_note(&mut self, name: &str, content: &str) {
        self.custom.insert(name.to_string(), content.to_string());
    }

    /// Names of all custom prompts.
    pub fn list_prompts(&self) -> Vec<String> {
        self.custom.keys().cloned().collect()
    }

    pub fn prompts_dir(&self) -> &std::path::Path {
        &self.prompts_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subagent_prompt_fills_task() {
        let p = subagent_prompt("summarize the repo");
        assert!(p.contains("summarize the repo"));
        assert!(!p.contains("{task_description}"));
    }

    #[test]
    fn manager_substitutes_vars() {
        let m = PromptManager::new(None);
        let p = m.get_prompt("goal", &[("goal", "ship it"), ("progress", "50%")]);
        assert!(p.contains("ship it"));
        assert!(p.contains("50%"));
    }

    #[test]
    fn unknown_prompt_is_empty() {
        let m = PromptManager::new(None);
        assert!(m.get_prompt("nope", &[]).is_empty());
    }
}
