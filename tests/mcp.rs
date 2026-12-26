//! The MCP server is the way most agents will meet agent-brain, so it is tested
//! the way they meet it: a child process, newline-delimited JSON-RPC over stdio,
//! and nothing but protocol on stdout.

mod common;
use common::TempDir;

use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

fn run(root: &std::path::Path, messages: &[Value]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_agent-brain-mcp"))
        .env("AGENT_BRAIN_ROOT", root)
        // Keep a real ~/.config/agent-brain/env on a dev machine out of the test.
        .env("HOME", root)
        .env("USERPROFILE", root)
        // Nothing is listening here, so the server opens the store itself instead
        // of deferring to a daemon that happens to be running on the dev machine.
        .env("AGENT_BRAIN_URL", "http://127.0.0.1:9")
        .env_remove("AGENT_BRAIN_EMBED")
        .env_remove("AGENT_BRAIN_LLM_URL")
        .env_remove("AGENT_BRAIN_LLM_MODEL")
        .env_remove("AGENT_BRAIN_SESSION")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for message in messages {
            writeln!(stdin, "{}", message).unwrap();
        }
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect()
}

fn call(id: u64, name: &str, args: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args },
    })
}

#[test]
fn an_mcp_client_can_initialise_list_tools_and_keep_a_note() {
    let dir = TempDir::new("tools");
    let lines = run(
        dir.path(),
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" },
            }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            call(
                3,
                "agent_brain_note",
                json!({
                    "session": "mcp-1",
                    "text": "Fuel evaporates at nine percent a week; carry a ten percent margin.",
                    "entities": ["unit/5th-light"],
                    "slot": "fuel-evaporation-rate",
                }),
            ),
            call(
                4,
                "agent_brain_recall",
                json!({
                    "query": "how much petrol will the desert steal",
                    "entities": ["unit/5th-light"],
                }),
            ),
            call(5, "agent_brain_stats", json!({})),
        ],
    );
    let by_id: std::collections::HashMap<u64, &Value> = lines
        .iter()
        .filter_map(|message| {
            message
                .get("id")
                .and_then(Value::as_u64)
                .map(|id| (id, message))
        })
        .collect();

    let init = by_id.get(&1).unwrap();
    assert_eq!(
        init["result"]["serverInfo"]["name"].as_str(),
        Some("agent-brain")
    );
    assert!(init["result"]["capabilities"]["tools"].is_object());

    let list = by_id.get(&2).unwrap();
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for name in [
        "agent_brain_recall",
        "agent_brain_note",
        "agent_brain_reflect",
        "agent_brain_search",
        "agent_brain_stats",
        "agent_brain_read",
        "agent_brain_retire",
        "agent_brain_standing",
    ] {
        assert!(names.contains(&name), "missing tool {name}");
    }

    let noted = by_id.get(&3).unwrap();
    assert!(
        noted["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("fact/")
    );

    let recalled = by_id.get(&4).unwrap();
    let text = recalled["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("[MEMORY]"),
        "recall should return a briefing: {text}"
    );
    assert!(
        text.to_lowercase().contains("evaporat"),
        "recall should include the note: {text}"
    );

    let stats = by_id.get(&5).unwrap();
    let parsed: Value =
        serde_json::from_str(stats["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed["facts"].as_u64(), Some(1));
}

#[test]
fn an_unknown_tool_is_an_error_not_a_silent_success() {
    let dir = TempDir::new("unknown");
    let lines = run(dir.path(), &[call(1, "agent_brain_nonsense", json!({}))]);
    let message = &lines[0];
    assert!(message.get("error").is_some(), "expected a JSON-RPC error");
    assert_eq!(message["error"]["code"].as_i64(), Some(-32603));
}

fn text_of(lines: &[Value], id: u64) -> &str {
    let message = lines
        .iter()
        .find(|message| message["id"].as_u64() == Some(id))
        .unwrap();
    message["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("call {id} failed: {message}"))
}

fn parsed(lines: &[Value], id: u64) -> Value {
    serde_json::from_str(text_of(lines, id)).unwrap()
}

fn note(id: u64, args: Value) -> Value {
    call(id, "agent_brain_note", args)
}

#[test]
fn a_citation_can_be_read_back_as_a_window() {
    let dir = TempDir::new("read");
    let lines = run(
        dir.path(),
        &[
            note(1, json!({ "session": "r-1", "text": "first claim" })),
            note(2, json!({ "session": "r-1", "text": "second claim" })),
        ],
    );
    let id = parsed(&lines, 2)["id"].as_str().unwrap().to_string();
    let seq: u64 = id.rsplit('/').next().unwrap().parse().unwrap();

    let lines = run(
        dir.path(),
        &[
            call(
                3,
                "agent_brain_read",
                json!({ "session": format!("(r-1#{seq})") }),
            ),
            call(
                4,
                "agent_brain_read",
                json!({ "session": "r-1", "seq": seq, "window": 0 }),
            ),
            call(
                5,
                "agent_brain_read",
                json!({ "session": "r-1", "from": 0, "to": seq }),
            ),
            call(6, "agent_brain_read", json!({ "session": "r-1" })),
        ],
    );
    assert!(text_of(&lines, 3).contains("first claim"));
    assert!(text_of(&lines, 3).contains("second claim"));
    assert!(!text_of(&lines, 4).contains("first claim"));
    assert!(text_of(&lines, 4).contains("second claim"));
    assert!(text_of(&lines, 5).contains("first claim"));
    assert!(
        lines
            .iter()
            .any(|m| m["id"] == 6 && m.get("error").is_some())
    );
}

#[test]
fn a_false_claim_is_retired_by_its_citation() {
    let dir = TempDir::new("retire");
    let lines = run(
        dir.path(),
        &[note(
            1,
            json!({ "session": "x-1", "text": "The demo store is built by scripts/build-demo-store.sh", "entities": ["tool/demo"] }),
        )],
    );
    let id = parsed(&lines, 1)["id"].as_str().unwrap().to_string();
    let seq = id.rsplit('/').next().unwrap();

    let lines = run(
        dir.path(),
        &[
            call(
                2,
                "agent_brain_retire",
                json!({ "id": format!("x-1#{seq}"), "reason": "no such script" }),
            ),
            call(
                3,
                "agent_brain_recall",
                json!({ "query": "demo store", "entities": ["tool/demo"] }),
            ),
        ],
    );
    assert_eq!(parsed(&lines, 2)["id"].as_str(), Some(id.as_str()));
    assert!(!text_of(&lines, 3).contains("build-demo-store"));
}

#[test]
fn procedures_and_doctrines_can_be_noted_and_stand() {
    let dir = TempDir::new("standing");
    let project = dir.path().to_string_lossy().to_string();
    let lines = run(
        dir.path(),
        &[
            note(
                1,
                json!({
                    "session": "s-1",
                    "project": project,
                    "kind": "procedure",
                    "text": "Release the service",
                    "steps": ["just check", "just release"],
                    "caveats": ["never on a Friday"],
                    "standing": true,
                }),
            ),
            note(
                2,
                json!({ "session": "s-1", "project": project, "kind": "doctrine", "text": "Prefer boring tools" }),
            ),
            call(3, "agent_brain_standing", json!({ "project": project })),
            note(
                4,
                json!({ "session": "s-1", "kind": "procedure", "text": "No steps" }),
            ),
            note(
                5,
                json!({ "session": "s-1", "kind": "doctrine", "text": "Slotted", "slot": "x" }),
            ),
            call(6, "agent_brain_stats", json!({})),
        ],
    );
    assert!(
        parsed(&lines, 1)["id"]
            .as_str()
            .unwrap()
            .starts_with("proc/")
    );
    let doctrine = parsed(&lines, 2)["id"].as_str().unwrap().to_string();
    assert!(doctrine.starts_with("doc/"));

    let rules = parsed(&lines, 3);
    assert_eq!(rules["rules"].as_array().unwrap().len(), 1);
    assert_eq!(rules["rules"][0]["kind"].as_str(), Some("procedure"));
    let block = rules["block"].as_str().unwrap();
    assert!(block.contains("just release") && block.contains("never on a Friday"));

    for id in [4, 5] {
        assert!(
            lines
                .iter()
                .any(|m| m["id"] == id && m.get("error").is_some())
        );
    }
    let stats = parsed(&lines, 6);
    assert_eq!(stats["facts"].as_u64(), Some(0));
    assert_eq!(stats["procedures"].as_u64(), Some(1));

    let lines = run(
        dir.path(),
        &[
            call(
                7,
                "agent_brain_standing",
                json!({ "action": "add", "id": doctrine }),
            ),
            call(
                8,
                "agent_brain_standing",
                json!({ "action": "remove", "id": doctrine }),
            ),
        ],
    );
    assert_eq!(parsed(&lines, 7)["rules"].as_array().unwrap().len(), 2);
    assert_eq!(parsed(&lines, 8)["rules"].as_array().unwrap().len(), 1);
}
