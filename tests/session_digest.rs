//! What the reflector is shown decides what it can learn. These tests hold the
//! shape of a session digest still: the numbers, the moment budget, and the fact
//! that one repeated mistake cannot fill the whole of it.

use agent_brain::brain::session_digest;
use agent_brain::transcripts::EventRow;

fn row(seq: i64, kind: &str, text: &str, turn: i64, side: &str) -> EventRow {
    EventRow {
        seq,
        kind: kind.into(),
        text: text.into(),
        turn: Some(turn),
        side: Some(side.into()),
        ..Default::default()
    }
}

/// A campaign as the transcript actually looks: a hundred identical refusals,
/// hundreds of moves and plans, a handful of attacks, and a result.
fn campaign() -> Vec<EventRow> {
    let mut rows = vec![row(1, "convoy", "delivered 16000 tons", 1, "Axis")];
    let mut seq = 2;
    for turn in 1..=100 {
        rows.push(row(seq, "turnStart", &format!("week {turn}"), turn, "Axis"));
        seq += 1;
        // Two unit turns a week, each ordering a plan and a move.
        for unit in [7, 12] {
            rows.push(row(
                seq,
                "plan",
                &format!("unit {unit} goal 34,89 note 7th Armoured: Sidi Barrani, then hold"),
                turn,
                "Axis",
            ));
            seq += 1;
            rows.push(row(
                seq,
                "move",
                &format!("unit {unit} moved 6 hexes"),
                turn,
                "Axis",
            ));
            seq += 1;
        }
        if turn % 33 == 0 {
            rows.push(row(seq, "attack", "unit 7 attacked unit 12", turn, "Axis"));
            seq += 1;
        }
        // The mistake, repeated every week or two, with the long engine explanation.
        if turn % 2 == 0 {
            rows.push(row(
                seq,
                "refusal",
                "order refused for unit 12: Blocked: unit has no legal move this week: boxed in by units or terrain",
                turn,
                "Axis",
            ));
            seq += 1;
        }
    }
    rows.push(row(
        seq,
        "victory",
        "the game ends: Axis victory",
        100,
        "Axis",
    ));
    rows
}

#[test]
fn the_shape_counts_what_the_moments_collapse() {
    let digest = session_digest(&campaign(), 8000);
    assert!(
        digest
            .lines()
            .any(|line| line.starts_with("kinds:") && line.contains("refusal 50")),
        "digest:\n{digest}"
    );
    assert!(
        digest.contains("×50"),
        "the repeated refusal is collapsed with a count: \n{digest}"
    );
}

#[test]
fn one_repeated_mistake_does_not_fill_the_budget() {
    let digest = session_digest(&campaign(), 8000);
    let repeated: Vec<_> = digest
        .lines()
        .filter(|line| line.contains("no legal move"))
        .collect();
    assert_eq!(
        repeated.len(),
        1,
        "the same refusal appeared {} times",
        repeated.len()
    );
    assert!(
        repeated[0].contains("×50"),
        "and it says how often it happened"
    );
}

#[test]
fn the_end_of_the_game_survives_the_start_of_it() {
    let digest = session_digest(&campaign(), 8000);
    assert!(
        digest.contains("attack"),
        "the attacks are what the reflector has to explain"
    );
    assert!(
        digest.contains("victory"),
        "and the outcome must never be budgeted out"
    );
}

#[test]
fn a_long_plain_session_reaches_its_last_event() {
    fn word(mut n: usize) -> String {
        let mut out = String::new();
        loop {
            out.push((b'a' + (n % 26) as u8) as char);
            n /= 26;
            if n == 0 {
                break;
            }
        }
        out
    }
    let rows: Vec<EventRow> = (0..1200)
        .map(|seq| {
            row(
                seq,
                "tool",
                &format!("command output result for {}", word(seq as usize)),
                seq / 4,
                "agent",
            )
        })
        .collect();
    let digest = session_digest(&rows, 8000);
    assert!(
        digest.contains("#1199 "),
        "the last event must survive sampling: \n{digest}"
    );
    assert!(
        digest.chars().count() <= 8000,
        "digest length {} exceeds budget",
        digest.chars().count()
    );
}

#[test]
fn a_short_session_is_shown_whole() {
    let rows = vec![
        row(1, "turnStart", "week 1", 1, "Axis"),
        row(2, "move", "unit 3 moved 2 hexes", 1, "Axis"),
        row(3, "victory", "Allied victory", 1, "Axis"),
    ];
    let digest = session_digest(&rows, 8000);
    let moments: Vec<_> = digest
        .split("moments:\n")
        .nth(1)
        .unwrap()
        .trim()
        .lines()
        .collect();
    assert_eq!(
        moments.len(),
        3,
        "every row of a small session is worth showing"
    );
    // Lessons first, then the body of play: the outcome is what the reflector is
    // asked to explain, so it is never the line that gets budgeted out.
    assert!(moments[0].contains("victory"));
}

#[test]
fn a_huge_session_still_answers_within_its_budget() {
    let rows = campaign();
    let digest = session_digest(&rows, 2000);
    assert!(
        digest.len() <= 2000 + 400,
        "digest was {} characters",
        digest.len()
    );
}

#[test]
fn reflections_are_excluded_and_conversation_survives_long_tool_output() {
    fn word(mut n: usize) -> String {
        let mut out = String::new();
        loop {
            out.push((b'a' + (n % 26) as u8) as char);
            n /= 26;
            if n == 0 {
                break;
            }
        }
        out
    }
    let mut rows = vec![EventRow {
        seq: 1,
        kind: "reflection".into(),
        text: "reflected: old summary that must not feed back".into(),
        turn: Some(1),
        ..Default::default()
    }];
    let mut seq = 2;
    for turn in 1..=15 {
        let tag = word(turn as usize);
        rows.push(row(
            seq,
            "user",
            &format!("user prompt {tag}: refactor the digest and keep citations"),
            turn,
            "user",
        ));
        seq += 1;
        for tool in 0..8 {
            rows.push(row(
                seq,
                "tool",
                &format!(
                    "read (ok) {}: {}",
                    word((turn * 8 + tool) as usize),
                    "x".repeat(4000)
                ),
                turn,
                "tool",
            ));
            seq += 1;
        }
        rows.push(row(
            seq,
            "assistant",
            &format!("assistant reply {tag}: edited src/brain/digest.rs"),
            turn,
            "assistant",
        ));
        seq += 1;
    }
    let digest = session_digest(&rows, 8000);
    assert!(!digest.contains("old summary that must not feed back"));
    assert!(
        !digest
            .lines()
            .any(|line| line.starts_with("kinds: reflection"))
    );
    assert!(digest.contains("user prompt b:"), "digest:\n{digest}");
    assert!(digest.contains("user prompt p:"), "digest:\n{digest}");
    assert!(digest.contains("assistant reply b:"), "digest:\n{digest}");
    assert!(digest.contains("assistant reply p:"), "digest:\n{digest}");
    assert!(
        digest.chars().count() <= 8000,
        "digest len {}",
        digest.chars().count()
    );
    // Tool rows are clipped, so one 4 KB dump cannot crowd out the conversation.
    let tool_lines: Vec<_> = digest
        .lines()
        .filter(|line| line.contains("[tool "))
        .collect();
    assert!(!tool_lines.is_empty());
    for line in tool_lines {
        assert!(line.chars().count() <= 400, "tool line too long: {line}");
    }
}

#[test]
fn long_turns_are_cut_before_any_turn_is_left_out() {
    let mut rows = Vec::new();
    for seq in 0..40 {
        let kind = if seq % 2 == 0 { "user" } else { "assistant" };
        let tag = (b'a' + (seq / 2) as u8) as char;
        let text = format!("turn {tag} {kind} {}", "detail ".repeat(300));
        rows.push(row(seq, kind, &text, seq / 2, "main"));
        rows.push(row(100 + seq, "tool", &format!("ran {tag} {kind}"), 0, ""));
    }
    let digest = session_digest(&rows, 12_000);
    for seq in 0..40 {
        assert!(digest.contains(&format!("#{seq} [")), "#{seq}:\n{digest}");
    }
    assert!(digest.contains("ran t assistant"), "tools keep a share");
    let size = digest.chars().count();
    assert!((9_000..=12_000).contains(&size), "digest length {size}");
}
