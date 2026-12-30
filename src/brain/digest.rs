use super::*;

/// Tool outputs are the bulk of a long session. A digest line keeps what the
/// tool did, not the whole dump, so conversation turns still fit the budget.
const MAX_TOOL_GIST_CHARS: usize = 300;
const MAX_GIST_CHARS: usize = 600;
/// User prompts and assistant replies may be long, but not a whole transcript.
const MAX_TURN_CHARS: usize = 2000;
/// Turns are cut to fit the budget before any is left out, but not below this.
const MIN_TURN_CHARS: usize = 160;
/// The digest budget when the caller names none.
pub(super) const DIGEST_CHARS: usize = 24_000;

/// What the reflector is shown of a session: the shape of it, then one
/// representative moment per gist. Repetitive tool output and bookkeeping
/// collapse into counts so the budget reaches the end of the session too.
pub fn session_digest(rows: &[EventRow], max_chars: usize) -> String {
    let rows: Vec<&EventRow> = rows
        .iter()
        .filter(|row| !row.kind.eq_ignore_ascii_case("reflection"))
        .collect();
    let mut counts: Vec<(String, usize)> = Vec::new();
    let mut counts_index: HashMap<String, usize> = HashMap::new();
    for row in &rows {
        if let Some(&at) = counts_index.get(&row.kind) {
            counts[at].1 += 1;
        } else {
            counts_index.insert(row.kind.clone(), counts.len());
            counts.push((row.kind.clone(), 1));
        }
    }
    let mut shape_parts = vec![format!("events: {}", rows.len())];
    if !counts.is_empty() {
        shape_parts.push(format!(
            "kinds: {}",
            counts
                .iter()
                .map(|(kind, n)| format!("{kind} {n}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let shape = shape_parts.join("\n");

    let mut gists: Vec<Gist> = Vec::new();
    let mut gist_index: HashMap<String, usize> = HashMap::new();
    for row in &rows {
        let lower_kind = row.kind.to_lowercase();
        let lower_role = row.role.as_deref().unwrap_or("").to_lowercase();
        let is_tool = lower_kind == "tool" || lower_role == "tool";
        let is_conversation = matches!(lower_kind.as_str(), "user" | "assistant")
            || matches!(lower_role.as_str(), "user" | "assistant");
        let interesting = [
            "note", "decision", "result", "error", "refus", "fail", "success", "lesson", "summary",
            "commit", "fix", "warning", "ask", "outcome", "finish", "complete", "goal", "victory",
        ]
        .iter()
        .any(|pattern| lower_kind.contains(pattern));
        // Conversation first, then the outcome/lesson kinds, then tool noise.
        let priority = if is_conversation {
            0
        } else if interesting {
            1
        } else {
            2
        };
        let gist = format!(
            "{}|{}",
            row.kind,
            digit_runs_to_hash(&collapse(&row.text, 80).to_lowercase())
        );
        if let Some(&at) = gist_index.get(&gist) {
            gists[at].n += 1;
            continue;
        }
        gist_index.insert(gist, gists.len());
        let turn = row
            .turn
            .filter(|turn| *turn != 0)
            .map(|turn| format!(" t{turn}"))
            .unwrap_or_default();
        let role = row
            .role
            .as_deref()
            .filter(|role| !role.is_empty())
            .map(|role| format!(" {role}"))
            .unwrap_or_default();
        let side = row
            .side
            .as_deref()
            .filter(|side| !side.is_empty())
            .map(|side| format!(" {side}"))
            .unwrap_or_default();
        let text = if is_tool {
            collapse(&row.text, MAX_TOOL_GIST_CHARS)
        } else if is_conversation {
            collapse(&row.text, MAX_TURN_CHARS)
        } else {
            collapse(&row.text, MAX_GIST_CHARS)
        };
        gists.push(Gist {
            line: format!(
                "#{} [{}{}{}{}] {}",
                row.seq, row.kind, turn, side, role, text
            ),
            n: 1,
            priority,
        });
    }

    let header = format!("{shape}\n\nmoments:\n");
    let mut budget = max_chars.saturating_sub(header.chars().count());
    fit_turns(&mut gists, budget);
    let mut out: Vec<String> = Vec::new();
    // Spend the budget tier by tier: conversation turns survive even when a
    // session has hundreds of tool outputs that would otherwise fill the stride.
    for priority in 0..=2u8 {
        if budget == 0 {
            break;
        }
        let entries: Vec<String> = gists
            .iter()
            .filter(|gist| gist.priority == priority)
            .map(|gist| {
                if gist.n > 1 {
                    format!("{} (×{})", gist.line, gist.n)
                } else {
                    gist.line.clone()
                }
            })
            .collect();
        if entries.is_empty() {
            continue;
        }
        let kept = select_entries(&entries, budget);
        for index in kept {
            let line = &entries[index];
            budget = budget.saturating_sub(line.chars().count() + 1);
            out.push(line.clone());
        }
    }
    format!("{header}{}", out.join("\n"))
}

struct Gist {
    line: String,
    n: usize,
    priority: u8,
}

/// Cut the longest conversation turns to one common width at which all of them fit,
/// leaving the other events up to a third of the budget. A clipped turn still says
/// what it was about; a skipped one may be the correction that mattered.
fn fit_turns(gists: &mut [Gist], budget: usize) {
    // A newline and a repeat count come on top of the line.
    let size = |gist: &Gist| gist.line.chars().count() + 8;
    let others: usize = gists.iter().filter(|g| g.priority > 0).map(size).sum();
    let share = budget - others.min(budget / 3);
    let turns: Vec<usize> = gists.iter().filter(|g| g.priority == 0).map(size).collect();
    let fits = |width: usize| turns.iter().map(|size| size.min(&width)).sum::<usize>() <= share;
    let (mut low, mut high) = (MIN_TURN_CHARS, MAX_TURN_CHARS + 100);
    if fits(high) {
        return;
    }
    while low + 1 < high {
        let middle = (low + high) / 2;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    for gist in gists.iter_mut().filter(|gist| gist.priority == 0) {
        gist.line = collapse(&gist.line, low - 8);
    }
}

/// Indices of entries that fit `budget`, sampled evenly across the whole list
/// and always keeping the last entry when it can be shown.
fn select_entries(entries: &[String], budget: usize) -> Vec<usize> {
    let mut stride = 1usize;
    loop {
        let mut indices = Vec::new();
        let mut index = 0usize;
        while index < entries.len() {
            indices.push(index);
            index += stride;
        }
        if let Some(&last) = indices.last()
            && last + 1 < entries.len()
        {
            indices.push(entries.len() - 1);
        }
        let total: usize = indices
            .iter()
            .map(|&index| entries[index].chars().count() + 1)
            .sum();
        if total <= budget {
            return indices;
        }
        if stride >= entries.len().max(1) {
            let mut kept = Vec::new();
            let mut used = 0usize;
            for (index, entry) in entries.iter().enumerate() {
                let line_len = entry.chars().count() + 1;
                if used + line_len > budget {
                    break;
                }
                used += line_len;
                kept.push(index);
            }
            return kept;
        }
        let next = ((stride as f64) * (total as f64 / budget.max(1) as f64)).ceil() as usize;
        stride = next.max(stride + 1);
    }
}
