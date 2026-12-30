//! Text shaping shared by recall, digests and node ids.

use crate::transcripts::is_stopword;
use std::collections::HashSet;

/// One line, no newlines, cut on a boundary so a step is never severed mid-word.
pub fn collapse(text: &str, max: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let clipped: String = flat.chars().take(max.saturating_sub(1)).collect();
    let semicolon = clipped.rfind("; ");
    let space = clipped.rfind(' ');
    let cut = match (semicolon, space) {
        (Some(at), _) if (clipped[..at].chars().count() as f64) > max as f64 * 0.6 => at + 1,
        (_, Some(at)) if at > 0 => at,
        _ => clipped.len(),
    };
    format!("{}…", clipped[..cut].trim_end())
}

pub fn digit_runs_to_hash(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_digits = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('#');
                in_digits = true;
            }
        } else {
            in_digits = false;
            out.push(ch);
        }
    }
    out
}

pub fn slug(text: &str) -> String {
    let lower = text.to_lowercase();
    let mut out = String::new();
    let mut pending = false;
    for ch in lower.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            if pending && !out.is_empty() {
                out.push('-');
            }
            pending = false;
            out.push(ch);
        } else {
            pending = true;
        }
    }
    slice_chars(&out, 60)
}

pub fn slice_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// The text a node is embedded as: a procedure is found by its steps as well.
pub fn embedded_text(text: &str, steps: &[String]) -> String {
    if steps.is_empty() {
        text.to_string()
    } else {
        format!("{text}. {}", steps.join(" "))
    }
}

/// One entry as an agent reads it. A procedure is its steps; everything else is its text.
pub fn knowledge_line(text: &str, steps: &[String], caveats: &[String]) -> String {
    if steps.is_empty() {
        return text.to_string();
    }
    let caveats = if caveats.is_empty() {
        String::new()
    } else {
        format!(" (caveats: {})", caveats.join("; "))
    };
    format!("{text} -> {}{caveats}", steps.join("; "))
}

/// Words too generic to name an entity, used by `mentions_entity`.
const BOILERPLATE: &[&str] = &[
    "a", "again", "ahead", "all", "and", "commit", "continue", "do", "done", "fix", "go", "good",
    "great", "in", "it", "lgtm", "looks", "merge", "new", "next", "nice", "no", "nope", "now",
    "ok", "okay", "open", "please", "pr", "proceed", "push", "retry", "ship", "sounds", "sure",
    "thank", "thanks", "that", "the", "them", "then", "this", "try", "worktree", "y", "yeah",
    "yep", "yes", "you",
];

/// Words that only acknowledge or wave on, with the filler around them. A verb
/// that asks for work ("do", "fix", "push") stays out: it still needs recall.
const ACKNOWLEDGEMENT: &[&str] = &[
    "a", "ahead", "all", "continue", "cool", "done", "fine", "go", "good", "great", "it", "lgtm",
    "looks", "lot", "me", "nice", "no", "nope", "ok", "okay", "please", "proceed", "right", "s",
    "sounds", "sure", "thank", "thanks", "that", "to", "y", "yeah", "yep", "yes", "you", "yup",
];

pub fn is_boilerplate(word: &str) -> bool {
    BOILERPLATE.contains(&word)
}

/// "yes", "looks good", "go ahead": nothing in it says what to remember.
pub fn is_low_signal(prompt: &str) -> bool {
    prompt
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .all(|word| word.is_empty() || ACKNOWLEDGEMENT.contains(&word))
}

pub(crate) fn content_words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() > 1 && !is_stopword(word))
        .map(String::from)
        .collect()
}

/// Two wordings of one thing: their words mostly coincide (Jaccard).
pub fn is_paraphrase(a: &str, b: &str) -> bool {
    let (a, b) = (content_words(a), content_words(b));
    let shared = a.intersection(&b).count();
    let total = a.len() + b.len() - shared;
    total > 0 && shared as f64 / total as f64 >= 0.7
}

/// Does `query` mention this entity (`kind/name`)? By its full key, its name,
/// or a file's basename. `project/` and `user/` entities are scopes, not topics.
pub fn mentions_entity(query: &str, key: &str) -> bool {
    let Some((kind, name)) = key.split_once('/') else {
        return false;
    };
    if kind == "project" || kind == "user" {
        return false;
    }
    let query = query.to_lowercase();
    let basename = (kind == "file")
        .then(|| name.rsplit('/').next())
        .flatten()
        .filter(|base| base.contains('.'));
    let inside = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    [Some(key), Some(name), basename]
        .into_iter()
        .flatten()
        .filter(|needle| {
            needle.chars().count() > 2 && !is_stopword(needle) && !is_boilerplate(needle)
        })
        .any(|needle| {
            query.match_indices(needle).any(|(at, found)| {
                !query[..at].chars().next_back().is_some_and(inside)
                    && !query[at + found.len()..].chars().next().is_some_and(inside)
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmations_are_low_signal_and_domain_terms_are_not() {
        for prompt in [
            "yes",
            "continue",
            "Yes, please.",
            "ok thanks",
            "looks good",
            "LGTM!",
            "go ahead",
            "that's great",
            "good to go",
            "sounds good to me",
            "ok all good",
            "it's done",
            "thanks a lot",
        ] {
            assert!(is_low_signal(prompt), "{prompt}");
        }
        for prompt in [
            "do it",
            "fix it",
            "merge it",
            "merge the pr",
            "commit and push",
            "push the fix",
            "push again please",
            "try the fix again",
            "open a new PR",
            "fix all in new worktree",
            "yes, ship it",
            "do ENG-27 in a new worktree",
            "merge the recall changes",
            "turn 12",
        ] {
            assert!(!is_low_signal(prompt), "{prompt}");
        }
    }

    #[test]
    fn paraphrased_titles_match() {
        let first = "Switch agent-brain's embedding model";
        assert!(is_paraphrase(
            first,
            "Configure or switch the agent-brain embedding model"
        ));
        assert!(is_paraphrase(
            first,
            "Switch agent-brain's embedding model and dimensions"
        ));
        assert!(!is_paraphrase(
            first,
            "Switch agent-brain's reflection model"
        ));
    }

    #[test]
    fn entities_are_matched_on_whole_tokens() {
        assert!(mentions_entity("why does Cargo fail?", "tool/cargo"));
        assert!(mentions_entity(
            "look at recall.rs:12",
            "file/src/brain/recall.rs"
        ));
        assert!(!mentions_entity("cargo-nextest is slow", "tool/cargo"));
        assert!(!mentions_entity("in agent-brain", "project/agent-brain"));
    }
}
