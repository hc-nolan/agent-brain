//! Curation: which knowledge stands for a project, and which is no longer believed.
//!
//! `standing` rules are given to an agent at session start, whatever it asks.
//! `retire` closes an entry without deleting it. The same machinery keeps
//! reflection from piling up restatements of what the project already knows.

use crate::brain::{Brain, BrainError, Entry, Result};
use crate::embed::Vector;
use crate::json::{
    bool as value_bool, f64 as value_f64, string as value_str, strings as value_strings,
};
use crate::schema::{
    KNOWLEDGE_LABELS, STANDING_RULES, SUPERSEDE, duplicate_candidates, inherit_standing,
    link_replacement, mark_standing, missing_embeddings, retire, set_embeddings, unmark_standing,
};
use crate::text::{collapse, embedded_text, knowledge_line};
use crate::util::now_iso;
use crate::workspace::{Project, resolve_project};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;

/// Session start is paid by every session, so the rules have a fixed budget:
/// about 600 tokens in all, and no single rule may take most of it.
const MAX_RULES_CHARS: usize = 2400;
const MAX_RULE_CHARS: usize = 600;
const RULES_HEADER: &str = "[PROJECT RULES] Standing rules for this project. Follow them.";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StandingRule {
    pub id: String,
    pub kind: String,
    pub text: String,
    #[serde(default)]
    pub steps: Vec<String>,
    #[serde(default)]
    pub caveats: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StandingRules {
    pub project: Project,
    pub rules: Vec<StandingRule>,
    /// Ready-to-inject text; empty when the project has no rules.
    pub block: String,
    pub approx_tokens: usize,
    /// Rules that did not fit the budget. They are always the most recent ones.
    pub omitted: usize,
}

impl StandingRules {
    /// The ids whose text is in `block`.
    pub fn shown(&self) -> Vec<String> {
        let shown = self.rules.len() - self.omitted;
        self.rules[..shown]
            .iter()
            .map(|rule| rule.id.clone())
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Retired {
    pub id: String,
    pub kind: String,
    pub at: String,
    pub replacement: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Merged {
    pub from: String,
    pub to: Project,
    pub sessions: usize,
}

/// How a new entry relates to what the project already knows.
pub(crate) enum Overlap {
    /// Nothing to add: this entry already says it.
    Known(String),
    /// New, and a better statement of these entries. Usually none.
    Restates(Vec<String>),
}

/// Knowledge that has no vector yet, ready to embed.
pub struct Unembedded {
    label: &'static str,
    id: String,
    pub text: String,
}

impl Brain {
    // ---- standing rules ---------------------------------------------------

    /// The project's standing rules, oldest first, and the block that injects them.
    pub fn standing(&mut self, project: Option<&str>, cwd: Option<&str>) -> Result<StandingRules> {
        let project = self.find_project(project, cwd)?;
        let rules: Vec<StandingRule> = self
            .store
            .all(STANDING_RULES, &json!({ "project": project.id }))?
            .iter()
            .filter_map(|row| {
                Some(StandingRule {
                    id: value_str(row, "id")?,
                    kind: value_str(row, "kind")?.to_lowercase(),
                    text: value_str(row, "text")?,
                    steps: value_strings(row, "steps").unwrap_or_default(),
                    caveats: value_strings(row, "caveats").unwrap_or_default(),
                })
            })
            .collect();
        let (block, shown) = render_rules(&rules);
        Ok(StandingRules {
            project,
            approx_tokens: block.chars().count().div_ceil(4),
            omitted: rules.len() - shown,
            rules,
            block,
        })
    }

    /// Mark an entry as a standing rule for a project, or unmark it. With neither a
    /// project nor a directory, the project is the one the entry was learned in.
    pub fn set_standing(
        &mut self,
        id: &str,
        project: Option<&str>,
        cwd: Option<&str>,
        standing: bool,
    ) -> Result<StandingRules> {
        let id = &self.resolve_id(id)?;
        let (label, closed) = self.knowledge(id)?;
        let project = match self.named_project(project, cwd)? {
            Some(project) => project,
            None => {
                let owner = self
                    .store
                    .one(
                        &format!(
                            "MATCH (n:{label} {{id: $id}})-[:IN_PROJECT]->(p:Project)
                             RETURN p.id AS project"
                        ),
                        &json!({ "id": id }),
                    )?
                    .and_then(|row| value_str(&row, "project"));
                self.find_project(owner.as_deref(), None)?
            }
        };
        if standing {
            if closed {
                return Err(BrainError::Message(format!("{id} is retired")));
            }
            // A mistyped project would hold rules that no session ever sees.
            if !Path::new(&project.id).is_dir() && !self.is_known_project(&project.id)? {
                return Err(BrainError::Message(format!(
                    "unknown project: {}",
                    project.id
                )));
            }
            self.store.write(
                &[&mark_standing(label)],
                &json!({
                    "project": project.id,
                    "projectName": project.name,
                    "root": project.root,
                    "id": id,
                    "at": now_iso(),
                }),
            )?;
        } else {
            self.store.write(
                &[&unmark_standing(label)],
                &json!({ "project": project.id, "id": id }),
            )?;
        }
        self.standing(Some(&project.id), None)
    }

    // ---- retiring ---------------------------------------------------------

    /// Stop believing an entry. It stays in the graph, closed, with its reason and
    /// what replaced it; recall serves open entries only.
    pub fn retire(
        &mut self,
        id: &str,
        reason: Option<&str>,
        replacement: Option<&str>,
        at: Option<&str>,
    ) -> Result<Retired> {
        let id = &self.resolve_id(id)?;
        let replacement = replacement.map(|new| self.resolve_id(new)).transpose()?;
        let replacement = replacement.as_deref();
        let (label, closed) = self.knowledge(id)?;
        if closed {
            return Err(BrainError::Message(format!("{id} is already retired")));
        }
        let new_label = match replacement {
            None => None,
            Some(new) if new == id => {
                return Err(BrainError::Message(format!("{id} cannot replace itself")));
            }
            Some(new) => match self.knowledge(new)? {
                (_, true) => return Err(BrainError::Message(format!("{new} is retired"))),
                (label, false) => Some(label),
            },
        };
        let at = at.map(str::to_string).unwrap_or_else(now_iso);
        let params = json!({ "id": id, "at": at, "reason": reason, "replacement": replacement });
        let mut statements = retire(label).to_vec();
        if let Some(new_label) = new_label {
            statements.push(link_replacement(label, new_label));
            statements.push(inherit_standing(label, new_label));
        }
        let statements: Vec<&str> = statements.iter().map(String::as_str).collect();
        self.store.write(&statements, &params)?;
        self.transcripts.close_by_ref(id, &at)?;
        Ok(Retired {
            id: id.to_string(),
            kind: label.to_lowercase(),
            at,
            replacement: replacement.map(str::to_string),
        })
    }

    /// Close every older fact in this slot of the same project, and say which one the
    /// new fact replaced. `keep_standing`: an automatic writer must not overrule a rule
    /// a person set.
    pub(crate) fn supersede_slot(
        &mut self,
        id: &str,
        slot: &str,
        at: &str,
        keep_standing: bool,
    ) -> Result<Option<String>> {
        let rows = self.store.all(
            SUPERSEDE,
            &json!({ "slots": [{ "id": id, "slot": slot }], "keepStanding": keep_standing }),
        )?;
        let replaced: BTreeSet<String> = rows
            .iter()
            .filter_map(|row| value_str(row, "replaced"))
            .collect();
        for old in &replaced {
            self.store.write(
                &[&inherit_standing("Fact", "Fact")],
                &json!({ "id": old, "replacement": id }),
            )?;
            self.transcripts.close_by_ref(old, at)?;
        }
        Ok(replaced.into_iter().next_back())
    }

    // ---- duplicates -------------------------------------------------------

    pub(crate) fn overlap(&mut self, entry: &Entry, project: &str) -> Result<Overlap> {
        let floor = self.duplicate_floor();
        let rows = self.store.all(
            &duplicate_candidates(entry.label),
            &json!({
                "project": project,
                "vector": entry.embedding,
                "dim": entry.embedding.as_ref().map(|vector| vector.len() as i64),
            }),
        )?;
        let text = embedded_text(&entry.text, &entry.steps);
        Ok(judge(&text, entry.slot.is_some(), &rows, floor))
    }

    /// Similarity below this is never a restatement. Without an embedder only
    /// the same words are.
    pub(crate) fn duplicate_floor(&self) -> f64 {
        self.embedder
            .as_ref()
            .map_or(f64::INFINITY, |embedder| embedder.duplicate_floor())
    }

    /// The project's open slots, for the reflection prompt: a model can only reuse a
    /// slot key it has seen.
    pub(crate) fn known_slots(&mut self, project: &str) -> Result<String> {
        let rows = self.store.all(
            "MATCH (:Project {id: $project})<-[:IN_PROJECT]-(f:Fact)
             WHERE f.closedAt IS NULL AND f.slot IS NOT NULL
             RETURN DISTINCT f.slot AS slot, f.text AS text, f.recordedAt AS at
             ORDER BY at DESC LIMIT 40",
            &json!({ "project": project }),
        )?;
        if rows.is_empty() {
            return Ok(String::new());
        }
        let mut out = String::from("\nKNOWN SLOTS\n");
        for row in &rows {
            let slot = value_str(row, "slot").unwrap_or_default();
            let text = value_str(row, "text").unwrap_or_default();
            out.push_str(&format!("{slot}: {}\n", collapse(&text, 120)));
        }
        Ok(out)
    }

    // ---- missing vectors --------------------------------------------------

    /// Open knowledge without a vector: doctrines written before they had any, and
    /// whatever was written while no embedder was configured.
    pub fn unembedded(&mut self, limit: usize) -> Result<Vec<Unembedded>> {
        let mut out = Vec::new();
        for label in KNOWLEDGE_LABELS {
            let rows = self.store.all(
                &missing_embeddings(label),
                &json!({ "limit": (limit - out.len()) as i64 }),
            )?;
            for row in &rows {
                let (Some(id), Some(text)) = (value_str(row, "id"), value_str(row, "text")) else {
                    continue;
                };
                let steps = value_strings(row, "steps").unwrap_or_default();
                out.push(Unembedded {
                    label,
                    id,
                    text: embedded_text(&text, &steps),
                });
            }
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    pub fn store_embeddings(&mut self, entries: &[Unembedded], vectors: &[Vector]) -> Result<()> {
        for label in KNOWLEDGE_LABELS {
            let rows: Vec<Value> = entries
                .iter()
                .zip(vectors)
                .filter(|(entry, _)| entry.label == label)
                .map(|(entry, vector)| json!({ "id": entry.id, "embedding": vector }))
                .collect();
            if let Some(first) = vectors.first().filter(|_| !rows.is_empty()) {
                self.store.write(
                    &[&set_embeddings(label)],
                    &json!({ "rows": rows, "dim": first.len() as i64 }),
                )?;
            }
        }
        Ok(())
    }

    // ---- lookup -----------------------------------------------------------

    /// The id a caller means. `[MEMORY]` lines show `<session>#<seq>` rather than
    /// ids, so a citation works too when only one open entry came from that event.
    fn resolve_id(&mut self, raw: &str) -> Result<String> {
        let raw = raw.trim().trim_start_matches('(').trim_end_matches(')');
        let Some((session, seq)) = raw
            .rsplit_once('#')
            .and_then(|(session, seq)| Some((session, seq.parse::<i64>().ok()?)))
        else {
            return Ok(raw.to_string());
        };
        let mut found: Vec<(String, String)> = Vec::new();
        for label in KNOWLEDGE_LABELS {
            let rows = self.store.all(
                &format!(
                    "MATCH (n:{label})-[:FROM]->(ep:Episode {{session: $session, seq: $seq}})
                     WHERE n.closedAt IS NULL
                     RETURN n.id AS id, coalesce(n.title, n.text) AS text"
                ),
                &json!({ "session": session, "seq": seq }),
            )?;
            found.extend(rows.iter().filter_map(|row| {
                Some((
                    value_str(row, "id")?,
                    value_str(row, "text").unwrap_or_default(),
                ))
            }));
        }
        match found.as_slice() {
            [(id, _)] => Ok(id.clone()),
            [] => Err(BrainError::Message(format!(
                "no open fact, procedure or doctrine came from {raw}"
            ))),
            many => Err(BrainError::Message(format!(
                "{raw} supports several entries, pass one id: {}",
                many.iter()
                    .map(|(id, text)| format!("{id} ({})", collapse(text, 100)))
                    .collect::<Vec<_>>()
                    .join("; ")
            ))),
        }
    }

    /// The project a caller means. A bare name is the known project with that name, so
    /// `--project cfna` finds the one whose id is its path.
    pub(crate) fn find_project(
        &mut self,
        project: Option<&str>,
        cwd: Option<&str>,
    ) -> Result<Project> {
        let resolved = resolve_project(project, cwd);
        // A path resolves to itself too, and names exactly the one directory.
        let is_bare = project.is_some_and(|raw| raw.trim() == resolved.id)
            && !Path::new(&resolved.id).is_absolute();
        if !is_bare {
            return Ok(resolved);
        }
        let named: Vec<Project> = self
            .store
            .all(
                "MATCH (p:Project {name: $name}) RETURN p.id AS id, p.name AS name, p.root AS root",
                &json!({ "name": resolved.name }),
            )?
            .iter()
            .map(|row| Project {
                id: value_str(row, "id").unwrap_or_default(),
                name: value_str(row, "name").unwrap_or_default(),
                root: value_str(row, "root").unwrap_or_default(),
            })
            .collect();
        if let [one] = named.as_slice() {
            return Ok(one.clone());
        }
        // Among namesakes, the one that is a directory on disk. A bare-name id may
        // carry the root of wherever it was typed, so that does not count.
        let mut live = named
            .into_iter()
            .filter(|p| p.id == p.root && Path::new(&p.root).is_dir());
        Ok(match (live.next(), live.next()) {
            (Some(one), None) => one,
            _ => resolved,
        })
    }

    /// The project a writer named: explicitly, or by standing in a workspace.
    pub(crate) fn named_project(
        &mut self,
        project: Option<&str>,
        cwd: Option<&str>,
    ) -> Result<Option<Project>> {
        if project.is_none() && resolve_project(None, cwd) == Project::general() {
            return Ok(None);
        }
        self.find_project(project, cwd).map(Some)
    }

    // ---- merging projects -------------------------------------------------

    /// Fold one project into another, for a checkout that moved or a project that
    /// should never have been one.
    pub fn merge_projects(&mut self, from: &str, to: &str) -> Result<Merged> {
        let source = self.known_project(from)?;
        let target = self.merge_side(to)?;
        if source.id == target.id {
            return Err(BrainError::Message(format!(
                "{from} and {to} are the same project: {}",
                source.id
            )));
        }
        if !Path::new(&target.id).is_dir() && !self.is_known_project(&target.id)? {
            return Err(BrainError::Message(format!("unknown project: {to}")));
        }
        let sessions = self.move_project(&source.id, &target)?;
        Ok(Merged {
            from: source.id,
            to: target,
            sessions,
        })
    }

    /// A project the store already has, by id, path or name.
    pub(crate) fn known_project(&mut self, raw: &str) -> Result<Project> {
        let project = self.merge_side(raw)?;
        if !self.is_known_project(&project.id)? {
            return Err(BrainError::Message(format!("unknown project: {raw}")));
        }
        Ok(project)
    }

    /// A stored id is taken as it is: an old path need not exist, or may now
    /// resolve to somewhere else. A name shared by two projects picks neither.
    fn merge_side(&mut self, raw: &str) -> Result<Project> {
        let rows = self.store.all(
            "MATCH (p:Project) WHERE p.id = $raw OR p.name = $raw
             RETURN p.id AS id, p.name AS name, p.root AS root",
            &json!({ "raw": raw }),
        )?;
        let exact = rows
            .iter()
            .find(|row| value_str(row, "id").as_deref() == Some(raw));
        let row = match (exact, rows.as_slice()) {
            (Some(row), _) | (None, [row]) => row,
            (None, []) => return Ok(resolve_project(Some(raw), None)),
            _ => {
                return Err(BrainError::Message(format!(
                    "more than one project is named {raw}: use its id"
                )));
            }
        };
        Ok(Project {
            id: value_str(row, "id").unwrap_or_default(),
            name: value_str(row, "name").unwrap_or_default(),
            root: value_str(row, "root").unwrap_or_default(),
        })
    }

    fn is_known_project(&mut self, id: &str) -> Result<bool> {
        Ok(self
            .store
            .one(
                "MATCH (p:Project {id: $id}) RETURN p.id AS id",
                &json!({ "id": id }),
            )?
            .is_some())
    }

    /// The label of a fact, procedure or doctrine, and whether it is closed.
    fn knowledge(&mut self, id: &str) -> Result<(&'static str, bool)> {
        for label in KNOWLEDGE_LABELS {
            let row = self.store.one(
                &format!("MATCH (n:{label} {{id: $id}}) RETURN n.closedAt IS NOT NULL AS closed"),
                &json!({ "id": id }),
            )?;
            if let Some(row) = row {
                return Ok((label, value_bool(&row, "closed").unwrap_or(false)));
            }
        }
        Err(BrainError::Message(format!(
            "no fact, procedure or doctrine has the id {id}"
        )))
    }
}

/// Compare an entry with `rows` of the knowledge its project already holds.
pub(crate) fn judge(text: &str, slotted: bool, rows: &[Value], floor: f64) -> Overlap {
    let names = identifiers(text);
    let mut restates = Vec::new();
    for row in rows {
        let Some(id) = value_str(row, "id") else {
            continue;
        };
        let old_text = embedded_text(
            &value_str(row, "text").unwrap_or_default(),
            &value_strings(row, "steps").unwrap_or_default(),
        );
        if normalized(&old_text) == normalized(text) {
            return Overlap::Known(id);
        }
        // A slot already says what replaces what.
        if slotted && value_str(row, "slot").is_some() {
            continue;
        }
        if value_f64(row, "score").unwrap_or(0.0) < floor {
            continue;
        }
        // A high-similarity paraphrase may name a synonym flag or one extra
        // path and still fail subset inclusion. Treat it as a restatement when
        // the two do not disagree on an identifier of the same kind: a
        // different port, a different path/crate, or a different command.
        let old_names = identifiers(&old_text);
        let comparable = names.is_subset(&old_names) || old_names.is_subset(&names);
        if !comparable && identifiers_conflict(&names, &old_names) {
            continue;
        }
        if value_bool(row, "standing").unwrap_or(false) || old_names.len() > names.len() {
            return Overlap::Known(id);
        }
        restates.push(id);
    }
    Overlap::Restates(restates)
}

/// The block, and how many rules are in it.
fn render_rules(rules: &[StandingRule]) -> (String, usize) {
    if rules.is_empty() {
        return (String::new(), 0);
    }
    // Room for the line that says some are missing.
    let budget = MAX_RULES_CHARS - 100;
    let mut block = RULES_HEADER.to_string();
    let mut used = block.chars().count();
    let mut shown = 0;
    for rule in rules {
        let line = knowledge_line(&rule.text, &rule.steps, &rule.caveats);
        let line = format!("\n- {}", collapse(&line, MAX_RULE_CHARS));
        let size = line.chars().count();
        if used + size > budget {
            break;
        }
        block.push_str(&line);
        used += size;
        shown += 1;
    }
    let omitted = rules.len() - shown;
    if omitted > 0 {
        block.push_str(&format!(
            "\n({omitted} more did not fit: run `agent-brain standing list`)"
        ));
    }
    (block, shown)
}

fn normalized(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Two identifier sets conflict when they both name members of the same kind
/// and neither set contains the other: port 4319 vs 5173, crates/parser vs
/// crates/play, `just check` vs `just test`.
fn identifiers_conflict(names: &BTreeSet<String>, old_names: &BTreeSet<String>) -> bool {
    fn kind(token: &str) -> u8 {
        if token.chars().all(|c| c.is_ascii_digit()) {
            0 // port / version number
        } else if token.contains('/') {
            1 // path or crate
        } else {
            2 // quoted command, env var, filename
        }
    }
    let by_kind = |set: &BTreeSet<String>, wanted: u8| -> BTreeSet<String> {
        set.iter()
            .filter(|token| kind(token) == wanted)
            .cloned()
            .collect()
    };
    (0..=2u8).any(|wanted| {
        let old = by_kind(old_names, wanted);
        let new = by_kind(names, wanted);
        !old.is_empty() && !new.is_empty() && !old.is_subset(&new) && !new.is_subset(&old)
    })
}

/// The tokens that name something: paths, versions, ports, flags, `quoted code`.
fn identifiers(text: &str) -> BTreeSet<String> {
    let quoted = text.split('`').skip(1).step_by(2).map(str::trim);
    let plain = text
        .split(|c: char| c.is_whitespace() || "`,;()[]{}\"'".contains(c))
        .map(|token| token.trim_matches(|c: char| ".:!?".contains(c)))
        .filter(|token| token.contains(|c: char| c.is_ascii_digit() || "/_.".contains(c)));
    quoted
        .chain(plain)
        .filter(|token| !token.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(text: &str) -> StandingRule {
        StandingRule {
            id: text.into(),
            kind: "fact".into(),
            text: text.into(),
            steps: Vec::new(),
            caveats: Vec::new(),
        }
    }

    #[test]
    fn rules_stay_within_the_budget_and_say_what_is_missing() {
        let rules: Vec<_> = (0..40)
            .map(|n| rule(&format!("{n} {}", "word ".repeat(200))))
            .collect();
        let (block, shown) = render_rules(&rules);
        assert!(block.chars().count() <= MAX_RULES_CHARS);
        assert!(shown > 0 && shown < rules.len());
        assert!(block.contains(&format!("{} more did not fit", rules.len() - shown)));
        assert_eq!(render_rules(&[]), (String::new(), 0));
    }

    #[test]
    fn identifiers_are_the_names_in_a_sentence() {
        let names = identifiers("Run `just check` on port 4319, see src/hook.rs.");
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        assert_eq!(names, ["4319", "just check", "src/hook.rs"]);
    }
}
