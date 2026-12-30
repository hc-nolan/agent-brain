//! Upkeep of a store that already exists: compacting restated knowledge, moving
//! an entry to the project it is about, and dropping sessions that were never real.

use super::reembed::back_up_graph;
use super::*;
use crate::curate::{Overlap, judge};
use crate::schema::{owned_knowledge, restatement_candidates};
use serde::Serialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Procedures that share tools and wording score higher than statements do: with
/// qwen3-embedding, different workflows reached 0.946 on a real store.
const PROCEDURE_FLOOR: f64 = 0.95;

/// An entry that another one in its project already states.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Duplicate {
    pub project: String,
    pub kind: String,
    pub retired: String,
    pub retired_text: String,
    pub kept: String,
    pub kept_text: String,
    /// Cosine similarity of the two, when both have a vector.
    pub score: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Compaction {
    /// False for a dry run, which changes no entry.
    pub applied: bool,
    pub backup: Option<PathBuf>,
    pub duplicates: Vec<Duplicate>,
}

/// Retire restated knowledge in the brain at `root`, or only list it unless
/// `apply`. Needs exclusive access to the store, so the daemon must be stopped.
pub fn compact(
    root: &Path,
    embedder: Option<Arc<dyn Embedder>>,
    apply: bool,
) -> Result<Compaction> {
    let path = root.join("graph.rl");
    if !path.is_file() {
        return Err(BrainError::Message(format!(
            "no graph to compact at {}",
            path.display()
        )));
    }
    // Before the brain opens: opening it writes backfills.
    let backup = if apply {
        {
            let store = Store::open(&path, None)?;
            store.checkpoint()?;
        }
        Some(back_up_graph(root)?)
    } else {
        None
    };
    let mut options = BrainOptions::new(root);
    if let Some(embedder) = embedder {
        options = options.embedder(embedder);
    }
    let mut brain = Brain::open(options)?;
    let duplicates = brain.duplicates()?;
    if apply {
        // In the order found: a replacement is only retired after what it replaced.
        for duplicate in &duplicates {
            brain.retire(
                &duplicate.retired,
                Some("compact: restates another entry"),
                Some(&duplicate.kept),
                None,
            )?;
        }
    }
    brain.close()?;
    Ok(Compaction {
        applied: apply,
        backup,
        duplicates,
    })
}

impl Brain {
    /// Replay each project's open knowledge, oldest first, through the check that
    /// new entries get, comparing each with what has been kept so far.
    fn duplicates(&mut self) -> Result<Vec<Duplicate>> {
        let floor = self.duplicate_floor();
        let mut out = Vec::new();
        // An entry can be owned by two projects after a merge.
        let mut retired: HashSet<String> = HashSet::new();
        for project in self.projects()? {
            for label in KNOWLEDGE_LABELS {
                let floor = if label == "Procedure" {
                    floor.max(PROCEDURE_FLOOR)
                } else {
                    floor
                };
                let entries = self.store.all(
                    &owned_knowledge(label),
                    &json!({ "project": project.id, "until": null }),
                )?;
                let mut kept: HashMap<String, (String, bool)> = HashMap::new();
                for row in &entries {
                    let Some(id) = value_str(row, "id").filter(|id| !retired.contains(id)) else {
                        continue;
                    };
                    let text = embedded_text(
                        &value_str(row, "text").unwrap_or_default(),
                        &value_strings(row, "steps").unwrap_or_default(),
                    );
                    let standing = value_bool(row, "standing").unwrap_or(false);
                    let candidates: Vec<_> = self
                        .store
                        .all(
                            &restatement_candidates(label),
                            &json!({ "project": project.id, "id": id }),
                        )?
                        .into_iter()
                        .filter(|row| value_str(row, "id").is_some_and(|id| kept.contains_key(&id)))
                        .collect();
                    let slotted = value_str(row, "slot").is_some();
                    // (retired, kept)
                    let pairs = match judge(&text, slotted, &candidates, floor) {
                        Overlap::Known(old) if !standing => vec![(id.clone(), old)],
                        // A rule a person set outlives what says the same.
                        Overlap::Known(old) if !kept[&old].1 => vec![(old, id.clone())],
                        Overlap::Known(_) => Vec::new(),
                        Overlap::Restates(old) => {
                            old.into_iter().map(|old| (old, id.clone())).collect()
                        }
                    };
                    if !pairs.iter().any(|(gone, _)| *gone == id) {
                        kept.insert(id.clone(), (text.clone(), standing));
                    }
                    for (gone, stays) in pairs {
                        let other = if gone == id { &stays } else { &gone };
                        let score = candidates
                            .iter()
                            .find(|row| value_str(row, "id").as_ref() == Some(other))
                            .and_then(|row| row["score"].as_f64());
                        let text_of = |wanted: &String| {
                            if *wanted == id {
                                text.clone()
                            } else {
                                kept[wanted].0.clone()
                            }
                        };
                        out.push(Duplicate {
                            project: project.id.clone(),
                            kind: label.to_lowercase(),
                            retired_text: text_of(&gone),
                            kept_text: text_of(&stays),
                            retired: gone.clone(),
                            kept: stays,
                            score,
                        });
                        kept.remove(&gone);
                        retired.insert(gone);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Say an entry belongs to another project. A session's learnings need not be
    /// about where the session ran.
    pub fn rehome(&mut self, id: &str, project: &str) -> Result<Project> {
        let target = self.find_project(Some(project), None)?;
        if !self.projects()?.iter().any(|known| known.id == target.id) {
            return Err(BrainError::Message(format!("unknown project: {project}")));
        }
        for label in KNOWLEDGE_LABELS {
            let found = self.store.one(
                &format!("MATCH (n:{label} {{id: $id}}) RETURN n.id AS id"),
                &json!({ "id": id }),
            )?;
            if found.is_some() {
                self.store.write(
                    &[&format!(
                        "MATCH (n:{label} {{id: $id}})-[r:IN_PROJECT]->(:Project) DELETE r"
                    )],
                    &json!({ "id": id }),
                )?;
                self.own(label, id, &target)?;
                return Ok(target);
            }
        }
        Err(BrainError::Message(format!(
            "no fact, procedure or doctrine has the id {id}"
        )))
    }

    /// Delete a session and its log, for smoke tests that reached a real store.
    /// Refused when anything was learned from it: that would orphan citations.
    pub fn remove_session(&mut self, id: &str) -> Result<usize> {
        let params = json!({ "id": id });
        let learned = self.store.one(
            "MATCH (n)-[:IN_SESSION]->(:Session {id: $id})
             WHERE n:Fact OR n:Procedure OR n:Doctrine
             RETURN n.id AS id LIMIT 1",
            &params,
        )?;
        if learned.is_some() {
            return Err(BrainError::Message(format!(
                "knowledge was learned in {id}, so it stays"
            )));
        }
        let known = self
            .store
            .one("MATCH (s:Session {id: $id}) RETURN s.id AS id", &params)?;
        if known.is_none() {
            return Err(BrainError::Message(format!("unknown session: {id}")));
        }
        self.store.write(
            &[
                "MATCH (:Session {id: $id})-[:HAS_EPISODE]->(ep:Episode) DETACH DELETE ep",
                "MATCH (s:Session {id: $id}) DETACH DELETE s",
            ],
            &params,
        )?;
        Ok(self.transcripts.delete_session(id)?)
    }
}
