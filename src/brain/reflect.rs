use super::digest::DIGEST_CHARS;
use super::*;
use crate::schema::owned_knowledge;
use crate::text::content_words;
use regex::Regex;
use std::sync::LazyLock;

/// Entries from earlier sessions shown to the reflector.
const MAX_RELATED: usize = 30;
/// How many of those one reflection may retire: more is likelier a confused model
/// than a session that overturned that much.
const MAX_OUTDATED: usize = 8;

impl ReflectionSeed {
    /// Run the model and embeddings without holding the brain's store lock.
    pub async fn extract(self) -> Result<ReflectionMaterial> {
        let mut extraction: Extraction =
            serde_json::from_value(self.llm.json(EXTRACT_SYSTEM, &self.prompt).await?)?;
        let mut texts: Vec<String> = Vec::new();
        if extraction.reusable {
            // What the log says about somebody else's repository is not knowledge about
            // this one, however confidently the model phrases it. Transient state
            // (an open PR, a branch tip, a commit SHA) is filtered out for the same
            // reason: it describes this moment, not a durable fact.
            if let Some(facts) = &mut extraction.facts {
                facts.retain(|fact| {
                    !is_external(fact.repository.as_deref(), &self.project)
                        && !transient_snapshot(&fact.text)
                });
            }
            if let Some(procedures) = &mut extraction.procedures {
                procedures.retain(|procedure| {
                    let text = format!("{} {}", procedure.title, procedure.steps.join(" "));
                    !procedure.title.trim().is_empty()
                        && !is_external(procedure.repository.as_deref(), &self.project)
                        && !transient_snapshot(&text)
                });
            }
            if let Some(doctrines) = &mut extraction.doctrines {
                doctrines.retain(|doctrine| {
                    !doctrine.text.trim().is_empty()
                        && !is_external(doctrine.repository.as_deref(), &self.project)
                        && !transient_snapshot(&doctrine.text)
                });
            }
            if let Some(procedures) = &mut extraction.procedures {
                procedures.truncate(6);
                for procedure in procedures.iter() {
                    texts.push(embedded_text(&procedure.title, &procedure.steps));
                }
            }
            if let Some(doctrines) = &mut extraction.doctrines {
                doctrines.truncate(6);
                for doctrine in doctrines.iter() {
                    texts.push(doctrine.text.clone());
                }
            }
            if let Some(facts) = &mut extraction.facts {
                facts.truncate(8);
                for fact in facts.iter() {
                    texts.push(fact.text.clone());
                }
            }
        }
        let vectors = match &self.embedder {
            Some(embedder) if !texts.is_empty() => embedder.embed(&texts).await?,
            _ => Vec::new(),
        };
        let mut vectors = vectors.into_iter();
        if extraction.reusable {
            if let Some(procedures) = &mut extraction.procedures {
                for procedure in procedures {
                    procedure.embedding = vectors.next();
                }
            }
            if let Some(doctrines) = &mut extraction.doctrines {
                for doctrine in doctrines {
                    doctrine.embedding = vectors.next();
                }
            }
            if let Some(facts) = &mut extraction.facts {
                for fact in facts {
                    fact.embedding = vectors.next();
                }
            }
        }
        Ok(ReflectionMaterial {
            session_id: self.session_id,
            at: self.at,
            related: self.related,
            through_seq: self.through_seq,
            extraction,
        })
    }
}

impl Brain {
    // ---- reflect ----------------------------------------------------------

    /// Did anything reusable happen? Gated: a cheap model is asked, and only a yes
    /// produces nodes. Procedures are the prize; facts are the cheap tier.
    /// Prepare a reflection while holding the store: ensure the session exists,
    /// digest its transcript and build the extraction prompt. The model call is
    /// deliberately left to [`ReflectionSeed::extract`] so a daemon can release
    /// its store lock while waiting on the LLM.
    pub fn prepare_reflection(&mut self, input: &ReflectInput) -> Result<Option<ReflectionSeed>> {
        self.ensure_session(&input.session_id, None, None, None, None)?;
        self.settle_project(&input.session_id)?;
        let Some(llm) = self.llm.clone() else {
            return Ok(None);
        };
        let through_seq = self.transcripts.max_primary_seq(&input.session_id)?;
        let digest = self.digest(&input.session_id, input.max_chars.unwrap_or(DIGEST_CHARS))?;
        let session = self
            .transcripts
            .session(&input.session_id)?
            .unwrap_or_default();
        let project = Project {
            id: session.project.clone().unwrap_or_default(),
            name: session
                .project_name
                .clone()
                .or(session.project.clone())
                .unwrap_or_else(|| "general".into()),
            root: String::new(),
        };
        let slots = self.known_slots(&project.id)?;
        let claims = self.session_claims(&input.session_id)?;
        // What a session taught dates from when it happened, however late it is
        // reflected on: an old session must not overrule what was learned since.
        let at = match &input.at {
            Some(at) => at.clone(),
            None => self
                .transcripts
                .last_primary_at(&input.session_id)?
                .filter(|at| chrono::DateTime::parse_from_rfc3339(at).is_ok())
                .unwrap_or_else(now_iso),
        };
        let (existing, related) =
            self.related_knowledge(&project.id, &input.session_id, &digest, &at)?;
        let prompt = format!(
            "SESSION: {}\nAGENT: {}\nPROJECT: {}\nCWD: {}\n{}{}{}\nTRANSCRIPT\n{}",
            input.session_id,
            session.agent.as_deref().unwrap_or("unknown"),
            project.name,
            session.cwd.as_deref().unwrap_or(""),
            slots,
            claims,
            existing,
            digest
        );
        Ok(Some(ReflectionSeed {
            session_id: input.session_id.clone(),
            at,
            project,
            prompt,
            related,
            through_seq,
            llm,
            embedder: self.embedder.clone(),
        }))
    }

    pub fn finish_reflection(&mut self, material: ReflectionMaterial) -> Result<Reflection> {
        let ReflectionMaterial {
            session_id,
            at,
            related,
            through_seq,
            extraction,
        } = material;
        let seq = self.next_seq(&session_id)?;
        let episode_id = format!("{}/reflect/{}", session_id, seq);
        let Extraction {
            reusable,
            why,
            retires,
            procedures,
            doctrines,
            facts,
        } = extraction;
        let procedures: Vec<ExtractedProcedure> = procedures.unwrap_or_default();
        let doctrines: Vec<ExtractedDoctrine> = doctrines.unwrap_or_default();
        let facts: Vec<ExtractedFact> = facts.unwrap_or_default();
        let why = why.unwrap_or_default();
        // A later reflection in the same session may mark an earlier claim as no
        // longer holding, or one from an earlier session that it was shown. Retire
        // only those, so a model cannot retire another project's knowledge. Do this
        // even when the reflection itself taught nothing else reusable.
        let mut outdated = 0;
        for id in retires {
            if let Some(known) = related.get(id.trim()) {
                if outdated < MAX_OUTDATED {
                    outdated += 1;
                    let reason = format!("outdated by session {session_id}");
                    // Another reflection may have retired it meanwhile.
                    let _ = self.retire(known, Some(&reason), None, Some(&at));
                }
            } else if self.session_owns_open(&session_id, &id)? {
                let _ = self.retire(&id, Some("superseded in session"), None, Some(&at));
            }
        }
        if !reusable {
            self.mark_reflected(&session_id, through_seq)?;
            return Ok(Reflection {
                reusable: false,
                why: if why.is_empty() {
                    "nothing reusable".into()
                } else {
                    why
                },
                written: Written::default(),
                episode: episode_id,
            });
        }
        self.append_events(
            &session_id,
            &[EventRow {
                seq,
                kind: "reflection".into(),
                text: format!("reflected: {why}"),
                at: Some(at.clone()),
                r#ref: Some(episode_id.clone()),
                ..Default::default()
            }],
        )?;
        let all_about: Vec<String> = procedures
            .iter()
            .flat_map(|p| p.about.iter().cloned())
            .chain(doctrines.iter().flat_map(|d| d.about.iter().cloned()))
            .chain(facts.iter().flat_map(|f| f.about.iter().cloned()))
            .collect();
        let mentions = self.mentions(&all_about);
        let dim = self.dim();
        let episode = episode_payload(EpisodeFields {
            id: &episode_id,
            session: &session_id,
            kind: "reflection",
            at: &at,
            text: &why,
            seq: Some(seq),
            turn: None,
            embedding: None,
        });
        self.store.write(
            &[WRITE_EPISODE],
            &json!({
                "dim": dim,
                "episode": episode,
                "mentions": mentions,
            }),
        )?;

        let valid_seqs: HashSet<i64> = self
            .transcripts
            .read(&session_id, 0, MAX_SEQ)?
            .into_iter()
            .map(|row| row.seq)
            .collect();
        let mut entries: Vec<Entry> = Vec::new();
        for procedure in procedures {
            entries.push(Entry {
                label: "Procedure",
                id: derived_id("proc", &session_id, seq, &procedure.title),
                text: procedure.title,
                steps: procedure.steps,
                caveats: procedure.caveats,
                slot: None,
                valid_from: None,
                about: self.entity_keys(&procedure.about),
                embedding: procedure.embedding,
                seq: procedure.seq.filter(|event| valid_seqs.contains(event)),
            });
        }
        for doctrine in doctrines {
            entries.push(Entry {
                label: "Doctrine",
                id: derived_id("doc", &session_id, seq, &doctrine.text),
                text: doctrine.text,
                steps: Vec::new(),
                caveats: Vec::new(),
                slot: None,
                valid_from: None,
                about: self.entity_keys(&doctrine.about),
                embedding: doctrine.embedding,
                seq: doctrine.seq.filter(|event| valid_seqs.contains(event)),
            });
        }
        for fact in facts {
            entries.push(Entry {
                label: "Fact",
                id: derived_id("fact", &session_id, seq, &fact.text),
                text: fact.text,
                steps: Vec::new(),
                caveats: Vec::new(),
                slot: fact.slot,
                valid_from: fact.valid_from,
                about: self.entity_keys(&fact.about),
                embedding: fact.embedding,
                seq: fact.seq.filter(|event| valid_seqs.contains(event)),
            });
        }
        // Support episodes are written lazily when an entry survives overlap, so
        // a deduplicated entry does not leave an orphan episode behind.
        let mut support_episodes: HashMap<i64, String> = HashMap::new();

        let project = self.session_project(&session_id)?;
        let mut written = Written::default();
        // One at a time, so an entry is also compared with the ones just written.
        for entry in &entries {
            let replaces = match self.overlap(entry, &project.id)? {
                Overlap::Known(_) => {
                    written.known += 1;
                    continue;
                }
                Overlap::Restates(ids) => ids,
            };
            // Entries may cite different source turns. Keep the reflection's own
            // episode for the reflection row, and give each supporting seq its own
            // episode so recall citations and `/v1/node` resolve to the event that
            // actually supported the claim instead of the closing reflection line.
            let entry_episode = match entry.seq.filter(|support| *support != seq) {
                Some(support) => match support_episodes.get(&support) {
                    Some(existing) => existing.clone(),
                    None => {
                        let support_id = format!("{session_id}/reflect/{seq}/{support}");
                        let episode = episode_payload(EpisodeFields {
                            id: &support_id,
                            session: &session_id,
                            kind: "reflection",
                            at: &at,
                            text: &why,
                            seq: Some(support),
                            turn: None,
                            embedding: None,
                        });
                        self.store.write(
                            &[WRITE_EPISODE],
                            &json!({ "dim": dim, "episode": episode, "mentions": [] }),
                        )?;
                        support_episodes.insert(support, support_id.clone());
                        support_id
                    }
                },
                None => episode_id.clone(),
            };
            self.write_entry(entry, &project, &entry_episode, &at)?;
            for old in &replaces {
                self.retire(old, Some("restated"), Some(&entry.id), Some(&at))?;
            }
            if let Some(slot) = &entry.slot {
                self.supersede_slot(&entry.id, slot, &at, true)?;
            }
            match entry.label {
                "Procedure" => written.procedures += 1,
                "Doctrine" => written.doctrines += 1,
                _ => written.facts += 1,
            }
        }

        self.mark_reflected(&session_id, through_seq)?;
        Ok(Reflection {
            reusable: true,
            why,
            written,
            episode: episode_id,
        })
    }

    fn mark_reflected(&mut self, session_id: &str, through_seq: Option<i64>) -> Result<()> {
        if let Some(seq) = through_seq {
            self.transcripts.set_last_reflected_seq(session_id, seq)?;
        }
        Ok(())
    }

    fn session_claims(&mut self, session_id: &str) -> Result<String> {
        let mut lines = Vec::new();
        for label in KNOWLEDGE_LABELS {
            let rows = self.store.all(
                &format!(
                    "MATCH (n:{label})-[:IN_SESSION]->(:Session {{id: $session}})
                     WHERE n.closedAt IS NULL
                       AND NOT EXISTS {{ MATCH (n)-[:STANDING_IN]->(:Project) }}
                     RETURN n.id AS id, coalesce(n.title, n.text) AS text
                     ORDER BY n.recordedAt LIMIT 20"
                ),
                &json!({ "session": session_id }),
            )?;
            for row in rows {
                let (Some(id), Some(text)) = (value_str(&row, "id"), value_str(&row, "text"))
                else {
                    continue;
                };
                lines.push(format!("- {id}: {}", collapse(&text, 160)));
            }
        }
        if lines.is_empty() {
            return Ok(String::new());
        }
        Ok(format!("\nSESSION CLAIMS\n{}\n", lines.join("\n")))
    }

    /// The open knowledge other sessions of the project recorded by `until` that this
    /// digest touches, for the prompt, and the short key each entry is shown under.
    /// Entries are ranked by how much of their rarer wording the digest repeats: that
    /// needs no embedder, and an outdated claim shares its identifiers with whatever
    /// outdated it.
    /// Standing rules are left out, because only a person overrules those.
    fn related_knowledge(
        &mut self,
        project: &str,
        session_id: &str,
        digest: &str,
        until: &str,
    ) -> Result<(String, HashMap<String, String>)> {
        let mut entries: Vec<(String, String, HashSet<String>)> = Vec::new();
        for label in KNOWLEDGE_LABELS {
            let rows = self.store.all(
                &owned_knowledge(label),
                &json!({ "project": project, "until": until }),
            )?;
            for row in &rows {
                let (Some(id), Some(text)) = (value_str(row, "id"), value_str(row, "text")) else {
                    continue;
                };
                let is_own = id.split('/').nth(1) == Some(session_id);
                if !is_own && !value_bool(row, "standing").unwrap_or(false) {
                    let words = content_words(&text);
                    entries.push((id, text, words));
                }
            }
        }
        let mut frequency: HashMap<&str, usize> = HashMap::new();
        for word in entries.iter().flat_map(|(_, _, words)| words) {
            *frequency.entry(word).or_default() += 1;
        }
        let total = entries.len() as f64;
        let weight = |word: &String| (1.0 + total / frequency[word.as_str()] as f64).ln();
        let seen = content_words(digest);
        let mut ranked: Vec<(f64, &str, &str)> = entries
            .iter()
            .filter_map(|(id, text, words)| {
                let shared: Vec<&String> = words.intersection(&seen).collect();
                if shared.len() < 2 {
                    return None;
                }
                let all: f64 = words.iter().map(weight).sum();
                let shared: f64 = shared.into_iter().map(weight).sum();
                Some((shared * shared / all, id.as_str(), text.as_str()))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(b.1)));
        ranked.truncate(MAX_RELATED);
        if ranked.is_empty() {
            return Ok(Default::default());
        }
        let mut block = String::from("\nEXISTING KNOWLEDGE\n");
        let mut keys = HashMap::new();
        for (index, (_, id, text)) in ranked.into_iter().enumerate() {
            let key = format!("K{}", index + 1);
            block.push_str(&format!("- {key}: {}\n", collapse(text, 240)));
            keys.insert(key, id.to_string());
        }
        Ok((block, keys))
    }

    fn session_owns_open(&mut self, session_id: &str, id: &str) -> Result<bool> {
        for label in KNOWLEDGE_LABELS {
            let row = self.store.one(
                &format!(
                    "MATCH (n:{label} {{id: $id}})-[:IN_SESSION]->(:Session {{id: $session}})
                     WHERE n.closedAt IS NULL
                       AND NOT EXISTS {{ MATCH (n)-[:STANDING_IN]->(:Project) }}
                     RETURN n.id AS id"
                ),
                &json!({ "id": id, "session": session_id }),
            )?;
            if row.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub async fn reflect(&mut self, input: ReflectInput) -> Result<Reflection> {
        let Some(seed) = self.prepare_reflection(&input)? else {
            let seq = self.next_seq(&input.session_id)?;
            return Ok(Reflection {
                reusable: false,
                why: "no model configured".into(),
                written: Written::default(),
                episode: format!("{}/reflect/{}", input.session_id, seq),
            });
        };
        let material = seed.extract().await?;
        self.finish_reflection(material)
    }
}

/// Regexes for statements that describe only the moment at which the session
/// ended: PR/branch status, commit SHAs, session-end narration, or temporary
/// keep-warm loops. Such claims stop being true as soon as the next turn lands.
fn transient_snapshot(text: &str) -> bool {
    static PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        [
            r"\bat (?:the )?end of (?:this|the) session\b",
            r"\bby the end of (?:this|the) session\b",
            r"\b(?:this|the) (?:session|turn) (?:ended|is|was|has)\b",
            r"\bin (?:this|the current) session\b",
            r"\b(?:pr|pull request)\s*#?\d+\b[^.]{0,100}\b(?:open|unmerged|merged|closed|draft|ready)\b",
            r"\b(?:open and unmerged|still unmerged|was merged|has been merged)\b",
            r"\b(?:main|master|head)\b[^.]{0,30}\bat commit\b[^.]{0,20}\b[0-9a-f]{7,40}\b",
            r"\bcommit\s+[0-9a-f]{7,40}\b",
            r"\bbranch\s+\S+\b[^.]{0,60}\b(?:open|unmerged|merged|closed|was|is)\b",
            r"\bkeep[- ]warm (?:check|timer|loop|task)\b",
            r"\bfor the next \d+ ?(?:minutes?|hours?|seconds?)\b",
        ]
        .iter()
        .map(|pattern| Regex::new(pattern).expect("valid transient regex"))
        .collect()
    });
    let lower = text.to_lowercase();
    PATTERNS.iter().any(|pattern| pattern.is_match(&lower))
}

fn deserialize_seq<'de, D>(deserializer: D) -> std::result::Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Value::deserialize(deserializer)? {
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|value| value.is_finite())
                .map(|value| value as i64)
        }),
        Value::String(text) => text.trim().trim_start_matches('#').parse::<i64>().ok(),
        _ => None,
    })
}

fn derived_id(prefix: &str, session_id: &str, seq: i64, text: &str) -> String {
    format!(
        "{prefix}/{session_id}/{seq}/{}",
        slice_chars(&slug(text), 24)
    )
}

/// Whether a fact is about a repository other than the session's project. A session
/// in no project has no other: whatever repository it worked on is its subject.
fn is_external(repository: Option<&str>, project: &Project) -> bool {
    if project.id.is_empty() || project.id == DEFAULT_PROJECT {
        return false;
    }
    let base = |value: &str| {
        let value = value.trim().trim_end_matches('/').trim_end_matches(".git");
        value.rsplit('/').next().unwrap_or(value).to_lowercase()
    };
    match repository.map(base).as_deref() {
        None | Some("" | "null" | "none" | "this" | "current") => false,
        Some(other) => other != base(&project.name) && other != base(&project.id),
    }
}

fn deserialize_items<'de, D, T, F>(
    deserializer: D,
    from_text: F,
) -> std::result::Result<Option<Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: serde::de::DeserializeOwned,
    F: Fn(String) -> T,
{
    let value = Value::deserialize(deserializer)?;
    let item = |value: Value| -> std::result::Result<T, D::Error> {
        match value {
            Value::String(text) => Ok(from_text(text)),
            Value::Object(_) => {
                serde_json::from_value(value).map_err(<D::Error as serde::de::Error>::custom)
            }
            other => Ok(from_text(string_from_value(other))),
        }
    };
    match value {
        Value::Null => Ok(None),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item_value in items {
                out.push(item(item_value)?);
            }
            Ok(Some(out))
        }
        other => Ok(Some(vec![item(other)?])),
    }
}

fn deserialize_procedures<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<ExtractedProcedure>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_items(deserializer, |title| ExtractedProcedure {
        title,
        ..Default::default()
    })
}

fn deserialize_doctrines<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<ExtractedDoctrine>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_items(deserializer, |text| ExtractedDoctrine {
        text,
        ..Default::default()
    })
}

fn deserialize_facts<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<ExtractedFact>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_items(deserializer, |text| ExtractedFact {
        text,
        ..Default::default()
    })
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct Extraction {
    #[serde(default, deserialize_with = "deserialize_bool")]
    reusable: bool,
    #[serde(default, deserialize_with = "deserialize_option_string")]
    why: Option<String>,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    retires: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_procedures")]
    procedures: Option<Vec<ExtractedProcedure>>,
    #[serde(default, deserialize_with = "deserialize_doctrines")]
    doctrines: Option<Vec<ExtractedDoctrine>>,
    #[serde(default, deserialize_with = "deserialize_facts")]
    facts: Option<Vec<ExtractedFact>>,
}

#[derive(Debug, Deserialize, Default)]
struct ExtractedProcedure {
    #[serde(default, deserialize_with = "deserialize_string")]
    title: String,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    steps: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    caveats: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    about: Vec<String>,
    /// As on a fact.
    #[serde(default, deserialize_with = "deserialize_option_string")]
    repository: Option<String>,
    #[serde(default, deserialize_with = "deserialize_seq")]
    seq: Option<i64>,
    #[serde(skip)]
    embedding: Option<Vector>,
}

#[derive(Debug, Deserialize, Default)]
struct ExtractedDoctrine {
    #[serde(default, deserialize_with = "deserialize_string")]
    text: String,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    about: Vec<String>,
    /// As on a fact.
    #[serde(default, deserialize_with = "deserialize_option_string")]
    repository: Option<String>,
    #[serde(default, deserialize_with = "deserialize_seq")]
    seq: Option<i64>,
    #[serde(skip)]
    embedding: Option<Vector>,
}

#[derive(Debug, Deserialize, Default)]
struct ExtractedFact {
    #[serde(default, deserialize_with = "deserialize_string")]
    text: String,
    #[serde(default, deserialize_with = "deserialize_option_string")]
    slot: Option<String>,
    #[serde(default, deserialize_with = "deserialize_string_vec")]
    about: Vec<String>,
    #[serde(
        default,
        rename = "validFrom",
        deserialize_with = "deserialize_option_string"
    )]
    valid_from: Option<String>,
    /// The repository the fact is about, when it is not the session's project.
    #[serde(default, deserialize_with = "deserialize_option_string")]
    repository: Option<String>,
    #[serde(default, deserialize_with = "deserialize_seq")]
    seq: Option<i64>,
    #[serde(skip)]
    embedding: Option<Vector>,
}

const EXTRACT_SYSTEM: &str = r#"You keep an agent's long-term memory across coding and operations sessions. You are shown a session's event log and asked whether anything in it is worth keeping for a future session in this workspace or elsewhere.

Be strict. Most sessions teach nothing reusable; say so. The valuable thing is almost never a one-off output — it is the method, project convention, preference, pitfall or command that worked, including its caveats, so a later session can reuse it instead of rediscovering it.

Reply with JSON only:
{
  "reusable": boolean,
  "why": "one sentence",
  "retires": ["id from SESSION CLAIMS or key from EXISTING KNOWLEDGE that no longer holds"],
  "procedures": [{"title": "...", "steps": ["..."], "caveats": ["..."], "repository": null, "about": ["entity/key"], "seq": 12}],
  "doctrines": [{"text": "a durable heuristic or preference", "repository": null, "about": ["entity/key"], "seq": 12}],
  "facts": [{"text": "a stable fact about the project or workflow", "slot": "optional/slot/key", "repository": null, "about": ["entity/key"], "seq": 12}]
}

Each item's "seq" is the `#<seq>` number of the digest line that supports it. Use a real line number from TRANSCRIPT; leave it out if none directly supports the claim.

Do not record transient state: open, unmerged, merged or closed PR status, branch names, commit SHAs, "at the end of this session", session or turn status, temporary processes, keep-warm loops or timers. Keep only durable facts, conventions, methods and pitfalls that will still be true in a future session. If a claim in SESSION CLAIMS no longer holds after what happened later in the session, list its id in "retires" instead of leaving it standing.

EXISTING KNOWLEDGE is what earlier sessions recorded. Do not repeat an entry that still holds. When this session's log directly shows that one is now false (the code it describes was changed, the value was replaced, it was found to be wrong), list its key, such as "K3", in "retires", and record what holds now as a new item if it is worth keeping. An entry that is only unmentioned, unverified or narrower stays: leave it out of "retires".

PROJECT is the repository this session worked in. Logs also show other repositories: cloned dependencies, prior art, research, web pages, sibling checkouts. For a fact, procedure or doctrine about one of those, set "repository" to its name; never state it as one about PROJECT. That includes what a ticket, note or document read during the session says about another repository. If the log does not show which repository a file or crate belongs to, leave the fact out. When PROJECT is "general" the session ran outside any repository: name the repository in the text itself.

Use a "slot" for a value that can change, such as a port, a path or a status. When a fact updates one of the KNOWN SLOTS, reuse that slot key exactly, so the old value is closed.

Entity keys look like "project/homelab", "tool/cargo", "file/src/main.rs", "concept/deploy-flow". Never invent commands, paths or measurements that the log does not show."#;

#[cfg(test)]
mod extraction_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extraction_accepts_lenient_model_shapes() {
        let value = json!({
            "reusable": "yes",
            "why": 1.5,
            "procedures": ["run the tests"],
            "doctrines": ["prefer small commits"],
            "facts": [{"text": 42, "slot": 1.11, "validFrom": 2}]
        });
        let extraction: Extraction = serde_json::from_value(value).unwrap();
        assert!(extraction.reusable);
        assert_eq!(extraction.why.as_deref(), Some("1.5"));
        assert_eq!(extraction.procedures.unwrap()[0].title, "run the tests");
        assert_eq!(
            extraction.doctrines.unwrap()[0].text,
            "prefer small commits"
        );
        let fact = &extraction.facts.unwrap()[0];
        assert_eq!(fact.text, "42");
        assert_eq!(fact.slot.as_deref(), Some("1.11"));
        assert_eq!(fact.valid_from.as_deref(), Some("2"));
        assert_eq!(fact.seq, None);
    }

    #[test]
    fn transient_snapshots_are_not_durable_facts() {
        assert!(transient_snapshot(
            "At the end of this session PR #2 on branch feat/standing-rules was open and unmerged, main was at commit 1518755"
        ));
        assert!(transient_snapshot(
            "A 30-minute keep-warm check runs while the session is open"
        ));
        assert!(!transient_snapshot(
            "Run `just check` before opening a PR for the homelab repo"
        ));
    }

    #[test]
    fn extraction_rejects_false_strings() {
        let extraction: Extraction = serde_json::from_value(json!({"reusable": "no"})).unwrap();
        assert!(!extraction.reusable);
    }
}
