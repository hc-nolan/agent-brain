use super::relations::Relative;
use super::*;

const RRF_K: i64 = 60;

/// Episodes are long and numeric; they pool to the middle of the similarity space.
const EPISODE_FLOOR: f64 = 0.6;
/// How much worse than the best episode a sibling may score and still be shown.
const EPISODE_MARGIN: f64 = 0.05;
const MAX_BLOCK_CHARS: usize = 1600;
const DERIVED_WEIGHT: f64 = 1.6;
/// How much closer to the query a linked project's knowledge must be to rank level
/// with the project's own.
const LINKED_MARGIN: f64 = 0.05;
/// An entity linked to more than this says too little to recall everything about it.
const HUB_DEGREE: i64 = 40;
const MAX_QUERY_ENTITIES: usize = 6;

impl Brain {
    // ---- recall -----------------------------------------------------------

    /// What do I already know about this? Entity-anchored traversal, full-text
    /// search over the transcript, and (with an embedder) vector search over
    /// derived knowledge, fused by reciprocal rank.
    pub async fn recall(&mut self, input: RecallInput) -> Result<Recall> {
        self.recall_excluding(input, &[]).await
    }

    /// Recall that leaves out what the agent already has in its context: `known` are
    /// node ids, and a note's episode and log row repeat it, so those go too.
    pub(crate) async fn recall_excluding(
        &mut self,
        input: RecallInput,
        known: &[String],
    ) -> Result<Recall> {
        let known_ids: HashSet<&str> = known.iter().map(String::as_str).collect();
        let known_notes: HashSet<String> =
            known.iter().filter_map(|id| note_citation(id)).collect();
        let is_known = |id: Option<&str>, citation: &str| {
            id.is_some_and(|id| known_ids.contains(id)) || known_notes.contains(citation)
        };
        let limit = input.limit.unwrap_or(6);
        let mode = input.mode.unwrap_or_default();
        let use_graph = mode != RecallMode::Transcript;
        let use_entities = use_graph && mode != RecallMode::Vector;
        let use_transcript = matches!(mode, RecallMode::Both | RecallMode::Transcript);
        let mut ranked = Ranked::default();
        let project_filter: Option<String> = if input.project.is_some() || input.cwd.is_some() {
            Some(
                self.find_project(input.project.as_deref(), input.cwd.as_deref())?
                    .id,
            )
        } else {
            None
        };
        // Linked projects lend what they concluded, not their logs or episodes.
        let relatives = match &project_filter {
            Some(project) if use_graph => self.relatives(project)?,
            _ => Vec::new(),
        };
        let session_projects: HashMap<String, String> = self
            .transcripts
            .sessions()?
            .into_iter()
            .filter_map(|row| Some((row.id, row.project?)))
            .collect();
        let in_project = |session: Option<&str>| match &project_filter {
            None => true,
            Some(project) => {
                session.and_then(|session| session_projects.get(session)) == Some(project)
            }
        };
        let query_ok = input
            .query
            .as_ref()
            .is_some_and(|query| query.trim().chars().count() > 2);

        // 1. entities the caller named (or that the situation mentions). A mention
        //    is a weaker signal than a name: those hits start below the best direct
        //    matches, filling spare room and lifting what another arm also found.
        let named = self.entity_keys(&input.entities);
        let mut mentioned = Vec::new();
        if use_entities
            && query_ok
            && let Some(query) = &input.query
        {
            mentioned = self.query_entities(query)?;
            mentioned.retain(|key| !named.contains(key));
        }
        for (entity_keys, first_rank) in [(named, 0), (mentioned, limit)] {
            if !use_entities || entity_keys.is_empty() {
                continue;
            }
            let own = (project_filter.as_deref(), None, first_rank);
            let linked = relatives.iter().map(|relative| {
                let origin = Some(relative.origin.as_str());
                (Some(relative.id.as_str()), origin, first_rank + limit)
            });
            for (project, origin, first_rank) in std::iter::once(own).chain(linked) {
                let rows = self.store.all(
                    RECALL_BY_ENTITY,
                    &json!({
                        "keys": entity_keys,
                        "project": project,
                        "limit": (limit * 2) as i64,
                    }),
                )?;
                let mut rank = first_rank as i64;
                for row in &rows {
                    let text = value_str(row, "text").unwrap_or_default();
                    let id = value_str(row, "id");
                    let kind = normalize_kind(&value_str(row, "kind").unwrap_or_default());
                    let citation =
                        cite(value_str(row, "session").as_deref(), value_i64(row, "seq"));
                    if text.is_empty()
                        || is_known(id.as_deref(), &citation)
                        || (origin.is_some() && kind == "episode")
                    {
                        continue;
                    }
                    ranked.bump(
                        Pointer {
                            kind,
                            text,
                            citation,
                            score: 0.0,
                            via: Some("entity".into()),
                            id,
                            steps: value_strings(row, "steps"),
                            caveats: value_strings(row, "caveats"),
                            origin: origin.map(String::from),
                        },
                        rank,
                    );
                    rank += 1;
                }
            }
        }

        // 2. the turn a question names, if it names one.
        //    "What happened in week 19" turns on a number, and a number is exactly
        //    what an embedding flattens: measured with bge-small, the right week's
        //    digest scores 0.70 against the question and a different week's 0.64, so
        //    the vector top-k lands on an arbitrary week. The episode already stores
        //    `seq`, so recall matches the identifier directly instead of asking
        //    cosine to rediscover it.
        if use_graph && let Some(query) = &input.query {
            let turns: Vec<i64> = TURN_RE
                .captures_iter(query)
                .filter_map(|captures| captures.get(1)?.as_str().parse::<i64>().ok())
                .collect();
            if !turns.is_empty() {
                let rows = self.store.all(
                        r#"MATCH (e:Episode)
                         WHERE e.turn IN $turns AND ($session IS NULL OR e.session = $session)
                         RETURN e.text AS text, e.id AS id, e.session AS session, e.seq AS seq, e.turn AS turn
                         ORDER BY e.turn"#,
                        &json!({ "turns": turns, "session": input.session }),
                    )?;
                // A named turn is not a guess to be fused with other guesses: the caller
                // said which turn it means, so that turn goes first and the rest of the
                // block answers around it. Rank 1-RRF_K puts it at the head of the fusion
                // without a special case in the sort.
                for row in &rows {
                    let text = value_str(row, "text").unwrap_or_default();
                    if text.is_empty() {
                        continue;
                    }
                    let session = value_str(row, "session");
                    if !in_project(session.as_deref()) {
                        continue;
                    }
                    let seq = value_i64(row, "seq");
                    ranked.bump(
                        Pointer {
                            kind: "episode".into(),
                            text,
                            citation: cite(session.as_deref(), seq),
                            score: 0.0,
                            via: Some("entity".into()),
                            id: value_str(row, "id"),
                            steps: None,
                            caveats: None,
                            origin: None,
                        },
                        1 - RRF_K,
                    );
                }
            }
        }

        // 3. full text over the transcript
        if use_transcript
            && query_ok
            && let Some(query) = &input.query
        {
            // Recall gets a sentence about a situation, not a search box: match on any
            // term and let bm25 rank the rows that share several.
            let found = self.transcripts.search(
                query,
                &SearchOptions {
                    limit: Some(limit * 2),
                    session: input.session.clone(),
                    project: project_filter.clone(),
                    any_term: true,
                    open_only: true,
                },
            )?;
            // A note one project's session wrote for another is not this one's.
            let elsewhere = match &project_filter {
                Some(project) => self.notes_owned_elsewhere(project)?,
                None => HashSet::new(),
            };
            let unknown = found.iter().filter(|row| {
                let citation = format!("{}#{}", row.session, row.seq);
                !is_known(None, &citation) && !elsewhere.contains(&citation)
            });
            for (index, row) in unknown.enumerate() {
                let text = if !row.snippet.is_empty() {
                    row.snippet.clone()
                } else {
                    row.text.clone()
                };
                ranked.bump(
                    Pointer {
                        kind: "transcript".into(),
                        text,
                        citation: format!("{}#{}", row.session, row.seq),
                        score: 0.0,
                        via: Some("transcript".into()),
                        id: None,
                        steps: None,
                        caveats: None,
                        origin: None,
                    },
                    index as i64,
                );
            }
        }

        // 4. vectors over derived knowledge, when an embedder is configured
        if use_graph && self.embedder.is_some() && query_ok {
            let embedder = self.embedder.clone().unwrap();
            let query = input.query.clone().unwrap();
            if let Ok((derived, episodes)) = self
                .vector_pointers(
                    &embedder,
                    &query,
                    limit + known.len(),
                    input.session.as_deref(),
                    project_filter.as_deref(),
                    &relatives,
                )
                .await
            {
                // Beliefs and episodes are ranked apart: their scores are not on one scale.
                for pointers in [derived, episodes] {
                    let unknown = pointers
                        .into_iter()
                        .filter(|pointer| !is_known(pointer.id.as_deref(), &pointer.citation));
                    for (index, pointer) in unknown.enumerate() {
                        ranked.bump(pointer, index as i64);
                    }
                }
            }
            // Vector recall is an optimisation, never a requirement: a missing index
            // or a broken embedder must not break a recall that FTS can serve.
        }

        ranked.pointers.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        drop_paraphrases(&mut ranked.pointers);
        ranked.pointers.truncate(limit);
        let block = render_block(&ranked.pointers);
        let approx_tokens = block.chars().count().div_ceil(4);
        Ok(Recall {
            pointers: ranked.pointers,
            block,
            approx_tokens,
        })
    }

    /// Citations of notes written in `project`'s sessions that another project owns.
    fn notes_owned_elsewhere(&mut self, project: &str) -> Result<HashSet<String>> {
        let mut citations = HashSet::new();
        for label in KNOWLEDGE_LABELS {
            let rows = self.store.all(
                &format!(
                    "MATCH (s:Session {{project: $project}})<-[:IN_SESSION]-(n:{label})-[:IN_PROJECT]->(p:Project)
                     WHERE p.id <> $project
                     RETURN n.id AS id"
                ),
                &json!({ "project": project }),
            )?;
            citations.extend(
                rows.iter()
                    .filter_map(|row| note_citation(&value_str(row, "id")?)),
            );
        }
        Ok(citations)
    }

    /// Known entities the query mentions, the most specific names first.
    fn query_entities(&mut self, query: &str) -> Result<Vec<String>> {
        let rows = self.store.all(
            "MATCH (e:Entity)<-[:ABOUT|MENTIONS]-(n) RETURN e.key AS key, count(n) AS degree",
            &json!({}),
        )?;
        let mut keys: Vec<String> = rows
            .iter()
            .filter(|row| value_i64(row, "degree").is_some_and(|degree| degree <= HUB_DEGREE))
            .filter_map(|row| value_str(row, "key"))
            .filter(|key| mentions_entity(query, key))
            .collect();
        keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        keys.truncate(MAX_QUERY_ENTITIES);
        Ok(keys)
    }

    /// Facts, procedures and doctrines nearest the query in one ranking, best first,
    /// then the episodes. One embedder scored all three kinds, so the best procedure
    /// competes with the best fact instead of queueing behind every fact.
    async fn vector_pointers(
        &mut self,
        embedder: &Arc<dyn Embedder>,
        query: &str,
        limit: usize,
        session: Option<&str>,
        project: Option<&str>,
        relatives: &[Relative],
    ) -> Result<(Vec<Pointer>, Vec<Pointer>)> {
        let vector = embedder.embed_query(query).await?;
        let k = (limit * 2) as i64;
        let mut rows: Vec<VectorRow> = Vec::new();
        for label in KNOWLEDGE_LABELS {
            let query = match project {
                Some(_) => project_knowledge(label),
                None => all_knowledge(label),
            };
            let params = json!({
                "vector": vector, "k": k, "project": project, "dim": embedder.dim() as i64,
            });
            rows.extend(self.store.all(&query, &params)?.iter().map(vector_row));
            for relative in relatives {
                let params = json!({
                    "vector": vector, "k": k, "project": relative.id, "dim": embedder.dim() as i64,
                });
                let linked = self.store.all(&project_knowledge(label), &params)?;
                rows.extend(linked.iter().map(|row| {
                    let row = vector_row(row);
                    VectorRow {
                        score: row.score - LINKED_MARGIN,
                        origin: Some(relative.origin.clone()),
                        ..row
                    }
                }));
            }
        }
        // Episodes answer "what happened in week 19", which is a continuity
        // question with no entity in it. They were unreachable by vector, so the
        // distilled tier looked useless next to raw transcripts.
        rows.extend(
            self.vector_episodes(&vector, k, session, project)
                .iter()
                .map(vector_row),
        );
        rows.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Episodes need their own bar. Measured with bge-small: a week's digest
        // scores 0.62-0.70 against the question that belongs to it and 0.49-0.64
        // against a different week - a real signal, but a narrow one, because long
        // dense text pools to the middle. The single 0.76 floor that keeps facts
        // honest therefore discarded every episode ever written, which is why the
        // graph arm looked useless next to raw transcripts.
        //
        // A neighbour below the embedder's floor is not about the query: without
        // this, every recall returns the three facts that exist, whatever was
        // asked, and the block says nothing while looking confident.
        let floor = embedder.relevance_floor();
        let best_episode = rows
            .iter()
            .filter(|row| row.kind == "Episode")
            .map(|row| row.score)
            .fold(EPISODE_FLOOR, f64::max);
        let episode_bar = EPISODE_FLOOR.max(best_episode - EPISODE_MARGIN);
        let pointers = rows
            .into_iter()
            .filter(|row| {
                let Some(text) = row.text.as_deref() else {
                    return false;
                };
                if text.is_empty() {
                    return false;
                }
                if row.kind == "Episode" {
                    row.score >= episode_bar
                } else {
                    row.score >= floor
                }
            })
            .map(|row| {
                let session = row.session.as_deref().filter(|value| !value.is_empty());
                let citation = match session {
                    Some(session) => cite(Some(session), row.seq),
                    None => row.id.clone().unwrap_or_default(),
                };
                Pointer {
                    kind: normalize_kind(&row.kind),
                    text: row.text.unwrap_or_default(),
                    citation,
                    score: 0.0,
                    via: Some("vector".into()),
                    id: row.id,
                    steps: row.steps,
                    caveats: row.caveats,
                    origin: row.origin,
                }
            })
            .partition(|pointer: &Pointer| pointer.kind != "episode");
        Ok(pointers)
    }

    /// Episode vectors, isolated from the knowledge queries: an old store has
    /// episodes without embeddings, and one empty index must not take the others
    /// down with it.
    fn vector_episodes(
        &mut self,
        vector: &Vector,
        k: i64,
        session: Option<&str>,
        project: Option<&str>,
    ) -> Vec<Value> {
        // Note and reflection episodes carry no vector, so a store may have none.
        let embedded = self.store.one(
            "MATCH (e:Episode) WHERE e.embedding IS NOT NULL RETURN e.id AS id LIMIT 1",
            &json!({}),
        );
        if matches!(embedded, Ok(None)) {
            return Vec::new();
        }
        let query = if project.is_some() {
            r#"MATCH (s:Session {project: $project})-[:HAS_EPISODE]->(e:Episode)
             WHERE e.closedAt IS NULL AND e.embedding IS NOT NULL
               AND ($session IS NULL OR e.session = $session)
             WITH e, vector.similarity.cosine(e.embedding, vector($vector, $dim, FLOAT32)) AS score
             ORDER BY score DESC LIMIT $k
             RETURN 'Episode' AS kind, e.text AS text, e.id AS id,
                    [] AS steps, [] AS caveats,
                    e.session AS session, e.seq AS seq, score"#
        } else {
            r#"MATCH (e:Episode)
             SEARCH e IN (VECTOR INDEX episode_embedding FOR $vector
                          WHERE e.closedAt IS NULL AND ($session IS NULL OR e.session = $session)
                          LIMIT $k) SCORE AS score
             RETURN 'Episode' AS kind, e.text AS text, e.id AS id,
                    [] AS steps, [] AS caveats,
                    e.session AS session, e.seq AS seq, score"#
        };
        match self.store.all(
            query,
            &json!({
                "vector": vector, "k": k, "session": session,
                "project": project, "dim": vector.len() as i64,
            }),
        ) {
            Ok(rows) => rows,
            Err(error) => {
                eprintln!("agent-brain recall: episode vector search skipped: {error}");
                Vec::new()
            }
        }
    }
}

#[derive(Default)]
struct Ranked {
    pointers: Vec<Pointer>,
    index: HashMap<String, usize>,
}

impl Ranked {
    fn bump(&mut self, pointer: Pointer, rank: i64) {
        let key = format!(
            "{}:{}:{}",
            pointer.kind,
            pointer.id.as_deref().unwrap_or(&pointer.citation),
            slice_chars(&pointer.text, 40)
        );
        // A procedure or a doctrine is the distilled form of what several log lines
        // only instance; let it outrank the raw rows at equal rank. An episode is
        // context — useful, but not a belief — so it sits between the two.
        let weight = match pointer.kind.as_str() {
            "transcript" => 1.0,
            "episode" => 1.2,
            _ => DERIVED_WEIGHT,
        };
        let gain = weight / (RRF_K + rank) as f64;
        if let Some(&at) = self.index.get(&key) {
            let held = &mut self.pointers[at];
            // Two arms agreeing must not lift a linked project's entry over the
            // project's own, so it counts once.
            if held.origin.is_some() {
                held.score = held.score.max(gain);
            } else {
                held.score += gain;
            }
        } else {
            self.index.insert(key, self.pointers.len());
            self.pointers.push(Pointer {
                score: gain,
                ..pointer
            });
        }
    }
}

struct VectorRow {
    kind: String,
    text: Option<String>,
    id: Option<String>,
    steps: Option<Vec<String>>,
    caveats: Option<Vec<String>>,
    session: Option<String>,
    seq: Option<i64>,
    score: f64,
    origin: Option<String>,
}

fn vector_row(row: &Value) -> VectorRow {
    VectorRow {
        kind: value_str(row, "kind").unwrap_or_default(),
        text: value_str(row, "text"),
        id: value_str(row, "id"),
        steps: value_strings(row, "steps"),
        caveats: value_strings(row, "caveats"),
        session: value_str(row, "session"),
        seq: value_i64(row, "seq"),
        score: value_f64(row, "score").unwrap_or(0.0),
        origin: None,
    }
}

/// Keep the best of several wordings of one belief; the rest only spend budget.
/// The project's own wording stands over a linked project's, whichever ranks first.
fn drop_paraphrases(pointers: &mut Vec<Pointer>) {
    let is_log = |pointer: &Pointer| pointer.kind == "transcript" || pointer.kind == "episode";
    let own: Vec<String> = pointers
        .iter()
        .filter(|pointer| pointer.origin.is_none() && !is_log(pointer))
        .map(|pointer| pointer.text.clone())
        .collect();
    let mut kept: Vec<String> = Vec::new();
    pointers.retain(|pointer| {
        if is_log(pointer) {
            return true;
        }
        let text = &pointer.text;
        let is_outdone = pointer.origin.is_some()
            && own
                .iter()
                .any(|own| line_shape(own) == line_shape(text) || is_paraphrase(own, text));
        let repeat = is_outdone || kept.iter().any(|kept| is_paraphrase(kept, text));
        if !repeat {
            kept.push(text.clone());
        }
        !repeat
    });
}

/// What the block treats as one memory: the opening words, whatever the numbers.
/// FTS highlights its matches with brackets, so those do not count either.
fn line_shape(text: &str) -> String {
    let plain = collapse(text, 260).to_lowercase().replace(['[', ']'], "");
    slice_chars(&digit_runs_to_hash(&plain), 80)
}

fn normalize_kind(label: &str) -> String {
    match label.to_lowercase().as_str() {
        "procedure" => "procedure".into(),
        "doctrine" => "doctrine".into(),
        "episode" | "session" => "episode".into(),
        _ => "fact".into(),
    }
}

fn cite(session: Option<&str>, seq: Option<i64>) -> String {
    let Some(session) = session.filter(|value| !value.is_empty()) else {
        return String::new();
    };
    match seq {
        None => session.to_string(),
        Some(seq) => format!("{session}#{seq}"),
    }
}

/// Where a note's log row and episode are: `fact/<session>/<seq>`, and nothing
/// after it. A reflected node has a slug too, and shares its citation with siblings.
fn note_citation(id: &str) -> Option<String> {
    let rest = ["fact/", "proc/", "doc/"]
        .iter()
        .find_map(|prefix| id.strip_prefix(prefix))?;
    let (session, seq) = rest.rsplit_once('/')?;
    let seq: i64 = seq.parse().ok()?;
    Some(cite(Some(session), Some(seq)))
}

fn render_block(pointers: &[Pointer]) -> String {
    if pointers.is_empty() {
        return String::new();
    }
    let mut lines: Vec<String> = vec!["[MEMORY]".into()];
    let mut seen: HashSet<String> = HashSet::new();
    // A method beats its instances: when the brain has a procedure or a fact, one
    // example row is context and four are clutter that pushes the caveats out of
    // the block.
    let has_knowledge = pointers
        .iter()
        .any(|pointer| pointer.kind != "transcript" && pointer.kind != "episode");
    let mut examples = if has_knowledge { 1usize } else { 3usize };
    let mut used = 0usize;
    for pointer in pointers {
        // Collapse near-identical rows: repeated tool output with different counts
        // is one memory, and a block of five of them teaches nothing.
        let shape = line_shape(&pointer.text);
        if seen.contains(&shape) {
            continue;
        }
        if pointer.kind == "transcript" {
            if examples == 0 {
                continue;
            }
            examples -= 1;
        }
        seen.insert(shape);
        let label = if pointer.kind == "transcript" {
            "log"
        } else {
            pointer.kind.as_str()
        };
        let detail = knowledge_line(
            &pointer.text,
            pointer.steps.as_deref().unwrap_or_default(),
            pointer.caveats.as_deref().unwrap_or_default(),
        );
        // A procedure's steps are the value: give them room the log does not need.
        let room = match pointer.kind.as_str() {
            "transcript" => 200,
            "procedure" => 900,
            _ => 460,
        };
        let citation = if pointer.citation.is_empty() {
            String::new()
        } else {
            format!(" ({})", pointer.citation)
        };
        let origin = match &pointer.origin {
            Some(origin) => format!(" [{origin}]"),
            None => String::new(),
        };
        let line = format!("- {label}{origin}: {}{citation}", collapse(&detail, room));
        let line_len = line.chars().count();
        if used + line_len > MAX_BLOCK_CHARS {
            break;
        }
        used += line_len + 1;
        lines.push(line);
    }
    if lines.len() > 1 {
        lines.join("\n")
    } else {
        String::new()
    }
}

/// Matches "turn 12", "step #3" and "iteration 4".
static TURN_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?i)(?:turn|step|iteration)\s*#?\s*([0-9]{1,4})\b").unwrap()
});
