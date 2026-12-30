//! The graph schema, as Cypher.
//!
//! The model is deliberately small: every node is an atomic thing a session
//! produced, and every derived node carries `(:FROM)->(:Episode)`, so any claim
//! can be walked back to verbatim turns in the transcript store (L2).

pub const SCHEMA_VERSION: i64 = 4;

/// Uniqueness constraints make every write a MERGE on a stable key.
pub const CONSTRAINTS: &[&str] = &[
    "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
    "CREATE CONSTRAINT session_id IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT episode_id IF NOT EXISTS FOR (ep:Episode) REQUIRE ep.id IS UNIQUE",
    "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (f:Fact) REQUIRE f.id IS UNIQUE",
    "CREATE CONSTRAINT procedure_id IF NOT EXISTS FOR (p:Procedure) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT doctrine_id IF NOT EXISTS FOR (d:Doctrine) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT project_id IF NOT EXISTS FOR (p:Project) REQUIRE p.id IS UNIQUE",
    "CREATE INDEX fact_slot IF NOT EXISTS FOR (f:Fact) ON (f.slot)",
    "CREATE INDEX episode_session IF NOT EXISTS FOR (ep:Episode) ON (ep.session)",
];

/// Vector indexes, one per embedded label. Relate fixes the dimension at index
/// creation, so a brain is pinned to the embedder it was built with — which is
/// why the embedder id is recorded in the `:Meta` node.
pub fn vector_indexes(dim: u32) -> Vec<String> {
    vec![
        format!(
            "CREATE VECTOR INDEX fact_embedding IF NOT EXISTS
               FOR (f:Fact) ON (f.embedding) WITH [f.closedAt]
               OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        format!(
            "CREATE VECTOR INDEX procedure_embedding IF NOT EXISTS
               FOR (p:Procedure) ON (p.embedding) WITH [p.closedAt]
               OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        format!(
            "CREATE VECTOR INDEX doctrine_embedding IF NOT EXISTS
               FOR (d:Doctrine) ON (d.embedding) WITH [d.closedAt]
               OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        // Episodes were reachable only through the entities they mention, so a
        // question with no unit or hex in it could not see them at all.
        format!(
            "CREATE VECTOR INDEX episode_embedding IF NOT EXISTS
               FOR (e:Episode) ON (e.embedding) WITH [e.closedAt]
               OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
        ),
    ]
}

/// The indexes [`vector_indexes`] creates, dropped when a store changes embedder.
pub const DROP_VECTOR_INDEXES: &[&str] = &[
    "DROP INDEX fact_embedding IF EXISTS",
    "DROP INDEX procedure_embedding IF EXISTS",
    "DROP INDEX doctrine_embedding IF EXISTS",
    "DROP INDEX episode_embedding IF EXISTS",
];

/// Replace vectors by node id, one statement per embedded label.
pub fn set_embeddings(label: &str) -> String {
    format!(
        "UNWIND $rows AS r
         MATCH (n:{label} {{id: r.id}})
         SET n.embedding = vector(r.embedding, $dim, FLOAT32)"
    )
}

/// A session exists as soon as anything is written to it, linked to the
/// workspace/project it happened in. `general` is the fallback when no project
/// context is available.
pub const ENSURE_SESSION: &str = "
MERGE (p:Project {id: $project})
  ON CREATE SET p.name = coalesce($projectName, $project),
                p.root = coalesce($root, '')
  ON MATCH SET p.name = coalesce(p.name, $projectName),
               p.root = CASE WHEN $root IS NULL OR $root = '' THEN p.root ELSE $root END
MERGE (s:Session {id: $id})
  ON CREATE SET s.startedAt = datetime($at),
                s.agent = $agent,
                s.project = $project,
                s.projectName = $projectName,
                s.cwd = $cwd,
                s.branch = $branch
  ON MATCH SET s.agent = coalesce(s.agent, $agent),
               s.project = coalesce(s.project, $project),
               s.projectName = coalesce(s.projectName, $projectName),
               s.cwd = coalesce(s.cwd, $cwd),
               s.branch = coalesce(s.branch, $branch)
WITH p, s
MERGE (s)-[:IN_PROJECT]->(p)";

pub const END_SESSION: &str = "
MATCH (s:Session {id: $id})
SET s.endedAt = datetime($at),
    s.summary = coalesce($summary, s.summary),
    s.turns = coalesce($turns, s.turns)";

pub const WRITE_EPISODE: &str = "
MERGE (ep:Episode {id: $episode.id})
  ON CREATE SET ep.session = $episode.session,
                ep.kind = $episode.kind,
                ep.at = datetime($episode.at),
                ep.text = $episode.text,
                ep.seq = $episode.seq,
                ep.turn = $episode.turn,
                ep.embedding = CASE WHEN $episode.embedding IS NULL THEN NULL ELSE vector($episode.embedding, $dim, FLOAT32) END
  ON MATCH SET ep.text = $episode.text,
               ep.turn = coalesce($episode.turn, ep.turn),
               ep.seq = coalesce($episode.seq, ep.seq),
               ep.embedding = CASE WHEN $episode.embedding IS NULL THEN ep.embedding ELSE vector($episode.embedding, $dim, FLOAT32) END
WITH ep
MERGE (s:Session {id: $episode.session})
MERGE (s)-[:HAS_EPISODE]->(ep)
WITH ep
UNWIND $mentions AS m
  MERGE (e:Entity {key: m.key})
    ON CREATE SET e.name = m.name, e.kind = m.kind
  MERGE (ep)-[:MENTIONS]->(e)";

/// Facts: cheap tier, expected to be superseded.
pub const WRITE_FACTS: &str = "
UNWIND $facts AS f
MATCH (ep:Episode {id: $episodeId})
MERGE (x:Fact {id: f.id})
  ON CREATE SET x.text = f.text,
                x.slot = f.slot,
                x.validFrom = CASE WHEN f.validFrom IS NULL THEN NULL ELSE datetime(f.validFrom) END,
                x.recordedAt = datetime($at),
                x.embedding = CASE WHEN f.embedding IS NULL THEN NULL ELSE vector(f.embedding, $dim, FLOAT32) END
MERGE (x)-[:FROM]->(ep)
WITH x, f
UNWIND f.about AS key
  MATCH (e:Entity {key: key})
  MERGE (x)-[:ABOUT]->(e)";

/// Procedures: the durable tier. "How to derive it", not "what it measured".
pub const WRITE_PROCEDURES: &str = "
UNWIND $procedures AS p
MATCH (ep:Episode {id: $episodeId})
MERGE (x:Procedure {id: p.id})
  ON CREATE SET x.title = p.title,
                x.steps = p.steps,
                x.caveats = p.caveats,
                x.recordedAt = datetime($at),
                x.embedding = CASE WHEN p.embedding IS NULL THEN NULL ELSE vector(p.embedding, $dim, FLOAT32) END
MERGE (x)-[:FROM]->(ep)
WITH x, p
UNWIND p.about AS key
  MATCH (e:Entity {key: key})
  MERGE (x)-[:ABOUT]->(e)";

/// Doctrines: heuristics with no derivation of their own; they cite what supports them.
pub const WRITE_DOCTRINES: &str = "
UNWIND $doctrines AS d
MATCH (ep:Episode {id: $episodeId})
MERGE (x:Doctrine {id: d.id})
  ON CREATE SET x.text = d.text,
                x.recordedAt = datetime($at),
                x.embedding = CASE WHEN d.embedding IS NULL THEN NULL ELSE vector(d.embedding, $dim, FLOAT32) END
MERGE (x)-[:FROM]->(ep)
WITH x, d
UNWIND d.about AS key
  MATCH (e:Entity {key: key})
  MERGE (x)-[:ABOUT]->(e)";

/// Every derived node belongs to a session. `FROM` points at the episode it was
/// derived from, which is the citation, but a fact read on its own should still
/// answer "which session did you learn this in".
pub const LINK_DERIVED: &str = "
UNWIND $links AS l
MATCH (x) WHERE coalesce(x.id, x.key) = l.id
MATCH (s:Session {id: l.session})
MERGE (x)-[:IN_SESSION]->(s)";

/// A fact, procedure or doctrine belongs to one project, by an edge of its own:
/// what a session learned need not be about where the session ran.
pub fn link_owner(label: &str) -> String {
    format!(
        "MERGE (p:Project {{id: $project}})
           ON CREATE SET p.name = $projectName, p.root = $root
         WITH p
         MATCH (n:{label} {{id: $id}})
         MERGE (n)-[:IN_PROJECT]->(p)"
    )
}

/// Knowledge with no owner takes its session's project.
pub fn backfill_owners(label: &str) -> String {
    format!(
        "MATCH (n:{label})-[:IN_SESSION]->(s:Session)
         WHERE s.project IS NOT NULL AND NOT EXISTS {{ MATCH (n)-[:IN_PROJECT]->(:Project) }}
         MERGE (p:Project {{id: s.project}})
           ON CREATE SET p.name = coalesce(s.projectName, s.project), p.root = ''
         MERGE (n)-[:IN_PROJECT]->(p)"
    )
}

/// A correction closes its predecessor and links forward. Nothing is deleted,
/// so "what did the agent believe on turn 5" stays answerable. A slot is scoped to
/// its project: two repositories may both have a `dev/port`. `$keepStanding` leaves
/// standing rules open, for writers that must not overrule a person.
pub const SUPERSEDE: &str = "
UNWIND $slots AS s
MATCH (new:Fact {id: s.id})-[:IN_PROJECT]->(p:Project)
MATCH (old:Fact)-[:IN_PROJECT]->(p)
WHERE old.slot = s.slot AND old <> new AND old.closedAt IS NULL AND old.recordedAt <= new.recordedAt
  AND NOT ($keepStanding AND EXISTS { MATCH (old)-[:STANDING_IN]->(:Project) })
SET old.validTo = new.validFrom, old.closedAt = new.recordedAt
MERGE (new)-[:SUPERSEDES]->(old)
WITH new, old
OPTIONAL MATCH (old)-[:FROM]->(oldEp:Episode {kind: 'note'})
SET oldEp.closedAt = new.recordedAt
RETURN new.id AS id, old.id AS replaced";

/// The knowledge labels: what can be retired or marked as a standing rule.
pub const KNOWLEDGE_LABELS: [&str; 3] = ["Fact", "Procedure", "Doctrine"];

/// Close a node without deleting it. A note's episode repeats the note verbatim, so
/// it closes too; a reflection's episode is shared by its siblings and stays open.
pub fn retire(label: &str) -> [String; 2] {
    [
        format!(
            "MATCH (n:{label} {{id: $id}})
             SET n.closedAt = datetime($at), n.retiredReason = $reason"
        ),
        format!(
            "MATCH (n:{label} {{id: $id}})-[:FROM]->(ep:Episode {{kind: 'note'}})
             SET ep.closedAt = datetime($at)"
        ),
    ]
}

pub fn link_replacement(old: &str, new: &str) -> String {
    format!(
        "MATCH (old:{old} {{id: $id}})
         MATCH (new:{new} {{id: $replacement}})
         MERGE (new)-[:SUPERSEDES]->(old)"
    )
}

/// What replaces a standing rule is a standing rule, or a correction would
/// silently drop the rule it corrects.
pub fn inherit_standing(old: &str, new: &str) -> String {
    format!(
        "MATCH (old:{old} {{id: $id}})-[was:STANDING_IN]->(p:Project)
         MATCH (new:{new} {{id: $replacement}})
         MERGE (new)-[now:STANDING_IN]->(p)
           ON CREATE SET now.at = was.at"
    )
}

/// A standing rule is an edge, not a flag, so a rule learned in one project can
/// stand in another.
pub fn mark_standing(label: &str) -> String {
    format!(
        "MERGE (p:Project {{id: $project}})
           ON CREATE SET p.name = $projectName, p.root = $root
         WITH p
         MATCH (n:{label} {{id: $id}})
         MERGE (n)-[r:STANDING_IN]->(p)
           ON CREATE SET r.at = datetime($at)"
    )
}

pub fn unmark_standing(label: &str) -> String {
    format!("MATCH (n:{label} {{id: $id}})-[r:STANDING_IN]->(:Project {{id: $project}}) DELETE r")
}

pub const STANDING_RULES: &str = "
MATCH (n)-[r:STANDING_IN]->(:Project {id: $project})
WHERE n.closedAt IS NULL
RETURN n.id AS id, labels(n)[0] AS kind, coalesce(n.title, n.text) AS text,
       coalesce(n.steps, []) AS steps, coalesce(n.caveats, []) AS caveats
ORDER BY r.at, n.id";

/// Open knowledge of one project, with its similarity to `$vector`. An exact scan:
/// the vector index covers every project, so its nearest `k` can all belong to
/// another repository.
pub fn project_knowledge(label: &str) -> String {
    format!(
        "MATCH (:Project {{id: $project}})<-[:IN_PROJECT]-(n:{label})
         WHERE n.closedAt IS NULL AND n.embedding IS NOT NULL
         WITH n, vector.similarity.cosine(n.embedding, vector($vector, $dim, FLOAT32)) AS score
         ORDER BY score DESC LIMIT $k
         OPTIONAL MATCH (n)-[:FROM]->(ep:Episode)
         RETURN '{label}' AS kind, coalesce(n.title, n.text) AS text, n.id AS id,
                coalesce(n.steps, []) AS steps, coalesce(n.caveats, []) AS caveats,
                ep.session AS session, ep.seq AS seq, score"
    )
}

/// The same rows from the vector index, across every project.
pub fn all_knowledge(label: &str) -> String {
    let index = label.to_lowercase();
    format!(
        "MATCH (n:{label})
         SEARCH n IN (VECTOR INDEX {index}_embedding FOR $vector WHERE n.closedAt IS NULL LIMIT $k) SCORE AS score
         OPTIONAL MATCH (n)-[:FROM]->(ep:Episode)
         RETURN '{label}' AS kind, coalesce(n.title, n.text) AS text, n.id AS id,
                coalesce(n.steps, []) AS steps, coalesce(n.caveats, []) AS caveats,
                ep.session AS session, ep.seq AS seq, score"
    )
}

/// What a new entry is compared with before it is written.
pub fn duplicate_candidates(label: &str) -> String {
    format!(
        "MATCH (:Project {{id: $project}})<-[:IN_PROJECT]-(n:{label})
         WHERE n.closedAt IS NULL
         RETURN n.id AS id, coalesce(n.title, n.text) AS text, n.slot AS slot,
                coalesce(n.steps, []) AS steps,
                EXISTS {{ MATCH (n)-[:STANDING_IN]->(:Project) }} AS standing,
                CASE WHEN $vector IS NULL OR n.embedding IS NULL THEN NULL
                     ELSE vector.similarity.cosine(n.embedding, vector($vector, $dim, FLOAT32)) END AS score"
    )
}

/// One project's open knowledge, oldest first.
/// `$until` leaves out what was recorded later; null takes all.
pub fn owned_knowledge(label: &str) -> String {
    format!(
        "MATCH (:Project {{id: $project}})<-[:IN_PROJECT]-(n:{label})
         WHERE n.closedAt IS NULL
           AND n.recordedAt <= datetime(coalesce($until, '9999-12-31T00:00:00Z'))
         RETURN n.id AS id, coalesce(n.title, n.text) AS text, n.slot AS slot,
                coalesce(n.steps, []) AS steps,
                EXISTS {{ MATCH (n)-[:STANDING_IN]->(:Project) }} AS standing
         ORDER BY n.recordedAt, n.id"
    )
}

/// [`duplicate_candidates`] for an entry that is already stored.
pub fn restatement_candidates(label: &str) -> String {
    format!(
        "MATCH (x:{label} {{id: $id}})
         MATCH (:Project {{id: $project}})<-[:IN_PROJECT]-(n:{label})
         WHERE n.closedAt IS NULL AND n.id <> $id
         RETURN n.id AS id, coalesce(n.title, n.text) AS text, n.slot AS slot,
                coalesce(n.steps, []) AS steps,
                EXISTS {{ MATCH (n)-[:STANDING_IN]->(:Project) }} AS standing,
                CASE WHEN x.embedding IS NULL OR n.embedding IS NULL THEN NULL
                     ELSE vector.similarity.cosine(n.embedding, x.embedding) END AS score"
    )
}

/// Knowledge written before its label had vectors, or while there was no embedder.
pub fn missing_embeddings(label: &str) -> String {
    format!(
        "MATCH (n:{label}) WHERE n.embedding IS NULL AND n.closedAt IS NULL
         RETURN n.id AS id, coalesce(n.title, n.text) AS text, coalesce(n.steps, []) AS steps
         LIMIT $limit"
    )
}

/// Every link between two projects, whichever kind.
pub const PROJECT_LINKS: &str = "
MATCH (a:Project)-[r:SUCCEEDS|PART_OF|RELATED]->(b:Project)
RETURN a.id AS fromId, coalesce(a.name, a.id) AS fromName, coalesce(a.root, '') AS fromRoot,
       type(r) AS type,
       b.id AS toId, coalesce(b.name, b.id) AS toName, coalesce(b.root, '') AS toRoot
ORDER BY fromName, toName, fromId, toId";

pub const UNLINK_PROJECTS: &str = "
MATCH (:Project {id: $from})-[r:SUCCEEDS|PART_OF|RELATED]-(:Project {id: $to})
DELETE r";

pub fn link_projects(edge: &str) -> String {
    format!(
        "MATCH (a:Project {{id: $from}})
         MATCH (b:Project {{id: $to}})
         MERGE (a)-[:{edge}]->(b)"
    )
}

/// One kind of project link, taken over from `$old`. A link the target already has
/// with the same project stands, and a link between the two merged projects goes.
macro_rules! move_links {
    ($left:literal, $edge:literal, $right:literal) => {
        concat!(
            "MATCH (:Project {id: $old})",
            $left,
            "[:",
            $edge,
            "]",
            $right,
            "(x:Project)
             WHERE x.id <> $project
             MATCH (p:Project {id: $project})
             WHERE NOT EXISTS { MATCH (p)-[:SUCCEEDS|PART_OF|RELATED]-(x) }
             MERGE (p)",
            $left,
            "[:",
            $edge,
            "]",
            $right,
            "(x)"
        )
    };
}

/// Move everything one project holds to another: sessions, the knowledge it
/// owns, its standing rules and its links. The emptied project goes.
pub const MOVE_PROJECT: &[&str] = &[
    "MERGE (p:Project {id: $project})
       ON CREATE SET p.name = $projectName, p.root = $root",
    "MATCH (s:Session {project: $old})-[r:IN_PROJECT]->(:Project {id: $old})
     DELETE r",
    "MATCH (s:Session {project: $old})
     MATCH (p:Project {id: $project})
     SET s.project = $project, s.projectName = $projectName
     MERGE (s)-[:IN_PROJECT]->(p)",
    "MATCH (n)-[:IN_PROJECT]->(:Project {id: $old})
     MATCH (p:Project {id: $project})
     MERGE (n)-[:IN_PROJECT]->(p)",
    "MATCH (n)-[was:STANDING_IN]->(:Project {id: $old})
     MATCH (p:Project {id: $project})
     MERGE (n)-[now:STANDING_IN]->(p)
       ON CREATE SET now.at = was.at",
    move_links!("-", "SUCCEEDS", "->"),
    move_links!("<-", "SUCCEEDS", "-"),
    move_links!("-", "PART_OF", "->"),
    move_links!("<-", "PART_OF", "-"),
    move_links!("-", "RELATED", "->"),
    move_links!("<-", "RELATED", "-"),
    "MATCH (p:Project {id: $old}) DETACH DELETE p",
];

/// Move one session, and what was learned in it, to another project. Knowledge
/// that names a project other than `$old` stays there.
pub const MOVE_SESSION: &[&str] = &[
    "MERGE (p:Project {id: $project})
       ON CREATE SET p.name = $projectName, p.root = $root",
    "MATCH (:Session {id: $id})-[r:IN_PROJECT]->(:Project {id: $old})
     DELETE r",
    "MATCH (s:Session {id: $id})
     MATCH (p:Project {id: $project})
     SET s.project = $project, s.projectName = $projectName
     MERGE (s)-[:IN_PROJECT]->(p)",
    "MATCH (n)-[:IN_SESSION]->(:Session {id: $id})
     MATCH (n)-[:IN_PROJECT]->(:Project {id: $old})
     MATCH (p:Project {id: $project})
     MERGE (n)-[:IN_PROJECT]->(p)",
    "MATCH (n)-[:IN_SESSION]->(:Session {id: $id})
     MATCH (n)-[r:IN_PROJECT]->(:Project {id: $old})
     DELETE r",
];

/// Entity-anchored lookup: what do I already know about these things?
pub const RECALL_BY_ENTITY: &str = "
MATCH (e:Entity)<-[:ABOUT|MENTIONS]-(n)
WHERE e.key IN $keys AND (n.closedAt IS NULL)
  AND NOT coalesce(n.kind, '') IN ['note', 'reflection']
OPTIONAL MATCH (n)-[:FROM]->(ep:Episode)
WITH DISTINCT n, ep, coalesce(ep.session, n.session) AS session
OPTIONAL MATCH (s:Session {id: session})
OPTIONAL MATCH (n)-[:IN_PROJECT]->(owner:Project)
WITH n, ep, session, s, owner
WHERE $project IS NULL OR coalesce(owner.id, s.project) = $project
RETURN labels(n)[0] AS kind,
       coalesce(n.title, n.text) AS text,
       n.id AS id,
       coalesce(n.steps, []) AS steps,
       coalesce(n.caveats, []) AS caveats,
       coalesce(ep.id, n.id) AS episode,
       session AS session,
       coalesce(ep.seq, n.seq) AS seq
ORDER BY n.recordedAt DESC
LIMIT $limit";
