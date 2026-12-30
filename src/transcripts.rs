//! L2: the immutable event log. Append-only rows in SQLite with an FTS5 index,
//! plus the verbatim-window read that citations resolve to.
//!
//! This tier is the lossless source of truth. Everything in the graph can be
//! rebuilt from it, and when a pointer in L1 is not enough, the agent reads the
//! events themselves.

use crate::util::now_iso;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// One line of history: a turn, a decision, a refusal, a result.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventRow {
    pub seq: i64,
    pub kind: String,
    pub text: String,
    #[serde(default)]
    pub at: Option<String>,
    #[serde(default)]
    pub turn: Option<i64>,
    #[serde(default)]
    pub side: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    /// Opaque pointer back to the harness (decision seq, event index, session id).
    #[serde(default, rename = "ref")]
    pub r#ref: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionRow {
    pub id: String,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub project_name: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub ended_at: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub turns: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EncodeJob {
    pub session_id: String,
    pub requested_at: String,
    pub attempts: i64,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoundEvent {
    pub id: i64,
    pub session: String,
    pub seq: i64,
    pub kind: String,
    pub turn: Option<i64>,
    pub side: Option<String>,
    pub text: String,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SearchOptions {
    pub limit: Option<usize>,
    pub session: Option<String>,
    pub project: Option<String>,
    pub any_term: bool,
    pub open_only: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum TranscriptError {
    #[error("transcript store: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("transcript store io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, TranscriptError>;

pub struct Transcripts {
    db: Connection,
}

impl Transcripts {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let db = Connection::open(&path)?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        db.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS sessions (
               id TEXT PRIMARY KEY,
               agent TEXT,
               project TEXT,
               project_name TEXT,
               cwd TEXT,
               branch TEXT,
               started_at TEXT,
               ended_at TEXT,
               summary TEXT,
               turns INTEGER,
               last_reflected_seq INTEGER
             );
             CREATE TABLE IF NOT EXISTS events (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               session_id TEXT NOT NULL,
               seq INTEGER NOT NULL,
               at TEXT,
               kind TEXT NOT NULL,
               turn INTEGER,
               side TEXT,
               role TEXT,
               text TEXT NOT NULL,
               ref TEXT,
               closed_at TEXT
             );
             CREATE INDEX IF NOT EXISTS events_session_seq ON events(session_id, seq);
             CREATE UNIQUE INDEX IF NOT EXISTS events_session_seq_unique ON events(session_id, seq);
             CREATE TABLE IF NOT EXISTS encode_queue (
               session_id TEXT PRIMARY KEY,
               requested_at TEXT NOT NULL,
               attempts INTEGER NOT NULL DEFAULT 0,
               last_error TEXT
             );
             CREATE TABLE IF NOT EXISTS remote_sync (
               session_id TEXT PRIMARY KEY,
               synced_seq INTEGER NOT NULL DEFAULT -1,
               end_synced INTEGER NOT NULL DEFAULT 0,
               end_at TEXT
             );
             CREATE TABLE IF NOT EXISTS injected_rules (
               session_id TEXT NOT NULL,
               rule_id TEXT NOT NULL,
               PRIMARY KEY (session_id, rule_id)
             );",
        )?;

        // Old player-shaped stores still open: add the workspace columns in place
        // instead of replacing the file.
        for column in [
            "agent",
            "project",
            "project_name",
            "cwd",
            "branch",
            "summary",
        ] {
            if !has_column(&db, "sessions", column)? {
                db.execute_batch(&format!("ALTER TABLE sessions ADD COLUMN {column} TEXT"))?;
            }
        }
        if !has_column(&db, "events", "closed_at")? {
            db.execute_batch("ALTER TABLE events ADD COLUMN closed_at TEXT")?;
        }
        if !has_column(&db, "remote_sync", "end_at")? {
            db.execute_batch("ALTER TABLE remote_sync ADD COLUMN end_at TEXT")?;
        }
        if !has_column(&db, "sessions", "last_reflected_seq")? {
            db.execute_batch("ALTER TABLE sessions ADD COLUMN last_reflected_seq INTEGER")?;
        }

        // External-content FTS5: the index reads `events.text`, so rows are never
        // duplicated and a read window stays the single source of truth.
        db.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS events_fts
               USING fts5(text, content='events', content_rowid='id', tokenize='porter unicode61');
             CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
               INSERT INTO events_fts(rowid, text) VALUES (new.id, new.text);
             END;
             CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
               INSERT INTO events_fts(events_fts, rowid, text) VALUES ('delete', old.id, old.text);
             END;",
        )?;

        Ok(Self { db })
    }

    pub fn open_session(&self, row: &SessionRow) -> Result<()> {
        self.db.execute(
            "INSERT INTO sessions (id, agent, project, project_name, cwd, branch, started_at, ended_at, summary, turns)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
               agent = coalesce(excluded.agent, sessions.agent),
               project = coalesce(excluded.project, sessions.project),
               project_name = coalesce(excluded.project_name, sessions.project_name),
               cwd = coalesce(excluded.cwd, sessions.cwd),
               branch = coalesce(excluded.branch, sessions.branch),
               started_at = coalesce(excluded.started_at, sessions.started_at),
               ended_at = coalesce(excluded.ended_at, sessions.ended_at),
               summary = coalesce(excluded.summary, sessions.summary),
               turns = coalesce(excluded.turns, sessions.turns)",
            params![
                row.id,
                row.agent,
                row.project,
                row.project_name,
                row.cwd,
                row.branch,
                row.started_at,
                row.ended_at,
                row.summary,
                row.turns,
            ],
        )?;
        Ok(())
    }

    pub fn session(&self, id: &str) -> Result<Option<SessionRow>> {
        let mut stmt = self.db.prepare(
            "SELECT id, agent, project, project_name, cwd, branch, started_at, ended_at, summary, turns
             FROM sessions WHERE id = ?1",
        )?;
        let mut rows = stmt.query_map(params![id], session_row)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Append events. `INSERT OR IGNORE` makes a retried session idempotent.
    pub fn append(&mut self, session_id: &str, events: &[EventRow]) -> Result<usize> {
        // A session exists from its first event, whether or not a caller opened
        // it explicitly: `note` from an MCP client must show up in `sessions`.
        let started_at = events
            .first()
            .and_then(|event| event.at.clone())
            .unwrap_or_else(now_iso);
        self.db.execute(
            "INSERT OR IGNORE INTO sessions (id, started_at) VALUES (?1, ?2)",
            params![session_id, started_at],
        )?;

        let tx = self.db.transaction()?;
        let mut written = 0usize;
        {
            let mut insert = tx.prepare(
                "INSERT OR IGNORE INTO events (session_id, seq, at, kind, turn, side, role, text, ref)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )?;
            for event in events {
                let changes = insert.execute(params![
                    session_id,
                    event.seq,
                    event.at,
                    event.kind,
                    event.turn,
                    event.side,
                    event.role,
                    event.text,
                    event.r#ref,
                ])?;
                written += changes;
            }
        }
        tx.commit()?;
        Ok(written)
    }

    /// Close the log rows behind a fact that has been superseded. The log is
    /// immutable — nothing is rewritten or deleted — but "what do I currently
    /// believe" must not keep serving the event that taught the old value.
    pub fn close_by_ref(&self, fact_id: &str, at: &str) -> Result<usize> {
        let n = self.db.execute(
            "UPDATE events SET closed_at = ?1 WHERE ref = ?2 AND closed_at IS NULL",
            params![at, fact_id],
        )?;
        Ok(n)
    }

    /// Remember which standing rules a session has in its context, replacing what an
    /// earlier start (before a resume, clear or compaction) recorded.
    pub fn set_injected_rules(&mut self, session_id: &str, rules: &[String]) -> Result<()> {
        let tx = self.db.transaction()?;
        tx.execute(
            "DELETE FROM injected_rules WHERE session_id = ?1",
            params![session_id],
        )?;
        for rule in rules {
            tx.execute(
                "INSERT OR IGNORE INTO injected_rules (session_id, rule_id) VALUES (?1, ?2)",
                params![session_id, rule],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn injected_rules(&self, session_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .db
            .prepare("SELECT rule_id FROM injected_rules WHERE session_id = ?1")?;
        let rows = stmt.query_map(params![session_id], |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Move every session of one project to another id.
    pub fn move_project(&self, from: &str, to: &str, name: &str) -> Result<usize> {
        Ok(self.db.execute(
            "UPDATE sessions SET project = ?2, project_name = ?3 WHERE project = ?1",
            params![from, to, name],
        )?)
    }

    /// Drop a session and its log. Only for sessions that should never have
    /// existed, such as smoke tests; the FTS index follows by trigger.
    pub fn delete_session(&self, id: &str) -> Result<usize> {
        let events = self
            .db
            .execute("DELETE FROM events WHERE session_id = ?1", params![id])?;
        for table in ["encode_queue", "remote_sync", "injected_rules"] {
            self.db.execute(
                &format!("DELETE FROM {table} WHERE session_id = ?1"),
                params![id],
            )?;
        }
        self.db
            .execute("DELETE FROM sessions WHERE id = ?1", params![id])?;
        Ok(events)
    }

    /// Full-text search. Rows come back with a highlighted snippet and a bm25 score.
    pub fn search(&self, query: &str, options: &SearchOptions) -> Result<Vec<FoundEvent>> {
        let operator = if options.any_term {
            FtsOperator::Or
        } else {
            FtsOperator::And
        };
        let matcher = to_fts_query(query, operator);
        if matcher.is_empty() {
            return Ok(Vec::new());
        }
        let limit = options.limit.unwrap_or(8);
        // Over-fetch for `any_term`: the coverage filter below drops rows.
        let fetch = if options.any_term { limit * 5 } else { limit };
        let mut stmt = self.db.prepare(
            "SELECT e.id AS id, e.session_id AS session, e.seq AS seq, e.kind AS kind,
                    e.turn AS turn, e.side AS side, e.text AS text,
                    snippet(events_fts, 0, '[', ']', '…', 14) AS snippet,
                    bm25(events_fts) AS score
             FROM events_fts
             JOIN events e ON e.id = events_fts.rowid
             LEFT JOIN sessions s ON s.id = e.session_id
             WHERE events_fts MATCH ?1
               AND (?2 IS NULL OR e.session_id = ?2)
               AND (?3 = 0 OR e.closed_at IS NULL)
               AND (?4 IS NULL OR s.project = ?4)
             ORDER BY score
             LIMIT ?5",
        )?;
        let rows = stmt.query_map(
            params![
                matcher,
                options.session,
                if options.open_only { 1 } else { 0 },
                options.project,
                fetch as i64
            ],
            |row| {
                Ok(FoundEvent {
                    id: row.get(0)?,
                    session: row.get(1)?,
                    seq: row.get(2)?,
                    kind: row.get(3)?,
                    turn: row.get(4)?,
                    side: row.get(5)?,
                    text: row.get(6)?,
                    snippet: row.get(7)?,
                    score: row.get(8)?,
                })
            },
        )?;
        let mut hits = Vec::new();
        for row in rows {
            hits.push(row?);
        }
        if options.any_term {
            self.require_coverage(&matcher, &mut hits)?;
            hits.truncate(limit);
        }
        Ok(hits)
    }

    /// Drop `or` hits that share only one word with a query of several: one
    /// common word is a coincidence, not a memory. An identifier (`a_b`) is
    /// specific enough alone. FTS does the matching, so stemming agrees with it.
    fn require_coverage(&self, matcher: &str, hits: &mut Vec<FoundEvent>) -> Result<()> {
        let terms: Vec<&str> = matcher.split(" OR ").collect();
        if terms.len() < 2 || hits.is_empty() {
            return Ok(());
        }
        let ids = hits
            .iter()
            .map(|hit| hit.id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut stmt = self.db.prepare(&format!(
            "SELECT rowid FROM events_fts WHERE events_fts MATCH ?1 AND rowid IN ({ids})"
        ))?;
        let mut coverage: HashMap<i64, usize> = HashMap::new();
        for term in terms {
            let weight = if term.contains('_') { 2 } else { 1 };
            for id in stmt.query_map([term], |row| row.get::<_, i64>(0))? {
                *coverage.entry(id?).or_default() += weight;
            }
        }
        hits.retain(|hit| coverage.get(&hit.id).is_some_and(|count| *count >= 2));
        Ok(())
    }

    /// Verbatim window: what a citation resolves to.
    pub fn read(&self, session_id: &str, from_seq: i64, to_seq: i64) -> Result<Vec<EventRow>> {
        let mut stmt = self.db.prepare(
            "SELECT seq, kind, text, at, turn, side, role, ref
             FROM events WHERE session_id = ?1 AND seq >= ?2 AND seq <= ?3 ORDER BY seq",
        )?;
        let rows = stmt.query_map(params![session_id, from_seq, to_seq], event_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// The turns around a hit, for reading a memorable moment in context.
    pub fn context(&self, session_id: &str, seq: i64, window: i64) -> Result<Vec<EventRow>> {
        self.read(session_id, (seq - window).max(0), seq + window)
    }

    pub fn sessions(&self) -> Result<Vec<SessionRow>> {
        let mut stmt = self.db.prepare(
            "SELECT id, agent, project, project_name, cwd, branch, started_at, ended_at, summary, turns
             FROM sessions ORDER BY coalesce(started_at, '') DESC, id",
        )?;
        let rows = stmt.query_map([], session_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Coalesce automatic encoding for a session. A fresh end request replaces
    /// the old one and resets earlier failed attempts.
    pub fn enqueue_encode(&self, session_id: &str, at: &str) -> Result<()> {
        self.db.execute(
            "INSERT INTO encode_queue (session_id, requested_at, attempts, last_error)
             VALUES (?1, ?2, 0, NULL)
             ON CONFLICT(session_id) DO UPDATE SET
               requested_at = excluded.requested_at,
               attempts = 0,
               last_error = NULL",
            params![session_id, at],
        )?;
        Ok(())
    }

    /// Sessions with unreflected material that went quiet before `idle_before` and
    /// never said they ended (a closed window or a crash), or went on after ending.
    /// Not those quiet since before `since`, nor one whose last attempt is newer
    /// than its last event: that job is queued already, or gave up.
    pub fn idle_sessions(
        &self,
        idle_before: &str,
        since: &str,
        limit: usize,
    ) -> Result<Vec<String>> {
        let mut stmt = self.db.prepare(
            "SELECT q.id FROM (
               SELECT s.id AS id, s.ended_at AS ended_at,
                      coalesce(s.last_reflected_seq, -1) AS reflected,
                      (SELECT max(e.seq) FROM events e
                       WHERE e.session_id = s.id
                         AND e.kind IN ('user', 'assistant', 'tool')) AS last_seq
               FROM sessions s
             ) q
             JOIN events last ON last.session_id = q.id AND last.seq = q.last_seq
             WHERE q.last_seq > q.reflected
               AND last.at < ?1 AND last.at >= ?2
               AND (q.ended_at IS NULL OR q.ended_at < last.at)
               AND NOT EXISTS (SELECT 1 FROM encode_queue j
                               WHERE j.session_id = q.id AND j.requested_at >= last.at)
               AND EXISTS (SELECT 1 FROM events e
                           WHERE e.session_id = q.id
                             AND e.kind IN ('user', 'assistant', 'tool')
                             AND e.side IS NOT 'subagent')
             ORDER BY last.at LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![idle_before, since, limit as i64], |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn encode_jobs(&self, limit: usize) -> Result<Vec<EncodeJob>> {
        let mut stmt = self.db.prepare(
            "SELECT session_id, requested_at, attempts, last_error
             FROM encode_queue WHERE attempts < 5
             ORDER BY requested_at, session_id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(EncodeJob {
                session_id: row.get(0)?,
                requested_at: row.get(1)?,
                attempts: row.get(2)?,
                last_error: row.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn encode_requested_at(&self, session_id: &str) -> Result<Option<String>> {
        let row = self.db.query_row(
            "SELECT requested_at FROM encode_queue WHERE session_id = ?1",
            params![session_id],
            |row| row.get(0),
        );
        match row {
            Ok(value) => Ok(Some(value)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Delete an encode job only if no newer end request replaced it while the
    /// reflection was in flight.
    pub fn complete_encode(&self, session_id: &str, requested_at: &str) -> Result<()> {
        self.db.execute(
            "DELETE FROM encode_queue WHERE session_id = ?1 AND requested_at <= ?2",
            params![session_id, requested_at],
        )?;
        Ok(())
    }

    /// Record a failed attempt, move the job behind fresher work, and leave a
    /// newer enqueue unchanged. Five failures stop automatic retries until a
    /// new end request arrives.
    pub fn fail_encode(&self, session_id: &str, requested_at: &str, error: &str) -> Result<()> {
        let now = now_iso();
        self.db.execute(
            "UPDATE encode_queue SET attempts = attempts + 1, last_error = ?3, requested_at = ?4
             WHERE session_id = ?1 AND requested_at <= ?2",
            params![session_id, requested_at, error, now],
        )?;
        Ok(())
    }

    pub fn max_turn(&self, session_id: &str) -> Result<Option<i64>> {
        Ok(self.db.query_row(
            "SELECT max(turn) FROM events WHERE session_id = ?1 AND turn IS NOT NULL",
            params![session_id],
            |row| row.get(0),
        )?)
    }

    /// Highest seq of a primary transcript event (`user`, `assistant` or `tool`)
    /// in the session. Reflection and note rows are derived, not new material.
    pub fn max_primary_seq(&self, session_id: &str) -> Result<Option<i64>> {
        Ok(self.db.query_row(
            "SELECT max(seq) FROM events
             WHERE session_id = ?1 AND kind IN ('user', 'assistant', 'tool')",
            params![session_id],
            |row| row.get(0),
        )?)
    }

    /// When the session's last primary event happened, if it says.
    pub fn last_primary_at(&self, session_id: &str) -> Result<Option<String>> {
        Ok(self.db.query_row(
            "SELECT max(at) FROM events
             WHERE session_id = ?1 AND kind IN ('user', 'assistant', 'tool')",
            params![session_id],
            |row| row.get(0),
        )?)
    }

    /// Does the session hold a primary event from outside a subagent run?
    pub fn has_main_primary_event(&self, session_id: &str) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT EXISTS (SELECT 1 FROM events
             WHERE session_id = ?1 AND kind IN ('user', 'assistant', 'tool')
               AND side IS NOT 'subagent')",
            params![session_id],
            |row| row.get(0),
        )?)
    }

    pub fn last_reflected_seq(&self, session_id: &str) -> Result<Option<i64>> {
        let row = self.db.query_row(
            "SELECT last_reflected_seq FROM sessions WHERE id = ?1",
            params![session_id],
            |row| row.get::<_, Option<i64>>(0),
        );
        match row {
            Ok(value) => Ok(value),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn set_last_reflected_seq(&self, session_id: &str, seq: i64) -> Result<()> {
        self.db.execute(
            "UPDATE sessions SET last_reflected_seq = max(coalesce(last_reflected_seq, -1), ?2)
             WHERE id = ?1",
            params![session_id, seq],
        )?;
        Ok(())
    }

    pub fn pending_encode(&self) -> Result<i64> {
        Ok(self.db.query_row(
            "SELECT count(*) FROM encode_queue WHERE attempts < 5",
            [],
            |row| row.get(0),
        )?)
    }

    /// Local fallback sync watermark for a session: how many local event rows
    /// were forwarded to a remote brain, and whether the session end was sent.
    pub fn sync_state(&self, session_id: &str) -> Result<(i64, Option<String>)> {
        let row = self.db.query_row(
            "SELECT synced_seq, end_at FROM remote_sync WHERE session_id = ?1",
            params![session_id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Option<String>>(1)?)),
        );
        match row {
            Ok(state) => Ok(state),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok((-1, None)),
            Err(error) => Err(error.into()),
        }
    }

    pub fn sync_mark(&self, session_id: &str, seq: i64) -> Result<()> {
        self.db.execute(
            "INSERT INTO remote_sync (session_id, synced_seq, end_synced)
             VALUES (?1, ?2, 0)
             ON CONFLICT(session_id) DO UPDATE SET
               synced_seq = max(remote_sync.synced_seq, excluded.synced_seq)",
            params![session_id, seq],
        )?;
        Ok(())
    }

    pub fn sync_mark_end(&self, session_id: &str, at: &str) -> Result<()> {
        self.db.execute(
            "INSERT INTO remote_sync (session_id, synced_seq, end_synced, end_at)
             VALUES (?1, -1, 1, ?2)
             ON CONFLICT(session_id) DO UPDATE SET end_synced = 1, end_at = excluded.end_at",
            params![session_id, at],
        )?;
        Ok(())
    }

    pub fn has_unsynced(&self) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT EXISTS(
               SELECT 1 FROM sessions s
               LEFT JOIN remote_sync r ON r.session_id = s.id
               WHERE s.id <> ''
                 AND (coalesce(
                       (SELECT max(seq) FROM events e WHERE e.session_id = s.id), -2
                     ) > coalesce(r.synced_seq, -1)
                  OR (s.ended_at IS NOT NULL AND coalesce(r.end_at, '') <> s.ended_at))
             )",
            [],
            |row| row.get::<_, i64>(0),
        )? != 0)
    }

    pub fn max_seq(&self, session_id: &str) -> Result<Option<i64>> {
        Ok(self.db.query_row(
            "SELECT max(seq) FROM events WHERE session_id = ?1",
            params![session_id],
            |row| row.get::<_, Option<i64>>(0),
        )?)
    }

    pub fn count(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT count(*) FROM events", [], |row| row.get(0))?)
    }
}

fn session_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRow> {
    Ok(SessionRow {
        id: row.get(0)?,
        agent: row.get(1)?,
        project: row.get(2)?,
        project_name: row.get(3)?,
        cwd: row.get(4)?,
        branch: row.get(5)?,
        started_at: row.get(6)?,
        ended_at: row.get(7)?,
        summary: row.get(8)?,
        turns: row.get(9)?,
    })
}

fn event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventRow> {
    Ok(EventRow {
        seq: row.get(0)?,
        kind: row.get(1)?,
        text: row.get(2)?,
        at: row.get(3)?,
        turn: row.get(4)?,
        side: row.get(5)?,
        role: row.get(6)?,
        r#ref: row.get(7)?,
    })
}

fn has_column(db: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = db.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        if row.get::<_, String>(1)? == column {
            return Ok(true);
        }
    }
    Ok(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FtsOperator {
    #[default]
    And,
    Or,
}

/// A query the FTS5 parser cannot be talked into doing something else.
///
/// `and` is what a person means when they search. Recall is different: it gets
/// a sentence about a situation, most of which will not appear in the log, so
/// any term matching is what makes a hit likely at all — bm25 then ranks the
/// rows that match several.
///
/// Words that carry no search signal are dropped for `or`: without that,
/// recall matched a row for "was" and pushed the useful caveats out of the
/// briefing.
pub fn to_fts_query(query: &str, operator: FtsOperator) -> String {
    let mut seen = HashSet::new();
    let mut words = Vec::new();
    for word in query
        .to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
    {
        // A one-letter word is noise; a one-digit number can be a unit id
        // ("unit 7") or a coordinate, which is exactly what an agent searches for.
        if word.is_empty()
            || (word.chars().count() <= 1 && !word.chars().any(|c| c.is_ascii_digit()))
        {
            continue;
        }
        // "unit 7" is a real query; "was" is not. Stopwords go only for `or`,
        // where a single match is enough to put a row in front of the agent.
        if operator == FtsOperator::Or && is_stopword(word) {
            continue;
        }
        if seen.insert(word.to_string()) {
            words.push(word.to_string());
        }
        if words.len() == 24 {
            break;
        }
    }
    if words.is_empty() {
        return String::new();
    }
    let joiner = match operator {
        FtsOperator::Or => " OR ",
        FtsOperator::And => " AND ",
    };
    words
        .iter()
        .map(|word| format!("\"{word}\""))
        .collect::<Vec<_>>()
        .join(joiner)
}

/// Words that carry no search signal.
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does", "did",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my",
    "not", "of", "on", "or", "should", "so", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", // More English that turns up in any log.
    "about", "all", "also", "any", "could", "each", "get", "got", "here", "into", "just", "let",
    "like", "make", "may", "might", "more", "must", "need", "new", "no", "now", "ok", "only",
    "other", "our", "out", "please", "same", "shall", "some", "such", "than", "too", "up", "us",
    "use", "used", "using", "very", "want", "would", "yes",
    // Words every source file has.
    "const", "def", "false", "fn", "impl", "mut", "none", "null", "pub", "return", "self", "static",
    "struct", "true", "var",
];

pub(crate) fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::TempDir;
    fn event(seq: i64, kind: &str, text: &str, turn: Option<i64>) -> EventRow {
        EventRow {
            seq,
            kind: kind.into(),
            text: text.into(),
            turn,
            ..Default::default()
        }
    }

    #[test]
    fn appends_are_idempotent_on_session_and_seq() {
        let dir = TempDir::new("append");
        let mut store = Transcripts::open(dir.path().join("t.sqlite")).unwrap();
        store
            .open_session(&SessionRow {
                id: "game-1".into(),
                agent: Some("pi".into()),
                project: Some("/tmp/demo".into()),
                project_name: Some("demo".into()),
                ..Default::default()
            })
            .unwrap();
        let events = vec![
            event(0, "turn", "Axis begins Game-Turn 3", Some(3)),
            event(1, "decision", "7th Armoured moved to C4023", Some(3)),
        ];
        assert_eq!(store.append("game-1", &events).unwrap(), 2);
        assert_eq!(store.append("game-1", &events).unwrap(), 0);
        assert_eq!(store.count().unwrap(), 2);
    }

    #[test]
    fn full_text_search_ranks_snippets_and_cites() {
        let dir = TempDir::new("search");
        let mut store = Transcripts::open(dir.path().join("t.sqlite")).unwrap();
        store
            .open_session(&SessionRow {
                id: "game-1".into(),
                ..Default::default()
            })
            .unwrap();
        store
            .open_session(&SessionRow {
                id: "game-2".into(),
                ..Default::default()
            })
            .unwrap();
        store
            .append(
                "game-1",
                &[
                    event(
                        10,
                        "refusal",
                        "move rejected: 7th Armoured out of supply beyond C4023",
                        Some(5),
                    ),
                    event(
                        11,
                        "turn",
                        "Axis convoy delivered 400 tons at Benghazi",
                        Some(5),
                    ),
                ],
            )
            .unwrap();
        store
            .append(
                "game-2",
                &[event(4, "turn", "quiet week; no contact", None)],
            )
            .unwrap();

        let hits = store
            .search("supply C4023", &SearchOptions::default())
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session, "game-1");
        assert_eq!(hits[0].seq, 10);
        assert!(
            hits[0].snippet.contains("[C4023]"),
            "snippet: {}",
            hits[0].snippet
        );
        assert!(hits[0].score <= 0.0, "bm25 returns a negative score");

        let scoped = store
            .search(
                "supply",
                &SearchOptions {
                    session: Some("game-2".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(scoped.is_empty());
        assert_eq!(store.read("game-1", 10, 10).unwrap()[0].kind, "refusal");
        assert_eq!(store.context("game-1", 10, 1).unwrap().len(), 2);
    }

    #[test]
    fn queries_cannot_smuggle_fts5_syntax() {
        assert_eq!(
            to_fts_query("convoy OR convoy", FtsOperator::And),
            "\"convoy\" AND \"or\""
        );
        assert_eq!(
            to_fts_query("\"unbalanced", FtsOperator::And),
            "\"unbalanced\""
        );
        assert_eq!(to_fts_query("NEAR(a b) -c *", FtsOperator::And), "\"near\"");
        assert_eq!(to_fts_query("  ...  ", FtsOperator::And), "");
        assert_eq!(
            to_fts_query("convoy supply benghazi", FtsOperator::Or),
            "\"convoy\" OR \"supply\" OR \"benghazi\""
        );
    }

    #[test]
    fn a_store_survives_close_and_reopen() {
        let dir = TempDir::new("reopen");
        let path = dir.path().join("t.sqlite");
        {
            let mut first = Transcripts::open(&path).unwrap();
            first
                .open_session(&SessionRow {
                    id: "game-1".into(),
                    ..Default::default()
                })
                .unwrap();
            first
                .append("game-1", &[event(0, "turn", "first game", None)])
                .unwrap();
        }
        let second = Transcripts::open(&path).unwrap();
        assert_eq!(second.count().unwrap(), 1);
        assert_eq!(second.sessions().unwrap()[0].id, "game-1");
    }

    #[test]
    fn encode_queue_rotates_failures_caps_retries_and_guards_completion() {
        let dir = TempDir::new("encode-queue");
        let store = Transcripts::open(dir.path().join("t.sqlite")).unwrap();
        store
            .enqueue_encode("a", "2026-01-01T00:00:00.000Z")
            .unwrap();
        store
            .enqueue_encode("b", "2026-01-02T00:00:00.000Z")
            .unwrap();
        assert_eq!(store.encode_jobs(4).unwrap()[0].session_id, "a");
        for _ in 0..5 {
            let job = store
                .encode_jobs(4)
                .unwrap()
                .into_iter()
                .find(|job| job.session_id == "a")
                .unwrap();
            store.fail_encode("a", &job.requested_at, "boom").unwrap();
        }
        let jobs = store.encode_jobs(4).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].session_id, "b");
        assert_eq!(store.pending_encode().unwrap(), 1);

        store
            .enqueue_encode("b", "2026-01-03T00:00:00.000Z")
            .unwrap();
        store
            .complete_encode("b", "2026-01-02T00:00:00.000Z")
            .unwrap();
        assert_eq!(
            store.encode_requested_at("b").unwrap().as_deref(),
            Some("2026-01-03T00:00:00.000Z")
        );
        store
            .complete_encode("b", "2026-01-03T00:00:00.000Z")
            .unwrap();
        assert_eq!(store.encode_requested_at("b").unwrap(), None);

        store
            .enqueue_encode("a", "2026-01-04T00:00:00.000Z")
            .unwrap();
        let jobs = store.encode_jobs(4).unwrap();
        assert_eq!(jobs[0].session_id, "a");
        assert_eq!(jobs[0].attempts, 0);
    }

    #[test]
    fn any_term_ignores_the_words_every_sentence_has() {
        let matcher = to_fts_query("my move was refused, what should I check", FtsOperator::Or);
        for word in ["was", "what", "should", "i", "my"] {
            assert!(
                !matcher.contains(&format!("\"{word}\"")),
                "{word} should not be searched"
            );
        }
        assert!(matcher.contains("refused") && matcher.contains("check"));
        assert!(to_fts_query("unit was lost", FtsOperator::And).contains("\"was\""));
        assert_eq!(to_fts_query("what was it", FtsOperator::Or), "");
        assert_eq!(
            to_fts_query("fix all in new worktree", FtsOperator::Or),
            "\"fix\" OR \"worktree\""
        );
    }

    #[test]
    fn any_term_needs_more_than_one_shared_word() {
        let dir = TempDir::new("coverage");
        let mut store = Transcripts::open(dir.path().join("t.sqlite")).unwrap();
        store
            .append(
                "a",
                &[
                    event(0, "turn", "the worktree was removed", None),
                    event(1, "turn", "fixed the failing worktrees", None),
                    event(2, "turn", "to_fts_query builds the matcher", None),
                ],
            )
            .unwrap();
        let options = SearchOptions {
            any_term: true,
            ..Default::default()
        };
        let seqs = |query: &str| -> Vec<i64> {
            let hits = store.search(query, &options).unwrap();
            hits.iter().map(|hit| hit.seq).collect()
        };
        assert_eq!(seqs("fix the worktree"), [1]);
        assert_eq!(seqs("explain to_fts_query tokenizing"), [2]);
    }
}
