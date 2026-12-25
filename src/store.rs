//! The L0/L1 store: a Relate graph holding entities, sessions, episodes and the
//! derived knowledge (facts, procedures, doctrines) that points into them.
//!
//! One store per agent, as a directory or a single `.rl` file, so an agent's
//! memory is portable: copy it and the brain goes with it.

use crate::schema::{
    CONSTRAINTS, DROP_VECTOR_INDEXES, SCHEMA_VERSION, set_embeddings, vector_indexes,
};
use crate::util::now_iso;
use relate::{Connection, Database, Value};
use serde::Serialize;
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::path::Path;

pub type Params = BTreeMap<String, Value>;

pub struct Store {
    db: Database,
    conn: Connection,
}

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("relate: {0}")]
    Relate(#[from] relate::Error),
    #[error("invalid params: {0}")]
    Params(String),
    #[error("query failed ({first}): {message}")]
    Query { first: String, message: String },
    #[error("embedding_dim must be a positive integer, got {0}")]
    EmbeddingDim(i64),
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Stats {
    pub nodes: i64,
    pub relationships: i64,
    pub facts: i64,
    pub procedures: i64,
    pub doctrines: i64,
    pub sessions: i64,
}

impl Store {
    /// Open (creating if needed) a store and bring its schema up to date.
    /// Idempotent: constraints, indexes and the `:Meta` marker are all
    /// `IF NOT EXISTS`/MERGE.
    pub fn open(path: impl AsRef<Path>, embedding_dim: Option<i64>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let uri = path.to_string_lossy().to_string();
        let db = Database::open(&uri)?;
        let conn = db.connect()?;
        let mut store = Self { db, conn };

        for statement in CONSTRAINTS {
            store.exec(statement, &json!({}))?;
        }
        if let Some(dim) = embedding_dim {
            if dim <= 0 {
                return Err(StoreError::EmbeddingDim(dim));
            }
            for statement in vector_indexes(dim as u32) {
                store.exec(&statement, &json!({}))?;
            }
        }

        let meta = store.one(
            "MATCH (m:Meta {key: 'schema'}) RETURN m.version AS version, m.embeddingDim AS dim",
            &json!({}),
        )?;
        let version = meta.as_ref().and_then(|m| m["version"].as_i64());
        let dim = meta.as_ref().and_then(|m| m["dim"].as_i64());
        let stale = version != Some(SCHEMA_VERSION)
            || matches!(embedding_dim, Some(want) if dim != Some(want));
        if stale {
            store.exec(
                "MERGE (m:Meta {key: 'schema'})
                   ON CREATE SET m.createdAt = datetime($at)
                   SET m.version = $version, m.updatedAt = datetime($at),
                       m.embeddingDim = coalesce($dim, m.embeddingDim)",
                &json!({
                    "version": SCHEMA_VERSION,
                    "at": now_iso(),
                    "dim": embedding_dim,
                }),
            )?;
        }

        Ok(store)
    }

    /// The vector size this store was built for, once it has had an embedder.
    pub fn embedding_dim(&mut self) -> Result<Option<i64>> {
        let meta = self.one(
            "MATCH (m:Meta {key: 'schema'}) RETURN m.embeddingDim AS dim",
            &json!({}),
        )?;
        Ok(meta.and_then(|meta| meta["dim"].as_i64()))
    }

    /// Read rows as JSON objects keyed by column name.
    pub fn all(&mut self, cypher: &str, params: &Json) -> Result<Vec<Json>> {
        let bound = params_from(params)?;
        let result = self
            .conn
            .query_with_params(cypher, bound)
            .map_err(|error| StoreError::Query {
                first: first_line(cypher),
                message: error.to_string(),
            })?;
        let columns = result.header.columns;
        let rows = result
            .rows
            .iter()
            .map(|row| {
                let mut object = serde_json::Map::new();
                for (column, value) in columns.iter().zip(row.iter()) {
                    object.insert(column.clone(), value.to_json_plain());
                }
                Json::Object(object)
            })
            .collect();
        Ok(rows)
    }

    pub fn one(&mut self, cypher: &str, params: &Json) -> Result<Option<Json>> {
        Ok(self.all(cypher, params)?.into_iter().next())
    }

    /// Write, optionally from several statements (Relate runs one per call).
    pub fn write(&mut self, statements: &[&str], params: &Json) -> Result<()> {
        for statement in statements {
            self.exec(statement, params)?;
        }
        Ok(())
    }

    fn exec(&mut self, statement: &str, params: &Json) -> Result<()> {
        let bound = params_from(params)?;
        self.conn
            .query_with_params(statement, bound)
            .map_err(|error| StoreError::Query {
                first: first_line(statement),
                message: error.to_string(),
            })?;
        Ok(())
    }

    pub fn stats(&mut self) -> Result<Stats> {
        let count = |store: &mut Self, cypher: &str| -> Result<i64> {
            let row = store.one(cypher, &json!({}))?;
            Ok(row.and_then(|r| r["n"].as_i64()).unwrap_or(0))
        };
        let nodes = count(self, "MATCH (n) RETURN count(n) AS n")?;
        let relationships = count(self, "MATCH ()-[r]->() RETURN count(r) AS n")?;
        let facts = count(self, "MATCH (n:Fact) RETURN count(n) AS n")?;
        let procedures = count(self, "MATCH (n:Procedure) RETURN count(n) AS n")?;
        let doctrines = count(self, "MATCH (n:Doctrine) RETURN count(n) AS n")?;
        let sessions = count(self, "MATCH (n:Session) RETURN count(n) AS n")?;
        Ok(Stats {
            nodes,
            relationships,
            facts,
            procedures,
            doctrines,
            sessions,
        })
    }

    /// Swap every vector for a new embedder's: drop the indexes (their dimension is
    /// fixed at creation), write the vectors, rebuild. `rows` pairs a label with
    /// `{id, embedding}` objects.
    pub fn replace_embeddings(
        &mut self,
        embedder: &str,
        dim: i64,
        rows: &[(&str, Vec<Json>)],
    ) -> Result<()> {
        if dim <= 0 {
            return Err(StoreError::EmbeddingDim(dim));
        }
        self.write(DROP_VECTOR_INDEXES, &json!({}))?;
        for (label, rows) in rows {
            let statement = set_embeddings(label);
            for chunk in rows.chunks(256) {
                self.exec(&statement, &json!({ "rows": chunk, "dim": dim }))?;
            }
        }
        for statement in vector_indexes(dim as u32) {
            self.exec(&statement, &json!({}))?;
        }
        self.exec(
            "MATCH (m:Meta {key: 'schema'})
             SET m.embeddingDim = $dim, m.embedder = $embedder, m.updatedAt = datetime($at)",
            &json!({ "dim": dim, "embedder": embedder, "at": now_iso() }),
        )?;
        self.checkpoint()
    }

    /// Flush to disk now, so a crash sees the same store.
    pub fn checkpoint(&self) -> Result<()> {
        self.db.checkpoint()?;
        Ok(())
    }
}

fn params_from(params: &Json) -> Result<Params> {
    if !params.is_object() {
        return Err(StoreError::Params("params must be a JSON object".into()));
    }
    relate::params_from_value(params).map_err(StoreError::Params)
}

fn first_line(text: &str) -> String {
    text.trim()
        .lines()
        .next()
        .unwrap_or("statement")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::TempDir;
    #[test]
    fn opens_creates_schema_and_persists_writes() {
        let dir = TempDir::new("open");
        let path = dir.path().join("graph.rl");
        {
            let mut store = Store::open(&path, Some(3)).unwrap();
            let stats = store.stats().unwrap();
            assert_eq!(stats.nodes, 1, "only the Meta node exists");
            assert_eq!(stats.sessions, 0);

            store
                .write(
                    &["CREATE (n:Session {id: 's1', startedAt: datetime($at)})"],
                    &json!({ "at": "2026-01-01T00:00:00Z" }),
                )
                .unwrap();
            assert_eq!(store.stats().unwrap().sessions, 1);

            let row = store
                .one(
                    "MATCH (n:Session {id: $id}) RETURN n.id AS id",
                    &json!({ "id": "s1" }),
                )
                .unwrap()
                .unwrap();
            assert_eq!(row["id"], "s1");
            assert_eq!(row["id"].as_str(), Some("s1"));

            store.checkpoint().unwrap();
        }

        let mut reopened = Store::open(&path, Some(3)).unwrap();
        assert_eq!(reopened.stats().unwrap().sessions, 1);
        let meta = reopened
            .one(
                "MATCH (m:Meta {key: 'schema'}) RETURN m.version AS version, m.embeddingDim AS dim",
                &json!({}),
            )
            .unwrap()
            .unwrap();
        assert_eq!(meta["version"].as_i64(), Some(SCHEMA_VERSION));
        assert_eq!(meta["dim"].as_i64(), Some(3));
    }

    #[test]
    fn rejects_a_bad_embedding_dim() {
        let dir = TempDir::new("dim");
        assert!(matches!(
            Store::open(dir.path().join("graph.rl"), Some(0)),
            Err(StoreError::EmbeddingDim(0))
        ));
    }
}
