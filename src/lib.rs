//! agent-brain: a memory service for agents.
//!
//! Two stores, two jobs. [`transcripts`] is the immutable event log (SQLite
//! FTS5). [`store`] is the bitemporal belief graph (Relate). Recall fuses them.

pub mod brain;
pub mod client;
pub mod config;
pub mod curate;
pub mod embed;
pub mod gateway;
pub mod hook;
pub mod json;
pub mod llm;
pub mod schema;
pub mod secure;
pub mod server;
pub mod setup;
pub mod store;
pub(crate) mod text;
pub mod transcripts;
pub mod util;
pub mod workspace;

#[cfg(test)]
pub(crate) mod test_util;
