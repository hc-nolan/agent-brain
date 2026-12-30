use super::*;

/// Move the brain at `root` to another embedder. Needs exclusive access to the
/// store, so the daemon must be stopped. Every vector is computed before the first
/// write: an embedder that fails halfway leaves the store as it was.
pub async fn reembed(root: &std::path::Path, embedder: Arc<dyn Embedder>) -> Result<Reembedded> {
    let path = root.join("graph.rl");
    if !path.is_file() {
        return Err(BrainError::Message(format!(
            "no graph to re-embed at {}",
            path.display()
        )));
    }
    // No dimension here: opening with the new one would stamp it on the old vectors.
    let mut store = Store::open(&path, None)?;
    // The same text each write path embeds. Note and reflection episodes carry no
    // vector by design: the facts and procedures derived from them do.
    let sources = [
        ("Fact", "MATCH (n:Fact) RETURN n.id AS id, n.text AS text"),
        (
            "Procedure",
            "MATCH (n:Procedure) RETURN n.id AS id, n.title AS title, n.steps AS steps",
        ),
        (
            "Doctrine",
            "MATCH (n:Doctrine) RETURN n.id AS id, n.text AS text",
        ),
        (
            "Episode",
            "MATCH (n:Episode) WHERE NOT n.kind IN ['note', 'reflection']
             RETURN n.id AS id, n.text AS text",
        ),
    ];
    let mut replaced: Vec<(&str, Vec<Value>)> = Vec::new();
    for (label, query) in sources {
        let items: Vec<(String, String)> = store
            .all(query, &json!({}))?
            .iter()
            .filter_map(|row| {
                let text = match value_str(row, "title") {
                    Some(title) => {
                        let steps = value_strings(row, "steps").unwrap_or_default();
                        embedded_text(&title, &steps)
                    }
                    None => value_str(row, "text")?,
                };
                (!text.trim().is_empty()).then_some((value_str(row, "id")?, text))
            })
            .collect();
        let mut rows = Vec::with_capacity(items.len());
        for chunk in items.chunks(32) {
            let texts: Vec<String> = chunk.iter().map(|(_, text)| text.clone()).collect();
            let vectors = embedder.embed(&texts).await?;
            if vectors.len() != chunk.len() {
                return Err(BrainError::Message(format!(
                    "embedder returned {} vectors for {} texts",
                    vectors.len(),
                    chunk.len()
                )));
            }
            for ((id, _), embedding) in chunk.iter().zip(vectors) {
                rows.push(json!({ "id": id, "embedding": embedding }));
            }
        }
        replaced.push((label, rows));
    }

    // Windows byte-range locks make copying an open store fail, so close it
    // after the checkpoint and reopen it for the rewrite.
    store.checkpoint()?;
    drop(store);
    let backup = back_up_graph(root)?;
    let mut store = Store::open(&path, None)?;
    store.replace_embeddings(embedder.id(), embedder.dim() as i64, &replaced)?;
    let count = |label: &str| {
        replaced
            .iter()
            .find(|(name, _)| *name == label)
            .map(|(_, rows)| rows.len())
            .unwrap_or(0)
    };
    Ok(Reembedded {
        embedder: embedder.id().to_string(),
        dim: embedder.dim(),
        facts: count("Fact"),
        procedures: count("Procedure"),
        doctrines: count("Doctrine"),
        episodes: count("Episode"),
        backup,
    })
}

/// Copy the graph aside before rewriting it. Callers checkpoint and close the
/// store first: Windows byte-range locks make copying an open file fail.
pub(super) fn back_up_graph(root: &std::path::Path) -> Result<std::path::PathBuf> {
    let backup = root.join(format!(
        "graph.rl.bak-{}",
        chrono::Utc::now().format("%Y%m%dT%H%M%S%3fZ")
    ));
    fs::copy(root.join("graph.rl"), &backup)?;
    Ok(backup)
}
