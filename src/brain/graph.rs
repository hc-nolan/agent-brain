use super::*;

impl Brain {
    // ---- reading ----------------------------------------------------------

    /// Nodes and edges for the inspector.
    ///
    /// Two views, because a long-lived store has many episodes and fewer beliefs, and
    /// drawing all of it shows a transcript with beliefs lost inside it. `knowledge`
    /// (the default) shows what the brain worked out plus the project and session it
    /// came from; `all` adds the episodic layer.
    pub fn graph(&mut self, limit: usize, focus: &str, project: Option<&str>) -> Result<Graph> {
        const SHAPE: &str = r#"RETURN coalesce(n.id, n.key, n.text) AS id, labels(n)[0] AS label,
                            coalesce(n.title, n.text, n.name, n.id) AS text,
                            n.closedAt IS NOT NULL AS closed,
                            toString(coalesce(n.recordedAt, n.at, n.startedAt)) AS at"#;
        let limit_value = limit as i64;
        let project = project.map(str::trim).filter(|value| !value.is_empty());

        let derived_rows = self.store.all(
            &format!(
                r#"MATCH (n) WHERE (n:Fact OR n:Procedure OR n:Doctrine)
                   AND ($project IS NULL OR EXISTS {{ MATCH (n)-[:IN_PROJECT]->(:Project {{id: $project}}) }})
                   {SHAPE} LIMIT $limit"#
            ),
            &json!({ "limit": limit_value, "project": project }),
        )?;
        // In the knowledge view only the sessions a belief came from, not every
        // session this machine ever ran: unrelated sessions around two facts are
        // noise wearing a graph costume.
        let session_rows = if focus == "all" {
            self.store.all(
                &format!(
                    "MATCH (n:Session) WHERE ($project IS NULL OR n.project = $project) {SHAPE} LIMIT $limit"
                ),
                &json!({ "limit": limit_value, "project": project }),
            )?
        } else {
            self.store.all(
                &format!(
                    r#"MATCH (x)-[:IN_SESSION]->(n:Session)
                     WHERE (x:Fact OR x:Procedure OR x:Doctrine)
                       AND ($project IS NULL OR EXISTS {{ MATCH (x)-[:IN_PROJECT]->(:Project {{id: $project}}) }})
                     {SHAPE} LIMIT $limit"#
                ),
                &json!({ "limit": limit_value, "project": project }),
            )?
        };

        // The episodes and entities a belief points at: the citation and the subject.
        let support_rows = if !derived_rows.is_empty() {
            self.store.all(
                r#"MATCH (x)-[r]->(n)
                     WHERE (x:Fact OR x:Procedure OR x:Doctrine) AND (n:Episode OR n:Entity)
                       AND ($project IS NULL OR EXISTS { MATCH (x)-[:IN_PROJECT]->(:Project {id: $project}) })
                     RETURN coalesce(n.id, n.key, n.text) AS id, labels(n)[0] AS label,
                            coalesce(n.title, n.text, n.name, n.id) AS text,
                            n.closedAt IS NOT NULL AS closed,
                            toString(coalesce(n.recordedAt, n.at, n.startedAt)) AS at
                     LIMIT $limit"#,
                &json!({ "limit": limit_value, "project": project }),
            )?
        } else {
            Vec::new()
        };

        let project_rows = self.store.all(
            &format!(
                "MATCH (n:Project) WHERE ($project IS NULL OR n.id = $project) {SHAPE} LIMIT $limit"
            ),
            &json!({ "limit": limit_value, "project": project }),
        )?;

        let mut chosen: Vec<(String, ShapeRow)> = Vec::new();
        let mut chosen_index: HashMap<String, usize> = HashMap::new();
        for row in derived_rows
            .iter()
            .chain(session_rows.iter())
            .chain(support_rows.iter())
            .chain(project_rows.iter())
        {
            add_row(&mut chosen, &mut chosen_index, row);
        }

        if focus == "all" {
            let remaining = limit.saturating_sub(chosen.len()) as i64;
            let rest = self.store.all(
                &format!(
                    r#"MATCH (n) WHERE (n:Episode OR n:Entity)
                       AND ($project IS NULL OR n:Entity OR EXISTS {{ MATCH (:Session {{project: $project}})-[:HAS_EPISODE]->(n) }})
                       {SHAPE} LIMIT $limit"#
                ),
                &json!({ "limit": remaining, "project": project }),
            )?;
            for row in &rest {
                add_row(&mut chosen, &mut chosen_index, row);
            }
        }

        let nodes: Vec<GraphNode> = chosen
            .into_iter()
            .map(|(_, row)| GraphNode {
                id: row.id,
                label: row.label,
                text: row.text,
                closed: row.closed,
                at: row.at,
            })
            .collect();
        let ids: Vec<String> = nodes.iter().map(|node| node.id.clone()).collect();
        let edges = if ids.is_empty() {
            Vec::new()
        } else {
            self.store
                .all(
                    r#"MATCH (a)-[r]->(b)
                     WHERE coalesce(a.id, a.key, a.text) IN $ids AND coalesce(b.id, b.key) IN $ids
                     RETURN coalesce(a.id, a.key, a.text) AS source,
                            coalesce(b.id, b.key) AS target, type(r) AS type
                     LIMIT $limit"#,
                    &json!({ "ids": ids, "limit": (limit * 4) as i64 }),
                )?
                .into_iter()
                .map(|row| GraphEdge {
                    source: value_str(&row, "source").unwrap_or_default(),
                    target: value_str(&row, "target").unwrap_or_default(),
                    r#type: value_str(&row, "type").unwrap_or_default(),
                })
                .collect()
        };
        Ok(Graph { nodes, edges })
    }

    pub fn projects(&mut self) -> Result<Vec<Project>> {
        let rows = self.store.all(
            "MATCH (p:Project) RETURN p.id AS id, coalesce(p.name, p.id) AS name, coalesce(p.root, '') AS root ORDER BY name, p.id",
            &json!({}),
        )?;
        Ok(rows
            .into_iter()
            .map(|row| Project {
                id: value_str(&row, "id").unwrap_or_default(),
                name: value_str(&row, "name").unwrap_or_default(),
                root: value_str(&row, "root").unwrap_or_default(),
            })
            .collect())
    }

    /// A node's provenance: the verbatim events behind it. This is the whole point
    /// of `(:FROM)->(:Episode)` — a claim in the graph is never unattributable.
    pub fn source_events(&mut self, id: &str, window: i64) -> Result<Option<SourceEvents>> {
        let node = self.store.one(
            r#"MATCH (n) WHERE coalesce(n.id, n.key) = $id
             OPTIONAL MATCH (n)-[:FROM]->(ep:Episode)
             RETURN coalesce(n.id, n.key) AS id, labels(n)[0] AS label,
                    coalesce(n.title, n.text, n.name, n.id) AS text,
                    n.closedAt IS NOT NULL AS closed,
                    coalesce(ep.session, n.session) AS session,
                    coalesce(ep.seq, n.seq) AS seq,
                    coalesce(n.steps, []) AS steps,
                    coalesce(n.caveats, []) AS caveats
             LIMIT 1"#,
            &json!({ "id": id }),
        )?;
        let Some(node) = node else {
            return Ok(None);
        };
        let session = value_str(&node, "session");
        let seq = value_i64(&node, "seq");
        let events = match (session.as_deref(), seq) {
            (Some(session), Some(seq)) if !session.is_empty() => {
                self.transcripts
                    .read(session, (seq - window).max(0), seq + window)?
            }
            _ => Vec::new(),
        };
        Ok(Some(SourceEvents {
            id: value_str(&node, "id").unwrap_or_default(),
            label: value_str(&node, "label").unwrap_or_default(),
            text: value_str(&node, "text").unwrap_or_default(),
            closed: value_bool(&node, "closed").unwrap_or(false),
            steps: value_strings(&node, "steps").unwrap_or_default(),
            caveats: value_strings(&node, "caveats").unwrap_or_default(),
            session,
            seq,
            events,
        }))
    }
}

struct ShapeRow {
    id: String,
    label: String,
    text: String,
    closed: bool,
    at: Option<String>,
}

fn add_row(chosen: &mut Vec<(String, ShapeRow)>, index: &mut HashMap<String, usize>, row: &Value) {
    let Some(id) = value_str(row, "id") else {
        return;
    };
    let shaped = ShapeRow {
        id: id.clone(),
        label: value_str(row, "label").unwrap_or_default(),
        text: value_str(row, "text").unwrap_or_default(),
        closed: value_bool(row, "closed").unwrap_or(false),
        at: value_str(row, "at"),
    };
    if let Some(&at) = index.get(&id) {
        chosen[at].1 = shaped;
    } else {
        index.insert(id.clone(), chosen.len());
        chosen.push((id, shaped));
    }
}
