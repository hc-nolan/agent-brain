use super::*;

/// One derived node on its way into the graph.
pub(crate) struct Entry {
    pub(crate) label: &'static str,
    pub(crate) id: String,
    pub(crate) text: String,
    pub(crate) steps: Vec<String>,
    pub(crate) caveats: Vec<String>,
    pub(crate) slot: Option<String>,
    pub(crate) valid_from: Option<String>,
    pub(crate) about: Vec<String>,
    pub(crate) embedding: Option<Vector>,
    /// Supporting transcript event seq from the digest, when the model named one.
    pub(crate) seq: Option<i64>,
}

impl Brain {
    /// Record what a stretch of play was about, without inventing a claim.
    ///
    /// This is the layer that makes a graph beat a search box: a turn episode that
    /// mentions `project/homelab` and `tool/cargo` is what lets recall start from
    /// what is in play instead of from word overlap. Derived nodes come later, from `reflect`.
    pub fn write_episode(&mut self, mut input: WriteEpisodeInput) -> Result<WriteEpisodeResult> {
        let at = input.at.take().unwrap_or_else(now_iso);
        let kind = input.kind.take().unwrap_or_else(|| "episode".to_string());
        let stored_seq = input.seq;
        self.ensure_session(
            &input.session_id,
            input.project.as_deref(),
            input.cwd.as_deref(),
            input.agent.as_deref(),
            input.branch.as_deref(),
        )?;
        let id = match input.id.take() {
            Some(id) => id,
            None => {
                let seq = match stored_seq {
                    Some(seq) => seq,
                    None => self.next_seq(&input.session_id)?,
                };
                format!("{}/{}/{}", input.session_id, kind, seq)
            }
        };
        let mentions = self.mentions(&input.entities);
        let dim = self.dim();
        let text = episode_text(&input.text);
        let episode = episode_payload(EpisodeFields {
            id: &id,
            session: &input.session_id,
            kind: &kind,
            at: &at,
            text: &text,
            seq: stored_seq,
            turn: input.turn,
            embedding: input.embedding.as_ref(),
        });
        self.store.write(
            &[WRITE_EPISODE],
            &json!({ "dim": dim, "episode": episode, "mentions": mentions }),
        )?;
        Ok(WriteEpisodeResult { id })
    }

    /// Write an episode with its embedding, when an embedder is configured. Episode
    /// vectors are what let a question in prose reach the turn it is about; without
    /// them recall could only find an episode through a named entity.
    pub async fn write_episode_embedded(
        &mut self,
        mut input: WriteEpisodeInput,
    ) -> Result<WriteEpisodeResult> {
        let mut embedding: Option<Vector> = None;
        if let Some(embedder) = self.embedder.clone()
            && !input.text.trim().is_empty()
        {
            let text = episode_text(&input.text);
            if let Ok(mut vectors) = embedder.embed(&[text]).await {
                embedding = vectors.drain(..).next();
            }
        }
        input.embedding = embedding;
        self.write_episode(input)
    }

    /// Keep this. Writes an episode plus a fact, procedure or doctrine, as `kind`
    /// says; when a fact fills a `slot`, the previous occupant is closed and linked
    /// rather than overwritten.
    pub async fn note(&mut self, mut input: NoteInput) -> Result<NoteResult> {
        let at = input.at.take().unwrap_or_else(now_iso);
        let kind = input.kind.as_deref().map(str::to_lowercase);
        let (label, prefix) = match kind.as_deref() {
            Some("procedure") => ("Procedure", "proc"),
            Some("doctrine") => ("Doctrine", "doc"),
            _ => ("Fact", "fact"),
        };
        if label == "Procedure" && input.steps.is_empty() {
            return Err(BrainError::Message("a procedure needs steps".into()));
        }
        if label != "Procedure" && !(input.steps.is_empty() && input.caveats.is_empty()) {
            return Err(BrainError::Message(
                "steps and caveats need kind procedure".into(),
            ));
        }
        if label != "Fact" && input.slot.is_some() {
            return Err(BrainError::Message("only a fact can fill a slot".into()));
        }
        self.ensure_session(
            &input.session_id,
            input.project.as_deref(),
            input.cwd.as_deref(),
            input.agent.as_deref(),
            input.branch.as_deref(),
        )?;
        let owner = match self.named_project(input.project.as_deref(), input.cwd.as_deref())? {
            Some(project) => project,
            None => self.session_project(&input.session_id)?,
        };
        let seq = self.next_seq(&input.session_id)?;
        let episode_id = format!("{}/note/{}", input.session_id, seq);
        // The id identifies this write; the slot is what a successor closes. Reusing
        // the slot as the id made a correction overwrite its predecessor.
        let id = format!("{prefix}/{}/{}", input.session_id, seq);
        let embedding: Option<Vector> = match input.embedding.take() {
            Some(embedding) => Some(embedding),
            None => match &self.embedder {
                Some(embedder) if !input.text.trim().is_empty() => embedder
                    .embed(&[embedded_text(&input.text, &input.steps)])
                    .await?
                    .into_iter()
                    .next(),
                _ => None,
            },
        };
        let entities = self.entity_keys(&input.entities);
        // The log holds the whole claim, so a citation reads back with its steps.
        let line = knowledge_line(&input.text, &input.steps, &input.caveats);

        self.append_events(
            &input.session_id,
            &[EventRow {
                seq,
                kind: match input.kind.take() {
                    Some(kind) if label == "Fact" && !kind.eq_ignore_ascii_case("fact") => kind,
                    _ => "note".to_string(),
                },
                text: line.clone(),
                at: Some(at.clone()),
                r#ref: Some(id.clone()),
                ..Default::default()
            }],
        )?;
        let episode = episode_payload(EpisodeFields {
            id: &episode_id,
            session: &input.session_id,
            kind: "note",
            at: &at,
            text: &line,
            seq: Some(seq),
            turn: None,
            embedding: None,
        });
        let mentions = mention_rows(&entities);
        let dim = self.dim();
        self.store.write(
            &[WRITE_EPISODE],
            &json!({
                "dim": dim,
                "episode": episode,
                "mentions": mentions,
            }),
        )?;
        let entry = Entry {
            label,
            id: id.clone(),
            text: input.text,
            steps: input.steps,
            caveats: input.caveats,
            slot: input.slot,
            valid_from: None,
            about: entities,
            embedding,
            seq: Some(seq),
        };
        self.write_entry(&entry, &owner, &episode_id, &at)?;
        let superseded = match &entry.slot {
            Some(slot) => self.supersede_slot(&id, slot, &at, false)?,
            None => None,
        };
        if input.standing {
            self.set_standing(&id, Some(&owner.id), None, true)?;
        }
        Ok(NoteResult {
            id,
            episode_id,
            superseded,
        })
    }

    /// Write one derived node, linked to its episode, its entities and its session:
    /// a learning read on its own still says where it came from.
    pub(super) fn write_entry(
        &mut self,
        entry: &Entry,
        owner: &Project,
        episode_id: &str,
        at: &str,
    ) -> Result<()> {
        let (statement, list) = match entry.label {
            "Procedure" => (WRITE_PROCEDURES, "procedures"),
            "Doctrine" => (WRITE_DOCTRINES, "doctrines"),
            _ => (WRITE_FACTS, "facts"),
        };
        let mut params = json!({
            "episodeId": episode_id,
            "at": at,
            "dim": self.embedding_dim(),
        });
        params[list] = json!([{
            "id": entry.id,
            "title": entry.text,
            "text": entry.text,
            "steps": entry.steps,
            "caveats": entry.caveats,
            "slot": entry.slot,
            "validFrom": entry.valid_from.as_deref().unwrap_or(at),
            "about": entry.about,
            "embedding": entry.embedding,
        }]);
        self.store.write(&[statement], &params)?;
        self.link_derived_to_sessions()?;
        self.own(entry.label, &entry.id, owner)?;
        Ok(())
    }
}
