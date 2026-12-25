use super::*;
use crate::schema::{PROJECT_LINKS, UNLINK_PROJECTS, link_projects};

/// How one project stands to another. Read it as a sentence: `from` succeeds `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// `from` replaces `to`: a rewrite or the next major version.
    Succeeds,
    /// `from` is a component of `to`.
    #[serde(alias = "part-of")]
    PartOf,
    /// Neither contains or replaces the other. The direction means nothing.
    Related,
}

impl Relation {
    pub fn as_str(self) -> &'static str {
        match self {
            Relation::Succeeds => "succeeds",
            Relation::PartOf => "part_of",
            Relation::Related => "related",
        }
    }

    fn edge(self) -> String {
        self.as_str().to_uppercase()
    }
}

impl std::str::FromStr for Relation {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_lowercase().replace('-', "_").as_str() {
            "succeeds" => Ok(Relation::Succeeds),
            "part_of" => Ok(Relation::PartOf),
            "related" => Ok(Relation::Related),
            _ => Err(format!(
                "unknown relation {raw}: use succeeds, part-of or related"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectLink {
    pub from: Project,
    pub relation: Relation,
    pub to: Project,
}

/// A project whose knowledge also bears on the one being asked about.
pub(crate) struct Relative {
    pub id: String,
    /// What a recalled line says about where it came from.
    pub origin: String,
}

impl Brain {
    /// Two projects have one relation at most: a new one replaces it.
    pub fn link_projects(
        &mut self,
        from: &str,
        relation: Relation,
        to: &str,
    ) -> Result<ProjectLink> {
        let (from, to) = (self.known_project(from)?, self.known_project(to)?);
        if from.id == to.id {
            return Err(BrainError::Message(format!(
                "a project cannot be linked to itself: {}",
                from.id
            )));
        }
        self.store.write(
            &[UNLINK_PROJECTS, &link_projects(&relation.edge())],
            &json!({ "from": from.id, "to": to.id }),
        )?;
        Ok(ProjectLink { from, relation, to })
    }

    /// Remove the relation between two projects, whichever way it points.
    pub fn unlink_projects(&mut self, a: &str, b: &str) -> Result<ProjectLink> {
        let (a, b) = (self.known_project(a)?, self.known_project(b)?);
        let link = self
            .project_links()?
            .into_iter()
            .find(|link| {
                (&link.from.id, &link.to.id) == (&a.id, &b.id)
                    || (&link.from.id, &link.to.id) == (&b.id, &a.id)
            })
            .ok_or_else(|| {
                BrainError::Message(format!("{} and {} are not linked", a.name, b.name))
            })?;
        self.store.write(
            &[UNLINK_PROJECTS],
            &json!({ "from": link.from.id, "to": link.to.id }),
        )?;
        Ok(link)
    }

    pub fn project_links(&mut self) -> Result<Vec<ProjectLink>> {
        let side = |row: &Value, name: &str| {
            let field = |key: &str| value_str(row, &format!("{name}{key}")).unwrap_or_default();
            Project {
                id: field("Id"),
                name: field("Name"),
                root: field("Root"),
            }
        };
        Ok(self
            .store
            .all(PROJECT_LINKS, &json!({}))?
            .iter()
            .filter_map(|row| {
                Some(ProjectLink {
                    from: side(row, "from"),
                    relation: value_str(row, "type")?.parse().ok()?,
                    to: side(row, "to"),
                })
            })
            .collect())
    }

    /// Projects one step away whose knowledge `project` should see. A successor sees
    /// its predecessor and not the reverse: the old version has no use for the new
    /// one's decisions. The other relations work both ways.
    pub(crate) fn relatives(&mut self, project: &str) -> Result<Vec<Relative>> {
        Ok(self
            .project_links()?
            .into_iter()
            .filter_map(|link| {
                let outward = link.from.id == project;
                if !outward && link.to.id != project {
                    return None;
                }
                let other = if outward { link.to } else { link.from };
                let name = other.name;
                let origin = match (link.relation, outward) {
                    (Relation::Succeeds, true) => format!("predecessor {name}, may be outdated"),
                    (Relation::Succeeds, false) => return None,
                    (Relation::PartOf, true) => format!("parent project {name}"),
                    (Relation::PartOf, false) => format!("component {name}"),
                    (Relation::Related, _) => format!("related project {name}"),
                };
                Some(Relative {
                    id: other.id,
                    origin,
                })
            })
            .collect())
    }
}
