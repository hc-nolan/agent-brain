//! Workspace/project identity for a single local brain.
//!
//! A brain belongs to the machine, not a player. Sessions are tagged with the
//! project they happened in so recall and the graph can be scoped to a repo or
//! workspace, with `general` as the fallback when no directory is known.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_PROJECT: &str = "general";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Project {
    pub id: String,
    pub name: String,
    pub root: String,
}

impl Project {
    pub fn general() -> Self {
        Self {
            id: DEFAULT_PROJECT.into(),
            name: DEFAULT_PROJECT.into(),
            root: String::new(),
        }
    }
}

/// Where the single local brain lives: `AGENT_BRAIN_ROOT`, then XDG data
/// directory, then `~/.local/share/agent-brain`.
pub fn default_root() -> PathBuf {
    if let Some(value) = crate::util::env_text("AGENT_BRAIN_ROOT") {
        return PathBuf::from(value);
    }
    if let Some(value) = crate::util::env_text("XDG_DATA_HOME") {
        return PathBuf::from(value).join("agent-brain");
    }
    if let Some(home) = crate::util::home_dir() {
        return home.join(".local").join("share").join("agent-brain");
    }
    PathBuf::from(".agent-brain")
}

/// Resolve a project from an explicit override and/or a working directory.
///
/// An explicit name (`workflow`) is an id by itself. An explicit path, or a
/// working directory, walks up to the nearest repository root (`.git`) or,
/// failing that, the nearest project manifest. A linked git worktree (even a
/// deleted `<repo>.wt/<name>` one) and a submodule are the same project as the
/// checkout they belong to. A working directory that is no workspace (scratch,
/// home, media) is `general`; an explicit path is always taken at its word.
pub fn resolve_project(explicit: Option<&str>, cwd: Option<&str>) -> Project {
    resolve_in(explicit, cwd, &Places::from_env())
}

/// The directories where being somewhere does not make it a project.
struct Places {
    /// Nothing under these is a project.
    temp: Vec<PathBuf>,
    /// Only repositories and manifest directories under this are projects.
    home: Option<PathBuf>,
}

impl Places {
    fn from_env() -> Self {
        let temp: Vec<PathBuf> = {
            #[cfg(unix)]
            {
                vec![std::env::temp_dir(), PathBuf::from("/tmp")]
            }
            #[cfg(not(unix))]
            {
                vec![std::env::temp_dir()]
            }
        };
        Self {
            temp: temp.iter().map(|dir| normalize_path(dir)).collect(),
            home: crate::util::home_dir().map(|home| normalize_path(&home)),
        }
    }
}

fn resolve_in(explicit: Option<&str>, cwd: Option<&str>, places: &Places) -> Project {
    let explicit = explicit.map(str::trim).filter(|value| !value.is_empty());
    let cwd_path = cwd
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let detected = cwd_path.as_deref().and_then(|dir| detect_root(dir, places));

    if let Some(raw) = explicit {
        let looks_like_path =
            Path::new(raw).is_absolute() || raw.contains('/') || raw.contains('\\');
        if looks_like_path {
            let path = PathBuf::from(raw);
            let root = normalize_path(&path);
            let root = owning_checkout(&root)
                .or_else(|| deleted_worktree(&root))
                .unwrap_or(root);
            let name = root
                .file_name()
                .and_then(|name| name.to_str())
                .filter(|name| !name.is_empty())
                .unwrap_or(raw)
                .to_string();
            return Project {
                id: root.to_string_lossy().to_string(),
                name,
                root: root.to_string_lossy().to_string(),
            };
        }
        return Project {
            id: raw.to_string(),
            name: raw.to_string(),
            root: detected
                .map(|root| root.to_string_lossy().to_string())
                .unwrap_or_default(),
        };
    }

    if let Some(root) = detected {
        let name = root
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .unwrap_or("workspace")
            .to_string();
        return Project {
            id: root.to_string_lossy().to_string(),
            name,
            root: root.to_string_lossy().to_string(),
        };
    }

    Project::general()
}

/// The project directory `dir` is in, or `None` when it is in no workspace.
fn detect_root(dir: &Path, places: &Places) -> Option<PathBuf> {
    let start = normalize_path(dir);
    if places.temp.iter().any(|temp| start.starts_with(temp)) {
        return None;
    }
    if let Some(repo) = deleted_worktree(&start) {
        return Some(repo);
    }
    let home = places.home.as_deref();
    let mut manifest: Option<PathBuf> = None;
    let mut current: Option<&Path> = Some(start.as_path());
    while let Some(path) = current {
        // A repository or manifest at home would swallow everything under it.
        if home == Some(path) {
            break;
        }
        if path.join(".git").exists() {
            return Some(owning_checkout(path).unwrap_or_else(|| path.to_path_buf()));
        }
        if manifest.is_none()
            && (path.join("Cargo.toml").exists()
                || path.join("package.json").exists()
                || path.join("pyproject.toml").exists()
                || path.join("go.mod").exists())
        {
            manifest = Some(path.to_path_buf());
        }
        current = path.parent();
    }
    let personal = home.is_some_and(|home| start.starts_with(home) || home.starts_with(&start))
        || {
            #[cfg(unix)]
            {
                ["/mnt", "/media", "/run/media"]
                    .iter()
                    .any(|media| start.starts_with(media))
            }
            #[cfg(not(unix))]
            {
                false
            }
        };
    manifest.or_else(|| (!personal).then_some(start))
}

/// The checkout behind a linked worktree or submodule, whose `.git` is a file
/// reading `gitdir: <main>/.git/worktrees/<name>` or `<main>/.git/modules/<name>`.
fn owning_checkout(root: &Path) -> Option<PathBuf> {
    let link = root.join(".git");
    if !link.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(&link).ok()?;
    let git_dir = normalize_path(&root.join(text.trim().strip_prefix("gitdir:")?.trim()));
    // The outermost match, so nested submodules reach the top superproject.
    git_dir
        .ancestors()
        .filter(|dir| {
            dir.file_name()
                .is_some_and(|name| name == "worktrees" || name == "modules")
        })
        .filter_map(Path::parent)
        .filter(|common| common.file_name().is_some_and(|name| name == ".git"))
        .last()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
}

/// The repository a removed `<parent>/<repo>.wt/<name>` worktree was added from.
/// The path is all that is left to say so.
pub(crate) fn deleted_worktree(path: &Path) -> Option<PathBuf> {
    let (worktree, holder) = path.ancestors().find_map(|dir| {
        let holder = dir.parent()?;
        holder.file_name()?.to_str()?.strip_suffix(".wt")?;
        Some((dir, holder))
    })?;
    if worktree.join(".git").exists() {
        return None;
    }
    let name = holder.file_name()?.to_str()?.strip_suffix(".wt")?;
    let repo = holder.parent()?.join(name);
    (!name.is_empty() && repo.join(".git").exists()).then_some(repo)
}

fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(path) = std::fs::canonicalize(path) {
        return strip_verbatim(path);
    }
    if let Some(parent) = path.parent()
        && let Ok(parent) = std::fs::canonicalize(parent)
        && let Some(name) = path.file_name()
    {
        return strip_verbatim(parent).join(name);
    }
    path.to_path_buf()
}

/// Windows canonical paths start with `\\?\`; drop it so project ids are the
/// paths a person types.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn explicit_name_is_its_own_project() {
        let project = resolve_project(Some("workflow"), None);
        assert_eq!(project.id, "workflow");
        assert_eq!(project.name, "workflow");
    }

    #[test]
    fn no_context_falls_back_to_general() {
        assert_eq!(resolve_project(None, None), Project::general());
    }

    /// The test directories are under the temp dir, which would make them scratch.
    fn anywhere(explicit: Option<&str>, cwd: Option<&str>) -> Project {
        let places = Places {
            temp: Vec::new(),
            home: None,
        };
        resolve_in(explicit, cwd, &places)
    }

    #[test]
    fn scratch_and_unmarked_personal_directories_are_general() {
        let base = env::temp_dir().join(format!("agent-brain-places-{}", std::process::id()));
        let home = base.join("home");
        let repo = home.join("repos/repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(home.join("Games/thing")).unwrap();
        // A dotfiles repository does not make all of home one project.
        std::fs::create_dir_all(home.join(".git")).unwrap();
        let home = normalize_path(&home);
        let places = Places {
            temp: Vec::new(),
            home: Some(home.clone()),
        };
        for dir in [
            home.clone(),
            home.join("repos"),
            home.join("Games/thing"),
            home.parent().unwrap().to_path_buf(),
            PathBuf::from("/mnt/storage/data/torrents"),
        ] {
            assert_eq!(
                resolve_in(None, dir.to_str(), &places),
                Project::general(),
                "{dir:?}"
            );
        }
        assert_eq!(resolve_in(None, repo.to_str(), &places).name, "repo");
        assert_eq!(resolve_project(None, repo.to_str()), Project::general());
        assert_eq!(resolve_project(repo.to_str(), None).name, "repo");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_deleted_worktree_still_belongs_to_its_repository() {
        let base = env::temp_dir().join(format!("agent-brain-gone-{}", std::process::id()));
        std::fs::create_dir_all(base.join("repo/.git")).unwrap();
        let gone = base.join("repo.wt/hl-5");
        let base_repo = anywhere(None, base.join("repo").to_str());
        assert_eq!(anywhere(None, gone.join("src").to_str()), base_repo);
        assert_eq!(anywhere(gone.to_str(), None), base_repo);
        let orphan = base.join("other.wt/x");
        assert_eq!(anywhere(orphan.to_str(), None).name, "x");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cwd_uses_its_basename() {
        let dir = env::temp_dir().join(format!("agent-brain-ws-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let project = anywhere(None, dir.to_str());
        assert!(
            project
                .id
                .ends_with(&format!("agent-brain-ws-{}", std::process::id()))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worktrees_and_submodules_belong_to_their_checkout() {
        let base = env::temp_dir().join(format!("agent-brain-wt-{}", std::process::id()));
        let main = base.join("repo");
        let linked = base.join("repo.wt").join("feature");
        let module = main.join("vendor").join("lib");
        std::fs::create_dir_all(main.join(".git/worktrees/feature")).unwrap();
        std::fs::create_dir_all(main.join(".git/modules/lib")).unwrap();
        std::fs::create_dir_all(linked.join("src")).unwrap();
        std::fs::create_dir_all(&module).unwrap();
        std::fs::write(
            linked.join(".git"),
            format!(
                "gitdir: {}\n",
                main.join(".git/worktrees/feature").display()
            ),
        )
        .unwrap();
        std::fs::create_dir_all(main.join(".git/modules/vendor/lib")).unwrap();
        std::fs::write(
            module.join(".git"),
            "gitdir: ../../.git/modules/vendor/lib\n",
        )
        .unwrap();

        let expected = anywhere(None, main.to_str());
        assert_eq!(expected.name, "repo");
        assert_eq!(anywhere(None, linked.join("src").to_str()), expected);
        assert_eq!(anywhere(linked.to_str(), None), expected);
        assert_eq!(anywhere(None, module.to_str()), expected);
        let _ = std::fs::remove_dir_all(&base);
    }
}
