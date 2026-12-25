//! A project of any size, known without reading it again and again: a map of its files and
//! definitions, a search, and a memory of what was noted and changed. Several programs can
//! work on the same project; each sees what the others did.

mod claims;
pub mod index;
pub mod memory;
pub mod symbols;
mod view;
pub mod walk;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use index::Index;
use memory::Memory;

/// Looking for changes takes at most this share of the time.
const SHARE: u32 = 20;
/// They are not looked for more often than this.
const PAUSE: Duration = Duration::from_secs(2);

pub struct Project {
    root: PathBuf,
    /// Holds what is known about it, if that is kept.
    home: Option<PathBuf>,
    /// Only a memory, for conversations that are not about a project.
    only_notes: bool,
    state: Mutex<State>,
}

struct State {
    index: Index,
    memory: Memory,
    /// When changes were looked for last, and how long that took.
    looked: Option<(Instant, Duration)>,
    /// Something has changed since the index was written.
    unsaved: bool,
}

impl std::fmt::Debug for Project {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Project({})", self.root.display())
    }
}

/// The projects of this program, by their folder and by where they are kept.
type Known = HashMap<(PathBuf, Option<PathBuf>), Arc<Project>>;
static KNOWN: Mutex<Option<Known>> = Mutex::new(None);

impl Project {
    /// The project in `root`, which is a full path. What is known is kept in `data`.
    pub fn of(root: &Path, data: Option<&Path>) -> Arc<Self> {
        let home = data.map(|data| data.join("projects").join(name_of(root)));
        Self::known(root, home, false)
    }

    /// Notes about the user and their wishes, kept in `data` for all conversations.
    pub fn notes(data: &Path) -> Arc<Self> {
        Self::known(data, Some(data.join("notes")), true)
    }

    fn known(root: &Path, home: Option<PathBuf>, only_notes: bool) -> Arc<Self> {
        let mut known = KNOWN.lock().unwrap_or_else(|error| error.into_inner());
        let known = known.get_or_insert_with(HashMap::new);
        let project = known
            .entry((root.to_owned(), home.clone()))
            .or_insert_with(|| {
                Arc::new(Self {
                    root: root.to_owned(),
                    only_notes,
                    state: Mutex::new(State {
                        index: Index::default(),
                        memory: Memory::open(home.as_ref().map(|home| home.join("memory.jsonl"))),
                        looked: None,
                        unsaved: false,
                    }),
                    home,
                })
            });
        Arc::clone(project)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// The state with the changes since the last look, which were made for the request `why`.
    fn look(&self, why: &str, now: bool) -> MutexGuard<'_, State> {
        let mut state = self.lock();
        if self.only_notes {
            state.memory.reload();
            return state;
        }
        let due = state
            .looked
            .is_none_or(|(at, took)| now || at.elapsed() > PAUSE.max(took * SHARE));
        if !due {
            return state;
        }
        let begun = Instant::now();
        let file = self.home.as_ref().map(|home| home.join("index"));
        let first = state.looked.is_none();
        let mut is_new = false;
        if first {
            match file.as_deref().and_then(Index::load) {
                Some(index) => state.index = index,
                None => is_new = true,
            }
        }
        let changes = state.index.refresh(&self.root);
        state.unsaved |= !changes.is_empty();
        if !is_new {
            let State { memory, .. } = &mut *state;
            // Without its memory a project can still be worked on.
            let _ = memory.changes(&self.root, changes, why);
        }
        if let Some(file) = file.filter(|_| state.unsaved) {
            state.unsaved = state.index.save(&file).is_err();
        }
        state.looked = Some((begun, begun.elapsed()));
        state
    }

    /// The folder to know for work in `folder`: that of the whole repository, if it is one.
    pub fn root_for(folder: &Path) -> PathBuf {
        let mut above = folder.ancestors();
        let top = above.find(|folder| folder.join(".git").exists());
        top.filter(|top| is_project(top))
            .unwrap_or(folder)
            .to_owned()
    }

    /// Whether this can be a project, and not everything that a user or a disk has.
    pub fn is_one(&self) -> bool {
        is_project(&self.root)
    }

    /// A project with programs in it, and not only notes or texts.
    pub fn is_code(&self) -> bool {
        if self.only_notes || !self.is_one() {
            return false;
        }
        let state = self.look("", false);
        let mut files = state.index.files.keys();
        files.any(|path| symbols::language(path).is_some_and(|language| language != "Markdown"))
    }

    /// See what has changed, unless that was done lately.
    pub fn look_again(&self) {
        if self.is_one() {
            drop(self.look("", false));
        }
    }

    /// The same for the request `why`, which led to the changes.
    pub fn look_for(&self, why: &str) {
        if self.is_one() {
            drop(self.look(why, false));
        }
    }

    /// See that the file at `path` was written for the request `why`.
    pub fn wrote(&self, path: &str, why: &str) {
        let mut state = self.look("", false);
        let path = path.trim().replace('\\', "/");
        let path = path.trim_start_matches("./").trim_start_matches('/');
        // With its full path, it is seen together with all others.
        if self.only_notes || Path::new(path).is_absolute() {
            drop(state);
            return self.refresh(why);
        }
        let changes = state.index.update(&self.root, path);
        state.unsaved |= changes.is_some();
        let _ = state
            .memory
            .changes(&self.root, changes.into_iter().collect(), why);
    }

    /// See what has changed, now. `why` is the request that led to it, if it is known.
    pub fn refresh(&self, why: &str) {
        if self.is_one() {
            drop(self.look(why, true));
        }
    }

    /// Keep a fact for later conversations. False if it is known already.
    pub fn remember(&self, text: &str) -> std::io::Result<bool> {
        self.lock().memory.note(text)
    }

    /// Keep what the user asked for and how the answer began.
    pub fn done(&self, asked: &str, answer: &str) {
        let _ = self.lock().memory.task(asked, answer);
    }

    /// Forget the entry of the memory with this id, or all of them.
    pub fn forget(&self, id: Option<&str>) -> std::io::Result<bool> {
        self.lock().memory.forget(id)
    }

    /// All that is remembered, the latest last.
    pub fn entries(&self) -> Vec<memory::Entry> {
        let mut state = self.look("", false);
        state.memory.reload();
        state.memory.entries.clone()
    }

    /// Does the project define or have a file with this name?
    pub fn has(&self, name: &str) -> bool {
        let state = self.look("", false);
        let mut files = state.index.files.iter();
        files.any(|(path, file)| {
            let symbols = file.facts.iter().flat_map(|facts| &facts.symbols);
            path.rsplit('/').next() == Some(name)
                || path == name
                || symbols.into_iter().any(|symbol| *symbol.name == *name)
        })
    }
}

fn is_project(root: &Path) -> bool {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    let home = home.and_then(|home| std::fs::canonicalize(home).ok());
    root.parent().is_some() && home.is_none_or(|home| !home.starts_with(root))
}

/// The folder for what is known about a project: its name, and a sum of the whole path.
fn name_of(root: &Path) -> String {
    let name = root
        .file_name()
        .map_or("root".into(), |name| name.to_string_lossy());
    let plain = |c: char| {
        if c.is_ascii_alphanumeric() || "-_".contains(c) {
            c
        } else {
            '-'
        }
    };
    let name: String = name.chars().take(40).map(plain).collect();
    let path = root.to_string_lossy();
    // Windows does not tell apart names that differ in the case of their letters.
    let path = if cfg!(windows) {
        path.to_lowercase()
    } else {
        path.into_owned()
    };
    format!("{name}-{:08x}", symbols::sum(&path))
}
