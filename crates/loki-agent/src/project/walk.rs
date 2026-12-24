//! The files of a folder, without those that its `.gitignore` files name.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::UNIX_EPOCH;

/// A file, as a listing shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Relative to the folder, with `/`.
    pub path: String,
    pub bytes: u64,
    /// When it was written last, in milliseconds since 1970.
    pub changed: u64,
}

/// Folders that never hold work.
const NEVER: [&str; 7] = [
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    ".loki-cache",
];
/// Folders that hold copies and products, where no `.gitignore` says so.
const PRODUCTS: [&str; 4] = ["target", "dist", "build", ".next"];

/// Up to `most` files below `root`, those of the top folder first.
pub fn walk(root: &Path, most: usize) -> Vec<Entry> {
    // Rules may stand above a folder that is only a part of a repository.
    let top = root.ancestors().find(|folder| folder.join(".git").exists());
    let prefix = top.and_then(|top| root.strip_prefix(top).ok());
    let mut prefix = prefix.map_or(String::new(), slashes);
    if !prefix.is_empty() {
        prefix.push('/');
    }
    let mut rules = None;
    if let Some(top) = top.filter(|top| *top != root) {
        let mut above: Vec<&Path> = root.ancestors().skip(1).collect();
        above.retain(|folder| folder.starts_with(top));
        for folder in above.into_iter().rev() {
            let base = folder.strip_prefix(top).map_or(String::new(), slashes);
            let base = if base.is_empty() { base } else { base + "/" };
            rules = Rules::read(folder, base.len(), rules);
        }
    }
    let queue = Queue {
        state: Mutex::new(State {
            folders: vec![(root.to_owned(), prefix.clone(), rules)],
            busy: 0,
            found: Vec::new(),
        }),
        news: Condvar::new(),
        most,
        is_repository: top.is_some(),
    };
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get().min(16));
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|| queue.work());
        }
        queue.work();
    });
    let state = queue.state.into_inner();
    let mut found = state.unwrap_or_else(|error| error.into_inner()).found;
    for entry in &mut found {
        entry.path.drain(..prefix.len());
    }
    found.sort_by_cached_key(|entry| {
        let folder = entry.path.rsplit_once('/').map_or("", |(folder, _)| folder);
        (
            entry.path.matches('/').count(),
            folder.to_owned(),
            entry.path.clone(),
        )
    });
    found.truncate(most);
    found
}

fn slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

type Waiting = (PathBuf, String, Option<Arc<Rules>>);

struct State {
    folders: Vec<Waiting>,
    /// Threads that may still find folders.
    busy: usize,
    found: Vec<Entry>,
}

struct Queue {
    state: Mutex<State>,
    news: Condvar,
    most: usize,
    is_repository: bool,
}

impl Queue {
    fn work(&self) {
        let lock = || self.state.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            let mut state = lock();
            let folder = loop {
                // The order is the same for every number of threads only if all are read, so a
                // folder with too many files is read a little further than necessary.
                if state.found.len() >= self.most.saturating_mul(2) {
                    state.folders.clear();
                }
                if let Some(folder) = state.folders.pop() {
                    state.busy += 1;
                    break folder;
                }
                if state.busy == 0 {
                    self.news.notify_all();
                    return;
                }
                state = self
                    .news
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
            };
            drop(state);
            let (files, folders) = self.read(folder);
            let mut state = lock();
            state.busy -= 1;
            state.found.extend(files);
            state.folders.extend(folders);
            drop(state);
            self.news.notify_all();
        }
    }

    fn read(&self, (folder, prefix, rules): Waiting) -> (Vec<Entry>, Vec<Waiting>) {
        let (mut files, mut folders) = (Vec::new(), Vec::new());
        let entries: Vec<_> = fs::read_dir(&folder)
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        let rules = if entries
            .iter()
            .any(|entry| entry.file_name() == ".gitignore")
        {
            Rules::read(&folder, prefix.len(), rules)
        } else {
            rules
        };
        let excluded = |path: &str, is_folder: bool| {
            let rules = rules.as_ref();
            rules.is_some_and(|rules| rules.exclude(path, is_folder))
        };
        for entry in entries {
            // Links are not followed, so a walk ends and stays inside.
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = format!("{prefix}{name}");
            if kind.is_dir() {
                let name = name.as_str();
                let skipped = NEVER.contains(&name)
                    || (!self.is_repository && PRODUCTS.contains(&name))
                    || excluded(&path, true);
                if !skipped {
                    folders.push((entry.path(), path + "/", rules.clone()));
                }
            } else if kind.is_file() && !name.ends_with(".partial") && !excluded(&path, false) {
                let about = entry.metadata().ok();
                let changed = about.as_ref().and_then(|about| about.modified().ok());
                let changed = changed.and_then(|time| time.duration_since(UNIX_EPOCH).ok());
                files.push(Entry {
                    path,
                    bytes: about.map_or(0, |about| about.len()),
                    changed: changed.map_or(0, |time| time.as_millis() as u64),
                });
            }
        }
        (files, folders)
    }
}

/// The patterns of a `.gitignore`, and those of the folders above it.
struct Rules {
    above: Option<Arc<Rules>>,
    /// Length of the path of its folder, with the slash.
    base: usize,
    patterns: Vec<Pattern>,
}

struct Pattern {
    /// Between the slashes; `**` stands for any number of folders.
    parts: Vec<String>,
    /// Counts from the folder of the file on, not at any depth.
    fixed: bool,
    only_folders: bool,
    /// Takes back what an earlier pattern excludes.
    include: bool,
}

impl Rules {
    fn read(folder: &Path, base: usize, above: Option<Arc<Self>>) -> Option<Arc<Self>> {
        let Ok(text) = fs::read(folder.join(".gitignore")) else {
            return above;
        };
        let text = String::from_utf8_lossy(&text);
        let patterns = text.lines().filter_map(Pattern::parse).collect();
        Some(Arc::new(Self {
            above,
            base,
            patterns,
        }))
    }

    fn exclude(&self, path: &str, is_folder: bool) -> bool {
        let mut rules = Some(self);
        while let Some(here) = rules {
            let inner = &path[here.base.min(path.len())..];
            // The last pattern that fits decides.
            let fits = |pattern: &&Pattern| pattern.fits(inner, is_folder);
            if let Some(pattern) = here.patterns.iter().rev().find(fits) {
                return !pattern.include;
            }
            rules = here.above.as_deref();
        }
        false
    }
}

impl Pattern {
    fn parse(line: &str) -> Option<Self> {
        let line = line.trim_end_matches(['\r', ' ', '\t']);
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let (include, line) = match line.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, line),
        };
        let line = line.strip_prefix('\\').unwrap_or(line);
        let (line, only_folders) = match line.strip_suffix('/') {
            Some(rest) => (rest, true),
            None => (line, false),
        };
        let fixed = line.contains('/');
        let parts = line.trim_start_matches('/').split('/').map(str::to_owned);
        let parts: Vec<String> = parts.collect();
        (!parts.concat().is_empty()).then_some(Self {
            parts,
            fixed,
            only_folders,
            include,
        })
    }

    fn fits(&self, path: &str, is_folder: bool) -> bool {
        if self.only_folders && !is_folder {
            return false;
        }
        if !self.fixed {
            let name = path.rsplit('/').next().unwrap_or(path);
            return glob(self.parts[0].as_bytes(), name.as_bytes());
        }
        let path: Vec<&str> = path.split('/').collect();
        wild(
            &self.parts,
            &path,
            |part| part == "**",
            |part, name| glob(part.as_bytes(), name.as_bytes()),
        )
    }
}

/// Does `pattern` fit all of `text`? Those of its elements that are `any` stand for any
/// number of elements. The time is limited by the product of the lengths.
fn wild<P, T>(
    pattern: &[P],
    text: &[T],
    any: impl Fn(&P) -> bool,
    same: impl Fn(&P, &T) -> bool,
) -> bool {
    let (mut p, mut t) = (0, 0);
    let mut back: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && any(&pattern[p]) {
            back = Some((p, t));
            p += 1;
        } else if p < pattern.len() && same(&pattern[p], &text[t]) {
            p += 1;
            t += 1;
        } else if let Some((star, from)) = back {
            back = Some((star, from + 1));
            p = star + 1;
            t = from + 1;
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(any)
}

/// A name against a pattern with `*`, `?` and `[a-z]`.
fn glob(pattern: &[u8], name: &[u8]) -> bool {
    enum Piece<'a> {
        Any,
        One,
        Byte(u8),
        Class(&'a [u8], bool),
    }
    let mut pieces = Vec::new();
    let mut at = 0;
    while at < pattern.len() {
        match pattern[at] {
            b'*' => pieces.push(Piece::Any),
            b'?' => pieces.push(Piece::One),
            b'\\' if at + 1 < pattern.len() => {
                at += 1;
                pieces.push(Piece::Byte(pattern[at]));
            }
            b'[' => {
                let not = matches!(pattern.get(at + 1), Some(b'!' | b'^'));
                let from = at + 1 + usize::from(not);
                // A bracket at the first place is a character of the class.
                let end = (from + 1..pattern.len()).find(|&end| pattern[end] == b']');
                match end {
                    Some(end) => {
                        pieces.push(Piece::Class(&pattern[from..end], not));
                        at = end;
                    }
                    None => pieces.push(Piece::Byte(b'[')),
                }
            }
            byte => pieces.push(Piece::Byte(byte)),
        }
        at += 1;
    }
    wild(
        &pieces,
        name,
        |piece| matches!(piece, Piece::Any),
        |piece, &byte| match piece {
            Piece::Any => false,
            Piece::One => true,
            Piece::Byte(wanted) => *wanted == byte,
            Piece::Class(class, not) => {
                let mut inside = false;
                let mut at = 0;
                while at < class.len() {
                    if at + 2 < class.len() && class[at + 1] == b'-' {
                        inside |= (class[at]..=class[at + 2]).contains(&byte);
                        at += 3;
                    } else {
                        inside |= class[at] == byte;
                        at += 1;
                    }
                }
                inside != *not
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::tests::Temporary;

    fn fits(pattern: &str, path: &str, is_folder: bool) -> bool {
        Pattern::parse(pattern).unwrap().fits(path, is_folder)
    }

    #[test]
    fn patterns_mean_what_git_says() {
        assert!(fits("*.log", "a/b/x.log", false));
        assert!(!fits("*.log", "a/b/x.logs", false));
        assert!(fits("/out", "out", true));
        assert!(!fits("/out", "a/out", true));
        assert!(fits("out/", "a/out", true));
        assert!(!fits("out/", "a/out", false));
        assert!(fits("a/**/z", "a/z", true));
        assert!(fits("a/**/z", "a/b/c/z", true));
        assert!(fits("**/cache", "x/y/cache", true));
        assert!(fits("docs/*.md", "docs/a.md", false));
        assert!(!fits("docs/*.md", "docs/a/b.md", false));
        assert!(fits("file[0-9].t?t", "file7.txt", false));
        assert!(!fits("file[!0-9]", "file7", false));
        assert!(fits("\\#x", "#x", false));
        assert!(Pattern::parse("# a comment").is_none());
        // Many stars must not take forever.
        let many = "*a".repeat(30) + "b";
        assert!(!fits(&many, &"a".repeat(200), false));
    }

    #[test]
    fn what_git_ignores_is_not_work() {
        let folder = Temporary::new("walk");
        let folder = &folder.0;
        for (path, text) in [
            (".gitignore", "*.log\n/target/\n!keep.log\nsecret/*\n"),
            ("a.rs", ""),
            ("x.log", ""),
            ("keep.log", ""),
            ("target/a.rs", ""),
            ("src/target/b.rs", ""),
            ("src/.gitignore", "gen/\n!x.log\n"),
            ("src/gen/c.rs", ""),
            ("src/x.log", ""),
            ("secret/key", ""),
            ("node_modules/m/index.js", ""),
            (".git/config", ""),
        ] {
            folder.write(path, text).unwrap();
        }
        let paths = |root: &Path| -> Vec<String> {
            let files = walk(root, 100).into_iter();
            files.map(|file| file.path).collect()
        };
        assert_eq!(
            paths(folder.root()),
            [
                ".gitignore",
                "a.rs",
                "keep.log",
                "src/.gitignore",
                "src/x.log",
                "src/target/b.rs"
            ]
        );
        // The rules of the repository count in a part of it as well.
        folder.write("src/deep/y.log", "").unwrap();
        folder.write("src/deep/y.rs", "").unwrap();
        assert_eq!(paths(&folder.root().join("src/deep")), ["y.rs"]);
        assert_eq!(walk(folder.root(), 2).len(), 2);
    }
}
