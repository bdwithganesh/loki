//! What must not be forgotten between conversations: notes, what was asked, and what was
//! changed in which file. One line of JSON each, always added at the end.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::index::{Change, What};
use super::symbols;

/// Beyond this size old changes are dropped, notes never.
const LARGEST: u64 = 1 << 20;
const KEPT: usize = 1500;
/// Characters of a note.
const LONGEST_NOTE: usize = 600;
/// More files at once are another version of the project, not work on it.
const AT_ONCE: usize = 40;
/// Definitions that are named for one change.
const NAMES: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// Seconds since 1970.
    pub at: u64,
    #[serde(flatten)]
    pub what: Kept,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kept {
    Note {
        text: String,
    },
    /// What the user wanted, and how the answer began.
    Task {
        asked: String,
        answer: String,
    },
    Change {
        path: String,
        /// `new`, `changed` or `gone`.
        how: String,
        /// When the file was written, by which the same change is known again.
        #[serde(default)]
        written: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        added: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        altered: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        removed: Vec<String>,
        /// The request that led to it, if it was made here.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        why: String,
    },
}

impl Entry {
    fn now(what: Kept) -> Self {
        Self { at: now(), what }
    }

    /// The name by which a user can delete it.
    pub fn id(&self) -> String {
        let text = serde_json::to_string(self).unwrap_or_default();
        format!("{:x}-{:08x}", self.at, symbols::sum(&text))
    }
}

pub(super) fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |now| now.as_secs())
}

/// The first `most` characters in one line.
pub(super) fn begin(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= most {
        return line;
    }
    let short: String = line.chars().take(most).collect();
    format!("{}…", short.trim_end())
}

#[derive(Debug, Default)]
pub struct Memory {
    file: Option<PathBuf>,
    /// Bytes of the file that are in `entries`: another program may have added some.
    read: u64,
    pub entries: Vec<Entry>,
}

impl Memory {
    /// What `file` holds. Without one everything is forgotten with the program.
    pub fn open(file: Option<PathBuf>) -> Self {
        let mut memory = Self {
            file,
            ..Self::default()
        };
        memory.reload();
        if memory.read > LARGEST {
            // Another program keeps its own copy and only adds, so nothing gets lost.
            let _ = memory.rewrite(|_| true);
        }
        memory
    }

    /// Read what other programs have added.
    pub fn reload(&mut self) {
        let Some(file) = &self.file else { return };
        let bytes = fs::metadata(file).map_or(0, |about| about.len());
        if bytes == self.read {
            return;
        }
        let text = fs::read(file).unwrap_or_default();
        self.read = text.len() as u64;
        // A line that a program was killed in is left out.
        let lines = text.split(|&byte| byte == b'\n');
        self.entries = lines
            .filter_map(|line| serde_json::from_slice(line).ok())
            .collect();
    }

    fn add(&mut self, entries: Vec<Entry>) -> std::io::Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut text = String::new();
        for entry in &entries {
            text.push_str(&serde_json::to_string(entry)?);
            text.push('\n');
        }
        if let Some(path) = &self.file {
            if let Some(folder) = path.parent() {
                fs::create_dir_all(folder)?;
            }
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            // In one piece, so that lines of two programs do not mix.
            file.write_all(text.as_bytes())?;
            self.read += text.len() as u64;
        }
        self.entries.extend(entries);
        Ok(())
    }

    /// Write the file anew with the entries that `stays` is true for.
    fn rewrite(&mut self, stays: impl Fn(&Entry) -> bool) -> std::io::Result<()> {
        let mut spare = self.entries.len().saturating_sub(KEPT);
        self.entries.retain(|entry| {
            let is_note = matches!(entry.what, Kept::Note { .. });
            let old = !is_note && spare > 0;
            spare -= usize::from(old);
            !old && stays(entry)
        });
        let Some(path) = &self.file else {
            return Ok(());
        };
        let mut text = String::new();
        for entry in &self.entries {
            text.push_str(&serde_json::to_string(entry)?);
            text.push('\n');
        }
        let partial = path.with_extension(format!("{}.partial", std::process::id()));
        fs::write(&partial, &text)?;
        fs::rename(&partial, path)?;
        self.read = text.len() as u64;
        Ok(())
    }

    /// Keep a fact. False if it is known already.
    pub fn note(&mut self, text: &str) -> std::io::Result<bool> {
        self.reload();
        let text = begin(text, LONGEST_NOTE);
        let words =
            |text: &str| -> HashSet<String> { crate::rank::words(text).into_iter().collect() };
        let new = words(&text);
        let known = self.notes().any(|(_, note)| words(note) == new);
        if known || new.is_empty() {
            return Ok(false);
        }
        self.add(vec![Entry::now(Kept::Note { text })])?;
        Ok(true)
    }

    pub fn task(&mut self, asked: &str, answer: &str) -> std::io::Result<()> {
        self.reload();
        let task = Kept::Task {
            asked: begin(asked, 300),
            answer: begin(answer, 400),
        };
        self.add(vec![Entry::now(task)])
    }

    /// Forget the entry with this id, or all.
    pub fn forget(&mut self, id: Option<&str>) -> std::io::Result<bool> {
        self.reload();
        let before = self.entries.len();
        match id {
            Some(id) => self.rewrite(|entry| entry.id() != id)?,
            None => self.rewrite(|_| false)?,
        }
        Ok(self.entries.len() < before)
    }

    /// Record what happened to files, with `written` telling when each was.
    pub fn changes(&mut self, root: &Path, changes: Vec<Change>, why: &str) -> std::io::Result<()> {
        if changes.is_empty() {
            return Ok(());
        }
        self.reload();
        if changes.len() > AT_ONCE {
            let some: Vec<&str> = changes.iter().take(5).map(|change| &*change.path).collect();
            let text = format!(
                "{} files at once, such as {}",
                changes.len(),
                some.join(", ")
            );
            let change = Kept::Change {
                path: text,
                how: "changed".to_owned(),
                written: 0,
                added: Vec::new(),
                altered: Vec::new(),
                removed: Vec::new(),
                why: begin(why, 160),
            };
            return self.add(vec![Entry::now(change)]);
        }
        let mut entries = Vec::new();
        for change in changes {
            let about = fs::metadata(root.join(&change.path)).and_then(|about| about.modified());
            let written = about
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok());
            let written = written.map_or(0, |time| time.as_millis() as u64);
            let how = match change.what {
                What::New => "new",
                What::Gone => "gone",
                What::Changed => "changed",
            };
            // Another program may have seen it first.
            let is_same = |entry: &Entry| match &entry.what {
                Kept::Change {
                    path,
                    how: other,
                    written: when,
                    why: known,
                    ..
                } => {
                    let recent = written > 0 || entry.at + 60 > now();
                    let same = *path == change.path && other == how && *when == written;
                    // It did not have to know what for.
                    same && recent && (!known.is_empty() || why.is_empty())
                }
                _ => false,
            };
            if self.entries.iter().rev().take(200).any(is_same) {
                continue;
            }
            let short = |mut names: Vec<String>| {
                let more = names.len().saturating_sub(NAMES);
                names.truncate(NAMES);
                if more > 0 {
                    names.push(format!("{more} more"));
                }
                names
            };
            entries.push(Entry::now(Kept::Change {
                path: change.path,
                how: how.to_owned(),
                written,
                added: short(change.added),
                altered: short(change.altered),
                removed: if how == "gone" {
                    Vec::new()
                } else {
                    short(change.removed)
                },
                why: begin(why, 160),
            }));
        }
        self.add(entries)
    }

    /// Notes with their time, the latest first.
    pub fn notes(&self) -> impl Iterator<Item = (u64, &str)> {
        self.entries
            .iter()
            .rev()
            .filter_map(|entry| match &entry.what {
                Kept::Note { text } => Some((entry.at, text.as_str())),
                _ => None,
            })
    }

    /// Requests with the beginning of the answer, the latest first.
    pub fn tasks(&self) -> impl Iterator<Item = (u64, &str, &str)> {
        self.entries
            .iter()
            .rev()
            .filter_map(|entry| match &entry.what {
                Kept::Task { asked, answer } => Some((entry.at, asked.as_str(), answer.as_str())),
                _ => None,
            })
    }

    /// What was changed, one line for each file, the latest first.
    pub fn changed(&self) -> Vec<Changed<'_>> {
        let mut files: Vec<Changed> = Vec::new();
        for entry in self.entries.iter().rev() {
            let Kept::Change {
                path,
                how,
                added,
                altered,
                removed,
                why,
                ..
            } = &entry.what
            else {
                continue;
            };
            let at = files.iter().position(|file| file.path == path);
            let at = at.unwrap_or_else(|| {
                files.push(Changed {
                    path,
                    how,
                    at: entry.at,
                    times: 0,
                    names: Vec::new(),
                    why: Vec::new(),
                });
                files.len() - 1
            });
            let file = &mut files[at];
            file.times += 1;
            let signs = [("+", added), ("", altered), ("-", removed)];
            for (sign, names) in signs {
                for name in names {
                    let known = |(_, other): &(&str, &String)| *other == name;
                    if !file.names.iter().any(known) {
                        file.names.push((sign, name));
                    }
                }
            }
            if !why.is_empty() && !file.why.contains(&why.as_str()) {
                file.why.push(why);
            }
        }
        files
    }
}

/// All known changes of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Changed<'a> {
    pub path: &'a str,
    /// What happened last: `new`, `changed` or `gone`.
    pub how: &'a str,
    pub at: u64,
    pub times: usize,
    /// Definitions, with `+` for new and `-` for removed ones.
    pub names: Vec<(&'a str, &'a String)>,
    /// The requests that led to it.
    pub why: Vec<&'a str>,
}

/// `3 hours ago`.
pub fn ago(at: u64) -> String {
    let seconds = now().saturating_sub(at);
    let (count, unit) = match seconds {
        0..=89 => return "just now".to_owned(),
        90..=5399 => ((seconds + 30) / 60, "minute"),
        5400..=129_599 => ((seconds + 1800) / 3600, "hour"),
        _ => ((seconds + 43_200) / 86_400, "day"),
    };
    format!("{count} {unit}{} ago", if count == 1 { "" } else { "s" })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(path: &str, added: &[&str], altered: &[&str]) -> Change {
        let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        Change {
            path: path.to_owned(),
            what: What::Changed,
            added: names(added),
            removed: Vec::new(),
            altered: names(altered),
        }
    }

    #[test]
    fn everything_is_there_after_a_restart() {
        let folder = std::env::temp_dir().join(format!("loki-memory-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("a.rs"), "").unwrap();
        let file = folder.join("memory.jsonl");
        let mut memory = Memory::open(Some(file.clone()));
        assert!(memory.note("Tests run with\n `cargo test`.").unwrap());
        assert!(!memory.note("tests run with cargo test").unwrap());
        memory
            .changes(&folder, vec![change("a.rs", &["one"], &[])], "Add one")
            .unwrap();
        // The same change, seen by another program that has not read the file since.
        let mut other = Memory::open(None);
        other.file = Some(file.clone());
        other
            .changes(&folder, vec![change("a.rs", &["one"], &[])], "")
            .unwrap();
        other.task("Add one", "Done: it is there.").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(folder.join("a.rs"), "x").unwrap();
        memory
            .changes(
                &folder,
                vec![change("a.rs", &[], &["one", "two"])],
                "Fix two",
            )
            .unwrap();

        let mut memory = Memory::open(Some(file.clone()));
        assert_eq!(memory.entries.len(), 4);
        let notes: Vec<_> = memory.notes().map(|(_, text)| text).collect();
        assert_eq!(notes, ["Tests run with `cargo test`."]);
        assert_eq!(memory.tasks().next().unwrap().1, "Add one");
        let changed = memory.changed();
        assert_eq!(changed.len(), 1);
        assert_eq!(
            (changed[0].times, &changed[0].why[..]),
            (2, &["Fix two", "Add one"][..])
        );
        assert_eq!(changed[0].names.len(), 2);

        let id = memory.entries[0].id();
        assert!(memory.forget(Some(&id)).unwrap());
        assert!(!memory.forget(Some(&id)).unwrap());
        assert_eq!(Memory::open(Some(file.clone())).entries.len(), 3);
        let many = (0..50)
            .map(|i| change(&format!("f{i}"), &[], &[]))
            .collect();
        memory.changes(&folder, many, "").unwrap();
        assert!(memory.changed()[0]
            .path
            .starts_with("50 files at once, such as f0"));
        memory.forget(None).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn times_are_said_like_people_do() {
        let before = |seconds| ago(now() - seconds);
        assert_eq!(before(5), "just now");
        assert_eq!(before(600), "10 minutes ago");
        assert_eq!(before(7200), "2 hours ago");
        assert_eq!(before(3 * 86_400), "3 days ago");
    }
}
