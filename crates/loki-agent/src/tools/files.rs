//! The files a model may see: those below one folder, whatever path it asks for.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use crate::rank;

/// Largest text file that is read.
const LARGEST: u64 = 8 << 20;
/// Files that a listing or a search looks at.
const MOST_FILES: usize = 5000;
/// Folders that hold copies and products, not work.
const SKIPPED: [&str; 8] = [
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "dist",
    "build",
    ".next",
];

#[derive(Debug, thiserror::Error)]
pub enum FileError {
    #[error("'{0}' is outside of the folder. Use paths relative to it, like notes/plan.md.")]
    Outside(String),
    #[error("There is no file '{0}'.{1}")]
    Missing(String, String),
    #[error("'{0}' is not a text file.")]
    Binary(String),
    #[error("'{0}' is larger than 8 MB.")]
    TooLarge(String),
    #[error("{0}")]
    Edit(String),
    #[error("'{0}': {1}")]
    Io(String, io::Error),
}

/// A folder and everything below it.
#[derive(Debug, Clone)]
pub struct Folder {
    root: PathBuf,
}

/// A path as people and programs write it. Windows gives whole paths in a long form,
/// `\\?\C:\files`, that many programs do not understand.
pub fn plain_path(path: &Path) -> String {
    let path = path.to_string_lossy();
    match path.strip_prefix(r"\\?\UNC\") {
        Some(share) => format!(r"\\{share}"),
        None => path.strip_prefix(r"\\?\").unwrap_or(&path).to_owned(),
    }
}

/// A file of a listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Relative to the folder, with `/`.
    pub path: String,
    pub bytes: u64,
}

impl Folder {
    /// The folder at `root`, which exists.
    pub fn open(root: &Path) -> io::Result<Self> {
        let root = fs::canonicalize(root)?;
        if !root.is_dir() {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a folder"));
        }
        Ok(Self { root })
    }

    /// Like [`Self::open`], for a folder that may not exist yet.
    pub fn create(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        Self::open(root)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The place of `path` on the disk, if it is below the folder. Links that lead out of
    /// it count as outside.
    pub fn place(&self, path: &str) -> Result<PathBuf, FileError> {
        let outside = || FileError::Outside(path.to_owned());
        let given = path.trim().replace('\\', "/");
        let mut place = self.root.clone();
        let relative = Path::new(&given);
        // Models like to repeat the full path that a command has printed.
        let relative = match fs::canonicalize(relative) {
            Ok(full) if relative.is_absolute() => match full.strip_prefix(&self.root) {
                Ok(inner) => inner.to_owned(),
                Err(_) => return Err(outside()),
            },
            _ => PathBuf::from(given.trim_start_matches("./").trim_start_matches('/')),
        };
        for part in relative.components() {
            match part {
                // A colon names a second stream of a file on Windows.
                Component::Normal(name) if !name.to_string_lossy().contains(':') => {
                    place.push(name);
                }
                Component::CurDir => {}
                Component::ParentDir if place != self.root => {
                    place.pop();
                }
                _ => return Err(outside()),
            }
        }
        let existing = place.ancestors().find(|place| place.exists());
        let real = existing.and_then(|place| fs::canonicalize(place).ok());
        if real.is_some_and(|real| real.starts_with(&self.root)) {
            Ok(place)
        } else {
            Err(outside())
        }
    }

    /// The text of a file.
    pub fn read(&self, path: &str) -> Result<String, FileError> {
        let bytes = self.read_bytes(path)?;
        if bytes.iter().take(8000).any(|&byte| byte == 0) {
            return Err(FileError::Binary(path.to_owned()));
        }
        let text = String::from_utf8(bytes)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());
        Ok(text
            .strip_prefix('\u{feff}')
            .map_or(text.clone(), str::to_owned))
    }

    pub fn read_bytes(&self, path: &str) -> Result<Vec<u8>, FileError> {
        let place = self.place(path)?;
        let io = |error| FileError::Io(path.to_owned(), error);
        let facts = match fs::metadata(&place) {
            Ok(facts) if facts.is_file() => facts,
            Ok(_) => return Err(self.missing(path)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Err(self.missing(path)),
            Err(error) => return Err(io(error)),
        };
        if facts.len() > LARGEST {
            return Err(FileError::TooLarge(path.to_owned()));
        }
        fs::read(&place).map_err(io)
    }

    /// Say which files a wrong name may have meant.
    fn missing(&self, path: &str) -> FileError {
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        let name = name.to_lowercase();
        let files = self.list();
        let mut close: Vec<&str> = files
            .iter()
            .map(|file| file.path.as_str())
            .filter(|path| path.to_lowercase().ends_with(&name))
            .collect();
        if close.is_empty() {
            close = files.iter().map(|file| file.path.as_str()).collect();
        }
        close.truncate(12);
        let hint = match close[..] {
            [] => " The folder is empty.".to_owned(),
            _ => format!(" There are: {}", close.join(", ")),
        };
        FileError::Missing(path.to_owned(), hint)
    }

    /// `path`, or a similar name if there is such a file already: `photo.jpg`, `photo-2.jpg`.
    pub fn free_name(&self, path: &str) -> Result<String, FileError> {
        let (folder, name) = path.rsplit_once('/').unwrap_or(("", path));
        let (stem, ending) = match name.rsplit_once('.') {
            Some((stem, ending)) if !stem.is_empty() => (stem, format!(".{ending}")),
            _ => (name, String::new()),
        };
        let mut free = path.to_owned();
        let mut number = 1;
        while self.place(&free)?.exists() {
            number += 1;
            let slash = if folder.is_empty() { "" } else { "/" };
            free = format!("{folder}{slash}{stem}-{number}{ending}");
        }
        Ok(free)
    }

    /// Replace or create a file, with the folders above it.
    pub fn write(&self, path: &str, text: &str) -> Result<(), FileError> {
        self.write_bytes(path, text.as_bytes())
    }

    pub fn write_bytes(&self, path: &str, bytes: &[u8]) -> Result<(), FileError> {
        let place = self.place(path)?;
        let io = |error| FileError::Io(path.to_owned(), error);
        if place == self.root || place.is_dir() {
            return Err(FileError::Outside(path.to_owned()));
        }
        if let Some(parent) = place.parent() {
            fs::create_dir_all(parent).map_err(io)?;
        }
        // Whoever reads the file meanwhile gets the old or the new one, never a part.
        let name = place.file_name().unwrap_or_default().to_string_lossy();
        let partial = place.with_file_name(format!(".{name}.partial"));
        fs::write(&partial, bytes)
            .and_then(|()| fs::rename(&partial, &place))
            .inspect_err(|_| {
                let _ = fs::remove_file(&partial);
            })
            .map_err(io)
    }

    /// All files, those of the top folder first.
    pub fn list(&self) -> Vec<Entry> {
        let mut found = Vec::new();
        let mut folders = std::collections::VecDeque::from([self.root.clone()]);
        while let Some(folder) = folders.pop_front() {
            let entries = fs::read_dir(&folder).into_iter().flatten().flatten();
            let mut entries: Vec<_> = entries.collect();
            entries.sort_by_key(|entry| entry.file_name());
            for entry in entries {
                // Links are not followed, so a listing ends and stays inside.
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                let name = entry.file_name().to_string_lossy().into_owned();
                if kind.is_dir() && !SKIPPED.contains(&name.as_str()) {
                    folders.push_back(entry.path());
                } else if kind.is_file() && !name.ends_with(".partial") {
                    let path = entry.path();
                    let path = path.strip_prefix(&self.root).unwrap_or(&path);
                    found.push(Entry {
                        path: path.to_string_lossy().replace('\\', "/"),
                        bytes: entry.metadata().map_or(0, |facts| facts.len()),
                    });
                    if found.len() == MOST_FILES {
                        return found;
                    }
                }
            }
        }
        found
    }

    /// Replace the one place of `old` in a file by `new`.
    pub fn edit(&self, path: &str, old: &str, new: &str) -> Result<(), FileError> {
        let text = self.read(path)?;
        let changed = replace_once(&text, old, new).map_err(FileError::Edit)?;
        self.write(path, &changed)
    }

    /// The passages of all text files that fit `query` best.
    pub fn search(&self, query: &str, most: usize) -> Vec<rank::Passage> {
        let files = self.list();
        // The names of files are in most of its questions, and in few of its passages.
        let names: std::collections::HashSet<String> = files
            .iter()
            .flat_map(|file| rank::words(&file.path))
            .collect();
        let kept = query.split_whitespace().filter(|word| {
            let words = rank::words(word);
            words.is_empty() || !words.iter().all(|word| names.contains(word))
        });
        let kept = kept.collect::<Vec<_>>().join(" ");
        let query = if kept.is_empty() { query } else { &kept };
        let files = files.into_iter();
        let texts = files
            .filter(|file| file.bytes < LARGEST)
            .filter_map(|file| Some((self.read(&file.path).ok()?, file.path)))
            .map(|(text, path)| (path, text));
        rank::search(texts, query, most)
    }
}

/// Replace `old`, which must occur exactly once. If it does not occur at all, lines that
/// differ from it only in the space around them count as well: models often get the
/// indentation wrong.
fn replace_once(text: &str, old: &str, new: &str) -> Result<String, String> {
    let windows = text.contains("\r\n");
    let plain = text.replace("\r\n", "\n");
    let (old, new) = (old.replace("\r\n", "\n"), new.replace("\r\n", "\n"));
    let finish = |changed: String| {
        if windows {
            changed.replace('\n', "\r\n")
        } else {
            changed
        }
    };
    if old.trim().is_empty() {
        return Err("'old' is empty. To write a whole file, use write_file.".to_owned());
    }
    match plain.matches(&old).count() {
        1 => return Ok(finish(plain.replacen(&old, &new, 1))),
        0 => {}
        count => {
            return Err(format!(
                "'old' occurs {count} times. Add lines around it so that it occurs once."
            ))
        }
    }
    let lines: Vec<&str> = plain.split('\n').collect();
    let wanted: Vec<&str> = old.trim_matches('\n').split('\n').collect();
    let same = |at: usize| {
        let lines = lines[at..].iter().zip(&wanted);
        lines.clone().count() == wanted.len() && lines.clone().all(|(a, b)| a.trim() == b.trim())
    };
    let places: Vec<usize> = (0..lines.len()).filter(|&at| same(at)).collect();
    match places[..] {
        [at] => {
            let indent = |line: &str| line.len() - line.trim_start().len();
            let (is, was) = (indent(lines[at]), indent(wanted[0]));
            let shifted = new.trim_matches('\n').split('\n').map(|line| {
                if line.trim().is_empty() {
                    String::new()
                } else if is >= was {
                    format!("{}{line}", &lines[at][..is - was])
                } else {
                    line[(was - is).min(indent(line))..].to_owned()
                }
            });
            let mut result: Vec<String> = lines[..at].iter().map(|&line| line.into()).collect();
            result.extend(shifted);
            result.extend(lines[at + wanted.len()..].iter().map(|&line| line.into()));
            Ok(finish(result.join("\n")))
        }
        [] => {
            let first = wanted.iter().find(|line| !line.trim().is_empty());
            let first = first.copied().unwrap_or_default();
            let near = lines
                .iter()
                .enumerate()
                .map(|(at, line)| (common_words(line, first), at))
                .max_by_key(|&(common, at)| (common, std::cmp::Reverse(at)));
            let near = match near {
                Some((common, at)) if common > 0 => {
                    let until = (at + wanted.len().clamp(3, 12)).min(lines.len());
                    format!(
                        " The closest place is line {}:\n{}",
                        at + 1,
                        lines[at..until].join("\n")
                    )
                }
                _ => " Read the file again.".to_owned(),
            };
            Err(format!("'old' does not occur in the file.{near}"))
        }
        _ => Err("'old' fits several places. Add lines around it.".to_owned()),
    }
}

fn common_words(a: &str, b: &str) -> usize {
    let words = |text: &str| -> std::collections::HashSet<String> {
        text.split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|word| word.len() > 1)
            .map(str::to_owned)
            .collect()
    };
    words(a).intersection(&words(b)).count()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A folder that is deleted with the test.
    pub(crate) struct Temporary(pub(crate) Folder);

    impl Temporary {
        pub(crate) fn new(name: &str) -> Self {
            let id = std::process::id();
            let root = std::env::temp_dir().join(format!("loki-agent-{name}-{id}"));
            let _ = fs::remove_dir_all(&root);
            Self(Folder::create(&root).unwrap())
        }
    }

    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(self.0.root());
        }
    }

    #[test]
    fn paths_are_shown_without_the_long_form() {
        let plain = |path: &str| plain_path(Path::new(path));
        assert_eq!(plain(r"\\?\C:\files"), r"C:\files");
        assert_eq!(plain(r"\\?\UNC\server\share"), r"\\server\share");
        assert_eq!(plain("/home/me"), "/home/me");
    }

    #[test]
    fn nothing_outside_of_the_folder_can_be_reached() {
        let folder = Temporary::new("outside");
        let folder = &folder.0;
        folder.write("a/b.txt", "one").unwrap();
        for path in [
            "../x",
            "a/../../x",
            "C:/Windows/win.ini",
            "a/b.txt:hidden",
            "",
        ] {
            assert!(folder.write(path, "x").is_err(), "{path}");
        }
        if cfg!(windows) {
            assert!(folder.read("C:\\Windows\\win.ini").is_err());
        } else {
            assert!(folder.read("/etc/passwd").is_err());
        }
        assert_eq!(folder.read("a/../a/./b.txt").unwrap(), "one");
        assert_eq!(folder.read("\\a\\b.txt").unwrap(), "one");
        let full = folder.root().join("a/b.txt");
        assert_eq!(folder.read(&full.to_string_lossy()).unwrap(), "one");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", folder.root().join("link")).unwrap();
            assert!(folder.read("link/passwd").is_err());
            assert!(folder.write("link/x", "x").is_err());
        }
    }

    #[test]
    fn a_wrong_name_is_answered_with_the_right_ones() {
        let folder = Temporary::new("names");
        folder.0.write("data/sales.csv", "a,b").unwrap();
        let error = folder.0.read("sales.csv").unwrap_err().to_string();
        assert!(error.contains("data/sales.csv"), "{error}");
        folder.0.write_bytes("photo.png", &[1, 0, 2]).unwrap();
        assert!(matches!(
            folder.0.read("photo.png"),
            Err(FileError::Binary(_))
        ));
        let paths: Vec<_> = folder.0.list().into_iter().map(|file| file.path).collect();
        assert_eq!(paths, ["photo.png", "data/sales.csv"]);
    }

    #[test]
    fn edits_forgive_indentation_only() {
        let text = "fn a() {\n    if x {\n        one();\n    }\n}\n";
        let edit = |old, new| replace_once(text, old, new);
        assert_eq!(edit("one()", "two()").unwrap(), text.replace("one", "two"));
        let shifted = edit("if x {\n    one();\n}", "if y {\n    two();\n}").unwrap();
        assert_eq!(shifted, "fn a() {\n    if y {\n        two();\n    }\n}\n");
        let far = edit("if z {\n one();", "").unwrap_err();
        assert!(far.contains("closest place is line 2"), "{far}");
        assert!(edit("}", "").unwrap_err().contains("2 times"));
        assert_eq!(
            replace_once("a\r\nb\r\n", "a\nb", "c\nd").unwrap(),
            "c\r\nd\r\n"
        );
    }
}
