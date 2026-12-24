//! The map of a project: every file with what it defines. It is kept on the disk, and only
//! files that have changed are read again.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::symbols::{self, Facts, Kind, Symbol};
use super::walk::{walk, Entry};

/// Files of a project that are known.
const MOST_FILES: usize = 400_000;
/// Longer ones are data or generated.
const LONGEST: u64 = 2 << 20;
const FORMAT: &str = "loki-project 1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    pub bytes: u64,
    pub changed: u64,
    /// Not for pictures, archives and very long files.
    pub facts: Option<Facts>,
}

#[derive(Debug, Default)]
pub struct Index {
    /// By path. The order makes everything of a folder a range.
    pub files: BTreeMap<String, File>,
}

/// What happened to a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub path: String,
    pub what: What,
    /// Definitions that are new, gone, or have another text.
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub altered: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum What {
    New,
    Gone,
    Changed,
}

/// Endings of files that hold no text.
const DATA: [&str; 57] = [
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "ico",
    "bmp",
    "tif",
    "tiff",
    "psd",
    "pdf",
    "zip",
    "gz",
    "tgz",
    "bz2",
    "xz",
    "zst",
    "7z",
    "rar",
    "tar",
    "jar",
    "class",
    "exe",
    "dll",
    "so",
    "dylib",
    "a",
    "o",
    "obj",
    "lib",
    "pdb",
    "rlib",
    "rmeta",
    "wasm",
    "bin",
    "dat",
    "db",
    "sqlite",
    "mp3",
    "mp4",
    "mkv",
    "avi",
    "mov",
    "wav",
    "ogg",
    "webm",
    "flac",
    "ttf",
    "otf",
    "woff",
    "woff2",
    "eot",
    "gguf",
    "safetensors",
    "pt",
    "onnx",
    "npy",
];

/// The text of a file, unless it is none.
pub(super) fn text_of(root: &Path, path: &str, bytes: u64) -> Option<String> {
    if bytes > LONGEST || DATA.contains(&symbols::ending(path).as_str()) {
        return None;
    }
    let bytes = fs::read(root.join(path)).ok()?;
    if bytes.iter().take(8000).any(|&byte| byte == 0) {
        return None;
    }
    Some(match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
    })
}

/// Do `work` for each of `items` with all processor cores, results in the same order.
pub(super) fn parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get().min(16));
    let threads = threads.min(items.len().div_ceil(8)).max(1);
    let next = AtomicUsize::new(0);
    let some = || {
        let mut done = Vec::new();
        loop {
            // Several at once, because most are short.
            let from = next.fetch_add(16, Ordering::Relaxed);
            if from >= items.len() {
                return done;
            }
            let until = (from + 16).min(items.len());
            done.extend((from..until).map(|at| (at, work(&items[at]))));
        }
    };
    let mut all: Vec<(usize, R)> = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(some)).collect();
        let mut all = some();
        for other in others {
            match other.join() {
                Ok(done) => all.extend(done),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        all
    });
    all.sort_by_key(|(at, _)| *at);
    all.into_iter().map(|(_, result)| result).collect()
}

impl Index {
    /// Read what has changed below `root` since the last time.
    pub fn refresh(&mut self, root: &Path) -> Vec<Change> {
        let entries = walk(root, MOST_FILES);
        let is_old = |entry: &&Entry| {
            let known = self.files.get(&entry.path);
            known.is_none_or(|file| (file.bytes, file.changed) != (entry.bytes, entry.changed))
        };
        let new: Vec<&Entry> = entries.iter().filter(is_old).collect();
        let facts = parallel(&new, |entry| {
            let text = text_of(root, &entry.path, entry.bytes)?;
            Some(symbols::read(&entry.path, &text))
        });
        let mut changes = Vec::new();
        if entries.len() < self.files.len() + new.len() {
            let there: std::collections::HashSet<&str> =
                entries.iter().map(|entry| entry.path.as_str()).collect();
            self.files.retain(|path, file| {
                let stays = there.contains(path.as_str());
                if !stays {
                    let facts = file.facts.take();
                    changes.push(Change::of(path, facts.as_ref(), None, What::Gone));
                }
                stays
            });
        }
        for (entry, facts) in new.into_iter().zip(facts) {
            let file = File {
                bytes: entry.bytes,
                changed: entry.changed,
                facts,
            };
            let before = self.files.get(&entry.path);
            let change = match before {
                None => Change::of(&entry.path, None, file.facts.as_ref(), What::New),
                Some(before) => {
                    let (before, after) = (before.facts.as_ref(), file.facts.as_ref());
                    Change::of(&entry.path, before, after, What::Changed)
                }
            };
            changes.push(change);
            self.files.insert(entry.path.clone(), file);
        }
        changes
    }

    /// Read the one file at `path`, which was written just now.
    pub fn update(&mut self, root: &Path, path: &str) -> Option<Change> {
        let about = fs::metadata(root.join(path))
            .ok()
            .filter(|about| about.is_file())?;
        let changed = about
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        let text = text_of(root, path, about.len());
        let file = File {
            bytes: about.len(),
            changed: changed.as_millis() as u64,
            facts: text.map(|text| symbols::read(path, &text)),
        };
        let before = self.files.get(path);
        let change = match before {
            None => Change::of(path, None, file.facts.as_ref(), What::New),
            Some(before) => Change::of(
                path,
                before.facts.as_ref(),
                file.facts.as_ref(),
                What::Changed,
            ),
        };
        self.files.insert(path.to_owned(), file);
        Some(change)
    }

    /// The files below `folder`, or all.
    pub fn below<'a>(&'a self, folder: &str) -> impl Iterator<Item = (&'a String, &'a File)> {
        let folder = match folder.trim_matches('/') {
            "" | "." => String::new(),
            folder => format!("{folder}/"),
        };
        let from = self.files.range(folder.clone()..);
        from.take_while(move |(path, _)| path.starts_with(&folder))
    }

    /// The definition whose text has the line, the innermost one.
    pub fn around(&self, path: &str, line: usize) -> Option<&Symbol> {
        let facts = self.files.get(path)?.facts.as_ref()?;
        let holds = |symbol: &&Symbol| (symbol.line as usize..=symbol.end as usize).contains(&line);
        let holding = facts.symbols.iter().filter(holds);
        holding.min_by_key(|symbol| symbol.end - symbol.line)
    }

    /// How much other files use each file: by its name and by the names of its types.
    pub fn weights(&self) -> HashMap<&str, f64> {
        let mut uses: HashMap<u32, u32> = HashMap::new();
        for file in self.files.values() {
            for name in file.facts.iter().flat_map(|facts| &facts.uses) {
                *uses.entry(*name).or_default() += 1;
            }
        }
        // A name that many files have says little about each of them.
        let mut owners: HashMap<u32, u32> = HashMap::new();
        let names = |path: &str, facts: &Facts| {
            let types = facts
                .symbols
                .iter()
                .filter(|symbol| symbol.kind == Kind::Type);
            let mut names: Vec<u32> = types.map(|symbol| symbols::sum(&symbol.name)).collect();
            names.extend(module_of(path).map(symbols::sum));
            names.sort_unstable();
            names.dedup();
            names
        };
        let with_facts = || {
            let files = self.files.iter();
            files.filter_map(|(path, file)| Some((path.as_str(), file.facts.as_ref()?)))
        };
        for (path, facts) in with_facts() {
            for name in names(path, facts) {
                *owners.entry(name).or_default() += 1;
            }
        }
        let weight = |(path, facts): (_, &Facts)| {
            let own = |name: &u32| facts.uses.binary_search(name).is_ok();
            let weights = names(path, facts).into_iter().map(|name| {
                let used = uses.get(&name).copied().unwrap_or(0) - u32::from(own(&name));
                let owners = f64::from(owners.get(&name).copied().unwrap_or(1));
                f64::from(used) / (owners * owners)
            });
            // Many small types must not outweigh one that everything uses.
            let mut weights: Vec<f64> = weights.collect();
            weights.sort_by(|a, b| b.total_cmp(a));
            (path, weights.iter().take(8).sum::<f64>())
        };
        with_facts().map(weight).collect()
    }

    /// Write the index, so that the next program need not read the project.
    pub fn save(&self, file: &Path) -> std::io::Result<()> {
        let mut text = String::with_capacity(self.files.len() * 200);
        text.push_str(FORMAT);
        text.push('\n');
        // A tab or a line break in a name would be read as something else.
        let plain = |name: &str| !name.contains(['\t', '\n', '\r']);
        for (path, file) in self.files.iter().filter(|(path, _)| plain(path)) {
            use std::fmt::Write;
            let lines = file
                .facts
                .as_ref()
                .map_or(-1, |facts| i64::from(facts.lines));
            let _ = writeln!(text, "F\t{path}\t{}\t{}\t{lines}", file.bytes, file.changed);
            let Some(facts) = &file.facts else { continue };
            if !facts.uses.is_empty() {
                text.push('U');
                for name in &facts.uses {
                    let _ = write!(text, "\t{name:x}");
                }
                text.push('\n');
            }
            for symbol in facts.symbols.iter().filter(|symbol| plain(&symbol.name)) {
                let (kind, name) = (symbol.kind.letter(), &symbol.name);
                let _ = writeln!(
                    text,
                    "{kind}\t{name}\t{}\t{}\t{:x}",
                    symbol.line, symbol.end, symbol.sum
                );
            }
        }
        if let Some(folder) = file.parent() {
            fs::create_dir_all(folder)?;
        }
        let partial = file.with_extension(format!("{}.partial", std::process::id()));
        fs::write(&partial, text)?;
        fs::rename(&partial, file).inspect_err(|_| {
            let _ = fs::remove_file(&partial);
        })
    }

    /// What [`Self::save`] wrote. Nothing if it is damaged or from another version.
    pub fn load(file: &Path) -> Option<Self> {
        let text = fs::read_to_string(file).ok()?;
        let mut lines = text.lines();
        if lines.next()? != FORMAT {
            return None;
        }
        let mut index = Self::default();
        let mut current: Option<(String, File)> = None;
        for line in lines {
            let (kind, rest) = line.split_once('\t')?;
            let mut parts = rest.split('\t');
            if kind == "F" {
                index.files.extend(current.take());
                let path = parts.next()?.to_owned();
                let bytes = parts.next()?.parse().ok()?;
                let changed = parts.next()?.parse().ok()?;
                let lines: i64 = parts.next()?.parse().ok()?;
                let facts = u32::try_from(lines).ok().map(|lines| Facts {
                    lines,
                    ..Facts::default()
                });
                let file = File {
                    bytes,
                    changed,
                    facts,
                };
                current = Some((path, file));
                continue;
            }
            let facts = current.as_mut()?.1.facts.as_mut()?;
            if kind == "U" {
                let names = parts.map(|name| u32::from_str_radix(name, 16));
                facts.uses = names.collect::<Result<_, _>>().ok()?;
                continue;
            }
            facts.symbols.push(Symbol {
                kind: Kind::of(kind.chars().next()?)?,
                name: parts.next()?.into(),
                line: parts.next()?.parse().ok()?,
                end: parts.next()?.parse().ok()?,
                sum: u32::from_str_radix(parts.next()?, 16).ok()?,
            });
        }
        index.files.extend(current);
        Some(index)
    }
}

/// The name by which others use a file: `gpu` for `src/gpu.rs` and for `src/gpu/mod.rs`.
fn module_of(path: &str) -> Option<&str> {
    let mut parts = path.rsplit('/');
    let name = parts.next()?;
    let stem = name.split('.').next().filter(|stem| !stem.is_empty())?;
    let general = ["mod", "index", "__init__", "lib", "main"];
    if general.contains(&stem) {
        return parts.find(|part| *part != "src");
    }
    Some(stem)
}

impl Change {
    fn of(path: &str, before: Option<&Facts>, after: Option<&Facts>, what: What) -> Self {
        let mut change = Self {
            path: path.to_owned(),
            what,
            added: Vec::new(),
            removed: Vec::new(),
            altered: Vec::new(),
        };
        if what != What::Changed {
            let facts = before.or(after);
            let symbols = facts.iter().flat_map(|facts| &facts.symbols);
            let names = symbols.filter(|symbol| symbol.kind != Kind::Part);
            let names = names.map(|symbol| symbol.name.to_string()).collect();
            match what {
                What::Gone => change.removed = names,
                _ => change.added = names,
            }
            return change;
        }
        // The same name may be defined several times, for several types.
        let sums = |facts: Option<&Facts>| {
            let mut sums: BTreeMap<String, Vec<u32>> = BTreeMap::new();
            let symbols = facts.into_iter().flat_map(|facts| &facts.symbols);
            for symbol in symbols.filter(|symbol| symbol.kind != Kind::Part) {
                sums.entry(symbol.name.to_string())
                    .or_default()
                    .push(symbol.sum);
            }
            sums
        };
        let (before, after) = (sums(before), sums(after));
        for (name, sums) in &after {
            match before.get(name) {
                None => change.added.push(name.clone()),
                Some(old) if old != sums => change.altered.push(name.clone()),
                Some(_) => {}
            }
        }
        let gone = before.into_keys().filter(|name| !after.contains_key(name));
        change.removed = gone.collect();
        change
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::tests::Temporary;

    #[test]
    fn only_what_has_changed_is_read_again() {
        let folder = Temporary::new("index");
        let folder = &folder.0;
        let root = folder.root();
        folder
            .write("src/a.rs", "pub struct Tree;\nfn grow() {\n    1\n}\n")
            .unwrap();
        folder
            .write("src/b.rs", "use crate::a::Tree;\nfn cut() {}\n")
            .unwrap();
        folder.write_bytes("x.png", &[0, 1]).unwrap();
        let mut index = Index::default();
        assert_eq!(index.refresh(root).len(), 3);
        assert!(index.refresh(root).is_empty());
        assert!(index.files["x.png"].facts.is_none());
        let weights = index.weights();
        assert!(weights["src/a.rs"] > weights["src/b.rs"]);
        assert_eq!(&*index.around("src/a.rs", 3).unwrap().name, "grow");

        folder
            .write(
                "src/a.rs",
                "pub struct Tree;\n\nfn grow() {\n    22\n}\nfn new() {}\n",
            )
            .unwrap();
        fs::remove_file(root.join("src/b.rs")).unwrap();
        let changes = index.refresh(root);
        assert_eq!(changes.len(), 2, "{changes:?}");
        assert_eq!(
            (changes[0].what, &changes[0].removed[..]),
            (What::Gone, &["cut".to_owned()][..])
        );
        assert_eq!(changes[1].added, ["new"]);
        assert_eq!(changes[1].altered, ["grow"]);
        assert_eq!(index.below("src").count(), 1);

        let file = std::env::temp_dir().join(format!("loki-index-{}", std::process::id()));
        index.save(&file).unwrap();
        let mut again = Index::load(&file).unwrap();
        assert_eq!(again.files, index.files);
        assert!(again.refresh(root).is_empty());
        fs::write(&file, "loki-project 1\nF\tx\n").unwrap();
        assert!(Index::load(&file).is_none());
        fs::remove_file(file).unwrap();
    }
}
