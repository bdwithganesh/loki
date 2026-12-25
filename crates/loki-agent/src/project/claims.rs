//! What an answer says about a project, compared with the project: files that do not exist,
//! lines after the end of a file, names that are nowhere, and names in the wrong file.

use super::index::{parallel, text_of, Index};
use super::symbols::{language, Kind};
use super::Project;

/// Lines with one of these may be about something that is still to be made.
const PLANS: &[&str] = &[
    "new ", "creat", "add ", "adding", "would", "could", "should", "rename", "e.g.", "example",
    "suggest", "naya", "nayi", "banao", "banana", "propos", "instead",
];

/// Endings of files that a build or a download makes.
const MADE: &[&str] = &[
    "zip", "gz", "tgz", "7z", "tar", "exe", "dll", "so", "dylib", "dmg", "pkg", "msi", "deb",
    "rpm", "gguf", "bin", "log", "tmp",
];

/// Words of an answer that stand for something in the project.
#[derive(Debug, PartialEq)]
enum Word<'a> {
    File { path: &'a str, line: Option<usize> },
    Name(&'a str),
}

impl Project {
    /// What is wrong in `answer`, a sentence each. What is `known` was read or said before.
    pub fn doubts(&self, answer: &str, known: &dyn Fn(&str) -> bool) -> Vec<String> {
        if self.only_notes || !self.is_one() {
            return Vec::new();
        }
        let state = self.look("", false);
        let index = &state.index;
        let mut doubts: Vec<String> = Vec::new();
        let mut unknown: Vec<&str> = Vec::new();
        for line in prose(answer) {
            let lower = line.to_lowercase();
            let planned = PLANS.iter().any(|word| lower.contains(word));
            // The last name, and where it ends.
            let mut before: Option<(&str, usize)> = None;
            for (at, word) in words_of(line) {
                match word {
                    Word::Name(name) => {
                        let defined = defined_in(index, name).is_some();
                        if !defined && !planned && !known(name) && !unknown.contains(&name) {
                            unknown.push(name);
                        }
                        before = Some((name, at + name.len()));
                    }
                    Word::File { path, line: number } => {
                        let named = before.take();
                        let files = files_named(index, path);
                        if files.is_empty() {
                            let code = language(path).is_some();
                            let there = self.root.join(path).exists();
                            if !there && !planned && (code || !known(path)) {
                                doubts.push(no_such_file(index, path));
                            }
                            continue;
                        }
                        if let ([file], Some(number)) = (&files[..], number) {
                            let facts = index.files[*file].facts.as_ref();
                            let lines = facts.map_or(usize::MAX, |facts| facts.lines as usize);
                            if number > lines {
                                doubts.push(format!("{file} has only {lines} lines, not {number}"));
                            }
                        }
                        let Some((name, end)) = named else { continue };
                        if !says_in(line.get(end..at).unwrap_or_default()) {
                            continue;
                        }
                        // `Name` (`file`) may also say what belongs to it in another language.
                        let place = defined_in(index, name);
                        let same = |file: &&String| {
                            let ending = |path: &str| path.rsplit('.').next().map(str::to_owned);
                            place.as_ref().is_some_and(|place| {
                                ending(place.rsplit_once(':').map_or(place, |(path, _)| path))
                                    == ending(file)
                            })
                        };
                        let loose = line.get(end..at).unwrap_or_default();
                        let loose = !loose.contains(char::is_alphabetic);
                        if loose && !files.iter().any(same) {
                            continue;
                        }
                        let has = |file: &&String| {
                            let text = text_of(&self.root, file, index.files[*file].bytes);
                            text.is_none_or(|text| text.contains(name))
                        };
                        if !files.iter().any(has) {
                            let place =
                                place.map_or(String::new(), |place| format!(", but in {place}"));
                            doubts.push(format!("{name} is not in {path}{place}"));
                        }
                    }
                }
            }
        }
        unknown.truncate(20);
        let nowhere = self.nowhere(index, unknown);
        if !nowhere.is_empty() {
            doubts.push(format!(
                "Names that are nowhere in the project: {}",
                nowhere.join(", ")
            ));
        }
        doubts.dedup();
        doubts.truncate(6);
        doubts
    }

    /// The same in words, for a program that asks.
    pub fn checked(&self, answer: &str) -> String {
        let doubts = self.doubts(answer, &|_| false);
        if !doubts.is_empty() {
            return format!(
                "This is wrong:\n- {}\nLook up what is right before you go on.",
                doubts.join("\n- ")
            );
        }
        if self.names_in(answer) {
            "Nothing wrong was found: the files and definitions that it names exist. Whether they \
             do what the text says was not checked."
        } else {
            "Nothing was checked: the text names no file and no definition of this project."
        }
        .to_owned()
    }

    /// Does a text say something about the files or definitions of the project?
    pub fn names_in(&self, text: &str) -> bool {
        if self.only_notes || !self.is_one() {
            return false;
        }
        let state = self.look("", false);
        let mut words = prose(text).flat_map(words_of);
        words.any(|(_, word)| match word {
            Word::File { path, .. } => !files_named(&state.index, path).is_empty(),
            Word::Name(name) => defined_in(&state.index, name).is_some(),
        })
    }

    /// Functions that an answer is about, although their text was not read: those that it names
    /// most often, if they are half of all or more.
    pub fn unread(&self, answer: &str, known: &dyn Fn(&str) -> bool) -> Vec<String> {
        if self.only_notes || !self.is_one() {
            return Vec::new();
        }
        let state = self.look("", false);
        let mut named: Vec<(&str, usize)> = Vec::new();
        for (_, word) in prose(answer).flat_map(words_of) {
            let Word::Name(name) = word else { continue };
            match named.iter_mut().find(|(other, _)| *other == name) {
                Some((_, count)) => *count += 1,
                None => named.push((name, 1)),
            }
        }
        // Whether one of the functions with this name was read.
        let was_read = |name: &str| -> Option<bool> {
            let mut some = None;
            for (path, file) in &state.index.files {
                let symbols = file.facts.iter().flat_map(|facts| &facts.symbols);
                for symbol in symbols {
                    if symbol.kind != Kind::Function || *symbol.name != *name {
                        continue;
                    }
                    let text = text_of(&self.root, path, file.bytes)?;
                    let lines = text.lines().skip(symbol.line as usize - 1);
                    let lines = lines.take((symbol.end - symbol.line) as usize + 1);
                    // The beginning of a long one is enough.
                    let lines: Vec<&str> = lines
                        .map(str::trim)
                        .filter(|line| line.len() > 10)
                        .take(30)
                        .collect();
                    let read = lines.iter().filter(|line| known(line)).count();
                    some = Some(some == Some(true) || read * 5 >= lines.len() * 2);
                }
            }
            some
        };
        named.truncate(30);
        let read: Vec<Option<bool>> = named.iter().map(|(name, _)| was_read(name)).collect();
        let all = read.iter().flatten().count();
        let mut unread: Vec<(&str, usize)> = named
            .into_iter()
            .zip(&read)
            .filter(|(_, read)| **read == Some(false))
            .map(|(named, _)| named)
            .collect();
        if unread.len() * 2 < all {
            return Vec::new();
        }
        unread.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        unread.truncate(3);
        unread
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .collect()
    }

    /// The names that no file has.
    fn nowhere<'a>(&self, index: &Index, mut names: Vec<&'a str>) -> Vec<&'a str> {
        if names.is_empty() {
            return names;
        }
        let files: Vec<_> = index.files.iter().collect();
        let found = parallel(&files, |(path, file)| {
            file.facts.as_ref()?;
            let text = text_of(&self.root, path, file.bytes)?;
            let found: Vec<bool> = names.iter().map(|name| text.contains(name)).collect();
            Some(found)
        });
        let mut at = 0;
        names.retain(|_| {
            at += 1;
            !found.iter().flatten().any(|found| found[at - 1])
        });
        names
    }
}

fn no_such_file(index: &Index, path: &str) -> String {
    let last = path.rsplit('/').next().unwrap_or(path);
    let alike = files_named(index, last);
    let alike: Vec<&str> = alike.iter().take(3).map(|path| path.as_str()).collect();
    if alike.is_empty() {
        format!("There is no file {path}")
    } else {
        format!("There is no file {path}, only {}", alike.join(", "))
    }
}

/// `src/run.rs:120`, where the definition begins.
fn defined_in(index: &Index, name: &str) -> Option<String> {
    index.files.iter().find_map(|(path, file)| {
        let mut symbols = file.facts.iter().flat_map(|facts| &facts.symbols);
        let symbol = symbols.find(|symbol| *symbol.name == *name)?;
        Some(format!("{path}:{}", symbol.line))
    })
}

/// The file with this path, or all whose path ends with it.
fn files_named<'a>(index: &'a Index, path: &str) -> Vec<&'a String> {
    if let Some((file, _)) = index.files.get_key_value(path) {
        return vec![file];
    }
    let ends = |file: &&String| {
        // `engine/src/run.rs` is a common short form of `crates/loki-engine/src/run.rs`.
        let borders: &[char] = if path.contains('/') {
            &['/', '-', '_']
        } else {
            &['/']
        };
        let before = file.strip_suffix(path);
        before.is_some_and(|before| before.ends_with(borders))
    };
    index.files.keys().filter(ends).collect()
}

/// Does the text between a name and a path say that the one is in the other?
fn says_in(between: &str) -> bool {
    let between = between.trim_matches(['`', '*', '(', ')', ' ']);
    matches!(
        between,
        "" | "in"
            | "of"
            | "from"
            | "at"
            | "in file"
            | "in the file"
            | "is in"
            | "is defined in"
            | "defined in"
            | "function in"
            | "lives in"
            | "from file"
            | "mein"
            | "me"
    )
}

/// The lines of a text without its blocks of code.
fn prose(text: &str) -> impl Iterator<Item = &str> {
    let mut code = false;
    text.lines().filter(move |line| {
        let fence = line.trim_start().starts_with("```");
        code ^= fence;
        !fence && !code
    })
}

/// The files and names in a line of Markdown, with the place of each.
fn words_of(line: &str) -> Vec<(usize, Word<'_>)> {
    let mut words = Vec::new();
    let mut at = 0;
    for (count, part) in line.split('`').enumerate() {
        let quoted = count % 2 == 1;
        if quoted && !part.contains(char::is_whitespace) {
            words.extend(
                file(part, true)
                    .or_else(|| name(part))
                    .map(|word| (at + place(part, &word), word)),
            );
        } else {
            let mut from = at;
            for word in part.split_inclusive(|c: char| c.is_whitespace() || "()[]*,\"'".contains(c))
            {
                let bare =
                    word.trim_end_matches(|c: char| c.is_whitespace() || "()[]*,\"'".contains(c));
                words.extend(file(bare, false).map(|word| (from, word)));
                from += word.len();
            }
        }
        at += part.len() + 1;
    }
    words
}

/// Where the word begins in the part that it was taken from.
fn place(part: &str, word: &Word) -> usize {
    match word {
        Word::File { path, .. } | Word::Name(path) => part.find(path).unwrap_or(0),
    }
}

/// `src/run.rs:12-40` or `run.rs`, which has to be `quoted` to be one.
fn file(word: &str, quoted: bool) -> Option<Word<'_>> {
    let word = word.trim_end_matches(['.', ':', ';', '!', '?']);
    let (path, after) = match word.split_once([':', '#']) {
        Some((path, after)) => (path, after.trim_start_matches('L')),
        None => (word, ""),
    };
    let path = path.trim_start_matches("./");
    let plain = |c: char| c.is_alphanumeric() || "/._-+@".contains(c);
    let (name, ending) = path.rsplit('/').next()?.rsplit_once('.')?;
    let fits = path.chars().all(plain)
        && !path.starts_with(['/', '.'])
        && !word.contains("://")
        && !name.is_empty()
        && (1..=5).contains(&ending.len())
        && ending.starts_with(|c: char| c.is_ascii_alphabetic())
        && ending.chars().all(|c| c.is_ascii_alphanumeric())
        && !MADE.contains(&ending)
        // `one.count/two.count` are alternatives.
        && !path.split('/').rev().skip(1).any(|folder| folder.trim_start_matches('.').contains('.'));
    // `self.rows` is no file, and `Node.js` is one only in quotes.
    let known = language(path).is_some();
    if !fits || !(path.contains('/') && ending.len() > 1 || quoted && known) {
        return None;
    }
    let digits = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    Some(Word::File {
        path,
        line: after[..digits].parse().ok(),
    })
}

/// The last part of `Engine::run()` or `pool.free_slots`, if it looks like a name of a program.
fn name(word: &str) -> Option<Word<'_>> {
    let (head, called) = match word.split_once('(') {
        Some((head, _)) => (head, true),
        None => (word, false),
    };
    let head = head
        .split('<')
        .next()?
        .trim_start_matches(['&', '*', '$', '@']);
    let last = head.rsplit([':', '.', '#']).next()?.trim_end_matches('!');
    let is_name = last.len() >= 4
        && last.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !last.starts_with(|c: char| c.is_ascii_digit());
    let inner = last.trim_matches('_');
    let humps =
        inner.chars().skip(1).any(char::is_uppercase) && inner.chars().any(char::is_lowercase);
    (is_name && (called || humps || inner.contains('_'))).then_some(Word::Name(last))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::tests::Temporary;

    #[test]
    fn files_and_names_are_found_in_prose() {
        let words = |line: &'static str| -> Vec<Word> {
            words_of(line).into_iter().map(|(_, word)| word).collect()
        };
        let file = |path, line| Word::File { path, line };
        assert_eq!(
            words("`Pool::take_one()` in `src/pool.rs:12-14` and src/a.rs, not `pool` or Node.js"),
            [
                Word::Name("take_one"),
                file("src/pool.rs", Some(12)),
                file("src/a.rs", None)
            ]
        );
        assert_eq!(
            words("`self.rows` https://a.org/b.html `x y.rs` 3.5 `a.rs`"),
            [file("a.rs", None)]
        );
        assert_eq!(
            words("`SlotPool` `free_slots` `Vec`"),
            [Word::Name("SlotPool"), Word::Name("free_slots")]
        );
    }

    #[test]
    fn made_up_files_and_names_are_told() {
        let folder = Temporary::new("project-claims");
        folder
            .0
            .write("src/pool.rs", "pub struct SlotPool;\nfn take_one() {}\n")
            .unwrap();
        folder
            .0
            .write("src/main.rs", "mod pool;\nfn main() { spare_part(); }\n")
            .unwrap();
        let project = Project::of(folder.0.root(), None);
        let doubts = |answer: &str| project.doubts(answer, &|name| name == "was_read");
        let right = "`take_one` in `src/pool.rs:2` is called by `main()`; `was_read` and `spare_part` too.\n\
                     You could add `src/new.rs` with `other_name`.\n```\nmade_up_name();\n```\npool.rs has more.";
        assert_eq!(doubts(right), [""; 0]);
        assert_eq!(
            doubts("`take_one()` in `src/main.rs`"),
            ["take_one is not in src/main.rs, but in src/pool.rs:2"]
        );
        assert_eq!(
            doubts("It is in src/deep/pool.rs:7, see `src/pool.rs:90`"),
            [
                "There is no file src/deep/pool.rs, only src/pool.rs",
                "src/pool.rs has only 2 lines, not 90"
            ]
        );
        let unread = |answer: &str, read: &str| project.unread(answer, &|line| read.contains(line));
        assert_eq!(unread("`take_one()` gives one", "mod pool;"), ["take_one"]);
        assert_eq!(
            unread("`take_one()` gives one", "fn take_one() {}"),
            [""; 0]
        );
        assert_eq!(unread("`SlotPool` and `other_name`", ""), [""; 0]);
        assert_eq!(
            doubts("`choose_part` calls `SlotPool`"),
            ["Names that are nowhere in the project: choose_part"]
        );
    }
}
