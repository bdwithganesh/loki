//! What a model gets to read about a project. Everything has a limit in characters, and says
//! what was left out.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::index::{parallel, text_of, File, Index};
use super::memory::{ago, begin, Changed, Memory};
use super::symbols::{language, Kind, Symbol};
use super::Project;
use crate::pattern::{self, Pattern, NO_LINE};
use crate::rank::{is_note, topic, words, Part, Passage, Query};

/// Lines of the uses of a name.
const MOST_USES: usize = 24;

impl Project {
    /// The map of the project or of one of its folders.
    pub fn overview(&self, folder: &str, most: usize) -> String {
        let state = self.look("", false);
        let index = &state.index;
        let folder = clean(folder);
        if let Some(file) = index.files.get(&folder) {
            return outline(&folder, file, most);
        }
        let count = index.below(&folder).count();
        if count == 0 && !folder.is_empty() {
            return format!(
                "There is no folder '{folder}'.{}",
                self.near(index, &folder)
            );
        }
        let weights = index.weights();
        let mut text = if folder.is_empty() {
            let name = self.root.file_name().unwrap_or_default().to_string_lossy();
            format!("Project {name}: {}\n", summary(index, &folder))
        } else {
            format!("{folder}/: {}\n", summary(index, &folder))
        };
        if folder.is_empty() {
            if let Some(about) = self.about(index) {
                text.push_str(&format!("{about}\n"));
            }
            let commands = self.commands(index);
            if !commands.is_empty() {
                text.push_str(&format!("Commands: {}\n", commands.join("; ")));
            }
        }
        let folders = folders(index, &folder, most / 3);
        if !folders.is_empty() {
            text.push_str(&format!("\nFolders:\n{folders}"));
        }
        let mut files: Vec<(&String, &File)> = index.below(&folder).collect();
        let few = files.len() <= 40;
        let weight = |path: &str| weights.get(path).copied().unwrap_or(0.0);
        if !few {
            files.retain(|(path, file)| file.facts.is_some() && language(path).is_some());
        }
        files.sort_by(|a, b| {
            let lines = |file: &File| file.facts.as_ref().map_or(0, |facts| facts.lines);
            let worth =
                |path: &str, file: &File| weight(path) + f64::from(lines(file)).sqrt() / 50.0;
            worth(b.0, b.1).total_cmp(&worth(a.0, a.1))
        });
        text.push_str(if few {
            "\nFiles:\n"
        } else {
            "\nFiles that others use most:\n"
        });
        let mut shown = 0;
        for (path, file) in &files {
            let line = line_of(path, file);
            if text.len() + line.len() > most {
                break;
            }
            text.push_str(&line);
            shown += 1;
        }
        let left = count - shown;
        if left > 0 {
            text.push_str(&format!("… and {left} more files.\n"));
        }
        text
    }

    /// Where `name` is defined, its text, and where it is used.
    pub fn find(&self, name: &str, most: usize) -> String {
        let state = self.look("", false);
        let index = &state.index;
        let (scope, name) = split_name(name);
        if name.is_empty() {
            return "Give the name of a function, a type or a file.".to_owned();
        }
        let mut found = definitions(index, &name, |symbol, name| *symbol.name == *name);
        if found.is_empty() {
            let lower = name.to_lowercase();
            found = definitions(index, &lower, |symbol, name| {
                symbol.name.to_lowercase() == *name
            });
        }
        if let Some(scope) = &scope {
            let within = |(path, _, symbol): &(&String, &File, &Symbol)| {
                scope_of(index, path, symbol).is_some_and(|other| *other.name == **scope)
                    || path.contains(scope.as_str())
            };
            if found.iter().any(within) {
                found.retain(within);
            }
        }
        let weights = index.weights();
        found.sort_by(|a, b| {
            let worth = |(path, _, symbol): &(&String, &File, &Symbol)| {
                let part = matches!(symbol.kind, Kind::Part | Kind::Heading);
                let test = path.contains("test") || path.contains("example");
                let weight = weights.get(path.as_str()).copied().unwrap_or(0.0);
                (part, test, -(weight * 1000.0) as i64, symbol.line)
            };
            worth(a).cmp(&worth(b))
        });
        let files: Vec<&String> = index
            .files
            .keys()
            .filter(|path| path.rsplit('/').next().is_some_and(|file| file == name))
            .collect();
        if found.is_empty() && files.is_empty() {
            return format!(
                "Nothing is named '{name}' in this project.{}",
                self.near(index, &name)
            );
        }
        let mut text = String::new();
        for path in files.iter().take(5) {
            text.push_str(&outline(path, &index.files[*path], most / 3));
            text.push('\n');
        }
        for (at, (path, file, symbol)) in found.iter().enumerate() {
            let head = head_of(index, path, symbol);
            if at >= 12 {
                text.push_str(&format!("… and {} more definitions.\n", found.len() - at));
                break;
            }
            text.push_str(&format!("{head}\n"));
            let room = (most * 3 / 5).saturating_sub(text.len());
            let source = (at < 3 && room > 200).then(|| text_of(&self.root, path, file.bytes));
            if let Some(source) = source.flatten() {
                let (body, whole) = body(&source, symbol, room);
                text.push_str(&format!("```\n{body}\n```\n"));
                if !whole {
                    let line = symbol.line as usize + body.lines().count();
                    text.push_str(&format!(
                        "[It goes on at line {line}: read_file with from_line.]\n"
                    ));
                }
            }
        }
        if !found.is_empty() {
            text.push_str(&self.uses(index, &name, &found, most.saturating_sub(text.len())));
        }
        text
    }

    /// The lines that use `name`, besides its definitions.
    fn uses(
        &self,
        index: &Index,
        name: &str,
        found: &[(&String, &File, &Symbol)],
        room: usize,
    ) -> String {
        let files: Vec<(&String, &File)> = index.files.iter().collect();
        let is_part = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let lines = parallel(&files, |(path, file)| {
            file.facts.as_ref()?;
            let source = text_of(&self.root, path, file.bytes)?;
            if !source.contains(name) {
                return None;
            }
            let mut lines = Vec::new();
            for (at, line) in source.lines().enumerate() {
                let used = line.match_indices(name).any(|(at, _)| {
                    !is_part(line[..at].chars().next_back())
                        && !is_part(line[at + name.len()..].chars().next())
                });
                let defined = |(other, _, symbol): &(&String, &File, &Symbol)| {
                    other == path && symbol.line as usize == at + 1
                };
                if used && !found.iter().any(defined) {
                    lines.push((at + 1, begin(line, 160)));
                }
            }
            (!lines.is_empty()).then_some((*path, lines))
        });
        let mut lines: Vec<_> = lines.into_iter().flatten().collect();
        let count: usize = lines.iter().map(|(_, lines)| lines.len()).sum();
        if count == 0 {
            return "\nNothing else in the project names it.\n".to_owned();
        }
        let own: HashSet<&String> = found.iter().map(|(path, ..)| *path).collect();
        // Other files say more about how it is used.
        lines.sort_by_key(|(path, _)| own.contains(path));
        let mut text = format!("\nNamed in {count} other lines of {} files:\n", lines.len());
        let mut shown = 0;
        // A line of each file first, then more of them.
        let per_file = MOST_USES.div_ceil(lines.len()).max(1);
        for (path, lines) in &lines {
            for (line, source) in lines.iter().take(per_file) {
                let within = index.around(path, *line);
                let within = within.map_or(String::new(), |symbol| format!(" in {}", symbol.name));
                let entry = format!("{path}:{line}{within}: {source}\n");
                if shown == MOST_USES || text.len() + entry.len() > room {
                    text.push_str(&format!("… and {} more.\n", count - shown));
                    return text;
                }
                text.push_str(&entry);
                shown += 1;
            }
        }
        if shown < count {
            text.push_str(&format!("… and {} more.\n", count - shown));
        }
        text
    }

    /// All lines that fit a pattern. What is copied from others comes last.
    fn lines(&self, files: &[(&String, &File)], query: &str, most: usize) -> Option<String> {
        let mut files: Vec<_> = files.iter().filter(|(path, _)| !is_made(path)).collect();
        files.sort_by_key(|(path, _)| is_foreign(path));
        let search = |pattern: Pattern| {
            let found = parallel(&files, |(path, file)| {
                let text = text_of(&self.root, path, file.bytes).unwrap_or_default();
                (path.to_string(), pattern.lines(&text))
            });
            pattern::report(found, most)
        };
        search(Pattern::read(query)?).or_else(|| search(Pattern::any_case(query)?))
    }

    /// The definitions and passages that fit some words best.
    ///
    /// Several searches at once are separated by `|`. A pattern gives all lines that fit it.
    pub fn search(&self, query: &str, most: usize) -> String {
        let state = self.look("", false);
        let index = &state.index;
        let files: Vec<(&String, &File)> = index.files.iter().collect();
        if Pattern::read(query).is_some() {
            if let Some(lines) = self.lines(&files, query, most) {
                return lines;
            }
            drop(state);
            let words = pattern::words(query);
            return format!("{NO_LINE}{}", self.search(&words, most));
        }
        let parts = query
            .split('|')
            .map(|part| part.trim().trim_end_matches('\\'))
            .filter(|part| !part.trim().is_empty());
        let parts: Vec<&str> = parts.take(5).collect();
        let queries: Vec<Query> = parts.iter().map(|part| Query::new(part)).collect();
        let found = parallel(&files, |(path, file)| {
            let facts = file.facts.as_ref().filter(|_| !is_made(path))?;
            let source = text_of(&self.root, path, file.bytes)?;
            let program = language(path).is_some_and(|language| language != "Markdown");
            let parts = parts_of(facts, &source);
            let read = |query: &Query| query.read(path, &source, program, &parts);
            Some(queries.iter().map(read).collect::<Vec<_>>())
        });
        let count = (most / 500).clamp(3, 6 + queries.len().min(3));
        let mut found: Vec<_> = found.into_iter().flatten().map(Vec::into_iter).collect();
        let tests = query.to_lowercase().contains("test");
        let each: Vec<Vec<Passage>> = queries
            .iter()
            .map(|query| {
                let found = found.iter_mut().filter_map(Iterator::next).collect();
                let mut passages = query.best(found, 4 * count);
                // How something works stands in the program, and only then in its tests.
                for passage in passages.iter_mut().filter(|_| !tests) {
                    if in_tests(index, &passage.path, passage.line + 5) {
                        passage.score *= 0.5;
                    } else if language(&passage.path) == Some("Markdown") {
                        passage.score *= 0.7;
                    } else if is_foreign(&passage.path) {
                        passage.score *= 0.5;
                    }
                }
                passages.sort_by(|a, b| b.score.total_cmp(&a.score));
                passages
            })
            .collect();
        // The best of each search by turns.
        let mut passages: Vec<Passage> = Vec::new();
        for place in 0..count {
            for passage in each.iter().filter_map(|passages| passages.get(place)) {
                let same = |other: &Passage| {
                    other.path == passage.path
                        && if passage.part.is_some() {
                            other.part == passage.part
                        } else {
                            other.line == passage.line
                        }
                };
                if passages.len() < count && !passages.iter().any(same) {
                    passages.push(passage.clone());
                }
            }
        }
        let alike: Vec<_> = parts
            .iter()
            .map(|part| named_like(index, part, 6))
            .collect();
        let by_turns =
            (0..6).flat_map(|place| alike.iter().filter_map(move |found| found.get(place)));
        let mut named: Vec<(&String, &Symbol)> = Vec::new();
        for found in by_turns {
            if !named
                .iter()
                .any(|(path, symbol)| *path == found.0 && *symbol == found.1)
            {
                named.push(*found);
            }
        }
        named.retain(|(path, symbol)| {
            let mut shown = passages.iter().filter(|passage| passage.path == **path);
            !shown.any(|passage| {
                let part = passage.part.as_ref();
                part.is_some_and(|(name, _)| **name == *symbol.name)
            })
        });
        named.truncate(6);
        if passages.is_empty() && named.is_empty() {
            return "No file contains any of these words. Try others.".to_owned();
        }
        let mut text = String::new();
        for (at, passage) in passages.iter().enumerate() {
            let entry = format!("{}\n{}\n\n", head_of_passage(index, passage), passage.text);
            if at > 0 && text.len() + entry.len() > most * 4 / 5 {
                break;
            }
            text.push_str(&entry);
        }
        if !named.is_empty() {
            text.push_str("Other definitions with such names:\n");
            for (path, symbol) in named {
                text.push_str(&format!("{}\n", head_of(index, path, symbol)));
            }
        }
        text.trim_end().to_owned()
    }

    /// What is remembered: notes, and what was changed last. With a `query` what fits it.
    pub fn memory(&self, query: &str, most: usize) -> String {
        let mut state = self.look("", false);
        state.memory.reload();
        let text = remembered(&state.memory, query, most);
        if text.is_empty() {
            return "Nothing is remembered about this project yet.".to_owned();
        }
        text
    }

    /// The notes for a conversation that begins with `request`, those about it first.
    /// `fitting` leaves out the others.
    pub fn wishes(&self, request: &str, most: usize, fitting: bool) -> String {
        let mut state = self.look("", false);
        state.memory.reload();
        notes(&state.memory, request, most, fitting)
    }

    /// What a new conversation about `request` should know of the project.
    pub fn briefing(&self, request: &str, most: usize) -> String {
        let memory = {
            let mut state = self.look("", false);
            state.memory.reload();
            remembered(&state.memory, request, most / 2)
        };
        let mut text = self.overview("", most.saturating_sub(memory.len()));
        if !memory.is_empty() {
            text.push_str(&format!("\n{memory}"));
        }
        text
    }

    /// Names that a wrong one may have meant.
    fn near(&self, index: &Index, name: &str) -> String {
        let mut near: Vec<String> = named_like(index, name, 6)
            .into_iter()
            .map(|(path, symbol)| format!("{} ({path}:{})", symbol.name, symbol.line))
            .collect();
        let lower = name.to_lowercase();
        let last = lower.rsplit('/').next().unwrap_or(&lower);
        let files = index
            .files
            .keys()
            .filter(|path| path.to_lowercase().contains(last));
        near.extend(files.take(6).cloned());
        if near.is_empty() {
            " Nothing is named alike. Try search_files.".to_owned()
        } else {
            format!(" Similar names: {}.", near.join(", "))
        }
    }

    /// The first sentences of the description of the project.
    fn about(&self, index: &Index) -> Option<String> {
        let is_readme = |path: &&String| path.to_lowercase().starts_with("readme");
        let path = index
            .files
            .keys()
            .filter(is_readme)
            .min_by_key(|path| path.len())?;
        let text = text_of(&self.root, path, index.files[path].bytes)?;
        let mut paragraphs = text.split("\n\n").map(|paragraph| {
            let lines = paragraph.lines().map(str::trim);
            let prose =
                lines.filter(|line| !line.starts_with(['#', '<', '!', '[', '|', '-', '`', '=']));
            prose.collect::<Vec<_>>().join(" ")
        });
        let first = paragraphs.find(|paragraph| paragraph.len() > 40)?;
        Some(format!("{path} says: {}", begin(&first, 300)))
    }

    /// How the project is built and tested, as its own files say.
    fn commands(&self, index: &Index) -> Vec<String> {
        let mut commands = Vec::new();
        let read = |path: &str| text_of(&self.root, path, index.files.get(path)?.bytes);
        if let Some(text) = read("package.json") {
            let package: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
            let scripts = package["scripts"].as_object().into_iter().flatten();
            let names: Vec<&str> = scripts.map(|(name, _)| name.as_str()).take(12).collect();
            if !names.is_empty() {
                commands.push(format!("npm run {}", names.join("|")));
            }
        }
        for name in ["Makefile", "makefile", "justfile"] {
            let Some(text) = read(name) else { continue };
            let targets = text.lines().filter_map(|line| {
                let (target, rest) = line.split_once(':')?;
                let plain = |c: char| c.is_ascii_alphanumeric() || "-_".contains(c);
                let fits =
                    !target.is_empty() && target.chars().all(plain) && !rest.starts_with('=');
                fits.then_some(target)
            });
            let targets: Vec<&str> = targets.take(12).collect();
            if !targets.is_empty() {
                let tool = if name == "justfile" { "just" } else { "make" };
                commands.push(format!("{tool} {}", targets.join("|")));
            }
        }
        for (file, command) in [
            ("Cargo.toml", "cargo build|test"),
            ("go.mod", "go build|test ./..."),
            ("pyproject.toml", "pyproject.toml"),
            ("build.gradle", "gradle build|test"),
            ("build.gradle.kts", "gradle build|test"),
            ("pom.xml", "mvn package|test"),
            ("CMakeLists.txt", "cmake"),
        ] {
            if index.files.contains_key(file) {
                commands.push(command.to_owned());
            }
        }
        commands
    }
}

fn clean(folder: &str) -> String {
    let folder = folder.trim().replace('\\', "/");
    let folder = folder.trim_start_matches("./").trim_matches('/');
    if folder == "." {
        String::new()
    } else {
        folder.to_owned()
    }
}

/// `Engine::run()` as `Engine` and `run`.
fn split_name(name: &str) -> (Option<String>, String) {
    let name = name.trim().trim_matches(['`', '"', '\'']);
    let name = name.split('(').next().unwrap_or(name).trim();
    if name.contains('/') {
        return (None, name.rsplit('/').next().unwrap_or(name).to_owned());
    }
    // A file has an ending, a method a type before it.
    let is_file = language(name).is_some();
    let parts: Vec<&str> = match is_file {
        true => vec![name],
        false => name
            .split("::")
            .flat_map(|part| part.split(['.', '#']))
            .collect(),
    };
    let last = parts.last().copied().unwrap_or(name).trim();
    let before = parts
        .len()
        .checked_sub(2)
        .map(|at| parts[at].trim().to_owned());
    (before.filter(|scope| !scope.is_empty()), last.to_owned())
}

fn definitions<'a>(
    index: &'a Index,
    name: &str,
    same: impl Fn(&Symbol, &str) -> bool,
) -> Vec<(&'a String, &'a File, &'a Symbol)> {
    let mut found = Vec::new();
    for (path, file) in &index.files {
        let symbols = file.facts.iter().flat_map(|facts| &facts.symbols);
        found.extend(
            symbols
                .filter(|symbol| same(symbol, name))
                .map(|symbol| (path, file, symbol)),
        );
    }
    found
}

/// The type or module that a definition stands in.
fn scope_of<'a>(index: &'a Index, path: &str, symbol: &Symbol) -> Option<&'a Symbol> {
    let facts = index.files.get(path)?.facts.as_ref()?;
    let holds = |other: &&Symbol| {
        matches!(other.kind, Kind::Type | Kind::Part | Kind::Module)
            && other.line < symbol.line
            && other.end >= symbol.end
    };
    facts.symbols.iter().rfind(holds)
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Function => "function",
        Kind::Type => "type",
        Kind::Part => "methods of",
        Kind::Constant => "constant",
        Kind::Module => "module",
        Kind::Heading => "section",
    }
}

/// `src/run.rs:120-180 function run (in Engine)`.
fn head_of(index: &Index, path: &str, symbol: &Symbol) -> String {
    let scope = scope_of(index, path, symbol);
    let scope = scope.map_or(String::new(), |scope| format!(" (in {})", scope.name));
    let lines = if symbol.end > symbol.line {
        format!("{}-{}", symbol.line, symbol.end)
    } else {
        symbol.line.to_string()
    };
    format!(
        "{path}:{lines} {} {}{scope}",
        kind_name(symbol.kind),
        symbol.name
    )
}

/// Where a passage stands.
fn head_of_passage(index: &Index, passage: &Passage) -> String {
    let facts = index
        .files
        .get(&passage.path)
        .and_then(|file| file.facts.as_ref());
    let symbol = passage.part.as_ref().and_then(|(name, from)| {
        let mut symbols = facts?.symbols.iter();
        symbols.find(|symbol| symbol.line as usize >= *from && *symbol.name == **name)
    });
    match symbol {
        Some(symbol) => head_of(index, &passage.path, symbol),
        None => {
            let within = index.around(&passage.path, passage.line + 5);
            let within = within.map_or(String::new(), |symbol| format!(" (in {})", symbol.name));
            format!("{}, from line {}{within}:", passage.path, passage.line)
        }
    }
}

/// The definitions of a file with the comments above them, as far as they do not hold others.
fn parts_of(facts: &super::symbols::Facts, source: &str) -> Vec<Part> {
    let lines: Vec<&str> = source.lines().collect();
    let mut symbols: Vec<&Symbol> = facts.symbols.iter().collect();
    symbols.retain(|symbol| !matches!(symbol.kind, Kind::Module | Kind::Part));
    let mut parts: Vec<Part> = Vec::new();
    for (at, symbol) in symbols.iter().enumerate() {
        let before = parts.last().map_or(0, |part| part.to);
        let line = symbol.line as usize - 1;
        let holds = symbols
            .get(at + 1)
            .is_some_and(|next| next.line <= symbol.end);
        // What is defined inside of a function belongs to it.
        if line < before || line >= lines.len() || (holds && symbol.kind != Kind::Function) {
            continue;
        }
        let mut from = line;
        while symbol.kind != Kind::Heading && from > before && is_note(lines[from - 1]) {
            from -= 1;
        }
        parts.push(Part {
            from,
            to: (symbol.end as usize).clamp(line + 1, lines.len()),
            name: symbol.name.to_string(),
        });
    }
    parts
}

/// The text of a definition with the comment above it, and whether that is all.
fn body(source: &str, symbol: &Symbol, room: usize) -> (String, bool) {
    let lines: Vec<&str> = source.lines().collect();
    let first = (symbol.line as usize - 1).min(lines.len());
    let end = (symbol.end as usize).clamp(first, lines.len());
    let mut size = 0;
    let shown = lines[first..end].iter().take_while(|line| {
        size += line.len() + 1;
        size <= room
    });
    let shown: Vec<&str> = shown.copied().collect();
    let whole = shown.len() == end - first;
    (shown.join("\n"), whole)
}

/// A file with all that it defines.
fn outline(path: &str, file: &File, most: usize) -> String {
    let Some(facts) = &file.facts else {
        return format!("{path}: {} bytes, not a text to read.", file.bytes);
    };
    let mut text = format!("{path}: {} lines\n", facts.lines);
    let count = facts.symbols.len();
    for (at, symbol) in facts.symbols.iter().enumerate() {
        let inner = facts.symbols[..at]
            .iter()
            .any(|other| other.end >= symbol.end && other.line < symbol.line);
        let indent = if inner { "  " } else { "" };
        let kind = match symbol.kind {
            Kind::Heading => "",
            kind => kind_name(kind),
        };
        let line = format!(
            "{indent}{}-{} {kind} {}\n",
            symbol.line, symbol.end, symbol.name
        );
        if text.len() + line.len() > most {
            text.push_str(&format!("… and {} more definitions.\n", count - at));
            break;
        }
        text.push_str(&line);
    }
    text
}

/// A file in one line: its length and the most important names in it.
fn line_of(path: &str, file: &File) -> String {
    let Some(facts) = &file.facts else {
        return format!("{path} ({} bytes)\n", file.bytes);
    };
    let mut symbols: Vec<&Symbol> = facts.symbols.iter().collect();
    let tests = facts.symbols.iter().find(|symbol| is_tests(symbol));
    symbols.retain(|symbol| {
        let is_test = tests.is_some_and(|tests| (tests.line..=tests.end).contains(&symbol.line));
        !is_test && !matches!(symbol.kind, Kind::Part | Kind::Module)
    });
    let is_text = symbols.iter().any(|symbol| symbol.kind == Kind::Heading);
    if !is_text {
        // The longest ones do the most.
        symbols.sort_by_key(|symbol| {
            let lines = symbol.end - symbol.line;
            let bonus = if symbol.kind == Kind::Type { 40 } else { 0 };
            std::cmp::Reverse(lines + bonus)
        });
    }
    let mut names: Vec<&str> = Vec::new();
    for symbol in symbols {
        if names.len() == 7 {
            break;
        }
        if !names.contains(&&*symbol.name) {
            names.push(&symbol.name);
        }
    }
    let names = if names.is_empty() {
        String::new()
    } else {
        format!(": {}", names.join(", "))
    };
    format!("{path} ({} lines){names}\n", facts.lines)
}

/// Written by programs, and long.
fn is_made(path: &str) -> bool {
    let ends = [
        ".lock",
        "-lock.json",
        "-lock.yaml",
        ".sum",
        ".min.js",
        ".min.css",
        ".map",
        ".svg",
    ];
    ends.iter().any(|end| path.ends_with(end))
}

/// From others, and only copied into the project.
fn is_foreign(path: &str) -> bool {
    let names = ["vendor", "third_party", "third-party", "external", "deps"];
    path.split('/').any(|folder| names.contains(&folder))
}

fn is_tests(symbol: &Symbol) -> bool {
    symbol.kind == Kind::Module && matches!(&*symbol.name, "tests" | "test")
}

/// Is this line of a file a part of its tests?
fn in_tests(index: &Index, path: &str, line: usize) -> bool {
    let lower = path.to_lowercase();
    let named = ["test", "fixture", "example", "bench"];
    let facts = index.files.get(path).and_then(|file| file.facts.as_ref());
    named.iter().any(|name| lower.contains(name))
        || facts.is_some_and(|facts| {
            let mut tests = facts.symbols.iter().filter(|symbol| is_tests(symbol));
            tests.any(|tests| (tests.line as usize..=tests.end as usize).contains(&line))
        })
}

fn thousands(count: u64) -> String {
    let digits = count.to_string();
    let mut text = String::new();
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// `412 files, 218,000 lines: Rust 300, WGSL 60`.
fn summary(index: &Index, folder: &str) -> String {
    let (mut files, mut lines) = (0u64, 0u64);
    let mut languages: HashMap<&str, u64> = HashMap::new();
    for (path, file) in index.below(folder) {
        files += 1;
        if let Some(facts) = &file.facts {
            lines += u64::from(facts.lines);
            if let Some(language) = language(path) {
                *languages.entry(language).or_default() += u64::from(facts.lines);
            }
        }
    }
    let mut languages: Vec<_> = languages.into_iter().collect();
    languages.sort_by_key(|&(name, lines)| (std::cmp::Reverse(lines), name));
    let languages = languages
        .iter()
        .take(4)
        .filter(|(_, some)| some * 50 > lines);
    let languages: Vec<String> = languages
        .map(|(name, some)| format!("{name} {}%", (some * 100).div_ceil(lines.max(1))))
        .collect();
    let mut text = format!("{} files, {} lines", thousands(files), thousands(lines));
    if !languages.is_empty() {
        text.push_str(&format!(" ({})", languages.join(", ")));
    }
    text
}

/// The folders below `folder` with their sizes. Large ones are shown with those inside.
fn folders(index: &Index, folder: &str, most: usize) -> String {
    let mut sizes: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let skipped = if folder.is_empty() {
        0
    } else {
        folder.len() + 1
    };
    for (path, file) in index.below(folder) {
        let lines = file
            .facts
            .as_ref()
            .map_or(0, |facts| u64::from(facts.lines));
        let ends = path[skipped..].match_indices('/').take(4);
        for (end, _) in ends {
            let size = sizes.entry(&path[..skipped + end]).or_default();
            size.0 += 1;
            size.1 += lines;
        }
    }
    // The largest first until there is no more room, then in the order of their names.
    let mut order: Vec<(&&str, &(u64, u64))> = sizes.iter().collect();
    let depth = |path: &str| path[skipped..].matches('/').count() as u32;
    order.sort_by_key(|(path, (files, lines))| {
        std::cmp::Reverse((lines + files * 20) >> (2 * depth(path)))
    });
    let mut room = most;
    let mut shown: HashSet<&str> = HashSet::new();
    for (path, _) in order {
        let above = path.rsplit_once('/').map(|(above, _)| above);
        let hangs = above.is_none_or(|above| above.len() < skipped || shown.contains(above));
        // One that only holds another folder says nothing.
        if !hangs || room < path.len() + 30 {
            continue;
        }
        room -= path.len() + 30;
        shown.insert(path);
    }
    let mut text = String::new();
    for (path, (files, lines)) in &sizes {
        if shown.contains(path) {
            let indent = "  ".repeat(depth(path) as usize);
            let files = format!(
                "{} file{}",
                thousands(*files),
                if *files == 1 { "" } else { "s" }
            );
            text.push_str(&format!(
                "{indent}{path}/ {files}, {} lines\n",
                thousands(*lines)
            ));
        }
    }
    let hidden = sizes
        .keys()
        .filter(|path| depth(path) == 0 && !shown.contains(**path))
        .count();
    if hidden > 0 {
        text.push_str(&format!("… and {hidden} more folders\n"));
    }
    text
}

/// Definitions whose names have words of `query`, best first.
fn named_like<'a>(index: &'a Index, query: &str, most: usize) -> Vec<(&'a String, &'a Symbol)> {
    let parts = |text: &str| -> Vec<String> {
        let mut parts = Vec::new();
        let mut word = String::new();
        let mut before = ' ';
        for c in text.chars() {
            if !c.is_alphanumeric() || (c.is_uppercase() && before.is_lowercase()) {
                parts.append(&mut words(&word));
                word.clear();
            }
            if c.is_alphanumeric() {
                word.push(c);
            }
            before = c;
        }
        parts.append(&mut words(&word));
        parts
    };
    let wanted = Query::new(query);
    let mut known: HashMap<&str, f64> = HashMap::new();
    let mut found: Vec<(f64, &String, &Symbol)> = Vec::new();
    for (path, file) in &index.files {
        for symbol in file.facts.iter().flat_map(|facts| &facts.symbols) {
            if matches!(symbol.kind, Kind::Part | Kind::Heading) {
                continue;
            }
            let score = *known.entry(&symbol.name).or_insert_with(|| {
                let parts = parts(&symbol.name);
                let (common, all) = wanted.in_name(&parts);
                // One word of several says little.
                if common * 3.0 < all as f64 || (all > 1 && common < 1.6) {
                    return 0.0;
                }
                // Of the name and of the question.
                common * common / (parts.len().max(1) as f64).sqrt() / all.max(1) as f64
            });
            if score > 0.0 {
                let test = in_tests(index, path, symbol.line as usize);
                found.push((if test { score * 0.5 } else { score }, path, symbol));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Weak ones only if there is nothing better.
    let best = found.first().map_or(0.0, |found| found.0);
    let found = found.into_iter().take_while(|found| found.0 >= best * 0.6);
    found
        .take(most)
        .map(|(_, path, symbol)| (path, symbol))
        .collect()
}

fn change_line(change: &Changed) -> String {
    let names: Vec<String> = change
        .names
        .iter()
        .take(8)
        .map(|(sign, name)| format!("{sign}{name}"))
        .collect();
    let how = match change.how {
        "new" => " new",
        "gone" => " deleted",
        _ => "",
    };
    let mut line = format!("- {}{how}", change.path);
    if !names.is_empty() && change.how != "gone" {
        line.push_str(&format!(": {}", names.join(", ")));
        if change.names.len() > 8 {
            line.push_str(", …");
        }
    }
    if let Some(why) = change.why.first() {
        line.push_str(&format!(" (for: {why})"));
    }
    line
}

/// How many telling words of a query are in a text, the best first.
fn fits(query: &str) -> impl Fn(&str) -> Reverse<usize> {
    let wanted: HashSet<String> = topic(query).into_iter().collect();
    move |text| {
        let words: HashSet<String> = words(text).into_iter().collect();
        Reverse(words.intersection(&wanted).count().min(4))
    }
}

/// Add as many `lines` with their `title` as there is room for, in characters.
fn section(text: &mut String, title: &str, lines: &[String], room: usize) {
    let until = text.len() + room;
    let mut shown = 0;
    for line in lines {
        if text.len() + line.len() > until {
            break;
        }
        if shown == 0 {
            text.push_str(title);
        }
        text.push_str(line);
        text.push('\n');
        shown += 1;
    }
    if shown > 0 && shown < lines.len() {
        text.push_str(&format!("… and {} older ones\n", lines.len() - shown));
    }
}

/// What the user or a model has noted. Notes with words of `query` come first, and are the
/// only ones if `fitting`.
fn notes(memory: &Memory, query: &str, most: usize, fitting: bool) -> String {
    let fits = fits(query);
    let mut notes: Vec<(Reverse<usize>, &str)> =
        memory.notes().map(|(_, note)| (fits(note), note)).collect();
    notes.retain(|(fits, _)| !fitting || fits.0 > 0);
    notes.sort_by_key(|(fits, _)| *fits);
    let notes: Vec<String> = notes.iter().map(|(_, note)| format!("- {note}")).collect();
    let mut text = String::new();
    section(
        &mut text,
        "Notes from earlier conversations:\n",
        &notes,
        most,
    );
    text
}

/// Notes, requests and changes. Those that have words of `query` come first.
fn remembered(memory: &Memory, query: &str, most: usize) -> String {
    let fits = fits(query);
    let mut text = notes(memory, query, most / 2, false);
    // The same request is often repeated.
    let mut seen = HashSet::new();
    let mut tasks: Vec<(u64, &str, &str)> = memory.tasks().collect();
    tasks.retain(|(_, asked, _)| seen.insert(*asked));
    tasks.truncate(40);
    tasks.sort_by_key(|(_, asked, answer)| fits(&format!("{asked} {answer}")));
    tasks.truncate(4);
    let tasks: Vec<String> = tasks
        .into_iter()
        .map(|(at, asked, answer)| {
            let answer = match begin(answer, 160) {
                answer if answer.is_empty() => String::new(),
                answer => format!(" → {answer}"),
            };
            format!("- {}: \"{}\"{answer}", ago(at), begin(asked, 140))
        })
        .collect();
    section(&mut text, "What was asked before:\n", &tasks, most / 4);
    let mut changes = memory.changed();
    changes.truncate(60);
    let last = changes.first().map_or(0, |change| change.at);
    changes.sort_by_key(|change| fits(&format!("{} {}", change.path, change.why.join(" "))));
    changes.truncate(12);
    let title = format!("Files that were changed last ({}):\n", ago(last));
    let changes: Vec<String> = changes.iter().map(change_line).collect();
    let room = most.saturating_sub(text.len());
    section(&mut text, &title, &changes, room);
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::tests::Temporary;

    #[test]
    fn a_search_finds_the_program_and_a_new_chat_knows_the_project() {
        let folder = Temporary::new("project-view");
        let write = |path: &str, text: &str| folder.0.write(path, text).unwrap();
        write(
            "README.md",
            "# Kettle\n\nKettle is a server that boils water for many people at the same time.\n",
        );
        write(
            "src/queue.rs",
            "/// Waits until a stove is free.\npub fn acquire_stove() {\n    wait();\n}\n\n\
             #[cfg(test)]\nmod tests {\n    #[test]\n    fn a_stove_is_free_again() {\n        \
             acquire_stove();\n    }\n}\n",
        );
        write(
            "src/heat.rs",
            "/// Turns the heat off when the water boils.\npub fn end_heat() {}\n",
        );
        write("vendor/other/stove.rs", "pub fn acquire_stove_too() {}\n");
        let data = Temporary::new("project-view-data");
        let project = Project::of(folder.0.root(), Some(data.0.root()));

        let found = project.search("Where does it wait for a free stove? | heat off", 6000);
        let place = |name: &str| found.find(name).unwrap_or(usize::MAX);
        assert!(
            found.starts_with("src/queue.rs:2-4 function acquire_stove"),
            "{found}"
        );
        assert!(place("src/heat.rs") < place("vendor/other"), "{found}");
        assert!(found.contains("2: pub fn acquire_stove()"), "{found}");
        let nothing = project.search("zebra | giraffe", 6000);
        assert!(nothing.starts_with("No file contains"), "{nothing}");

        project.remember("Tests run with: cargo test").unwrap();
        project.done(
            "Why does it whistle?",
            "Because `end_heat` in src/heat.rs is late.",
        );
        write("src/tea.rs", "pub fn make_tea() {}\n");
        project.refresh("Make tea as well");
        let known = project.briefing("How do I test the tea?", 4000);
        for part in [
            "boils water",
            "acquire_stove",
            "cargo test",
            "Why does it whistle?",
            "src/tea.rs new: +make_tea (for: Make tea as well)",
        ] {
            assert!(known.contains(part), "{part} is not in {known}");
        }
        assert!(project.briefing("", 1000).len() <= 1100);
        // The next chat about the same begins with the same map.
        let other = project.briefing("What is for lunch?", 4000);
        let same = known.bytes().zip(other.bytes()).take_while(|(a, b)| a == b);
        assert!(same.count() > known.find("Notes from").unwrap());
    }
}
