//! What a source file defines and where, found line by line: names of functions, types and
//! headings, in the languages that most programs are written in. It is no parser and may
//! overlook something, but it is quick enough for the largest repositories.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Function,
    Type,
    /// Where the functions of a type stand, such as `impl` in Rust.
    Part,
    Constant,
    Module,
    Heading,
}

impl Kind {
    pub fn letter(self) -> char {
        match self {
            Self::Function => 'f',
            Self::Type => 't',
            Self::Part => 'p',
            Self::Constant => 'c',
            Self::Module => 'm',
            Self::Heading => 'h',
        }
    }

    pub fn of(letter: char) -> Option<Self> {
        let all = [
            Self::Function,
            Self::Type,
            Self::Part,
            Self::Constant,
            Self::Module,
            Self::Heading,
        ];
        all.into_iter().find(|kind| kind.letter() == letter)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    pub name: Box<str>,
    pub kind: Kind,
    /// First and last line, counted from 1.
    pub line: u32,
    pub end: u32,
    /// Changes with its text.
    pub sum: u32,
}

/// What is known about a text file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Facts {
    pub lines: u32,
    pub symbols: Vec<Symbol>,
    /// Sums of the names in the lines that say what the file uses.
    pub uses: Vec<u32>,
}

/// Definitions of one file that are kept: generated ones have more, and nobody reads them.
const MOST: usize = 4000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Language {
    Rust,
    Python,
    Script,
    Go,
    C,
    Java,
    Ruby,
    Lua,
    Shell,
    Sql,
    Markdown,
    Other,
}

/// The language by the ending of the name, for its description: `Rust`.
pub fn language(path: &str) -> Option<&'static str> {
    Some(match ending(path).as_str() {
        "rs" => "Rust",
        "py" | "pyi" => "Python",
        "js" | "jsx" | "mjs" | "cjs" => "JavaScript",
        "ts" | "tsx" | "mts" | "cts" => "TypeScript",
        "vue" => "Vue",
        "svelte" => "Svelte",
        "go" => "Go",
        "c" | "h" => "C",
        "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" | "ino" => "C++",
        "cu" | "cuh" => "CUDA",
        "m" | "mm" => "Objective-C",
        "metal" | "glsl" | "hlsl" | "comp" | "vert" | "frag" | "wgsl" | "cl" => "shaders",
        "java" => "Java",
        "cs" => "C#",
        "kt" | "kts" => "Kotlin",
        "swift" => "Swift",
        "scala" => "Scala",
        "dart" => "Dart",
        "groovy" | "gradle" => "Groovy",
        "php" => "PHP",
        "rb" => "Ruby",
        "lua" => "Lua",
        "sh" | "bash" | "zsh" => "Shell",
        "ps1" | "psm1" => "PowerShell",
        "sql" => "SQL",
        "zig" => "Zig",
        "ex" | "exs" => "Elixir",
        "jl" => "Julia",
        "r" => "R",
        "hs" => "Haskell",
        "ml" | "mli" => "OCaml",
        "pl" | "pm" => "Perl",
        "nim" => "Nim",
        "md" | "markdown" | "mdx" => "Markdown",
        "html" | "htm" => "HTML",
        "css" | "scss" | "less" => "CSS",
        _ => return None,
    })
}

pub(super) fn ending(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let ending = name.rsplit_once('.').map_or("", |(_, ending)| ending);
    ending.to_ascii_lowercase()
}

fn family(path: &str) -> Option<Language> {
    Some(match language(path)? {
        "Rust" => Language::Rust,
        "Python" => Language::Python,
        "JavaScript" | "TypeScript" | "Vue" | "Svelte" => Language::Script,
        "Go" => Language::Go,
        "C" | "C++" | "CUDA" | "Objective-C" => Language::C,
        "shaders" if ending(path) == "wgsl" => Language::Rust,
        "shaders" => Language::C,
        "Java" | "C#" | "Kotlin" | "Swift" | "Scala" | "Dart" | "Groovy" | "PHP" => Language::Java,
        "Ruby" => Language::Ruby,
        "Lua" => Language::Lua,
        "Shell" | "PowerShell" => Language::Shell,
        "SQL" => Language::Sql,
        "Markdown" => Language::Markdown,
        "HTML" | "CSS" => return None,
        _ => Language::Other,
    })
}

/// A short sum of a text, the same in every run and on every computer.
pub(super) fn sum(text: &str) -> u32 {
    let mut sum = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in text.as_bytes() {
        sum = (sum ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (sum ^ (sum >> 32)) as u32
}

/// Read what `text`, the file at `path`, defines and uses.
pub fn read(path: &str, text: &str) -> Facts {
    let lines: Vec<&str> = text.lines().collect();
    let mut facts = Facts {
        lines: lines.len() as u32,
        ..Facts::default()
    };
    let Some(language) = family(path) else {
        return facts;
    };
    if language == Language::Markdown {
        facts.symbols = headings(&lines);
        return facts;
    }
    // Where the text of a comment or a long string goes on.
    let mut until: Option<&str> = None;
    for (at, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if let Some(end) = until {
            if trimmed.contains(end) {
                until = None;
            }
            continue;
        }
        until = opens(language, trimmed);
        if trimmed.is_empty() || is_comment(language, trimmed) || line.len() > 1000 {
            continue;
        }
        if is_use(language, trimmed) {
            let words = trimmed.split(|c: char| !c.is_alphanumeric() && c != '_');
            let words = words.filter(|word| word.len() > 1);
            facts.uses.extend(words.map(sum));
        }
        if facts.symbols.len() == MOST {
            continue;
        }
        let indent = line.len() - trimmed.len();
        let Some((kind, name)) = definition(language, trimmed, indent) else {
            continue;
        };
        let end = end_of(language, &lines, at, indent);
        let body = lines[at..end].iter();
        let body = body.fold(0u32, |all, line| {
            all.rotate_left(5)
                .wrapping_mul(31)
                .wrapping_add(sum(line.trim_end()))
        });
        facts.symbols.push(Symbol {
            name: name.into(),
            kind,
            line: at as u32 + 1,
            end: end as u32,
            sum: body,
        });
    }
    facts.uses.sort_unstable();
    facts.uses.dedup();
    facts
}

fn headings(lines: &[&str]) -> Vec<Symbol> {
    let mut found: Vec<(usize, usize, &str)> = Vec::new();
    let mut code = false;
    for (at, line) in lines.iter().enumerate() {
        code ^= line.trim_start().starts_with("```");
        let level = line.bytes().take_while(|&byte| byte == b'#').count();
        if !code && (1..=4).contains(&level) && line[level..].starts_with(' ') {
            found.push((
                at,
                level,
                line[level..].trim().trim_end_matches('#').trim_end(),
            ));
        }
    }
    let last = lines.len();
    let symbols = found
        .iter()
        .enumerate()
        .take(MOST)
        .map(|(index, &(at, level, name))| {
            let next = found[index + 1..]
                .iter()
                .find(|(_, other, _)| *other <= level);
            let end = next.map_or(last, |(next, ..)| *next);
            Symbol {
                name: name.into(),
                kind: Kind::Heading,
                line: at as u32 + 1,
                end: end as u32,
                sum: lines[at..end].iter().fold(0u32, |all, line| {
                    all.rotate_left(5)
                        .wrapping_mul(31)
                        .wrapping_add(sum(line.trim_end()))
                }),
            }
        });
    symbols.collect()
}

/// What ends the comment or string that this line opens and does not close.
fn opens(language: Language, line: &str) -> Option<&'static str> {
    if matches!(language, Language::Python) {
        for quotes in ["\"\"\"", "'''"] {
            if line.matches(quotes).count() % 2 == 1 {
                return Some(if quotes == "'''" { "'''" } else { "\"\"\"" });
            }
        }
        return None;
    }
    let (open, close) = match language {
        Language::Lua => ("--[[", "]]"),
        Language::Ruby => ("=begin", "=end"),
        Language::Shell | Language::Python => return None,
        _ => ("/*", "*/"),
    };
    // Only at the beginning: `"src/*"` is no comment.
    let rest = line.strip_prefix(open)?;
    (!rest.contains(close)).then_some(close)
}

fn is_comment(language: Language, line: &str) -> bool {
    let starts: &[&str] = match language {
        Language::Python | Language::Ruby | Language::Shell => &["#"],
        Language::Lua | Language::Sql => &["--"],
        Language::C => &["//", "*", "/*"],
        _ => &["//", "*", "/*", "#!", "# ", "--", "@"],
    };
    // An annotation may stand before a definition in the same line.
    starts.iter().any(|start| line.starts_with(start))
        && !(line.starts_with('@') && line.contains(' '))
}

fn is_use(language: Language, line: &str) -> bool {
    let starts: &[&str] = match language {
        Language::Rust => &["use ", "pub use ", "pub(crate) use ", "mod ", "pub mod "],
        Language::Python => &["import ", "from "],
        Language::C => &["#include", "#import", "import "],
        Language::Script => &["import ", "export ", "} from "],
        Language::Go => &["import ", "\""],
        Language::Java => &["import ", "using ", "use ", "require"],
        Language::Ruby => &["require", "include ", "extend "],
        Language::Shell => &["source ", ". "],
        _ => &["import ", "use ", "open ", "include ", "require"],
    };
    starts.iter().any(|start| line.starts_with(start))
        || line.contains("require(")
        || line.contains("import(")
}

/// Words that say more about a definition, but not what it is.
const MODIFIERS: [&str; 37] = [
    "pub",
    "export",
    "default",
    "async",
    "static",
    "public",
    "private",
    "protected",
    "internal",
    "final",
    "abstract",
    "override",
    "open",
    "sealed",
    "data",
    "inline",
    "virtual",
    "unsafe",
    "declare",
    "partial",
    "readonly",
    "suspend",
    "local",
    "extern",
    "global",
    "constexpr",
    "explicit",
    "friend",
    "mutating",
    "lateinit",
    "companion",
    "annotation",
    "tailrec",
    "operator",
    "new",
    "noinline",
    "fileprivate",
];

fn name_in(text: &str) -> &str {
    let text = text.trim_start();
    let end = text.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'));
    &text[..end.unwrap_or(text.len())]
}

fn definition(language: Language, line: &str, indent: usize) -> Option<(Kind, &str)> {
    let mut rest = line;
    // `pub(crate) async fn`, `export default class`, `@Override public void`.
    loop {
        if rest.starts_with('@') && matches!(language, Language::Java | Language::Script) {
            rest = rest
                .split_once(' ')
                .map_or("", |(_, rest)| rest)
                .trim_start();
            continue;
        }
        let word = name_in(rest);
        let is_item = language == Language::Rust && word == "static";
        if word.is_empty() || is_item || !MODIFIERS.contains(&word) {
            break;
        }
        let mut after = &rest[word.len()..];
        if word == "pub" && after.starts_with('(') {
            after = after.split_once(')').map_or("", |(_, after)| after);
        }
        if word == "extern" {
            let abi = after.trim_start().strip_prefix('"');
            after = abi
                .and_then(|abi| abi.split_once('"'))
                .map_or(after, |(_, after)| after);
        }
        // `default:` or `open(...)` are something else.
        if !after.starts_with(char::is_whitespace) {
            break;
        }
        rest = after.trim_start();
    }
    let word = name_in(rest);
    let after = rest[word.len()..].trim_start();
    let named = |kind: Kind, text| {
        let name = name_in(text);
        (!name.is_empty()).then_some((kind, name))
    };
    use Kind::{Constant, Function, Module, Part, Type};
    let spaced = rest[word.len()..].starts_with(char::is_whitespace);
    match language {
        Language::Rust => match word {
            // `const fn`, `const NAME`, `const _`.
            "const" if name_in(after) == "fn" || name_in(after) == "unsafe" => {
                definition(language, after, indent)
            }
            "fn" => named(Function, after),
            "struct" | "enum" | "trait" | "union" | "type" if spaced => named(Type, after),
            "const" | "static" if spaced => {
                named(Constant, after.strip_prefix("mut ").unwrap_or(after))
                    .filter(|found| found.1 != "_")
            }
            "var" if indent == 0 => {
                let after = after
                    .strip_prefix('<')
                    .and_then(|rest| rest.split_once('>'));
                named(Constant, after.map_or(&rest[3..], |(_, after)| after))
            }
            "mod" if spaced && !line.trim_end().ends_with(';') => named(Module, after),
            "macro_rules" => named(Function, after.trim_start_matches('!')),
            "impl" => {
                let mut subject = after;
                if subject.starts_with('<') {
                    subject = after_brackets(subject);
                }
                let head = subject.split('{').next().unwrap_or(subject);
                if let Some((_, of)) = head.split_once(" for ") {
                    subject = of;
                }
                let path = subject
                    .trim_start_matches(['&', ' '])
                    .split(['<', ' ', '{'])
                    .next()?;
                named(Part, path.rsplit("::").next()?)
            }
            _ => None,
        },
        Language::Python => match word {
            "def" => named(Function, after),
            "class" => named(Type, after),
            _ if indent == 0 && is_constant(word) && after.starts_with(['=', ':']) => {
                Some((Constant, word))
            }
            _ => None,
        },
        Language::Go => match word {
            "func" if after.starts_with('(') => named(Function, after.split_once(')')?.1),
            "func" => named(Function, after),
            "type" if spaced && !after.starts_with('(') => named(Type, after),
            "const" | "var" if indent == 0 && !after.starts_with('(') => named(Constant, after),
            _ => None,
        },
        Language::Script => match word {
            "function" => named(Function, after.trim_start_matches('*')),
            "class" | "interface" | "enum" if spaced => named(Type, after),
            "type" if spaced && after.contains('=') => named(Type, after),
            "namespace" | "module" if spaced && line.trim_end().ends_with('{') => {
                named(Module, after)
            }
            "const" | "let" | "var" if spaced => {
                let (name, value) = after.split_once('=')?;
                let value = value.trim_start();
                let is_function = value.starts_with("function")
                    || value.starts_with("async")
                    || value.contains("=>")
                    || (value.starts_with('(') && !value.contains(')'));
                let name = name_in(name);
                if name.is_empty() {
                    None
                } else if is_function {
                    Some((Function, name))
                } else {
                    (indent == 0 && word == "const").then_some((Constant, name))
                }
            }
            _ => method(language, rest, indent),
        },
        Language::Java => match word {
            "class" | "interface" | "enum" | "record" | "struct" | "object" | "trait"
            | "protocol" | "mixin" | "actor"
                if spaced =>
            {
                // `enum class Name` and `data object Name`.
                let after = after.strip_prefix("class ").unwrap_or(after);
                named(Type, after)
            }
            "extension" => named(Part, after),
            "namespace" => named(Module, after.rsplit(['.', '\\']).next()?),
            "fun" | "func" | "function" | "def" => {
                let after = if after.starts_with('<') {
                    after_brackets(after)
                } else {
                    after
                };
                // `fun Type.name(`.
                let head = after.split('(').next().unwrap_or(after);
                named(Function, head.rsplit('.').next()?)
            }
            "init" if after.starts_with('(') => Some((Function, word)),
            _ => method(language, rest, indent),
        },
        Language::C => {
            if let Some(macro_) = line.strip_prefix("#define") {
                let name = name_in(macro_);
                // What guards a header against being read twice is no constant.
                let guard = macro_.trim() == name;
                let is_function = macro_.trim_start()[name.len()..].starts_with('(');
                return (!guard && !name.is_empty())
                    .then_some((if is_function { Function } else { Constant }, name));
            }
            match word {
                "typedef" => {
                    let end = line.trim_end().strip_suffix(';')?;
                    let name = end.rsplit([' ', '*', ')']).next()?;
                    (name_in(name) == name)
                        .then_some(())
                        .and_then(|()| named(Type, name))
                }
                "struct" | "class" | "enum" | "union" | "namespace" if spaced => {
                    let after = after.strip_prefix("class ").unwrap_or(after);
                    let name = name_in(after);
                    let left = after[name.len()..].trim();
                    let kind = if word == "namespace" { Module } else { Type };
                    // `struct a b;`, `struct a;` and `struct a *f(` name it only.
                    let defines =
                        left.is_empty() || left.starts_with(['{', ':']) || left == "final";
                    if defines {
                        named(kind, name)
                    } else {
                        method(language, rest, indent)
                    }
                }
                "template" => None,
                _ => method(language, rest, indent),
            }
        }
        Language::Ruby => match word {
            "def" => {
                let name = after.strip_prefix("self.").unwrap_or(after);
                named(Function, name)
            }
            "class" => named(Type, after.rsplit("::").next()?),
            "module" => named(Module, after),
            _ => None,
        },
        Language::Lua => match word {
            "function" => {
                let name = after.split('(').next()?;
                named(Function, name.rsplit(['.', ':']).next()?)
            }
            _ => None,
        },
        Language::Shell => match word.to_ascii_lowercase().as_str() {
            "function" | "filter" => {
                let end = after.find(|c: char| c.is_whitespace() || c == '(' || c == '{');
                let name = &after[..end.unwrap_or(after.len())];
                (!name.is_empty()).then_some((Function, name))
            }
            "class" => named(Type, after),
            _ => {
                let name = line.split("()").next()?;
                let plain = |c: char| c.is_alphanumeric() || "_-:.".contains(c);
                let fits = name.len() < line.len() && !name.is_empty() && name.chars().all(plain);
                fits.then_some((Function, name))
            }
        },
        Language::Sql => {
            let upper = line.to_ascii_uppercase();
            let after = upper.strip_prefix("CREATE ")?;
            let kinds = [
                ("TABLE", Type),
                ("VIEW", Type),
                ("TYPE", Type),
                ("FUNCTION", Function),
                ("PROCEDURE", Function),
                ("TRIGGER", Function),
            ];
            let (kind, at) = kinds.iter().find_map(|(word, kind)| {
                let at = after.find(&format!("{word} "))?;
                (at < 24).then_some((*kind, "CREATE ".len() + at + word.len()))
            })?;
            let mut name = line.get(at..)?.trim_start();
            for skipped in ["IF NOT EXISTS ", "if not exists "] {
                name = name.strip_prefix(skipped).unwrap_or(name);
            }
            let name = name.split(['(', ' ', ';']).next()?.rsplit('.').next()?;
            named(kind, name.trim_matches(['"', '`', '[', ']']))
        }
        Language::Markdown => None,
        Language::Other => match word {
            "fn" | "func" | "function" | "def" | "defp" | "defmacro" | "proc" | "sub" if spaced => {
                named(Function, after)
            }
            "class" | "struct" | "enum" | "interface" | "trait" | "type" | "newtype" if spaced => {
                named(Type, after)
            }
            "module" | "defmodule" | "package" if spaced => {
                named(Module, after.split_whitespace().next()?.rsplit('.').next()?)
            }
            "const" | "let" if indent == 0 && spaced => named(Constant, after),
            _ => None,
        },
    }
}

/// `LIMIT`, `MAX_SIZE`.
fn is_constant(word: &str) -> bool {
    word.len() > 1
        && word
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        && word.contains(|c: char| c.is_ascii_uppercase())
}

/// What follows the first pair of angle brackets.
fn after_brackets(text: &str) -> &str {
    let mut depth = 0;
    for (at, c) in text.char_indices() {
        match c {
            '<' => depth += 1,
            '>' if !text[..at].ends_with('-') => {
                depth -= 1;
                if depth == 0 {
                    return text[at + 1..].trim_start();
                }
            }
            _ => {}
        }
    }
    text
}

/// A function that no word announces: `int main(void) {`, `render() {`, `Name(int a) : b(a) {`.
fn method(language: Language, line: &str, indent: usize) -> Option<(Kind, &str)> {
    const NOT: [&str; 34] = [
        "if", "else", "for", "while", "switch", "return", "catch", "throw", "case", "do", "sizeof",
        "await", "using", "lock", "foreach", "with", "yield", "super", "this", "assert", "goto",
        "delete", "typeof", "in", "of", "not", "and", "or", "when", "guard", "defer", "go",
        "select", "try",
    ];
    let end = line.trim_end();
    let (head, _) = line.split_once('(')?;
    let head = head.trim_end();
    let start = head.rfind(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'));
    let start = start.map_or(0, |at| {
        at + head[at..].chars().next().map_or(1, char::len_utf8)
    });
    let (before, name) = (head[..start].trim_end(), &head[start..]);
    let mut words = before.split_whitespace();
    let first = words.next().unwrap_or(name);
    if name.is_empty()
        || name.starts_with(|c: char| c.is_ascii_digit())
        || NOT.contains(&name)
        || NOT.contains(&first.trim_end_matches(':'))
        || before.contains([
            '=', '"', '\'', '(', ')', '{', '}', ';', '.', '|', '!', '?', '#',
        ])
        || before.ends_with([',', '+', '-', '/', '<'])
    {
        return None;
    }
    // A call ends with a semicolon, and so does a declaration without a body.
    let has_body = end.ends_with('{') || (end.contains('{') && end.ends_with('}'));
    let goes_on = end.ends_with([',', '(']) || end.ends_with(')');
    let fits = match language {
        Language::Script => before.is_empty() || before == "*" || matches!(first, "get" | "set"),
        // The type of a function may stand in the line above.
        Language::C => {
            let is_macro = !name.contains(|c: char| c.is_ascii_lowercase());
            !before.is_empty() || (has_body && !is_macro) || (indent == 0 && !is_macro)
        }
        _ => !before.is_empty() || (has_body && name.starts_with(char::is_uppercase)),
    };
    let defines = match language {
        Language::Script => end.ends_with('{') && indent > 0,
        // Within a function a line like `foo(a,` is a call, which has nothing before it.
        Language::C if indent == 0 => has_body || goes_on || !end.ends_with(';'),
        _ => has_body || (goes_on && !before.is_empty()),
    };
    (fits && defines).then_some((Kind::Function, name))
}

/// The line after the last one of the definition in line `at`: it goes on for as long as
/// the lines are indented further, and with the bracket that closes it.
fn end_of(language: Language, lines: &[&str], at: usize, indent: usize) -> usize {
    let first = lines[at].trim_end();
    let one = first.ends_with(';')
        || (first.ends_with('}') && first.contains('{'))
        || (first.starts_with("#define") && !first.ends_with('\\'));
    if one {
        return at + 1;
    }
    if first.starts_with("#define") {
        let goes_on = lines[at..]
            .iter()
            .take_while(|line| line.trim_end().ends_with('\\'));
        return (at + goes_on.count() + 1).min(lines.len());
    }
    let mut last = at + 1;
    for (next, line) in lines.iter().enumerate().skip(at + 1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let depth = line.len() - line.trim_start().len();
        if depth > indent {
            last = next + 1;
            continue;
        }
        let word = name_in(trimmed);
        let closes = trimmed.starts_with('}') || matches!(word, "end" | "fi" | "done");
        if closes && language != Language::Python {
            return next + 1;
        }
        // Arguments and the bracket of the body may stand at the same depth. So do labels and
        // directives of C, with the body going on after them.
        let within = trimmed.starts_with([')', '{', ']'])
            || (language == Language::C && (trimmed.starts_with('#') || is_label(trimmed)))
            || trimmed.starts_with("where");
        if !within {
            // A function of C whose name stands below its type and above the bracket.
            break;
        }
        last = next + 1;
    }
    last
}

fn is_label(line: &str) -> bool {
    line.strip_suffix(':')
        .is_some_and(|name| name_in(name) == name && !name.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(path: &str, text: &str) -> Vec<String> {
        let symbols = read(path, text).symbols.into_iter();
        symbols
            .map(|symbol| {
                format!(
                    "{}{} {}-{}",
                    symbol.kind.letter(),
                    symbol.name,
                    symbol.line,
                    symbol.end
                )
            })
            .map(|line| format!("{} {}", &line[..1], &line[1..]))
            .collect()
    }

    #[test]
    fn rust() {
        let text = "\
use crate::gpu::{Context, Device};
/// Not `fn this`.
pub(crate) const fn limit() -> usize { 3 }
pub struct Engine<'a> {
    name: &'a str,
}

impl<'a, T: Fn(u8) -> u8> Runner<T> for Engine<'a> {
    pub async fn run(
        &self,
    ) -> Result<()> {
        call(x);

        let y = 1;
    }
}
static mut COUNT: u32 = 0;
macro_rules! twice {
    () => {};
}
mod tests {
}
extern \"C\" fn hook() {}
/*
fn hidden() {}
*/
type Row = Vec<u8>;
";
        assert_eq!(
            names("a/b.rs", text),
            [
                "f limit 3-3",
                "t Engine 4-6",
                "p Engine 8-16",
                "f run 9-15",
                "c COUNT 17-17",
                "f twice 18-20",
                "m tests 21-22",
                "f hook 23-23",
                "t Row 27-27",
            ]
        );
        let uses = read("a.rs", text).uses;
        assert!(uses.contains(&sum("Context")) && uses.contains(&sum("gpu")));
        assert!(!uses.contains(&sum("Engine")));
    }

    #[test]
    fn python() {
        let text = "\
import os
from a.b import c
MAX_SIZE = 3
class Net(nn.Module):
    \"\"\"def not_this():
    class Neither
    \"\"\"
    def forward(self, x):
        if x:
            return 1

        return 2

async def main():
    pass
x = 1
";
        assert_eq!(
            names("m.py", text),
            [
                "c MAX_SIZE 3-3",
                "t Net 4-12",
                "f forward 8-12",
                "f main 14-15"
            ]
        );
    }

    #[test]
    fn scripts() {
        let text = "\
import { a } from './lib/helper.js';
export const LIMIT = 3;
export default async function load(url) {
  if (url) {
    go(url);
  }
}
const add = (a, b) => a + b;
class View extends Base {
  constructor(a) {
    super(a);
  }
  async render() {
    return html(1);
  }
  get size() { return 1; }
}
export interface Shape {
  x: number;
}
type Pair = [number, number];
";
        assert_eq!(
            names("a.ts", text),
            [
                "c LIMIT 2-2",
                "f load 3-7",
                "f add 8-8",
                "t View 9-17",
                "f constructor 10-12",
                "f render 13-15",
                "t Shape 18-20",
                "t Pair 21-21",
            ]
        );
    }

    #[test]
    fn c_and_its_relatives() {
        let text = "\
#ifndef A_H
#define A_H
#include <linux/slab.h>
#define PAGE 4096
#define MAX(a, b) \\
    ((a) > (b))
struct page;
struct list {
\tint x;
};
typedef unsigned long size;
int declared(int a);
static inline struct list *find(struct list *l,
\t\t\t\tint x)
{
\tif (x) {
\t\tgo(x);
\t}
out:
\treturn l;
}
void
main(void)
{
}
namespace ml {
class Tensor : public Base {
 public:
  Tensor(int a) : a_(a) {}
  int size() const { return a_; }
  int other(int b);
};
}
int Tensor::other(int b) {
  return b;
}
";
        assert_eq!(
            names("a.hpp", text),
            [
                "c PAGE 4-4",
                "f MAX 5-6",
                "t list 8-10",
                "t size 11-11",
                "f find 13-21",
                "f main 23-25",
                "m ml 26-26",
                "t Tensor 27-32",
                "f Tensor 29-29",
                "f size 30-30",
                "f other 34-36",
            ]
        );
    }

    #[test]
    fn others() {
        let go = "package a\nfunc (s *Server) Run(x int) error {\n\treturn nil\n}\ntype Server struct {\n}\n";
        assert_eq!(names("a.go", go), ["f Run 2-4", "t Server 5-6"]);
        let java = "\
import java.util.List;
@Service public final class Shop {
    private int count = f(3);
    @Override
    public List<String> names(int a) {
        return other(a);
    }
    Shop() {
    }
}
";
        assert_eq!(
            names("Shop.java", java),
            ["t Shop 2-10", "f names 5-7", "f Shop 8-9"]
        );
        let kotlin = "data class User(val a: Int)\nsuspend fun <T> List<T>.second(): T {\n  return this[1]\n}\n";
        assert_eq!(names("a.kt", kotlin), ["t User 1-1", "f second 2-4"]);
        let ruby = "class A::B\n  def self.run\n    1\n  end\nend\n";
        assert_eq!(names("a.rb", ruby), ["t B 1-5", "f run 2-4"]);
        let shell = "build() {\n  make\n}\nfunction Get-Thing {\n}\n";
        assert_eq!(names("a.sh", shell), ["f build 1-3", "f Get-Thing 4-5"]);
        let sql = "CREATE TABLE IF NOT EXISTS app.users (\n  id int\n);\n";
        assert_eq!(names("a.sql", sql), ["t users 1-3"]);
        let text = "# Title\ntext\n## Part\n```\n# no\n```\n# Other\n";
        assert_eq!(
            names("a.md", text),
            ["h Title 1-6", "h Part 3-6", "h Other 7-7"]
        );
        assert!(names("a.json", "{}").is_empty());
        assert_eq!(read("a.json", "{\n}\n").lines, 2);
    }

    #[test]
    fn a_change_shows_where_it_is() {
        let before = read("a.rs", "fn a() {\n    1\n}\nfn b() {\n    2\n}\n").symbols;
        let after = read("a.rs", "\nfn a() {\n    1\n}\nfn b() {\n    3\n}\n").symbols;
        assert_eq!(before[0].sum, after[0].sum);
        assert_ne!(before[1].sum, after[1].sum);
    }
}
