//! Searches for a pattern instead of words. They give every line that fits and how many
//! there are, so that a model does not have to guess what a search has left out.

use fancy_regex::{Regex, RegexBuilder};

/// Characters of a line that are shown.
const WIDTH: usize = 200;
/// Files that are named when there is no room for their lines.
const NAMED: usize = 12;

pub(crate) const NO_LINE: &str = "No line fits this pattern. The passages with its words:\n\n";

/// The lines of one file that fit, with their numbers.
pub(crate) type Found = (String, Vec<(usize, String)>);

pub(crate) struct Pattern(Regex);

impl Pattern {
    /// None if these are words and no pattern.
    pub(crate) fn read(query: &str) -> Option<Self> {
        Self::build(query, false)
    }

    /// The same for small and capital letters.
    pub(crate) fn any_case(query: &str) -> Option<Self> {
        Self::build(query, true)
    }

    fn build(query: &str, any_case: bool) -> Option<Self> {
        let query = plain(query);
        let signs = [
            r"\w", r"\d", r"\s", r"\b", r"\W", r"\D", r"\S", r"\(", r"\)", r"\.", r"\[", r"\{",
            ".*", ".+", "[^", "[a-z", "[A-Z", "[0-9", "(?",
        ];
        let sign = signs.iter().any(|sign| query.contains(sign));
        if !sign && !query.starts_with('^') && !has_choice(query) {
            return None;
        }
        let mut builder = RegexBuilder::new(query);
        builder.case_insensitive(any_case).backtrack_limit(50_000);
        builder.build().ok().map(Self)
    }

    /// The lines that fit, counted from 1.
    pub(crate) fn lines(&self, text: &str) -> Vec<(usize, String)> {
        let lines = text.lines().enumerate();
        let fitting = lines.filter_map(|(at, line)| {
            let found = self.0.find(line).ok()??;
            Some((at + 1, part(line, found.start())))
        });
        fitting.collect()
    }
}

/// `(list|get)_models` or `(async )?fn`, and not `run()?` in a question.
fn has_choice(query: &str) -> bool {
    query.match_indices('(').any(|(at, _)| {
        let rest = &query[at + 1..];
        rest.find(')').is_some_and(|end| {
            let choice = rest[..end].contains('|');
            let maybe = rest[end + 1..].starts_with(['?', '*', '+']);
            end > 0 && (choice || maybe)
        })
    })
}

fn plain(query: &str) -> &str {
    let query = query.trim();
    let inner = |quote| query.strip_prefix(quote)?.strip_suffix(quote);
    inner('"').or_else(|| inner('`')).unwrap_or(query)
}

/// A line, or what surrounds the place that was found in a long one.
fn part(line: &str, at: usize) -> String {
    let line_start = line.len() - line.trim_start().len();
    let line_end = line.trim_end();
    if line_end.len() - line_start.min(line_end.len()) <= WIDTH {
        return line.trim().to_owned();
    }
    let from = if at < line_start + WIDTH / 2 {
        line_start
    } else {
        at - WIDTH / 4
    };
    let from = (0..=from).rfind(|&at| line.is_char_boundary(at));
    let from = from.unwrap_or(0);
    let text: String = line[from..].chars().take(WIDTH).collect();
    let before = if from > line_start { "… " } else { "" };
    let after = if from + text.len() < line_end.len() {
        " …"
    } else {
        ""
    };
    format!("{before}{}{after}", text.trim_end())
}

/// The words in a pattern, for a search when no line fits it.
pub(crate) fn words(query: &str) -> String {
    let mut text = String::new();
    let mut rest = plain(query).chars().peekable();
    while let Some(c) = rest.next() {
        match c {
            '\\' => {
                let class = rest.next_if(|c| "wdsbWDSB".contains(*c));
                let word = rest.peek().is_some_and(|c| c.is_alphabetic());
                // The folder in `C:\data` is no digit.
                match class {
                    Some(class) if word && !matches!(class, 'b' | 'B') => text.push(class),
                    _ => text.push(' '),
                }
            }
            '|' | '_' | '-' | ':' | '/' => text.push(c),
            c if c.is_alphanumeric() => text.push(c),
            _ => text.push(' '),
        }
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    words.join(" ")
}

/// All that was found, or as much as fits into `most` characters and what is missing.
pub(crate) fn report(found: Vec<Found>, most: usize) -> Option<String> {
    let found: Vec<Found> = found
        .into_iter()
        .filter(|(_, lines)| !lines.is_empty())
        .collect();
    let count = |found: &[Found]| found.iter().map(|(_, lines)| lines.len()).sum::<usize>();
    let all = count(&found);
    if all == 0 {
        return None;
    }
    let many = |count: usize, one: &str, more: &str| {
        format!("{count} {}", if count == 1 { one } else { more })
    };
    let mut text = format!(
        "{} in {} fit{} this pattern.",
        many(all, "line", "lines"),
        many(found.len(), "file", "files"),
        if all == 1 { "s" } else { "" }
    );
    let room = most.saturating_sub(300).max(300);
    let mut left: Vec<(&str, usize)> = Vec::new();
    for (path, lines) in &found {
        let mut shown = 0;
        for (number, line) in lines {
            let head = if shown == 0 {
                format!("\n\n{path}:")
            } else {
                String::new()
            };
            let next = format!("{head}\n{number}: {line}");
            if text.len() + next.len() > room {
                break;
            }
            text.push_str(&next);
            shown += 1;
        }
        if shown < lines.len() {
            left.push((path, lines.len() - shown));
        }
    }
    if !left.is_empty() {
        let missing = left.iter().map(|(_, count)| count).sum::<usize>();
        let named = left.iter().take(NAMED);
        let named: Vec<String> = named
            .map(|(path, count)| format!("{path} ({count})"))
            .collect();
        let more = if left.len() > NAMED {
            " and others"
        } else {
            ""
        };
        text.push_str(&format!(
            "\n\n[{} not shown, in {}{more}. A narrower pattern shows them.]",
            many(missing, "more line is", "more lines are"),
            named.join(", ")
        ));
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_that_fits_is_found_and_counted() {
        for words in [
            "who keeps the key?",
            "parse_header|read",
            "3.5 percent",
            "a.b",
        ] {
            assert!(Pattern::read(words).is_none(), "{words}");
        }
        for pattern in [
            r"fn \w+",
            "(list|get)_models",
            "pub (async )?fn go",
            "^use ",
        ] {
            assert!(Pattern::read(pattern).is_some(), "{pattern}");
        }
        assert!(Pattern::read("what does run()? do").is_none());
        let pattern = Pattern::read(r"Room \w+ has seats for \d+ people").unwrap();
        let text =
            "Rooms\n  Room Aurora has seats for 64 people.\n\nRoom Birch has seats for 7 people.";
        let lines = pattern.lines(text);
        assert_eq!(
            lines[0],
            (2, "Room Aurora has seats for 64 people.".to_owned())
        );
        let report_of = |most| {
            let files = [("a.txt", lines.clone()), ("b.txt", Vec::new())];
            let files = files.map(|(path, lines)| (path.to_owned(), lines));
            report(files.to_vec(), most).unwrap()
        };
        assert!(report_of(2000).starts_with("2 lines in 1 file fit this pattern.\n\na.txt:\n2: "));
        assert!(!report_of(2000).contains("not shown"));
        assert!(report(vec![("a".to_owned(), Vec::new())], 900).is_none());

        let many: Vec<_> = (1..=100).map(|at| (at, "x".repeat(40))).collect();
        let text = report(vec![("long.txt".to_owned(), many)], 1300).unwrap();
        assert!(text.len() < 1300);
        assert!(text.starts_with("100 lines"));
        let shown = text.lines().filter(|line| line.contains(": x")).count();
        assert!(
            text.contains(&format!("{} more lines are not shown", 100 - shown)),
            "{text}"
        );
    }

    #[test]
    fn long_lines_and_words_of_patterns() {
        let line = format!("{}é needle {}", "ä".repeat(400), "z".repeat(400));
        let pattern = Pattern::read(r"needle\s").unwrap();
        let (_, shown) = &pattern.lines(&line)[0];
        assert!(shown.contains("needle") && shown.starts_with("… ") && shown.ends_with(" …"));
        assert!(shown.chars().count() < WIDTH + 6);
        assert_eq!(words(r"fn\s+\w+_slot\("), "fn _slot");
        assert_eq!(words(r"\bchoose\b|C:\data"), "choose |C:data");
        assert!(Pattern::read("Slot").is_none());
        assert!(Pattern::read(r"fn slot\(")
            .unwrap()
            .lines("FN SLOT(")
            .is_empty());
        let any = Pattern::any_case(r"fn slot\(").unwrap();
        assert_eq!(any.lines("FN SLOT(").len(), 1);
    }
}
