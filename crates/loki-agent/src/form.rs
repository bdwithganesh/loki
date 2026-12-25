//! Does an answer have the form that was asked for? Lengths, numbers of points and letters
//! can be counted, and models count badly.

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Limit {
    Exactly(usize),
    AtMost(usize),
    AtLeast(usize),
    About(usize),
}

impl Limit {
    fn allows(self, count: usize) -> bool {
        match self {
            Self::Exactly(wanted) => count == wanted,
            Self::AtMost(most) => count <= most,
            Self::AtLeast(least) => count >= least,
            Self::About(about) => count * 4 >= about * 3 && count * 4 <= about * 5,
        }
    }

    fn words(self) -> String {
        match self {
            Self::Exactly(count) => format!("exactly {count}"),
            Self::AtMost(count) => format!("at most {count}"),
            Self::AtLeast(count) => format!("at least {count}"),
            Self::About(count) => format!("about {count}"),
        }
    }
}

fn number(word: &str) -> Option<usize> {
    const NAMES: [&str; 13] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve",
    ];
    let named = NAMES.iter().position(|name| *name == word);
    named.or_else(|| word.replace(',', "").parse().ok())
}

/// What a request demands of things like `words`, and whether for each part of the answer.
fn limits(request: &str, things: &[&str]) -> Vec<(Limit, bool)> {
    let mut found = Vec::new();
    // Commas stay with numbers like 1,000.
    for sentence in request
        .to_lowercase()
        .split(['.', ';', '\n', '!', '?', ':'])
    {
        let words: Vec<&str> = sentence
            .split(|c: char| c.is_whitespace() || c == '-' || c == '(' || c == ')')
            .map(|word| word.trim_matches([',', '"', '*']))
            .filter(|word| !word.is_empty())
            .collect();
        for at in 1..words.len() {
            let between = usize::from(matches!(words[at], "short" | "full" | "bullet" | "or"));
            let thing = words.get(at + between).copied().unwrap_or_default();
            if !things.contains(&words[at]) && !(between == 1 && things.contains(&thing)) {
                continue;
            }
            let Some(count) = number(words[at - 1]).filter(|count| (1..=20_000).contains(count))
            else {
                continue;
            };
            let before = words[..at - 1].join(" ");
            let ends = |phrases: &[&str]| phrases.iter().any(|phrase| before.ends_with(phrase));
            let limit = if ends(&["exactly", "precisely"]) {
                Limit::Exactly(count)
            } else if ends(&[
                "at most",
                "maximum",
                "max",
                "maximum of",
                "no more than",
                "up to",
                "not more than",
                "maximal",
            ]) {
                Limit::AtMost(count)
            } else if ends(&["under", "below", "less than", "fewer than"]) {
                Limit::AtMost(count.saturating_sub(1))
            } else if ends(&[
                "at least",
                "minimum",
                "min",
                "minimum of",
                "no less than",
                "not less than",
            ]) {
                Limit::AtLeast(count)
            } else if ends(&["more than", "over"]) {
                Limit::AtLeast(count + 1)
            } else if ends(&[
                "about",
                "around",
                "approximately",
                "roughly",
                "some",
                "in",
                "of",
                "a",
                "with",
                "write",
                "into",
            ]) {
                Limit::About(count)
            } else {
                continue;
            };
            let each = ["each", "every", "per"]
                .iter()
                .any(|word| words.contains(word));
            found.push((limit, each));
        }
    }
    found
}

fn count_words(text: &str) -> usize {
    let words = text.split_whitespace();
    words
        .filter(|word| word.contains(char::is_alphanumeric))
        .count()
}

fn point(line: &str) -> Option<&str> {
    let line = line.trim_start();
    if let Some(rest) = line.strip_prefix(['-', '*', '•', '+']) {
        return rest.starts_with(' ').then(|| rest.trim());
    }
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    let rest = line[digits..].strip_prefix(['.', ')'])?;
    (digits > 0 && rest.starts_with(' ')).then(|| rest.trim())
}

fn sentences(text: &str) -> usize {
    let mut count = 0;
    let mut open = false;
    let characters: Vec<char> = text.trim().chars().collect();
    for (at, c) in characters.iter().enumerate() {
        let next = characters.get(at + 1);
        match c {
            '.' | '!' | '?' | '।' | '。' if next.is_none_or(|c| !c.is_alphanumeric()) => {
                count += usize::from(open);
                open = false;
            }
            c if c.is_alphanumeric() => open = true,
            _ => {}
        }
    }
    count + usize::from(open)
}

/// Rows and columns of a Markdown table, if the request gives their number.
fn table_mistakes(request: &str, answer: &str) -> Vec<String> {
    let words: Vec<&str> = request.split(|c: char| !c.is_alphanumeric()).collect();
    let wanted = |things: [&str; 2]| {
        let named = words
            .windows(2)
            .find(|two| things.contains(&two[1]) && two[1] != two[0]);
        named.and_then(|two| number(two[0]))
    };
    let lines: Vec<&str> = answer
        .lines()
        .map(str::trim)
        .filter(|line| line.contains('|'))
        .collect();
    let mark = |line: &&&str| line.contains('-') && line.chars().all(|c| " |:-".contains(c));
    let mut mistakes = Vec::new();
    let marks = lines.iter().filter(mark).count();
    if lines.is_empty() && request.contains("markdown table") {
        mistakes.push("The answer contains no Markdown table".to_owned());
    } else if marks == 1 {
        let cells = |line: &str| line.trim_matches('|').split('|').count();
        let columns = cells(lines[0]);
        if let Some(wanted) = wanted(["columns", "column"]).filter(|&wanted| wanted != columns) {
            mistakes.push(format!(
                "The table has {columns} columns, asked for were {wanted}"
            ));
        }
        let rows = lines.len() - 2;
        if let Some(wanted) = wanted(["rows", "row"]).filter(|&wanted| wanted != rows) {
            mistakes.push(format!(
                "The table has {rows} rows below its header, asked for were {wanted}"
            ));
        }
        if let Some(line) = lines.iter().find(|line| cells(line) != columns) {
            mistakes.push(format!(
                "This row of the table has not {columns} columns: {line}"
            ));
        }
    }
    mistakes
}

/// Cells like `Row1Col2` or `Header3`, which stand for contents.
fn placeholders(request: &str, answer: &str) -> Option<String> {
    let stands = |cell: &&str| {
        let cell = cell.to_lowercase().replace([' ', '_'], "");
        let name = cell.trim_end_matches(|c: char| c.is_ascii_digit());
        name.len() < cell.len()
            && (["header", "column", "col", "cell", "value", "data"].contains(&name)
                || (name.starts_with("row") && name.ends_with("col")))
    };
    let rows = answer
        .lines()
        .filter(|line| line.trim_start().starts_with('|'));
    let cells: Vec<&str> = rows
        .flat_map(|row| row.split('|').map(str::trim))
        .filter(stands)
        .collect();
    let first = cells.first()?;
    let asked = |cell: &&str| request.contains(&cell.to_lowercase());
    (cells.len() > 2 && !cells.iter().any(asked))
        .then(|| format!("The table has placeholders like \"{first}\" instead of real contents"))
}

/// The letter that `request` does not want, and the words of `answer` that have it.
fn with_letter<'a>(request: &str, answer: &'a str) -> Option<(char, Vec<&'a str>)> {
    let request = request.to_lowercase();
    let bans = [
        "not contain the letter",
        "without the letter",
        "not use the letter",
        "avoid the letter",
        "avoiding the letter",
    ];
    let letter = bans.iter().find_map(|ban| {
        let rest = &request[request.find(ban)? + ban.len()..];
        let rest = rest.trim_start_matches([' ', '"', '\'', '“', '‘']);
        rest.chars().next().filter(|c| c.is_alphabetic())
    })?;
    let has = |word: &&str| word.to_lowercase().contains(letter);
    let words: Vec<&str> = answer.split_whitespace().filter(has).collect();
    (!words.is_empty()).then_some((letter, words))
}

/// How to correct an answer that is nearly right: a few words too long or too short, or with
/// one or two words that are not wanted. A model that writes it anew misses again, but it can
/// change a word.
pub(crate) fn change(request: &str, answer: &str) -> Option<String> {
    if mistakes(request, answer).len() != 1 {
        return None;
    }
    if let Some((letter, words)) = with_letter(request, answer) {
        let words: Vec<&str> = words
            .iter()
            .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()))
            .collect();
        return (words.len() < 3).then(|| {
            format!(
                "[Automatic check: the letter \"{letter}\" is still in {}. Write something without \
                 that letter there, and leave the rest as it is. Reply with the changed answer \
                 only.]",
                words.join(" and in ")
            )
        });
    }
    let count = count_words(answer);
    let limits = limits(request, &["words", "word"]);
    let (limit, _) = limits
        .into_iter()
        .find(|(limit, each)| !each && !limit.allows(count))?;
    let wanted = match limit {
        Limit::Exactly(wanted) | Limit::AtMost(wanted) | Limit::AtLeast(wanted) => wanted,
        Limit::About(_) => return None,
    };
    let off = wanted.abs_diff(count);
    if off > (wanted / 4).max(3) {
        return None;
    }
    let words = if off == 1 { "word" } else { "words" };
    let what = if count < wanted {
        format!("Put {off} more {words} into it, such as an adjective or where and when")
    } else {
        format!("Take {off} {words} out of it")
    };
    Some(format!(
        "[Automatic check: your answer has {count} words, asked for were {}. {what}, and leave the \
         rest as it is. Reply with the changed answer only.]",
        limit.words()
    ))
}

/// A sentence for each demand of `request` that `answer` does not meet.
pub(crate) fn mistakes(request: &str, answer: &str) -> Vec<String> {
    let mut mistakes = Vec::new();
    let points: Vec<&str> = answer.lines().filter_map(point).collect();
    let mut check = |limit: Limit, count: usize, thing: &str| {
        if !limit.allows(count) {
            let wanted = limit.words();
            mistakes.push(format!(
                "The answer has {count} {thing}, asked for were {wanted}"
            ));
        }
    };
    for (limit, each) in limits(
        request,
        &["bullet", "bullets", "points", "items", "tips", "ideas"],
    ) {
        // A list that is not one at all is a matter of taste, a wrong number is not.
        if !each && !points.is_empty() && !matches!(limit, Limit::About(_)) {
            check(limit, points.len(), "points");
        }
    }
    for (limit, each) in limits(request, &["words", "word"]) {
        if each {
            for point in &points {
                check(limit, count_words(point), "words in a point");
            }
        } else {
            check(limit, count_words(answer), "words");
        }
    }
    for (limit, each) in limits(request, &["sentences", "sentence"]) {
        if !each && !matches!(limit, Limit::About(_)) {
            check(limit, sentences(answer), "sentences");
        }
    }
    mistakes.dedup();
    mistakes.truncate(4);

    if let Some((letter, words)) = with_letter(request, answer) {
        let words = words[..words.len().min(6)].join(", ");
        mistakes.push(format!(
            "These words contain the letter \"{letter}\": {words}"
        ));
    }

    let lower = request.to_lowercase();
    if lower.contains("table") {
        mistakes.extend(table_mistakes(&lower, answer));
        mistakes.extend(placeholders(&lower, answer));
        let beside = |line: &&str| !line.trim().is_empty() && !line.contains('|');
        let only = ["nothing else", "only the table", "just the table"];
        if only.iter().any(|phrase| lower.contains(phrase)) && answer.contains('|') {
            if let Some(line) = answer.lines().find(beside) {
                mistakes.push(format!(
                    "Nothing but the table was asked for, and there is also: {}",
                    line.trim()
                ));
            }
        }
    }

    let only = [
        "only the json",
        "only json",
        "nothing else",
        "just the json",
        "only valid json",
    ];
    if lower.contains("json") && only.iter().any(|phrase| lower.contains(phrase)) {
        let text = answer.trim();
        let text = text
            .strip_prefix("```json")
            .or_else(|| text.strip_prefix("```"))
            .unwrap_or(text);
        let text = text.trim().trim_end_matches("```");
        if let Err(error) = serde_json::from_str::<Value>(text) {
            mistakes.push(format!("The answer is not valid JSON: {error}"));
        }
    }
    mistakes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_counted() {
        let request = "Make a Markdown table about bees with exactly 2 columns and 3 rows.";
        let table = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |";
        assert!(mistakes(request, table).is_empty());
        assert_eq!(
            mistakes(request, "| a | b |\n|---|:--|\n| 1 | 2 |\n| 3 |"),
            [
                "The table has 2 rows below its header, asked for were 3",
                "This row of the table has not 2 columns: | 3 |"
            ]
        );
        assert_eq!(
            mistakes(request, "Bees fly."),
            ["The answer contains no Markdown table"]
        );
    }

    #[test]
    fn an_answer_of_nearly_the_right_length_is_changed() {
        let words = |count: usize| "word ".repeat(count);
        let request = "Write one sentence about maps with exactly 24 words.";
        let change = |count: usize| change(request, &words(count)).unwrap_or_default();
        assert!(change(23).contains("Put 1 more word into it"));
        assert!(change(27).contains("Take 3 words out of it"));
        assert_eq!(change(24), "");
        assert_eq!(change(9), "");
        let request = "Write a sentence about bridges without the letter \"s\".";
        let change = super::change(request, "The arch crosses, and I like it.").unwrap();
        assert!(change.contains("is still in crosses."), "{change}");
        assert_eq!(super::change(request, "She sees his ship."), None);
    }

    #[test]
    fn a_table_of_placeholders_is_none() {
        let request = "Make a table about bees.";
        let empty = "| Header1 | Header2 |\n|---|---|\n| Row1Col1 | Row1Col2 |\n| Row2Col1 | x |";
        assert_eq!(mistakes(request, empty).len(), 1);
        let titled = "Here it is:\n\n| Bee |\n|---|\n| Mason |";
        assert_eq!(mistakes(request, titled), Vec::<String>::new());
        let only = "Make a table about bees. Write nothing else.";
        assert!(mistakes(only, titled)[0].ends_with("Here it is:"));
        let real = "| Row | Bee |\n|---|---|\n| Row 1 | Honeybee |\n| Row 2 | Bumblebee |";
        assert_eq!(mistakes(request, real), Vec::<String>::new());
        assert_eq!(
            mistakes("A table with Row1Col1 in it", empty),
            Vec::<String>::new()
        );
    }

    #[test]
    fn lengths_are_counted() {
        let words = |count: usize| "word ".repeat(count);
        for (request, fits, fails) in [
            ("Describe Pune in exactly 23 words.", 23, 22),
            ("Write a summary (at most 50 words)", 50, 51),
            ("Explain it in under 1,000 words", 999, 1000),
            ("Write a 200-word essay", 180, 90),
            ("Tell me more than ten words about tea", 11, 10),
        ] {
            assert_eq!(
                mistakes(request, &words(fits)),
                Vec::<String>::new(),
                "{request}"
            );
            assert_eq!(mistakes(request, &words(fails)).len(), 1, "{request}");
        }
        for request in [
            "Which 5 words did he say?",
            "What are the 3 longest words of the text?",
            "Hello",
        ] {
            assert_eq!(
                mistakes(request, &words(70)),
                Vec::<String>::new(),
                "{request}"
            );
        }
    }

    #[test]
    fn points_letters_and_json_are_checked() {
        let request = "Write exactly 3 bullet points about tea. Each has at most 4 words.";
        assert!(mistakes(request, "- One\n- Two\n- Three words here").is_empty());
        let wrong = mistakes(request, "- One\n- This one has too many words");
        assert_eq!(wrong.len(), 2, "{wrong:?}");
        let request = "A sentence that does not contain the letter \"e\".";
        assert!(mistakes(request, "A cat sat.").is_empty());
        assert_eq!(
            mistakes(request, "The cat"),
            ["These words contain the letter \"e\": The"]
        );
        assert!(mistakes("Give only JSON", "```json\n{\"a\": 1}\n```").is_empty());
        assert_eq!(mistakes("Give only JSON", "Here: {}").len(), 1);
        assert_eq!(
            mistakes(
                "Answer in exactly two sentences",
                "Yes. It costs 2.50 euros."
            )
            .len(),
            0
        );
    }
}
