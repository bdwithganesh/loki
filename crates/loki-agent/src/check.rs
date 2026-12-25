//! Does an answer say only what the conversation supports? A program cannot judge every
//! sentence, but it can compare the things that models make up most often: numbers, links,
//! quotations, files and tests that never were.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::prompt::text_of;
use crate::tools::Toolbox;

/// What was said and found before the answer.
struct Evidence {
    /// Everything the user, files and tools have given, in lower case with single spaces.
    text: String,
    numbers: Vec<f64>,
    /// Names of the tools that worked since the last request.
    used: BTreeSet<String>,
    /// The last request.
    request: String,
}

/// Lower case, one space between words, and only one kind of each quote and dash.
fn plain(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut space = true;
    for c in text.chars().flat_map(char::to_lowercase) {
        let c = match c {
            '‘' | '’' => '\'',
            '“' | '”' | '„' | '«' | '»' => '"',
            '–' | '—' | '‑' | '−' => '-',
            '*' | '`' | '_' => continue,
            c if c.is_whitespace() => ' ',
            c => c,
        };
        if c != ' ' || !space {
            plain.push(c);
        }
        space = c == ' ';
    }
    plain.trim_end().to_owned()
}

/// The numbers of a text as they are written, and their values. `1,234.5`, `12,34,567` and
/// `1 234` are one number.
pub(crate) fn numbers(text: &str) -> Vec<(String, f64)> {
    let characters: Vec<char> = text.chars().collect();
    let digit = |at: usize| characters.get(at).is_some_and(char::is_ascii_digit);
    let mut found = Vec::new();
    let mut at = 0;
    while at < characters.len() {
        if !digit(at) {
            at += 1;
            continue;
        }
        let start = at;
        let mut value = String::new();
        let mut point = false;
        loop {
            while digit(at) {
                value.push(characters[at]);
                at += 1;
            }
            let group = digit(at + 1) && digit(at + 2);
            match characters.get(at) {
                Some(',' | '\u{a0}' | '\u{202f}' | '\'') if group && !point => at += 1,
                Some('.') if digit(at + 1) && !point => {
                    point = true;
                    value.push('.');
                    at += 1;
                }
                _ => break,
            }
        }
        // Parts of names like `v2` or `sha256` are not numbers of an answer.
        let within =
            start > 0 && (characters[start - 1].is_alphabetic() || characters[start - 1] == '_');
        if let (false, Ok(number)) = (within, value.parse()) {
            found.push((characters[start..at].iter().collect(), number));
        }
    }
    found
}

fn digits(written: &str) -> usize {
    let digits = written.chars().filter(char::is_ascii_digit);
    digits.skip_while(|&c| c == '0').count()
}

/// `number` as it is written may be a rounded form of one that was found.
fn supported(written: &str, number: f64, known: &[f64]) -> bool {
    let decimals = written.split_once('.').map_or(0, |(_, after)| after.len());
    let zeros = written.chars().rev().filter(char::is_ascii_digit);
    let zeros = zeros.take_while(|&c| c == '0').count();
    // 1,200,000 may be rounded to its last digit that is not zero.
    let unit = if decimals > 0 {
        0.1f64.powi(decimals as i32)
    } else if zeros >= 3 {
        10f64.powi(zeros as i32)
    } else {
        1.0
    };
    known.iter().any(|&known| {
        let near = |known: f64| (known.abs() - number).abs() <= unit * 0.500_001;
        // A share is often given in percent.
        near(known) || near(known * 100.0) || near(known / 100.0)
    })
}

/// `11 302 486` as one number, if that is one that was found.
fn join_groups(text: &str, known: &[f64]) -> String {
    let parts: Vec<&str> = text.split(' ').collect();
    let mut joined = String::new();
    let mut at = 0;
    while at < parts.len() {
        if at > 0 {
            joined.push(' ');
        }
        let head = parts[at].trim_start_matches(|c: char| !c.is_ascii_digit());
        let mut end = at + 1;
        if (1..=3).contains(&head.len()) && head.bytes().all(|c| c.is_ascii_digit()) {
            let group = |part: &str| {
                let digits = part.bytes().take_while(u8::is_ascii_digit).count();
                (digits == 3, part.len() == 3)
            };
            while end < parts.len() && group(parts[end]).0 {
                end += 1;
                if !group(parts[end - 1]).1 {
                    break;
                }
            }
        }
        let whole = parts[at..end].concat();
        let one = numbers(&whole);
        let fits = |(written, number): &(String, f64)| supported(written, *number, known);
        if end > at + 1 && one.first().is_some_and(fits) {
            joined.push_str(&whole);
            at = end;
        } else {
            joined.push_str(parts[at]);
            at += 1;
        }
    }
    joined
}

/// How the doubt about made-up addresses begins.
pub(crate) const LINKS: &str = "Links that no tool and not the user has given";

fn links(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for start in ["https://", "http://"] {
        for (at, _) in text.match_indices(start) {
            let ends =
                |c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '`' | '|');
            let link = text[at..].split(ends).next().unwrap_or_default();
            found.push(
                link.trim_end_matches(['.', ',', ';', ':', '*', '/', '\''])
                    .to_owned(),
            );
        }
    }
    found
}

/// Texts in double quotes with several words.
fn quotations(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut code = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            code = !code;
        }
        if code {
            continue;
        }
        let line: String = line
            .chars()
            .map(|c| {
                if matches!(c, '“' | '”' | '„') {
                    '"'
                } else {
                    c
                }
            })
            .collect();
        let parts: Vec<&str> = line.split('"').collect();
        // Every second part is inside of quotes, if all of them are closed.
        if parts.len() % 2 == 1 {
            let inside = parts.iter().skip(1).step_by(2);
            found.extend(
                inside
                    .filter(|quote| quote.split_whitespace().count() >= 5)
                    .map(|quote| (*quote).to_owned()),
            );
        }
    }
    found
}

/// Words that contain a dot and an ending, like `src/main.rs`.
pub(crate) fn file_names(text: &str) -> Vec<String> {
    let ends = |c: char| {
        c.is_whitespace() || matches!(c, '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '*' | ',')
    };
    let names = text.split(ends).filter(|word| !word.contains("://"));
    names
        .map(|word| word.trim_end_matches(['.', ':', ';', '!', '?']))
        .filter(|word| {
            word.rsplit_once('.').is_some_and(|(name, ending)| {
                (2..=5).contains(&ending.len())
                    && ending.chars().all(|c| c.is_ascii_alphanumeric())
                    && ending.contains(|c: char| c.is_ascii_alphabetic())
                    && name.chars().any(char::is_alphanumeric)
            })
        })
        .map(str::to_owned)
        .collect()
}

fn evidence(messages: &[Value]) -> Evidence {
    let mut text = String::new();
    let mut used = BTreeSet::new();
    let mut request = String::new();
    let mut earlier = String::new();
    let mut names = std::collections::HashMap::new();
    // What the model has put into files says nothing, until a program was content with it.
    let mut written = String::new();
    for message in messages {
        match message["role"].as_str() {
            Some("user") if message.get("note").is_none() => {
                request = text_of(message);
                used.clear();
                text.push_str(&request);
                text.push_str(&earlier);
                for known in ["project", "memory", "today"] {
                    text.push('\n');
                    text.push_str(message[known].as_str().unwrap_or_default());
                }
            }
            Some("assistant") => {
                // Answers to earlier requests can be referred to, drafts of this one not.
                earlier.push('\n');
                earlier.push_str(&text_of(message));
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    let name = call["function"]["name"].as_str().unwrap_or_default();
                    names.insert(call["id"].as_str().unwrap_or_default(), name);
                    if matches!(name, "write_file" | "edit_file") {
                        let given = call["function"]["arguments"].as_str().unwrap_or_default();
                        let given: Value = serde_json::from_str(given).unwrap_or_default();
                        for part in ["content", "new"] {
                            written.push_str(given[part].as_str().unwrap_or_default());
                            written.push('\n');
                        }
                    }
                }
            }
            Some("tool") => {
                let name = message["tool_call_id"]
                    .as_str()
                    .and_then(|id| names.get(id));
                if message["failed"].as_bool() != Some(true) {
                    used.extend(name.map(|name| (*name).to_owned()));
                    if name == Some(&"run_command") {
                        text.push_str(&std::mem::take(&mut written));
                    }
                }
                text.push_str(&text_of(message));
            }
            _ => {}
        }
        text.push('\n');
    }
    Evidence {
        numbers: numbers(&text)
            .into_iter()
            .map(|(_, number)| number)
            .collect(),
        text: plain(&text),
        used,
        request,
    }
}

/// The lines of `text` that say nothing without support in `messages`.
pub(crate) fn without_doubts(messages: &[Value], text: &str, tools: &Toolbox) -> String {
    if doubts(messages, text, tools).is_empty() {
        return text.to_owned();
    }
    let lines = text
        .lines()
        .filter(|line| doubts(messages, line, tools).is_empty());
    lines.collect::<Vec<_>>().join("\n")
}

/// What `answer` says without support in the conversation before it: a sentence for the
/// model or the user each.
pub fn doubts(messages: &[Value], answer: &str, tools: &Toolbox) -> Vec<String> {
    let evidence = evidence(messages);
    let mut doubts = Vec::new();
    let mut doubt = |what: &str, mut things: Vec<String>| {
        things.dedup();
        things.truncate(5);
        if !things.is_empty() {
            doubts.push(format!("{what}: {}", things.join(", ")));
        }
    };
    let looked = ["read_file", "search_files", "read_page", "web_search"];
    let looked = looked.iter().any(|tool| evidence.used.contains(*tool));
    let computed = evidence.used.contains("run_code") || evidence.used.contains("run_command");

    let links = links(answer).into_iter();
    doubt(
        LINKS,
        links
            .filter(|link| !evidence.text.contains(&plain(link)))
            .collect(),
    );

    // Numbers count where they can be compared: with a question that has some, or with
    // data. Years and small numbers are often common knowledge or an order.
    let given = numbers(&evidence.request).len() >= 2;
    if given || looked || computed {
        let prose = join_groups(&without_code(answer), &evidence.numbers);
        doubt(
            "Numbers that are neither in the question nor in the result of a tool",
            numbers(&prose)
                .into_iter()
                .filter(|(written, number)| {
                    let year = number.fract() == 0.0 && (1000.0..2200.0).contains(number);
                    digits(written) >= 3
                        && !(year && !written.contains(','))
                        && !supported(written, *number, &evidence.numbers)
                })
                .map(|(written, _)| written)
                .collect(),
        );
    }

    if looked {
        let unread = quotations(answer).into_iter().filter(|quote| {
            let quote = plain(quote);
            let parts = quote.split("...").flat_map(|part| part.split('…'));
            let mut parts = parts.map(|part| part.trim_matches([' ', '.', ',', '[', ']']));
            !parts.all(|part| evidence.text.contains(part))
        });
        doubt(
            "Quotations that are not in any text that was read",
            unread.collect(),
        );
    }

    let first_person = [
        "i saved",
        "i've saved",
        "i have saved",
        "i created",
        "i've created",
        "i have created",
        "i wrote",
        "i've written",
        "i have written",
        "i updated",
        "i've updated",
        "saved to",
        "saved as",
        "saved in",
        "has been saved",
        "has been created",
        "save kar di",
        "bana di hai",
        "bana diya",
        "save kar diya",
    ];
    if let Some(folder) = &tools.folder {
        let claims = answer.lines().filter(|line| {
            let line = plain(line);
            first_person.iter().any(|claim| line.contains(claim))
        });
        let missing = claims.flat_map(file_names).filter(|name| {
            let place = folder.place(name);
            !place.is_ok_and(|place| place.exists())
        });
        doubt("Files that do not exist", missing.collect());
    }

    let blocks = answer.split("```").skip(1).step_by(2);
    let scripts = blocks.filter_map(|block| {
        let (kind, code) = block.split_once('\n')?;
        matches!(kind.trim(), "js" | "javascript").then_some(code)
    });
    let scripts: Vec<&str> = scripts.collect();
    let broken = scripts
        .iter()
        .filter_map(|code| tools.sandbox.syntax_error(code));
    doubt("The JavaScript has a syntax error", broken.collect());
    // Examples in the code that say what comes out are run.
    let examples = scripts
        .iter()
        .filter(|code| code.contains("console.log(") && code.contains("//"));
    let failed = examples.flat_map(|code| {
        let printed = tools.sandbox.run(code, None, false);
        if printed.ok {
            crate::tools::expected::failed(code, &printed.text)
        } else {
            Vec::new()
        }
    });
    doubt("The code does not do what it says", failed.collect());

    let tested = [
        "i tested",
        "i've tested",
        "i have tested",
        "i ran the",
        "i've run",
        "i have run",
        "tests pass",
        "all tests passed",
        "i verified",
        "i have verified",
        "test kar liya",
    ];
    let shown = evidence.used.contains("show_page");
    if !computed && !shown {
        let answer = plain(answer);
        let claims = tested.iter().filter(|claim| answer.contains(**claim));
        doubt(
            "A test that did not take place",
            claims.take(1).map(|claim| format!("\"{claim}\"")).collect(),
        );
    }
    // Only where the project was looked at: other answers may be about anything.
    let looked = ["read_file", "search_files", "find_code", "list_files"];
    let looked = looked.iter().any(|tool| evidence.used.contains(*tool));
    if let Some(project) = tools.project.as_ref().filter(|_| looked) {
        doubts.extend(project.doubts(answer, &|name| evidence.text.contains(&plain(name))));
    }
    doubts
}

/// Functions of the project that `answer` describes without having read them.
pub(crate) fn unread(messages: &[Value], answer: &str, tools: &Toolbox) -> Vec<String> {
    let Some(project) = &tools.project else {
        return Vec::new();
    };
    let evidence = evidence(messages);
    project.unread(answer, &|line| evidence.text.contains(&plain(line)))
}

/// Text without its blocks of code, whose numbers are not claims.
fn without_code(text: &str) -> String {
    let parts = text.split("```").step_by(2);
    parts.collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::code::Sandbox;
    use crate::tools::files::tests::Temporary;
    use serde_json::json;

    fn conversation(request: &str, tool: Option<(&str, &str)>) -> Vec<Value> {
        let mut messages = vec![json!({"role": "user", "content": request})];
        if let Some((name, result)) = tool {
            messages.push(json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": name, "arguments": "{}"}},
            ]}));
            messages.push(json!({"role": "tool", "tool_call_id": "1", "content": result}));
        }
        messages
    }

    fn check(request: &str, tool: Option<(&str, &str)>, answer: &str) -> Vec<String> {
        let tools = Toolbox::new(Sandbox::Here);
        doubts(&conversation(request, tool), answer, &tools)
    }

    #[test]
    fn invented_numbers_are_noticed() {
        let request = "What is 3847 * 2938?";
        let wrong = check(request, None, "3847 × 2938 = 11,302,480.");
        assert_eq!(wrong.len(), 1);
        assert!(wrong[0].ends_with(": 11,302,480"), "{wrong:?}");
        let tool = Some(("run_code", "11302486\n0.17534\n"));
        for answer in [
            "It is **11,302,486**.",
            "About 11,302,000, or 1,13,02,486 in lakhs.",
            "11 302 486, a share of 17.5 %, written in 2026.",
            "17.53 %",
        ] {
            assert_eq!(
                check(request, tool, answer),
                Vec::<String>::new(),
                "{answer}"
            );
        }
        assert_eq!(check(request, tool, "11,302,487").len(), 1);
        // Without data or numbers to compare with, nothing can be said.
        assert!(check("How high is Mount Everest?", None, "8,849 metres").is_empty());
        assert!(check(request, tool, "```js\nlet a = 99999;\n```").is_empty());
    }

    #[test]
    fn what_the_tests_have_confirmed_needs_no_other_support() {
        let call = |id: &str, name: &str, given: Value| {
            let function = json!({"name": name, "arguments": given.to_string()});
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "function": function}]})
        };
        let result =
            |id: &str, text: &str| json!({"role": "tool", "tool_call_id": id, "content": text});
        let edit =
            json!({"path": "a.js", "old": "x", "new": "assert.equal(net(19.99, 8.25), 18.47)"});
        let mut messages = vec![
            json!({"role": "user", "content": "Write a test for 19.99 and 8.25 percent."}),
            call("1", "edit_file", edit),
            result("1", "Changed a.js"),
            call("2", "run_command", json!({"command": "npm test"})),
            result("2", "1 passed"),
        ];
        let tools = Toolbox::new(Sandbox::Here);
        let answer = "The net of 19.99 is 18.47.";
        assert_eq!(doubts(&messages, answer, &tools), Vec::<String>::new());
        messages[4]["failed"] = true.into();
        assert_eq!(doubts(&messages, answer, &tools).len(), 1);
        assert_eq!(doubts(&messages[..3], answer, &tools).len(), 1);
    }

    #[test]
    fn invented_links_quotations_and_tests_are_noticed() {
        let page = Some((
            "read_page",
            "See https://a.org/x/. “The bridge was opened in the spring.”",
        ));
        let answer = "\"The bridge was opened in the spring\" [says A](https://a.org/x).";
        assert!(check("When?", page, answer).is_empty());
        let answer = "\"The bridge was opened by the queen\" (https://b.org/y).";
        let found = check("When?", page, answer);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("https://b.org/y") && found[1].contains("queen"));
        assert_eq!(
            check("Fix it", None, "Done. I tested it with ten cases.").len(),
            1
        );
        let ran = Some(("run_code", "ok"));
        assert!(check("Fix it", ran, "Done. I tested it with ten cases.").is_empty());
    }

    #[test]
    fn examples_in_code_are_run() {
        let answer = |result: u32| {
            format!("```js\nfunction add(a, b) {{ return a + b; }}\nconsole.log(add(2, 3)); // {result}\n```")
        };
        assert!(check("Write add", None, &answer(5)).is_empty());
        let doubts = check("Write add", None, &answer(6));
        assert!(
            doubts[0].contains("gives 5, but its comment says 6"),
            "{doubts:?}"
        );
    }

    #[test]
    fn files_that_were_never_written_are_noticed() {
        let folder = Temporary::new("claims");
        folder.0.write("a.txt", "x").unwrap();
        let tools = Toolbox {
            folder: Some(folder.0.clone()),
            ..Toolbox::new(Sandbox::Here)
        };
        let check = |answer: &str| doubts(&conversation("Write it", None), answer, &tools);
        assert!(check("I saved it as `a.txt`.").is_empty());
        assert!(check("You could put it into `b.txt`.").is_empty());
        assert_eq!(
            check("I have saved it to `b.txt`."),
            ["Files that do not exist: b.txt"]
        );
    }
}
