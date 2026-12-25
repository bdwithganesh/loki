//! Steps that the harness takes for the model: it looks at new files at once, and asks for
//! a program where the model would calculate in its head.

use serde_json::{json, Value};

use crate::check::numbers;
use crate::model::Call;
use crate::prompt::text_of;
use crate::recipes;
use crate::tools::shorten;
use crate::tools::table::Table;
use crate::tools::Toolbox;

/// Calls that show what is in the files of a new request.
pub(crate) fn looks(tools: &Toolbox, request: &Value, longest: usize, id: usize) -> Vec<Call> {
    let mut calls: Vec<(&str, Value)> = Vec::new();
    let call = |(at, (name, arguments)): (usize, (&str, Value))| Call {
        id: format!("{LOOK}{id}_{at}"),
        name: name.to_owned(),
        arguments,
    };
    let names: Vec<&str> = files(request).into_iter().take(6).collect();
    let skill = request["skill"]
        .as_str()
        .and_then(|name| tools.skills.get(name));
    if names.is_empty() && skill.is_some_and(|skill| skill.first == "run_code") {
        let code = recipes::for_request(&text_of(request)).into_iter().next();
        let code = code.filter(|_| tools.has("run_code"));
        calls.extend(code.map(|code| ("run_code", json!({"code": code}))));
    }
    let Some(folder) = tools.folder.as_ref().filter(|_| !names.is_empty()) else {
        return calls.into_iter().enumerate().map(call).collect();
    };
    let mut room = longest * 2 / 3;
    let mut long = false;
    for name in names {
        let ending = name
            .rsplit('.')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        let quoted = Value::from(name);
        let code = match ending.as_str() {
            "csv" | "tsv" if folder.read(name).is_ok() => {
                calls.push(("read_file", json!({"path": name})));
                continue;
            }
            "json" => format!(
                "const data = JSON.parse(read({quoted}));\nprint(Array.isArray(data) ? \
                 data.length + ' entries, the first one:' : Object.keys(data));\n\
                 print(JSON.stringify(Array.isArray(data) ? data[0] : data).slice(0, 800));"
            ),
            _ => {
                match folder.read(name) {
                    Ok(text) if text.len() <= room => {
                        room -= text.len();
                        calls.push(("read_file", json!({"path": name})));
                    }
                    Ok(_) => long = true,
                    // Pictures and the like.
                    Err(_) => {}
                }
                continue;
            }
        };
        calls.push(("run_code", json!({"code": code})));
    }
    if long {
        let mut query = question(&text_of(request));
        query.truncate(
            query
                .char_indices()
                .nth(400)
                .map_or(query.len(), |(at, _)| at),
        );
        calls.push(("search_files", json!({"query": query})));
    }
    calls.into_iter().enumerate().map(call).collect()
}

/// What a long message asks for, without the text that the user has pasted into it. That
/// stands before or after it, and its words say nothing about what is wanted.
pub(crate) fn question(text: &str) -> String {
    const LONG: usize = 1500;
    const MOST: usize = 600;
    if text.len() <= LONG {
        return text.to_owned();
    }
    let parts = |by: &'static str| {
        let parts = text.split(by).map(str::trim);
        parts.filter(|part| !part.is_empty()).collect::<Vec<_>>()
    };
    let mut parts = [parts("\n\n"), parts("\n")]
        .into_iter()
        .find(|parts| parts.len() > 1)
        .unwrap_or_default();
    if let [first, .., last] = parts[..] {
        let asks = |part: &str| part.contains(['?', '？', '؟']) || part.ends_with(':');
        parts = match (asks(first), asks(last)) {
            (true, false) => vec![first],
            (false, true) => vec![last],
            _ => vec![first, last],
        };
    } else {
        parts = vec![text];
    }
    let parts = parts.into_iter().map(|part| shorten(part, MOST));
    parts.collect::<Vec<_>>().join("\n\n")
}

/// How the ids of calls begin that the model has not made.
pub(crate) const LOOK: &str = "look_";

/// Is this more than a person would calculate in the head?
pub(crate) fn is_calculation(request: &Value) -> bool {
    let text = text_of(request);
    let numbers = numbers(&text);
    let large = numbers.iter().any(|(_, number)| *number >= 100.0);
    request["files"].is_array() || text.len() > 160 || numbers.len() >= 2 || large || {
        // Letters are what models are worst at.
        text.contains(['"', '“', '\''])
    }
}

/// A question about everything in the files, which single passages do not answer.
pub(crate) fn is_about_all(request: &Value) -> bool {
    const SIGNS: [&str; 24] = [
        "how many",
        "how often",
        "in total",
        "total",
        "altogether",
        "together",
        "sum of",
        "average",
        "count ",
        "highest",
        "lowest",
        "largest",
        "smallest",
        "most often",
        "list all",
        "every ",
        "kitne",
        "kitni",
        "kul ",
        "कितने",
        "कितनी",
        "कुल",
        "wie viele",
        "insgesamt",
    ];
    let text = question(&text_of(request)).to_lowercase();
    request["files"].is_array() && SIGNS.iter().any(|sign| text.contains(sign))
}

/// Does the request need the date?
pub(crate) fn is_about_today(request: &str) -> bool {
    const SIGNS: [&str; 16] = [
        "today",
        "tomorrow",
        "yesterday",
        "this week",
        "this month",
        "this year",
        "what day",
        "what date",
        "current",
        "now",
        "aaj",
        "kal ",
        "आज",
        "heute",
        "hoy",
        "aujourd",
    ];
    let text = request.to_lowercase();
    SIGNS.iter().any(|sign| text.contains(sign))
}

/// The request for a program.
pub(crate) fn program_note(request: &Value, tools: &Toolbox) -> String {
    let file = files(request).into_iter().next();
    let reading = match file {
        Some(file) if file.ends_with(".csv") => {
            format!(" csv({file:?}) gives the rows as objects.")
        }
        Some(file) => format!(
            " lines({file:?}) gives the lines of the file: find those that matter with a regular \
             expression, and print them as well."
        ),
        None => String::new(),
    };
    let example = example(request, tools).map(|code| format!(" For example: {code}. Adapt it."));
    format!(
        "[Do not do this in your head. Write a JavaScript program that works out the result from \
         the request and shows it with print(...).{reading}{} Reply with the program only, in one \
         ```js block. It will be run, and then you can answer. Only if the request does not give \
         something that is needed, write no program, and say what is missing.]",
        example.unwrap_or_default()
    )
}

fn files(request: &Value) -> Vec<&str> {
    let files = request["files"].as_array().into_iter().flatten();
    files.filter_map(Value::as_str).collect()
}

/// A program of the kind that the request needs, with its columns, dates or words.
pub(crate) fn example(request: &Value, tools: &Toolbox) -> Option<String> {
    let asked = text_of(request);
    match files(request).first() {
        Some(file) if file.ends_with(".csv") => {
            let text = tools.folder.as_ref()?.read(file).ok()?;
            Table::read(&text)?.example(file, &asked)
        }
        Some(_) => None,
        None => recipes::for_request(&asked).into_iter().next(),
    }
}

/// The same for a model that has not begun yet. Without files the program has run already,
/// see [`looks`].
pub(crate) fn hint(request: &Value, tools: &Toolbox) -> Option<String> {
    files(request).first()?;
    let code = example(request, tools).filter(|_| tools.has("run_code"))?;
    Some(format!(
        "[A program for run_code of the kind that may fit: {code}. Check whether it does exactly \
         what is asked, and change it if not. Then answer from what it prints. The user does \
         not see this note: do not speak of it.]"
    ))
}

/// The last block of JavaScript in a reply, and the text before it.
pub(crate) fn program_in(text: &str) -> Option<(String, String)> {
    let starts = ["```js\n", "```javascript\n", "```JavaScript\n", "```JS\n"];
    let found = starts
        .iter()
        .filter_map(|start| Some((text.rfind(start)?, start.len())));
    let (at, length) = found.max()?;
    let body = &text[at + length..];
    let code = body.split("\n```").next().unwrap_or(body);
    let code = code.trim_end_matches('`').trim();
    (!code.is_empty()).then(|| (text[..at].trim().to_owned(), code.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::code::Sandbox;
    use crate::tools::files::tests::Temporary;

    #[test]
    fn pasted_text_is_not_the_question() {
        let long = "The rate is 12.5 % = 1/8. Here are 7 of them today.\n\n".repeat(60);
        let end = format!("{long}What is this about? One sentence.");
        assert_eq!(question(&end), "What is this about? One sentence.");
        assert_eq!(
            question(&format!("Put this into simple words:\n\n{long}")),
            "Put this into simple words:"
        );
        let both = question(&format!("Translate this.\n{}", long.replace("\n\n", "\n")));
        assert!(both.starts_with("Translate this.\n\nThe rate") && both.len() < 200);
        assert_eq!(question("Short\n\nas it is"), "Short\n\nas it is");
        assert!(question(&"word ".repeat(1000)).len() < 700);
    }

    #[test]
    fn new_files_are_looked_at() {
        let folder = Temporary::new("looks");
        folder.0.write("a.csv", "x,y\n1,2\n").unwrap();
        folder.0.write("b.txt", "short").unwrap();
        folder.0.write("c.txt", &"long ".repeat(3000)).unwrap();
        folder.0.write("d.json", "[{\"z\": 1}]").unwrap();
        folder.0.write_bytes("e.png", &[0, 1]).unwrap();
        let tools = Toolbox {
            folder: Some(folder.0.clone()),
            ..Toolbox::new(Sandbox::Here)
        };
        let files = ["a.csv", "b.txt", "c.txt", "d.json", "e.png", "gone.txt"];
        let request = json!({"role": "user", "content": "What is long?", "files": files});
        let calls = looks(&tools, &request, 9000, 1);
        let names: Vec<&str> = calls.iter().map(|call| call.name.as_str()).collect();
        assert_eq!(
            names,
            ["read_file", "read_file", "run_code", "search_files"]
        );
        let results: Vec<String> = calls
            .iter()
            .map(|call| tools.run(&call.name, &call.arguments, 9000).text)
            .collect();
        assert!(results[0].starts_with("1 rows. The columns:\n- x: numbers from 1 to 1\n"));
        assert_eq!(results[1], "short");
        assert_eq!(results[2], "1 entries, the first one:\n{\"z\":1}\n");
        assert!(results[3].contains("c.txt"));
    }

    #[test]
    fn programs_are_found_in_replies() {
        let text = "So:\n```js\nlet a = 1;\nprint(a);\n```\nDone";
        let found = program_in(text).unwrap();
        assert_eq!(
            found,
            ("So:".to_owned(), "let a = 1;\nprint(a);".to_owned())
        );
        assert!(program_in("```js\nprint(1)").is_some());
        assert!(program_in("```python\nprint(1)\n```").is_none());
    }
}
