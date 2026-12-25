//! A conversation that does not fit into the context any more goes on with a summary of its
//! older part: facts that are taken from the messages themselves, and what the model wrote
//! down about them. Nothing is changed for a long time after that, so the model does not
//! have to read it all again with every step.
//!
//! The conversation itself keeps all messages. A summary is one more message, whose `covers`
//! says for how many of the first ones it stands.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::prompt::text_of;
use crate::run::{calls_of, is_request};
use crate::tools::shorten;

/// Characters of all but the last request.
const REQUEST: usize = 500;
const LAST_REQUEST: usize = 6000;

/// What the model is asked for its notes.
pub(crate) const ASK: &str = "[This conversation is too long to go on. All of it above will be \
replaced by the notes that you write now, so write down what you need to go on without reading \
anything again:\n\
- what the user wants, with every condition they gave\n\
- what was found out and decided, with exact names, paths, line numbers, values and error \
messages\n\
- what is done, and what is still to do, in order\n\
Write only what is said above, no guesses. Do not call a tool and do not answer the user now. \
At most 400 words.]";

/// Messages at the beginning that a summary stands for.
pub(crate) fn covered(messages: &[Value]) -> usize {
    let summary = messages
        .iter()
        .rposition(|message| message["covers"].is_u64());
    summary.map_or(0, |at| {
        let covers = messages[at]["covers"].as_u64().unwrap_or(0) as usize;
        covers.min(at)
    })
}

/// The conversation as the model gets it: the last summary, and what it does not cover.
pub(crate) fn fold(messages: &[Value]) -> Vec<Value> {
    let is_summary = |message: &&Value| message["covers"].is_u64();
    let Some(summary) = messages.iter().rfind(is_summary) else {
        return messages.to_vec();
    };
    let from = covered(messages);
    let rest = messages[from..]
        .iter()
        .filter(|message| !is_summary(message));
    let mut rest: Vec<Value> = rest.cloned().collect();
    let text = text_of(summary);
    let mut told = messages[..from].iter().rev();
    let today = told.find_map(|message| message.get("today"));
    if let Some(first) = rest.first_mut().filter(|first| is_request(first)) {
        if let (Some(today), None) = (today, first.get("today")) {
            first["today"] = today.clone();
        }
        // Templates want the roles to take turns.
        match &mut first["content"] {
            Value::String(content) => content.insert_str(0, &format!("{text}\n\n")),
            Value::Array(parts) => parts.insert(0, json!({"type": "text", "text": text})),
            _ => {}
        }
        return rest;
    }
    let mut head = json!({"role": "user", "content": text});
    if let Some(today) = today {
        head["today"] = today.clone();
    }
    // The work on the last request goes on, so its instructions are still needed.
    if let Some(request) = messages[..from].iter().rfind(|message| is_request(message)) {
        if !rest.iter().any(is_request) {
            if let Some(skill) = request.get("skill") {
                head["skill"] = skill.clone();
            }
        }
    }
    rest.insert(0, head);
    rest
}

/// Where the part begins that stays as it is, if anything comes before it: the last calls
/// with their results, or as much as `most` characters hold.
pub(crate) fn cut(messages: &[Value], most: usize) -> Option<usize> {
    let from = covered(messages);
    let begins = |message: &Value| is_request(message) || message.get("tool_calls").is_some();
    let mut best = None;
    let mut size = 0;
    for at in (from + 1..messages.len()).rev() {
        size += messages[at].to_string().len();
        if best.is_some() && size > most {
            break;
        }
        if begins(&messages[at]) {
            best = Some(at);
        }
    }
    best.filter(|&at| at >= from + 2)
}

/// What the first messages say for sure: requests, answers, files and commands. It has about
/// `most` characters.
pub(crate) fn facts(messages: &[Value], most: usize) -> String {
    let results: BTreeMap<&str, &Value> = messages
        .iter()
        .filter_map(|message| Some((message["tool_call_id"].as_str()?, message)))
        .collect();
    let mut requests: Vec<String> = Vec::new();
    // Paths with how often, in the order of the last time.
    let (mut read, mut changed) = (Vec::<(String, usize)>::new(), Vec::<(String, usize)>::new());
    let mut commands: Vec<String> = Vec::new();
    let mut answer = None;
    let note = |list: &mut Vec<(String, usize)>, path: &str| {
        let known = list.iter().position(|(known, _)| known == path);
        let times = known.map_or(0, |at| list.remove(at).1);
        list.push((path.to_owned(), times + 1));
    };
    for message in messages {
        if is_request(message) {
            if let (Some(answer), Some(last)) = (answer.take(), requests.last_mut()) {
                last.push_str(&format!("\n   Your answer began: {answer}"));
            }
            requests.push(text_of(message));
        } else if message["role"] == "assistant" && message.get("tool_calls").is_none() {
            let text = text_of(message);
            answer = (!text.trim().is_empty()).then(|| one_line(&text, 200));
        }
        for call in calls_of(message) {
            let result = results.get(call.id.as_str());
            let failed = result.is_none_or(|result| result.get("failed").is_some());
            let argument = |name: &str| call.arguments[name].as_str().unwrap_or_default();
            match call.name.as_str() {
                "read_file" if !failed => note(&mut read, argument("path")),
                "write_file" | "edit_file" if !failed => note(&mut changed, argument("path")),
                "run_command" => {
                    let text = result.map(|result| text_of(result)).unwrap_or_default();
                    let last = text.trim().lines().last().unwrap_or_default();
                    let state = if failed { "failed" } else { "worked" };
                    let command = one_line(argument("command"), 120);
                    let line = format!("`{command}` {state}: {}", one_line(last, 120));
                    commands.retain(|known| !known.starts_with(&format!("`{command}`")));
                    commands.push(line);
                }
                _ => {}
            }
        }
    }
    let mut text = String::new();
    let count = requests.len();
    for (at, request) in requests.iter().enumerate() {
        let last = at + 1 == count;
        // Old ones go first if there are very many.
        if !last && count - at > 12 {
            continue;
        }
        let limit = if last {
            LAST_REQUEST.min(most)
        } else {
            REQUEST
        };
        let title = if last {
            "The last request"
        } else {
            "An earlier request"
        };
        text.push_str(&format!("{title}: {}\n", shorten(request, limit)));
    }
    let mut list = |title: &str, items: Vec<String>, limit: usize| {
        if items.is_empty() {
            return;
        }
        let mut line = String::new();
        // The latest are the most important.
        for item in items.iter().rev() {
            if line.len() + item.len() > limit {
                line.push_str(", …");
                break;
            }
            if !line.is_empty() {
                line.push_str(", ");
            }
            line.push_str(item);
        }
        text.push_str(&format!("{title}: {line}\n"));
    };
    let times = |(path, times): (String, usize)| match times {
        1 => path,
        _ => format!("{path} ({times} times)"),
    };
    read.retain(|(path, _)| !changed.iter().any(|(other, _)| other == path));
    let limit = most / 4;
    list(
        "Files you changed",
        changed.into_iter().map(times).collect(),
        limit,
    );
    list(
        "Files you read",
        read.into_iter().map(|(path, _)| path).collect(),
        limit,
    );
    list("Commands you ran", commands, limit);
    text
}

fn one_line(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let short: String = line.chars().take(most).collect();
    if short.len() < line.len() {
        format!("{short}…")
    } else {
        line
    }
}

/// The message that stands for the first `covers` messages.
pub(crate) fn summary(covers: usize, facts: &str, notes: &str) -> Value {
    let mut text = format!(
        "[Everything before this was replaced by a summary, because it was too long. Go on from \
         here; read a file again only if you need its text.]\n{}",
        facts.trim_end()
    );
    if !notes.trim().is_empty() {
        text.push_str(&format!("\n\nYour notes:\n{}", notes.trim()));
    }
    json!({"role": "user", "content": text, "note": true, "covers": covers})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str, name: &str, arguments: Value) -> Value {
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": id, "type": "function",
            "function": {"name": name, "arguments": arguments.to_string()},
        }]})
    }

    fn result(id: &str, text: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id, "content": text})
    }

    fn conversation() -> Vec<Value> {
        vec![
            json!({"role": "user", "content": "What is a tree?"}),
            json!({"role": "assistant", "content": "A plant."}),
            json!({"role": "user", "content": "Make it grow.", "skill": "coding"}),
            call("1", "read_file", json!({"path": "a.rs"})),
            result("1", &"x".repeat(500)),
            call("2", "edit_file", json!({"path": "a.rs"})),
            result("2", "Changed"),
            call("3", "run_command", json!({"command": "cargo test"})),
            result("3", "ok\ntest result: 3 passed"),
        ]
    }

    #[test]
    fn a_summary_stands_for_what_it_covers() {
        let mut messages = conversation();
        assert_eq!(fold(&messages), messages);
        assert_eq!(cut(&messages, 10), Some(7));
        assert_eq!(cut(&messages, 600), Some(5));
        let facts = facts(&messages[..7], 4000);
        assert!(
            facts.contains("An earlier request: What is a tree?\n   Your answer began: A plant.")
        );
        assert!(facts.contains("The last request: Make it grow."), "{facts}");
        assert!(facts.contains("Files you changed: a.rs"), "{facts}");
        assert!(!facts.contains("Files you read"), "{facts}");

        messages.push(summary(7, &facts, "Go on."));
        messages.push(json!({"role": "assistant", "content": "It grows."}));
        let folded = fold(&messages);
        let roles: Vec<_> = folded.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(folded[0]["skill"], "coding");
        assert!(text_of(&folded[0]).ends_with("Your notes:\nGo on."));
        assert_eq!(covered(&messages), 7);
        // The next request and the next summary.
        messages.push(json!({"role": "user", "content": "And now?"}));
        messages.push(call("4", "list_files", json!({})));
        messages.push(result("4", "a.rs"));
        assert_eq!(cut(&messages, 10), Some(12));
        messages.push(summary(11, "facts", ""));
        let folded = fold(&messages);
        assert_eq!(folded.len(), 3);
        assert!(text_of(&folded[0]).ends_with("facts\n\nAnd now?"));
    }
}
