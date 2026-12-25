//! The knowledge about a project for other programs: a server for the Model Context Protocol
//! on the standard streams, one message per line. Clients of its first revisions begin with
//! `initialize`; those since 2026-07-28 name the revision in every request.

use std::io::{BufRead, Write};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use crate::project::Project;

const MODERN: &str = "2026-07-28";
const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Characters of a result. Clients cut longer ones, or warn about them.
const LONGEST: usize = 14_000;
/// How often changes are looked for while nobody asks.
const PAUSE: Duration = Duration::from_secs(30);

const INSTRUCTIONS: &str = "Knows this project without reading it again: a map of its files and \
definitions that is always up to date, and what was noted and changed in earlier sessions. Begin \
work in a project with project_overview. Before you name or use a function, type or file that you \
have not seen, look it up with find_definition, and never guess. Give an explanation of the code to \
check_names before the user gets it. Keep decisions, commands that work and wishes of the user \
with remember.";

/// Name, description, and its parameters: name, whether it is needed, and description.
type Tool = (
    &'static str,
    &'static str,
    &'static [(&'static str, bool, &'static str)],
);

const TOOLS: [Tool; 6] = [
    (
        "project_overview",
        "What is in this project: its folders, the files that matter most with what they define, \
         how it is built, notes from earlier sessions, and what was changed last. Use it first, \
         instead of listing and reading files. For a file it gives all definitions with their \
         lines.",
        &[("path", false, "Only this folder or file, like src/server")],
    ),
    (
        "find_definition",
        "Where a function, type, constant or file is defined, its source text, and the lines that \
         use it. Finds similar names if there is none like this.",
        &[("name", true, "Like parse_header or Engine::run")],
    ),
    (
        "search_project",
        "The passages of all files that fit some words or a question best, with the function they \
         stand in. Also finds names whose parts fit.",
        &[(
            "query",
            true,
            "Words, or text that occurs exactly like this. Several searches at once, separated \
             by |, find more: acquire slot | wait queue | too many requests. A regular \
             expression such as fn \\w+_slot\\( gives every line that fits it, and their number",
        )],
    ),
    (
        "check_names",
        "Compares what you are about to tell the user with the project, and lists what is wrong: \
         files, functions and types that do not exist or stand in another file, and line numbers \
         after the end of a file.",
        &[("text", true, "Your answer, with names in `backticks`")],
    ),
    (
        "project_memory",
        "Notes, requests and changes of earlier sessions, also those of other programs and people: \
         which files and definitions were added, changed or removed, and what for.",
        &[("query", false, "What it should be about")],
    ),
    (
        "remember",
        "Keep a fact about this project for all later sessions: a decision and its reason, a \
         command that works, a trap, a wish of the user. Nothing that the code says itself, and \
         no secrets.",
        &[("text", true, "One or two sentences that can be understood alone")],
    ),
];

/// The names of all tools.
pub fn tools() -> impl Iterator<Item = &'static str> {
    TOOLS.iter().map(|(name, ..)| *name)
}

/// Answer the requests of `input` until it ends.
pub fn serve(
    project: &Arc<Project>,
    input: impl BufRead + Send + 'static,
    mut output: impl Write,
) -> std::io::Result<()> {
    let (lines, given) = channel();
    std::thread::spawn(move || {
        for line in input.lines() {
            if line.is_err() || lines.send(line).is_err() {
                return;
            }
        }
    });
    loop {
        match given.recv_timeout(PAUSE) {
            Ok(line) => {
                if let Some(answer) = answer(project, &line?) {
                    writeln!(output, "{answer}")?;
                    output.flush()?;
                }
            }
            // What others change meanwhile is seen, with the right time.
            Err(RecvTimeoutError::Timeout) => project.look_again(),
            Err(RecvTimeoutError::Disconnected) => {
                project.refresh("");
                return Ok(());
            }
        }
    }
}

/// The answer to one message, if it wants one.
fn answer(project: &Project, line: &str) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    let Ok(message) = serde_json::from_str::<Value>(line) else {
        return Some(json!({
            "jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "no JSON"},
        }));
    };
    // Notifications have no id.
    let id = message.get("id").filter(|id| !id.is_null())?.clone();
    let Some(method) = message["method"].as_str() else {
        return Some(json!({
            "jsonrpc": "2.0", "id": id, "error": {"code": -32600, "message": "no method"},
        }));
    };
    let params = &message["params"];
    let revision = &params["_meta"]["io.modelcontextprotocol/protocolVersion"];
    let result = match revision.as_str() {
        Some(asked) if asked != MODERN && !LEGACY.contains(&asked) => Err(json!({
            "code": -32022,
            "message": "Unsupported protocol version",
            "data": {"supported": versions(), "requested": asked},
        })),
        _ => result(project, method, params),
    };
    Some(match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
    })
}

fn versions() -> Vec<&'static str> {
    std::iter::once(MODERN).chain(LEGACY).collect()
}

fn result(project: &Project, method: &str, params: &Value) -> Result<Value, Value> {
    let about = json!({"name": "loki", "title": "Loki", "version": env!("CARGO_PKG_VERSION")});
    match method {
        "initialize" => {
            let asked = params["protocolVersion"].as_str().unwrap_or_default();
            let version = LEGACY.iter().find(|version| **version == asked);
            Ok(json!({
                "protocolVersion": version.unwrap_or(&LEGACY[0]),
                "capabilities": {"tools": {}},
                "serverInfo": about,
                "instructions": INSTRUCTIONS,
            }))
        }
        "server/discover" => Ok(json!({
            "resultType": "complete",
            "supportedVersions": versions(),
            "capabilities": {"tools": {}},
            "_meta": {"io.modelcontextprotocol/serverInfo": about},
            "instructions": INSTRUCTIONS,
            "ttlMs": 3_600_000,
            "cacheScope": "public",
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({
            "resultType": "complete",
            "tools": TOOLS.iter().map(tool).collect::<Vec<_>>(),
            "ttlMs": 3_600_000,
            "cacheScope": "public",
        })),
        "tools/call" => call(project, params),
        _ => Err(json!({"code": -32601, "message": format!("There is no method {method}")})),
    }
}

fn tool((name, about, parameters): &Tool) -> Value {
    let properties = parameters.iter().map(|(name, _, about)| {
        let property = json!({"type": "string", "description": about});
        ((*name).to_owned(), property)
    });
    let needed = parameters.iter().filter(|(_, needed, _)| *needed);
    let needed: Vec<&str> = needed.map(|(name, ..)| *name).collect();
    json!({
        "name": name,
        "description": about,
        "inputSchema": {
            "type": "object",
            "properties": properties.collect::<serde_json::Map<_, _>>(),
            "required": needed,
        },
        "annotations": {
            "readOnlyHint": *name != "remember",
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": false,
        },
    })
}

fn call(project: &Project, params: &Value) -> Result<Value, Value> {
    let name = params["name"].as_str().unwrap_or_default();
    let Some((_, _, parameters)) = TOOLS.iter().find(|(tool, ..)| *tool == name) else {
        let message = format!("There is no tool '{name}'");
        return Err(json!({"code": -32602, "message": message}));
    };
    let argument = parameters[0].0;
    let given = params["arguments"][argument]
        .as_str()
        .unwrap_or_default()
        .trim();
    let done = |text: String, ok: bool| {
        Ok(json!({
            "resultType": "complete",
            "content": [{"type": "text", "text": text}],
            "isError": !ok,
        }))
    };
    if parameters[0].1 && given.is_empty() {
        return done(format!("{name} needs '{argument}'."), false);
    }
    if !project.is_one() {
        let text = "This folder holds no project: start the program in the folder of one.";
        return done(text.to_owned(), false);
    }
    let text = match name {
        "project_overview" if given.is_empty() => project.briefing("", LONGEST),
        "project_overview" => project.overview(given, LONGEST),
        "find_definition" => project.find(given, LONGEST),
        "search_project" => project.search(given, LONGEST),
        "project_memory" => project.memory(given, LONGEST),
        "check_names" => project.checked(given),
        _ => match project.remember(given) {
            Ok(true) => "Kept for later sessions.".to_owned(),
            Ok(false) => "This is known already.".to_owned(),
            Err(error) => return done(format!("It could not be kept: {error}"), false),
        },
    };
    done(text, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::tests::Temporary;

    #[test]
    fn old_and_new_clients_are_served() {
        let folder = Temporary::new("mcp");
        let data = Temporary::new("mcp-data");
        folder
            .0
            .write("src/a.rs", "pub fn grow_tree() {\n    1\n}\n")
            .unwrap();
        let project = Project::of(folder.0.root(), Some(data.0.root()));
        let ask = |message: Value| answer(&project, &message.to_string());
        let begin = ask(json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
        }));
        let begin = begin.unwrap();
        assert_eq!(begin["result"]["protocolVersion"], "2025-06-18");
        assert!(begin["result"]["capabilities"]["tools"].is_object());
        assert!(ask(json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).is_none());

        let modern = |revision: &str, method: &str| {
            let meta = json!({"io.modelcontextprotocol/protocolVersion": revision});
            ask(json!({
                "jsonrpc": "2.0", "id": "a", "method": method, "params": {"_meta": meta},
            }))
            .unwrap()
        };
        let discovered = modern(MODERN, "server/discover");
        assert_eq!(discovered["result"]["supportedVersions"][0], MODERN);
        let unknown = modern("1900-01-01", "tools/list");
        assert_eq!(unknown["error"]["code"], -32022);
        let tools = modern(MODERN, "tools/list");
        assert_eq!(
            tools["result"]["tools"].as_array().unwrap().len(),
            TOOLS.len()
        );
        assert_eq!(modern(MODERN, "prompts/list")["error"]["code"], -32601);
        assert_eq!(answer(&project, "{").unwrap()["error"]["code"], -32700);

        let call = |name: &str, arguments: Value| {
            let params = json!({"name": name, "arguments": arguments});
            let done = ask(json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": params,
            }));
            let done = done.unwrap()["result"].clone();
            let text = done["content"][0]["text"].as_str().unwrap().to_owned();
            (done["isError"] == false, text)
        };
        assert!(call("project_overview", json!({})).1.contains("grow_tree"));
        let found = call("find_definition", json!({"name": "grow_tree"}));
        assert!(found.0 && found.1.contains("src/a.rs:1-3"), "{}", found.1);
        assert!(!call("find_definition", json!({})).0);
        let right = "`grow_tree` in `src/a.rs:1` does it.";
        assert!(call("check_names", json!({"text": right}))
            .1
            .starts_with("Nothing"));
        let wrong = call(
            "check_names",
            json!({"text": "`cut_tree` in `src/b.rs` does it."}),
        );
        assert!(
            wrong.1.contains("cut_tree") && wrong.1.contains("src/b.rs"),
            "{}",
            wrong.1
        );
        assert!(call("remember", json!({"text": "Trees grow in spring."})).0);
        assert!(call("project_memory", json!({})).1.contains("in spring"));
    }

    #[test]
    fn it_ends_with_its_input() {
        let folder = Temporary::new("mcp-end");
        let project = Project::of(folder.0.root(), None);
        let input = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n\n";
        let mut output = Vec::new();
        serve(&project, &input[..], &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert_eq!(text, "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n");
    }
}
