//! `loki launch`: programs that work on code, with the model of this computer. What they need
//! to know is passed to them for this one time, and their own settings stay as they are.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;
use loki::agent::Project;
use loki::serve::work::Named;
use loki::serve::{Server, ServerConfig};
use serde_json::{json, Value};

/// Where `loki serve` listens unless it is told otherwise.
const USUAL: &str = "http://127.0.0.1:8080";
/// The model has this name for every program, whichever it is.
const NAME: &str = "loki";
/// With less, instructions and files leave no room to work.
const LEAST_CONTEXT: usize = 32_768;
/// Programs want a key even if the server does not.
const NO_KEY: &str = "loki";

#[derive(Args, Debug)]
#[command(after_help = AFTER_HELP)]
pub struct LaunchArgs {
    /// The model, as for `loki serve`. Default: the one that was used last. Without effect on a
    /// server that runs already.
    #[arg(long, short, value_name = "MODEL")]
    pub model: Option<String>,
    /// Address of a server that runs already. Default: the one on port 8080 of this computer;
    /// if there is none, it is started and ends with the program.
    #[arg(long, value_name = "URL", env = "LOKI_URL")]
    pub url: Option<String>,
    /// The key of that server, if it has one.
    #[arg(long, value_name = "KEY", env = "LOKI_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Tokens that the program may use for a conversation. Default: all that the server has.
    #[arg(long, value_name = "TOKENS")]
    pub context: Option<usize>,
    /// Leave out the tools with which the program can use what Loki knows about the project.
    #[arg(long)]
    pub no_project: bool,
    /// Show what would be set instead of starting the program.
    #[arg(long)]
    pub print: bool,
    /// The program and what it shall get: `claude`, `codex exec "fix the tests"`.
    #[arg(
        value_name = "PROGRAM",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    pub command: Vec<String>,
}

const AFTER_HELP: &str = "\
Programs: claude (Claude Code), codex, gemini (Gemini CLI), opencode, qwen (Qwen Code), copilot
(GitHub Copilot CLI), crush, cline, kilo (Kilo Code), pi, aider, goose, openhands. Any other one gets
the address in the variables that most of them read, such as OPENAI_BASE_URL. Without a program, the
settings for others are shown.

  loki launch claude
  loki launch -m unsloth/Qwen3-8B-GGUF codex exec \"fix the failing test\"";

/// A server, as programs have to know it.
struct Place {
    /// Without a slash at the end.
    url: String,
    key: Option<String>,
    context: usize,
    vision: bool,
    /// The command that gives a program the tools for the project it works on.
    tools: Option<Vec<String>>,
}

impl Place {
    fn key(&self) -> &str {
        self.key.as_deref().unwrap_or(NO_KEY)
    }

    /// Tokens for one answer: a context has to hold the question as well.
    fn answer(&self) -> usize {
        (self.context / 4).clamp(1, 32_000)
    }
}

/// What a program gets.
#[derive(Default, Debug, PartialEq)]
struct Setup {
    vars: Vec<(&'static str, String)>,
    /// Variables that would lead the program to another place.
    without: Vec<&'static str>,
    /// Arguments before those of the user.
    args: Vec<String>,
    /// Arguments that only some commands of the program know: those commands, of which the first
    /// is the usual one, and the arguments.
    of_commands: (Vec<&'static str>, Vec<String>),
    /// Files that it reads, in the folder of Loki: their names and texts.
    files: Vec<(Told, &'static str, String)>,
}

/// How a program learns where its file is.
#[derive(Debug, PartialEq)]
enum Told {
    Var(&'static str),
    /// The end of this argument.
    Arg(&'static str),
    /// The argument after this one.
    Next(&'static str),
    /// Its folder is in this variable.
    Folder(&'static str),
    /// The same, for a folder that stays: the program keeps its conversations there, and what
    /// it has written into this file is kept.
    Home(&'static str),
}

/// Put what `new` says into `old`.
fn merge(old: &mut Value, new: Value) {
    match (old, new) {
        (Value::Object(old), Value::Object(new)) => {
            for (name, value) in new {
                merge(old.entry(name).or_insert(Value::Null), value);
            }
        }
        (old, new) => *old = new,
    }
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_default()
}

/// A word for a shell, whatever is in it.
fn quoted(word: &str) -> String {
    format!("'{}'", word.replace('\'', r"'\''"))
}

const FOR_ANTHROPIC: [&str; 5] = [
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "ANTHROPIC_CUSTOM_HEADERS",
];

/// The settings for `program`, whose version is only asked for where it matters.
fn setup(program: &str, place: &Place, version: impl FnOnce() -> Option<u32>) -> Setup {
    let api = format!("{}/v1", place.url);
    let key = place.key().to_owned();
    let words = |words: &[&str]| words.iter().map(|word| (*word).to_owned()).collect();
    match program {
        "claude" => {
            let mut vars = vec![
                ("ANTHROPIC_BASE_URL", place.url.clone()),
                ("ANTHROPIC_AUTH_TOKEN", key),
            ];
            for name in [
                "ANTHROPIC_MODEL",
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "CLAUDE_CODE_SUBAGENT_MODEL",
            ] {
                vars.push((name, NAME.to_owned()));
            }
            vars.extend([
                ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", place.context.to_string()),
                ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", place.answer().to_string()),
                ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".to_owned()),
                ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_owned()),
                // A long prompt may take a computer some minutes to read.
                ("API_TIMEOUT_MS", "3600000".to_owned()),
            ]);
            let mut setup = Setup {
                vars,
                without: FOR_ANTHROPIC.to_vec(),
                ..Setup::default()
            };
            if let Some([program, args @ ..]) = place.tools.as_deref() {
                let server = json!({"type": "stdio", "command": program, "args": args});
                let servers = json!({"mcpServers": {NAME: server}});
                setup.files = vec![(Told::Arg("--mcp-config="), "claude.json", pretty(&servers))];
                // They only read, and write to the memory of Loki.
                setup.args.push(format!("--allowedTools=mcp__{NAME}"));
            }
            setup
        }
        "codex" => {
            // Values are TOML. Its strings in single quotes come through every shell.
            let mut provider = format!(
                "{{name='Loki',base_url='{api}',wire_api='responses',stream_idle_timeout_ms=3600000"
            );
            if place.key.is_some() {
                provider.push_str(",env_key='LOKI_API_KEY'");
            }
            provider.push('}');
            let mut settings = vec![
                format!("model_providers.{NAME}={provider}"),
                format!("model_provider='{NAME}'"),
                format!("model='{NAME}'"),
                format!("model_context_window={}", place.context),
                "web_search='disabled'".to_owned(),
            ];
            // Strings in single quotes cannot have one inside.
            let tools = place.tools.as_deref();
            let tools = tools.filter(|words| !words.iter().any(|word| word.contains('\'')));
            if let Some([program, args @ ..]) = tools {
                let args: Vec<String> = args.iter().map(|arg| format!("'{arg}'")).collect();
                settings.push(format!(
                    "mcp_servers.{NAME}={{command='{program}',args=[{}]}}",
                    args.join(",")
                ));
            }
            let args = settings.into_iter().flat_map(|set| ["-c".to_owned(), set]);
            Setup {
                vars: vec![("LOKI_API_KEY", key)],
                args: args.collect(),
                ..Setup::default()
            }
        }
        "opencode" | "kilo" | "kilocode" => {
            let limit = json!({"context": place.context, "output": place.answer()});
            let model = format!("{NAME}/{NAME}");
            // Its second version has other names for the same. Kilo Code comes from the first.
            let new = program == "opencode" && version().is_none_or(|version| version >= 2);
            let provider = if new {
                let input = if place.vision {
                    json!(["text", "image"])
                } else {
                    json!(["text"])
                };
                json!({"providers": {NAME: {
                    "name": "Loki",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": api, "apiKey": key},
                    "models": {NAME: {
                        "name": "Loki",
                        "capabilities": {"tools": true, "input": input, "output": ["text"]},
                        "limit": limit,
                    }},
                }}})
            } else {
                json!({"provider": {NAME: {
                    "name": "Loki",
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": api, "apiKey": key},
                    "models": {NAME: {
                        "name": "Loki",
                        "attachment": place.vision,
                        "limit": limit,
                    }},
                }}})
            };
            let mut config = json!({
                "$schema": "https://opencode.ai/config.json",
                "model": model,
                "small_model": model,
            });
            if let (Some(config), Value::Object(provider)) = (config.as_object_mut(), provider) {
                config.extend(provider);
            }
            if let Some(command) = &place.tools {
                let servers = json!({NAME: {"type": "local", "command": command}});
                config["mcp"] = if new {
                    json!({"servers": servers})
                } else {
                    servers
                };
            }
            let var = match program {
                "opencode" => "OPENCODE_CONFIG_CONTENT",
                _ => "KILO_CONFIG_CONTENT",
            };
            Setup {
                vars: vec![(var, config.to_string())],
                // The server that it has in the background knows nothing of these settings.
                args: words(if new { &["--standalone"] } else { &[] }),
                ..Setup::default()
            }
        }
        "qwen" => {
            // The settings with the lowest rank: what the user has set for all models stays.
            let mut settings = json!({"model": {"generationConfig": {
                "contextWindowSize": place.context,
                "modalities": if place.vision { json!({"image": true}) } else { json!({}) },
            }}});
            if let Some([program, args @ ..]) = place.tools.as_deref() {
                // They only read, and write to the memory of Loki.
                let server = json!({"command": program, "args": args, "trust": true});
                settings["mcpServers"] = json!({NAME: server});
            }
            Setup {
                vars: vec![
                    ("OPENAI_BASE_URL", api),
                    ("OPENAI_API_KEY", key),
                    ("OPENAI_MODEL", NAME.to_owned()),
                    // A long prompt may take a computer some minutes to read.
                    ("QWEN_CODE_API_TIMEOUT_MS", "3600000".to_owned()),
                    ("QWEN_STREAM_IDLE_TIMEOUT_MS", "3600000".to_owned()),
                    ("QWEN_STREAM_MAX_LIFETIME_MS", "0".to_owned()),
                ],
                args: words(&["--auth-type", "openai", "--model", NAME]),
                files: vec![(
                    Told::Var("QWEN_CODE_SYSTEM_DEFAULTS_PATH"),
                    "qwen.json",
                    pretty(&settings),
                )],
                ..Setup::default()
            }
        }
        "gemini" => {
            // It takes every model for one with a context of 1,048,576 tokens, and makes a summary
            // when so large a part of it is used.
            let summary = place.context as f64 * 0.6 / f64::from(1 << 20);
            // With the settings of the user it might go to Google, so it has its own.
            let mut settings = json!({
                "security": {"auth": {"selectedType": "gemini-api-key"}},
                "model": {"name": NAME, "compressionThreshold": summary.min(0.6)},
                // What suits Gemini is too much chance for the models that run here.
                "modelConfigs": {"customOverrides": [{
                    "match": {"model": NAME},
                    "modelConfig": {"generateContentConfig": {
                        "temperature": 0.7, "topP": 0.95, "topK": 40,
                    }},
                }]},
                "privacy": {"usageStatisticsEnabled": false},
            });
            if let Some([program, args @ ..]) = place.tools.as_deref() {
                let server = json!({"command": program, "args": args, "trust": true});
                settings["mcpServers"] = json!({NAME: server});
            }
            Setup {
                vars: vec![
                    ("GOOGLE_GEMINI_BASE_URL", place.url.clone()),
                    ("GEMINI_API_KEY", key),
                    ("GEMINI_MODEL", NAME.to_owned()),
                ],
                without: vec![
                    "GOOGLE_API_KEY",
                    "GOOGLE_GENAI_API_VERSION",
                    "GOOGLE_GENAI_USE_GCA",
                    "GOOGLE_GENAI_USE_VERTEXAI",
                ],
                files: vec![
                    (
                        Told::Home("GEMINI_CLI_HOME"),
                        ".gemini/settings.json",
                        pretty(&settings),
                    ),
                    // This search is made by servers of Google.
                    (
                        Told::Home("GEMINI_CLI_HOME"),
                        ".gemini/policies/loki.toml",
                        "[[rule]]\ntoolName = \"google_web_search\"\ndecision = \"deny\"\npriority = 900\n"
                            .to_owned(),
                    ),
                ],
                ..Setup::default()
            }
        }
        "cline" => {
            let provider = "openai-compatible";
            let mut can = vec!["tools", "streaming"];
            can.extend(place.vision.then_some("vision"));
            let settings = json!({
                "version": 1,
                "lastUsedProvider": provider,
                "modes": {},
                "providers": {provider: {
                    "settings": {
                        "provider": provider,
                        "apiKey": key,
                        "model": NAME,
                        "baseUrl": api,
                        "contextWindow": place.context,
                        "maxTokens": place.answer(),
                        "timeout": 3_600_000,
                        "capabilities": can,
                    },
                    "updatedAt": "2026-01-01T00:00:00.000Z",
                    "tokenSource": "manual",
                }},
            });
            let mut files = vec![(
                Told::Var("CLINE_PROVIDER_SETTINGS_PATH"),
                "cline.json",
                pretty(&settings),
            )];
            if let Some([program, args @ ..]) = place.tools.as_deref() {
                let server = json!({"type": "stdio", "command": program, "args": args});
                let servers = json!({"mcpServers": {NAME: {"transport": server}}});
                files.push((
                    Told::Var("CLINE_MCP_SETTINGS_PATH"),
                    CLINE_TOOLS,
                    pretty(&servers),
                ));
            }
            Setup {
                files,
                ..Setup::default()
            }
        }
        "crush" => {
            // Its settings are a script, so those of the user can be read first.
            let mut lines = vec![
                "mine=\"${XDG_CONFIG_HOME:-$HOME/.config}/crush/crushrc\"".to_owned(),
                "if [ -f \"$mine\" ]; then source \"$mine\"; fi".to_owned(),
                format!(
                    "provider add {NAME} --name Loki --type openai-compat --base-url {} --api-key \"$LOKI_API_KEY\"",
 quoted(&api),
                ),
                format!(
                    "model add {NAME}/{NAME} --name Loki --context-window {} \
                     --default-max-tokens {} --supports-images {}",
                    place.context,
                    place.answer(),
                    place.vision
                ),
                format!("model large {NAME}/{NAME}"),
                format!("model small {NAME}/{NAME}"),
            ];
            if let Some([program, args @ ..]) = place.tools.as_deref() {
                let args: Vec<String> = args
                    .iter()
                    .map(|arg| format!(" --args {}", quoted(arg)))
                    .collect();
                lines.push(format!(
                    "mcp add {NAME} --command {}{}",
                    quoted(program),
                    args.concat()
                ));
                let names: Vec<String> = loki::agent::mcp::tools()
                    .map(|tool| format!("mcp_{NAME}_{tool}"))
                    .collect();
                lines.push(format!("permissions allow {}", names.join(" ")));
            }
            Setup {
                vars: vec![("LOKI_API_KEY", key)],
                files: vec![(
                    Told::Folder("CRUSH_GLOBAL_CONFIG"),
                    "crushrc",
                    lines.join("\n") + "\n",
                )],
                ..Setup::default()
            }
        }
        "pi" => {
            let provider = json!({
                "name": "Loki",
                "baseUrl": api,
                // The name of a variable, so that the key is in no file.
                "apiKey": "LOKI_API_KEY",
                "api": "openai-completions",
                "models": [{
                    "id": NAME,
                    "name": "Loki",
                    "reasoning": false,
                    "input": if place.vision { json!(["text", "image"]) } else { json!(["text"]) },
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": place.context,
                    "maxTokens": place.answer(),
                }],
            });
            let mut args = words(&["--model", "loki/loki"]);
            let mut vars = vec![("LOKI_API_KEY", key)];
            if let Some([program, rest @ ..]) = place.tools.as_deref() {
                // It has no tools of others, but a shell.
                let loki = quoted(&program.replace('\\', "/"));
                args.push("--append-system-prompt".to_owned());
                args.push(format!(
                    "This project is known already. In the shell, `{loki} project map` shows its \
                     files and definitions, `{loki} project find NAME` a definition and its uses, \
                     `{loki} project search WORDS` the passages that fit best, and `{loki} project \
                     memory` what was asked, changed and noted before. Keep a decision or a command \
                     that works with `{loki} project remember TEXT`. Use these before you read \
                     files, and never guess a name."
                ));
                if let [_, _, data] = rest {
                    vars.push(("LOKI_DATA_DIR", data.clone()));
                }
            }
            Setup {
                vars,
                args,
                files: vec![(
                    Told::Next("--extension"),
                    "pi.js",
                    format!(
                        "export default function (pi) {{\n  pi.registerProvider(\"{NAME}\", {});\n}}\n",
                        pretty(&provider)
                    ),
                )],
                ..Setup::default()
            }
        }
        "copilot" => {
            let mut provider = json!({"name": NAME, "type": "openai", "baseUrl": api});
            if place.key.is_some() {
                provider["apiKey"] = json!(key);
            }
            let model = json!({
                "id": NAME,
                "provider": NAME,
                "maxPromptTokens": place.context - place.answer(),
                "maxOutputTokens": place.answer(),
            });
            let mut args = vec!["--model".to_owned(), format!("{NAME}/{NAME}")];
            let mut files = vec![(
                Told::Var("COPILOT_PROVIDERS_CONFIG"),
                "copilot.json",
                pretty(&json!({"providers": [provider], "models": [model]})),
            )];
            if let Some([program, rest @ ..]) = place.tools.as_deref() {
                let server =
                    json!({"type": "local", "command": program, "args": rest, "tools": ["*"]});
                let servers = json!({"mcpServers": {NAME: server}});
                files.push((
                    Told::Arg("--additional-mcp-config=@"),
                    "copilot-tools.json",
                    pretty(&servers),
                ));
                args.push(format!("--allow-tool={NAME}"));
            }
            Setup {
                // Nothing has to leave this computer, and no account is needed.
                vars: vec![("COPILOT_OFFLINE", "true".to_owned())],
                files,
                args,
                ..Setup::default()
            }
        }
        "aider" => Setup {
            vars: vec![
                ("OPENAI_API_BASE", api),
                ("OPENAI_API_KEY", key),
                // A long prompt may take a computer some minutes to read.
                ("AIDER_TIMEOUT", "3600".to_owned()),
            ],
            args: vec![
                "--model".to_owned(),
                format!("openai/{NAME}"),
                "--no-show-model-warnings".to_owned(),
            ],
            files: vec![(
                Told::Next("--model-metadata-file"),
                "aider.json",
                pretty(&json!({format!("openai/{NAME}"): {
                    "max_tokens": place.answer(),
                    "max_input_tokens": place.context,
                    "max_output_tokens": place.answer(),
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "supports_vision": place.vision,
                }})),
            )],
            ..Setup::default()
        },
        "goose" => {
            let mut of_commands = (vec!["session", "run"], Vec::new());
            if let Some(words) = &place.tools {
                // It takes a backslash for the beginning of a sign.
                let words = words.iter().map(|word| quoted(&word.replace('\\', "/")));
                let command = words.collect::<Vec<_>>().join(" ");
                of_commands.1 = vec!["--with-extension".to_owned(), format!("{NAME}:{command}")];
            }
            Setup {
                vars: vec![
                    ("GOOSE_PROVIDER", "openai".to_owned()),
                    ("GOOSE_MODEL", NAME.to_owned()),
                    ("GOOSE_CONTEXT_LIMIT", place.context.to_string()),
                    ("OPENAI_HOST", place.url.clone()),
                    ("OPENAI_BASE_PATH", "v1/chat/completions".to_owned()),
                    ("OPENAI_API_KEY", key),
                    ("OPENAI_TIMEOUT", "3600".to_owned()),
                ],
                of_commands,
                ..Setup::default()
            }
        }
        "openhands" => Setup {
            vars: vec![
                ("LLM_BASE_URL", api),
                ("LLM_API_KEY", key),
                ("LLM_MODEL", format!("openai/{NAME}")),
            ],
            args: words(&["--override-with-envs"]),
            ..Setup::default()
        },
        _ => Setup {
            vars: vec![
                ("OPENAI_BASE_URL", api.clone()),
                ("OPENAI_API_BASE", api),
                ("OPENAI_API_KEY", key.clone()),
                ("OPENAI_MODEL", NAME.to_owned()),
                ("ANTHROPIC_BASE_URL", place.url.clone()),
                ("ANTHROPIC_AUTH_TOKEN", key),
                ("ANTHROPIC_MODEL", NAME.to_owned()),
            ],
            without: FOR_ANTHROPIC.to_vec(),
            ..Setup::default()
        },
    }
}

const KNOWN: [(&str, &str); 13] = [
    ("claude", "Claude Code"),
    ("codex", "Codex"),
    ("gemini", "Gemini CLI"),
    ("opencode", "OpenCode"),
    ("qwen", "Qwen Code"),
    ("copilot", "GitHub Copilot CLI"),
    ("crush", "Crush"),
    ("cline", "Cline"),
    ("kilo", "Kilo Code"),
    ("pi", "Pi"),
    ("aider", "Aider"),
    ("goose", "Goose"),
    ("openhands", "OpenHands"),
];

/// The file with the tools for Cline.
const CLINE_TOOLS: &str = "cline-tools.json";

/// The settings of the user in a file below the folder that `variable` names, or below `usual`
/// in their home folder.
fn of_user(variable: &str, usual: &str, path: &str) -> Option<String> {
    let folder = match std::env::var_os(variable) {
        Some(folder) => PathBuf::from(folder),
        None => std::env::home_dir()?.join(usual),
    };
    std::fs::read_to_string(folder.join(path)).ok()
}

/// Would Gemini CLI send its requests to Google although it knows the address of Loki? It does
/// if the user has chosen an account there.
fn uses_google(settings: &str) -> bool {
    let mut chosen = settings.split("\"selectedType\"").skip(1);
    chosen.any(|rest| {
        let value = rest.split('"').nth(1).unwrap_or_default();
        !matches!(value, "gateway" | "gemini-api-key")
    })
}

/// Does this file of Cline have servers with tools?
fn has_servers(settings: &str) -> bool {
    let settings: Value = serde_json::from_str(settings).unwrap_or_default();
    settings["mcpServers"]
        .as_object()
        .is_some_and(|servers| !servers.is_empty())
}

/// What depends on the settings that the user has made for a program.
fn respect(program: &str, setup: &mut Setup) -> Result<()> {
    match program {
        "gemini" => {
            let project = std::fs::read_to_string(".gemini/settings.json").unwrap_or_default();
            if uses_google(&project) {
                bail!(
                    "The file .gemini/settings.json of this project names an account of Google, \
                     so that the project would go there. Take out selectedType first."
                );
            }
        }
        "cline" => {
            // There can be only one such file, and that of the user counts more.
            let path = "data/settings/cline_mcp_settings.json";
            let user = of_user("CLINE_DIR", ".cline", path);
            let own = std::env::var_os("CLINE_MCP_SETTINGS_PATH").is_some();
            if own || user.is_some_and(|settings| has_servers(&settings)) {
                eprintln!(
                    "Cline keeps the tools you have chosen. To add those for the project: \
                     cline mcp install loki -- loki mcp"
                );
                setup.files.retain(|(_, name, _)| *name != CLINE_TOOLS);
            }
        }
        _ => {}
    }
    Ok(())
}

/// The file of a program, as the shell would find it.
fn find(program: &str) -> Option<PathBuf> {
    let name = Path::new(program);
    if name.components().count() > 1 {
        return name.is_file().then(|| name.to_owned());
    }
    let ends: Vec<String> = if cfg!(windows) {
        let ends = std::env::var("PATHEXT").unwrap_or_else(|_| ".EXE;.CMD;.BAT".to_owned());
        // A name with its ending comes first.
        std::iter::once(String::new())
            .filter(|_| name.extension().is_some())
            .chain(ends.split(';').map(str::to_owned))
            .collect()
    } else {
        vec![String::new()]
    };
    let folders = std::env::var_os("PATH")?;
    std::env::split_paths(&folders).find_map(|folder| {
        let files = ends
            .iter()
            .map(|end| folder.join(format!("{program}{end}")));
        files.into_iter().find(|file| file.is_file())
    })
}

/// The first number that `program --version` says.
fn version_of(program: &Path) -> Option<u32> {
    let output = Command::new(program).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    let digits = text.trim_start_matches(|c: char| !c.is_ascii_digit());
    digits
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

/// A connection for a request to a server of this computer or the network, without the
/// proxy that downloads may need.
fn open(url: &str, path: &str, key: &str) -> Result<TcpStream> {
    let host = url
        .strip_prefix("http://")
        .with_context(|| format!("{url}: the address has to begin with http://"))?;
    let address = if host.contains(':') {
        host.to_owned()
    } else {
        format!("{host}:80")
    };
    let mut stream = TcpStream::connect(&address)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {key}\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    Ok(stream)
}

/// What `/health` says: the status of the answer, and the answer.
fn health(url: &str) -> Result<(u16, Value)> {
    let mut answer = String::new();
    open(url, "/health", NO_KEY)?.read_to_string(&mut answer)?;
    let (head, body) = answer.split_once("\r\n\r\n").context("no answer")?;
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|status| status.parse().ok());
    let body = serde_json::from_str(body).context("this is no server of Loki")?;
    Ok((status.context("no answer")?, body))
}

/// The server at `url` once it is ready. None if there is none of Loki.
async fn ready(url: &str, key: Option<&str>) -> Result<Option<(Place, String)>> {
    loop {
        let url = url.to_owned();
        let asked = url.clone();
        let Ok((status, about)) = tokio::task::spawn_blocking(move || health(&asked)).await? else {
            return Ok(None);
        };
        if status == 200 && about["context_capacity"].is_u64() {
            let model = about["model"].as_str().unwrap_or_default().to_owned();
            let place = Place {
                url,
                key: key.map(str::to_owned),
                context: about["context_capacity"].as_u64().unwrap_or(0) as usize,
                vision: about["vision"] == true,
                tools: None,
            };
            return Ok(Some((place, model)));
        }
        let error = &about["error"];
        match error["code"].as_str() {
            Some("model_loading") => tokio::time::sleep(Duration::from_millis(300)).await,
            Some(_) => bail!("{url}: {}", error["message"].as_str().unwrap_or_default()),
            None => return Ok(None),
        }
    }
}

/// `loki launch`. `config` makes the configuration of a server with the model and the port.
/// Returns what the program returned.
pub async fn run(
    args: LaunchArgs,
    folder: Option<PathBuf>,
    config: impl AsyncFnOnce(Option<&str>, u16) -> Result<ServerConfig>,
) -> Result<i32> {
    let program = args.command.first().map(String::as_str);
    let file = match program {
        Some(program) => Some(find(program).with_context(|| missing(program))?),
        None => None,
    };
    let key = args.api_key.as_deref().filter(|key| !key.is_empty());
    let url = args.url.as_deref().unwrap_or(USUAL).trim_end_matches('/');
    let url = url.strip_suffix("/v1").unwrap_or(url);
    let mut own = None;
    let mut found = ready(url, key).await?;
    match &found {
        Some((_, name)) => match &args.model {
            Some(model) => bail!(
                "A server runs already at {url}, with the model {name}. To use {model}, end it \
                 or choose the model on its page; to use {name}, leave out --model."
            ),
            None => eprintln!("Using {name} at {url}."),
        },
        None if args.url.is_some() => bail!("There is no server of Loki at {url}."),
        None if args.print || program.is_none() => {}
        None => {
            // Another program may have the usual port.
            let port = match std::net::TcpListener::bind(("127.0.0.1", 8080)) {
                Ok(_) => 8080,
                Err(_) => 0,
            };
            let config = config(args.model.as_deref(), port).await?;
            let server = Server::bind(config).await?;
            let model = server.model().to_owned();
            if model.as_os_str().is_empty() {
                bail!("Which model? Name it with `loki launch --model MODEL ...`.");
            }
            let url = format!("http://{}", server.address());
            let name = model.file_name().unwrap_or_default().to_string_lossy();
            eprintln!("Loading {name} ...");
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let mut running = tokio::spawn(server.run(async {
                let _ = stopped.await;
            }));
            found = tokio::select! {
                ready = ready(&url, key) => ready?,
                ended = &mut running => return Err(match ended? {
                    Err(error) => error,
                    Ok(()) => anyhow::anyhow!("the server ended"),
                }),
            };
            own = Some((stop, running));
        }
    }
    let (mut place, _) = found.unwrap_or_else(|| {
        let place = Place {
            url: url.to_owned(),
            key: key.map(str::to_owned),
            context: 131_072,
            vision: false,
            tools: None,
        };
        (place, String::new())
    });
    if let Some(context) = args.context {
        place.context = context.min(place.context);
    }
    if !args.no_project {
        place.tools = crate::project::mcp_command(folder.as_deref())?;
    }
    let Some((program, file)) = program.zip(file) else {
        others(&place);
        return Ok(0);
    };
    let known = Path::new(program).file_stem().unwrap_or_default();
    let known = known.to_string_lossy().to_lowercase();
    if place.context < LEAST_CONTEXT {
        eprintln!(
            "This model has a context of {} tokens. Programs that work on code need 10,000 to \
             20,000 for their own instructions, so a longer one is better: see --ctx-size of \
             `loki serve`, or take a smaller model.",
            place.context
        );
    }
    // The server keeps what is done here in the memory of the project.
    let root = Project::root_for(&std::fs::canonicalize(".")?);
    let work = folder
        .as_deref()
        .filter(|_| place.tools.is_some() && !args.print);
    let work = work.and_then(|folder| Named::new(folder, &root).ok());
    if let Some(work) = &work {
        place.key = Some(work.key(place.key()));
    }
    let mut setup = setup(&known, &place, || version_of(&file));
    let folder = folder.unwrap_or_else(std::env::temp_dir);
    respect(&known, &mut setup)?;
    let home = folder.join(&known);
    let folder = folder.join("launch");
    // Programs that work at the same time have different keys.
    let files = Files::new(&folder, args.print);
    let folder = &files.folder;
    for (told, name, mut content) in std::mem::take(&mut setup.files) {
        let stays = matches!(told, Told::Home(_));
        let folder = if stays { &home } else { folder };
        let path = folder.join(name);
        std::fs::create_dir_all(path.parent().unwrap_or(folder))?;
        if stays {
            let there = std::fs::read_to_string(&path).unwrap_or_default();
            if let Ok(mut there) = serde_json::from_str::<Value>(&there) {
                merge(&mut there, serde_json::from_str(&content)?);
                content = pretty(&there);
            }
        }
        std::fs::write(&path, content)?;
        match told {
            Told::Var(name) => setup.vars.push((name, path.display().to_string())),
            Told::Arg(begin) => setup.args.push(format!("{begin}{}", path.display())),
            Told::Next(name) => {
                setup
                    .args
                    .extend([name.to_owned(), path.display().to_string()]);
            }
            Told::Folder(name) | Told::Home(name) => {
                let var = (name, folder.display().to_string());
                if !setup.vars.contains(&var) {
                    setup.vars.push(var);
                }
            }
        }
    }
    let mut rest = &args.command[1..];
    if rest.first().is_some_and(|first| first == "--") {
        rest = &rest[1..];
    }
    let rest = &of_commands(&setup.of_commands, rest);
    if args.print {
        show(program, &setup, rest);
        return Ok(0);
    }

    // The server has to stay for as long as this program works, even if another one started it.
    let _guest = own
        .is_none()
        .then(|| open(&place.url, "/v1/guest", place.key()).ok());
    // Ctrl+C is meant for the program.
    let interrupts = tokio::spawn(async { while tokio::signal::ctrl_c().await.is_ok() {} });
    let mut command = Command::new(&file);
    command.args(&setup.args).args(rest);
    for name in &setup.without {
        command.env_remove(name);
    }
    command.envs(setup.vars.iter().map(|(name, value)| (name, value)));
    let status = tokio::task::spawn_blocking(move || command.status()).await?;
    let status = status.with_context(|| format!("{} could not be started", file.display()));
    interrupts.abort();
    if let Some((stop, running)) = own {
        wait_for_guests(&place.url).await;
        let _ = stop.send(());
        running.await??;
    }
    Ok(status?.code().unwrap_or(1))
}

/// What the user wrote, with the arguments that some commands of the program get.
fn of_commands((commands, args): &(Vec<&str>, Vec<String>), rest: &[String]) -> Vec<String> {
    let mut rest = rest.to_vec();
    if let (Some(usual), true) = (commands.first(), rest.is_empty()) {
        rest.push((*usual).to_owned());
    }
    if rest
        .first()
        .is_some_and(|first| commands.contains(&first.as_str()))
    {
        rest.splice(1..1, args.iter().cloned());
    }
    rest
}

/// The folder for the settings of one start. It goes away with this.
struct Files {
    folder: PathBuf,
    stay: bool,
}

impl Files {
    /// What is only shown has to stay, because somebody may copy it.
    fn new(parent: &Path, stay: bool) -> Self {
        if stay {
            let folder = parent.to_owned();
            return Self { folder, stay };
        }
        // Those of programs that were killed.
        for old in std::fs::read_dir(parent).into_iter().flatten().flatten() {
            let about = old.metadata().ok().filter(|about| about.is_dir());
            let written = about.and_then(|about| about.modified().ok());
            let age = written.and_then(|written| written.elapsed().ok());
            if age.is_some_and(|age| age > Duration::from_secs(30 * 86_400)) {
                let _ = std::fs::remove_dir_all(old.path());
            }
        }
        let folder = parent.join(std::process::id().to_string());
        Self { folder, stay }
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        if !self.stay {
            let _ = std::fs::remove_dir_all(&self.folder);
        }
    }
}

/// Wait until no other program uses the server of this one.
async fn wait_for_guests(url: &str) {
    let mut told = false;
    loop {
        let url = url.to_owned();
        let asked = tokio::task::spawn_blocking(move || health(&url)).await;
        let guests = match asked {
            Ok(Ok((_, about))) => about["guests"].as_u64().unwrap_or(0),
            _ => 0,
        };
        if guests == 0 {
            return;
        }
        if !told {
            eprintln!("Another program still uses the model. Ctrl+C ends it for that one, too.");
            told = true;
        }
        tokio::select! {
            () = tokio::time::sleep(Duration::from_secs(1)) => {}
            _ = tokio::signal::ctrl_c() => return,
        }
    }
}

fn missing(program: &str) -> String {
    let known = KNOWN.iter().find(|(name, _)| *name == program);
    let name = known.map_or(program, |(_, name)| name);
    format!("{name} was not found. Install it first, so that `{program}` starts it.")
}

/// What would be set, to be copied.
fn show(program: &str, setup: &Setup, rest: &[String]) {
    for name in &setup.without {
        println!("without {name}");
    }
    for (name, value) in &setup.vars {
        println!("{name}={value}");
    }
    let args = setup.args.iter().chain(rest).map(|arg| {
        let plain = |c: char| c.is_ascii_alphanumeric() || "-_=./:".contains(c);
        if !arg.is_empty() && arg.chars().all(plain) {
            arg.clone()
        } else {
            format!("\"{arg}\"")
        }
    });
    let words: Vec<String> = std::iter::once(program.to_owned()).chain(args).collect();
    println!("{}", words.join(" "));
}

/// Settings for programs that Loki does not start.
fn others(place: &Place) {
    println!("Programs that Loki can start with this model:");
    for (program, name) in KNOWN {
        let there = if find(program).is_some() {
            "installed"
        } else {
            "not installed"
        };
        println!("  loki launch {program:<10} {name} ({there})");
    }
    println!("\nSettings for others, and for editors such as VS Code or Zed:");
    let url = &place.url;
    println!("  OpenAI-compatible:    {url}/v1");
    println!("  Anthropic-compatible: {url}");
    println!("  Gemini-compatible:    {url}");
    println!("  Model:                {NAME}");
    println!(
        "  API key:              {}",
        match place.key {
            Some(_) => "the one of the server",
            None => "any, it is not checked",
        }
    );
    println!("  Context:              {} tokens", place.context);
    if let Some(command) = &place.tools {
        println!("\nTools that know the project you are in, for programs with MCP servers:");
        println!("  {}", command.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(key: Option<&str>) -> Place {
        Place {
            url: "http://127.0.0.1:8080".to_owned(),
            key: key.map(str::to_owned),
            context: 200_000,
            vision: true,
            tools: Some(vec!["C:\\Loki\\loki.exe".to_owned(), "mcp".to_owned()]),
        }
    }

    fn var<'a>(setup: &'a Setup, name: &str) -> &'a str {
        let found = setup.vars.iter().find(|(there, _)| *there == name);
        &found.unwrap_or_else(|| panic!("no {name}")).1
    }

    #[test]
    fn every_program_learns_the_address_and_the_model() {
        let place = place(Some("secret"));
        for (program, _) in KNOWN.into_iter().chain([("other", "")]) {
            let setup = setup(program, &place, || None);
            let all = format!("{setup:?}");
            assert!(all.contains("http://127.0.0.1:8080"), "{program}: {all}");
            assert!(all.contains("secret"), "{program}: {all}");
            assert!(all.contains("loki"), "{program}: {all}");
            // Other processes can see arguments.
            let args = setup.args.join(" ");
            assert!(!args.contains("secret"), "{program}: {args}");
        }
    }

    #[test]
    fn claude_code_knows_the_real_context() {
        let setup = setup("claude", &place(None), || None);
        assert_eq!(var(&setup, "ANTHROPIC_BASE_URL"), "http://127.0.0.1:8080");
        assert_eq!(var(&setup, "ANTHROPIC_AUTH_TOKEN"), "loki");
        assert_eq!(var(&setup, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), "200000");
        assert!(setup.without.contains(&"ANTHROPIC_API_KEY"));
    }

    #[test]
    fn opencode_gets_the_settings_of_its_version() {
        let config = |version| -> Value {
            let setup = setup("opencode", &place(None), || version);
            serde_json::from_str(var(&setup, "OPENCODE_CONFIG_CONTENT")).unwrap()
        };
        for version in [None, Some(2)] {
            let new = config(version);
            let loki = &new["providers"]["loki"];
            assert_eq!(loki["settings"]["baseURL"], "http://127.0.0.1:8080/v1");
            assert_eq!(loki["models"]["loki"]["limit"]["context"], 200_000);
            assert_eq!(new["model"], "loki/loki");
            let tools = &new["mcp"]["servers"]["loki"];
            assert_eq!(tools["command"], json!(["C:\\Loki\\loki.exe", "mcp"]));
        }
        let old = config(Some(1));
        let loki = &old["provider"]["loki"];
        assert_eq!(loki["options"]["baseURL"], "http://127.0.0.1:8080/v1");
        assert!(old.get("providers").is_none());
        assert_eq!(old["mcp"]["loki"]["type"], "local");
    }

    #[test]
    fn settings_of_the_user_do_not_lead_elsewhere() {
        assert!(uses_google(
            r#"{"security": {"auth": {"selectedType": "oauth-personal"}}}"#
        ));
        assert!(!uses_google(r#"{"ui": {}, "selectedType" : "gateway"}"#) && !uses_google("{}"));
        assert!(has_servers(r#"{"mcpServers": {"a": {}}}"#));
        assert!(!has_servers(r#"{"mcpServers": {}}"#) && !has_servers("no JSON"));

        let mut there = json!({"ui": {"theme": "dark"}, "model": {"name": "old", "turns": 5}});
        merge(&mut there, json!({"model": {"name": "loki"}, "tools": []}));
        assert_eq!(
            there,
            json!({"ui": {"theme": "dark"}, "model": {"name": "loki", "turns": 5}, "tools": []})
        );

        let gemini = setup("gemini", &place(None), || None);
        let settings: Value = serde_json::from_str(&gemini.files[0].2).unwrap();
        let summary = settings["model"]["compressionThreshold"].as_f64().unwrap();
        // It counts from a context of its own.
        assert!((summary * 1_048_576.0 - 120_000.0).abs() < 1.0);
        let kilo = setup("kilo", &place(None), || Some(9));
        let config: Value = serde_json::from_str(var(&kilo, "KILO_CONFIG_CONTENT")).unwrap();
        assert_eq!(config["provider"]["loki"]["name"], "Loki");
        assert!(kilo.args.is_empty());
    }

    #[test]
    fn some_arguments_come_after_the_command() {
        let words =
            |text: &str| -> Vec<String> { text.split_whitespace().map(str::to_owned).collect() };
        let of = (vec!["session", "run"], words("-x loki"));
        assert_eq!(
            of_commands(&of, &words("run -t hi")),
            words("run -x loki -t hi")
        );
        assert_eq!(of_commands(&of, &[]), words("session -x loki"));
        assert_eq!(of_commands(&of, &words("configure")), words("configure"));
        assert!(of_commands(&Setup::default().of_commands, &[]).is_empty());
    }

    #[test]
    fn programs_get_the_tools_for_the_project() {
        let place = place(None);
        let claude = setup("claude", &place, || None);
        let (told, _, servers) = &claude.files[0];
        assert_eq!(*told, Told::Arg("--mcp-config="));
        let servers: Value = serde_json::from_str(servers).unwrap();
        assert_eq!(servers["mcpServers"]["loki"]["args"], json!(["mcp"]));
        let codex = setup("codex", &place, || None);
        let tools = "mcp_servers.loki={command='C:\\Loki\\loki.exe',args=['mcp']}";
        assert!(codex.args.iter().any(|arg| arg == tools), "{codex:?}");
        for program in ["qwen", "copilot", "crush", "pi", "gemini", "cline", "kilo"] {
            let setup = format!("{:?}", setup(program, &place, || None));
            assert!(setup.contains("loki.exe"), "{setup}");
        }
        let without = Place {
            tools: None,
            ..place
        };
        for (program, _) in KNOWN {
            let setup = format!("{:?}", setup(program, &without, || None));
            assert!(!setup.contains("loki.exe"), "{setup}");
        }
    }

    #[test]
    fn programs_are_found_like_the_shell_does() {
        let this = std::env::current_exe().unwrap();
        assert_eq!(find(&this.display().to_string()), Some(this));
        assert_eq!(find("no-such-program-of-loki"), None);
        let shell = if cfg!(windows) { "cmd" } else { "sh" };
        assert!(find(shell).unwrap().is_file());
    }
}
