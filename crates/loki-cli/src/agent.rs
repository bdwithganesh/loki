//! `loki agent`: the model works in a folder, from the terminal. Also the options for
//! tools that it shares with `loki serve`.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use loki::agent::{
    self, Call, Decision, Doing, End, Event, ModelError, News, Options, Outcome, Project, User,
};
use loki::agent::{Folder, Sandbox, Search, Skills, Toolbox, Web};
use loki::engine::DiskCache;
use loki::registry::hub::free_space;
use loki::serve::agent::{AgentConfig, EngineModel, Stop};
use serde_json::{json, Value};

/// Where the web is searched, and where files are kept.
#[derive(Args, Debug, Clone)]
pub struct ToolArgs {
    /// Folder for the files of chats and, in skills/, your own skills. Default: Loki in the
    /// data folder of the system.
    #[arg(long, env = "LOKI_DATA_DIR", value_name = "DIR")]
    pub data_dir: Option<PathBuf>,
    /// Disk in MiB for what the model has read, in cache/ of that folder: instructions, files
    /// and chats are not read again, also after a restart. 0 keeps nothing there. Default: a
    /// tenth of what is free, at most 32 GiB.
    #[arg(long, env = "LOKI_DISK_CACHE_MIB", value_name = "MIB")]
    pub disk_cache_mib: Option<u64>,
    /// Search the web with this SearXNG server, e.g. http://localhost:8888. It must allow
    /// the JSON format. Without it Wikipedia is searched.
    #[arg(long, env = "LOKI_SEARXNG_URL", value_name = "URL")]
    pub searxng: Option<String>,
    /// Search the web with Brave Search and this key.
    #[arg(
        long,
        env = "LOKI_BRAVE_KEY",
        value_name = "KEY",
        hide_env_values = true
    )]
    pub brave_key: Option<String>,
}

impl ToolArgs {
    fn data(&self) -> Option<PathBuf> {
        self.data_dir.clone().or_else(data_dir)
    }

    fn search(&self) -> Search {
        match (&self.brave_key, &self.searxng) {
            (Some(key), _) if !key.is_empty() => Search::Brave(key.clone()),
            (_, Some(url)) if !url.is_empty() => Search::Searxng(url.clone()),
            _ => Search::Wikipedia,
        }
    }

    fn skills(&self) -> Vec<PathBuf> {
        self.data()
            .map(|data| data.join("skills"))
            .into_iter()
            .collect()
    }

    /// Where to keep what the model has read.
    pub fn disk_cache(&self) -> Option<DiskCache> {
        let folder = self.data()?.join("cache");
        let mib = self.disk_cache_mib.unwrap_or_else(|| {
            let there = folder.ancestors().find(|folder| folder.is_dir());
            let free = there.and_then(free_space).unwrap_or(0);
            ((free + size_of_files(&folder)) / 10 / (1 << 20)).min(32 << 10)
        });
        Some(DiskCache::new(folder, mib))
    }

    /// Keeps what is set on the page of the server.
    pub fn settings_file(&self) -> Option<PathBuf> {
        self.data().map(|data| data.join("server.json"))
    }

    pub fn config(&self, workspace: Option<PathBuf>) -> Result<AgentConfig> {
        let workspace = match workspace {
            Some(folder) => Some(
                Folder::open(&folder)
                    .with_context(|| format!("--workspace {}", folder.display()))?
                    .root()
                    .to_owned(),
            ),
            None => None,
        };
        Ok(AgentConfig {
            sandbox: Sandbox::Process(std::env::current_exe()?),
            chats: self.data().map(|data| data.join("chats")),
            workspace,
            data: self.data(),
            skills: self.skills(),
            search: self.search(),
        })
    }
}

/// A new file for what the program tells about its work.
pub fn log_file(name: &str) -> Option<std::sync::Mutex<std::fs::File>> {
    let folder = data_dir()?;
    std::fs::create_dir_all(&folder).ok()?;
    let file = std::fs::File::create(folder.join(name)).ok()?;
    Some(std::sync::Mutex::new(file))
}

/// Bytes in the folders of `folder`.
fn size_of_files(folder: &Path) -> u64 {
    let entries = |folder: &Path| std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries(folder)
        .flat_map(|model| entries(&model.path()).collect::<Vec<_>>())
        .filter_map(|file| file.metadata().ok())
        .map(|about| about.len())
        .sum()
}

/// The folder for the data of Loki, unless an argument names another one.
pub fn data_dir() -> Option<PathBuf> {
    let folder = |name: &str| {
        let value = std::env::var_os(name).filter(|value| !value.is_empty());
        value.map(PathBuf::from)
    };
    if let Some(chosen) = folder("LOKI_DATA_DIR") {
        Some(chosen)
    } else if cfg!(windows) {
        folder("LOCALAPPDATA").map(|base| base.join("Loki"))
    } else if cfg!(target_os = "macos") {
        folder("HOME").map(|home| home.join("Library/Application Support/Loki"))
    } else {
        let base = folder("XDG_DATA_HOME");
        let base = base.or_else(|| folder("HOME").map(|home| home.join(".local/share")));
        base.map(|base| base.join("loki"))
    }
}

#[derive(Args, Debug)]
pub struct AgentArgs {
    /// Model file, folder, repository on Hugging Face or catalog id, as for `loki run`.
    pub model: String,
    /// The task. Without it you are asked, and can go on after every answer.
    pub task: Option<String>,
    /// The folder to work in.
    #[arg(long, short = 'C', value_name = "DIR", default_value = ".")]
    pub folder: PathBuf,
    /// Allow searches and pages of the web.
    #[arg(long)]
    pub web: bool,
    /// Change files without asking for each.
    #[arg(long)]
    pub allow_changes: bool,
    /// Run commands of the system without asking for each. The model can then do whatever
    /// you can do on this computer.
    #[arg(long)]
    pub allow_commands: bool,
    #[arg(long = "ctx-size")]
    pub ctx_size: Option<usize>,
    /// Do not let the model think before it answers.
    #[arg(long)]
    pub no_thinking: bool,
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Replies with tools before the model has to answer.
    #[arg(long, default_value_t = 50, value_name = "N")]
    pub steps: usize,
    #[command(flatten)]
    pub tools: ToolArgs,
}

pub fn run(args: &AgentArgs, engine: loki::Engine) -> Result<()> {
    let folder = Folder::open(&args.folder)
        .with_context(|| format!("The folder {}", args.folder.display()))?;
    let stop = Stop::new();
    let mut tools = Toolbox {
        own_folder: false,
        commands: true,
        web: args.web.then(|| Web {
            search: args.tools.search(),
        }),
        sees: engine.has_vision(),
        trust_changes: args.allow_changes,
        trust_commands: args.allow_commands,
        helpers: true,
        folder: Some(folder.clone()),
        project: Some(Project::of(folder.root(), args.tools.data().as_deref()))
            .filter(|project| project.is_one()),
        ..Toolbox::new(Sandbox::Process(std::env::current_exe()?))
    };
    tools.skills = Skills::own(|name| tools.has(name));
    for skills in args.tools.skills() {
        tools.skills.add_folder(&skills);
    }
    tools
        .skills
        .add_folder(&folder.root().join(".loki").join("skills"));
    let model = EngineModel::new(engine, stop.clone());
    let days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs() / 86_400);
    let options = Options {
        today: agent::quality::today(days as i64),
        effort: args.no_thinking.then(|| "none".to_owned()),
        temperature: args.temperature,
        steps: args.steps.max(1),
        ..Options::default()
    };
    // Ctrl+C ends the answer; a second one without an answer in between ends the program.
    let interrupt = stop.clone();
    let handle = tokio::runtime::Handle::current();
    handle.spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            if interrupt.stopped() {
                std::process::exit(130);
            }
            interrupt.stop();
        }
    });

    let mut terminal = Terminal {
        color: io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        stop,
        thinking: false,
        written: false,
        trust_changes: false,
        trust_commands: false,
    };
    let mut messages: Vec<Value> = Vec::new();
    if let Some(task) = &args.task {
        messages.push(json!({"role": "user", "content": task}));
        return terminal.work(&model, &tools, &mut messages, &options);
    }
    eprintln!("Working in {}", loki::agent::plain_path(folder.root()));
    eprintln!("Enter a task (/clear to start anew, /exit to quit).");
    loop {
        let Some(task) = ask_line("You> ")? else {
            return Ok(());
        };
        match task.as_str() {
            "" => continue,
            "/exit" | "/quit" | "/bye" => return Ok(()),
            "/clear" => {
                messages.clear();
                eprintln!("(a new conversation)");
                continue;
            }
            _ => {}
        }
        terminal.stop.reset();
        messages.push(json!({"role": "user", "content": task}));
        if let Err(error) = terminal.work(&model, &tools, &mut messages, &options) {
            eprintln!("{error}");
        }
    }
}

/// A line from the user, or `None` at the end of the input.
fn ask_line(question: &str) -> io::Result<Option<String>> {
    eprint!("{question}");
    io::stderr().flush()?;
    let mut line = String::new();
    let read = io::stdin().lock().read_line(&mut line)?;
    Ok((read > 0).then(|| line.trim().to_owned()))
}

struct Terminal {
    color: bool,
    stop: Stop,
    /// The last text was a thought.
    thinking: bool,
    /// The current line has text.
    written: bool,
    /// The user has said yes to all.
    trust_changes: bool,
    trust_commands: bool,
}

impl Terminal {
    fn work(
        &mut self,
        model: &EngineModel,
        tools: &Toolbox,
        messages: &mut Vec<Value>,
        options: &Options,
    ) -> Result<()> {
        let result = agent::run(model, tools, messages, options, self);
        self.end_line();
        match result {
            Ok(finished) => {
                debug_assert_eq!(finished.end, End::Done);
                for doubt in &finished.doubts {
                    self.note(&format!("Not confirmed: {doubt}"));
                }
                Ok(())
            }
            Err(ModelError::Stopped) => {
                self.note("Stopped.");
                Ok(())
            }
            Err(error) => Err(anyhow::anyhow!("{error}")),
        }
    }

    fn end_line(&mut self) {
        if self.written {
            println!();
            self.written = false;
        }
        self.thinking = false;
    }

    /// A line that is not part of the answer.
    fn note(&mut self, text: &str) {
        self.end_line();
        if self.color {
            eprintln!("\x1b[2m{text}\x1b[0m");
        } else {
            eprintln!("{text}");
        }
    }
}

/// Control characters of a model must not reach the terminal.
fn printable(text: &str) -> String {
    let visible = |c: &char| !c.is_control() || matches!(c, '\n' | '\t');
    text.chars().filter(visible).collect()
}

/// The call in one line.
fn line(call: &Call) -> String {
    let arguments = call.arguments.as_object();
    let main = ["path", "command", "query", "url", "name", "code", "folder"];
    let main = main.iter().find_map(|name| arguments?.get(*name)?.as_str());
    let main = main.unwrap_or_default();
    let mut lines = main.trim().lines();
    let mut text: String = lines.next().unwrap_or_default().chars().take(100).collect();
    if lines.next().is_some() || text.len() < main.trim().len() {
        text.push('…');
    }
    printable(&format!("{} {text}", call.name.replace('_', " ")))
}

impl User for Terminal {
    fn on(&mut self, event: Event) {
        match event {
            Event::Thought(text) => {
                if !self.thinking {
                    self.note("Thinking…");
                    self.thinking = true;
                }
                if self.color {
                    eprint!("\x1b[2m{}\x1b[0m", printable(text));
                    self.written = true;
                }
            }
            Event::Text(text) => {
                if self.thinking {
                    self.end_line();
                }
                let text = printable(text);
                let text = if self.written {
                    &text
                } else {
                    text.trim_start()
                };
                print!("{text}");
                self.written |= !text.is_empty();
            }
            Event::Skill(name) => self.note(&format!("Skill: {name}")),
            Event::Project(_) | Event::Memory(_) | Event::Today(_) => {}
            Event::Call(call) => self.note(&format!("• {}", line(call))),
            Event::Result(_, Outcome { ok, text, .. }) => {
                tracing::debug!("result of {} characters", text.len());
                let first = printable(text.trim().lines().next().unwrap_or_default());
                let short: String = first.chars().take(100).collect();
                let more = text.trim().lines().count().saturating_sub(1);
                let more = if more > 0 {
                    format!(" (+{more} lines)")
                } else {
                    String::new()
                };
                self.note(&format!("  {}{short}{more}", if *ok { "" } else { "✗ " }));
            }
            Event::Message(message) => {
                if message["covers"].is_u64() {
                    self.note("(the conversation was long: it goes on with a summary)");
                } else if message["note"] == true && message["content"].is_string() {
                    self.note("(checked: the answer is corrected)");
                }
            }
            Event::Helper(_, News { at, task, doing }) => {
                let task: String = printable(task).chars().take(70).collect();
                match doing {
                    Doing::Working | Doing::Tool(_) => {}
                    Doing::Done => self.note(&format!("  helper {} is done: {task}", at + 1)),
                    Doing::Failed => self.note(&format!("  ✗ helper {} failed: {task}", at + 1)),
                }
            }
            Event::Checking => self.note("Solving it again in another way, to compare"),
            Event::Reply(reply) => tracing::debug!(
                "read {} tokens, wrote {} in {:.1} s",
                reply.read,
                reply.written,
                reply.milliseconds / 1000.0
            ),
        }
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
    }

    fn permit(&mut self, call: &Call) -> Decision {
        let command = call.name == "run_command";
        let trusted = if command {
            self.trust_commands
        } else {
            self.trust_changes
        };
        if trusted {
            return Decision::Yes;
        }
        self.end_line();
        eprintln!();
        match call.name.as_str() {
            "run_command" => {
                let command = call.arguments["command"].as_str().unwrap_or_default();
                eprintln!("Run this command?\n{}", printable(command));
            }
            "edit_file" => {
                let part = |name: &str, sign: &str| {
                    let text = call.arguments[name].as_str().unwrap_or_default();
                    for line in printable(text).lines() {
                        eprintln!("{sign} {line}");
                    }
                };
                eprintln!(
                    "Change {}?",
                    call.arguments["path"].as_str().unwrap_or_default()
                );
                part("old", "-");
                part("new", "+");
            }
            _ => {
                let content = call.arguments["content"].as_str().unwrap_or_default();
                let path = call.arguments["path"].as_str().unwrap_or_default();
                eprintln!("Write {path} ({} lines)?", content.lines().count());
                for line in printable(content).lines().take(12) {
                    eprintln!("+ {line}");
                }
            }
        }
        match ask_line("[y]es, [n]o, [a]lways: ")
            .ok()
            .flatten()
            .as_deref()
        {
            Some("y" | "Y" | "yes") => Decision::Yes,
            Some("a" | "A" | "always") => {
                if command {
                    self.trust_commands = true;
                } else {
                    self.trust_changes = true;
                }
                Decision::Yes
            }
            _ => Decision::No,
        }
    }

    fn stopped(&self) -> bool {
        self.stop.stopped()
    }
}
