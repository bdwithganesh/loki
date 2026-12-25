//! `/v1/agent`: a request to the model with tools, skills and checks. The server keeps the
//! files of a chat, but not the chat: a client sends all messages and gets the new ones as
//! events.

use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use loki_agent::{
    Call, Decision, Doing, End, Event, Folder, ModelError, Options, Outcome, Place, Project,
    Sandbox, Search, Skills, Toolbox, User, Web,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc::{Receiver, Sender};

use super::{EngineModel, Sampling, Stop};
use crate::common::{bad_request, json_rejection_response, new_id, unix_now};
use crate::openai::sse_response;
use crate::state::{busy_response, openai_error, AppState, RequestId};

/// What the model may use on this computer.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Where programs of the model run.
    pub sandbox: Sandbox,
    /// Holds a folder with the files of every chat. Without it chats have no files.
    pub chats: Option<PathBuf>,
    /// All chats work on this folder of the user instead: changes and commands need
    /// their agreement.
    pub workspace: Option<PathBuf>,
    /// Where it is kept what must not be forgotten: notes, and what is known of the workspace.
    pub data: Option<PathBuf>,
    /// Folders with skills of the user.
    pub skills: Vec<PathBuf>,
    /// Who answers searches, if a request allows the web.
    pub search: Search,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            sandbox: Sandbox::Here,
            chats: None,
            workspace: None,
            data: None,
            skills: Vec::new(),
            search: Search::default(),
        }
    }
}

impl AgentConfig {
    /// The folder for the files of a chat, made if `create`.
    fn folder(&self, chat: &str, create: bool) -> Result<Option<Folder>, String> {
        if let Some(workspace) = &self.workspace {
            let folder = Folder::open(workspace);
            return folder
                .map(Some)
                .map_err(|error| format!("The folder {}: {error}", workspace.display()));
        }
        let Some(chats) = &self.chats else {
            return Ok(None);
        };
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if chat.is_empty() || chat.len() > 64 || !chat.chars().all(plain) {
            return Err("'chat' must be 1 to 64 letters, digits, - or _.".to_owned());
        }
        let root = chats.join(chat);
        if !create && !root.is_dir() {
            return Ok(None);
        }
        let folder = Folder::create(&root);
        folder
            .map(Some)
            .map_err(|error| format!("The folder {} cannot be used: {error}", root.display()))
    }

    /// The project in the workspace, if it is one.
    fn project(&self) -> Option<Arc<Project>> {
        let folder = Folder::open(self.workspace.as_ref()?).ok()?;
        let project = Project::of(folder.root(), self.data.as_deref());
        Some(project).filter(|project| project.is_one())
    }

    /// What is remembered, by the names that the interface has for it: `project` is about the
    /// workspace, `chats` for all conversations.
    pub(crate) fn memories(&self) -> Vec<(&'static str, Arc<Project>)> {
        let project = self.project().filter(|_| self.data.is_some());
        let chats = self.data.as_deref().map(Project::notes);
        let project = project.map(|project| ("project", project));
        project
            .into_iter()
            .chain(chats.map(|notes| ("chats", notes)))
            .collect()
    }

    /// Every skill, whatever tools a request allows.
    pub(crate) fn all_skills(&self) -> Skills {
        self.skills(|_| true)
    }

    fn skills(&self, has: impl Fn(&str) -> bool) -> Skills {
        let mut skills = Skills::own(has);
        for folder in &self.skills {
            skills.add_folder(folder);
        }
        if let Some(workspace) = &self.workspace {
            skills.add_folder(&workspace.join(".loki").join("skills"));
        }
        skills
    }
}

#[derive(Debug, Deserialize)]
pub struct AgentRequest {
    messages: Vec<Value>,
    /// Name of the folder with the files of this chat.
    #[serde(default)]
    chat: Option<String>,
    /// Allow searches and pages of the web.
    #[serde(default)]
    web: bool,
    /// The client can show pages and draw: it answers calls of show_page and make_image.
    #[serde(default)]
    page: bool,
    /// Choose a skill for new requests.
    #[serde(default = "yes")]
    skills: bool,
    /// The model alone: no tools, skills and checks.
    #[serde(default)]
    plain: bool,
    /// Use the map and the memory of the project, or notes from other chats.
    #[serde(default = "yes")]
    memory: bool,
    /// Compare answers with what was read and computed.
    #[serde(default = "yes")]
    check: bool,
    /// Ids of calls that the user has agreed to, or not.
    #[serde(default)]
    approved: Vec<String>,
    #[serde(default)]
    denied: Vec<String>,
    /// Do not ask before changes to files, or before commands.
    #[serde(default)]
    trust_changes: bool,
    #[serde(default)]
    trust_commands: bool,
    /// The date where the user is, in words.
    #[serde(default)]
    today: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(flatten)]
    sampling: Sampling,
    /// Let helpers do the parts of large work at the same time.
    #[serde(default)]
    helpers: bool,
    /// Solve questions with one right result again in other ways. Like `check` if left out.
    #[serde(default)]
    opinions: Option<bool>,
    /// Names of tools and skills that must not be used.
    #[serde(default)]
    without: Vec<String>,
    /// Send the events to this listener, see `GET /v1/agent/events`, as those of `run`.
    #[serde(default)]
    listener: Option<String>,
    #[serde(default)]
    run: String,
    /// Only read what a new chat with these choices begins with, so that its first answer
    /// comes sooner. This is done if the server has nothing else to do.
    #[serde(default)]
    ahead: bool,
}

fn yes() -> bool {
    true
}

/// The tools for a request.
fn toolbox(state: &AppState, body: &AgentRequest) -> Result<Toolbox, String> {
    let config = &state.config().agent;
    let folder = match (&body.chat, &config.chats) {
        // This is about the tools only: the folder of a chat is made when somebody asks.
        (Some(_), Some(chats)) if body.ahead && config.workspace.is_none() => {
            Folder::create(chats).ok()
        }
        _ => None,
    };
    let folder = match &body.chat {
        _ if folder.is_some() => folder,
        Some(chat) => config.folder(chat, true)?,
        None if config.workspace.is_some() => config.folder("", true)?,
        None => None,
    };
    let own_folder = config.workspace.is_none();
    let project = config.project();
    let notes = config.data.as_deref().map(Project::notes);
    let mut tools = Toolbox {
        commands: !own_folder,
        own_folder,
        folder,
        project: project.filter(|_| body.memory),
        notes: notes.filter(|_| body.memory),
        web: body.web.then(|| Web {
            search: config.search.clone(),
        }),
        page: body.page,
        sees: state.model_info().is_some_and(|info| info.vision.is_some()),
        trust_changes: body.trust_changes,
        trust_commands: body.trust_commands,
        helpers: body.helpers,
        without: body.without.clone(),
        ..Toolbox::new(config.sandbox.clone())
    };
    tools.skills = config.skills(|name| tools.has(name));
    tools.skills.remove(&body.without);
    Ok(tools)
}

/// Sends what happens to the client.
struct Client {
    events: Sender<Value>,
    /// The name of the run, if several share the way of the events.
    run: Option<String>,
    stop: Stop,
    approved: Vec<String>,
    denied: Vec<String>,
}

impl Client {
    fn send(&self, mut event: Value) {
        if let Some(run) = &self.run {
            event["run"] = run.as_str().into();
        }
        if self.events.blocking_send(event).is_err() {
            self.stop.stop();
        }
    }
}

fn call_json(call: &Call) -> Value {
    json!({"id": call.id, "name": call.name, "arguments": call.arguments})
}

impl User for Client {
    fn on(&mut self, event: Event) {
        self.send(match event {
            Event::Thought(text) => json!({"type": "thought", "text": text}),
            Event::Text(text) => json!({"type": "text", "text": text}),
            Event::Skill(name) => json!({"type": "skill", "name": name}),
            Event::Project(text) => json!({"type": "project", "text": text}),
            Event::Memory(text) => json!({"type": "memory", "text": text}),
            Event::Today(text) => json!({"type": "today", "text": text}),
            Event::Checking => json!({"type": "checking"}),
            Event::Call(call) => json!({"type": "call", "call": call_json(call)}),
            Event::Result(call, Outcome { ok, text, images }) => json!({
                "type": "result", "id": call.id, "ok": ok, "text": text, "images": images.len(),
            }),
            Event::Helper(call, news) => {
                let (state, tool) = match &news.doing {
                    Doing::Working => ("working", None),
                    Doing::Tool(name) => ("working", Some(name)),
                    Doing::Done => ("done", None),
                    Doing::Failed => ("failed", None),
                };
                json!({
                    "type": "helper", "id": call.id, "at": news.at, "task": news.task,
                    "state": state, "tool": tool,
                })
            }
            Event::Message(message) => json!({"type": "message", "message": message}),
            Event::Reply(reply) => json!({
                "type": "usage",
                "prompt_tokens": reply.read,
                "completion_tokens": reply.written,
                "milliseconds": reply.milliseconds,
            }),
        });
    }

    fn permit(&mut self, call: &Call) -> Decision {
        if self.approved.contains(&call.id) {
            Decision::Yes
        } else if self.denied.contains(&call.id) {
            Decision::No
        } else {
            Decision::Later
        }
    }

    fn stopped(&self) -> bool {
        self.stop.stopped()
    }
}

/// Ends the work when the client goes away.
struct StopOnDrop(Stop);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// `POST /v1/agent`
pub async fn agent(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    body: Result<Json<AgentRequest>, JsonRejection>,
) -> Response {
    let Json(body) = match body {
        Ok(body) => body,
        Err(rejection) => return json_rejection_response(rejection, false, &rid),
    };
    let empty = body.messages.is_empty() && !body.ahead;
    if empty || !body.messages.iter().all(Value::is_object) {
        return bad_request(
            "invalid_messages",
            "'messages' must be a list of messages.",
            &rid,
        );
    }
    if state.waiting_requests() >= state.max_queue().max(1) {
        return busy_response(false, &rid);
    }
    let engine = match state.require_engine() {
        Ok(engine) => engine,
        Err(error) => return bad_request("model_not_ready", error, &rid),
    };
    let tools = match toolbox(&state, &body) {
        Ok(tools) => tools,
        Err(error) => return bad_request("invalid_chat", error, &rid),
    };
    let defaults = Options::default();
    let options = Options {
        today: match body.today {
            Some(today) if today.len() <= 80 && !today.contains('\n') => today,
            _ => loki_agent::quality::today(unix_now().div_euclid(86_400)),
        },
        effort: body.reasoning_effort,
        temperature: body.temperature.map(|value| value.clamp(0.0, 2.0)),
        seed: body.seed,
        tokens: body.max_tokens.unwrap_or(defaults.tokens).max(1),
        steps: body.steps.unwrap_or(defaults.steps).clamp(1, 200),
        pick_skill: body.skills,
        check: body.check,
        opinions: body.opinions.unwrap_or(body.check),
        plain: body.plain,
    };
    let stop = Stop::new();
    let model = EngineModel::new(engine, stop.clone())
        .with_sampling(body.sampling)
        .within(state.clone(), new_id("agent-"));
    if body.ahead {
        let begins = read_ahead(state, model, tools, body.messages, options, stop);
        let status = if begins {
            StatusCode::ACCEPTED
        } else {
            StatusCode::NO_CONTENT
        };
        return status.into_response();
    }
    state.make_way(Some(
        body.helpers && loki_agent::wants_helpers(&body.messages),
    ));
    // Where the events go: to a listener, or into the answer to this request.
    let (events, received, home) = match &body.listener {
        Some(listener) => match state.listeners().start(listener, &body.run, &stop) {
            Ok(events) => (events, None, listener.clone()),
            Err(error) => return bad_request("invalid_listener", error, &rid),
        },
        None => {
            let (events, received) = tokio::sync::mpsc::channel(256);
            (events, Some(received), state.listeners().start_alone(&stop))
        }
    };
    let run = body.run;
    let started = json!({ "run": run });
    let mut client = Client {
        events,
        run: received.is_none().then(|| run.clone()),
        stop: stop.clone(),
        approved: body.approved,
        denied: body.denied,
    };
    let mut messages = body.messages;
    tokio::task::spawn_blocking(move || {
        let work = || loki_agent::run(&model, &tools, &mut messages, &options, &mut client);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        // Before the last event: the client may answer it with the next request.
        state.listeners().end(&home, &run);
        client.send(match result {
            Ok(Ok(finished)) => match finished.end {
                End::Done => {
                    json!({
                        "type": "done",
                        "text": finished.text,
                        "doubts": finished.doubts,
                        "confirmed": finished.confirmed,
                    })
                }
                End::Ask(call, place) => json!({
                    "type": "ask",
                    "why": if place == Place::Client { "client" } else { "approval" },
                    "call": call_json(&call),
                }),
            },
            Ok(Err(ModelError::Stopped)) => json!({"type": "stopped"}),
            Ok(Err(ModelError::TooLong)) => json!({
                "type": "error",
                "message": "This chat has become too long for its memory. Start a new one, or give \
                            chats more memory: in the settings under Model, or with --ctx-size.",
            }),
            Ok(Err(ModelError::Other(message))) => json!({"type": "error", "message": message}),
            Err(_) => json!({"type": "error", "message": "The harness failed. See the log of the server."}),
        });
    });
    match received {
        Some(received) => stream(received, StopOnDrop(stop)),
        None => (StatusCode::ACCEPTED, Json(started)).into_response(),
    }
}

/// See [`AgentRequest::ahead`]. Tells whether it is done.
fn read_ahead(
    state: AppState,
    model: EngineModel,
    tools: Toolbox,
    messages: Vec<Value>,
    options: Options,
    stop: Stop,
) -> bool {
    if !state.is_idle() {
        return false;
    }
    let home = state.listeners().start_alone(&stop);
    tokio::task::spawn_blocking(move || {
        let go_on = |helpers| {
            state.note_ahead(Some((helpers, stop.clone())));
            // This one is a run as well.
            !stop.stopped() && state.waiting_requests() == 0 && state.listeners().runs() <= 1
        };
        let work = || loki_agent::read_ahead(&model, &tools, &messages, &options, &go_on);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        state.note_ahead(None);
        state.listeners().end(&home, "");
        if let Ok(Err(ModelError::Other(error))) = result {
            tracing::warn!("reading ahead failed: {error}");
        }
    });
    true
}

/// The events of a channel as an answer. `guard` is dropped with it.
fn stream<G: Send + Unpin + 'static>(mut received: Receiver<Value>, guard: G) -> Response {
    sse_response(futures_util::stream::poll_fn(move |context| {
        let _ = &guard;
        received.poll_recv(context).map(|event| {
            event.map(|event| Ok::<_, Infallible>(SseEvent::default().data(event.to_string())))
        })
    }))
}

/// `GET /v1/agent/events`: the events of all runs that are started for this listener. Its
/// name comes first. When the connection ends, so do the runs.
pub async fn listen(State(state): State<AppState>) -> Response {
    struct Closing(AppState, String);
    impl Drop for Closing {
        fn drop(&mut self) {
            self.0.listeners().close(&self.1);
        }
    }
    let (id, received) = state.listeners().open();
    if let Ok(events) = state.listeners().sender(&id) {
        let _ = events.try_send(json!({"type": "hello", "listener": id}));
    }
    stream(received, Closing(state, id))
}

#[derive(Debug, Deserialize)]
pub struct StopRequest {
    listener: String,
    run: String,
}

/// `POST /v1/agent/stop`
pub async fn stop(State(state): State<AppState>, Json(body): Json<StopRequest>) -> Response {
    let stopped = state.listeners().stop(&body.listener, &body.run);
    Json(json!({ "stopped": stopped })).into_response()
}

/// `GET /v1/agent`: what can be used.
pub async fn about(State(state): State<AppState>) -> Response {
    let config = &state.config().agent;
    let has_files = config.workspace.is_some() || config.chats.is_some();
    let commands = config.workspace.is_some();
    let skills = config.skills(|name| match name {
        "web_search" | "read_page" | "run_code" => true,
        "run_command" => commands,
        _ => has_files,
    });
    let skills = skills.all().iter();
    let skills: Vec<_> = skills
        .map(|skill| json!({"name": skill.name, "description": skill.description}))
        .collect();
    Json(json!({
        "files": has_files,
        "workspace": config.workspace.as_deref().map(loki_agent::plain_path),
        "search": config.search.name(),
        "skills": skills,
    }))
    .into_response()
}

fn not_found(what: &str, rid: &RequestId) -> Response {
    openai_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "file_not_found",
        format!("There is no {what}."),
        rid,
    )
}

/// The files of a chat, or the answer that there are none.
fn chat_folder(
    state: &AppState,
    chat: &str,
    create: bool,
    rid: &RequestId,
) -> Result<Folder, Box<Response>> {
    match state.config().agent.folder(chat, create) {
        Ok(Some(folder)) => Ok(folder),
        Ok(None) => Err(Box::new(not_found("such chat with files", rid))),
        Err(error) => Err(Box::new(bad_request("invalid_chat", error, rid))),
    }
}

/// `GET /v1/agent/files/{chat}`
pub async fn list_files(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path(chat): Path<String>,
) -> Response {
    let files = match state.config().agent.folder(&chat, false) {
        Ok(folder) => folder.map(|folder| folder.list()).unwrap_or_default(),
        Err(error) => return bad_request("invalid_chat", error, &rid),
    };
    let files = files.iter();
    let files: Vec<_> = files
        .map(|file| json!({"path": file.path, "bytes": file.bytes}))
        .collect();
    Json(json!({ "files": files })).into_response()
}

/// `GET /v1/agent/files/{chat}/{path}`
pub async fn get_file(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path((chat, path)): Path<(String, String)>,
) -> Response {
    let folder = match chat_folder(&state, &chat, false, &rid) {
        Ok(folder) => folder,
        Err(response) => return *response,
    };
    let place = match folder.place(&path) {
        Ok(place) if place.is_file() => place,
        Ok(_) => return not_found(&format!("file '{path}'"), &rid),
        Err(error) => return bad_request("invalid_path", error.to_string(), &rid),
    };
    match tokio::fs::read(&place).await {
        Ok(bytes) => {
            // Whatever a model wrote must not run with the rights of this server's page.
            let headers = [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::CONTENT_DISPOSITION, "attachment"),
                (
                    header::CONTENT_SECURITY_POLICY,
                    "sandbox; default-src 'none'",
                ),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (header::CACHE_CONTROL, "no-store"),
            ];
            (headers, bytes).into_response()
        }
        Err(error) => bad_request("unreadable_file", format!("'{path}': {error}"), &rid),
    }
}

#[derive(Debug, Deserialize)]
pub struct PutOptions {
    /// Overwrite a file of this name. Without it the new file gets a free name.
    #[serde(default)]
    replace: bool,
}

/// `PUT /v1/agent/files/{chat}/{path}`: answers with the name that the file got.
pub async fn put_file(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path((chat, path)): Path<(String, String)>,
    Query(options): Query<PutOptions>,
    body: Bytes,
) -> Response {
    let folder = match chat_folder(&state, &chat, true, &rid) {
        Ok(folder) => folder,
        Err(response) => return *response,
    };
    // Files of the user are never overwritten.
    let replace = options.replace && state.config().agent.workspace.is_none();
    let saved = tokio::task::spawn_blocking(move || {
        let path = if replace {
            path
        } else {
            folder.free_name(&path)?
        };
        folder.write_bytes(&path, &body).map(|()| path)
    });
    match saved.await {
        Ok(Ok(path)) => Json(json!({ "path": path })).into_response(),
        Ok(Err(error)) => bad_request("invalid_path", error.to_string(), &rid),
        Err(_) => bad_request("invalid_path", "The file could not be saved.", &rid),
    }
}

/// `DELETE /v1/agent/files/{chat}`: remove the files of a chat that was deleted.
pub async fn delete_files(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path(chat): Path<String>,
) -> Response {
    if state.config().agent.workspace.is_some() {
        let message = "The folder belongs to you, not to this chat, and is not deleted.";
        return bad_request("workspace", message, &rid);
    }
    let folder = match state.config().agent.folder(&chat, false) {
        Ok(Some(folder)) => folder,
        Ok(None) => return Json(json!({"deleted": false})).into_response(),
        Err(error) => return bad_request("invalid_chat", error, &rid),
    };
    match tokio::fs::remove_dir_all(folder.root()).await {
        Ok(()) => Json(json!({"deleted": true})).into_response(),
        Err(error) => bad_request("not_deleted", error.to_string(), &rid),
    }
}
