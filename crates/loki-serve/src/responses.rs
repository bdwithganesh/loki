//! OpenAI-compatible `/v1/responses`, the interface that Codex and newer clients use.
//!
//! A request is turned into one for `/v1/chat/completions`. Most clients send the whole
//! conversation every time; for others the latest conversations are kept in memory, so that
//! `previous_response_id` works.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, Json, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream::{self, StreamExt};
use loki_engine::{FinishReason, GenerationOutput, GenerationStats, StreamEvent};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::common::{bad_request, classify_engine_error, engine_error, new_id, unix_now};
use crate::openai::{self, ChatCompletionRequest};
use crate::state::{AppState, RequestId};
use crate::stream::{collect_generation, guarded_stream, CancelGuard, GenMessage};
use crate::tools::{ParsedToolCalls, StreamAction, ToolCall, ToolStreamParser};

/// Marks thoughts that come back in `encrypted_content`. They are not secret here; the field
/// is the one that clients return unchanged, so that the model does not read its own
/// thoughts again.
const THOUGHTS: &str = "loki-reasoning.v1:";

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ResponsesRequest {
    model: Option<String>,
    input: Value,
    instructions: Option<String>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    stream: Option<bool>,
    store: Option<bool>,
    previous_response_id: Option<String>,
    max_output_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<i64>,
    reasoning: Option<Value>,
    text: Option<Value>,
    metadata: Option<Value>,
}

/// The latest conversations by the id of their last response.
#[derive(Default)]
pub(crate) struct Kept(Mutex<VecDeque<(String, Arc<Vec<Value>>, usize)>>);

impl Kept {
    const MOST: usize = 200;
    const MOST_BYTES: usize = 64 << 20;

    fn put(&self, id: String, items: Vec<Value>) {
        let bytes = items.iter().map(|item| item.to_string().len()).sum();
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.push_back((id, Arc::new(items), bytes));
        while kept.len() > Self::MOST
            || kept.len() > 1
                && kept.iter().map(|(_, _, bytes)| bytes).sum::<usize>() > Self::MOST_BYTES
        {
            kept.pop_front();
        }
    }

    fn get(&self, id: &str) -> Option<Arc<Vec<Value>>> {
        let kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let found = kept.iter().find(|(known, _, _)| known == id);
        found.map(|(_, items, _)| Arc::clone(items))
    }

    pub(crate) fn clear(&self) {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.clear();
    }
}

/// How the client knows a tool. The model gets all of them as functions.
#[derive(Debug, Clone, PartialEq)]
struct Named {
    name: String,
    namespace: Option<String>,
    /// Takes plain text and no JSON, like `apply_patch`.
    custom: bool,
}

/// The tools for the model, and what their names stand for.
#[derive(Debug, Default)]
struct Tools {
    list: Vec<Value>,
    names: HashMap<String, Named>,
}

fn flat(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}__{name}"),
        _ => name.to_owned(),
    }
}

impl Tools {
    /// Tools that the server of OpenAI runs itself, like `web_search`, are left out.
    fn read(tools: &[Value]) -> Result<Self, String> {
        let mut read = Self::default();
        for (at, tool) in tools.iter().enumerate() {
            read.add(tool, None)
                .map_err(|error| format!("tools[{at}]{error}"))?;
        }
        Ok(read)
    }

    fn add(&mut self, tool: &Value, namespace: Option<&str>) -> Result<(), String> {
        let kind = tool["type"].as_str().unwrap_or_default();
        let name = || tool["name"].as_str().ok_or(" is missing 'name'");
        let about = tool["description"].as_str().unwrap_or_default();
        let (parameters, about) = match kind {
            "namespace" => {
                let name = name()?;
                for tool in tool["tools"].as_array().into_iter().flatten() {
                    self.add(tool, Some(name))?;
                }
                return Ok(());
            }
            "function" => {
                let none = json!({"type": "object", "properties": {}});
                let parameters = Some(&tool["parameters"]).filter(|given| given.is_object());
                (parameters.cloned().unwrap_or(none), about.to_owned())
            }
            "custom" => {
                let input =
                    json!({"type": "string", "description": "The whole input as plain text"});
                let grammar = tool["format"]["definition"].as_str();
                let about = grammar.map_or_else(
                    || about.to_owned(),
                    |grammar| format!("{about}\n\nThe input follows this grammar:\n{grammar}"),
                );
                let fields = json!({"input": input});
                (
                    json!({"type": "object", "properties": fields, "required": ["input"]}),
                    about,
                )
            }
            _ => return Ok(()),
        };
        let name = name()?;
        let flat = flat(namespace, name);
        self.list.push(json!({
            "type": "function",
            "function": {"name": flat, "description": about, "parameters": parameters},
        }));
        let named = Named {
            name: name.to_owned(),
            namespace: namespace.map(str::to_owned),
            custom: kind == "custom",
        };
        self.names.insert(flat, named);
        Ok(())
    }
}

/// The text of `content`: a string, or parts with a text.
fn texts(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect(),
        _ => String::new(),
    }
}

/// Parts of a message as `/v1/chat/completions` takes them.
fn parts(content: &Value) -> Value {
    let Some(list) = content.as_array() else {
        return content.clone();
    };
    let part = |part: &Value| match part["type"].as_str() {
        Some("refusal") => json!({"type": "text", "text": part["refusal"]}),
        _ => part.clone(),
    };
    list.iter().map(part).collect()
}

/// What a tool has given. Clients show pictures to models that cannot see them, and must
/// not fail because of that.
fn given(output: &Value, sees: bool) -> Value {
    let Some(list) = output.as_array() else {
        return match output {
            Value::String(_) => output.clone(),
            Value::Null => "".into(),
            other => other.to_string().into(),
        };
    };
    let part = |part: &Value| match part["type"].as_str() {
        Some("input_image" | "image_url" | "image") if !sees => {
            json!({"type": "text", "text": "[A picture. This model cannot see pictures.]"})
        }
        _ => part.clone(),
    };
    list.iter().map(part).collect()
}

/// The conversation as messages of `/v1/chat/completions`.
fn messages(instructions: Option<&str>, items: &[Value], sees: bool) -> Result<Vec<Value>, String> {
    let mut system: Vec<String> = Vec::new();
    system.extend(
        instructions
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned),
    );
    let mut messages: Vec<Value> = Vec::new();
    for (at, item) in items.iter().enumerate() {
        let kind = match item["type"].as_str() {
            Some(kind) => kind,
            None if item["role"].is_string() => "message",
            None => return Err(format!("input[{at}] is missing 'type'")),
        };
        // What the model has said and done in one go belongs into one message.
        let open = |messages: &mut Vec<Value>, taken: &[&str]| {
            let fits = messages.last().is_some_and(|last| {
                last["role"] == "assistant" && taken.iter().all(|field| last.get(field).is_none())
            });
            if !fits {
                messages.push(json!({"role": "assistant"}));
            }
            messages.len() - 1
        };
        match kind {
            "message" => {
                let role = item["role"].as_str().unwrap_or("user");
                match role {
                    "system" | "developer" if messages.is_empty() => {
                        system.push(texts(&item["content"]));
                    }
                    "assistant" => {
                        let text = texts(&parts(&item["content"]));
                        if !text.is_empty() {
                            let last = open(&mut messages, &["content", "tool_calls"]);
                            messages[last]["content"] = text.into();
                        }
                    }
                    _ => {
                        let content = parts(&item["content"]);
                        let empty = match &content {
                            Value::String(text) => text.is_empty(),
                            Value::Array(parts) => parts.is_empty(),
                            _ => true,
                        };
                        if !empty {
                            messages.push(json!({"role": role, "content": content}));
                        }
                    }
                }
            }
            "reasoning" => {
                let own = item["encrypted_content"].as_str();
                let own = own.and_then(|text| text.strip_prefix(THOUGHTS));
                let text = own.map_or_else(
                    || match texts(&item["content"]) {
                        text if text.is_empty() => texts(&item["summary"]),
                        text => text,
                    },
                    str::to_owned,
                );
                if !text.is_empty() {
                    let taken = ["reasoning_content", "content", "tool_calls"];
                    let last = open(&mut messages, &taken);
                    messages[last]["reasoning_content"] = text.into();
                }
            }
            "function_call" | "custom_tool_call" => {
                let name = item["name"].as_str();
                let name = name.ok_or_else(|| format!("input[{at}] is missing 'name'"))?;
                let arguments = if kind == "function_call" {
                    item["arguments"].as_str().unwrap_or("{}").to_owned()
                } else {
                    json!({"input": item["input"]}).to_string()
                };
                let last = open(&mut messages, &[]);
                let call = json!({
                    "id": item["call_id"],
                    "type": "function",
                    "function": {
                        "name": flat(item["namespace"].as_str(), name),
                        "arguments": arguments,
                    },
                });
                match messages[last]["tool_calls"].as_array_mut() {
                    Some(calls) => calls.push(call),
                    None => messages[last]["tool_calls"] = json!([call]),
                }
            }
            "function_call_output" | "custom_tool_call_output" => messages.push(json!({
                "role": "tool",
                "tool_call_id": item["call_id"],
                "content": given(&item["output"], sees),
            })),
            // Searches of the server of OpenAI, references to its memory and the like.
            _ => {}
        }
    }
    if !system.is_empty() {
        messages.insert(0, json!({"role": "system", "content": system.join("\n\n")}));
    }
    Ok(messages)
}

fn chat_request(
    request: &ResponsesRequest,
    items: &[Value],
    tools: &Tools,
    sees: bool,
) -> Result<ChatCompletionRequest, String> {
    let mut chat = json!({
        "model": request.model,
        "messages": messages(request.instructions.as_deref(), items, sees)?,
        "stream": request.stream,
        "max_completion_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "min_p": request.min_p,
        "seed": request.seed,
    });
    if !tools.list.is_empty() {
        chat["tools"] = tools.list.clone().into();
        chat["tool_choice"] = match &request.tool_choice {
            Some(Value::Object(choice)) if choice.get("name").is_some() => {
                let namespace = choice.get("namespace").and_then(Value::as_str);
                let name = choice["name"].as_str().unwrap_or_default();
                json!({"type": "function", "function": {"name": flat(namespace, name)}})
            }
            Some(choice @ Value::String(_)) => choice.clone(),
            _ => "auto".into(),
        };
    }
    if let Some(effort) = request
        .reasoning
        .as_ref()
        .and_then(|r| r["effort"].as_str())
    {
        chat["reasoning_effort"] = effort.into();
    }
    let format = request.text.as_ref().map(|text| &text["format"]);
    if let Some(format) = format.filter(|format| format.is_object()) {
        chat["response_format"] = if format["type"] == "json_schema" {
            let mut schema = format.as_object().cloned().unwrap_or_default();
            schema.remove("type");
            json!({"type": "json_schema", "json_schema": schema})
        } else {
            format.clone()
        };
    }
    serde_json::from_value(chat).map_err(|error| error.to_string())
}

/// Builds the response, and the events that tell about it.
struct Writer {
    response: Map<String, Value>,
    names: HashMap<String, Named>,
    /// Show thoughts as a summary, which clients display, or as what they are.
    summary: bool,
    sequence: usize,
    events: Vec<Value>,
    output: Vec<Value>,
    open: Option<(Part, String, String)>,
    /// The conversation before this response, if the next one may go on from here.
    keep: Option<(AppState, Vec<Value>)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Thoughts,
    Text,
}

impl Writer {
    fn new(request: &ResponsesRequest, model: String, names: HashMap<String, Named>) -> Self {
        let reasoning = request.reasoning.as_ref();
        let summary = reasoning.is_some_and(|reasoning| {
            let wanted = reasoning["summary"].as_str();
            wanted.is_some_and(|wanted| wanted != "none")
        });
        let response = json!({
            "id": new_id("resp_"),
            "object": "response",
            "created_at": unix_now(),
            "status": "in_progress",
            "error": null,
            "incomplete_details": null,
            "instructions": request.instructions,
            "max_output_tokens": request.max_output_tokens,
            "metadata": request.metadata.clone().unwrap_or_else(|| json!({})),
            "model": model,
            "output": [],
            "parallel_tool_calls": request.parallel_tool_calls.unwrap_or(true),
            "previous_response_id": request.previous_response_id,
            "reasoning": {
                "effort": reasoning.map(|reasoning| &reasoning["effort"]),
                "summary": reasoning.map(|reasoning| &reasoning["summary"]),
            },
            "store": request.store.unwrap_or(true),
            "temperature": request.temperature,
            "text": request.text.clone().unwrap_or_else(|| json!({"format": {"type": "text"}})),
            "tool_choice": request.tool_choice.clone().unwrap_or_else(|| "auto".into()),
            "tools": request.tools.clone().unwrap_or_default(),
            "top_p": request.top_p,
            "truncation": "disabled",
            "usage": null,
        });
        let Value::Object(response) = response else {
            unreachable!("made as an object");
        };
        Self {
            response,
            names,
            summary,
            sequence: 0,
            events: Vec::new(),
            output: Vec::new(),
            open: None,
            keep: None,
        }
    }

    fn event(&mut self, kind: &str, mut event: Value) {
        event["type"] = kind.into();
        event["sequence_number"] = self.sequence.into();
        self.sequence += 1;
        self.events.push(event);
    }

    fn begin(&mut self) {
        for kind in ["response.created", "response.in_progress"] {
            let response = Value::Object(self.response.clone());
            self.event(kind, json!({"response": response}));
        }
    }

    /// The names of the events for a part, its place and its empty form.
    fn part(&self, part: Part) -> (&'static str, &'static str, &'static str, Value) {
        match part {
            Part::Text => (
                "response.output_text",
                "response.content_part",
                "content_index",
                json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []}),
            ),
            Part::Thoughts if self.summary => (
                "response.reasoning_summary_text",
                "response.reasoning_summary_part",
                "summary_index",
                json!({"type": "summary_text", "text": ""}),
            ),
            Part::Thoughts => (
                "response.reasoning_text",
                "response.content_part",
                "content_index",
                json!({"type": "reasoning_text", "text": ""}),
            ),
        }
    }

    fn write(&mut self, part: Part, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.open.as_ref().is_some_and(|(open, _, _)| *open != part) {
            self.close();
        }
        let at = self.output.len();
        let (texts, whole, index, empty) = self.part(part);
        if self.open.is_none() {
            let (id, item) = match part {
                Part::Thoughts => {
                    let id = new_id("rs_");
                    let item = json!({"type": "reasoning", "id": id, "summary": []});
                    (id, item)
                }
                Part::Text => {
                    let id = new_id("msg_");
                    let item = json!({
                        "type": "message", "id": id, "status": "in_progress",
                        "role": "assistant", "content": [],
                    });
                    (id, item)
                }
            };
            self.event(
                "response.output_item.added",
                json!({"output_index": at, "item": item}),
            );
            let mut added = json!({"item_id": id, "output_index": at, "part": empty});
            added[index] = 0.into();
            self.event(&format!("{whole}.added"), added);
            self.open = Some((part, id, String::new()));
        }
        let Some((_, id, written)) = &mut self.open else {
            return;
        };
        written.push_str(text);
        let mut delta = json!({"item_id": id, "output_index": at, "delta": text});
        delta[index] = 0.into();
        self.event(&format!("{texts}.delta"), delta);
    }

    fn close(&mut self) {
        let Some((part, id, text)) = self.open.take() else {
            return;
        };
        let at = self.output.len();
        let (texts, whole, index, mut full) = self.part(part);
        let mut done = json!({"item_id": id, "output_index": at, "text": text});
        done[index] = 0.into();
        self.event(&format!("{texts}.done"), done);
        full["text"] = text.clone().into();
        let mut done = json!({"item_id": id, "output_index": at, "part": full});
        done[index] = 0.into();
        self.event(&format!("{whole}.done"), done);
        let item = match part {
            Part::Text => json!({
                "type": "message", "id": id, "status": "completed",
                "role": "assistant", "content": [full],
            }),
            Part::Thoughts => {
                let own = format!("{THOUGHTS}{text}");
                let mut item = json!({
                    "type": "reasoning", "id": id, "summary": [], "encrypted_content": own,
                });
                item[if self.summary { "summary" } else { "content" }] = json!([full]);
                item
            }
        };
        self.done(item);
    }

    /// `item` is complete.
    fn done(&mut self, item: Value) {
        let at = self.output.len();
        self.event(
            "response.output_item.done",
            json!({"output_index": at, "item": item}),
        );
        self.output.push(item);
    }

    fn call(&mut self, call: &ToolCall) {
        self.close();
        let at = self.output.len();
        let named = self
            .names
            .get(&call.name)
            .cloned()
            .unwrap_or_else(|| Named {
                name: call.name.clone(),
                namespace: None,
                custom: false,
            });
        let (kind, id, field, events) = if named.custom {
            let events = "response.custom_tool_call_input";
            ("custom_tool_call", new_id("ctc_"), "input", events)
        } else {
            let events = "response.function_call_arguments";
            ("function_call", new_id("fc_"), "arguments", events)
        };
        let whole = match call.input.get("input").and_then(Value::as_str) {
            Some(input) if named.custom => input.to_owned(),
            _ => call.arguments.clone(),
        };
        let mut item = json!({
            "type": kind, "id": id, "call_id": call.id, "name": named.name,
            "status": "in_progress",
        });
        item[field] = "".into();
        if let Some(namespace) = named.namespace {
            item["namespace"] = namespace.into();
        }
        self.event(
            "response.output_item.added",
            json!({"output_index": at, "item": item}),
        );
        let delta = json!({"item_id": id, "output_index": at, "delta": whole});
        self.event(&format!("{events}.delta"), delta);
        let mut done = json!({"item_id": id, "output_index": at});
        done[field] = whole.clone().into();
        self.event(&format!("{events}.done"), done);
        item[field] = whole.into();
        item["status"] = "completed".into();
        self.done(item);
    }

    fn end(&mut self, output: &GenerationOutput) {
        self.close();
        let cut = output.finish_reason == FinishReason::Length;
        if cut {
            self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        let status = if cut { "incomplete" } else { "completed" };
        self.response["status"] = status.into();
        self.response["usage"] = usage(&output.stats);
        self.response["output"] = self.output.clone().into();
        if let Some((state, mut items)) = self.keep.take() {
            items.extend(self.output.iter().cloned());
            let id = self.response["id"].as_str().unwrap_or_default();
            state.kept().put(id.to_owned(), items);
        }
        let response = Value::Object(self.response.clone());
        self.event(&format!("response.{status}"), json!({"response": response}));
    }

    fn fail(&mut self, code: &str, message: &str) {
        self.close();
        self.response["status"] = "failed".into();
        self.response["error"] = json!({"code": code, "message": message});
        self.response["output"] = self.output.clone().into();
        let response = Value::Object(self.response.clone());
        self.event("response.failed", json!({"response": response}));
    }

    fn take(&mut self) -> Vec<Result<Event, Infallible>> {
        let events = std::mem::take(&mut self.events).into_iter();
        let event = |event: Value| {
            let kind = event["type"].as_str().unwrap_or_default();
            Ok(Event::default().event(kind).data(event.to_string()))
        };
        events.map(event).collect()
    }
}

fn usage(stats: &GenerationStats) -> Value {
    json!({
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {"cached_tokens": stats.cached_prompt_tokens},
        "output_tokens": stats.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    })
}

/// Turns what the model writes into events, while it writes.
struct Streaming {
    writer: Writer,
    parser: Option<ToolStreamParser>,
    saw_content: bool,
}

impl Streaming {
    fn act(&mut self, actions: Vec<StreamAction>) {
        for action in actions {
            match action {
                StreamAction::Text(text) => self.writer.write(Part::Text, &text),
                StreamAction::Reasoning(text) => self.writer.write(Part::Thoughts, &text),
            }
        }
    }

    fn feed(&mut self, text: String) {
        self.saw_content = true;
        let actions = match &mut self.parser {
            Some(parser) => parser.feed(&text),
            None => vec![StreamAction::Text(text)],
        };
        self.act(actions);
    }

    fn take(&mut self, message: GenMessage) -> Vec<Result<Event, Infallible>> {
        match message {
            GenMessage::Event(StreamEvent::Delta { text, reasoning }) => {
                if reasoning {
                    self.writer.write(Part::Thoughts, &text);
                } else if !text.is_empty() {
                    self.feed(text);
                }
            }
            GenMessage::Event(_) => {}
            GenMessage::Finished(Ok(output)) => {
                if !self.saw_content && !output.content.is_empty() {
                    self.feed(output.content.clone());
                }
                if let Some(parser) = self.parser.take() {
                    let rest = parser.finish();
                    self.writer.write(Part::Thoughts, &rest.reasoning);
                    self.writer.write(Part::Text, &rest.text);
                    for call in &rest.calls {
                        self.writer.call(call);
                    }
                }
                self.writer.end(&output);
            }
            GenMessage::Finished(Err(error)) => {
                let (_, code, message) = classify_engine_error(&error);
                self.writer.fail(code, &message);
            }
        }
        self.writer.take()
    }
}

fn whole(mut writer: Writer, output: &GenerationOutput, parsed: Option<&ParsedToolCalls>) -> Value {
    let thoughts = openai::combined_reasoning(output, parsed);
    writer.write(Part::Thoughts, &thoughts);
    let text = parsed.map_or(output.content.as_str(), |parsed| parsed.text.as_str());
    writer.write(Part::Text, text);
    for call in parsed.into_iter().flat_map(|parsed| &parsed.calls) {
        writer.call(call);
    }
    writer.end(output);
    Value::Object(writer.response)
}

fn events(
    receiver: tokio::sync::mpsc::Receiver<GenMessage>,
    guard: CancelGuard,
    mut streaming: Streaming,
) -> Response {
    streaming.writer.begin();
    let first = stream::iter(streaming.writer.take());
    let rest = guarded_stream(receiver, guard)
        .flat_map(move |message| stream::iter(streaming.take(message)));
    // Clients end a connection on which they see no event for some minutes. A long prompt
    // or a long call of a tool can take that time on a slow computer.
    let alive = Event::default()
        .event("keepalive")
        .data(r#"{"type":"keepalive"}"#);
    let events = Sse::new(first.chain(rest)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .event(alive),
    );
    openai::uncached(events.into_response())
}

pub async fn responses(
    State(state): State<AppState>,
    Extension(id): Extension<RequestId>,
    payload: Result<Json<ResponsesRequest>, JsonRejection>,
) -> Response {
    let request = match payload {
        Ok(Json(request)) => request,
        Err(error) => return crate::common::json_rejection_response(error, false, &id),
    };
    if let Err(response) = openai::ensure_model(&state, request.model.as_deref(), &id) {
        return response;
    }
    let bad = |message: String| bad_request("invalid_request_error", message, &id);
    let mut items = match &request.previous_response_id {
        None => Vec::new(),
        Some(before) => match state.kept().get(before) {
            Some(items) => items.to_vec(),
            None => {
                let message =
                    "The response before is not known any more. Send the whole conversation.";
                return bad_request("previous_response_not_found", message, &id);
            }
        },
    };
    match &request.input {
        Value::String(text) => items.push(json!({"role": "user", "content": text})),
        Value::Array(new) => items.extend(new.iter().cloned()),
        _ => return bad("'input' must be a string or an array".to_owned()),
    }
    let tools = match Tools::read(request.tools.as_deref().unwrap_or_default()) {
        Ok(tools) => tools,
        Err(message) => return bad(message),
    };
    let sees = state.model_info().is_some_and(|info| info.vision.is_some());
    let chat = match chat_request(&request, &items, &tools, sees) {
        Ok(chat) => chat,
        Err(message) => return bad(message),
    };
    let prepared = match openai::prepare_chat(&state, &chat, &id) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    let mut writer = Writer::new(&request, state.model_alias(), tools.names);
    if request.store.unwrap_or(true) {
        writer.keep = Some((state.clone(), items));
    }
    let output = prepared.output.clone();
    let (receiver, guard) = match openai::begin_chat(&state, prepared, &id).await {
        Ok(started) => started,
        Err(response) => return response,
    };
    if request.stream.unwrap_or(false) {
        let streaming = Streaming {
            writer,
            parser: output.stream_parser("call_"),
            saw_content: false,
        };
        return events(receiver, guard, streaming);
    }
    match collect_generation(receiver, guard).await {
        Ok(generated) => {
            let parsed = output.parse(&generated.content, "call_");
            Json(whole(writer, &generated, parsed.as_ref())).into_response()
        }
        Err(error) => engine_error(&error, &id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(request: Value) -> ResponsesRequest {
        serde_json::from_value(request).unwrap()
    }

    #[test]
    fn a_conversation_of_codex_becomes_one_of_chat() {
        let items = json!([
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Rules."}]},
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "More."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List"}]},
            {"type": "reasoning", "summary": [], "encrypted_content": format!("{THOUGHTS}Hm.")},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I look."}]},
            {"type": "function_call", "call_id": "1", "name": "exec", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "custom_tool_call", "call_id": "2", "name": "apply_patch", "input": "*** Begin"},
            {"type": "function_call", "call_id": "3", "namespace": "goals", "name": "get", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "1", "output": "a.txt"},
            {"type": "custom_tool_call_output", "call_id": "2", "output": [
                {"type": "input_text", "text": "Done"}, {"type": "input_image", "image_url": "data:x"}]},
            {"type": "web_search_call", "id": "ws"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "So."}]},
        ]);
        let messages = messages(Some("Be brief."), items.as_array().unwrap(), false).unwrap();
        let roles: Vec<_> = messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            ["system", "user", "assistant", "tool", "tool", "assistant"]
        );
        assert_eq!(messages[0]["content"], "Be brief.\n\nRules.\n\nMore.");
        let said = &messages[2];
        assert_eq!(said["reasoning_content"], "Hm.");
        assert_eq!(said["content"], "I look.");
        assert_eq!(
            said["tool_calls"][1]["function"]["arguments"],
            r#"{"input":"*** Begin"}"#
        );
        assert_eq!(said["tool_calls"][2]["function"]["name"], "goals__get");
        let shown = &messages[4]["content"][1];
        assert!(shown["text"].as_str().unwrap().contains("cannot see"));
        assert_eq!(messages[5]["reasoning_content"], "So.");
    }

    #[test]
    fn tools_of_all_kinds_become_functions() {
        let tools = json!([
            {"type": "function", "name": "exec", "description": "Runs", "parameters": {"type": "object"}},
            {"type": "custom", "name": "apply_patch", "format": {"type": "grammar", "definition": "start: x"}},
            {"type": "namespace", "name": "goals", "tools": [{"type": "function", "name": "get"}]},
            {"type": "web_search"},
        ]);
        let tools = Tools::read(tools.as_array().unwrap()).unwrap();
        let names: Vec<_> = tools
            .list
            .iter()
            .map(|tool| &tool["function"]["name"])
            .collect();
        assert_eq!(names, ["exec", "apply_patch", "goals__get"]);
        assert!(tools.list[1]["function"]["description"]
            .as_str()
            .unwrap()
            .contains("start: x"));
        assert!(tools.names["apply_patch"].custom);
        assert_eq!(
            tools.names["goals__get"].namespace.as_deref(),
            Some("goals")
        );
        assert!(Tools::read(&[json!({"type": "function"})]).is_err());
    }

    #[test]
    fn schemas_and_choices_are_passed_on() {
        let request = read(json!({
            "input": "Hi", "max_output_tokens": 5, "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_schema", "name": "n", "schema": {"type": "object"}}},
            "tool_choice": {"type": "function", "name": "get"},
        }));
        let tools = json!({"type": "function", "name": "get"});
        let items = [json!({"role": "user", "content": "Hi"})];
        let tools = Tools::read(&[tools]).unwrap();
        let chat = chat_request(&request, &items, &tools, true).unwrap();
        assert_eq!(chat.max_completion_tokens, Some(5));
        assert_eq!(chat.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(chat.tool_choice.unwrap()["function"]["name"], "get");
        let format = chat.response_format.unwrap();
        assert_eq!(format["json_schema"]["schema"]["type"], "object");
        assert_eq!(format["json_schema"]["name"], "n");
    }

    #[test]
    fn events_tell_every_part_once() {
        let tools = json!([
            {"type": "namespace", "name": "goals", "tools": [{"type": "function", "name": "get"}]},
            {"type": "custom", "name": "patch"},
        ]);
        let names = Tools::read(tools.as_array().unwrap()).unwrap().names;
        let request = read(json!({"input": "Hi", "reasoning": {"summary": "auto"}}));
        let mut writer = Writer::new(&request, "loki".to_owned(), names);
        writer.begin();
        writer.write(Part::Thoughts, "Let me ");
        writer.write(Part::Thoughts, "see.");
        writer.write(Part::Text, "Yes");
        let call = |name: &str, input: Value| ToolCall {
            id: format!("call_{name}"),
            name: name.to_owned(),
            arguments: input.to_string(),
            input,
        };
        writer.call(&call("goals__get", json!({"a": 1})));
        writer.call(&call("patch", json!({"input": "*** Begin"})));
        let numbers = writer.events.iter().enumerate();
        assert!(numbers
            .clone()
            .all(|(at, event)| event["sequence_number"] == at));
        let kinds: Vec<_> = writer
            .events
            .iter()
            .map(|e| e["type"].as_str().unwrap())
            .collect();
        let added = kinds
            .iter()
            .filter(|kind| **kind == "response.output_item.added");
        assert_eq!(added.count(), 4);
        assert_eq!(kinds[4], "response.reasoning_summary_text.delta");
        assert_eq!(writer.output.len(), 4);
        assert_eq!(writer.output[0]["summary"][0]["text"], "Let me see.");
        let own = writer.output[0]["encrypted_content"].as_str().unwrap();
        assert_eq!(own, format!("{THOUGHTS}Let me see."));
        assert_eq!(writer.output[1]["content"][0]["text"], "Yes");
        assert_eq!(writer.output[2]["namespace"], "goals");
        assert_eq!(writer.output[2]["name"], "get");
        assert_eq!(writer.output[2]["arguments"], r#"{"a":1}"#);
        assert_eq!(writer.output[3]["type"], "custom_tool_call");
        assert_eq!(writer.output[3]["input"], "*** Begin");
    }

    #[test]
    fn only_the_latest_conversations_are_kept() {
        let kept = Kept::default();
        for id in 0..=Kept::MOST {
            kept.put(id.to_string(), vec![json!(id)]);
        }
        assert!(kept.get("0").is_none());
        assert_eq!(kept.get("5").unwrap()[0], 5);
    }
}
