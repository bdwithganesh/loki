//! The interface of Google's Gemini models: `/v1beta/models/{model}:generateContent`,
//! `:streamGenerateContent` and `:countTokens`.
//!
//! A request is turned into one for `/v1/chat/completions`. Clients name several models of
//! Google for small tasks of their own, and the model of this server answers all of them.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::time::Duration;

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, Json, Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::stream::{self, StreamExt};
use loki_agent::tools::{base64, from_base64};
use loki_engine::{FinishReason, GenerationOutput, GenerationStats, StreamEvent};
use serde_json::{json, Map, Value};

use crate::common::classify_engine_error;
use crate::openai::{self, ChatCompletionRequest};
use crate::state::{AppState, RequestId};
use crate::stream::{collect_generation, guarded_stream, GenMessage};
use crate::tools::{StreamAction, ToolCall, ToolStreamParser};

/// Begins a signature. Clients return it unchanged with the call it came with, and it holds
/// what the model thought before that call, so that this is not lost between two steps.
const THOUGHTS: &str = "loki-thoughts.v1:";

/// A connection without a sign of life for some minutes is given up by clients.
const ALIVE: Duration = Duration::from_secs(5);

/// A field by its name in JSON. Both spellings are allowed: `topP` and `top_p`.
fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    if let Some(found) = value.get(name) {
        return found;
    }
    let mut snake = String::new();
    for c in name.chars() {
        if c.is_ascii_uppercase() {
            snake.push('_');
        }
        snake.push(c.to_ascii_lowercase());
    }
    value.get(&snake).unwrap_or(&Value::Null)
}

/// One or several, as clients send it.
fn list(value: &Value) -> &[Value] {
    match value {
        Value::Array(list) => list,
        Value::Null => &[],
        one => std::slice::from_ref(one),
    }
}

/// A schema with the names of types in small letters, as everywhere else.
fn schema(value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            let fields = fields.iter().filter(|(name, _)| {
                // Hints of Google that no other knows.
                !matches!(name.as_str(), "propertyOrdering" | "property_ordering")
            });
            let fields = fields.map(|(name, value)| {
                let value = match value {
                    Value::String(kind) if name == "type" => kind.to_lowercase().into(),
                    other => schema(other),
                };
                (name.clone(), value)
            });
            Value::Object(fields.collect())
        }
        Value::Array(list) => list.iter().map(schema).collect(),
        other => other.clone(),
    }
}

/// A part of a message that is not text, for `/v1/chat/completions`.
fn media(part: &Value, sees: bool) -> Option<Value> {
    let data = field(part, "inlineData");
    let kind = |data: &Value| {
        let kind = field(data, "mimeType").as_str().unwrap_or("unknown kind");
        kind.to_owned()
    };
    let note = |text: String| Some(json!({"type": "text", "text": text}));
    if data.is_object() {
        let (kind, content) = (kind(data), data["data"].as_str().unwrap_or_default());
        return if kind.starts_with("image/") && sees {
            let url = format!("data:{kind};base64,{content}");
            Some(json!({"type": "image_url", "image_url": {"url": url}}))
        } else if kind.starts_with("image/") {
            note("[A picture. This model cannot see pictures.]".to_owned())
        } else if kind.starts_with("text/") || kind == "application/json" {
            note(String::from_utf8_lossy(&from_base64(content)?).into_owned())
        } else {
            note(format!(
                "[A file of the kind {kind}, which cannot be read.]"
            ))
        };
    }
    let file = field(part, "fileData");
    file.is_object().then(|| {
        let text = format!(
            "[A file of the kind {} that is not here: {}]",
            kind(file),
            field(file, "fileUri").as_str().unwrap_or_default()
        );
        json!({"type": "text", "text": text})
    })
}

/// What a tool has given, as text.
fn given(response: &Value) -> String {
    if let Some([(name, Value::String(text))]) = response
        .as_object()
        .map(|fields| fields.iter().collect::<Vec<_>>())
        .as_deref()
    {
        match name.as_str() {
            "output" | "result" | "content" => return text.clone(),
            "error" => return format!("Error: {text}"),
            _ => {}
        }
    }
    match response {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// The conversation as messages of `/v1/chat/completions`.
fn messages(request: &Value, sees: bool) -> Vec<Value> {
    let mut messages = Vec::new();
    let system = field(request, "systemInstruction");
    let parts = list(&system["parts"]).iter();
    let texts: Vec<&str> = parts.filter_map(|part| part["text"].as_str()).collect();
    let system = system.as_str().map_or(texts.join("\n\n"), str::to_owned);
    if !system.trim().is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    // Calls without a result, for results that name only the function.
    let mut open: VecDeque<(String, String)> = VecDeque::new();
    let mut count = 0;
    for content in list(&request["contents"]) {
        let parts = match content {
            Value::String(_) => std::slice::from_ref(content),
            content => list(&content["parts"]),
        };
        if content["role"] == "model" {
            let (mut text, mut thoughts, mut signed) = (String::new(), String::new(), None);
            let mut calls = Vec::new();
            for part in parts {
                let call = field(part, "functionCall");
                if call.is_object() {
                    count += 1;
                    let id = call["id"].as_str().filter(|id| !id.is_empty());
                    let id = id.map_or_else(|| format!("call_{count}"), str::to_owned);
                    let name = call["name"].as_str().unwrap_or_default();
                    open.push_back((id.clone(), name.to_owned()));
                    let arguments = match &call["args"] {
                        Value::Null => "{}".to_owned(),
                        given => given.to_string(),
                    };
                    calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }));
                    signed = signed.or_else(|| {
                        let own = from_base64(field(part, "thoughtSignature").as_str()?)?;
                        let own = String::from_utf8(own).ok()?;
                        own.strip_prefix(THOUGHTS).map(str::to_owned)
                    });
                } else if let Some(said) = part["text"].as_str() {
                    if part["thought"] == true {
                        thoughts.push_str(said);
                    } else {
                        text.push_str(said);
                    }
                }
            }
            let thoughts = signed.unwrap_or(thoughts);
            let mut message = json!({"role": "assistant", "content": text});
            if !thoughts.is_empty() {
                message["reasoning_content"] = thoughts.into();
            }
            if !calls.is_empty() {
                message["tool_calls"] = calls.into();
            } else if text.is_empty() {
                continue;
            }
            messages.push(message);
            continue;
        }
        let mut said: Vec<Value> = Vec::new();
        for part in parts {
            let result = field(part, "functionResponse");
            if result.is_object() {
                let (id, name) = (result["id"].as_str(), result["name"].as_str());
                let place = open.iter().position(|(call, function)| match id {
                    Some(id) if !id.is_empty() => call == id,
                    _ => Some(function.as_str()) == name,
                });
                let id = place
                    .and_then(|at| open.remove(at))
                    .map(|(call, _)| call)
                    .or_else(|| id.map(str::to_owned))
                    .unwrap_or_default();
                let text = given(&result["response"]);
                let shown: Vec<Value> = list(&result["parts"])
                    .iter()
                    .filter_map(|part| media(part, sees))
                    .collect();
                let content = if shown.is_empty() {
                    Value::from(text)
                } else {
                    let text = json!({"type": "text", "text": text});
                    std::iter::once(text).chain(shown).collect()
                };
                messages.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
            } else if let Some(text) = part.as_str().or_else(|| part["text"].as_str()) {
                said.push(json!({"type": "text", "text": text}));
            } else {
                said.extend(media(part, sees));
            }
        }
        if !said.is_empty() {
            messages.push(json!({"role": "user", "content": said}));
        }
    }
    messages
}

/// How much the model may think, in the words of `/v1/chat/completions`.
fn effort(thinking: &Value) -> Option<&'static str> {
    match field(thinking, "thinkingLevel").as_str() {
        Some("MINIMAL" | "minimal") => return Some("none"),
        Some("LOW" | "low") => return Some("low"),
        Some("MEDIUM" | "medium") => return Some("medium"),
        Some("HIGH" | "high" | "XHIGH" | "xhigh") => return Some("high"),
        _ => {}
    }
    match field(thinking, "thinkingBudget").as_i64()? {
        0 => Some("none"),
        1..=2048 => Some("low"),
        2049..=8192 => Some("medium"),
        8193.. => Some("high"),
        // The model decides.
        _ => None,
    }
}

fn chat_request(request: &Value, sees: bool) -> Result<ChatCompletionRequest, String> {
    if !request["contents"].is_array() && !request["contents"].is_object() {
        return Err("'contents' must be an array".to_owned());
    }
    let settings = field(request, "generationConfig");
    if field(settings, "candidateCount").as_u64().unwrap_or(1) > 1 {
        return Err("'candidateCount' must be 1: this server gives one answer".to_owned());
    }
    let mut chat = json!({
        "messages": messages(request, sees),
        "max_completion_tokens": field(settings, "maxOutputTokens"),
        "temperature": settings["temperature"],
        "top_p": field(settings, "topP"),
        "top_k": field(settings, "topK").as_f64().map(|most| most as i64),
        "seed": settings["seed"],
        "presence_penalty": field(settings, "presencePenalty"),
        "frequency_penalty": field(settings, "frequencyPenalty"),
        "reasoning_effort": effort(field(settings, "thinkingConfig")),
    });
    let stops = list(field(settings, "stopSequences"));
    if !stops.is_empty() {
        chat["stop"] = stops.into();
    }
    let tools: Vec<Value> = list(&request["tools"])
        .iter()
        .flat_map(|tool| list(field(tool, "functionDeclarations")))
        .map(|tool| {
            let parameters = match field(tool, "parametersJsonSchema") {
                Value::Null => schema(&tool["parameters"]),
                given => given.clone(),
            };
            let mut function = json!({"name": tool["name"], "description": tool["description"]});
            if parameters.is_object() {
                function["parameters"] = parameters;
            }
            json!({"type": "function", "function": function})
        })
        .collect();
    let given = list(&request["tools"]);
    if tools.is_empty() && !given.is_empty() {
        // An answer without the search that was asked for would be made up.
        let named = given.iter().filter_map(Value::as_object);
        let named: Vec<_> = named.flat_map(Map::keys).map(String::as_str).collect();
        if named
            .iter()
            .any(|name| !matches!(*name, "functionDeclarations" | "function_declarations"))
        {
            let named = named.join(", ");
            return Err(format!(
                "'tools': only servers of Google have {named}. This one knows functionDeclarations."
            ));
        }
    }
    if !tools.is_empty() {
        let calling = field(field(request, "toolConfig"), "functionCallingConfig");
        let allowed = list(field(calling, "allowedFunctionNames"));
        let mode = calling["mode"].as_str().unwrap_or("AUTO").to_uppercase();
        chat["tools"] = tools.into();
        chat["tool_choice"] = match (mode.as_str(), allowed) {
            ("NONE", _) => "none".into(),
            ("ANY", [only]) => json!({"type": "function", "function": {"name": only}}),
            ("ANY", _) => "required".into(),
            _ => "auto".into(),
        };
    }
    let wanted = match field(settings, "responseJsonSchema") {
        Value::Null => schema(field(settings, "responseSchema")),
        given => given.clone(),
    };
    if field(settings, "responseMimeType") == "application/json" {
        chat["response_format"] = match wanted {
            Value::Object(_) => {
                json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": wanted}})
            }
            _ => json!({"type": "json_object"}),
        };
    }
    serde_json::from_value(chat).map_err(|error| error.to_string())
}

/// Writes the answer in pieces.
struct Writer {
    id: String,
    model: String,
    /// Whether the client wants to see what the model thinks.
    shows_thoughts: bool,
    /// Thoughts that no call has taken along yet.
    thoughts: String,
}

impl Writer {
    fn new(request: &Value, model: String, id: &RequestId) -> Self {
        let thinking = field(field(request, "generationConfig"), "thinkingConfig");
        Self {
            id: id.0.clone(),
            model,
            shows_thoughts: *field(thinking, "includeThoughts") == true,
            thoughts: String::new(),
        }
    }

    fn answer(&self, parts: Vec<Value>) -> Value {
        json!({
            "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}],
            "modelVersion": self.model,
            "responseId": self.id,
        })
    }

    fn think(&mut self, text: &str) -> Option<Value> {
        self.thoughts.push_str(text);
        let shown = self.shows_thoughts && !text.is_empty();
        shown.then(|| json!({"text": text, "thought": true}))
    }

    fn call(&mut self, call: &ToolCall) -> Value {
        let mut part = json!({"functionCall": {
            "id": call.id,
            "name": call.name,
            "args": call.input,
        }});
        let thoughts = std::mem::take(&mut self.thoughts);
        if !thoughts.trim().is_empty() {
            let signature = format!("{THOUGHTS}{thoughts}");
            part["thoughtSignature"] = base64(signature.as_bytes()).into();
        }
        part
    }

    /// The last piece, with why it ended and how much there was.
    fn end(&self, parts: Vec<Value>, output: &GenerationOutput) -> Value {
        let mut answer = self.answer(parts);
        answer["candidates"][0]["finishReason"] = match output.finish_reason {
            FinishReason::Length => "MAX_TOKENS",
            FinishReason::Stop | FinishReason::Cancelled => "STOP",
        }
        .into();
        answer["usageMetadata"] = usage(&output.stats);
        answer
    }
}

fn usage(stats: &GenerationStats) -> Value {
    json!({
        "promptTokenCount": stats.prompt_tokens,
        "cachedContentTokenCount": stats.cached_prompt_tokens,
        "candidatesTokenCount": stats.completion_tokens,
        "totalTokenCount": stats.prompt_tokens + stats.completion_tokens,
    })
}

struct Streaming {
    writer: Writer,
    parser: Option<ToolStreamParser>,
    saw_content: bool,
}

impl Streaming {
    fn act(&mut self, actions: Vec<StreamAction>) -> Vec<Value> {
        let part = |action| match action {
            StreamAction::Text(text) if text.is_empty() => None,
            StreamAction::Text(text) => Some(json!({"text": text})),
            StreamAction::Reasoning(text) => self.writer.think(&text),
        };
        actions.into_iter().filter_map(part).collect()
    }

    fn feed(&mut self, text: String) -> Vec<Value> {
        self.saw_content = true;
        let actions = match &mut self.parser {
            Some(parser) => parser.feed(&text),
            None => vec![StreamAction::Text(text)],
        };
        self.act(actions)
    }

    /// What goes to the client for a message of the engine, or why there is no answer.
    fn take(&mut self, message: GenMessage) -> Option<Result<Value, Value>> {
        match message {
            GenMessage::Event(StreamEvent::Delta { text, reasoning }) => {
                let parts = if reasoning {
                    self.writer.think(&text).into_iter().collect()
                } else if text.is_empty() {
                    return None;
                } else {
                    self.feed(text)
                };
                if parts.is_empty() {
                    return None;
                }
                Some(Ok(self.writer.answer(parts)))
            }
            GenMessage::Event(_) => None,
            GenMessage::Finished(Ok(output)) => {
                let mut parts = Vec::new();
                if !self.saw_content && !output.content.is_empty() {
                    parts = self.feed(output.content.clone());
                }
                if let Some(parser) = self.parser.take() {
                    let rest = parser.finish();
                    parts.extend(self.writer.think(&rest.reasoning));
                    if !rest.text.is_empty() {
                        parts.push(json!({"text": rest.text}));
                    }
                    parts.extend(rest.calls.iter().map(|call| self.writer.call(call)));
                }
                Some(Ok(self.writer.end(parts, &output)))
            }
            GenMessage::Finished(Err(error)) => {
                let (status, _, message) = classify_engine_error(&error);
                Some(Err(problem(status, &message)))
            }
        }
    }
}

/// An error as Google describes it.
fn problem(status: StatusCode, message: &str) -> Value {
    let name = match status.as_u16() {
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        400..=499 => "INVALID_ARGUMENT",
        503 => "UNAVAILABLE",
        _ => "INTERNAL",
    };
    json!({"error": {"code": status.as_u16(), "message": message, "status": name}})
}

fn refuse(status: StatusCode, message: &str) -> Response {
    (status, Json(problem(status, message))).into_response()
}

/// The same error in the words of Google.
async fn translated(response: Response) -> Response {
    let (head, body) = response.into_parts();
    let body = to_bytes(body, 1 << 20).await.unwrap_or_default();
    let body: Value = serde_json::from_slice(&body).unwrap_or_default();
    let message = body["error"]["message"].as_str().unwrap_or("Unknown error");
    let mut response = refuse(head.status, message);
    if let Some(wait) = head.headers.get(header::RETRY_AFTER) {
        let headers = response.headers_mut();
        headers.insert(header::RETRY_AFTER, wait.clone());
    }
    response
}

/// `POST /v1beta/models/{model}:{method}`
pub async fn call(
    State(state): State<AppState>,
    Extension(id): Extension<RequestId>,
    Path(target): Path<String>,
    Query(options): Query<HashMap<String, String>>,
    payload: Result<Json<Value>, JsonRejection>,
) -> Response {
    let method = target.rsplit_once(':').map_or("", |(_, method)| method);
    let mut request = match payload {
        Ok(Json(request)) => request,
        Err(error) => {
            return translated(crate::common::json_rejection_response(error, false, &id)).await
        }
    };
    let stream = match method {
        "generateContent" | "countTokens" => false,
        "streamGenerateContent" => true,
        _ => {
            let message = format!(
                "'{method}' is not supported. This server knows generateContent, \
                 streamGenerateContent and countTokens."
            );
            return refuse(StatusCode::NOT_FOUND, &message);
        }
    };
    if method == "countTokens" {
        if let whole @ Value::Object(_) = field(&request, "generateContentRequest").clone() {
            request = whole;
        }
    }
    let sees = state.model_info().is_some_and(|info| info.vision.is_some());
    let chat = match chat_request(&request, sees) {
        Ok(chat) => chat,
        Err(message) => return refuse(StatusCode::BAD_REQUEST, &message),
    };
    let prepared = match openai::prepare_chat(&state, &chat, &id) {
        Ok(prepared) => prepared,
        Err(response) => return translated(response).await,
    };
    if method == "countTokens" {
        return Json(json!({"totalTokens": prepared.prompt_tokens()})).into_response();
    }
    let mut writer = Writer::new(&request, state.model_alias(), &id);
    let output = prepared.output.clone();
    let (receiver, guard) = match openai::begin_chat(&state, prepared, &id).await {
        Ok(started) => started,
        Err(response) => return translated(response).await,
    };
    if stream {
        let mut streaming = Streaming {
            writer,
            parser: output.stream_parser("call_"),
            saw_content: false,
        };
        let pieces = guarded_stream(receiver, guard)
            .filter_map(move |message| std::future::ready(streaming.take(message)));
        return if options.get("alt").is_some_and(|alt| alt == "sse") {
            let event = |piece: Result<Value, Value>| match piece {
                Ok(answer) => format!("data: {answer}\n\n"),
                // The library of Google looks for an error in this form.
                Err(problem) => problem.to_string(),
            };
            written(pieces.map(event), "text/event-stream", ALIVE)
        } else {
            // One array, whose parts come as they are written.
            let mut begin = "[";
            let part = move |piece: Result<Value, Value>| {
                let (Ok(part) | Err(part)) = piece;
                format!("{}{part}\n", std::mem::replace(&mut begin, ","))
            };
            let end = stream::once(async { "]".to_owned() });
            written(pieces.map(part).chain(end), "application/json", ALIVE)
        };
    }
    match collect_generation(receiver, guard).await {
        Ok(generated) => {
            let parsed = output.parse(&generated.content, "call_");
            let thoughts = openai::combined_reasoning(&generated, parsed.as_ref());
            let mut parts: Vec<Value> = writer.think(&thoughts).into_iter().collect();
            let text = parsed.as_ref().map_or(&generated.content, |all| &all.text);
            let calls = parsed.iter().flat_map(|parsed| &parsed.calls);
            let calls: Vec<Value> = calls.map(|call| writer.call(call)).collect();
            if !text.is_empty() || calls.is_empty() {
                parts.push(json!({"text": text}));
            }
            parts.extend(calls);
            Json(writer.end(parts, &generated)).into_response()
        }
        Err(error) => {
            let (status, _, message) = classify_engine_error(&error);
            refuse(status, &message)
        }
    }
}

/// The answer in pieces. The library of Google cannot read comments between events, which others
/// use as a sign of life, but it skips empty lines.
fn written(
    pieces: impl futures_util::Stream<Item = String> + Send + 'static,
    kind: &'static str,
    alive: Duration,
) -> Response {
    let pieces = stream::unfold(Box::pin(pieces), move |mut pieces| async move {
        let next = tokio::time::timeout(alive, pieces.next()).await;
        let piece = next.unwrap_or_else(|_| Some("\n".to_owned()))?;
        Some((Ok::<_, Infallible>(Bytes::from(piece)), pieces))
    });
    let mut response = openai::uncached(Body::from_stream(pieces).into_response());
    let kind = HeaderValue::from_static(kind);
    response.headers_mut().insert(header::CONTENT_TYPE, kind);
    response
}

fn about(state: &AppState) -> Value {
    let mut about = Map::new();
    let name = state.model_alias();
    about.insert("name".to_owned(), format!("models/{name}").into());
    about.insert("displayName".to_owned(), name.into());
    if let Some(info) = state.model_info() {
        about.insert("inputTokenLimit".to_owned(), info.context_capacity.into());
        about.insert("outputTokenLimit".to_owned(), info.context_capacity.into());
    }
    let methods = json!(["generateContent", "countTokens"]);
    about.insert("supportedGenerationMethods".to_owned(), methods);
    about.into()
}

/// `GET /v1beta/models`
pub async fn models(State(state): State<AppState>) -> Response {
    Json(json!({"models": [about(&state)]})).into_response()
}

/// `GET /v1beta/models/{model}`: the one that answers, whatever it is called.
pub async fn model(State(state): State<AppState>, Path(_): Path<String>) -> Response {
    Json(about(&state)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_of_gemini_becomes_one_of_chat() {
        let signature = base64(format!("{THOUGHTS}I need the list.").as_bytes());
        let request = json!({
            "systemInstruction": {"role": "user", "parts": [{"text": "Be brief."}, {"text": "Rules."}]},
            "contents": [
                {"role": "user", "parts": [
                    {"text": "What is here?"},
                    {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                    {"inline_data": {"mime_type": "text/plain", "data": base64("Größe".as_bytes())}},
                ]},
                {"role": "model", "parts": [
                    {"text": "Hm.", "thought": true},
                    {"text": "I look."},
                    {"functionCall": {"name": "ls", "args": {"dir": "."}}, "thoughtSignature": signature},
                    {"functionCall": {"name": "ls", "args": {"dir": "src"}}},
                    {"functionCall": {"id": "own", "name": "read"}, "thoughtSignature": "bm90IG91cnM="},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"id": "own", "name": "read", "response": {"error": "no file"}}},
                    {"functionResponse": {"name": "ls", "response": {"output": "a.txt"}}},
                    {"functionResponse": {"name": "ls", "response": {"files": 2}}},
                    {"text": "Go on."},
                ]},
                {"role": "model", "parts": [{"text": "", "thought": true}]},
            ],
        });
        let messages = messages(&request, false);
        let roles = messages.iter().map(|m| m["role"].as_str().unwrap());
        assert_eq!(
            roles.collect::<Vec<_>>(),
            [
                "system",
                "user",
                "assistant",
                "tool",
                "tool",
                "tool",
                "user"
            ]
        );
        assert_eq!(messages[0]["content"], "Be brief.\n\nRules.");
        let shown = &messages[1]["content"];
        assert!(shown[1]["text"].as_str().unwrap().contains("cannot see"));
        assert_eq!(shown[2]["text"], "Größe");
        let said = &messages[2];
        assert_eq!(said["reasoning_content"], "I need the list.");
        assert_eq!(said["content"], "I look.");
        assert_eq!(
            said["tool_calls"][0]["function"]["arguments"],
            r#"{"dir":"."}"#
        );
        // Results find their calls by the id, or by the name in the same order.
        let results = messages[3..6]
            .iter()
            .map(|result| (&result["tool_call_id"], &result["content"]));
        assert_eq!(
            results.collect::<Vec<_>>(),
            [
                (&json!("own"), &json!("Error: no file")),
                (&json!("call_1"), &json!("a.txt")),
                (&json!("call_2"), &json!(r#"{"files":2}"#)),
            ]
        );
    }

    #[test]
    fn settings_tools_and_schemas_are_passed_on() {
        let request = json!({
            "contents": [{"parts": [{"text": "Hi"}]}],
            "tools": [
                {"googleSearch": {}},
                {"functionDeclarations": [
                    {"name": "ls", "description": "Lists", "parameters": {
                        "type": "OBJECT", "properties": {"type": {"type": "STRING"}}}},
                    {"name": "now", "description": "Time", "parametersJsonSchema": {"type": "object"}},
                ]},
            ],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["ls"]}},
            "generationConfig": {
                "maxOutputTokens": 50, "topK": 40.0, "top_p": 0.5, "stopSequences": ["END"],
                "thinkingConfig": {"thinkingBudget": 0},
                "responseMimeType": "application/json",
                "responseSchema": {"type": "ARRAY", "items": {"type": "INTEGER"}, "propertyOrdering": []},
            },
        });
        let chat = chat_request(&request, true).unwrap();
        let tools = chat.tools.unwrap();
        assert_eq!(tools.as_array().unwrap().len(), 2);
        let parameters = &tools[0]["function"]["parameters"];
        assert_eq!(parameters["properties"]["type"]["type"], "string");
        assert_eq!(chat.tool_choice.unwrap()["function"]["name"], "ls");
        assert_eq!(
            (chat.max_completion_tokens, chat.top_k),
            (Some(50), Some(40))
        );
        assert_eq!(chat.top_p, Some(0.5));
        assert_eq!(chat.reasoning_effort.as_deref(), Some("none"));
        let format = chat.response_format.unwrap();
        assert_eq!(
            format["json_schema"]["schema"],
            json!({"type": "array", "items": {"type": "integer"}})
        );
        assert!(chat_request(&json!({"contents": "Hi"}), true).is_err());
        let search = json!({"contents": [], "tools": [{"googleSearch": {}}]});
        assert!(chat_request(&search, true)
            .unwrap_err()
            .contains("googleSearch"));
        let two = json!({"contents": [], "generationConfig": {"candidateCount": 2}});
        assert!(chat_request(&two, true).is_err());
    }

    #[test]
    fn thoughts_travel_with_the_call_that_follows_them() {
        let request = json!({"generationConfig": {"thinkingConfig": {"includeThoughts": true}}});
        let mut writer = Writer::new(&request, "loki".to_owned(), &RequestId("r1".to_owned()));
        assert_eq!(writer.think("Let me see.").unwrap()["thought"], true);
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "ls".to_owned(),
            arguments: "{}".to_owned(),
            input: json!({}),
        };
        let (first, second) = (writer.call(&call), writer.call(&call));
        assert!(second.get("thoughtSignature").is_none());
        let history = json!({"contents": [{"role": "model", "parts": [first, second]}]});
        let message = &messages(&history, false)[0];
        assert_eq!(message["reasoning_content"], "Let me see.");
        assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
        let mut quiet = Writer::new(&json!({}), "loki".to_owned(), &RequestId("r2".to_owned()));
        assert!(quiet.think("Hm.").is_none());
    }

    #[tokio::test]
    async fn a_long_wait_is_filled_with_empty_lines() {
        let slow = stream::once(async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            "data: {}\n\n".to_owned()
        });
        let response = written(slow, "text/event-stream", Duration::from_millis(200));
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        let body = to_bytes(response.into_body(), 1000).await.unwrap();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(body.starts_with('\n') && body.trim_start() == "data: {}\n\n");
    }
}
