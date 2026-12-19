//! Anthropic-compatible `/v1/messages` and `/v1/messages/count_tokens`.

use std::convert::Infallible;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, Json, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream::{self, StreamExt};
use loki_engine::{
    ChatMessage, ChatOptions, Engine, EngineError, FinishReason, GenerateRequest, GenerationOutput,
    SamplingParams, StreamEvent,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::common::{classify_engine_error, new_id};
use crate::openai::apply_common_sampling;
use crate::state::{anthropic_error, AppState, RequestId};
use crate::stream::{collect_generation, guarded_stream, spawn_generation, GenMessage};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnthropicMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub output_config: Option<Value>,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub service_tier: Option<String>,
}

fn anthropic_bad(msg: impl Into<String>, rid: &RequestId) -> Response {
    anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg, rid)
}

fn engine_anthropic_error(err: &EngineError, rid: &RequestId) -> Response {
    let (status, _code, msg) = classify_engine_error(err);
    let kind = match status.as_u16() {
        400 | 404 | 409 | 413 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    };
    anthropic_error(status, kind, msg, rid)
}

fn extract_text_blocks(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut out = String::new();
            for (idx, block) in blocks.iter().enumerate() {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| format!("{what}[{idx}] text block is missing 'text'"))?;
                        out.push_str(text);
                    }
                    "image" => {
                        return Err(format!(
                            "{what}[{idx}]: image input is not supported by this build"
                        ))
                    }
                    "" => return Err(format!("{what}[{idx}] is missing a 'type' field")),
                    other => {
                        return Err(format!(
                            "{what}[{idx}]: unsupported content block type '{other}'"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => Err(format!(
            "{what} must be a string or an array of content blocks"
        )),
    }
}

fn extract_tool_result_content(value: Option<&Value>) -> Result<String, String> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(blocks)) => {
            let mut out = String::new();
            for (idx, block) in blocks.iter().enumerate() {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let text = block.get("text").and_then(Value::as_str).ok_or_else(|| {
                            format!("tool_result[{idx}] text block missing 'text'")
                        })?;
                        out.push_str(text);
                    }
                    Some("image") => {
                        return Err(
                            "image content in tool_result is not supported by this build".into(),
                        )
                    }
                    _ => return Err(format!("unsupported content block in tool_result[{idx}]")),
                }
            }
            Ok(out)
        }
        Some(_) => Err("tool_result content must be a string or an array of blocks".to_string()),
    }
}

fn convert_anthropic_messages(req: &MessagesRequest) -> Result<Vec<ChatMessage>, String> {
    if req.messages.is_empty() {
        return Err("'messages' must contain at least one message".to_string());
    }
    let mut out: Vec<ChatMessage> = Vec::new();
    if let Some(system) = &req.system {
        let text = extract_text_blocks(system, "system")?;
        if !text.is_empty() {
            out.push(ChatMessage::new("system", text));
        }
    }
    for (idx, m) in req.messages.iter().enumerate() {
        let role = m.role.trim().to_ascii_lowercase();
        let content_value = m.content.as_ref().unwrap_or(&Value::Null);
        match role.as_str() {
            "system" => {
                let text = extract_text_blocks(content_value, &format!("messages[{idx}].content"))?;
                out.push(ChatMessage::new("system", text));
            }
            "user" => {
                match content_value {
                    Value::String(s) => out.push(ChatMessage::new("user", s.clone())),
                    Value::Array(blocks) => {
                        let mut tool_msgs = Vec::new();
                        let mut text = String::new();
                        for (bi, block) in blocks.iter().enumerate() {
                            let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
                            match kind {
                                "text" => {
                                    let t = block.get("text").and_then(Value::as_str).ok_or_else(
                                        || format!("messages[{idx}].content[{bi}] missing 'text'"),
                                    )?;
                                    text.push_str(t);
                                }
                                "tool_result" => {
                                    let tool_use_id = block
                                        .get("tool_use_id")
                                        .and_then(Value::as_str)
                                        .ok_or_else(|| {
                                            format!(
                                                "messages[{idx}].content[{bi}] tool_result missing 'tool_use_id'"
                                            )
                                        })?;
                                    let result_text =
                                        extract_tool_result_content(block.get("content"))?;
                                    tool_msgs.push(ChatMessage {
                                        role: "tool".to_string(),
                                        content: result_text,
                                        name: None,
                                        reasoning_content: None,
                                        tool_calls: None,
                                        tool_call_id: Some(tool_use_id.to_string()),
                                    });
                                }
                                "image" => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}]: image input is not supported by this build"
                                    ))
                                }
                                "" => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}] is missing a 'type' field"
                                    ))
                                }
                                other => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}]: unsupported content block type '{other}'"
                                    ))
                                }
                            }
                        }
                        out.extend(tool_msgs);
                        if !text.is_empty() || blocks.is_empty() {
                            out.push(ChatMessage::new("user", text));
                        }
                    }
                    Value::Null => out.push(ChatMessage::new("user", String::new())),
                    _ => {
                        return Err(format!(
                            "messages[{idx}].content must be a string or an array of blocks"
                        ))
                    }
                }
            }
            "assistant" => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                match content_value {
                    Value::String(s) => text.push_str(s),
                    Value::Array(blocks) => {
                        for (bi, block) in blocks.iter().enumerate() {
                            let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
                            match kind {
                                "text" => {
                                    let t = block.get("text").and_then(Value::as_str).ok_or_else(
                                        || format!("messages[{idx}].content[{bi}] missing 'text'"),
                                    )?;
                                    text.push_str(t);
                                }
                                "thinking" => {
                                    if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                                        reasoning.push_str(t);
                                    }
                                }
                                "redacted_thinking" => {}
                                "tool_use" => {
                                    let id = block
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("toolu_loki");
                                    let name = block
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .ok_or_else(|| {
                                            format!(
                                                "messages[{idx}].content[{bi}] tool_use missing 'name'"
                                            )
                                        })?;
                                    let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": input.to_string(),
                                        }
                                    }));
                                }
                                "image" => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}]: image input is not supported by this build"
                                    ))
                                }
                                "" => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}] is missing a 'type' field"
                                    ))
                                }
                                other => {
                                    return Err(format!(
                                        "messages[{idx}].content[{bi}]: unsupported content block type '{other}'"
                                    ))
                                }
                            }
                        }
                    }
                    Value::Null => {}
                    _ => {
                        return Err(format!(
                            "messages[{idx}].content must be a string or an array of blocks"
                        ))
                    }
                }
                out.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: text,
                    name: None,
                    reasoning_content: if reasoning.is_empty() { None } else { Some(reasoning) },
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(Value::Array(tool_calls))
                    },
                    tool_call_id: None,
                });
            }
            other => {
                return Err(format!(
                    "messages[{idx}].role '{other}' is not supported (expected user, assistant or system)"
                ))
            }
        }
    }
    Ok(out)
}

fn convert_tools(tools: &Option<Vec<Value>>) -> Result<Option<Value>, String> {
    let Some(list) = tools else {
        return Ok(None);
    };
    if list.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(list.len());
    for (idx, t) in list.iter().enumerate() {
        let name = t
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tools[{idx}] is missing 'name'"))?;
        let mut func = Map::new();
        func.insert("name".into(), Value::String(name.to_string()));
        if let Some(desc) = t.get("description").and_then(Value::as_str) {
            func.insert("description".into(), Value::String(desc.to_string()));
        }
        if let Some(schema) = t.get("input_schema") {
            func.insert("parameters".into(), schema.clone());
        } else {
            func.insert(
                "parameters".into(),
                json!({"type": "object", "properties": {}}),
            );
        }
        out.push(json!({"type": "function", "function": Value::Object(func)}));
    }
    Ok(Some(Value::Array(out)))
}

fn build_anthropic_options(req: &MessagesRequest) -> Result<ChatOptions, String> {
    let enable_thinking = if let Some(thinking) = &req.thinking {
        match thinking.get("type").and_then(Value::as_str) {
            Some("enabled") | Some("adaptive") => Some(true),
            Some("disabled") | Some("between_tools") | Some("off") => Some(false),
            _ => None,
        }
    } else if let Some(effort) = req
        .output_config
        .as_ref()
        .and_then(|o| o.get("effort"))
        .and_then(Value::as_str)
    {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" => Some(false),
            _ => Some(true),
        }
    } else {
        None
    };
    let mut extra = Map::new();
    if let Some(display) = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("display"))
        .and_then(Value::as_str)
    {
        extra.insert(
            "thinking_display".into(),
            Value::String(display.to_string()),
        );
    }
    if let Some(effort) = req
        .output_config
        .as_ref()
        .and_then(|o| o.get("effort"))
        .and_then(Value::as_str)
    {
        extra.insert("reasoning_effort".into(), Value::String(effort.to_string()));
    }
    Ok(ChatOptions {
        add_generation_prompt: true,
        enable_thinking,
        template: None,
        tools: convert_tools(&req.tools)?,
        extra: if extra.is_empty() { None } else { Some(extra) },
    })
}

struct AnthropicPrompt {
    prompt: String,
    prompt_ids: Vec<u32>,
}

fn prepare_prompt(engine: &Engine, req: &MessagesRequest) -> Result<AnthropicPrompt, String> {
    let mut messages = convert_anthropic_messages(req)?;
    let opts = build_anthropic_options(req)?;
    let mut prefill: Option<String> = None;
    if let Some(last) = messages.last() {
        if last.role == "assistant"
            && last.tool_calls.is_none()
            && last.reasoning_content.is_none()
            && messages.len() > 1
        {
            prefill = Some(last.content.clone());
            messages.pop();
        }
    }
    let mut prompt = engine.render_chat(&messages, &opts).map_err(|e| match e {
        EngineError::Template(msg) => format!("chat template failed: {msg}"),
        other => other.to_string(),
    })?;
    if let Some(text) = prefill {
        prompt.push_str(&text);
    }
    let prompt_ids = engine.tokenizer().encode_raw(&prompt);
    if prompt_ids.is_empty() {
        return Err("The rendered prompt is empty.".to_string());
    }
    Ok(AnthropicPrompt { prompt, prompt_ids })
}

fn build_sampling(req: &MessagesRequest) -> Result<SamplingParams, EngineError> {
    let max = match req.max_tokens {
        None => 512i64,
        Some(v) if v <= 0 => {
            return Err(EngineError::InvalidSampling(
                "max_tokens must be greater than 0".to_string(),
            ))
        }
        Some(v) => v,
    };
    let mut params = SamplingParams::default();
    params.max_tokens = usize::try_from(max).unwrap_or(usize::MAX);
    apply_common_sampling(
        &mut params,
        req.temperature,
        req.top_p,
        req.top_k,
        None,
        None,
        None,
        None,
        None,
        req.stop_sequences.clone().map(crate::common::StopSeq::Many),
        None,
    )?;
    Ok(params)
}

fn stop_reason(out: &GenerationOutput) -> (&'static str, Option<String>) {
    match out.finish_reason {
        FinishReason::Stop => match &out.stats.stop_sequence {
            Some(seq) => ("stop_sequence", Some(seq.clone())),
            None => ("end_turn", None),
        },
        FinishReason::Length => ("max_tokens", None),
        FinishReason::Cancelled => ("end_turn", None),
    }
}

fn anthropic_usage(stats: &loki_engine::GenerationStats) -> Value {
    let cached = stats.cached_prompt_tokens.min(stats.prompt_tokens);
    json!({
        "input_tokens": stats.prompt_tokens - cached,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0,
        "output_tokens": stats.completion_tokens,
    })
}

fn anthropic_message_json(id: &str, model: &str, output: &GenerationOutput) -> Value {
    let mut content: Vec<Value> = Vec::new();
    if !output.reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": output.reasoning,
            "signature": "loki-reasoning.v1",
        }));
    }
    if !output.content.is_empty() || content.is_empty() {
        content.push(json!({"type": "text", "text": output.content}));
    }
    let (reason, seq) = stop_reason(output);
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": reason,
        "stop_sequence": seq,
        "usage": anthropic_usage(&output.stats),
    })
}

fn anthropic_sse_event(event: &str, data: Value) -> Result<Event, Infallible> {
    Ok(Event::default()
        .event(event.to_string())
        .data(data.to_string()))
}

struct StreamState {
    next_index: usize,
    thinking_open: bool,
    thinking_index: usize,
    text_open: bool,
    text_index: usize,
    had_block: bool,
}

impl StreamState {
    fn new() -> Self {
        Self {
            next_index: 0,
            thinking_open: false,
            thinking_index: 0,
            text_open: false,
            text_index: 0,
            had_block: false,
        }
    }

    fn close_thinking(&mut self, events: &mut Vec<Result<Event, Infallible>>) {
        if self.thinking_open {
            let sig = json!({
                "type": "content_block_delta",
                "index": self.thinking_index,
                "delta": {"type": "signature_delta", "signature": "loki-reasoning.v1"},
            });
            events.push(anthropic_sse_event("content_block_delta", sig));
            let stop = json!({"type": "content_block_stop", "index": self.thinking_index});
            events.push(anthropic_sse_event("content_block_stop", stop));
            self.thinking_open = false;
        }
    }

    fn close_text(&mut self, events: &mut Vec<Result<Event, Infallible>>) {
        if self.text_open {
            let stop = json!({"type": "content_block_stop", "index": self.text_index});
            events.push(anthropic_sse_event("content_block_stop", stop));
            self.text_open = false;
        }
    }

    fn process(&mut self, msg: GenMessage) -> Vec<Result<Event, Infallible>> {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match msg {
            GenMessage::Event(StreamEvent::Delta { text, reasoning }) => {
                if text.is_empty() {
                    return events;
                }
                if reasoning {
                    self.close_text(&mut events);
                    if !self.thinking_open {
                        self.thinking_open = true;
                        self.had_block = true;
                        self.thinking_index = self.next_index;
                        self.next_index += 1;
                        let start = json!({
                            "type": "content_block_start",
                            "index": self.thinking_index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        });
                        events.push(anthropic_sse_event("content_block_start", start));
                    }
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": self.thinking_index,
                        "delta": {"type": "thinking_delta", "thinking": text},
                    });
                    events.push(anthropic_sse_event("content_block_delta", delta));
                } else {
                    self.close_thinking(&mut events);
                    if !self.text_open {
                        self.text_open = true;
                        self.had_block = true;
                        self.text_index = self.next_index;
                        self.next_index += 1;
                        let start = json!({
                            "type": "content_block_start",
                            "index": self.text_index,
                            "content_block": {"type": "text", "text": ""},
                        });
                        events.push(anthropic_sse_event("content_block_start", start));
                    }
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": self.text_index,
                        "delta": {"type": "text_delta", "text": text},
                    });
                    events.push(anthropic_sse_event("content_block_delta", delta));
                }
            }
            GenMessage::Event(StreamEvent::Done(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                self.close_thinking(&mut events);
                self.close_text(&mut events);
                if !self.had_block {
                    self.text_index = 0;
                    self.next_index = 1;
                    let start = json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    });
                    events.push(anthropic_sse_event("content_block_start", start));
                    let stop = json!({"type": "content_block_stop", "index": 0});
                    events.push(anthropic_sse_event("content_block_stop", stop));
                }
                let (reason, seq) = stop_reason(&output);
                let delta = json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": seq},
                    "usage": {"output_tokens": output.stats.completion_tokens},
                });
                events.push(anthropic_sse_event("message_delta", delta));
                events.push(anthropic_sse_event(
                    "message_stop",
                    json!({"type": "message_stop"}),
                ));
            }
            GenMessage::Finished(Err(err)) => {
                let (_, _, msg) = classify_engine_error(&err);
                let data = json!({
                    "type": "error",
                    "error": {"type": "api_error", "message": msg},
                });
                events.push(anthropic_sse_event("error", data));
            }
        }
        events
    }
}

fn sse_response(
    stream: impl futures_util::Stream<Item = Result<Event, Infallible>> + Send + 'static,
) -> Response {
    let sse = Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .text("keep-alive"),
    );
    let mut resp = sse.into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

fn anthropic_sse_stream(
    rx: tokio::sync::mpsc::Receiver<GenMessage>,
    guard: crate::stream::CancelGuard,
    id: String,
    model: String,
    prompt_tokens: usize,
) -> Response {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
        }
    });
    let first = stream::once(async move { anthropic_sse_event("message_start", start) });
    let inner = Box::pin(guarded_stream(rx, guard));
    let state = StreamState::new();
    let rest = stream::unfold((inner, state), |(mut inner, mut st)| async move {
        loop {
            match inner.next().await {
                None => return None,
                Some(msg) => {
                    let events = st.process(msg);
                    if events.is_empty() {
                        continue;
                    }
                    return Some((stream::iter(events), (inner, st)));
                }
            }
        }
    })
    .flatten();
    sse_response(first.chain(rest))
}

pub async fn messages(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return anthropic_bad(rej.body_text(), &rid),
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "The model is not ready.",
                &rid,
            )
        }
    };
    let prepared = match prepare_prompt(&engine, &req) {
        Ok(p) => p,
        Err(msg) => return anthropic_bad(msg, &rid),
    };
    let capacity = engine.info().context_capacity;
    if prepared.prompt_ids.len() > capacity {
        return engine_anthropic_error(
            &EngineError::ContextLengthExceeded {
                needed: prepared.prompt_ids.len(),
                capacity,
            },
            &rid,
        );
    }
    let params = match build_sampling(&req) {
        Ok(p) => p,
        Err(e) => return engine_anthropic_error(&e, &rid),
    };
    let streaming = req.stream.unwrap_or(false);
    let alias = state.model_alias();
    let model = req.model.clone().filter(|m| !m.is_empty()).unwrap_or(alias);
    let id = new_id("msg_");
    let gen_req = GenerateRequest {
        prompt: prepared.prompt,
        prompt_tokens: Some(prepared.prompt_ids.clone()),
        params,
        parse_reasoning: true,
    };
    state.begin_request(&rid.0, prepared.prompt_ids.len());
    let (rx, guard) = spawn_generation(state.clone(), engine, gen_req);
    if streaming {
        anthropic_sse_stream(rx, guard, id, model, prepared.prompt_ids.len())
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => Json(anthropic_message_json(&id, &model, &out)).into_response(),
            Err(err) => engine_anthropic_error(&err, &rid),
        }
    }
}

pub async fn count_tokens(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return anthropic_bad(rej.body_text(), &rid),
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "The model is not ready.",
                &rid,
            )
        }
    };
    match prepare_prompt(&engine, &req) {
        Ok(p) => Json(json!({"input_tokens": p.prompt_ids.len()})).into_response(),
        Err(msg) => anthropic_bad(msg, &rid),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req_with(messages: Vec<AnthropicMessage>) -> MessagesRequest {
        MessagesRequest {
            messages,
            ..MessagesRequest::default()
        }
    }

    #[test]
    fn converts_thinking_tool_use_and_tool_results() {
        let req = req_with(vec![AnthropicMessage {
            role: "user".into(),
            content: Some(json!([{"type": "text", "text": "hi"}, {"type": "image", "source": {}}])),
        }]);
        assert!(convert_anthropic_messages(&req).is_err());

        let req = req_with(vec![
            AnthropicMessage {
                role: "assistant".into(),
                content: Some(json!([
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "x"}}
                ])),
            },
            AnthropicMessage {
                role: "user".into(),
                content: Some(json!([
                    {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                    {"type": "text", "text": "thanks"}
                ])),
            },
        ]);
        let msgs = convert_anthropic_messages(&req).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "assistant");
        assert_eq!(msgs[0].reasoning_content.as_deref(), Some("plan"));
        let calls = msgs[0].tool_calls.as_ref().unwrap().as_array().unwrap();
        assert_eq!(calls[0]["function"]["name"], "lookup");
        assert_eq!(msgs[1].role, "tool");
        assert_eq!(msgs[1].content, "42");
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("t1"));
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].content, "thanks");
    }

    #[test]
    fn system_and_tool_definitions() {
        let mut req = MessagesRequest::default();
        req.system = Some(json!([{"type": "text", "text": "be nice"}]));
        req.tools = Some(vec![json!({
            "name": "get_weather",
            "description": "Weather lookup",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        })]);
        let opts = build_anthropic_options(&req).unwrap();
        let tools = opts.tools.unwrap();
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");

        let mut req2 = MessagesRequest::default();
        req2.thinking = Some(json!({"type": "disabled"}));
        assert_eq!(
            build_anthropic_options(&req2).unwrap().enable_thinking,
            Some(false)
        );
        req2.thinking = Some(json!({"type": "enabled", "budget_tokens": 2048}));
        assert_eq!(
            build_anthropic_options(&req2).unwrap().enable_thinking,
            Some(true)
        );
    }

    #[test]
    fn sampling_budget_validation() {
        let mut req = MessagesRequest::default();
        assert_eq!(build_sampling(&req).unwrap().max_tokens, 512);
        req.max_tokens = Some(0);
        assert!(build_sampling(&req).is_err());
        req.max_tokens = Some(64);
        req.stop_sequences = Some(vec!["END".into()]);
        let params = build_sampling(&req).unwrap();
        assert_eq!(params.max_tokens, 64);
        assert_eq!(params.stop, vec!["END".to_string()]);
    }

    #[test]
    fn text_blocks_and_stop_reason() {
        assert_eq!(extract_text_blocks(&json!("hi"), "x").unwrap(), "hi");
        assert_eq!(
            extract_text_blocks(
                &json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
                "x"
            )
            .unwrap(),
            "ab"
        );
        assert!(extract_text_blocks(&json!([{"type": "tool_use"}]), "x").is_err());

        let mut out = GenerationOutput {
            content: "done".into(),
            reasoning: String::new(),
            finish_reason: FinishReason::Stop,
            stats: loki_engine::GenerationStats {
                prompt_tokens: 3,
                completion_tokens: 2,
                prompt_ms: 1.0,
                decode_ms: 1.0,
                tokens_per_second: 1.0,
                finish_reason: FinishReason::Stop,
                seed: 7,
                stop_sequence: Some("END".into()),
                cached_prompt_tokens: 0,
            },
            tokens: vec![],
        };
        assert_eq!(
            stop_reason(&out),
            ("stop_sequence", Some("END".to_string()))
        );
        out.stats.stop_sequence = None;
        assert_eq!(stop_reason(&out), ("end_turn", None));
        out.finish_reason = FinishReason::Length;
        out.stats.finish_reason = FinishReason::Length;
        assert_eq!(stop_reason(&out), ("max_tokens", None));
    }
}
