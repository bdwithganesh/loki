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
use crate::multimodal;
use crate::openai::apply_common_sampling;
use crate::state::{anthropic_error, AppState, RequestId};
use crate::stream::{collect_generation, guarded_stream, spawn_generation, GenMessage};
use crate::tools::{self, ParsedToolCalls, StreamAction, ToolSchemas, ToolStreamParser};
use crate::work::Work;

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

/// The instructions, without the note on who pays that Claude Code puts before them. It says
/// nothing to the model, and as it is a different one for every conversation, all that comes
/// after it would have to be read anew each time.
fn system_text(system: &Value) -> Result<String, String> {
    const NOTE: &str = "x-anthropic-billing-header:";
    let Value::Array(blocks) = system else {
        return extract_text_blocks(system, "system");
    };
    let is_note = |block: &&Value| {
        let text = block.get("text").and_then(Value::as_str);
        text.is_some_and(|text| text.starts_with(NOTE) && !text.trim_end().contains('\n'))
    };
    let blocks = blocks.iter().filter(|block| !is_note(block));
    let texts = blocks.map(|block| extract_text_blocks(&json!([block]), "system"));
    let texts: Result<Vec<String>, String> = texts.collect();
    Ok(texts?.join("\n\n"))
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

/// `images` takes the pictures. Without it their place is told in words: a tool may show
/// pictures to a model that cannot see them, and the conversation has to go on.
fn extract_tool_result_content(
    value: Option<&Value>,
    mut images: Option<&mut Vec<Vec<u8>>>,
) -> Result<String, String> {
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
                    Some("image") => match &mut images {
                        Some(images) => {
                            let what = format!("tool_result[{idx}]");
                            out.push_str(&multimodal::anthropic_image_block(block, &what, images)?);
                        }
                        None => out.push_str("[A picture. This model cannot see pictures.]"),
                    },
                    // Names of tools that a search of the client has found.
                    Some("tool_reference") => {
                        out.push_str(block["tool_name"].as_str().unwrap_or_default());
                    }
                    _ => return Err(format!("unsupported content block in tool_result[{idx}]")),
                }
            }
            Ok(out)
        }
        Some(_) => Err("tool_result content must be a string or an array of blocks".to_string()),
    }
}

#[cfg(test)]
fn convert_anthropic_messages(req: &MessagesRequest) -> Result<Vec<ChatMessage>, String> {
    let (messages, _) = convert_anthropic_messages_inner(req, false, false)?;
    Ok(messages)
}

fn convert_anthropic_messages_multimodal(
    req: &MessagesRequest,
    sees: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    convert_anthropic_messages_inner(req, true, sees)
}

fn convert_anthropic_messages_inner(
    req: &MessagesRequest,
    allow_images: bool,
    sees: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    if req.messages.is_empty() {
        return Err("'messages' must contain at least one message".to_string());
    }
    let mut out: Vec<ChatMessage> = Vec::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    if let Some(system) = &req.system {
        let text = system_text(system)?;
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
                                        extract_tool_result_content(
                                            block.get("content"),
                                            sees.then_some(&mut images),
                                        )?;
                                    tool_msgs.push(ChatMessage {
                                        role: "tool".to_string(),
                                        content: result_text,
                                        name: None,
                                        reasoning_content: None,
                                        reasoning: None,
                                        tool_calls: None,
                                        tool_call_id: Some(tool_use_id.to_string()),
                                        recipient: None,
                                        end_turn: None,
                                        render_timestamp: None,
                                        timestamp: None,
                                    });
                                }
                                "image" => {
                                    if allow_images {
                                        let ph = multimodal::anthropic_image_block(
                                            block,
                                            &format!("messages[{idx}].content[{bi}]"),
                                            &mut images,
                                        )?;
                                        text.push_str(&ph);
                                    } else {
                                        return Err(format!(
                                            "messages[{idx}].content[{bi}]: image input is not supported by this build"
                                        ));
                                    }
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
                    reasoning: None,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(Value::Array(tool_calls))
                    },
                    tool_call_id: None,
                    recipient: None,
                    end_turn: None,
                    render_timestamp: None,
                    timestamp: None,
                });
            }
            other => {
                return Err(format!(
                    "messages[{idx}].role '{other}' is not supported (expected user, assistant or system)"
                ))
            }
        }
    }
    multimodal::validate_image_list(&images)?;
    Ok((out, images))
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
    // An effort says nothing when thinking is off, and templates reject both.
    if let Some(effort) = req
        .output_config
        .as_ref()
        .filter(|_| enable_thinking != Some(false))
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
    messages: Vec<ChatMessage>,
    prompt: String,
    beginnings: Vec<usize>,
    prompt_ids: Vec<u32>,
    starts_in_reasoning: bool,
    images: Vec<Vec<u8>>,
}

fn prepare_prompt(engine: &Engine, req: &MessagesRequest) -> Result<AnthropicPrompt, String> {
    let sees = engine.has_vision();
    let (mut messages, images) = convert_anthropic_messages_multimodal(req, sees)?;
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
    let mut rendered = crate::common::render_chat_compat_for_generation(engine, &messages, &opts)
        .map_err(|e| match e {
        EngineError::Template(msg) => format!("chat template failed: {msg}"),
        other => other.to_string(),
    })?;
    let mut prompt = std::mem::take(&mut rendered.prompt);
    if let Some(text) = prefill {
        prompt.push_str(&text);
    }
    let starts_in_reasoning =
        rendered.starts_in_reasoning && loki_engine::prompt_ends_with_open_think(&prompt);
    let prompt_ids = engine.tokenizer().encode_raw(&prompt);
    if prompt_ids.is_empty() {
        return Err("The rendered prompt is empty.".to_string());
    }
    Ok(AnthropicPrompt {
        messages,
        prompt,
        beginnings: rendered.beginnings,
        prompt_ids,
        starts_in_reasoning,
        images,
    })
}

fn build_sampling(req: &MessagesRequest) -> Result<SamplingParams, EngineError> {
    let max = match req.max_tokens {
        None => crate::common::LONGEST_ANSWER,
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

fn anthropic_message_json(
    id: &str,
    model: &str,
    output: &GenerationOutput,
    parsed: Option<&ParsedToolCalls>,
) -> Value {
    let calls = parsed.map(|p| p.calls.as_slice()).unwrap_or(&[]);
    let remaining = parsed
        .map(|p| p.text.as_str())
        .unwrap_or(output.content.as_str());
    let reasoning = crate::openai::combined_reasoning(output, parsed);
    let mut content: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": reasoning,
            "signature": "loki-reasoning.v1",
        }));
    }
    if !calls.is_empty() {
        if !remaining.is_empty() {
            content.push(json!({"type": "text", "text": remaining}));
        }
        for call in calls {
            content.push(json!({
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.input,
            }));
        }
    } else if !remaining.is_empty() || content.is_empty() {
        content.push(json!({"type": "text", "text": remaining}));
    }
    let (reason, seq) = if calls.is_empty() {
        stop_reason(output)
    } else {
        ("tool_use", None)
    };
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
    parser: Option<ToolStreamParser>,
    saw_content: bool,
}

impl StreamState {
    fn new(tools: Option<ToolSchemas>, arch: Option<&str>) -> Self {
        Self {
            next_index: 0,
            thinking_open: false,
            thinking_index: 0,
            text_open: false,
            text_index: 0,
            had_block: false,
            parser: if tools.is_some() || crate::output::is_muse_architecture(arch) {
                Some(ToolStreamParser::new_with_tool_parsing(
                    arch, "toolu_", tools,
                ))
            } else {
                None
            },
            saw_content: false,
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

    fn push_text(&mut self, text: String, events: &mut Vec<Result<Event, Infallible>>) {
        if text.is_empty() {
            return;
        }
        self.close_thinking(events);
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

    fn push_reasoning(&mut self, text: String, events: &mut Vec<Result<Event, Infallible>>) {
        if text.is_empty() {
            return;
        }
        self.close_text(events);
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
    }

    fn push_action(&mut self, action: StreamAction, events: &mut Vec<Result<Event, Infallible>>) {
        match action {
            StreamAction::Text(piece) => self.push_text(piece, events),
            StreamAction::Reasoning(piece) => self.push_reasoning(piece, events),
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
                    self.push_reasoning(text, &mut events);
                } else {
                    let actions = if let Some(parser) = self.parser.as_mut() {
                        self.saw_content = true;
                        parser.feed(&text)
                    } else {
                        vec![StreamAction::Text(text)]
                    };
                    for action in actions {
                        self.push_action(action, &mut events);
                    }
                }
            }
            GenMessage::Event(StreamEvent::Done(_)) => {}
            GenMessage::Event(StreamEvent::TokenLogprob(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                let mut fallback_actions = Vec::new();
                if let Some(parser) = self.parser.as_mut() {
                    if !self.saw_content && !output.content.is_empty() {
                        fallback_actions = parser.feed(&output.content);
                    }
                }
                for action in fallback_actions {
                    self.push_action(action, &mut events);
                }
                let mut calls = Vec::new();
                if let Some(parser) = self.parser.take() {
                    let finish = parser.finish();
                    if !finish.reasoning.is_empty() {
                        self.push_reasoning(finish.reasoning, &mut events);
                    }
                    if !finish.text.is_empty() {
                        self.push_text(finish.text, &mut events);
                    }
                    calls = finish.calls;
                }
                self.close_thinking(&mut events);
                self.close_text(&mut events);
                let has_tool_calls = !calls.is_empty();
                if has_tool_calls {
                    for call in calls {
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.had_block = true;
                        let start = json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": call.id,
                                "name": call.name,
                                "input": {},
                            },
                        });
                        events.push(anthropic_sse_event("content_block_start", start));
                        let delta = json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": call.arguments,
                            },
                        });
                        events.push(anthropic_sse_event("content_block_delta", delta));
                        let stop = json!({"type": "content_block_stop", "index": idx});
                        events.push(anthropic_sse_event("content_block_stop", stop));
                    }
                } else if !self.had_block {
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
                let (reason, seq) = if has_tool_calls {
                    ("tool_use", None)
                } else {
                    stop_reason(&output)
                };
                let delta = json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": seq},
                    "usage": anthropic_usage(&output.stats),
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
            .event(Event::default().event("ping").data(r#"{"type": "ping"}"#)),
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
    tools: Option<ToolSchemas>,
    arch: Option<&str>,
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
    let state = StreamState::new(tools, arch);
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
        Err(rej) => return crate::common::json_rejection_response(rej, true, &rid),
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
    if !prepared.images.is_empty() {
        if let Err(msg) = multimodal::ensure_vision_ready(&state) {
            return anthropic_bad(msg, &rid);
        }
    }
    let capacity = engine.info().context_capacity;
    if prepared.images.is_empty() && prepared.prompt_ids.len() > capacity {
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
    let parse_tools = tools::tools_parse_enabled(
        req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false),
        req.tool_choice.as_ref(),
    );
    let schemas = parse_tools.then(|| ToolSchemas::new(req.tools.as_ref()));
    let arch = state.model_info().map(|i| i.architecture);
    let muse = crate::output::is_muse_architecture(arch.as_deref());
    let form = crate::openai::OutputForm {
        arch: arch.clone(),
        schemas: schemas.clone(),
    };
    let tools_given = req.tools.as_ref().map_or(0, Vec::len);
    let work = Work::of(&state, &prepared.messages, tools_given, &form);
    let gen_req = GenerateRequest {
        beginnings: prepared.beginnings,
        prompt: prepared.prompt,
        prompt_tokens: if prepared.images.is_empty() {
            Some(prepared.prompt_ids.clone())
        } else {
            None
        },
        params,
        parse_reasoning: !muse,
        starts_in_reasoning: prepared.starts_in_reasoning && !muse,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    };
    state.make_way(None);
    let Ok(permit) = state.acquire_slot_permit().await else {
        return crate::state::busy_response(true, &rid);
    };
    state.begin_request(&rid.0, prepared.prompt_ids.len()).await;
    let (rx, guard) = spawn_generation(
        state.clone(),
        engine,
        gen_req,
        prepared.images,
        Some(permit),
        work,
    );
    if streaming {
        anthropic_sse_stream(
            rx,
            guard,
            id,
            model,
            prepared.prompt_ids.len(),
            schemas,
            arch.as_deref(),
        )
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => {
                let parsed = if parse_tools || muse {
                    Some(tools::parse_output_for_arch(
                        arch.as_deref(),
                        &out.content,
                        "toolu_",
                        schemas.as_ref(),
                    ))
                } else {
                    None
                };
                Json(anthropic_message_json(&id, &model, &out, parsed.as_ref())).into_response()
            }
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
        Err(rej) => return crate::common::json_rejection_response(rej, true, &rid),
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
    fn the_note_on_who_pays_is_no_instruction() {
        let text = |text: &str| json!({"type": "text", "text": text});
        let note = "x-anthropic-billing-header: cc_version=2.1.358.a53; cc_entrypoint=cli;";
        let system = json!([text(note), text("You are an agent."), text("Be brief.")]);
        assert_eq!(
            system_text(&system).unwrap(),
            "You are an agent.\n\nBe brief."
        );
        let more = format!("{note}\nBe brief.");
        assert_eq!(system_text(&json!([text(&more)])).unwrap(), more);
        assert_eq!(system_text(&json!("Be brief.")).unwrap(), "Be brief.");
        assert!(system_text(&json!([{"type": "image"}])).is_err());
    }

    #[test]
    fn sampling_budget_validation() {
        let mut req = MessagesRequest::default();
        assert_eq!(build_sampling(&req).unwrap().max_tokens, 32_768);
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
                speculative_rounds: 0,
                draft_tokens_offered: 0,
                draft_tokens_accepted: 0,
            },
            tokens: vec![],
            token_logprobs: vec![],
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

    fn test_output(
        content: &str,
        reasoning: &str,
        finish_reason: FinishReason,
    ) -> GenerationOutput {
        GenerationOutput {
            content: content.to_string(),
            reasoning: reasoning.to_string(),
            finish_reason,
            stats: loki_engine::GenerationStats {
                prompt_tokens: 5,
                completion_tokens: 2,
                prompt_ms: 1.0,
                decode_ms: 1.0,
                tokens_per_second: 2.0,
                finish_reason,
                seed: 7,
                stop_sequence: None,
                cached_prompt_tokens: 0,
                speculative_rounds: 0,
                draft_tokens_offered: 0,
                draft_tokens_accepted: 0,
            },
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
        }
    }

    fn content_delta(text: &str, reasoning: bool) -> GenMessage {
        GenMessage::Event(StreamEvent::Delta {
            text: text.to_string(),
            reasoning,
        })
    }

    async fn run_anthropic_stream_arch(
        messages: Vec<GenMessage>,
        parse_tools: bool,
        arch: Option<&str>,
    ) -> Vec<(String, Value)> {
        let (tx, rx) = tokio::sync::mpsc::channel(messages.len() + 4);
        for msg in messages {
            tx.send(msg).await.unwrap();
        }
        drop(tx);
        let resp = anthropic_sse_stream(
            rx,
            crate::stream::CancelGuard::for_test(),
            "msg_test".to_string(),
            "test-model".to_string(),
            5,
            parse_tools.then(ToolSchemas::default),
            arch,
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&bytes);
        let mut out = Vec::new();
        let mut event_name = String::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("event: ") {
                event_name = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data: ") {
                if let Ok(v) = serde_json::from_str::<Value>(rest.trim()) {
                    out.push((event_name.clone(), v));
                }
            }
        }
        out
    }

    async fn run_anthropic_stream(
        messages: Vec<GenMessage>,
        parse_tools: bool,
    ) -> Vec<(String, Value)> {
        run_anthropic_stream_arch(messages, parse_tools, None).await
    }

    #[test]
    fn non_stream_tool_use_blocks_and_stop_reason() {
        let output = test_output(
            "Checking.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
            "",
            FinishReason::Stop,
        );
        let parsed = tools::parse_tool_calls_with_prefix(&output.content, "toolu_");
        let json = anthropic_message_json("msg_1", "m", &output, Some(&parsed));
        assert_eq!(json["id"], "msg_1");
        assert_eq!(json["type"], "message");
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["model"], "m");
        assert_eq!(json["stop_reason"], "tool_use");
        assert!(json["stop_sequence"].is_null());
        let content = json["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "Checking.");
        assert_eq!(content[1]["type"], "tool_use");
        assert!(content[1]["id"].as_str().unwrap().starts_with("toolu_"));
        assert_eq!(content[1]["name"], "get_weather");
        assert_eq!(content[1]["input"], json!({"city": "Paris"}));
        assert_eq!(json["usage"]["input_tokens"], 5);
        assert_eq!(json["usage"]["output_tokens"], 2);

        // Thinking block first, then tool_use; no empty text block; overrides stop_reason.
        let only = test_output(
            "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
            "plan",
            FinishReason::Length,
        );
        let parsed = tools::parse_tool_calls_with_prefix(&only.content, "toolu_");
        let json = anthropic_message_json("msg_2", "m", &only, Some(&parsed));
        assert_eq!(json["stop_reason"], "tool_use");
        let content = json["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[1]["type"], "tool_use");
        assert_eq!(content[1]["input"], json!({}));
    }

    #[test]
    fn non_stream_without_tools_unchanged() {
        let output = test_output("Hello", "", FinishReason::Stop);
        let json = anthropic_message_json("msg", "m", &output, None);
        assert_eq!(json["content"][0], json!({"type": "text", "text": "Hello"}));
        assert_eq!(json["stop_reason"], "end_turn");

        // Empty content still yields an empty text block as before.
        let empty = test_output("", "", FinishReason::Stop);
        let json = anthropic_message_json("msg", "m", &empty, None);
        assert_eq!(json["content"][0], json!({"type": "text", "text": ""}));

        // Tools + tool_choice none disables parsing.
        assert!(!tools::tools_parse_enabled(
            true,
            Some(&json!({"type": "none"}))
        ));
        assert!(!tools::tools_parse_enabled(true, Some(&json!("none"))));
        assert!(tools::tools_parse_enabled(
            true,
            Some(&json!({"type": "auto"}))
        ));
    }

    #[tokio::test]
    async fn stream_tool_call_event_sequence() {
        let content =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
        let output = test_output(content, "", FinishReason::Stop);
        let messages = vec![
            content_delta(content, false),
            GenMessage::Event(StreamEvent::Done(output.stats.clone())),
            GenMessage::Finished(Ok(output)),
        ];
        let events = run_anthropic_stream(messages, true).await;
        let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        let start = &events[1].1;
        assert_eq!(start["index"], 0);
        assert_eq!(start["content_block"]["type"], "tool_use");
        assert!(start["content_block"]["id"]
            .as_str()
            .unwrap()
            .starts_with("toolu_"));
        assert_eq!(start["content_block"]["name"], "get_weather");
        assert_eq!(start["content_block"]["input"], json!({}));
        let delta = &events[2].1;
        assert_eq!(delta["index"], 0);
        assert_eq!(delta["delta"]["type"], "input_json_delta");
        assert_eq!(
            delta["delta"]["partial_json"],
            "{\"city\":\"Paris\"}".to_string()
        );
        assert_eq!(events[3].1["index"], 0);
        let msg_delta = &events[4].1;
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
        assert!(msg_delta["delta"]["stop_sequence"].is_null());
        assert_eq!(msg_delta["usage"]["output_tokens"], 2);
    }

    #[tokio::test]
    async fn stream_text_and_thinking_then_tool_use_indices() {
        let markup =
            "<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>";
        let full = format!("Let me check. {markup}");
        let output = test_output(&full, "thinking", FinishReason::Stop);
        let messages = vec![
            content_delta("thinking", true),
            content_delta("Let me check. <tool", false),
            content_delta(
                "_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>",
                false,
            ),
            GenMessage::Finished(Ok(output)),
        ];
        let events = run_anthropic_stream(messages, true).await;
        let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[1].1["index"], 0);
        assert_eq!(events[1].1["content_block"]["type"], "thinking");
        assert_eq!(events[2].1["delta"]["type"], "thinking_delta");
        // signature delta closes thinking block at index 0
        assert_eq!(events[3].1["delta"]["type"], "signature_delta");
        assert_eq!(events[4].1["type"], "content_block_stop");
        assert_eq!(events[4].1["index"], 0);
        assert_eq!(events[5].1["index"], 1);
        assert_eq!(events[5].1["content_block"]["type"], "text");
        assert_eq!(events[6].1["delta"]["type"], "text_delta");
        assert_eq!(events[6].1["delta"]["text"], "Let me check.");
        assert_eq!(events[7].1["index"], 1);
        assert_eq!(events[8].1["index"], 2);
        assert_eq!(events[8].1["content_block"]["type"], "tool_use");
        assert_eq!(events[9].1["delta"]["type"], "input_json_delta");
        assert_eq!(events[9].1["delta"]["partial_json"], "{\"tz\":\"UTC\"}");
        assert_eq!(events[10].1["index"], 2);
        assert_eq!(events[11].1["delta"]["stop_reason"], "tool_use");
        // No raw markup leaked in any text delta.
        for (_, v) in &events {
            let s = v.to_string();
            assert!(!s.contains("<tool_call>"));
        }
    }

    #[tokio::test]
    async fn stream_without_tools_unchanged() {
        let output = test_output("hello", "", FinishReason::Stop);
        let messages = vec![
            content_delta("hello", false),
            GenMessage::Finished(Ok(output)),
        ];
        let events = run_anthropic_stream(messages, false).await;
        let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[2].1["delta"]["text"], "hello");
        assert_eq!(events[4].1["delta"]["stop_reason"], "end_turn");
    }

    #[test]
    fn muse_atem_non_stream_anthropic_blocks() {
        let raw = concat!(
            " to=self<|message|>Plan.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>",
            "</atem:invoke></atem:function_calls><|eot|>"
        );
        let output = test_output(raw, "", FinishReason::Stop);
        let parsed = tools::parse_output_for_arch(
            Some("muse-glimmer"),
            raw,
            "toolu_",
            Some(&ToolSchemas::default()),
        );
        let json = anthropic_message_json("msg_muse", "muse", &output, Some(&parsed));
        assert_eq!(json["stop_reason"], "tool_use");
        let content = json["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "Plan.");
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "Checking.");
        assert_eq!(content[2]["type"], "tool_use");
        assert_eq!(content[2]["name"], "get_weather");
        assert_eq!(content[2]["input"], json!({"city": "Oslo"}));
    }

    #[tokio::test]
    async fn muse_atem_stream_anthropic_reasoning_and_tool_use() {
        let raw = concat!(
            " to=self<|message|>Plan.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>",
            "</atem:invoke></atem:function_calls><|eot|>"
        );
        let output = test_output(raw, "", FinishReason::Stop);
        let mut messages: Vec<GenMessage> = raw
            .chars()
            .map(|c| content_delta(&c.to_string(), false))
            .collect();
        messages.push(GenMessage::Finished(Ok(output)));
        let events = run_anthropic_stream_arch(messages, true, Some("muse-glimmer")).await;
        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_names = Vec::new();
        let mut tool_json = Vec::new();
        let mut stop_reason = None;
        for (event, v) in &events {
            if event == "content_block_start" && v["content_block"]["type"] == "tool_use" {
                tool_names.push(v["content_block"]["name"].as_str().unwrap().to_string());
            }
            if event == "content_block_delta" {
                if let Some(t) = v["delta"]["thinking"].as_str() {
                    thinking.push_str(t);
                }
                if let Some(t) = v["delta"]["text"].as_str() {
                    text.push_str(t);
                }
                if let Some(j) = v["delta"]["partial_json"].as_str() {
                    tool_json.push(j.to_string());
                }
            }
            if event == "message_delta" {
                stop_reason = v["delta"]["stop_reason"].as_str().map(str::to_string);
            }
        }
        assert_eq!(thinking, "Plan.");
        assert_eq!(text, "Checking.");
        assert_eq!(tool_names, vec!["get_weather".to_string()]);
        assert_eq!(tool_json, vec!["{\"city\":\"Oslo\"}".to_string()]);
        assert_eq!(stop_reason.as_deref(), Some("tool_use"));
        for (_, v) in &events {
            let s = v.to_string();
            assert!(!s.contains("<|start|>"), "{s}");
            assert!(!s.contains("<atem:"), "{s}");
        }
    }
}
