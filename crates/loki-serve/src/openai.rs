//! OpenAI-compatible `/v1/chat/completions` and `/v1/completions`.
//!
//! Also exposes the message-conversion helpers reused by `/apply-template`.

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
    GenerationStats, JsonConstraint, SamplingParams,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::common::{
    bad_request, classify_engine_error, engine_error, new_id, openai_finish_reason, parse_stop,
    unix_now, StopSeq,
};
use crate::state::{openai_error, AppState, RequestId};
use crate::stream::{collect_generation, guarded_stream, spawn_generation, GenMessage};
use crate::tools::{self, ParsedToolCalls, StreamAction, StreamToolParser};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OpenAiMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

/// Extract plain text from OpenAI message content (string or text parts).
pub fn content_to_text(content: &Option<Value>) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let Some(obj) = part.as_object() else {
                    return Err("content parts must be objects".to_string());
                };
                let kind = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "content part is missing a string 'type'".to_string())?;
                match kind {
                    "text" | "input_text" | "output_text" => {
                        let text = obj
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| format!("content part '{kind}' is missing 'text'"))?;
                        out.push_str(text);
                    }
                    "image_url" | "input_image" | "image" | "video_url" | "input_video"
                    | "audio" | "input_audio" => {
                        return Err(format!(
                            "content part type '{kind}' is not supported: this build is text-only"
                        ));
                    }
                    other => return Err(format!("unsupported content part type '{other}'")),
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string or an array of content parts".to_string()),
    }
}

/// Convert OpenAI messages to engine chat messages.
pub fn build_chat_messages(req: &ChatCompletionRequest) -> Result<Vec<ChatMessage>, String> {
    if req.messages.is_empty() {
        return Err("'messages' must contain at least one message".to_string());
    }
    let mut out = Vec::with_capacity(req.messages.len());
    for (idx, m) in req.messages.iter().enumerate() {
        let raw_role = m.role.trim().to_ascii_lowercase();
        let role = match raw_role.as_str() {
            "system" => "system",
            "user" => "user",
            "assistant" => "assistant",
            "tool" => "tool",
            "developer" => "system",
            "function" => "tool",
            other => {
                return Err(format!(
                    "messages[{idx}].role '{other}' is not supported (expected system, developer, user, assistant, tool or function)"
                ))
            }
        };
        let content =
            content_to_text(&m.content).map_err(|e| format!("messages[{idx}].content: {e}"))?;
        if !matches!(raw_role.as_str(), "assistant" | "tool" | "function") && content.is_empty() {
            return Err(format!(
                "messages[{idx}].content must not be empty for role '{}'",
                raw_role
            ));
        }
        let reasoning_content = m.reasoning_content.clone().or_else(|| m.reasoning.clone());
        let tool_calls = m.tool_calls.clone().filter(|v| !v.is_null());
        let tool_call_id = match raw_role.as_str() {
            "function" => m.name.clone(),
            _ => m.tool_call_id.clone(),
        };
        out.push(ChatMessage {
            role: role.to_string(),
            content,
            name: m.name.clone(),
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok(out)
}

/// Build chat template options (thinking mode, tools, extra kwargs).
pub fn build_chat_options(req: &ChatCompletionRequest) -> ChatOptions {
    let kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    let mut extra = Map::new();
    for (k, v) in &kwargs {
        if k != "enable_thinking" && k != "messages" && k != "add_generation_prompt" {
            extra.insert(k.clone(), v.clone());
        }
    }
    if let Some(effort) = &req.reasoning_effort {
        extra
            .entry("reasoning_effort".to_string())
            .or_insert_with(|| Value::String(effort.clone()));
    }
    let enable_thinking = if let Some(flag) = req.enable_thinking {
        Some(flag)
    } else if let Some(flag) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
        Some(flag)
    } else if let Some(effort) = req.reasoning_effort.as_deref() {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" => Some(false),
            "default" | "auto" => None,
            _ => Some(true),
        }
    } else {
        None
    };
    let tools = req
        .tools
        .clone()
        .filter(|v| !v.is_null() && v.as_array().map(|a| !a.is_empty()).unwrap_or(true));
    ChatOptions {
        add_generation_prompt: true,
        enable_thinking,
        template: None,
        tools,
        extra: if extra.is_empty() { None } else { Some(extra) },
    }
}

fn validate_constrained_request(req: &ChatCompletionRequest) -> Result<(), String> {
    if tools::openai_tools_present(&req.tools) {
        return Err("response_format structured output cannot be combined with tools".to_string());
    }
    let has_stop = match &req.stop {
        None => false,
        Some(StopSeq::One(s)) => !s.is_empty(),
        Some(StopSeq::Many(v)) => v.iter().any(|s| !s.is_empty()),
    };
    if has_stop {
        return Err(
            "response_format structured output cannot be combined with stop sequences".to_string(),
        );
    }
    if req.max_completion_tokens.or(req.max_tokens) == Some(0) {
        return Err("response_format structured output requires max_tokens >= 1".to_string());
    }
    Ok(())
}

fn compile_response_format(req: &ChatCompletionRequest) -> Result<Option<JsonConstraint>, String> {
    let Some(fmt) = req.response_format.as_ref() else {
        return Ok(None);
    };
    if fmt.is_null() {
        return Ok(None);
    }
    let obj = fmt
        .as_object()
        .ok_or_else(|| "response_format must be a JSON object".to_string())?;
    let kind = match obj.get("type") {
        None => "text",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err("response_format.type must be a string".to_string()),
    };
    match kind {
        "text" => Ok(None),
        "json_object" => {
            validate_constrained_request(req)?;
            Ok(Some(JsonConstraint::object_mode()))
        }
        "json_schema" => {
            validate_constrained_request(req)?;
            let wrapper_value = obj.get("json_schema").ok_or_else(|| {
                "response_format type 'json_schema' requires a 'json_schema' object".to_string()
            })?;
            let wrapper = wrapper_value.as_object().ok_or_else(|| {
                "response_format type 'json_schema' requires a 'json_schema' object".to_string()
            })?;
            if let Some(name) = wrapper.get("name") {
                if !name.is_string() {
                    return Err("response_format.json_schema.name must be a string".to_string());
                }
            }
            if let Some(strict) = wrapper.get("strict") {
                if !strict.is_boolean() {
                    return Err("response_format.json_schema.strict must be a boolean".to_string());
                }
            }
            if let Some(desc) = wrapper.get("description") {
                if !desc.is_string() {
                    return Err(
                        "response_format.json_schema.description must be a string".to_string()
                    );
                }
            }
            let schema_value = wrapper.get("schema").unwrap_or(wrapper_value);
            if !schema_value.is_object() {
                return Err("response_format.json_schema.schema must be a JSON object".to_string());
            }
            let constraint = JsonConstraint::from_schema(schema_value)
                .map_err(|e| format!("invalid response_format json_schema: {e}"))?;
            Ok(Some(constraint))
        }
        other => Err(format!(
            "unsupported response_format type '{other}' (supported: text, json_object, json_schema)"
        )),
    }
}

fn validate_chat_request(req: &ChatCompletionRequest) -> Result<(), String> {
    if let Some(n) = req.n {
        if n != 1 {
            return Err("n > 1 is not supported; request a single completion".to_string());
        }
    }
    if req.logprobs == Some(true) || req.top_logprobs.unwrap_or(0) > 0 {
        return Err("logprobs are not supported by this build".to_string());
    }
    compile_response_format(req)?;
    Ok(())
}

fn sampling_error(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidSampling(msg.into())
}

pub(crate) fn apply_common_sampling(
    params: &mut SamplingParams,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<StopSeq>,
    ignore_eos: Option<bool>,
) -> Result<(), EngineError> {
    params.temperature = temperature.unwrap_or(0.7);
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(sampling_error("temperature must be finite and >= 0"));
    }
    params.top_p = top_p.unwrap_or(0.95);
    if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
        return Err(sampling_error("top_p must be in (0, 1]"));
    }
    let k = top_k.unwrap_or(40);
    if k < 0 {
        return Err(sampling_error("top_k must be a non-negative integer"));
    }
    params.top_k = (k as usize).min(64);
    params.min_p = min_p.unwrap_or(0.0);
    params.presence_penalty = presence_penalty.unwrap_or(0.0);
    params.frequency_penalty = frequency_penalty.unwrap_or(0.0);
    params.repetition_penalty = repetition_penalty.unwrap_or(1.0);
    params.seed = seed.filter(|s| *s >= 0).map(|s| s as u64);
    params.stop = parse_stop(stop).map_err(sampling_error)?;
    params.ignore_eos = ignore_eos.unwrap_or(false);
    params.validate()
}

fn chat_sampling_params(
    req: &ChatCompletionRequest,
) -> Result<(SamplingParams, bool), EngineError> {
    let requested = req.max_completion_tokens.or(req.max_tokens).unwrap_or(512);
    if requested < 0 {
        return Err(sampling_error("max_tokens must be a non-negative integer"));
    }
    let zero = requested == 0;
    let mut params = SamplingParams::default();
    params.max_tokens = if zero {
        1
    } else {
        usize::try_from(requested).unwrap_or(usize::MAX)
    };
    apply_common_sampling(
        &mut params,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        req.stop.clone(),
        req.ignore_eos,
    )?;
    Ok((params, zero))
}

pub(crate) fn completion_sampling_params(
    max_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<StopSeq>,
    ignore_eos: Option<bool>,
) -> Result<(SamplingParams, bool), EngineError> {
    let (limit, zero) = match max_tokens {
        None => (512usize, false),
        Some(v) if v < 0 => (0usize, false), // unlimited
        Some(0) => (1usize, true),
        Some(v) => (usize::try_from(v).unwrap_or(usize::MAX), false),
    };
    let mut params = SamplingParams::default();
    params.max_tokens = limit;
    let temp = temperature.map(|t| if t < 0.0 { 0.0 } else { t });
    let k = top_k.map(|k| if k <= 0 { 64 } else { k.min(64) });
    apply_common_sampling(
        &mut params,
        temp,
        top_p,
        k,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
        stop,
        ignore_eos,
    )?;
    Ok((params, zero))
}

pub fn ensure_model(
    state: &AppState,
    model: Option<&str>,
    rid: &RequestId,
) -> Result<(), Response> {
    if let Some(m) = model.filter(|m| !m.is_empty()) {
        let alias = state.model_alias();
        if m != alias {
            return Err(openai_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                format!("The model '{m}' does not exist (serving '{alias}')."),
                rid,
            ));
        }
    }
    Ok(())
}

fn not_ready(rid: &RequestId) -> Response {
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "model_not_ready",
        "The model is not ready.",
        rid,
    )
}

fn zero_output(prompt_tokens: usize, seed: u64) -> GenerationOutput {
    let stats = GenerationStats {
        prompt_tokens,
        completion_tokens: 0,
        prompt_ms: 0.0,
        decode_ms: 0.0,
        tokens_per_second: 0.0,
        finish_reason: FinishReason::Length,
        seed,
        stop_sequence: None,
        cached_prompt_tokens: 0,
        speculative_rounds: 0,
        draft_tokens_offered: 0,
        draft_tokens_accepted: 0,
    };
    GenerationOutput {
        content: String::new(),
        reasoning: String::new(),
        finish_reason: FinishReason::Length,
        stats,
        tokens: Vec::new(),
    }
}

fn usage_json(stats: &GenerationStats) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": stats.cached_prompt_tokens,
        },
    })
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

fn chat_completion_json(
    id: String,
    created: i64,
    model: &str,
    output: &GenerationOutput,
    parsed: Option<&ParsedToolCalls>,
) -> Value {
    let calls = parsed.map(|p| p.calls.as_slice()).unwrap_or(&[]);
    let content = if calls.is_empty() {
        output.content.as_str()
    } else {
        parsed.map(|p| p.text.as_str()).unwrap_or("")
    };
    let mut msg = Map::new();
    msg.insert("role".into(), Value::String("assistant".into()));
    if !calls.is_empty() && content.is_empty() {
        msg.insert("content".into(), Value::Null);
    } else {
        msg.insert("content".into(), Value::String(content.to_string()));
    }
    if !output.reasoning.is_empty() {
        msg.insert(
            "reasoning_content".into(),
            Value::String(output.reasoning.clone()),
        );
    }
    if !calls.is_empty() {
        let tool_calls: Vec<Value> = calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                })
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    let finish_reason = if calls.is_empty() {
        openai_finish_reason(output.finish_reason)
    } else {
        "tool_calls"
    };
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": null,
            "finish_reason": finish_reason,
        }],
        "usage": usage_json(&output.stats),
        "seed": output.stats.seed,
    })
}

fn chat_delta_chunk(
    id: &str,
    created: i64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": null,
            "finish_reason": finish_reason,
        }],
    })
}

fn chat_sse_stream(
    rx: tokio::sync::mpsc::Receiver<GenMessage>,
    guard: crate::stream::CancelGuard,
    id: String,
    created: i64,
    model: String,
    include_usage: bool,
    parse_tools: bool,
) -> Response {
    let first_json = chat_delta_chunk(
        &id,
        created,
        &model,
        json!({"role": "assistant", "content": ""}),
        None,
    );
    let first = stream::once(async move {
        Ok::<Event, Infallible>(Event::default().data(first_json.to_string()))
    });

    let id_rest = id.clone();
    let model_rest = model.clone();
    let mut parser = if parse_tools {
        Some(StreamToolParser::new("call_"))
    } else {
        None
    };
    let mut saw_content = false;
    let rest = guarded_stream(rx, guard).flat_map(move |msg| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match msg {
            GenMessage::Event(loki_engine::StreamEvent::Delta { text, reasoning }) => {
                if reasoning {
                    let delta = json!({"reasoning_content": text});
                    let chunk = chat_delta_chunk(&id_rest, created, &model_rest, delta, None);
                    events.push(Ok(Event::default().data(chunk.to_string())));
                } else if let Some(parser) = parser.as_mut() {
                    saw_content = true;
                    for action in parser.feed(&text) {
                        match action {
                            StreamAction::Text(piece) => {
                                if !piece.is_empty() {
                                    let delta = json!({"content": piece});
                                    let chunk = chat_delta_chunk(
                                        &id_rest,
                                        created,
                                        &model_rest,
                                        delta,
                                        None,
                                    );
                                    events.push(Ok(Event::default().data(chunk.to_string())));
                                }
                            }
                        }
                    }
                } else {
                    saw_content = true;
                    let delta = json!({"content": text});
                    let chunk = chat_delta_chunk(&id_rest, created, &model_rest, delta, None);
                    events.push(Ok(Event::default().data(chunk.to_string())));
                }
            }
            GenMessage::Event(loki_engine::StreamEvent::Done(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                let mut calls = Vec::new();
                if let Some(active) = parser.as_mut() {
                    if !saw_content && !output.content.is_empty() {
                        for action in active.feed(&output.content) {
                            match action {
                                StreamAction::Text(piece) => {
                                    if !piece.is_empty() {
                                        let delta = json!({"content": piece});
                                        let chunk = chat_delta_chunk(
                                            &id_rest,
                                            created,
                                            &model_rest,
                                            delta,
                                            None,
                                        );
                                        events.push(Ok(Event::default().data(chunk.to_string())));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(active) = parser.take() {
                    let finish = active.finish();
                    if !finish.text.is_empty() {
                        let delta = json!({"content": finish.text});
                        let chunk = chat_delta_chunk(&id_rest, created, &model_rest, delta, None);
                        events.push(Ok(Event::default().data(chunk.to_string())));
                    }
                    calls = finish.calls;
                }
                for (idx, call) in calls.iter().enumerate() {
                    let delta = json!({
                        "tool_calls": [{
                            "index": idx,
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }]
                    });
                    let chunk = chat_delta_chunk(&id_rest, created, &model_rest, delta, None);
                    events.push(Ok(Event::default().data(chunk.to_string())));
                }
                let finish = if calls.is_empty() {
                    openai_finish_reason(output.finish_reason)
                } else {
                    "tool_calls"
                };
                let mut chunk =
                    chat_delta_chunk(&id_rest, created, &model_rest, json!({}), Some(finish));
                if include_usage {
                    chunk["usage"] = Value::Null;
                }
                events.push(Ok(Event::default().data(chunk.to_string())));
                if include_usage {
                    let usage_chunk = json!({
                        "id": id_rest,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_rest,
                        "choices": [],
                        "usage": usage_json(&output.stats),
                    });
                    events.push(Ok(Event::default().data(usage_chunk.to_string())));
                }
                events.push(Ok(Event::default().data("[DONE]")));
            }
            GenMessage::Finished(Err(err)) => {
                let (_, code, msg) = classify_engine_error(&err);
                let chunk = json!({
                    "error": {
                        "message": msg,
                        "type": "server_error",
                        "code": code,
                    }
                });
                events.push(Ok(Event::default().data(chunk.to_string())));
                events.push(Ok(Event::default().data("[DONE]")));
            }
        }
        stream::iter(events)
    });

    sse_response(first.chain(rest))
}

fn chat_zero_stream(
    id: String,
    created: i64,
    model: String,
    output: GenerationOutput,
    include_usage: bool,
) -> Response {
    let first = chat_delta_chunk(
        &id,
        created,
        &model,
        json!({"role": "assistant", "content": ""}),
        None,
    );
    let mut final_chunk = chat_delta_chunk(&id, created, &model, json!({}), Some("length"));
    if include_usage {
        final_chunk["usage"] = Value::Null;
    }
    let mut chunks = vec![
        Ok::<Event, Infallible>(Event::default().data(first.to_string())),
        Ok(Event::default().data(final_chunk.to_string())),
    ];
    if include_usage {
        let usage_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage_json(&output.stats),
        });
        chunks.push(Ok(Event::default().data(usage_chunk.to_string())));
    }
    chunks.push(Ok(Event::default().data("[DONE]")));
    sse_response(stream::iter(chunks))
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return bad_request("invalid_json", rej.body_text(), &rid),
    };
    if let Err(resp) = ensure_model(&state, req.model.as_deref(), &rid) {
        return resp;
    }
    if let Err(msg) = validate_chat_request(&req) {
        return bad_request("invalid_request_error", msg, &rid);
    }
    let json_constraint = match compile_response_format(&req) {
        Ok(constraint) => constraint,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => return not_ready(&rid),
    };
    let messages = match build_chat_messages(&req) {
        Ok(m) => m,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
    let opts = build_chat_options(&req);
    let prompt = match crate::common::render_chat_compat(&engine, &messages, &opts) {
        Ok(p) => p,
        Err(e) => return engine_error(&e, &rid),
    };
    let prompt_ids = engine.tokenizer().encode_raw(&prompt);
    if prompt_ids.is_empty() {
        return engine_error(&EngineError::EmptyPrompt, &rid);
    }
    let capacity = engine.info().context_capacity;
    if prompt_ids.len() > capacity {
        return engine_error(
            &EngineError::ContextLengthExceeded {
                needed: prompt_ids.len(),
                capacity,
            },
            &rid,
        );
    }
    let (params, zero) = match chat_sampling_params(&req) {
        Ok(v) => v,
        Err(e) => return engine_error(&e, &rid),
    };
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let streaming = req.stream.unwrap_or(false);
    let created = unix_now();
    let id = new_id("chatcmpl-");
    let model = state.model_alias();
    let parse_tools = tools::tools_parse_enabled(
        tools::openai_tools_present(&req.tools),
        req.tool_choice.as_ref(),
    );

    if zero {
        let out = zero_output(prompt_ids.len(), params.seed.unwrap_or(0));
        state.record_success(&out.stats);
        if streaming {
            return chat_zero_stream(id, created, model, out, include_usage);
        }
        return Json(chat_completion_json(id, created, &model, &out, None)).into_response();
    }

    let gen_req = GenerateRequest {
        prompt,
        prompt_tokens: Some(prompt_ids.clone()),
        params,
        parse_reasoning: true,
        json_constraint,
    };
    state.begin_request(&rid.0, prompt_ids.len());
    let (rx, guard) = spawn_generation(state.clone(), engine, gen_req);
    if streaming {
        chat_sse_stream(rx, guard, id, created, model, include_usage, parse_tools)
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => {
                let parsed = if parse_tools {
                    Some(tools::parse_tool_calls(&out.content))
                } else {
                    None
                };
                Json(chat_completion_json(
                    id,
                    created,
                    &model,
                    &out,
                    parsed.as_ref(),
                ))
                .into_response()
            }
            Err(err) => engine_error(&err, &rid),
        }
    }
}

// ---------------------------------------------------------------------------
// Legacy OpenAI completions (`/v1/completions`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub logprobs: Option<i64>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub suffix: Option<String>,
}

/// Encode a raw completion prompt: a string, token-id array, or mixed array.
pub fn encode_prompt_value(engine: &Engine, value: &Value) -> Result<Vec<u32>, String> {
    let tok = engine.tokenizer();
    match value {
        Value::String(s) => Ok(tok.encode_raw(s)),
        Value::Array(items) => {
            if items.len() == 1 {
                if let Value::String(s) = &items[0] {
                    return Ok(tok.encode_raw(s));
                }
            }
            if items.len() > 1 && items.iter().all(Value::is_string) {
                return Err(
                    "multiple prompts in one request are not supported; send a single string or a mixed token/string array"
                        .to_string(),
                );
            }
            let mut ids = Vec::new();
            for (i, item) in items.iter().enumerate() {
                match item {
                    Value::Number(n) => {
                        let raw = n.as_u64().ok_or_else(|| {
                            format!("prompt[{i}] token id must be a non-negative integer")
                        })?;
                        let id = u32::try_from(raw)
                            .map_err(|_| format!("prompt[{i}] token id {raw} is too large"))?;
                        ids.push(id);
                    }
                    Value::String(s) => {
                        ids.extend(tok.encode_with_flags(s, true, false, false));
                    }
                    _ => return Err(format!("prompt[{i}] must be a token id or a string")),
                }
            }
            Ok(ids)
        }
        _ => Err("'prompt' must be a string or an array of token ids/strings".to_string()),
    }
}

fn prompt_text_for_echo(engine: &Engine, value: &Value, ids: &[u32]) -> String {
    match value {
        Value::String(s) => s.clone(),
        _ => engine.tokenizer().decode(ids, false),
    }
}

fn completion_json(
    id: String,
    created: i64,
    model: &str,
    output: &GenerationOutput,
    text: &str,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": null,
            "finish_reason": openai_finish_reason(output.finish_reason),
        }],
        "usage": usage_json(&output.stats),
    })
}

fn completion_chunk(
    id: &str,
    created: i64,
    model: &str,
    text: &str,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": null,
            "finish_reason": finish_reason,
        }],
    })
}

fn completion_sse_stream(
    rx: tokio::sync::mpsc::Receiver<GenMessage>,
    guard: crate::stream::CancelGuard,
    id: String,
    created: i64,
    model: String,
    include_usage: bool,
    echo_prefix: String,
) -> Response {
    let mut initial: Vec<Result<Event, Infallible>> = Vec::new();
    if !echo_prefix.is_empty() {
        let chunk = completion_chunk(&id, created, &model, &echo_prefix, None);
        initial.push(Ok(Event::default().data(chunk.to_string())));
    }
    let prefix_stream = stream::iter(initial);
    let id_rest = id.clone();
    let model_rest = model.clone();
    let rest = guarded_stream(rx, guard).flat_map(move |msg| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match msg {
            GenMessage::Event(loki_engine::StreamEvent::Delta { text, .. }) => {
                if !text.is_empty() {
                    let chunk = completion_chunk(&id_rest, created, &model_rest, &text, None);
                    events.push(Ok(Event::default().data(chunk.to_string())));
                }
            }
            GenMessage::Event(loki_engine::StreamEvent::Done(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                let finish = openai_finish_reason(output.finish_reason);
                let chunk = completion_chunk(&id_rest, created, &model_rest, "", Some(finish));
                events.push(Ok(Event::default().data(chunk.to_string())));
                if include_usage {
                    let usage_chunk = json!({
                        "id": id_rest,
                        "object": "text_completion",
                        "created": created,
                        "model": model_rest,
                        "choices": [],
                        "usage": usage_json(&output.stats),
                    });
                    events.push(Ok(Event::default().data(usage_chunk.to_string())));
                }
                events.push(Ok(Event::default().data("[DONE]")));
            }
            GenMessage::Finished(Err(err)) => {
                let (_, code, msg) = classify_engine_error(&err);
                let chunk = json!({
                    "error": {"message": msg, "type": "server_error", "code": code}
                });
                events.push(Ok(Event::default().data(chunk.to_string())));
                events.push(Ok(Event::default().data("[DONE]")));
            }
        }
        stream::iter(events)
    });
    sse_response(prefix_stream.chain(rest))
}

pub async fn completions(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return bad_request("invalid_json", rej.body_text(), &rid),
    };
    if let Err(resp) = ensure_model(&state, req.model.as_deref(), &rid) {
        return resp;
    }
    if let Some(n) = req.n {
        if n != 1 {
            return bad_request(
                "invalid_request_error",
                "n > 1 is not supported; request a single completion",
                &rid,
            );
        }
    }
    if req.logprobs.unwrap_or(0) > 0 {
        return bad_request(
            "unsupported_parameter",
            "logprobs are not supported by this build",
            &rid,
        );
    }
    if req
        .suffix
        .as_deref()
        .map(|s| !s.is_empty())
        .unwrap_or(false)
    {
        return bad_request(
            "suffix_not_supported",
            "fill-in-the-middle 'suffix' is not supported",
            &rid,
        );
    }
    let Some(prompt_value) = req.prompt.as_ref() else {
        return bad_request("invalid_request_error", "'prompt' is required", &rid);
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => return not_ready(&rid),
    };
    let prompt_ids = match encode_prompt_value(&engine, prompt_value) {
        Ok(ids) => ids,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
    if prompt_ids.is_empty() {
        return engine_error(&EngineError::EmptyPrompt, &rid);
    }
    let capacity = engine.info().context_capacity;
    if prompt_ids.len() > capacity {
        return engine_error(
            &EngineError::ContextLengthExceeded {
                needed: prompt_ids.len(),
                capacity,
            },
            &rid,
        );
    }
    let (params, zero) = match completion_sampling_params(
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        req.stop.clone(),
        req.ignore_eos,
    ) {
        Ok(v) => v,
        Err(e) => return engine_error(&e, &rid),
    };
    let echo = req.echo.unwrap_or(false);
    let prompt_text = if echo {
        prompt_text_for_echo(&engine, prompt_value, &prompt_ids)
    } else {
        String::new()
    };
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let streaming = req.stream.unwrap_or(false);
    let created = unix_now();
    let id = new_id("cmpl-");
    let model = state.model_alias();

    if zero {
        let out = zero_output(prompt_ids.len(), params.seed.unwrap_or(0));
        state.record_success(&out.stats);
        if streaming {
            let mut chunks: Vec<Result<Event, Infallible>> = Vec::new();
            if echo {
                chunks.push(Ok(Event::default().data(
                    completion_chunk(&id, created, &model, &prompt_text, None).to_string(),
                )));
            }
            chunks.push(Ok(Event::default().data(
                completion_chunk(&id, created, &model, "", Some("length")).to_string(),
            )));
            if include_usage {
                let usage_chunk = json!({
                    "id": id, "object": "text_completion", "created": created,
                    "model": model, "choices": [], "usage": usage_json(&out.stats),
                });
                chunks.push(Ok(Event::default().data(usage_chunk.to_string())));
            }
            chunks.push(Ok(Event::default().data("[DONE]")));
            return sse_response(stream::iter(chunks));
        }
        return Json(completion_json(id, created, &model, &out, &prompt_text)).into_response();
    }

    let gen_req = GenerateRequest {
        prompt: String::new(),
        prompt_tokens: Some(prompt_ids.clone()),
        params,
        parse_reasoning: false,
        json_constraint: None,
    };
    state.begin_request(&rid.0, prompt_ids.len());
    let (rx, guard) = spawn_generation(state.clone(), engine, gen_req);
    if streaming {
        completion_sse_stream(rx, guard, id, created, model, include_usage, prompt_text)
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => {
                let text = if echo {
                    format!("{prompt_text}{}", out.content)
                } else {
                    out.content.clone()
                };
                Json(completion_json(id, created, &model, &out, &text)).into_response()
            }
            Err(err) => engine_error(&err, &rid),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: Value) -> OpenAiMessage {
        OpenAiMessage {
            role: role.to_string(),
            content: Some(content),
            ..OpenAiMessage::default()
        }
    }

    #[test]
    fn content_parts_concatenate_and_reject_images() {
        assert_eq!(
            content_to_text(&Some(Value::String("hi".into()))).unwrap(),
            "hi"
        );
        let parts = json!([
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"}
        ]);
        assert_eq!(content_to_text(&Some(parts)).unwrap(), "Hello world");
        let img = json!([{"type": "image_url", "image_url": {"url": "http://x"}}]);
        let err = content_to_text(&Some(img)).unwrap_err();
        assert!(err.contains("not supported"));
    }

    #[test]
    fn converts_roles_and_preserves_tool_history() {
        let req = ChatCompletionRequest {
            messages: vec![
                msg("developer", json!("be brief")),
                msg("user", json!([{"type": "text", "text": "weather?"}])),
                OpenAiMessage {
                    role: "assistant".into(),
                    content: Some(Value::Null),
                    tool_calls: Some(json!([{"id": "c1", "type": "function"}])),
                    ..OpenAiMessage::default()
                },
                OpenAiMessage {
                    role: "tool".into(),
                    content: Some(json!("sunny")),
                    tool_call_id: Some("c1".into()),
                    ..OpenAiMessage::default()
                },
            ],
            ..ChatCompletionRequest::default()
        };
        let msgs = build_chat_messages(&req).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].content, "weather?");
        assert!(msgs[2].tool_calls.is_some());
        assert_eq!(msgs[2].content, "");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("c1"));

        let bad = ChatCompletionRequest {
            messages: vec![msg("wizard", json!("hi"))],
            ..ChatCompletionRequest::default()
        };
        assert!(build_chat_messages(&bad).is_err());
    }

    #[test]
    fn sampling_defaults_and_validation() {
        let req = ChatCompletionRequest::default();
        let (params, zero) = chat_sampling_params(&req).unwrap();
        assert!(!zero);
        assert_eq!(params.max_tokens, 512);
        assert_eq!(params.temperature, 0.7);
        assert_eq!(params.top_p, 0.95);
        assert_eq!(params.top_k, 40);

        let mut z = ChatCompletionRequest::default();
        z.max_tokens = Some(0);
        let (_, zero) = chat_sampling_params(&z).unwrap();
        assert!(zero);

        let mut k = ChatCompletionRequest::default();
        k.top_k = Some(999);
        let (params, _) = chat_sampling_params(&k).unwrap();
        assert_eq!(params.top_k, 64);

        let mut neg = ChatCompletionRequest::default();
        neg.max_tokens = Some(-5);
        assert!(chat_sampling_params(&neg).is_err());

        let mut t = ChatCompletionRequest::default();
        t.temperature = Some(-1.0);
        assert!(chat_sampling_params(&t).is_err());
    }

    #[test]
    fn completion_limits_and_echo_mode() {
        let (p, zero) = completion_sampling_params(
            Some(-1),
            None,
            None,
            Some(0),
            None,
            None,
            None,
            None,
            Some(-3),
            None,
            None,
        )
        .unwrap();
        assert!(!zero);
        assert_eq!(p.max_tokens, 0); // unlimited
        assert_eq!(p.top_k, 64);
        assert!(p.seed.is_none());

        let (_, zero) = completion_sampling_params(
            Some(0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(zero);
    }

    #[test]
    fn thinking_precedence_and_tool_passthrough() {
        let mut req = ChatCompletionRequest::default();
        req.reasoning_effort = Some("high".into());
        assert_eq!(build_chat_options(&req).enable_thinking, Some(true));
        req.reasoning_effort = Some("none".into());
        assert_eq!(build_chat_options(&req).enable_thinking, Some(false));
        req.enable_thinking = Some(true);
        assert_eq!(build_chat_options(&req).enable_thinking, Some(true));
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".into(), Value::Bool(false));
        kwargs.insert("foo".into(), Value::String("bar".into()));
        req.chat_template_kwargs = Some(kwargs);
        req.tools = Some(json!([{"type": "function", "function": {"name": "f"}}]));
        let opts = build_chat_options(&req);
        assert_eq!(opts.enable_thinking, Some(true));
        assert!(opts.tools.is_some());
        assert_eq!(opts.extra.unwrap().get("foo").unwrap(), "bar");
    }

    #[test]
    fn rejects_unsupported_request_features() {
        let mut req = ChatCompletionRequest::default();
        req.n = Some(2);
        assert!(validate_chat_request(&req).is_err());
        req.n = Some(1);
        req.logprobs = Some(true);
        assert!(validate_chat_request(&req).is_err());
        req.logprobs = Some(false);
        req.response_format = Some(json!({"type": "json_object"}));
        assert!(validate_chat_request(&req).is_ok());
        let c = compile_response_format(&req).unwrap().unwrap();
        assert!(c.accepts_bytes(br#"{"a":1}"#));
        assert!(!c.accepts_bytes(br#"[1,2]"#));
        req.response_format = Some(json!({"type": "text"}));
        assert!(validate_chat_request(&req).is_ok());
        assert!(compile_response_format(&req).unwrap().is_none());
        assert!(compile_response_format(&ChatCompletionRequest::default())
            .unwrap()
            .is_none());

        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "city_info",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "population_millions": {"type": "number"},
                        "capital": {"type": "boolean"}
                    },
                    "required": ["city", "population_millions", "capital"],
                    "additionalProperties": false
                }
            }
        }));
        assert!(validate_chat_request(&req).is_ok());
        let c = compile_response_format(&req).unwrap().unwrap();
        assert!(c.accepts_bytes(br#"{"city":"Paris","population_millions":2.16,"capital":true}"#));
        assert!(!c.accepts_bytes(br#"{"city":"Paris"}"#));

        // Legacy/direct schema form without the wrapper `schema` key.
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"type": "array", "items": {"type": "string"}}
        }));
        assert!(validate_chat_request(&req).is_ok());
        let c = compile_response_format(&req).unwrap().unwrap();
        assert!(c.accepts_bytes(br#"["a","b"]"#));
        assert!(!c.accepts_bytes(br#"[1]"#));

        for (fmt, needle) in [
            (
                json!("json_object"),
                "response_format must be a JSON object",
            ),
            (json!({"type": 1}), "response_format.type must be a string"),
            (
                json!({"type": "grammar"}),
                "unsupported response_format type",
            ),
            (
                json!({"type": "json_schema"}),
                "requires a 'json_schema' object",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"schema": []}}),
                "schema must be a JSON object",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "a"}}}),
                "pattern",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"name": 1, "schema": {}}}),
                "name must be a string",
            ),
            (
                json!({"type": "json_schema", "json_schema": {"strict": "yes", "schema": {}}}),
                "strict must be a boolean",
            ),
        ] {
            req.response_format = Some(fmt);
            let err = validate_chat_request(&req).unwrap_err();
            assert!(err.contains(needle), "error {err:?} missing {needle:?}");
        }

        // Structured output cannot be combined with tools, stop strings or zero tokens.
        req.response_format = Some(json!({"type": "json_object"}));
        req.tools = Some(json!([{"type": "function", "function": {"name": "f"}}]));
        let err = validate_chat_request(&req).unwrap_err();
        assert!(err.contains("tools"));
        req.tools = None;
        req.stop = Some(StopSeq::One("END".into()));
        let err = validate_chat_request(&req).unwrap_err();
        assert!(err.contains("stop"));
        req.stop = None;
        req.max_tokens = Some(0);
        let err = validate_chat_request(&req).unwrap_err();
        assert!(err.contains("max_tokens"));
        req.max_tokens = None;
        // Text mode remains combinable with tools/stop.
        req.response_format = Some(json!({"type": "text"}));
        req.tools = Some(json!([{"type": "function", "function": {"name": "f"}}]));
        req.stop = Some(StopSeq::One("END".into()));
        assert!(validate_chat_request(&req).is_ok());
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
            stats: GenerationStats {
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
        }
    }

    async fn run_chat_stream(
        messages: Vec<GenMessage>,
        include_usage: bool,
        parse_tools: bool,
    ) -> Vec<Value> {
        let (tx, rx) = tokio::sync::mpsc::channel(messages.len() + 4);
        for msg in messages {
            tx.send(msg).await.unwrap();
        }
        drop(tx);
        let resp = chat_sse_stream(
            rx,
            crate::stream::CancelGuard::for_test(),
            "chatcmpl-test".to_string(),
            123,
            "test-model".to_string(),
            include_usage,
            parse_tools,
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&bytes);
        let mut out = Vec::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("data: ") {
                if rest.trim() == "[DONE]" {
                    out.push(Value::String("[DONE]".to_string()));
                } else if let Ok(v) = serde_json::from_str::<Value>(rest) {
                    out.push(v);
                }
            }
        }
        out
    }

    fn content_delta(text: &str, reasoning: bool) -> GenMessage {
        GenMessage::Event(loki_engine::StreamEvent::Delta {
            text: text.to_string(),
            reasoning,
        })
    }

    #[test]
    fn non_stream_response_parses_tool_calls() {
        let output = test_output(
            "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "thinking about weather",
            FinishReason::Stop,
        );
        let parsed = tools::parse_tool_calls(&output.content);
        let json = chat_completion_json("chatcmpl-1".into(), 99, "m", &output, Some(&parsed));
        assert_eq!(json["id"], "chatcmpl-1");
        assert_eq!(json["object"], "chat.completion");
        assert_eq!(json["created"], 99);
        assert_eq!(json["model"], "m");
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert!(json["choices"][0]["logprobs"].is_null());
        let msg = &json["choices"][0]["message"];
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["content"], "Let me check.");
        assert_eq!(msg["reasoning_content"], "thinking about weather");
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["type"], "function");
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(json["usage"]["completion_tokens"], 2);
        assert_eq!(json["seed"], 7);

        // Tool-call-only content becomes null and overrides finish_reason length.
        let only = test_output(
            "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
            "",
            FinishReason::Length,
        );
        let parsed = tools::parse_tool_calls(&only.content);
        let json = chat_completion_json("id".into(), 1, "m", &only, Some(&parsed));
        let msg = &json["choices"][0]["message"];
        assert!(msg["content"].is_null());
        assert!(msg.get("reasoning_content").is_none());
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            msg["tool_calls"][0]["function"]["arguments"],
            "{}".to_string()
        );
    }

    #[test]
    fn non_stream_without_tools_or_markup_is_unchanged() {
        let raw = "Hello <tool_call>{\"name\":\"x\"}</tool_call>";
        let output = test_output(raw, "", FinishReason::Stop);
        let json = chat_completion_json("id".into(), 1, "m", &output, None);
        let msg = &json["choices"][0]["message"];
        assert_eq!(msg["content"], raw);
        assert!(msg.get("tool_calls").is_none());
        assert_eq!(json["choices"][0]["finish_reason"], "stop");

        // Parsing enabled but no markup: same response.
        let plain = test_output("plain answer", "", FinishReason::Length);
        let parsed = tools::parse_tool_calls(&plain.content);
        let json = chat_completion_json("id".into(), 1, "m", &plain, Some(&parsed));
        assert_eq!(json["choices"][0]["message"]["content"], "plain answer");
        assert!(json["choices"][0]["message"]
            .as_object()
            .unwrap()
            .get("tool_calls")
            .is_none());
        assert_eq!(json["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn request_parses_tools_and_tool_choice() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "tool_choice": "auto"
        }))
        .unwrap();
        let present = tools::openai_tools_present(&req.tools);
        assert!(present);
        assert!(tools::tools_parse_enabled(
            present,
            req.tool_choice.as_ref()
        ));

        let none_req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "tool_choice": "none"
        }))
        .unwrap();
        assert!(!tools::tools_parse_enabled(
            tools::openai_tools_present(&none_req.tools),
            none_req.tool_choice.as_ref()
        ));

        let no_tools: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(!tools::tools_parse_enabled(
            tools::openai_tools_present(&no_tools.tools),
            no_tools.tool_choice.as_ref()
        ));
    }

    #[tokio::test]
    async fn stream_emits_tool_call_chunks_without_markup_leak() {
        let content = "Let me check. <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
        let output = test_output(content, "", FinishReason::Stop);
        let messages = vec![
            content_delta("Let me check. <tool", false),
            content_delta(
                "_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
                false,
            ),
            GenMessage::Event(loki_engine::StreamEvent::Done(output.stats.clone())),
            GenMessage::Finished(Ok(output)),
        ];
        let chunks = run_chat_stream(messages, true, true).await;
        let mut content_text = String::new();
        let mut tool_chunks = Vec::new();
        let mut finish_reason = None;
        let mut saw_usage_chunk = false;
        let mut saw_done = false;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                saw_done = true;
                continue;
            }
            if chunk["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
            {
                if chunk.get("usage").is_some() {
                    saw_usage_chunk = true;
                }
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(text) = choice["delta"]["content"].as_str() {
                content_text.push_str(text);
            }
            if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
                tool_chunks.extend(calls.iter().cloned());
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish_reason = Some(reason.to_string());
            }
        }
        assert_eq!(content_text, "Let me check.");
        assert!(!content_text.contains("<tool_call>"));
        assert_eq!(tool_chunks.len(), 1);
        let call = &tool_chunks[0];
        assert_eq!(call["index"], 0);
        assert_eq!(call["type"], "function");
        assert!(call["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(call["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert!(saw_usage_chunk);
        assert!(saw_done);
        // Raw SSE bytes do not contain tool markup in content deltas.
        let raw_chunks_json = chunks
            .iter()
            .filter(|c| *c != "[DONE]")
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!raw_chunks_json.contains("<tool_call>"));
    }

    #[tokio::test]
    async fn stream_parses_finished_output_fallback_and_multiple_calls() {
        let content = "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>";
        let output = test_output(content, "", FinishReason::Stop);
        // Only a Finished message (no deltas): parser falls back to output.content.
        let messages = vec![GenMessage::Finished(Ok(output))];
        let chunks = run_chat_stream(messages, false, true).await;
        let mut calls = Vec::new();
        let mut finish_reason = None;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            if let Some(choices) = chunk["choices"].as_array() {
                if choices.is_empty() {
                    continue;
                }
                let choice = &choices[0];
                if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                    calls.extend(arr.iter().cloned());
                }
                if let Some(r) = choice["finish_reason"].as_str() {
                    finish_reason = Some(r.to_string());
                }
            }
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["index"], 0);
        assert_eq!(calls[1]["index"], 1);
        assert_eq!(calls[0]["function"]["name"], "a");
        assert_eq!(calls[1]["function"]["name"], "b");
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    async fn stream_without_tools_leaves_markup_as_text() {
        let content = "hi <tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>";
        let output = test_output(content, "", FinishReason::Stop);
        let messages = vec![
            content_delta(content, false),
            GenMessage::Finished(Ok(output)),
        ];
        let chunks = run_chat_stream(messages, false, false).await;
        let mut text = String::new();
        let mut finish_reason = None;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(t) = choice["delta"]["content"].as_str() {
                text.push_str(t);
            }
            if let Some(r) = choice["finish_reason"].as_str() {
                finish_reason = Some(r.to_string());
            }
        }
        assert_eq!(text, content);
        assert_eq!(finish_reason.as_deref(), Some("stop"));
    }
}
