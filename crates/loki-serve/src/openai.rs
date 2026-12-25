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
    GenerationStats, JsonConstraint, LogprobsConfig, SamplingParams, TokenLogprobEntry,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::common::{
    bad_request, classify_engine_error, engine_error, new_id, openai_finish_reason, parse_stop,
    unix_now, StopSeq,
};
use crate::multimodal;
use crate::state::{openai_error, AppState, RequestId};
use crate::stream::{
    collect_generation, guarded_stream, spawn_generation, CancelGuard, GenMessage,
};
use crate::tools::{self, ParsedToolCalls, StreamAction, ToolSchemas, ToolStreamParser};
use crate::work::Work;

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
    pub logit_bias: Option<Value>,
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
    let (messages, _) = build_chat_messages_inner(req, false)?;
    Ok(messages)
}

/// Convert OpenAI messages to engine chat messages, accepting image content
/// parts (`image_url`, `input_image`, `image`) with validated sources.
pub fn build_chat_messages_with_images(
    req: &ChatCompletionRequest,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    build_chat_messages_inner(req, true)
}

fn build_chat_messages_inner(
    req: &ChatCompletionRequest,
    allow_images: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    if req.messages.is_empty() {
        return Err("'messages' must contain at least one message".to_string());
    }
    let mut out = Vec::with_capacity(req.messages.len());
    let mut images: Vec<Vec<u8>> = Vec::new();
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
        let content = if allow_images {
            multimodal::extract_openai_content(
                &m.content,
                &format!("messages[{idx}].content"),
                &mut images,
            )?
        } else {
            content_to_text(&m.content).map_err(|e| format!("messages[{idx}].content: {e}"))?
        };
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
            reasoning: None,
            tool_calls,
            tool_call_id,
            recipient: None,
            end_turn: None,
            render_timestamp: None,
            timestamp: None,
        });
    }
    multimodal::validate_image_list(&images)?;
    Ok((out, images))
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
    // Expose the JSON-schema response format to templates (Muse-Glimmer's
    // template adds a schema instruction to its system message). Other
    // response_format variants (text/json_object) stay grammar-only.
    if let Some(format) = &req.response_format {
        if format.get("type").and_then(Value::as_str) == Some("json_schema") {
            extra
                .entry("response_format".to_string())
                .or_insert_with(|| format.clone());
        }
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
    // An effort says nothing when thinking is off, and templates reject both.
    if let (Some(effort), true) = (&req.reasoning_effort, enable_thinking != Some(false)) {
        if !matches!(effort.to_ascii_lowercase().as_str(), "default" | "auto") {
            extra
                .entry("reasoning_effort".to_string())
                .or_insert_with(|| Value::String(effort.clone()));
        }
    }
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

/// Wire-ready values produced by validating a chat request once: the compiled
/// JSON constraint (if any) and the parsed `logit_bias` pairs. Reusing these
/// avoids compiling `response_format` and parsing `logit_bias` a second time in
/// the handler.
#[derive(Debug)]
struct PreparedChatRequest {
    json_constraint: Option<JsonConstraint>,
    logit_bias: Vec<(u32, f32)>,
}

fn validate_and_prepare_chat_request(
    req: &ChatCompletionRequest,
) -> Result<PreparedChatRequest, String> {
    if let Some(n) = req.n {
        if n != 1 {
            return Err("n > 1 is not supported; request a single completion".to_string());
        }
    }
    if let Some(top) = req.top_logprobs {
        if !(0..=20).contains(&top) {
            return Err("top_logprobs must be an integer between 0 and 20".to_string());
        }
        if req.logprobs != Some(true) {
            return Err("top_logprobs requires logprobs to be true".to_string());
        }
    }
    let logit_bias = parse_logit_bias(req.logit_bias.as_ref())?;
    let json_constraint = compile_response_format(req)?;
    Ok(PreparedChatRequest {
        json_constraint,
        logit_bias,
    })
}

#[cfg(test)]
fn validate_chat_request(req: &ChatCompletionRequest) -> Result<(), String> {
    validate_and_prepare_chat_request(req).map(|_| ())
}

/// Parse an OpenAI `logit_bias` JSON object (`{"<token_id>": bias, ...}`).
/// Empty objects and null are allowed; keys must be canonical non-negative
/// decimal token ids (ASCII digits, no leading zeros except `"0"`) so `"1"` and
/// `"01"` cannot alias the same token, and values must be finite numbers in
/// `[-100, 100]`. Vocabulary bounds are checked separately once the
/// engine/tokenizer is available.
fn parse_logit_bias(value: Option<&Value>) -> Result<Vec<(u32, f32)>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let map = value.as_object().ok_or_else(|| {
        "logit_bias must be a JSON object mapping token-id strings to numeric biases".to_string()
    })?;
    let mut out = Vec::with_capacity(map.len());
    for (key, raw) in map {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "logit_bias key '{key}' must be a non-negative integer token id string"
            ));
        }
        if key.len() > 1 && key.starts_with('0') {
            return Err(format!(
                "logit_bias key '{key}' must be a canonical decimal token id without leading zeros"
            ));
        }
        let id: u32 = key
            .parse()
            .map_err(|_| format!("logit_bias token id '{key}' is out of range"))?;
        let bias = raw
            .as_f64()
            .ok_or_else(|| format!("logit_bias['{key}'] must be a number"))?;
        if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
            return Err(format!(
                "logit_bias['{key}'] must be a finite number in [-100, 100]"
            ));
        }
        out.push((id, bias as f32));
    }
    out.sort_unstable_by_key(|(id, _)| *id);
    // Canonical decimal keys are already unique; keep the explicit check so a
    // future change to key parsing cannot silently alias two entries.
    if let Some(pair) = out.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(format!(
            "logit_bias contains duplicate token id {}",
            pair[0].0
        ));
    }
    Ok(out)
}

fn validate_logit_bias_ids(bias: &[(u32, f32)], n_vocab: usize) -> Result<(), String> {
    for &(id, _) in bias {
        if id as usize >= n_vocab {
            return Err(format!(
                "logit_bias token id {id} is out of range for vocabulary size {n_vocab}"
            ));
        }
    }
    Ok(())
}

fn chat_logprobs_top(req: &ChatCompletionRequest) -> Option<usize> {
    if req.logprobs == Some(true) {
        Some(req.top_logprobs.unwrap_or(0) as usize)
    } else {
        None
    }
}

fn token_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn chat_logprob_entry_value(entry: &TokenLogprobEntry) -> Value {
    let top: Vec<Value> = entry
        .top
        .iter()
        .map(|t| {
            json!({
                "token": token_text(&t.bytes),
                "logprob": t.logprob,
                "bytes": &t.bytes,
            })
        })
        .collect();
    json!({
        "token": token_text(&entry.bytes),
        "logprob": entry.logprob,
        "bytes": &entry.bytes,
        "top_logprobs": top,
    })
}

fn chat_logprobs_value(entries: &[TokenLogprobEntry]) -> Value {
    json!({
        "content": entries.iter().map(chat_logprob_entry_value).collect::<Vec<_>>(),
    })
}

fn attach_chat_logprobs(chunk: &mut Value, pending: &mut Vec<Value>) {
    if pending.is_empty() {
        return;
    }
    let content = std::mem::take(pending);
    if let Some(choice) = chunk
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|a| a.get_mut(0))
    {
        choice["logprobs"] = json!({"content": content});
    }
}

fn completion_logprobs_value(entries: &[TokenLogprobEntry], text_offset_start: usize) -> Value {
    let mut tokens = Vec::with_capacity(entries.len());
    let mut token_logprobs = Vec::with_capacity(entries.len());
    let mut top_logprobs = Vec::with_capacity(entries.len());
    let mut text_offset = Vec::with_capacity(entries.len());
    let mut offset = text_offset_start;
    for entry in entries {
        let token = token_text(&entry.bytes);
        token_logprobs.push(entry.logprob);
        let mut map = Map::new();
        for t in &entry.top {
            map.insert(token_text(&t.bytes), json!(t.logprob));
        }
        top_logprobs.push(Value::Object(map));
        text_offset.push(offset);
        // Offsets count decoded Unicode scalar values over the emitted token text,
        // matching legacy OpenAI / vLLM `len(str)` semantics rather than raw UTF-8
        // byte lengths (which also misalign with lossy-decoded split-UTF-8 tokens).
        offset += token.chars().count();
        tokens.push(token);
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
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

pub(crate) fn chat_sampling_params(
    req: &ChatCompletionRequest,
) -> Result<(SamplingParams, bool), EngineError> {
    let requested = req.max_completion_tokens.or(req.max_tokens);
    let requested = requested.unwrap_or(crate::common::LONGEST_ANSWER);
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
        if !state.answers_to(m) {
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
        token_logprobs: Vec::new(),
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

pub(crate) fn sse_response(
    stream: impl futures_util::Stream<Item = Result<Event, Infallible>> + Send + 'static,
) -> Response {
    let sse = Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .text("keep-alive"),
    );
    uncached(sse.into_response())
}

/// Proxies must pass events on at once.
pub(crate) fn uncached(mut resp: Response) -> Response {
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

/// Merge engine-level reasoning (for example `<think>` tags) with reasoning
/// extracted from an architecture-specific output parser (for example Muse
/// `to=self` messages).
pub(crate) fn combined_reasoning(
    output: &GenerationOutput,
    parsed: Option<&ParsedToolCalls>,
) -> String {
    let extra = parsed.map(|p| p.reasoning.as_str()).unwrap_or("");
    if extra.is_empty() {
        output.reasoning.clone()
    } else if output.reasoning.is_empty() {
        extra.to_string()
    } else {
        format!("{}{}", output.reasoning, extra)
    }
}

fn chat_completion_json(
    id: String,
    created: i64,
    model: &str,
    output: &GenerationOutput,
    parsed: Option<&ParsedToolCalls>,
    include_logprobs: bool,
) -> Value {
    let calls = parsed.map(|p| p.calls.as_slice()).unwrap_or(&[]);
    let content = parsed
        .map(|p| p.text.as_str())
        .unwrap_or(output.content.as_str());
    let mut msg = Map::new();
    msg.insert("role".into(), Value::String("assistant".into()));
    if !calls.is_empty() && content.is_empty() {
        msg.insert("content".into(), Value::Null);
    } else {
        msg.insert("content".into(), Value::String(content.to_string()));
    }
    let reasoning = combined_reasoning(output, parsed);
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".into(), Value::String(reasoning));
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
    let logprobs = if include_logprobs {
        chat_logprobs_value(&output.token_logprobs)
    } else {
        Value::Null
    };
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": logprobs,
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
    mut parser: Option<ToolStreamParser>,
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
    let mut saw_content = false;
    let mut pending_logprobs: Vec<Value> = Vec::new();
    let rest = guarded_stream(rx, guard).flat_map(move |msg| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match msg {
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(entry)) => {
                pending_logprobs.push(chat_logprob_entry_value(&entry));
            }
            GenMessage::Event(loki_engine::StreamEvent::Delta { text, reasoning }) => {
                if reasoning {
                    let delta = json!({"reasoning_content": text});
                    push_chat_delta(
                        &mut events,
                        &id_rest,
                        created,
                        &model_rest,
                        delta,
                        &mut pending_logprobs,
                    );
                } else if let Some(parser) = parser.as_mut() {
                    saw_content = true;
                    for action in parser.feed(&text) {
                        push_stream_action(
                            action,
                            &mut events,
                            &id_rest,
                            created,
                            &model_rest,
                            &mut pending_logprobs,
                        );
                    }
                } else {
                    saw_content = true;
                    push_chat_delta(
                        &mut events,
                        &id_rest,
                        created,
                        &model_rest,
                        json!({"content": text}),
                        &mut pending_logprobs,
                    );
                }
            }
            GenMessage::Event(loki_engine::StreamEvent::Done(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                let mut calls = Vec::new();
                if let Some(active) = parser.as_mut() {
                    if !saw_content && !output.content.is_empty() {
                        for action in active.feed(&output.content) {
                            push_stream_action(
                                action,
                                &mut events,
                                &id_rest,
                                created,
                                &model_rest,
                                &mut pending_logprobs,
                            );
                        }
                    }
                }
                if let Some(active) = parser.take() {
                    let finish = active.finish();
                    if !finish.reasoning.is_empty() {
                        push_chat_delta(
                            &mut events,
                            &id_rest,
                            created,
                            &model_rest,
                            json!({"reasoning_content": finish.reasoning}),
                            &mut pending_logprobs,
                        );
                    }
                    if !finish.text.is_empty() {
                        push_chat_delta(
                            &mut events,
                            &id_rest,
                            created,
                            &model_rest,
                            json!({"content": finish.text}),
                            &mut pending_logprobs,
                        );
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
                // Tokens whose text was consumed by tool markup or otherwise
                // not emitted as a text delta still get a dedicated logprobs
                // chunk so every generated token is represented.
                if !pending_logprobs.is_empty() {
                    let mut chunk =
                        chat_delta_chunk(&id_rest, created, &model_rest, json!({}), None);
                    attach_chat_logprobs(&mut chunk, &mut pending_logprobs);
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

fn push_stream_action(
    action: StreamAction,
    events: &mut Vec<Result<Event, Infallible>>,
    id: &str,
    created: i64,
    model: &str,
    pending_logprobs: &mut Vec<Value>,
) {
    match action {
        StreamAction::Text(piece) => {
            if !piece.is_empty() {
                push_chat_delta(
                    events,
                    id,
                    created,
                    model,
                    json!({"content": piece}),
                    pending_logprobs,
                );
            }
        }
        StreamAction::Reasoning(piece) => {
            if !piece.is_empty() {
                push_chat_delta(
                    events,
                    id,
                    created,
                    model,
                    json!({"reasoning_content": piece}),
                    pending_logprobs,
                );
            }
        }
    }
}

fn push_chat_delta(
    events: &mut Vec<Result<Event, Infallible>>,
    id: &str,
    created: i64,
    model: &str,
    delta: Value,
    pending: &mut Vec<Value>,
) {
    let mut chunk = chat_delta_chunk(id, created, model, delta, None);
    attach_chat_logprobs(&mut chunk, pending);
    events.push(Ok(Event::default().data(chunk.to_string())));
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

/// How the text of a model is taken apart into text, thoughts and calls of tools.
#[derive(Clone)]
pub(crate) struct OutputForm {
    pub(crate) arch: Option<String>,
    /// The tools of the request, if calls of them are looked for.
    pub(crate) schemas: Option<ToolSchemas>,
}

impl OutputForm {
    fn is_muse(&self) -> bool {
        crate::output::is_muse_architecture(self.arch.as_deref())
    }

    pub(crate) fn stream_parser(&self, id_prefix: &str) -> Option<ToolStreamParser> {
        (self.schemas.is_some() || self.is_muse()).then(|| {
            let arch = self.arch.as_deref();
            ToolStreamParser::new_with_tool_parsing(arch, id_prefix, self.schemas.clone())
        })
    }

    pub(crate) fn parse(&self, content: &str, id_prefix: &str) -> Option<ParsedToolCalls> {
        (self.schemas.is_some() || self.is_muse()).then(|| {
            let (arch, schemas) = (self.arch.as_deref(), self.schemas.as_ref());
            tools::parse_output_for_arch(arch, content, id_prefix, schemas)
        })
    }
}

/// A chat request that has been checked and rendered.
pub(crate) struct PreparedChat {
    engine: Engine,
    request: GenerateRequest,
    images: Vec<Vec<u8>>,
    prompt_tokens: usize,
    /// Nothing is to be generated.
    zero: bool,
    pub(crate) output: OutputForm,
    work: Option<Work>,
}

impl PreparedChat {
    pub(crate) fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }
}

pub(crate) fn prepare_chat(
    state: &AppState,
    req: &ChatCompletionRequest,
    rid: &RequestId,
) -> Result<PreparedChat, Response> {
    let bad = |msg: String| bad_request("invalid_request_error", msg, rid);
    let prepared = validate_and_prepare_chat_request(req).map_err(bad)?;
    let engine = state.require_engine().map_err(|_| not_ready(rid))?;
    validate_logit_bias_ids(&prepared.logit_bias, engine.info().n_vocab).map_err(bad)?;
    let (messages, images) = build_chat_messages_with_images(req).map_err(bad)?;
    if !images.is_empty() {
        multimodal::ensure_vision_ready(state).map_err(bad)?;
    }
    let failed = |error: EngineError| engine_error(&error, rid);
    let opts = build_chat_options(req);
    let rendered = crate::common::render_chat_compat_for_generation(&engine, &messages, &opts)
        .map_err(failed)?;
    let prompt = rendered.prompt;
    let prompt_ids = engine.tokenizer().encode_raw(&prompt);
    if prompt_ids.is_empty() {
        return Err(failed(EngineError::EmptyPrompt));
    }
    let capacity = engine.info().context_capacity;
    let needed = prompt_ids.len();
    if images.is_empty() && needed > capacity {
        return Err(failed(EngineError::ContextLengthExceeded {
            needed,
            capacity,
        }));
    }
    let (params, zero) = chat_sampling_params(req).map_err(failed)?;
    let parse_tools = tools::tools_parse_enabled(
        tools::openai_tools_present(&req.tools),
        req.tool_choice.as_ref(),
    );
    let output = OutputForm {
        arch: state.model_info().map(|info| info.architecture),
        schemas: parse_tools
            .then(|| ToolSchemas::new(req.tools.as_ref().and_then(Value::as_array))),
    };
    let muse = output.is_muse();
    let tools = req.tools.as_ref().and_then(Value::as_array);
    let tools = tools.map_or(0, Vec::len);
    let request = GenerateRequest {
        beginnings: rendered.beginnings,
        prompt,
        prompt_tokens: images.is_empty().then_some(prompt_ids),
        params,
        parse_reasoning: !muse,
        starts_in_reasoning: rendered.starts_in_reasoning && !muse,
        json_constraint: prepared.json_constraint,
        logit_bias: prepared.logit_bias,
        logprobs: chat_logprobs_top(req).map(|top| LogprobsConfig { top }),
    };
    Ok(PreparedChat {
        engine,
        request,
        zero: zero && images.is_empty(),
        images,
        prompt_tokens: needed,
        work: Work::of(state, &messages, tools, &output),
        output,
    })
}

pub(crate) async fn begin_chat(
    state: &AppState,
    chat: PreparedChat,
    rid: &RequestId,
) -> Result<(tokio::sync::mpsc::Receiver<GenMessage>, CancelGuard), Response> {
    state.make_way(None);
    let Ok(permit) = state.acquire_slot_permit().await else {
        return Err(crate::state::busy_response(false, rid));
    };
    state.begin_request(&rid.0, chat.prompt_tokens).await;
    Ok(spawn_generation(
        state.clone(),
        chat.engine,
        chat.request,
        chat.images,
        Some(permit),
        chat.work,
    ))
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
    };
    if let Err(resp) = ensure_model(&state, req.model.as_deref(), &rid) {
        return resp;
    }
    let prepared = match prepare_chat(&state, &req, &rid) {
        Ok(prepared) => prepared,
        Err(resp) => return resp,
    };
    let include_logprobs = prepared.request.logprobs.is_some();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let streaming = req.stream.unwrap_or(false);
    let created = unix_now();
    let id = new_id("chatcmpl-");
    let model = state.model_alias();

    if prepared.zero {
        let seed = prepared.request.params.seed.unwrap_or(0);
        let out = zero_output(prepared.prompt_tokens, seed);
        state.record_success(&out.stats);
        if streaming {
            return chat_zero_stream(id, created, model, out, include_usage);
        }
        return Json(chat_completion_json(
            id,
            created,
            &model,
            &out,
            None,
            include_logprobs,
        ))
        .into_response();
    }

    let output = prepared.output.clone();
    let (rx, guard) = match begin_chat(&state, prepared, &rid).await {
        Ok(started) => started,
        Err(resp) => return resp,
    };
    if streaming {
        let parser = output.stream_parser("call_");
        chat_sse_stream(rx, guard, id, created, model, include_usage, parser)
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => {
                let parsed = output.parse(&out.content, "call_");
                Json(chat_completion_json(
                    id,
                    created,
                    &model,
                    &out,
                    parsed.as_ref(),
                    include_logprobs,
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
    pub logit_bias: Option<Value>,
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
    include_logprobs: bool,
    logprobs_offset: usize,
) -> Value {
    let logprobs = if include_logprobs {
        completion_logprobs_value(&output.token_logprobs, logprobs_offset)
    } else {
        Value::Null
    };
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": logprobs,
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
    let mut pending_entries: Vec<TokenLogprobEntry> = Vec::new();
    let mut stream_offset = echo_prefix.chars().count();
    let rest = guarded_stream(rx, guard).flat_map(move |msg| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match msg {
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(entry)) => {
                pending_entries.push(entry);
            }
            GenMessage::Event(loki_engine::StreamEvent::Delta { text, .. }) => {
                if !text.is_empty() {
                    let mut chunk = completion_chunk(&id_rest, created, &model_rest, &text, None);
                    if !pending_entries.is_empty() {
                        let entries = std::mem::take(&mut pending_entries);
                        if let Some(choice) = chunk
                            .get_mut("choices")
                            .and_then(Value::as_array_mut)
                            .and_then(|a| a.get_mut(0))
                        {
                            choice["logprobs"] = completion_logprobs_value(&entries, stream_offset);
                        }
                    }
                    stream_offset += text.chars().count();
                    events.push(Ok(Event::default().data(chunk.to_string())));
                }
            }
            GenMessage::Event(loki_engine::StreamEvent::Done(_)) => {}
            GenMessage::Finished(Ok(output)) => {
                if !pending_entries.is_empty() {
                    let entries = std::mem::take(&mut pending_entries);
                    let mut chunk = completion_chunk(&id_rest, created, &model_rest, "", None);
                    if let Some(choice) = chunk
                        .get_mut("choices")
                        .and_then(Value::as_array_mut)
                        .and_then(|a| a.get_mut(0))
                    {
                        choice["logprobs"] = completion_logprobs_value(&entries, stream_offset);
                    }
                    events.push(Ok(Event::default().data(chunk.to_string())));
                }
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
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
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
    let logprobs_top = match req.logprobs {
        None => None,
        Some(v) if (0..=20).contains(&v) => Some(v as usize),
        Some(_) => {
            return bad_request(
                "invalid_request_error",
                "logprobs must be an integer between 0 and 20",
                &rid,
            )
        }
    };
    let logit_bias = match parse_logit_bias(req.logit_bias.as_ref()) {
        Ok(bias) => bias,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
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
    if let Err(msg) = validate_logit_bias_ids(&logit_bias, engine.info().n_vocab) {
        return bad_request("invalid_request_error", msg, &rid);
    }
    let include_logprobs = logprobs_top.is_some();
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
        return Json(completion_json(
            id,
            created,
            &model,
            &out,
            &prompt_text,
            include_logprobs,
            prompt_text.chars().count(),
        ))
        .into_response();
    }

    let gen_req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: String::new(),
        prompt_tokens: Some(prompt_ids.clone()),
        params,
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias,
        logprobs: logprobs_top.map(|top| LogprobsConfig { top }),
    };
    state.make_way(None);
    let Ok(permit) = state.acquire_slot_permit().await else {
        return crate::state::busy_response(false, &rid);
    };
    state.begin_request(&rid.0, prompt_ids.len()).await;
    let (rx, guard) = spawn_generation(
        state.clone(),
        engine,
        gen_req,
        Vec::new(),
        Some(permit),
        None,
    );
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
                let logprobs_offset = if echo { prompt_text.chars().count() } else { 0 };
                Json(completion_json(
                    id,
                    created,
                    &model,
                    &out,
                    &text,
                    include_logprobs,
                    logprobs_offset,
                ))
                .into_response()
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
        assert_eq!(params.max_tokens, 32_768);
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
        assert!(build_chat_options(&req).extra.is_none());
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
    fn response_format_json_schema_is_forwarded_to_template_extra() {
        let mut req = ChatCompletionRequest::default();
        let schema = json!({
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}
        });
        req.response_format = Some(schema.clone());
        let opts = build_chat_options(&req);
        assert_eq!(
            opts.extra
                .as_ref()
                .and_then(|m| m.get("response_format"))
                .cloned(),
            Some(schema)
        );
        // text/json_object formats stay grammar-only and are not forwarded.
        req.response_format = Some(json!({"type": "json_object"}));
        assert!(build_chat_options(&req)
            .extra
            .as_ref()
            .and_then(|m| m.get("response_format"))
            .is_none());
        req.response_format = None;
        assert!(build_chat_options(&req).extra.is_none());
    }

    #[test]
    fn openai_tool_history_string_arguments_render_for_muse_template() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "muse-glimmer",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\",\"days\":3}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
            ],
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}]
        }))
        .unwrap();
        let messages = build_chat_messages(&req).unwrap();
        let opts = build_chat_options(&req);
        let rendered = loki_engine::render_muse_glimmer_template(&messages, &opts)
            .expect("OpenAI history with JSON-string arguments must render");
        assert!(rendered.contains(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>"
        ), "{rendered}");
        assert!(rendered.contains(
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n</tool_output><|eot|>"
        ), "{rendered}");
    }

    #[test]
    fn rejects_unsupported_request_features() {
        let mut req = ChatCompletionRequest::default();
        req.n = Some(2);
        assert!(validate_chat_request(&req).is_err());
        req.n = Some(1);
        req.logprobs = Some(true);
        assert!(validate_chat_request(&req).is_ok());
        req.top_logprobs = Some(21);
        assert!(validate_chat_request(&req).is_err());
        req.top_logprobs = Some(-1);
        assert!(validate_chat_request(&req).is_err());
        req.top_logprobs = Some(20);
        assert!(validate_chat_request(&req).is_ok());
        req.top_logprobs = Some(0);
        assert!(validate_chat_request(&req).is_ok());
        req.logprobs = Some(false);
        assert!(validate_chat_request(&req).is_err()); // top_logprobs requires logprobs: true
        req.top_logprobs = None;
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
            token_logprobs: Vec::new(),
        }
    }

    async fn run_chat_stream_arch(
        messages: Vec<GenMessage>,
        include_usage: bool,
        parse_tools: bool,
        arch: Option<&str>,
    ) -> Vec<Value> {
        let (tx, rx) = tokio::sync::mpsc::channel(messages.len() + 4);
        for msg in messages {
            tx.send(msg).await.unwrap();
        }
        drop(tx);
        let output = OutputForm {
            arch: arch.map(str::to_owned),
            schemas: parse_tools.then(ToolSchemas::default),
        };
        let resp = chat_sse_stream(
            rx,
            crate::stream::CancelGuard::for_test(),
            "chatcmpl-test".to_string(),
            123,
            "test-model".to_string(),
            include_usage,
            output.stream_parser("call_"),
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

    async fn run_chat_stream(
        messages: Vec<GenMessage>,
        include_usage: bool,
        parse_tools: bool,
    ) -> Vec<Value> {
        run_chat_stream_arch(messages, include_usage, parse_tools, None).await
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
        let json =
            chat_completion_json("chatcmpl-1".into(), 99, "m", &output, Some(&parsed), false);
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
        let json = chat_completion_json("id".into(), 1, "m", &only, Some(&parsed), false);
        let msg = &json["choices"][0]["message"];
        assert!(msg["content"].is_null());
        assert!(msg.get("reasoning_content").is_none());
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            msg["tool_calls"][0]["function"]["arguments"],
            "{}".to_string()
        );

        // Logprobs remain populated for all generated tokens even when tool
        // markup is stripped from message.content.
        let mut with_lp = test_output(
            "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
            "",
            FinishReason::Stop,
        );
        with_lp.token_logprobs = vec![lp_entry(
            1,
            b"<tool_call>",
            -0.1,
            &[(1, b"<tool_call>", -0.1)],
        )];
        let parsed = tools::parse_tool_calls(&with_lp.content);
        let json = chat_completion_json("id".into(), 1, "m", &with_lp, Some(&parsed), true);
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert!(json["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            json["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            json["choices"][0]["logprobs"]["content"][0]["token"],
            "<tool_call>"
        );
    }

    #[test]
    fn non_stream_without_tools_or_markup_is_unchanged() {
        let raw = "Hello <tool_call>{\"name\":\"x\"}</tool_call>";
        let output = test_output(raw, "", FinishReason::Stop);
        let json = chat_completion_json("id".into(), 1, "m", &output, None, false);
        let msg = &json["choices"][0]["message"];
        assert_eq!(msg["content"], raw);
        assert!(msg.get("tool_calls").is_none());
        assert_eq!(json["choices"][0]["finish_reason"], "stop");

        // Parsing enabled but no markup: same response.
        let plain = test_output("plain answer", "", FinishReason::Length);
        let parsed = tools::parse_tool_calls(&plain.content);
        let json = chat_completion_json("id".into(), 1, "m", &plain, Some(&parsed), false);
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

    #[tokio::test]
    async fn stream_reasoning_deltas_map_to_reasoning_content() {
        let output = test_output("answer", "thinking", FinishReason::Stop);
        let messages = vec![
            content_delta("think", true),
            content_delta("ing", true),
            content_delta("answer", false),
            GenMessage::Finished(Ok(output)),
        ];
        let chunks = run_chat_stream(messages, false, false).await;
        let mut reasoning = String::new();
        let mut content = String::new();
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            if chunk["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
            {
                continue;
            }
            let delta = &chunk["choices"][0]["delta"];
            if let Some(piece) = delta["reasoning_content"].as_str() {
                reasoning.push_str(piece);
            }
            if let Some(piece) = delta["content"].as_str() {
                content.push_str(piece);
            }
        }
        assert_eq!(reasoning, "thinking");
        assert_eq!(content, "answer");
    }

    #[test]
    fn muse_atem_non_stream_maps_reasoning_content_and_tool_calls() {
        let raw = concat!(
            " to=self<|message|>Need weather.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let output = test_output(raw, "", FinishReason::Stop);
        let parsed = tools::parse_output_for_arch(
            Some("muse-glimmer"),
            &raw,
            "call_",
            Some(&ToolSchemas::default()),
        );
        let json = chat_completion_json(
            "chatcmpl-muse".into(),
            1,
            "muse",
            &output,
            Some(&parsed),
            false,
        );
        let msg = &json["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], "Need weather.");
        assert_eq!(msg["content"], "Checking.");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(
            msg["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Oslo\",\"days\":3}"
        );
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert!(!json.to_string().contains("<|start|>"));
        assert!(!json.to_string().contains("<atem:"));
    }

    #[test]
    fn muse_atem_without_tools_strips_framing_and_reasoning() {
        let raw =
            " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Answer.<|eot|>";
        let parsed = tools::parse_output_for_arch(Some("muse-glimmer"), raw, "call_", None);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.reasoning, "Plan.");
        assert_eq!(parsed.text, "Answer.");
        assert!(parsed.end_turn);
    }

    #[tokio::test]
    async fn muse_atem_stream_chunk_boundary_parity_and_tool_calls() {
        let raw = concat!(
            " to=self<|message|>Need weather.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let output = test_output(raw, "", FinishReason::Stop);
        let mut messages: Vec<GenMessage> = raw
            .chars()
            .map(|c| content_delta(&c.to_string(), false))
            .collect();
        messages.push(GenMessage::Finished(Ok(output)));
        let chunks = run_chat_stream_arch(messages, true, true, Some("muse-glimmer")).await;
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut finish = None;
        let mut done = false;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                done = true;
                continue;
            }
            if chunk["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
            {
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["delta"]["reasoning_content"].as_str() {
                reasoning.push_str(piece);
            }
            if let Some(piece) = choice["delta"]["content"].as_str() {
                content.push_str(piece);
            }
            if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                calls.extend(arr.iter().cloned());
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish = Some(reason.to_string());
            }
        }
        assert_eq!(reasoning, "Need weather.");
        assert_eq!(content, "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Oslo\"}");
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        assert!(done);
        for chunk in &chunks {
            let text = chunk.to_string();
            assert!(!text.contains("<|start|>"), "{text}");
            assert!(!text.contains("<atem:"), "{text}");
        }
    }

    #[test]
    fn deepseek_dsml_non_stream_parses_escaped_parameters() {
        let raw = concat!(
            "Checking.\n<\u{FF5C}DSML\u{FF5C} calls>\n",
            "<\u{FF5C}DSML\u{FF5C} invoke name=\"get_weather\">\n",
            "<\u{FF5C}DSML\u{FF5C} parameter name=\"city\" string=\"true\">A &amp; B</\u{FF5C}DSML\u{FF5C} parameter>\n",
            "<\u{FF5C}DSML\u{FF5C} parameter name=\"days\" string=\"false\">3</\u{FF5C}DSML\u{FF5C} parameter>\n",
            "</\u{FF5C}DSML\u{FF5C} invoke>\n</\u{FF5C}DSML\u{FF5C} calls>\nDone"
        );
        let parsed = tools::parse_tool_calls_for_arch(Some("deepseek_v41"), raw, "call_");
        assert_eq!(parsed.text, "Checking.\n\nDone");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].input, json!({"city": "A & B", "days": 3}));
    }

    #[tokio::test]
    async fn deepseek_dsml_stream_matches_non_stream_across_chunks() {
        let raw = concat!(
            "Checking.\n<\u{FF5C}DSML\u{FF5C} calls>\n",
            "<\u{FF5C}DSML\u{FF5C} invoke name=\"get_weather\">\n",
            "<\u{FF5C}DSML\u{FF5C} parameter name=\"city\" string=\"true\">A &amp; B</\u{FF5C}DSML\u{FF5C} parameter>\n",
            "<\u{FF5C}DSML\u{FF5C} parameter name=\"days\" string=\"false\">3</\u{FF5C}DSML\u{FF5C} parameter>\n",
            "</\u{FF5C}DSML\u{FF5C} invoke>\n</\u{FF5C}DSML\u{FF5C} calls>\nDone"
        );
        let output = test_output(raw, "", FinishReason::Stop);
        let mut messages: Vec<GenMessage> = raw
            .chars()
            .map(|c| content_delta(&c.to_string(), false))
            .collect();
        messages.push(GenMessage::Finished(Ok(output)));
        let chunks = run_chat_stream_arch(messages, false, true, Some("deepseek_v41")).await;
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut finish = None;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            if chunk["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
            {
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["delta"]["content"].as_str() {
                content.push_str(piece);
            }
            if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                calls.extend(arr.iter().cloned());
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish = Some(reason.to_string());
            }
        }
        assert_eq!(content, "Checking.\n\nDone");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            calls[0]["function"]["arguments"],
            "{\"city\":\"A & B\",\"days\":3}"
        );
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    fn lp_entry(
        token_id: u32,
        bytes: &[u8],
        logprob: f32,
        top: &[(u32, &[u8], f32)],
    ) -> TokenLogprobEntry {
        TokenLogprobEntry {
            token_id,
            bytes: bytes.to_vec(),
            logprob,
            top: top
                .iter()
                .map(|&(id, bytes, logprob)| loki_engine::TokenLogprobTop {
                    token_id: id,
                    bytes: bytes.to_vec(),
                    logprob,
                })
                .collect(),
        }
    }

    #[test]
    fn logit_bias_parsing_and_validation() {
        assert!(parse_logit_bias(None).unwrap().is_empty());
        assert!(parse_logit_bias(Some(&Value::Null)).unwrap().is_empty());
        assert!(parse_logit_bias(Some(&json!({}))).unwrap().is_empty());
        let parsed = parse_logit_bias(Some(&json!({"10": 2.5, "2": -100, "3": 100}))).unwrap();
        assert_eq!(parsed, vec![(2, -100.0), (3, 100.0), (10, 2.5)]);
        // Canonical zero and larger ids are accepted.
        assert_eq!(
            parse_logit_bias(Some(&json!({"0": 1.5, "19846": 100}))).unwrap(),
            vec![(0, 1.5), (19846, 100.0)]
        );

        for bad in [
            json!("x"),
            json!([]),
            json!(1),
            json!({"x": 1}),
            json!({"-1": 1}),
            json!({"1.5": 1}),
            json!({" 1": 1}),
            json!({"": 1}),
            json!({"999999999999999999999999": 1}),
            // Non-canonical decimal keys: "01" must not alias token id 1.
            json!({"01": 1}),
            json!({"00": 1}),
            json!({"010": 1}),
            json!({"1": 1, "01": 1}),
        ] {
            assert!(
                parse_logit_bias(Some(&bad)).is_err(),
                "expected rejection for {bad}"
            );
        }
        let err = parse_logit_bias(Some(&json!({"01": 1}))).unwrap_err();
        assert!(err.contains("canonical decimal"), "{err}");
        // Non-ASCII digits are rejected too (Arabic-Indic one).
        let err = parse_logit_bias(Some(&json!({"\u{0661}": 1}))).unwrap_err();
        assert!(err.contains("token id string"), "{err}");
        for bad_value in [
            json!({"1": "x"}),
            json!({"1": true}),
            json!({"1": null}),
            json!({"1": [1]}),
            json!({"1": 101}),
            json!({"1": -101}),
        ] {
            assert!(
                parse_logit_bias(Some(&bad_value)).is_err(),
                "expected rejection for {bad_value}"
            );
        }
        assert!(validate_logit_bias_ids(&[(0, 1.0), (4, -1.0)], 5).is_ok());
        let err = validate_logit_bias_ids(&[(5, 1.0)], 5).unwrap_err();
        assert!(err.contains("out of range"));
        assert!(err.contains("token id 5"));

        // Request validation includes logit_bias syntax and top_logprobs rules.
        let mut req = ChatCompletionRequest::default();
        req.logit_bias = Some(json!({"0": 100}));
        assert!(validate_chat_request(&req).is_ok());
        req.logit_bias = Some(json!({"bad": 1}));
        assert!(validate_chat_request(&req).is_err());
        req.logit_bias = None;
        req.logprobs = Some(false);
        req.top_logprobs = Some(0);
        assert!(validate_chat_request(&req).is_err());
        req.logprobs = None;
        req.top_logprobs = Some(3);
        assert!(validate_chat_request(&req).is_err());
    }

    #[test]
    fn chat_logprobs_response_shape() {
        let mut output = test_output("Hi!", "", FinishReason::Stop);
        output.token_logprobs = vec![
            lp_entry(10, b"H", -0.1, &[(10, b"H", -0.1), (11, b"I", -1.0)]),
            lp_entry(12, b"i!", -0.2, &[(12, b"i!", -0.2), (13, b"hi", -2.0)]),
        ];
        let json = chat_completion_json("id".into(), 1, "m", &output, None, true);
        let lp = &json["choices"][0]["logprobs"];
        let content = lp["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["token"], "H");
        assert_eq!(content[0]["bytes"], json!([72]));
        assert!((content[0]["logprob"].as_f64().unwrap() + 0.1).abs() < 1e-6);
        let top = content[0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(top[0]["token"], "H");
        assert_eq!(top[0]["bytes"], json!([72]));
        assert!(top[0]["logprob"].as_f64().unwrap() >= top[1]["logprob"].as_f64().unwrap());
        assert_eq!(content[1]["token"], "i!");
        assert_eq!(content[1]["bytes"], json!([105, 33]));
        assert_eq!(top[0]["token"], content[0]["token"]);

        // Absent/false logprobs keep the existing null field.
        let plain = chat_completion_json("id".into(), 1, "m", &output, None, false);
        assert!(plain["choices"][0]["logprobs"].is_null());
    }

    #[tokio::test]
    async fn chat_logprobs_streaming_chunks_preserve_text_and_entries() {
        let e0 = lp_entry(10, b"H", -0.1, &[(10, b"H", -0.1), (11, b"I", -1.0)]);
        let e1 = lp_entry(12, b"i!", -0.2, &[(12, b"i!", -0.2), (13, b"hi", -2.0)]);
        let mut output = test_output("Hi!", "", FinishReason::Stop);
        output.token_logprobs = vec![e0.clone(), e1.clone()];
        let messages = vec![
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e0)),
            content_delta("H", false),
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e1)),
            content_delta("i!", false),
            GenMessage::Event(loki_engine::StreamEvent::Done(output.stats.clone())),
            GenMessage::Finished(Ok(output)),
        ];
        let chunks = run_chat_stream(messages, true, false).await;
        let mut text = String::new();
        let mut entries = Vec::new();
        let mut saw_done = false;
        let mut saw_usage = false;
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
                    saw_usage = true;
                }
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["delta"]["content"].as_str() {
                text.push_str(piece);
            }
            if let Some(content) = choice["logprobs"]["content"].as_array() {
                entries.extend(content.iter().cloned());
            }
        }
        assert_eq!(text, "Hi!");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["token"], "H");
        assert_eq!(entries[1]["token"], "i!");
        assert_eq!(entries[1]["bytes"], json!([105, 33]));
        assert!(saw_done && saw_usage);

        // Logprobs-only chunk carries entries for tokens whose text was
        // swallowed (e.g. stripped tool markup) without altering content.
        let markup0 = "<tool_call>";
        let markup1 = "{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
        let e0 = lp_entry(
            20,
            markup0.as_bytes(),
            -0.5,
            &[(20, markup0.as_bytes(), -0.5)],
        );
        let e1 = lp_entry(
            21,
            markup1.as_bytes(),
            -0.4,
            &[(21, markup1.as_bytes(), -0.4)],
        );
        let mut marked = test_output(&format!("{markup0}{markup1}"), "", FinishReason::Stop);
        marked.token_logprobs = vec![e0.clone(), e1.clone()];
        let messages = vec![
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e0)),
            content_delta(markup0, false),
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e1)),
            content_delta(markup1, false),
            GenMessage::Event(loki_engine::StreamEvent::Done(marked.stats.clone())),
            GenMessage::Finished(Ok(marked)),
        ];
        let chunks = run_chat_stream(messages, false, true).await;
        let mut content_text = String::new();
        let mut entries = Vec::new();
        let mut calls = Vec::new();
        let mut finish = None;
        let mut saw_dedicated = false;
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["delta"]["content"].as_str() {
                content_text.push_str(piece);
            }
            if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                calls.extend(arr.iter().cloned());
            }
            if let Some(content) = choice["logprobs"]["content"].as_array() {
                if choice["delta"]
                    .as_object()
                    .map(|o| o.is_empty())
                    .unwrap_or(false)
                {
                    saw_dedicated = true;
                }
                entries.extend(content.iter().cloned());
            }
            if let Some(r) = choice["finish_reason"].as_str() {
                finish = Some(r.to_string());
            }
        }
        assert_eq!(content_text, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "ping");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["token"], markup0);
        assert_eq!(entries[1]["token"], markup1);
        assert!(saw_dedicated);
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn completion_logprobs_response_shape() {
        let mut output = test_output(" Paris is", "", FinishReason::Stop);
        output.token_logprobs = vec![
            lp_entry(
                100,
                " Paris".as_bytes(),
                -0.3,
                &[
                    (100, " Paris".as_bytes(), -0.3),
                    (101, " London".as_bytes(), -1.5),
                ],
            ),
            lp_entry(
                102,
                b" is",
                -0.4,
                &[(102, b" is", -0.4), (103, b" was", -2.0)],
            ),
        ];
        let json = completion_json("cmpl".into(), 1, "m", &output, " Paris is", true, 0);
        let lp = &json["choices"][0]["logprobs"];
        assert_eq!(lp["tokens"], json!([" Paris", " is"]));
        assert_eq!(lp["tokens"].as_array().unwrap().len(), 2);
        assert_eq!(lp["token_logprobs"][0], json!(-0.3f32));
        assert_eq!(lp["token_logprobs"][1], json!(-0.4f32));
        assert_eq!(lp["text_offset"], json!([0, 6]));
        let top = lp["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert!(top[0][" Paris"].as_f64().unwrap() <= 0.0);
        assert!(top[0][" Paris"].as_f64().unwrap() > top[0][" London"].as_f64().unwrap());
        assert!(top[1][" is"].as_f64().unwrap() <= 0.0);

        // Echoed prompt shifts character offsets but not generated token content.
        let echoed = completion_json("cmpl".into(), 1, "m", &output, "Prompt: Paris is", true, 7);
        assert_eq!(
            echoed["choices"][0]["logprobs"]["text_offset"],
            json!([7, 13])
        );
        let plain = completion_json("cmpl".into(), 1, "m", &output, " Paris is", false, 0);
        assert!(plain["choices"][0]["logprobs"].is_null());
    }

    async fn run_completion_stream(
        messages: Vec<GenMessage>,
        include_usage: bool,
        echo_prefix: &str,
    ) -> Vec<Value> {
        let (tx, rx) = tokio::sync::mpsc::channel(messages.len() + 4);
        for msg in messages {
            tx.send(msg).await.unwrap();
        }
        drop(tx);
        let resp = completion_sse_stream(
            rx,
            crate::stream::CancelGuard::for_test(),
            "cmpl-test".to_string(),
            123,
            "test-model".to_string(),
            include_usage,
            echo_prefix.to_string(),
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

    #[tokio::test]
    async fn completion_logprobs_streaming_chunks() {
        let e0 = lp_entry(
            100,
            b" Paris",
            -0.3,
            &[(100, b" Paris", -0.3), (101, b" London", -1.5)],
        );
        let e1 = lp_entry(
            102,
            b" is",
            -0.4,
            &[(102, b" is", -0.4), (103, b" was", -2.0)],
        );
        let mut output = test_output(" Paris is", "", FinishReason::Stop);
        output.token_logprobs = vec![e0.clone(), e1.clone()];
        let messages = vec![
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e0)),
            GenMessage::Event(loki_engine::StreamEvent::Delta {
                text: " Paris".to_string(),
                reasoning: false,
            }),
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e1)),
            GenMessage::Event(loki_engine::StreamEvent::Delta {
                text: " is".to_string(),
                reasoning: false,
            }),
            GenMessage::Event(loki_engine::StreamEvent::Done(output.stats.clone())),
            GenMessage::Finished(Ok(output)),
        ];
        let chunks = run_completion_stream(messages, true, "Prompt:").await;
        let mut text = String::new();
        let mut tokens = Vec::new();
        let mut token_logprobs = Vec::new();
        let mut offsets = Vec::new();
        let mut saw_done = false;
        let mut saw_usage = false;
        let mut finish = None;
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
                    saw_usage = true;
                }
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["text"].as_str() {
                text.push_str(piece);
            }
            let lp = &choice["logprobs"];
            if let Some(arr) = lp["tokens"].as_array() {
                tokens.extend(arr.iter().map(|v| v.as_str().unwrap().to_string()));
            }
            if let Some(arr) = lp["token_logprobs"].as_array() {
                token_logprobs.extend(arr.iter().map(|v| v.as_f64().unwrap()));
            }
            if let Some(arr) = lp["text_offset"].as_array() {
                offsets.extend(arr.iter().map(|v| v.as_i64().unwrap()));
            }
            if let Some(r) = choice["finish_reason"].as_str() {
                finish = Some(r.to_string());
            }
        }
        assert_eq!(text, "Prompt: Paris is");
        assert_eq!(tokens, vec![" Paris".to_string(), " is".to_string()]);
        assert_eq!(token_logprobs.len(), 2);
        assert_eq!(offsets, vec![7, 13]);
        assert_eq!(finish.as_deref(), Some("stop"));
        assert!(saw_done && saw_usage);
    }

    #[test]
    fn json_schema_rejects_huge_property_names_and_required_entries() {
        // 30-100 KB property names fit under the 2 MB body limit but must fail schema
        // validation with a clear 400-class error instead of recursing per byte / overflowing
        // the stack.
        for len in [4096usize, 30_000, 100_000] {
            let name = "x".repeat(len);
            let mut props = Map::new();
            props.insert(name.clone(), json!({"type": "string"}));
            let mut req = ChatCompletionRequest::default();
            req.response_format = Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "big",
                    "schema": {"type": "object", "properties": props, "required": [name]}
                }
            }));
            let err = validate_chat_request(&req).unwrap_err();
            assert!(err.contains("property name is too long"), "{len}: {err}");
            assert!(err.contains("256"), "{len}: {err}");
            // The prepared path used by the handler returns the same validation error.
            let err2 = validate_and_prepare_chat_request(&req).unwrap_err();
            assert_eq!(err, err2);
        }
        // A long required name without a matching property is rejected the same way.
        let long_req = "r".repeat(300);
        let mut req = ChatCompletionRequest::default();
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"name": "bigreq", "schema": {"type": "object", "required": [long_req]}}
        }));
        let err = validate_chat_request(&req).unwrap_err();
        assert!(err.contains("'required' name is too long"), "{err}");

        // Boundary: a 256-byte name is accepted, and a normal schema + logit_bias compile once
        // through the prepared path used by the handler.
        let ok_name = "k".repeat(256);
        let mut props = Map::new();
        props.insert(ok_name.clone(), json!({"type": "integer"}));
        let mut req = ChatCompletionRequest::default();
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "ok",
                "schema": {
                    "type": "object",
                    "properties": props,
                    "required": [ok_name],
                    "additionalProperties": false
                }
            }
        }));
        req.logit_bias = Some(json!({"1": 100}));
        let prepared = validate_and_prepare_chat_request(&req).unwrap();
        assert!(prepared.json_constraint.is_some());
        assert_eq!(prepared.logit_bias, vec![(1, 100.0)]);
        assert!(validate_chat_request(&req).is_ok());
    }

    #[test]
    fn completion_logprobs_text_offsets_count_unicode_scalars() {
        // Multi-byte UTF-8 tokens: offsets are Unicode scalar counts, not byte lengths.
        let e_acute = lp_entry(1, "é".as_bytes(), -0.1, &[(1, "é".as_bytes(), -0.1)]);
        let han = lp_entry(2, "中".as_bytes(), -0.2, &[(2, "中".as_bytes(), -0.2)]);
        let ascii = lp_entry(3, b"a", -0.3, &[(3, b"a", -0.3)]);
        let mut output = test_output("é中a", "", FinishReason::Stop);
        output.token_logprobs = vec![e_acute, han, ascii];
        let echoed_prompt = "héllo "; // 6 chars, 7 bytes
        let json = completion_json(
            "cmpl".into(),
            1,
            "m",
            &output,
            &format!("{echoed_prompt}é中a"),
            true,
            echoed_prompt.chars().count(),
        );
        let lp = &json["choices"][0]["logprobs"];
        assert_eq!(lp["tokens"], json!(["é", "中", "a"]));
        // Echo shifts offsets by 6 chars (not 7 bytes); each token advances by 1 char.
        assert_eq!(lp["text_offset"], json!([6, 7, 8]));
        // Without echo the offsets index the emitted text by character.
        let plain = completion_json("cmpl".into(), 1, "m", &output, "é中a", true, 0);
        assert_eq!(
            plain["choices"][0]["logprobs"]["text_offset"],
            json!([0, 1, 2])
        );
        let text = plain["choices"][0]["text"].as_str().unwrap();
        for (token, offset) in plain["choices"][0]["logprobs"]["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .zip(
                plain["choices"][0]["logprobs"]["text_offset"]
                    .as_array()
                    .unwrap(),
            )
        {
            let start = offset.as_u64().unwrap() as usize;
            let token = token.as_str().unwrap();
            let suffix: String = text.chars().skip(start).collect();
            assert!(
                suffix.starts_with(token),
                "offset {start} -> {suffix:?} should start with {token:?}"
            );
        }

        // Split UTF-8 across token byte slices decodes lossily to replacement characters; the
        // offsets still advance by the character count of each emitted (lossy) token string.
        let split = vec![
            lp_entry(10, &[0xE4, 0xB8], -0.1, &[]),
            lp_entry(11, &[0xAD], -0.2, &[]),
            lp_entry(12, b"!", -0.3, &[]),
        ];
        let value = completion_logprobs_value(&split, 2);
        let tokens = value["tokens"].as_array().unwrap();
        let offsets = value["text_offset"].as_array().unwrap();
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[0].as_str().unwrap().chars().count(), 1);
        assert_eq!(value["text_offset"], json!([2, 3, 4]));
        let mut expected = 2usize;
        for (tok, off) in tokens.iter().zip(offsets) {
            assert_eq!(off.as_u64().unwrap() as usize, expected);
            expected += tok.as_str().unwrap().chars().count();
        }
    }

    #[tokio::test]
    async fn completion_logprobs_streaming_offsets_count_unicode_scalars() {
        let e0 = lp_entry(100, "é".as_bytes(), -0.3, &[(100, "é".as_bytes(), -0.3)]);
        let e1 = lp_entry(102, "中".as_bytes(), -0.4, &[(102, "中".as_bytes(), -0.4)]);
        let e2 = lp_entry(103, b"a", -0.5, &[(103, b"a", -0.5)]);
        let mut output = test_output("é中a", "", FinishReason::Stop);
        output.token_logprobs = vec![e0.clone(), e1.clone(), e2.clone()];
        let messages = vec![
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e0)),
            GenMessage::Event(loki_engine::StreamEvent::Delta {
                text: "é".to_string(),
                reasoning: false,
            }),
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e1)),
            GenMessage::Event(loki_engine::StreamEvent::Delta {
                text: "中".to_string(),
                reasoning: false,
            }),
            GenMessage::Event(loki_engine::StreamEvent::TokenLogprob(e2)),
            GenMessage::Event(loki_engine::StreamEvent::Delta {
                text: "a".to_string(),
                reasoning: false,
            }),
            GenMessage::Event(loki_engine::StreamEvent::Done(output.stats.clone())),
            GenMessage::Finished(Ok(output)),
        ];
        // Echo prefix "héllo " is 6 chars / 7 bytes: the first generated token offset is 6.
        let chunks = run_completion_stream(messages, false, "héllo ").await;
        let mut text = String::new();
        let mut offsets = Vec::new();
        for chunk in &chunks {
            if chunk == "[DONE]" {
                continue;
            }
            if chunk["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
            {
                continue;
            }
            let choice = &chunk["choices"][0];
            if let Some(piece) = choice["text"].as_str() {
                text.push_str(piece);
            }
            if let Some(arr) = choice["logprobs"]["text_offset"].as_array() {
                offsets.extend(arr.iter().map(|v| v.as_i64().unwrap()));
            }
        }
        assert_eq!(text, "héllo é中a");
        assert_eq!(offsets, vec![6, 7, 8]);
        for (start, tok) in offsets.iter().zip(["é", "中", "a"]) {
            let suffix: String = text.chars().skip(*start as usize).collect();
            assert!(
                suffix.starts_with(tok),
                "offset {start} -> {suffix:?} should start with {tok:?}"
            );
        }
    }
}
