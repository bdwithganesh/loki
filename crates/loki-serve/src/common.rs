//! Request/response helpers shared by the API handlers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use axum::response::Response;
use loki_engine::EngineError;
use serde::Deserialize;

use crate::state::{openai_error, RequestId};

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSeq {
    One(String),
    Many(Vec<String>),
}

/// Normalise `stop` and cap the number of stop strings.
pub fn parse_stop(stop: Option<StopSeq>) -> Result<Vec<String>, String> {
    let raw = match stop {
        None => Vec::new(),
        Some(StopSeq::One(s)) => vec![s],
        Some(StopSeq::Many(v)) => v,
    };
    let stops: Vec<String> = raw.into_iter().filter(|s| !s.is_empty()).collect();
    if stops.len() > 32 {
        return Err("at most 32 stop strings are supported".to_string());
    }
    Ok(stops)
}

pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn new_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{prefix}{:016x}{:04x}", t ^ n.rotate_left(17), n & 0xffff)
}

/// Classify an engine error into an HTTP status and a readable message.
pub fn classify_engine_error(err: &EngineError) -> (StatusCode, &'static str, String) {
    match err {
        EngineError::ContextLengthExceeded { needed, capacity } => (
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            format!(
                "This model's context capacity is {capacity} tokens, but the request needs {needed} tokens."
            ),
        ),
        EngineError::EmptyPrompt => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "The prompt must not be empty.".to_string(),
        ),
        EngineError::InvalidSampling(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Invalid sampling parameter: {msg}"),
        ),
        EngineError::InvalidToken(id) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Token id {id} is outside the model vocabulary."),
        ),
        EngineError::Template(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Chat template failed: {msg}"),
        ),
        EngineError::UnsupportedArchitecture(a) => (
            StatusCode::BAD_REQUEST,
            "unsupported_model",
            format!("Unsupported architecture '{a}'."),
        ),
        EngineError::UnsupportedFeature(f) => (
            StatusCode::BAD_REQUEST,
            "unsupported_feature",
            format!("Unsupported feature: {f}"),
        ),
        other => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            other.to_string(),
        ),
    }
}

pub fn engine_error(err: &EngineError, rid: &RequestId) -> Response {
    let (status, code, msg) = classify_engine_error(err);
    let err_type = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        _ => "server_error",
    };
    openai_error(status, err_type, code, msg, rid)
}

pub fn bad_request(code: &str, msg: impl Into<String>, rid: &RequestId) -> Response {
    openai_error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        code,
        msg,
        rid,
    )
}

/// Best-effort mapping of a `finish_reason` for OpenAI endpoints.
pub fn openai_finish_reason(reason: loki_engine::FinishReason) -> &'static str {
    match reason {
        loki_engine::FinishReason::Stop => "stop",
        loki_engine::FinishReason::Length => "length",
        loki_engine::FinishReason::Cancelled => "stop",
    }
}

fn patch_jinja_string_methods(template: &str) -> String {
    template
        .replace(".lstrip('\\n')", "|trim")
        .replace(".rstrip('\\n')", "|trim")
        .replace(".strip('\\n')", "|trim")
        .replace(".strip()", "|trim")
}

/// Render chat messages, retrying once with Python string-method compatibility
/// rewrites when the embedded template uses `.strip()`/`.lstrip()`/`.rstrip()`
/// methods that minijinja does not implement (e.g. Qwen3 templates when tool
/// history contains assistant messages).
pub(crate) fn render_chat_compat(
    engine: &loki_engine::Engine,
    messages: &[loki_engine::ChatMessage],
    opts: &loki_engine::ChatOptions,
) -> Result<String, loki_engine::EngineError> {
    match engine.render_chat(messages, opts) {
        Ok(prompt) => Ok(prompt),
        Err(loki_engine::EngineError::Template(msg))
            if opts.template.is_none()
                && (msg.contains("has no method named strip")
                    || msg.contains("has no method named lstrip")
                    || msg.contains("has no method named rstrip")) =>
        {
            let Some(template) = engine.chat_template() else {
                return Err(loki_engine::EngineError::Template(msg));
            };
            let mut patched = opts.clone();
            patched.template = Some(patch_jinja_string_methods(template));
            engine.render_chat(messages, &patched)
        }
        Err(other) => Err(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_python_strip_methods_for_jinja() {
        let tpl = "{{ (m.split('</think>')|last).lstrip('\\n') }}\n{% if not r.strip() == '' %}{{ r.strip('\\n') }}{% endif %}";
        let out = patch_jinja_string_methods(tpl);
        assert_eq!(
            out,
            "{{ (m.split('</think>')|last)|trim }}\n{% if not r|trim == '' %}{{ r|trim }}{% endif %}"
        );
    }
}
