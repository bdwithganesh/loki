//! Request/response helpers shared by the API handlers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::Response;
use loki_engine::{ChatMessage, ChatOptions, Engine, EngineError, RenderedChat};
use serde::Deserialize;

use crate::state::{anthropic_error, openai_error, RequestId};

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
        EngineError::ContextMemory(reason) => (
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            format!("This computer has not enough memory for a conversation of this length: {reason}. Shorten the conversation or free some memory."),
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
        EngineError::InvalidSpeculative(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Invalid speculative decoding configuration: {msg}"),
        ),
        EngineError::DraftModel(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Draft model error: {msg}"),
        ),
        EngineError::SlotOutOfRange { slot, slots } => (
            StatusCode::NOT_FOUND,
            "slot_not_found",
            format!("Slot {slot} does not exist (engine has {slots} slots)."),
        ),
        EngineError::SlotBusy { slot } => (
            StatusCode::CONFLICT,
            "slot_busy",
            format!("Slot {slot} is busy."),
        ),
        EngineError::SlotCacheEmpty { slot } => (
            StatusCode::CONFLICT,
            "slot_cache_empty",
            format!("Slot {slot} has no cached state."),
        ),
        EngineError::SnapshotNotFound(name) => (
            StatusCode::NOT_FOUND,
            "snapshot_not_found",
            format!("Slot snapshot not found: {name}"),
        ),
        EngineError::InvalidSnapshot(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_snapshot",
            format!("Invalid slot snapshot: {msg}"),
        ),
        EngineError::SnapshotIo(msg) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "snapshot_io_error",
            format!("Slot snapshot I/O error: {msg}"),
        ),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "The model failed to produce a response.".to_string(),
        ),
    }
}

pub fn engine_error(err: &EngineError, rid: &RequestId) -> Response {
    let (status, code, msg) = classify_engine_error(err);
    if status.is_server_error() {
        tracing::error!(request_id = %rid.0, error = %err, "generation request failed");
    }
    let err_type = match status {
        StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND | StatusCode::CONFLICT => {
            "invalid_request_error"
        }
        _ => "server_error",
    };
    openai_error(status, err_type, code, msg, rid)
}

/// Map an Axum JSON extractor rejection to the API-compatible error shape while
/// preserving meaningful HTTP statuses (413 body too large, 415 missing/wrong
/// Content-Type, 400 malformed JSON). `anthropic` selects the Anthropic error
/// envelope.
pub fn json_rejection_response(rej: JsonRejection, anthropic: bool, rid: &RequestId) -> Response {
    let text_lower = rej.body_text().to_ascii_lowercase();
    let status = if text_lower.contains("length limit exceeded")
        || text_lower.contains("failed to buffer the request body")
        || text_lower.contains("request body is too large")
    {
        StatusCode::PAYLOAD_TOO_LARGE
    } else {
        match &rej {
            JsonRejection::MissingJsonContentType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            _ => StatusCode::BAD_REQUEST,
        }
    };
    let (code, msg) = match status {
        StatusCode::PAYLOAD_TOO_LARGE => (
            "payload_too_large",
            format!(
                "Request body is too large (maximum {} MiB, see --max-body-mib).",
                crate::guard::body_limit_mib()
            ),
        ),
        StatusCode::UNSUPPORTED_MEDIA_TYPE => (
            "unsupported_media_type",
            "Content-Type must be application/json.".to_string(),
        ),
        _ => ("invalid_json", rej.body_text()),
    };
    if anthropic {
        let kind = match status {
            StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
            _ => "invalid_request_error",
        };
        anthropic_error(status, kind, msg, rid)
    } else {
        openai_error(status, "invalid_request_error", code, msg, rid)
    }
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

/// Tokens of an answer in a conversation if the client names no limit. Programs that work on
/// code write whole files in one answer, and do not always ask for that much room. The limit
/// only ends a model that repeats itself.
pub const LONGEST_ANSWER: i64 = 32_768;

/// Best-effort mapping of a `finish_reason` for OpenAI endpoints.
pub fn openai_finish_reason(reason: loki_engine::FinishReason) -> &'static str {
    match reason {
        loki_engine::FinishReason::Stop => "stop",
        loki_engine::FinishReason::Length => "length",
        loki_engine::FinishReason::Cancelled => "stop",
    }
}

/// Match a supported Python string-strip call starting at `rest` (which must
/// begin with `.`) and return its byte length.
///
/// Supported forms are `.strip`/`.lstrip`/`.rstrip` with either no argument or
/// one literal argument `'\n'`, `"\n"`, `' '`, or `" "`.
fn match_strip_method(rest: &str) -> Option<usize> {
    let after_dot = rest.strip_prefix('.')?;
    for name in ["strip", "lstrip", "rstrip"] {
        let Some(after_name) = after_dot.strip_prefix(name) else {
            continue;
        };
        let Some(after_open) = after_name.strip_prefix('(') else {
            continue;
        };
        for arg in ["", "'\\n'", "\"\\n\"", "' '", "\" \""] {
            let Some(after_arg) = after_open.strip_prefix(arg) else {
                continue;
            };
            if after_arg.starts_with(')') {
                return Some(1 + name.len() + 1 + arg.len() + 1);
            }
        }
    }
    None
}

/// Rewrite supported Python string-strip calls into Jinja's `trim` filter,
/// skipping single/double-quoted string literals and `{# ... #}` comments so
/// literal text is never altered.
///
/// The rewrite maps `.strip()`, `.strip('\n')`, `.strip("\n")`, `.strip(' ')`,
/// `.strip(" ")` and all corresponding `.lstrip`/`.rstrip` forms to `|trim`.
/// `trim` is stronger than Python's exact strip (it removes all surrounding
/// whitespace and trims both ends for `lstrip`/`rstrip`), which is acceptable
/// for chat-template compatibility.
fn patch_jinja_string_methods(template: &str) -> String {
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // Skip Jinja comments verbatim.
        if bytes[i] == b'{' && bytes.get(i + 1) == Some(&b'#') {
            let end = template[i + 2..]
                .find("#}")
                .map(|rel| i + 2 + rel + 2)
                .unwrap_or(bytes.len());
            out.push_str(&template[i..end]);
            i = end;
            continue;
        }
        // Skip single/double-quoted string literals verbatim, honoring
        // backslash escapes.
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else {
                    i += 1;
                    if b == quote {
                        break;
                    }
                }
            }
            out.push_str(&template[start..i]);
            continue;
        }
        if bytes[i] == b'.' {
            if let Some(consumed) = match_strip_method(&template[i..]) {
                out.push_str("|trim");
                i += consumed;
                continue;
            }
        }
        let ch = template[i..].chars().next().expect("valid char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Render chat messages. Coding tools send several system messages, also in the middle of a
/// conversation. Templates that refuse them get the same texts in the roles they know.
pub(crate) fn render_chat_compat_for_generation(
    engine: &Engine,
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<RenderedChat, EngineError> {
    let first = render_with_string_methods(engine, messages, opts);
    let Err(error @ EngineError::Template(_)) = first else {
        return first;
    };
    for other in [with_one_system(messages), without_system(messages)] {
        if other.len() != messages.len()
            || other.iter().zip(messages).any(|(a, b)| a.role != b.role)
        {
            if let Ok(rendered) = render_with_string_methods(engine, &other, opts) {
                return Ok(rendered);
            }
        }
    }
    Err(error)
}

/// One system message at the beginning, later ones as messages of the user.
fn with_one_system(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let leading = messages.iter().take_while(|m| m.role == "system").count();
    let mut fitted = Vec::with_capacity(messages.len());
    if leading > 0 {
        let texts: Vec<&str> = messages[..leading]
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        fitted.push(ChatMessage::new("system", texts.join("\n\n")));
    }
    for message in &messages[leading..] {
        let mut message = message.clone();
        if message.role == "system" {
            message.role = "user".to_owned();
        }
        fitted.push(message);
    }
    fitted
}

/// The system message as the beginning of what the user says, and never two messages of the
/// user after each other.
fn without_system(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut fitted: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for mut message in with_one_system(messages) {
        if message.role == "system" {
            message.role = "user".to_owned();
        }
        match fitted.last_mut() {
            Some(last) if last.role == "user" && message.role == "user" => {
                last.content.push_str("\n\n");
                last.content.push_str(&message.content);
            }
            _ => fitted.push(message),
        }
    }
    fitted
}

/// Render chat messages, retrying once with Python string-method compatibility
/// rewrites when the embedded template uses supported `.strip()`/`.lstrip()`/
/// `.rstrip()` forms that minijinja does not implement (e.g. Qwen3 templates
/// when tool history contains assistant messages).
fn render_with_string_methods(
    engine: &Engine,
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<RenderedChat, EngineError> {
    match engine.render_chat_for_generation(messages, opts) {
        Ok(rendered) => Ok(rendered),
        Err(EngineError::Template(msg))
            if opts.template.is_none()
                && (msg.contains("has no method named strip")
                    || msg.contains("has no method named lstrip")
                    || msg.contains("has no method named rstrip")) =>
        {
            let Some(template) = engine.chat_template() else {
                return Err(EngineError::Template(msg));
            };
            let mut patched = opts.clone();
            patched.template = Some(patch_jinja_string_methods(template));
            engine.render_chat_for_generation(messages, &patched)
        }
        Err(other) => Err(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_messages_fit_every_template() {
        let say = |role: &str, text: &str| ChatMessage::new(role, text.to_owned());
        let messages = [
            say("system", "A"),
            say("system", "B"),
            say("user", "C"),
            say("system", "D"),
            say("assistant", "E"),
            say("user", "F"),
        ];
        let told = |messages: Vec<ChatMessage>| {
            let told = messages
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content));
            told.collect::<Vec<_>>().join(" | ").replace("\n\n", "+")
        };
        let one = "system: A+B | user: C | user: D | assistant: E | user: F";
        assert_eq!(told(with_one_system(&messages)), one);
        let none = "user: A+B+C+D | assistant: E | user: F";
        assert_eq!(told(without_system(&messages)), none);
    }

    #[test]
    fn patches_python_strip_methods_for_jinja() {
        let tpl = "{{ (m.split('</think>')|last).lstrip('\\n') }}\n{% if not r.strip() == '' %}{{ r.strip('\\n') }}{% endif %}";
        let out = patch_jinja_string_methods(tpl);
        assert_eq!(
            out,
            "{{ (m.split('</think>')|last)|trim }}\n{% if not r|trim == '' %}{{ r|trim }}{% endif %}"
        );
    }

    #[test]
    fn patches_all_supported_strip_forms_and_quotes() {
        let tpl = r#"{{ a.strip() }}|{{ a.strip('\n') }}|{{ a.strip("\n") }}|{{ a.strip(' ') }}|{{ a.strip(" ") }}|{{ a.lstrip() }}|{{ a.lstrip('\n') }}|{{ a.lstrip("\n") }}|{{ a.lstrip(' ') }}|{{ a.lstrip(" ") }}|{{ a.rstrip() }}|{{ a.rstrip('\n') }}|{{ a.rstrip("\n") }}|{{ a.rstrip(' ') }}|{{ a.rstrip(" ") }}"#;
        let out = patch_jinja_string_methods(tpl);
        let expected = "{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}|{{ a|trim }}";
        assert_eq!(out, expected);
        assert_eq!(out.matches("|trim").count(), 15);
        assert!(!out.contains(".strip("));
        assert!(!out.contains(".lstrip("));
        assert!(!out.contains(".rstrip("));
    }

    #[test]
    fn leaves_strings_comments_and_unsupported_forms_untouched() {
        let tpl = r#"{{ "literal .strip() in double" }} {{ 'literal .lstrip("\n") in single' }} {# comment .strip() .lstrip() .rstrip("\n") #}{{ name.strip() }}{{ x.strip('\t') }}{{ x.strip("xy") }}{{ x.strip(None) }}"#;
        let out = patch_jinja_string_methods(tpl);
        let expected = r#"{{ "literal .strip() in double" }} {{ 'literal .lstrip("\n") in single' }} {# comment .strip() .lstrip() .rstrip("\n") #}{{ name|trim }}{{ x.strip('\t') }}{{ x.strip("xy") }}{{ x.strip(None) }}"#;
        assert_eq!(out, expected);

        // Escaped quotes inside double-quoted strings must not end the string early.
        let tpl = r#"{{ "say \" .strip() \" here" }} {{ real.strip("\"") }}"#;
        let out = patch_jinja_string_methods(tpl);
        assert_eq!(out, tpl);

        // Unterminated strings/comments are preserved verbatim without panicking.
        for unterminated in [
            "{{ 'unterminated .strip()",
            "{{ \"unterminated .lstrip('\\n')",
            "{# unterminated comment .strip()",
        ] {
            assert_eq!(patch_jinja_string_methods(unterminated), unterminated);
        }
    }
}
