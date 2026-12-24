//! Chat templates (minijinja) and reasoning/`<think>` stream parsing.

use std::time::{SystemTime, UNIX_EPOCH};

use loki_tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};

use crate::EngineError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipient: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_turn: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_timestamp: Option<bool>,
    /// Optional display timestamp string for the Muse template's
    /// `render_timestamp` branch; non-string datetime objects (and their
    /// `strftime` formatting) are not representable in `ChatMessage`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            recipient: None,
            end_turn: None,
            render_timestamp: None,
            timestamp: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// Overrides the template embedded in the model.
    pub template: Option<String>,
    /// OpenAI-style tool definitions exposed to the template as `tools`.
    pub tools: Option<serde_json::Value>,
    /// Extra top-level template variables (e.g. `chat_template_kwargs`).
    pub extra: Option<serde_json::Map<String, serde_json::Value>>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            template: None,
            tools: None,
            extra: None,
        }
    }
}

/// ChatML fallback used when a checkpoint carries no chat template.
pub fn chatml_fallback(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn utc_now_parts() -> (i64, i64, i64, i64, i64, i64) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

fn strftime_now(fmt: &str) -> String {
    let (y, m, d, hh, mm, ss) = utc_now_parts();
    fmt.replace("%Y", &format!("{y:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%H", &format!("{hh:02}"))
        .replace("%M", &format!("{mm:02}"))
        .replace("%S", &format!("{ss:02}"))
}

const QWEN4_THINK_OPEN: &str = concat!("<think", ">");
const QWEN4_THINK_CLOSE: &str = concat!("</think", ">");

fn json_truthy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    }
}

/// Append a JSON string using the reference template filter's escaping:
/// UTF-8 literal non-ASCII text with only the standard JSON escapes.
fn qwen4_json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serialize a JSON value the way the embedded template's `tojson` filter does
/// (`ensure_ascii=False`, default `", "` / `": "` separators, insertion-order
/// object keys, no HTML escaping).
fn qwen4_json(value: &serde_json::Value) -> String {
    let mut out = String::new();
    fn write_value(value: &serde_json::Value, out: &mut String) {
        match value {
            serde_json::Value::Null => out.push_str("null"),
            serde_json::Value::Bool(true) => out.push_str("true"),
            serde_json::Value::Bool(false) => out.push_str("false"),
            serde_json::Value::Number(n) => out.push_str(&n.to_string()),
            serde_json::Value::String(s) => qwen4_json_escape(s, out),
            serde_json::Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_value(item, out);
                }
                out.push(']');
            }
            serde_json::Value::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    qwen4_json_escape(k, out);
                    out.push_str(": ");
                    write_value(v, out);
                }
                out.push('}');
            }
        }
    }
    write_value(value, &mut out);
    out
}

/// Python-style JSON string escaping: optional ASCII-only output, literal
/// UTF-8 otherwise, standard JSON escapes, no HTML escaping.
fn python_json_escape(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if ensure_ascii && (c as u32) > 0x7e => {
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    let v = cp - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct PythonJsonStyle<'a> {
    ensure_ascii: bool,
    indent: Option<usize>,
    item_sep: &'a str,
    key_sep: &'a str,
    sort_keys: bool,
}

fn write_python_json(
    value: &serde_json::Value,
    out: &mut String,
    style: &PythonJsonStyle,
    level: usize,
) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(true) => out.push_str("true"),
        serde_json::Value::Bool(false) => out.push_str("false"),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => python_json_escape(s, style.ensure_ascii, out),
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            let mut first = true;
            for item in items {
                if !first {
                    out.push_str(style.item_sep);
                }
                first = false;
                if let Some(width) = style.indent {
                    out.push('\n');
                    for _ in 0..width * (level + 1) {
                        out.push(' ');
                    }
                }
                write_python_json(item, out, style, level + 1);
            }
            if let Some(width) = style.indent {
                out.push('\n');
                for _ in 0..width * level {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            if style.sort_keys {
                keys.sort();
            }
            let mut first = true;
            for key in keys {
                if !first {
                    out.push_str(style.item_sep);
                }
                first = false;
                if let Some(width) = style.indent {
                    out.push('\n');
                    for _ in 0..width * (level + 1) {
                        out.push(' ');
                    }
                }
                python_json_escape(key, style.ensure_ascii, out);
                out.push_str(style.key_sep);
                write_python_json(&map[key], out, style, level + 1);
            }
            if let Some(width) = style.indent {
                out.push('\n');
                for _ in 0..width * level {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}

/// Serialize JSON with Python `json.dumps` semantics (used by the embedded
/// chat templates' `tojson(ensure_ascii=False)` calls): insertion-order keys,
/// `", "` / `": "` separators by default, literal UTF-8 when
/// `ensure_ascii=false`, and no HTML escaping.
fn python_json(value: &serde_json::Value, style: &PythonJsonStyle) -> String {
    let mut out = String::new();
    write_python_json(value, &mut out, style, 0);
    out
}

/// Parse the `indent` argument of `tojson` with Python `json.dumps` semantics:
/// `none`/`undefined` is compact, booleans are integers (`true` -> 1 space,
/// `false` -> 0 spaces with newlines), and non-negative integers set the width.
fn parse_tojson_indent(value: Option<minijinja::Value>) -> Result<Option<usize>, minijinja::Error> {
    let Some(v) = value else {
        return Ok(None);
    };
    if v.is_none() || v.is_undefined() {
        return Ok(None);
    }
    if let Ok(b) = bool::try_from(v.clone()) {
        return Ok(Some(usize::from(b)));
    }
    let width = usize::try_from(v).map_err(|_| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "invalid tojson indent (expected none, a boolean or a non-negative integer)",
        )
    })?;
    Ok(Some(width))
}

/// `tojson` filter with the keyword arguments and the output of the one that
/// Python chat templates are written for: `json.dumps` with `ensure_ascii` off by
/// default, no HTML escaping, `", "` and `": "` between values, and `indent` as
/// `none`, a boolean or a width. It serves all minijinja chat templates.
fn template_tojson(
    value: &minijinja::Value,
    indent_arg: Option<minijinja::Value>,
    args: minijinja::value::Kwargs,
) -> Result<minijinja::Value, minijinja::Error> {
    let ensure_ascii: Option<bool> = args.get("ensure_ascii")?;
    let sort_keys: Option<bool> = args.get("sort_keys")?;
    let separators: Option<minijinja::Value> = args.get("separators")?;
    let indent_value = match indent_arg {
        Some(v) => Some(v),
        None => args.get("indent")?,
    };
    args.assert_all_used()?;
    let indent = parse_tojson_indent(indent_value)?;
    let separators = match separators {
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => {
            let j = serde_json::to_value(&v).map_err(|e| {
                minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    format!("invalid tojson separators: {e}"),
                )
            })?;
            match j.as_array() {
                Some(items) if items.len() == 2 => {
                    let item = items[0].as_str().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "tojson separators must be two strings",
                        )
                    })?;
                    let key = items[1].as_str().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "tojson separators must be two strings",
                        )
                    })?;
                    Some((item.to_string(), key.to_string()))
                }
                _ => {
                    return Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        "tojson separators must be a pair of strings",
                    ))
                }
            }
        }
    };
    let (item_sep, key_sep) = match (&separators, indent) {
        (Some((item, key)), _) => (item.as_str(), key.as_str()),
        (None, Some(_)) => (",", ": "),
        (None, None) => (", ", ": "),
    };
    let json = serde_json::to_value(value).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("cannot serialize to JSON: {e}"),
        )
    })?;
    let style = PythonJsonStyle {
        ensure_ascii: ensure_ascii.unwrap_or(false),
        indent,
        item_sep,
        key_sep,
        sort_keys: sort_keys.unwrap_or(false),
    };
    Ok(minijinja::Value::from(python_json(&json, &style)))
}

/// Python/Jinja `| string` conversion for scalar JSON values.
fn jinja_string_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => "None".to_string(),
        serde_json::Value::Bool(true) => "True".to_string(),
        serde_json::Value::Bool(false) => "False".to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        other => qwen4_json(other),
    }
}

fn json_to_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => qwen4_json(other),
    }
}

fn qwen4_content_type_error(ty: &str) -> EngineError {
    EngineError::Template(format!(
        "Unexpected content part type {ty}. Supported types are text, image, image_url, video, video_url, audio and audio_url."
    ))
}

fn qwen4_render_content(content: Option<&serde_json::Value>) -> Result<String, EngineError> {
    let Some(content) = content else {
        return Ok(String::new());
    };
    match content {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    serde_json::Value::String(s) => out.push_str(s),
                    serde_json::Value::Object(map) => {
                        let type_value = map.get("type");
                        let ty = type_value.and_then(|v| v.as_str()).unwrap_or("");
                        match ty {
                            "text" => {
                                if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                                    out.push_str(t);
                                }
                            }
                            "image" | "image_url" => {
                                out.push_str("<|vision_start|><|image_pad|><|vision_end|>")
                            }
                            "video" | "video_url" => {
                                out.push_str("<|vision_start|><|video_pad|><|vision_end|>")
                            }
                            "audio" | "audio_url" => {
                                out.push_str("<|audio_start|><|audio_pad|><|audio_end|>")
                            }
                            _ => {
                                let ty = type_value
                                    .map(jinja_string_value)
                                    .unwrap_or_else(|| "None".to_string());
                                return Err(qwen4_content_type_error(&ty));
                            }
                        }
                    }
                    _ => return Err(qwen4_content_type_error("None")),
                }
            }
            Ok(out)
        }
        other => Ok(json_to_text(other)),
    }
}

fn qwen4_render_reasoning(reasoning: Option<&serde_json::Value>) -> Result<String, EngineError> {
    let Some(reasoning) = reasoning else {
        return Ok(String::new());
    };
    match reasoning {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    serde_json::Value::String(s) => out.push_str(s),
                    serde_json::Value::Object(map) => {
                        let ty = map.get("type").and_then(|v| v.as_str());
                        if ty.is_none() || ty == Some("text") {
                            if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&json_to_text(item));
                        }
                    }
                    other => out.push_str(&json_to_text(other)),
                }
            }
            Ok(out)
        }
        other => Ok(json_to_text(other)),
    }
}

fn qwen4_render_tools(tools: &serde_json::Value) -> Result<String, EngineError> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    let items = tools
        .as_array()
        .ok_or_else(|| EngineError::Template("tools must be an array".into()))?;
    for tool in items {
        let map = tool.as_object().ok_or_else(|| {
            EngineError::Template("Unexpected tool spec. Expected a function schema dict.".into())
        })?;
        let ty = map.get("type").and_then(|v| v.as_str());
        let value = if ty == Some("function") && map.contains_key("function") {
            tool.clone()
        } else if let Some(f) = map.get("function") {
            serde_json::json!({"type": "function", "function": f})
        } else {
            serde_json::json!({"type": "function", "function": tool})
        };
        out.push_str(&qwen4_json(&value));
        out.push('\n');
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    Ok(out)
}

fn qwen4_render_tool_calls(tool_calls: &serde_json::Value) -> Result<String, EngineError> {
    let Some(calls) = tool_calls.as_array() else {
        return Ok(String::new());
    };
    let mut out = String::new();
    for call in calls {
        let map = call.as_object();
        let function = map
            .and_then(|m| m.get("function"))
            .and_then(|v| v.as_object());
        let (name, arguments) = match function {
            Some(f) => (
                f.get("name").map(jinja_string_value).unwrap_or_default(),
                f.get("arguments"),
            ),
            None => (
                map.and_then(|m| m.get("name"))
                    .map(jinja_string_value)
                    .unwrap_or_default(),
                map.and_then(|m| m.get("arguments")),
            ),
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(&name);
        out.push_str(">\n");
        match arguments {
            Some(serde_json::Value::Object(args)) => {
                for (arg_name, arg_value) in args {
                    out.push_str("<parameter=");
                    out.push_str(&json_to_text(&serde_json::Value::String(arg_name.clone())));
                    out.push_str(">\n");
                    out.push_str(&match arg_value {
                        serde_json::Value::String(s) => s.clone(),
                        other => json_to_text(other),
                    });
                    out.push_str("\n</parameter>\n");
                }
            }
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::String(s)) if s.trim().is_empty() => {}
            Some(_) => {
                return Err(EngineError::Template(
                    "Unexpected argument types. Expected dict.".into(),
                ))
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// Native renderer for the Qwen4 chat template embedded in the GGUF metadata.
/// The template uses a `{% generation %}` loss-mask block that Jinja engines
/// without that extension reject (and a few constructs with differing
/// semantics), so the text layout is reproduced directly here.
fn render_qwen4_template(
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, EngineError> {
    let extra = opts.extra.as_ref();
    let reasoning_effort = match extra.and_then(|m| m.get("reasoning_effort")) {
        None => None,
        Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s))
            if matches!(s.as_str(), "xhigh" | "high" | "low" | "off") =>
        {
            Some(s.clone())
        }
        Some(other) => {
            return Err(EngineError::Template(format!(
            "Unexpected reasoning effort {other}. Supported efforts are xhigh, high, low and off."
        )))
        }
    };
    let effort =
        match (opts.enable_thinking, reasoning_effort.as_deref()) {
            (None, Some(e)) => e.to_string(),
            (None, None) => "high".to_string(),
            (Some(true), Some("off")) => return Err(EngineError::Template(
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
                    .into(),
            )),
            (Some(true), Some(e)) => e.to_string(),
            (Some(true), None) => "high".to_string(),
            (Some(false), Some(e)) if e != "off" => {
                return Err(EngineError::Template(format!(
                "Conflicting thinking settings: enable_thinking=false with reasoning_effort={e}."
            )))
            }
            (Some(false), _) => "off".to_string(),
        };
    let preserve_thinking = match extra.and_then(|m| m.get("preserve_thinking")) {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            return Err(EngineError::Template(
                "Unexpected preserve_thinking. Expected true, false or none.".into(),
            ))
        }
    };

    let raw_messages = serde_json::to_value(messages)
        .map_err(|e| EngineError::Template(format!("failed to serialize messages: {e}")))?;
    let raw_messages = raw_messages
        .as_array()
        .ok_or_else(|| EngineError::Template("messages must be an array".into()))?;

    // Resolve tool-result runs against the explicit tool_call ids of the
    // preceding assistant message.
    let mut ordered: Vec<serde_json::Value> = Vec::with_capacity(raw_messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, serde_json::Value)> = Vec::new();
    let mut unresolved = false;
    let flush = |ordered: &mut Vec<serde_json::Value>,
                 pending: &mut Vec<(Option<usize>, serde_json::Value)>,
                 unresolved: &mut bool| {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| *pos);
        }
        for (_, msg) in pending.drain(..) {
            ordered.push(msg);
        }
        *unresolved = false;
    };
    for (index, message) in raw_messages.iter().enumerate() {
        let is_tool = message.get("role").and_then(|v| v.as_str()) == Some("tool");
        if !is_tool {
            flush(&mut ordered, &mut pending, &mut unresolved);
            call_ids.clear();
            if message.get("role").and_then(|v| v.as_str()) == Some("assistant") {
                if let Some(calls) = message.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        if let Some(id) = call.get("id") {
                            if !id.is_null() {
                                call_ids.push(jinja_string_value(id));
                            }
                        }
                    }
                }
            }
            ordered.push(message.clone());
            continue;
        }
        match message.get("content") {
            Some(serde_json::Value::String(_)) | None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::Array(parts)) => {
                for part in parts {
                    let text_part = part.is_string()
                        || part
                            .as_object()
                            .and_then(|m| m.get("type"))
                            .and_then(|v| v.as_str())
                            == Some("text");
                    if !text_part {
                        unresolved = true;
                    }
                }
            }
            Some(_) => unresolved = true,
        }
        let cid = message.get("tool_call_id").filter(|v| !v.is_null());
        let position = cid.and_then(|cid| {
            let cid = jinja_string_value(cid);
            call_ids.iter().position(|call_id| *call_id == cid)
        });
        if position.is_none() {
            unresolved = true;
        }
        pending.push((position, message.clone()));
        let _ = index;
    }
    flush(&mut ordered, &mut pending, &mut unresolved);

    let mut last_user: Option<usize> = None;
    if !preserve_thinking {
        for (idx, message) in ordered.iter().enumerate() {
            if message.get("role").and_then(|v| v.as_str()) == Some("user") {
                last_user = Some(idx);
            }
        }
    }

    let tools_value = opts.tools.as_ref().filter(|t| json_truthy(t));
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(&effort);
    out.push('.');
    if let Some(tools) = tools_value {
        out.push_str("\n\n");
        out.push_str(&qwen4_render_tools(tools)?);
    }
    out.push_str("<|im_end|>\n");

    for (index, message) in ordered.iter().enumerate() {
        let raw_role = message
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| EngineError::Template("message is missing a string role".into()))?;
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let content = qwen4_render_content(message.get("content"))?;
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !preserve_thinking && last_user.is_some_and(|u| index < u) {
                    String::new()
                } else if let Some(v) = message.get("reasoning_content") {
                    qwen4_render_reasoning(Some(v))?.trim().to_string()
                } else if let Some(v) = message.get("reasoning") {
                    qwen4_render_reasoning(Some(v))?.trim().to_string()
                } else {
                    String::new()
                };
                out.push_str("<|im_start|>assistant\n");
                out.push_str(QWEN4_THINK_OPEN);
                let completion = if effort == "off" && reasoning.is_empty() {
                    out.push_str(QWEN4_THINK_CLOSE);
                    String::new()
                } else {
                    format!("{reasoning}{QWEN4_THINK_CLOSE}")
                };
                out.push_str(&completion);
                out.push_str(content.trim());
                if let Some(calls) = message.get("tool_calls").filter(|v| json_truthy(v)) {
                    out.push_str(&qwen4_render_tool_calls(calls)?);
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&content);
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                return Err(EngineError::Template(format!(
                    "Unexpected message role {other}. Supported roles are system, developer, user, assistant and tool."
                )))
            }
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        out.push_str(QWEN4_THINK_OPEN);
        if effort == "off" {
            out.push_str(QWEN4_THINK_CLOSE);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Native renderer for the GLM-5.3-Flash (`glm5-next`) embedded chat template
// ---------------------------------------------------------------------------

fn glm5_tool_to_json(tool: &serde_json::Value) -> Result<String, EngineError> {
    let map = tool.as_object().ok_or_else(|| {
        EngineError::Template("glm5-next tool definition must be a JSON object".into())
    })?;
    let mut out = String::from("{");
    let mut first = true;
    for (key, value) in map {
        if key == "defer_loading" || key == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push('"');
        out.push_str(key);
        out.push_str("\": ");
        out.push_str(&qwen4_json(value));
    }
    out.push('}');
    Ok(out)
}

/// The reference template compares `id_of(tc) == target` using Jinja's
/// rendered string values, so numeric ids (`1`) match string result ids
/// (`"1"`). Render both sides through the same string conversion.
fn glm5_id_of_tool_call(tc: &serde_json::Value) -> Option<String> {
    let map = tc.as_object()?;
    for key in ["tool_call_id", "id"] {
        if let Some(value) = map.get(key) {
            if json_truthy(value) {
                return Some(jinja_string_value(value));
            }
        }
    }
    None
}

fn glm5_id_of_message(message: &ChatMessage) -> Option<String> {
    message
        .tool_call_id
        .as_ref()
        .filter(|id| !id.is_empty())
        .cloned()
}

fn glm5_tc_id_exists(tcs: &[serde_json::Value], target: &str) -> bool {
    tcs.iter()
        .any(|tc| glm5_id_of_tool_call(tc).as_deref() == Some(target))
}

fn glm5_has_dup_tool_result_id(
    messages: &[ChatMessage],
    lo: usize,
    hi: usize,
    target: &str,
) -> bool {
    let mut count = 0usize;
    for message in &messages[lo..=hi] {
        if glm5_id_of_message(message).as_deref() == Some(target) {
            count += 1;
            if count > 1 {
                return true;
            }
        }
    }
    false
}

fn glm5_tool_response(text: &str) -> String {
    format!("<tool_response>{text}</tool_response>")
}

/// Render the `tool_calls` of an assistant turn. The template emits one
/// leading newline before the call list and one newline after every call.
fn glm5_render_tool_calls(tool_calls: &serde_json::Value) -> Result<String, EngineError> {
    let calls = tool_calls.as_array().ok_or_else(|| {
        EngineError::Template("glm5-next assistant tool_calls must be a JSON array".into())
    })?;
    let mut out = String::from("\n");
    for call in calls {
        if !call.is_object() {
            return Err(EngineError::Template(
                "glm5-next tool call entries must be JSON objects".into(),
            ));
        }
        let target = match call.get("function") {
            Some(value) if json_truthy(value) => {
                if !value.is_object() {
                    return Err(EngineError::Template(
                        "glm5-next tool call 'function' must be a JSON object".into(),
                    ));
                }
                value
            }
            _ => call,
        };
        let name = match target.get("name") {
            Some(serde_json::Value::String(s)) => s.clone(),
            _ => {
                return Err(EngineError::Template(
                    "glm5-next tool call is missing a string name".into(),
                ))
            }
        };
        out.push_str("<tool_call>");
        out.push_str(&name);
        // The reference template iterates `tc.arguments.items()`. Incoming
        // OpenAI-style tool calls frequently carry `arguments` as a JSON
        // string, so parse object strings and treat missing/null as empty.
        let args_map: Option<serde_json::Map<String, serde_json::Value>> = match target
            .get("arguments")
        {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::Object(map)) => Some(map.clone()),
            Some(serde_json::Value::String(text)) => {
                let parsed: serde_json::Value = serde_json::from_str(text).map_err(|e| {
                    EngineError::Template(format!(
                        "glm5-next tool call '{name}' has non-JSON string arguments: {e}"
                    ))
                })?;
                match parsed {
                        serde_json::Value::Object(map) => Some(map),
                        _ => {
                            return Err(EngineError::Template(format!(
                                "glm5-next tool call '{name}' string arguments must decode to a JSON object"
                            )))
                        }
                    }
            }
            Some(_) => {
                return Err(EngineError::Template(format!(
                    "glm5-next tool call '{name}' arguments must be a JSON object"
                )))
            }
        };
        if let Some(map) = args_map {
            for (key, value) in &map {
                out.push_str("<arg_key>");
                out.push_str(key);
                out.push_str("</arg_key><arg_value>");
                match value {
                    serde_json::Value::String(text) => out.push_str(text),
                    other => out.push_str(&qwen4_json(other)),
                }
                out.push_str("</arg_value>");
            }
        }
        out.push_str("</tool_call>");
    }
    out.push('\n');
    Ok(out)
}

/// Native renderer for the GLM-5.3-Flash chat template embedded in the GGUF
/// metadata. The template uses Python methods (`str.strip`, `dict.items`)
/// that minijinja does not provide, so the exact text layout is reproduced
/// directly here (matching the reference Python Jinja render byte-for-byte).
fn render_glm5_template(
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, EngineError> {
    let extra = opts.extra.as_ref();
    let effort = match extra.and_then(|m| m.get("reasoning_effort")) {
        Some(serde_json::Value::String(s)) if matches!(s.as_str(), "low" | "high") => s.as_str(),
        _ => "max",
    };
    let capitalize = |s: &str| {
        let mut chars = s.chars();
        match chars.next() {
            Some(first) => {
                first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
            }
            None => String::new(),
        }
    };
    let clear_thinking = extra
        .and_then(|m| m.get("clear_thinking"))
        .is_some_and(json_truthy);

    let mut out = String::from("[gMASK]<sop>");
    out.push_str("<|system|>Reasoning Effort: ");
    out.push_str(&capitalize(effort));

    if let Some(tools) = opts.tools.as_ref().filter(|t| json_truthy(t)) {
        let tools_arr = tools
            .as_array()
            .ok_or_else(|| EngineError::Template("glm5-next tools must be a JSON array".into()))?;
        out.push_str(
            "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tools_arr {
            if !tool.is_object() {
                return Err(EngineError::Template(
                    "glm5-next tool definitions must be JSON objects".into(),
                ));
            }
            let target = tool.get("function").unwrap_or(tool);
            let defer = target
                .get("defer_loading")
                .map(json_truthy)
                .unwrap_or(false);
            if !defer {
                out.push('\n');
                out.push_str(&glm5_tool_to_json(target)?);
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str(
            "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
        );
    }

    let last_user_index: Option<usize> = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role == "user")
        .map(|(i, _)| i);

    let mut index = 0usize;
    while index < messages.len() {
        let message = &messages[index];
        match message.role.as_str() {
            "user" => {
                out.push_str("<|user|>");
                out.push_str(&message.content);
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                let mut content = message.content.clone();
                let mut reasoning: Option<String> = message.reasoning_content.clone();
                if reasoning.is_none() && content.contains("</think>") {
                    let before = content.split("</think>").next().unwrap_or("");
                    let extracted = before
                        .rsplit_once("<think>")
                        .map(|(_, after)| after)
                        .unwrap_or(before);
                    reasoning = Some(extracted.to_string());
                    content = content
                        .rsplit_once("</think>")
                        .map(|(_, after)| after)
                        .unwrap_or("")
                        .to_string();
                }
                let keep_reasoning = (!clear_thinking || last_user_index.is_none_or(|u| index > u))
                    && reasoning.is_some();
                if keep_reasoning {
                    out.push_str("<think>");
                    out.push_str(reasoning.as_deref().unwrap_or(""));
                    out.push_str("</think>");
                } else {
                    out.push_str("<think></think>");
                }
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }
                if let Some(calls) = message.tool_calls.as_ref().filter(|v| json_truthy(v)) {
                    out.push_str(&glm5_render_tool_calls(calls)?);
                }
            }
            "tool" => {
                let starts_run = index == 0 || messages[index - 1].role != "tool";
                if starts_run {
                    out.push_str("<|observation|>");
                    let block_start = index;
                    let mut block_end = block_start;
                    for (j, m) in messages.iter().enumerate().skip(block_start) {
                        if m.role == "tool" {
                            block_end = j;
                        } else {
                            break;
                        }
                    }
                    let tool_calls: Option<&Vec<serde_json::Value>> =
                        if block_start > 0 && messages[block_start - 1].role == "assistant" {
                            messages[block_start - 1]
                                .tool_calls
                                .as_ref()
                                .filter(|v| json_truthy(v))
                                .and_then(|v| v.as_array())
                        } else {
                            None
                        };
                    let mut can_sort = tool_calls.is_some();
                    if let Some(tcs) = tool_calls {
                        for m in &messages[block_start..=block_end] {
                            match glm5_id_of_message(m) {
                                None => can_sort = false,
                                Some(id) => {
                                    if glm5_has_dup_tool_result_id(
                                        messages,
                                        block_start,
                                        block_end,
                                        &id,
                                    ) || !glm5_tc_id_exists(tcs, &id)
                                    {
                                        can_sort = false;
                                    }
                                }
                            }
                        }
                        for (i, tc) in tcs.iter().enumerate() {
                            let Some(tc_id) = glm5_id_of_tool_call(tc) else {
                                can_sort = false;
                                continue;
                            };
                            for other in tcs.iter().skip(i + 1) {
                                if glm5_id_of_tool_call(other).as_deref() == Some(tc_id.as_str()) {
                                    can_sort = false;
                                }
                            }
                        }
                    }
                    if can_sort {
                        let tcs = tool_calls.expect("can_sort implies tool calls");
                        for tc in tcs {
                            let tc_id = glm5_id_of_tool_call(tc);
                            for m in &messages[block_start..=block_end] {
                                if tc_id
                                    .as_deref()
                                    .is_some_and(|id| glm5_id_of_message(m).as_deref() == Some(id))
                                {
                                    out.push_str(&glm5_tool_response(&m.content));
                                }
                            }
                        }
                    } else {
                        for m in &messages[block_start..=block_end] {
                            out.push_str(&glm5_tool_response(&m.content));
                        }
                    }
                    // Skip the rest of this consecutive tool run.
                    index = block_end;
                }
            }
            "system" => {
                out.push_str("<|system|>");
                out.push_str(&message.content);
            }
            _ => {}
        }
        index += 1;
    }
    if opts.add_generation_prompt {
        out.push_str("<|assistant|><think>");
    }
    Ok(out)
}

/// Whether `template` is the MiniMax-M3 chat template family.
fn is_minimax_template(template: &str) -> bool {
    template.contains("]<]minimax[>[") || template.contains("<mm:think>")
}

/// Recursively remove `null`-valued keys from JSON objects.
fn drop_null_object_keys(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            map.retain(|_, v| !v.is_null());
            for v in map.values_mut() {
                drop_null_object_keys(v);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                drop_null_object_keys(item);
            }
        }
        _ => {}
    }
}

/// Normalize one tool-call-like object in place: parse JSON-string
/// `arguments` into a mapping/array and drop null-valued argument keys.
fn normalize_minimax_arguments(obj: &mut serde_json::Map<String, serde_json::Value>) {
    let Some(args) = obj.get_mut("arguments") else {
        return;
    };
    if let Some(raw) = args.as_str() {
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw) {
            if parsed.is_object() || parsed.is_array() {
                *args = parsed;
            }
        }
    }
    if args.is_object() || args.is_array() {
        drop_null_object_keys(args);
    }
}

/// Normalize OpenAI-style tool calls in `messages` for the MiniMax template,
/// which iterates `arguments` as a mapping.
fn normalize_minimax_tool_calls(messages: &mut [serde_json::Value]) {
    for message in messages {
        let Some(calls) = message.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for call in calls {
            if let Some(func) = call.get_mut("function").and_then(|v| v.as_object_mut()) {
                normalize_minimax_arguments(func);
            } else if let Some(obj) = call.as_object_mut() {
                normalize_minimax_arguments(obj);
            }
        }
    }
}

/// Python string/mapping methods used by chat templates (for example the
/// MiniMax and DeepSeek-V4.1 templates) that minijinja does not provide natively.
fn python_method_callback(
    state: &mut minijinja::State,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> Result<minijinja::Value, minijinja::Error> {
    use minijinja::value::ValueKind;
    use minijinja::{Error, ErrorKind, Value};

    if method == "items" {
        if value.kind() == ValueKind::Map && args.is_empty() {
            return state.apply_filter("items", &[value.clone()]);
        }
        return Err(Error::new(
            ErrorKind::UnknownMethod,
            "items() expects a mapping",
        ));
    }
    if let ("get", ValueKind::Map, [key, default @ ..]) = (method, value.kind(), args) {
        let found = value.get_item(key)?;
        return Ok(match default.first() {
            _ if !found.is_undefined() => found,
            Some(default) => default.clone(),
            None => Value::from(()),
        });
    }
    let Some(text) = value.as_str() else {
        return Err(Error::new(
            ErrorKind::UnknownMethod,
            format!("method '{method}' is only available on strings"),
        ));
    };
    let arg_str = |idx: usize, name: &str| -> Result<String, Error> {
        args.get(idx)
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("{name}() argument {} must be a string", idx + 1),
                )
            })
    };
    let result = match method {
        "split" => {
            let sep = arg_str(0, "split")?;
            if sep.is_empty() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "split() separator must not be empty",
                ));
            }
            let parts: Vec<Value> = text.split(sep.as_str()).map(Value::from).collect();
            Value::from(parts)
        }
        "strip" | "lstrip" | "rstrip" => {
            let chars = match args.first() {
                None => None,
                Some(v) => Some(
                    v.as_str()
                        .ok_or_else(|| {
                            Error::new(
                                ErrorKind::InvalidOperation,
                                format!("{method}() argument must be a string"),
                            )
                        })?
                        .to_string(),
                ),
            };
            let stripped = match (method, &chars) {
                ("strip", None) => text.trim().to_string(),
                ("lstrip", None) => text.trim_start().to_string(),
                ("rstrip", None) => text.trim_end().to_string(),
                ("strip", Some(c)) => text.trim_matches(|ch| c.contains(ch)).to_string(),
                ("lstrip", Some(c)) => text.trim_start_matches(|ch| c.contains(ch)).to_string(),
                ("rstrip", Some(c)) => text.trim_end_matches(|ch| c.contains(ch)).to_string(),
                _ => text.to_string(),
            };
            Value::from(stripped)
        }
        "replace" => {
            let old = arg_str(0, "replace")?;
            let new = arg_str(1, "replace")?;
            Value::from(text.replace(old.as_str(), new.as_str()))
        }
        "startswith" => Value::from(text.starts_with(arg_str(0, "startswith")?.as_str())),
        "endswith" => Value::from(text.ends_with(arg_str(0, "endswith")?.as_str())),
        "lower" => Value::from(text.to_lowercase()),
        "upper" => Value::from(text.to_uppercase()),
        _ => {
            return Err(Error::new(
                ErrorKind::UnknownMethod,
                format!("unknown string method '{method}'"),
            ))
        }
    };
    Ok(result)
}

// ---------------------------------------------------------------------------
// Muse-Glimmer native chat template renderer
// ---------------------------------------------------------------------------

const MUSE_BOS_FALLBACK: &str = "<|begin_of_text|>";
const MUSE_TOOL_DEFS_PREAMBLE: &str = concat!(
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n",
    "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n",
    "...\n</atem:invoke>\n</atem:function_calls>\n\n",
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
    "Here are the functions available in JSONSchema format:\n",
);
const MUSE_TOOL_DEFS_EPILOGUE: &str = concat!(
    "\n\n",
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
    "to=example_tool_name_1.example_function_name_1\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "to=example_tool_name_2.example_function_name_2\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>\n\n",
    "Tool Use Constraints:\n",
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
);

/// Neutralise control sequences in caller-supplied text (`esc` macro).
fn muse_esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Header escaping (`esc_header` macro): `esc` plus newlines to spaces.
fn muse_esc_header(value: &str) -> String {
    muse_esc(value).replace('\r', " ").replace('\n', " ")
}

/// Attribute escaping (`esc_attr` macro): `esc_header` plus HTML entities.
fn muse_esc_attr(value: &str) -> String {
    muse_esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn muse_tojson(value: &serde_json::Value) -> String {
    // Reuse the shared Python-compatible serializer that also backs the
    // `tojson` template filter (literal UTF-8, Python default separators and
    // insertion-order keys).
    python_json(
        value,
        &PythonJsonStyle {
            ensure_ascii: false,
            indent: None,
            item_sep: ", ",
            key_sep: ": ",
            sort_keys: false,
        },
    )
}

fn muse_tojson_string(value: &str) -> String {
    muse_tojson(&serde_json::Value::String(value.to_string()))
}

/// Print an optional JSON value the way Jinja prints an absent field (empty
/// string) versus an explicit value/null (`jinja_string_value`, so null
/// becomes "None" like Python).
fn muse_opt_string(value: Option<&serde_json::Value>) -> String {
    value.map(jinja_string_value).unwrap_or_default()
}

fn muse_message_reasoning(message: &ChatMessage) -> Option<&str> {
    match message
        .reasoning_content
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        Some(value) => Some(value),
        None => message.reasoning.as_deref().filter(|s| !s.is_empty()),
    }
}

/// Render one assistant tool call as ATEM markup (`render_atem` macro).
fn muse_render_atem(tc: &serde_json::Value) -> Result<String, EngineError> {
    let function = tc
        .as_object()
        .and_then(|m| m.get("function"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            EngineError::Template(
                "tool_call is missing a function object with name and arguments".into(),
            )
        })?;
    let name = muse_opt_string(function.get("name"));
    // OpenAI/Anthropic wire history stores function.arguments as a JSON
    // string; the template expects a mapping. Accept a JSON-object string
    // here (equivalent to deserializing before apply_chat_template) and keep
    // rejecting anything that is not an object mapping.
    let parsed_args = function
        .get("arguments")
        .and_then(|value| value.as_str())
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok());
    let args = match (function.get("arguments"), parsed_args.as_ref()) {
        (Some(serde_json::Value::Object(map)), _) => std::borrow::Cow::Borrowed(map),
        (Some(serde_json::Value::String(_)), Some(serde_json::Value::Object(map))) => {
            std::borrow::Cow::Owned(map.clone())
        }
        _ => {
            return Err(EngineError::Template(
                "This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has no JSON parser, so deserialize the arguments string before calling apply_chat_template."
                    .into(),
            ))
        }
    };
    let mut out = String::from("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&muse_esc_attr(&name));
    out.push_str("\">\n");
    for (key, value) in args.iter() {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&muse_esc_attr(key));
        out.push_str("\">");
        match value {
            serde_json::Value::Bool(true) => out.push_str("true"),
            serde_json::Value::Bool(false) => out.push_str("false"),
            serde_json::Value::Null => out.push_str("null"),
            serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
                out.push_str(&muse_esc(&muse_tojson(value)));
            }
            serde_json::Value::Number(n) => out.push_str(&muse_esc(&n.to_string())),
            serde_json::Value::String(s) => out.push_str(&muse_esc(s)),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

/// One function line in the tool metadata/schema sections (`fn_line` macro).
fn muse_fn_line(
    name: &str,
    function: &serde_json::Map<String, serde_json::Value>,
    deferred: bool,
    mode: &str,
) -> String {
    let description_value = function
        .get("description")
        .filter(|v| json_truthy(v))
        .cloned()
        .unwrap_or_else(|| serde_json::Value::String(String::new()));
    let description = jinja_string_value(&description_value);
    if deferred {
        let desc = if mode == "tool_name_only" {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{description} [deferred: use tool_search to load full schema]")
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            muse_esc(&muse_tojson_string(name)),
            muse_esc(&muse_tojson_string(&desc))
        )
    } else {
        let parameters = function
            .get("parameters")
            .filter(|v| json_truthy(v))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let params_str = match &parameters {
            serde_json::Value::Object(map) if map.is_empty() => {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                    .to_string()
            }
            serde_json::Value::Object(map) if !map.contains_key("additionalProperties") => {
                let json = muse_tojson(&parameters);
                format!(
                    "{}, \"additionalProperties\": false}}",
                    &json[..json.len().saturating_sub(1)]
                )
            }
            other => muse_tojson(other),
        };
        format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            muse_esc(&muse_tojson_string(name)),
            muse_esc(&muse_tojson(&description_value)),
            muse_esc(&params_str)
        )
    }
}

/// Tool definitions block (`render_tool_defs` macro).
fn muse_render_tool_defs(tools: &serde_json::Value, mode: &str) -> Result<String, EngineError> {
    let items = tools
        .as_array()
        .ok_or_else(|| EngineError::Template("tools must be an array".into()))?;
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    for tool in items {
        let object = tool
            .as_object()
            .ok_or_else(|| EngineError::Template("tool definition must be an object".into()))?;
        let is_namespace = object.get("type").and_then(|v| v.as_str()) == Some("namespace");
        if is_namespace {
            let ns_deferred = object.get("defer_loading").is_some_and(json_truthy);
            let mut ns_desc = object
                .get("description")
                .filter(|v| json_truthy(v))
                .map(jinja_string_value)
                .unwrap_or_default();
            let members: &[serde_json::Value] = match object.get("tools").filter(|v| json_truthy(v))
            {
                Some(serde_json::Value::Array(items)) => items.as_slice(),
                Some(_) => {
                    return Err(EngineError::Template(
                        "namespace tool 'tools' must be an array".into(),
                    ))
                }
                None => &[],
            };
            let mut flags_t = false;
            let mut flags_f = false;
            for member in members {
                let mfn = member
                    .as_object()
                    .and_then(|m| m.get("function"))
                    .unwrap_or(member);
                let d_is_false = mfn
                    .as_object()
                    .and_then(|m| m.get("defer_loading"))
                    .is_some_and(|v| matches!(v, serde_json::Value::Bool(false)));
                flags_t |= !d_is_false;
                flags_f |= d_is_false;
            }
            if ns_deferred {
                if mode == "tool_name_only" {
                    ns_desc =
                        "[deferred: use tool_search to load descriptions and schemas]".to_string();
                } else {
                    let prefix = if ns_desc.is_empty() {
                        String::new()
                    } else {
                        format!("{ns_desc} ")
                    };
                    ns_desc = format!("{prefix}[deferred: use tool_search to discover functions]");
                }
            }
            let tool_name = muse_opt_string(object.get("name"));
            meta.push_str("\n{\"name\": ");
            meta.push_str(&muse_esc(&muse_tojson_string(&tool_name)));
            meta.push_str(", \"description\": ");
            meta.push_str(&muse_esc(&muse_tojson_string(&ns_desc)));
            if ns_deferred {
                meta.push_str(", \"has_deferred_functions\": true}");
            } else {
                meta.push('}');
            }
            for member in members {
                let mfn_obj = match member.as_object() {
                    Some(m) => match m.get("function") {
                        Some(serde_json::Value::Object(f)) => f,
                        Some(_) => {
                            return Err(EngineError::Template(
                                "namespace tool member field 'function' must be an object".into(),
                            ))
                        }
                        None => m,
                    },
                    None => {
                        return Err(EngineError::Template(
                            "namespace tool member must be an object".into(),
                        ))
                    }
                };
                let explicit_false = mfn_obj
                    .get("defer_loading")
                    .is_some_and(|v| matches!(v, serde_json::Value::Bool(false)));
                let eager = flags_t && flags_f && explicit_false;
                if !ns_deferred || eager || mode == "tool_name_only" {
                    let member_name = muse_opt_string(mfn_obj.get("name"));
                    let deferred = if ns_deferred {
                        !eager
                    } else {
                        mfn_obj.get("defer_loading").is_some_and(json_truthy)
                    };
                    fns.push_str(&muse_fn_line(
                        &format!("{tool_name}.{member_name}"),
                        mfn_obj,
                        deferred,
                        mode,
                    ));
                }
            }
        } else {
            let function = object
                .get("function")
                .and_then(|v| v.as_object())
                .unwrap_or(object);
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let deferred = function.get("defer_loading").is_some_and(json_truthy);
            let name = muse_opt_string(function.get("name"));
            fns.push_str(&muse_fn_line(&name, function, deferred, mode));
        }
    }
    let mut out = String::from(MUSE_TOOL_DEFS_PREAMBLE);
    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str(MUSE_TOOL_DEFS_EPILOGUE);
    Ok(out)
}

/// Valid recipients block (`render_valid_recipients` macro).
fn muse_render_valid_recipients(tools: Option<&serde_json::Value>) -> String {
    let mut out = String::from("Use the appropriate recipient for each message:\n\n");
    let mut recipients: Vec<String> = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(tools) = tools {
        if let Some(items) = tools.as_array() {
            let mut first: Option<String> = None;
            let mut names: Vec<String> = Vec::new();
            for tool in items {
                let ty = tool.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty == "namespace" {
                    let name = muse_opt_string(tool.get("name"));
                    names.push(format!("{name}.*"));
                } else if first.is_none() {
                    let function = tool.get("function").unwrap_or(tool);
                    let name = muse_opt_string(function.get("name"));
                    first = Some(name.clone());
                    names.push(format!("[func_name] (e.g., {name})"));
                }
            }
            names.sort();
            names.dedup();
            for name in &names {
                recipients.push(format!("\"{}\"", muse_esc_header(name)));
            }
            out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn muse_rewrite_instructions(text: &str) -> String {
    text.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

/// Resolve `(no_thinking, strength)` from `ChatOptions`. The template has no
/// reasoning-off mode, so disabled thinking / effort `none`/`off` renders the
/// low strength (8) with a closed empty self message in the generation prompt.
fn muse_resolve_effort(
    extra: Option<&serde_json::Map<String, serde_json::Value>>,
    enable_thinking: Option<bool>,
) -> Result<(bool, u32), EngineError> {
    let raw = match extra.and_then(|m| m.get("reasoning_effort")) {
        Some(value) if json_truthy(value) => {
            if let Some(s) = value.as_str() {
                s.to_string()
            } else {
                return Err(EngineError::Template(format!(
                    "Unsupported reasoning_effort: {}. Expected one of: low, medium, high, xhigh.",
                    jinja_string_value(value)
                )));
            }
        }
        _ => "xhigh".to_string(),
    };
    let effort = match raw.as_str() {
        "minimal" => "low",
        "max" => "xhigh",
        "none" | "off" => {
            return Ok((true, 8));
        }
        "low" | "medium" | "high" | "xhigh" => raw.as_str(),
        other => {
            return Err(EngineError::Template(format!(
                "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."
            )))
        }
    };
    if enable_thinking == Some(false) {
        return Ok((true, 8));
    }
    let strength = match effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    };
    Ok((false, strength))
}

/// Native renderer for the Muse-Glimmer chat template embedded in the GGUF.
///
/// The embedded template contains a `{% generation %}` loss-mask block that
/// generic Jinja engines without that extension reject; this function
/// reproduces its layout for template-valid inputs. It also implements Loki
/// extensions the embedded template lacks: effort aliases `minimal`/`max`,
/// and `enable_thinking=false` or reasoning effort `none`/`off` selecting the
/// least-reasoning (low = 8) path with an empty closed `to=self` message in
/// the generation prompt. This public entry point uses the literal
/// `<|begin_of_text|>`; the tokenizer-aware `render_chat_template` dispatch
/// substitutes the checkpoint's BOS token text.
pub fn render_muse_glimmer_template(
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, EngineError> {
    render_muse_glimmer_with_bos(messages, opts, MUSE_BOS_FALLBACK)
}

fn render_muse_glimmer_with_bos(
    messages: &[ChatMessage],
    opts: &ChatOptions,
    bos_token: &str,
) -> Result<String, EngineError> {
    let extra = opts.extra.as_ref();
    let (no_thinking, strength) = muse_resolve_effort(extra, opts.enable_thinking)?;
    let deferred_mode = match extra.and_then(|m| m.get("deferred_render_mode")) {
        Some(value) if json_truthy(value) => jinja_string_value(value),
        _ => "tool_name_and_description".to_string(),
    };
    let tools = opts.tools.as_ref().filter(|t| json_truthy(t));

    let mut out = String::new();
    out.push_str(bos_token);

    // First system/developer message becomes the rewritten instructions part.
    let mut rest = messages;
    let mut instructions: Option<String> = None;
    if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            let rendered = muse_esc(&first.content);
            let rewritten = muse_rewrite_instructions(&rendered);
            if !rewritten.is_empty() {
                instructions = Some(rewritten);
            }
            rest = &messages[1..];
        }
    }

    let cutoff_date = extra
        .and_then(|m| m.get("cutoff_date"))
        .cloned()
        .unwrap_or_else(|| serde_json::Value::String("2026-02-28".into()));
    let current_date = match extra.and_then(|m| m.get("current_date")) {
        Some(value) => value.clone(),
        None => serde_json::Value::String(strftime_now("%Y-%m-%d")),
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!(
            "Knowledge cutoff: {}.",
            muse_esc(&jinja_string_value(&cutoff_date))
        ),
    ];
    if json_truthy(&current_date) {
        sys_parts.push(format!(
            "Current date: {}.",
            muse_esc(&jinja_string_value(&current_date))
        ));
    }
    if let Some(instructions) = &instructions {
        sys_parts.push(instructions.clone());
    }
    if let Some(tools) = tools {
        let rendered = muse_render_tool_defs(tools, &deferred_mode)?;
        sys_parts.push(rendered.trim().to_string());
    }
    if let Some(response_format) = extra.and_then(|m| m.get("response_format")) {
        let matched = response_format
            .as_object()
            .filter(|m| m.get("type").and_then(|v| v.as_str()) == Some("json_schema"))
            .and_then(|m| m.get("json_schema"))
            .and_then(|v| v.as_object())
            .and_then(|m| m.get("schema"))
            .and_then(|v| v.as_object());
        if let Some(schema) = matched {
            let schema_value = serde_json::Value::Object(schema.clone());
            sys_parts.push(format!(
                "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                muse_esc(&muse_tojson(&schema_value))
            ));
        }
    }
    let strength_present = instructions
        .as_deref()
        .is_some_and(|text| text.to_lowercase().contains("reasoning strength:"));
    if !strength_present {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    sys_parts.push(muse_render_valid_recipients(tools).trim().to_string());
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    // Message loop over `ns.rest`.
    for (index, message) in rest.iter().enumerate() {
        let role = message.role.as_str();
        let end_token = if index + 1 < rest.len() && rest[index + 1].role == role {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(role);
                out.push_str("<|message|>");
                out.push_str(&muse_esc(&message.content));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                if message.render_timestamp.unwrap_or(false) {
                    if let Some(ts) = message.timestamp.as_deref().filter(|s| !s.is_empty()) {
                        out.push('[');
                        out.push_str(&muse_esc_header(ts));
                        out.push_str("] ");
                    }
                }
                out.push_str(&muse_esc(&message.content));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let mut tname = message
                    .name
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_default();
                if tname.is_empty() {
                    if let Some(tcid) = &message.tool_call_id {
                        // The template initializes the resolved name to the
                        // supplied tool_call_id and overwrites it only when a
                        // prior tool call's id matches.
                        let mut resolved = tcid.clone();
                        for m in messages {
                            let Some(calls) = m.tool_calls.as_ref().filter(|v| json_truthy(v))
                            else {
                                continue;
                            };
                            let Some(calls) = calls.as_array() else {
                                continue;
                            };
                            for tc in calls {
                                let id_matches = tc
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .is_some_and(|id| id == tcid);
                                if id_matches {
                                    resolved = muse_opt_string(
                                        tc.get("function").and_then(|f| f.get("name")),
                                    );
                                }
                            }
                        }
                        tname = resolved;
                    }
                }
                if tname.is_empty() {
                    return Err(EngineError::Template(
                        "tool message has no name and no matching tool_call_id".into(),
                    ));
                }
                out.push_str("<|start|>tool ");
                out.push_str(&muse_esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&muse_esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&muse_esc(&message.content));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                let reasoning = muse_message_reasoning(message);
                if let Some(reasoning) = reasoning {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&muse_esc(reasoning));
                    out.push_str("<|eom|>");
                }
                let body = muse_esc(&message.content);
                let tool_calls = message.tool_calls.as_ref().filter(|v| json_truthy(v));
                if let Some(calls) = tool_calls {
                    let calls = calls.as_array().ok_or_else(|| {
                        EngineError::Template("assistant tool_calls must be an array".into())
                    })?;
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (call_index, tc) in calls.iter().enumerate() {
                        let function = tc
                            .as_object()
                            .and_then(|m| m.get("function"))
                            .and_then(|v| v.as_object())
                            .ok_or_else(|| {
                                EngineError::Template(
                                    "tool_call is missing a function object with name and arguments"
                                        .into(),
                                )
                            })?;
                        let name = muse_opt_string(function.get("name"));
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&muse_esc_header(&name));
                        out.push_str("<|message|>");
                        out.push_str(&muse_render_atem(tc)?);
                        out.push_str(if call_index + 1 == calls.len() {
                            end_token
                        } else {
                            "<|eom|>"
                        });
                    }
                } else if !body.is_empty() || reasoning.is_none() {
                    let recipient_raw = message
                        .recipient
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("user");
                    let end_turn = match recipient_raw {
                        "user" => true,
                        "self" | "commentary" => false,
                        _ => message.end_turn.unwrap_or(false),
                    };
                    out.push_str("<|start|>assistant to=");
                    out.push_str(&muse_esc_header(recipient_raw));
                    out.push_str("<|message|>");
                    out.push_str(&body);
                    out.push_str(if end_turn { "<|eot|>" } else { "<|eom|>" });
                }
            }
            _ => {}
        }
    }

    if opts.add_generation_prompt {
        if no_thinking {
            out.push_str("<|start|>assistant to=self<|message|><|eom|><|start|>assistant");
        } else {
            out.push_str("<|start|>assistant");
        }
    }
    Ok(out)
}

/// Clients name more levels of reasoning effort than some templates accept: use the
/// same or the next higher one of `known` (from low to high), else its highest.
/// `none` and `off` turn thinking off. Other names are left to the template.
fn use_known_effort(opts: &mut ChatOptions, known: &[&str]) {
    const LEVELS: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];
    let level = |name: &str| LEVELS.iter().position(|l| *l == name);
    let Some(extra) = opts.extra.as_mut() else {
        return;
    };
    let Some(effort) = extra.get("reasoning_effort").and_then(|v| v.as_str()) else {
        return;
    };
    let effort = effort.to_ascii_lowercase();
    if matches!(effort.as_str(), "none" | "off") && opts.enable_thinking != Some(true) {
        opts.enable_thinking = Some(false);
        extra.remove("reasoning_effort");
    } else if let Some(wanted) = level(&effort) {
        let enough = known.iter().find(|name| level(name) >= Some(wanted));
        if let Some(name) = enough.or(known.last()) {
            extra.insert("reasoning_effort".into(), (*name).into());
        }
    }
}

/// Whether a template reads the arguments of a tool call as a mapping, and does
/// not write a JSON string of them as it is.
fn reads_argument_mappings(template: &str) -> bool {
    let template: String = template.split_whitespace().collect();
    let has = |text: &str| template.contains(text);
    has("arguments.items()")
        || has("arguments|items")
        || has("arguments|tojson") && !has("argumentsisstring")
}

/// Turn the JSON strings in which clients send the arguments of tool calls into
/// the objects they stand for. Other strings stay as they are.
fn parse_tool_arguments(message: &mut ChatMessage) {
    let calls = message.tool_calls.as_mut().and_then(|v| v.as_array_mut());
    for call in calls.into_iter().flatten() {
        let holder = match call.get("function") {
            Some(function) if function.is_object() => &mut call["function"],
            _ => call,
        };
        let Some(arguments) = holder.get_mut("arguments") else {
            continue;
        };
        let parsed = match arguments.as_str() {
            Some(text) if text.trim().is_empty() => Some(serde_json::json!({})),
            Some(text) => serde_json::from_str(text).ok(),
            None => None,
        };
        if let Some(object @ serde_json::Value::Object(_)) = parsed {
            *arguments = object;
        }
    }
}

/// DeepSeek-V4.1 reads the JSON schema of its answer in the leading system
/// message, or in a new empty one. Some of its templates write it themselves.
fn attach_response_schema(
    messages: &mut serde_json::Value,
    extra: Option<&serde_json::Map<String, serde_json::Value>>,
    in_template: bool,
) {
    let schema = extra
        .and_then(|extra| extra.get("response_format"))
        .and_then(|format| format.pointer("/json_schema/schema"));
    let (Some(schema), Some(messages)) = (schema, messages.as_array_mut()) else {
        return;
    };
    if messages.first().is_none_or(|m| m["role"] != "system") {
        messages.insert(0, serde_json::json!({"role": "system", "content": ""}));
    }
    if in_template {
        messages[0]["response_format"] = schema.clone();
        return;
    }
    let text = messages[0]["content"].as_str().unwrap_or_default();
    messages[0]["content"] = serde_json::Value::String(format!(
        "{text}\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
        muse_tojson(schema)
    ));
}

/// Render chat messages with the model's Jinja template (or a ChatML fallback).
pub fn render_chat_template(
    template: Option<&str>,
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    opts: &ChatOptions,
) -> Result<String, EngineError> {
    let template = opts.template.as_deref().or(template);
    let Some(template) = template else {
        return Ok(chatml_fallback(messages, opts.add_generation_prompt));
    };
    let deepseek = template.contains("DeepSeek-V4.1") || template.contains("<｜DSML｜ calls>");
    let qwen4 = template.contains("Reasoning effort is set to ")
        && template.contains("preserve_thinking")
        && template.contains("enable_thinking");
    let glm5 = template.contains("Reasoning Effort: ")
        && template.contains("clear_thinking")
        && template.contains("<|observation|>");

    let mut opts = opts.clone();
    if qwen4 {
        use_known_effort(&mut opts, &["low", "high", "xhigh"]);
    } else if deepseek {
        use_known_effort(&mut opts, &["low", "high", "max"]);
    }
    let opts = &opts;
    let mut messages = messages.to_vec();
    if qwen4 || reads_argument_mappings(template) {
        messages.iter_mut().for_each(parse_tool_arguments);
    }
    let messages = &messages[..];

    if qwen4 {
        return render_qwen4_template(messages, opts);
    }
    if template.contains("atem:function_calls")
        && template.contains("Reasoning effort")
        && template.contains("<|start|>system")
    {
        let bos_token = tokenizer
            .bos_token_id()
            .and_then(|id| tokenizer.token(id))
            .filter(|text| !text.is_empty())
            .unwrap_or(MUSE_BOS_FALLBACK);
        return render_muse_glimmer_with_bos(messages, opts, bos_token);
    }
    if glm5 {
        return render_glm5_template(messages, opts);
    }
    let minimax = is_minimax_template(template);

    let mut env = minijinja::Environment::new();
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        strftime_now(&fmt)
    });
    env.add_filter("tojson", template_tojson);
    // Python string/mapping method compatibility (for example `.items()` on
    // mappings, used by the DeepSeek-V4.1 template, and `.split()`/`.strip()`
    // used by templates such as MiniMax). Registered as a method callback
    // instead of rewriting template text so string literals and arbitrary
    // template content are never altered.
    env.set_unknown_method_callback(python_method_callback);

    let mut msgs = serde_json::to_value(messages)
        .map_err(|e| EngineError::Template(format!("failed to serialize messages: {e}")))?;
    if minimax {
        if let Some(items) = msgs.as_array_mut() {
            normalize_minimax_tool_calls(items);
        }
    }
    if deepseek {
        let in_template = template.contains("response_format");
        attach_response_schema(&mut msgs, opts.extra.as_ref(), in_template);
    }
    let bos_token = tokenizer
        .bos_token_id()
        .and_then(|id| tokenizer.token(id))
        .unwrap_or("")
        .to_string();
    let eos_token = tokenizer
        .eos_token_id()
        .and_then(|id| tokenizer.token(id))
        .unwrap_or("")
        .to_string();
    let mut ctx = serde_json::Map::new();
    ctx.insert("messages".into(), msgs);
    ctx.insert(
        "add_generation_prompt".into(),
        serde_json::Value::Bool(opts.add_generation_prompt),
    );
    ctx.insert("bos_token".into(), serde_json::Value::String(bos_token));
    ctx.insert("eos_token".into(), serde_json::Value::String(eos_token));
    if let Some(thinking) = opts.enable_thinking {
        ctx.insert("enable_thinking".into(), serde_json::Value::Bool(thinking));
    }
    if let Some(tools) = &opts.tools {
        ctx.insert("tools".into(), tools.clone());
    }
    if let Some(extra) = &opts.extra {
        for (k, v) in extra {
            if matches!(
                k.as_str(),
                "messages" | "add_generation_prompt" | "enable_thinking" | "tools"
            ) {
                continue;
            }
            ctx.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    let ctx_value = serde_json::Value::Object(ctx);
    env.render_str(template, minijinja::value::Serde(&ctx_value))
        .map_err(|e| EngineError::Template(e.to_string()))
}

/// Whether a rendered prompt ends with an open `<think>` tag, meaning the
/// first generated tokens belong to the reasoning channel until the closing
/// `</think>` tag appears.
pub fn prompt_ends_with_open_think(prompt: &str) -> bool {
    prompt.trim_end().ends_with("<think>")
}

/// Result of rendering a chat prompt for generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedChat {
    pub prompt: String,
    /// True when this prompt was rendered with a generation prompt and leaves
    /// the model inside an open `<think>` reasoning block (for example the
    /// DeepSeek-V4.1 and Qwen4exp thinking-mode assistant headers).
    pub starts_in_reasoning: bool,
    /// Bytes at the beginning that other conversations have as well: up to the first message
    /// of the user, and up to the first folder that the instructions name near their end.
    pub beginnings: Vec<usize>,
}

/// See [`RenderedChat::beginnings`].
pub(crate) fn beginnings_of(prompt: &str, messages: &[ChatMessage]) -> Vec<usize> {
    let instructions = &prompt[..before_the_user(prompt, messages)];
    let about = instructions.len() * 3 / 5;
    // Programs mostly begin with what is the same everywhere, and say near the end in which
    // folder they work.
    let place = instructions.match_indices(['/', ':']).find_map(|(at, _)| {
        let (before, after) = instructions.split_at(at);
        let begin = if after.starts_with(":\\") {
            let drive = before.ends_with(|last: char| last.is_ascii_alphabetic());
            let begin = at - usize::from(drive);
            let alone = !before[..begin].ends_with(char::is_alphanumeric);
            (drive && alone).then_some(begin)
        } else {
            let home = after.starts_with("/home/") || after.starts_with("/Users/");
            home.then_some(at)
        };
        begin.filter(|&begin| begin > about)
    });
    let ends = place.into_iter().chain([instructions.len()]);
    ends.filter(|&end| end > 0).collect()
}

fn before_the_user(prompt: &str, messages: &[ChatMessage]) -> usize {
    // Enough to recognize a text by.
    const ENOUGH: usize = 80;
    let first = messages.iter().position(|message| message.role == "user");
    let Some(first) = first else {
        return 0;
    };
    // The instructions may quote what the user says.
    let mut after = 0;
    for message in &messages[..first] {
        let text = message.content.trim();
        let from = text.char_indices().rev().take(ENOUGH).last();
        let end = &text[from.map_or(0, |(at, _)| at)..];
        after += prompt[after..].find(end).map_or(0, |at| at + end.len());
    }
    let text = messages[first].content.trim();
    let to = text.char_indices().nth(ENOUGH);
    let begin = &text[..to.map_or(text.len(), |(at, _)| at)];
    let found = prompt[after..].find(begin).filter(|_| !begin.is_empty());
    found.map_or(0, |at| after + at)
}

/// Compute the initial reasoning state for a chat-rendered prompt. Only
/// rendered chat prompts with a generation prompt can start inside `<think>`;
/// raw completion prompts never do, even if they happen to end in `<think>`.
pub fn rendered_chat_starts_in_reasoning(prompt: &str, add_generation_prompt: bool) -> bool {
    add_generation_prompt && prompt_ends_with_open_think(prompt)
}

/// Which channel a piece of generated text belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkChannel {
    Reasoning,
    Content,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkMarker {
    FlexOpen,
    FlexClose,
    ExactOpen,
    ExactClose,
}

const THINK_MARKERS_OUT: &[(&str, ThinkMarker)] = &[
    ("<think", ThinkMarker::FlexOpen),
    ("<mm:think>", ThinkMarker::ExactOpen),
];

const THINK_MARKERS_OUT_MINIMAX: &[(&str, ThinkMarker)] = &[
    ("<think", ThinkMarker::FlexOpen),
    ("<mm:think>", ThinkMarker::ExactOpen),
    // MiniMax non-thinking turns start with a stray closing marker.
    ("</mm:think>", ThinkMarker::ExactClose),
];

const THINK_MARKERS_IN: &[(&str, ThinkMarker)] = &[
    ("</think", ThinkMarker::FlexClose),
    ("</mm:think>", ThinkMarker::ExactClose),
];

/// Incremental parser that separates `<think>...</think>` and
/// `<mm:think>...</mm:think>` reasoning from content.
///
/// Recognises both `<think>` and the `thinking`-style marker (tag followed by
/// newline) used by Qwen3 templates, plus the exact MiniMax `<mm:think>` /
/// `</mm:think>` markers. For MiniMax models ([`Self::with_minimax`]) a stray
/// `</mm:think>` seen outside a reasoning span (the leading prefix of a
/// non-thinking MiniMax turn) is dropped; for every other architecture stray
/// closing tags such as `</think>` (or `</mm:think>`) are emitted literally.
pub struct ThinkParser {
    enabled: bool,
    in_think: bool,
    buf: String,
    /// MiniMax-only stray `</mm:think>` prefix dropping.
    minimax: bool,
    /// The reasoning has just begun or ended: the line breaks that follow belong to
    /// neither side.
    between: bool,
}

impl ThinkParser {
    pub fn new(enabled: bool) -> Self {
        Self::with_options(enabled, false, false)
    }

    /// Construct a parser with architecture-specific marker handling
    /// (`minimax = true` drops a stray leading `</mm:think>`).
    pub fn with_minimax(enabled: bool, minimax: bool) -> Self {
        Self::with_options(enabled, minimax, false)
    }

    /// Create a parser that may start already inside a reasoning block, for
    /// prompts that end with an open `<think>` tag (thinking-mode chat
    /// assistant headers rendered by a thinking-capable template).
    pub fn with_initial_reasoning(enabled: bool, in_think: bool) -> Self {
        Self::with_options(enabled, false, in_think)
    }

    /// Construct a parser with both architecture-specific marker handling and
    /// an explicit initial reasoning state.
    pub fn with_options(enabled: bool, minimax: bool, in_think: bool) -> Self {
        Self {
            enabled,
            in_think: enabled && in_think,
            buf: String::new(),
            minimax,
            between: false,
        }
    }

    /// Parser that starts inside a reasoning block (used when the rendered
    /// chat generation prompt already ends with an open thinking marker such
    /// as GLM-5.3-Flash's `<|assistant|> thinking`).
    pub fn new_in_reasoning(enabled: bool) -> Self {
        Self {
            enabled,
            in_think: enabled,
            buf: String::new(),
            minimax: false,
            between: false,
        }
    }

    pub fn in_reasoning(&self) -> bool {
        self.in_think
    }

    fn emit(&mut self, out: &mut Vec<(ThinkChannel, String)>, mut text: String) {
        if self.between {
            text = text.trim_start_matches(['\r', '\n']).to_string();
            self.between = text.is_empty();
        }
        let channel = if self.in_think {
            ThinkChannel::Reasoning
        } else {
            ThinkChannel::Content
        };
        if text.is_empty() {
            return;
        }
        out.push((channel, text));
    }

    pub fn feed(&mut self, delta: &str) -> Vec<(ThinkChannel, String)> {
        let mut out = Vec::new();
        if !self.enabled {
            if !delta.is_empty() {
                out.push((ThinkChannel::Content, delta.to_string()));
            }
            return out;
        }
        if delta.is_empty() {
            return out;
        }
        self.buf.push_str(delta);

        loop {
            let markers = if self.in_think {
                THINK_MARKERS_IN
            } else if self.minimax {
                THINK_MARKERS_OUT_MINIMAX
            } else {
                THINK_MARKERS_OUT
            };
            let mut best: Option<(usize, &str, ThinkMarker)> = None;
            for &(lit, kind) in markers {
                if let Some(idx) = self.buf.find(lit) {
                    if best.is_none_or(|(best_idx, _, _)| idx < best_idx) {
                        best = Some((idx, lit, kind));
                    }
                }
            }
            let Some((idx, lit, kind)) = best else {
                let hold = markers
                    .iter()
                    .map(|(lit, _)| longest_prefix_suffix_len(&self.buf, lit))
                    .max()
                    .unwrap_or(0);
                let end = self.buf.len() - hold;
                if end > 0 {
                    let text: String = self.buf[..end].to_string();
                    self.emit(&mut out, text);
                    self.buf.drain(..end);
                }
                break;
            };
            if idx > 0 {
                let text: String = self.buf[..idx].to_string();
                self.emit(&mut out, text);
                self.buf.drain(..idx);
            }
            match kind {
                ThinkMarker::ExactOpen | ThinkMarker::ExactClose => {
                    let consume = lit.len();
                    self.buf.drain(..consume);
                    self.in_think = matches!(kind, ThinkMarker::ExactOpen);
                    self.between = true;
                }
                ThinkMarker::FlexOpen | ThinkMarker::FlexClose => {
                    // `buf` now starts with the tag; inspect the follower byte.
                    let after = lit.len();
                    match self.buf.as_bytes().get(after).copied() {
                        None => break, // wait for one more byte to decide
                        Some(b)
                            if b == b'>' || b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' =>
                        {
                            let mut consume = after;
                            if self.buf.as_bytes().get(consume) == Some(&b'>') {
                                consume += 1;
                            }
                            if self.buf.as_bytes().get(consume) == Some(&b'\n') {
                                consume += 1;
                            }
                            self.buf.drain(..consume);
                            self.in_think = matches!(kind, ThinkMarker::FlexOpen);
                            self.between = true;
                        }
                        Some(_) => {
                            // Not actually a tag (e.g. "<thinking"); emit literally.
                            let text: String = self.buf[..after].to_string();
                            self.emit(&mut out, text);
                            self.buf.drain(..after);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<(ThinkChannel, String)> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let text = std::mem::take(&mut self.buf);
            self.emit(&mut out, text);
        }
        out
    }
}

fn longest_prefix_suffix_len(text: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(text.len());
    for len in (1..=max).rev() {
        if !text.is_char_boundary(text.len() - len) {
            continue;
        }
        if tag.starts_with(&text[text.len() - len..]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_parser_splits_tags_across_deltas() {
        let mut p = ThinkParser::new(true);
        let mut all: Vec<(ThinkChannel, String)> = Vec::new();
        for chunk in [
            "Hello ",
            "<thi",
            "nk>\nLet me ",
            "think</th",
            "ink>\nWorld",
            "!",
        ] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for (ch, text) in all {
            match ch {
                ThinkChannel::Reasoning => reasoning.push_str(&text),
                ThinkChannel::Content => content.push_str(&text),
            }
        }
        assert_eq!(reasoning, "Let me think");
        assert_eq!(content, "Hello World!");
    }

    #[test]
    fn think_parser_handles_qwen_newline_marker() {
        let mut p = ThinkParser::new(true);
        let mut all = p.feed("thinking\n\n</think\n\nAnswer");
        all.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for (ch, text) in all {
            match ch {
                ThinkChannel::Reasoning => reasoning.push_str(&text),
                ThinkChannel::Content => content.push_str(&text),
            }
        }
        assert!(reasoning.is_empty());
        assert!(content.contains("Answer"));
    }

    #[test]
    fn chatml_fallback_renders_messages() {
        let msgs = vec![ChatMessage::new("user", "hi")];
        let s = chatml_fallback(&msgs, true);
        assert_eq!(s, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");

        // Generic minijinja rendering: Python-compatible tojson accepts
        // keyword arguments (ensure_ascii, indent, sort_keys, separators).
        let msgs = vec![ChatMessage::new("user", "café")];
        let opts = ChatOptions {
            add_generation_prompt: false,
            enable_thinking: None,
            template: Some(
                "{{ messages[0].content | tojson(ensure_ascii=False) }}|{{ messages[0].content | tojson(ensure_ascii=True) }}|{{ {'b': 1, 'a': [1, 2]} | tojson(indent=2) }}|{{ {'b': 1, 'a': 2} | tojson(sort_keys=True) }}".into(),
            ),
            tools: None,
            extra: None,
        };
        let rendered = render_chat_template(None, &tiny_tokenizer(), &msgs, &opts).unwrap();
        assert_eq!(
            rendered,
            "\"café\"|\"caf\\u00e9\"|{\n  \"b\": 1,\n  \"a\": [\n    1,\n    2\n  ]\n}|{\"a\": 2, \"b\": 1}"
        );
    }

    fn qwen4_options(enable_thinking: Option<bool>) -> ChatOptions {
        ChatOptions {
            add_generation_prompt: true,
            enable_thinking,
            template: None,
            tools: None,
            extra: None,
        }
    }

    #[test]
    fn qwen4_native_renderer_thinking_off_emits_closed_prefix() {
        let msgs = vec![ChatMessage::new("user", "hi")];
        let s = render_qwen4_template(&msgs, &qwen4_options(Some(false))).unwrap();
        let expected = format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\nhi<|im_end|>\n\
             <|im_start|>assistant\n{QWEN4_THINK_OPEN}{QWEN4_THINK_CLOSE}"
        );
        assert_eq!(s, expected);
    }

    #[test]
    fn qwen4_native_renderer_default_thinking_and_roles() {
        let msgs = vec![
            ChatMessage::new("developer", "be brief"),
            ChatMessage::new("user", "hi"),
        ];
        let s = render_qwen4_template(&msgs, &qwen4_options(None)).unwrap();
        let expected = format!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nbe brief<|im_end|>\n\
             <|im_start|>user\nhi<|im_end|>\n\
             <|im_start|>assistant\n{QWEN4_THINK_OPEN}"
        );
        assert_eq!(s, expected);
        // An assistant turn with reasoning and content keeps both inside the
        // think block and trims the content.
        let mut assistant = ChatMessage::new("assistant", " answer ");
        assistant.reasoning_content = Some(" why ".into());
        let msgs = vec![ChatMessage::new("user", "q"), assistant];
        let mut opts = qwen4_options(Some(true));
        opts.add_generation_prompt = false;
        let s = render_qwen4_template(&msgs, &opts).unwrap();
        let expected = format!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\nq<|im_end|>\n\
             <|im_start|>assistant\n{QWEN4_THINK_OPEN}why{QWEN4_THINK_CLOSE}answer<|im_end|>\n"
        );
        assert_eq!(s, expected);
    }

    #[test]
    fn qwen4_native_renderer_rejects_conflicting_thinking_settings() {
        let msgs = vec![ChatMessage::new("user", "hi")];
        let mut opts = qwen4_options(Some(false));
        opts.extra = Some(serde_json::Map::from_iter([(
            "reasoning_effort".to_string(),
            serde_json::Value::String("high".into()),
        )]));
        assert!(matches!(
            render_qwen4_template(&msgs, &opts),
            Err(EngineError::Template(_))
        ));
        let mut opts = qwen4_options(Some(false));
        opts.extra = Some(serde_json::Map::from_iter([(
            "reasoning_effort".to_string(),
            serde_json::Value::String("off".into()),
        )]));
        let s = render_qwen4_template(&msgs, &opts).unwrap();
        assert!(s.contains("Reasoning effort is set to off."));
        // A template with the embedded template's markers dispatches to the
        // native renderer instead of a Jinja engine that lacks generation tags.
        let fake = "Reasoning effort is set to preserve_thinking enable_thinking";
        let s = render_chat_template(
            Some(fake),
            &tiny_tokenizer(),
            &msgs,
            &qwen4_options(Some(false)),
        )
        .unwrap();
        assert!(s.ends_with(&format!("{QWEN4_THINK_OPEN}{QWEN4_THINK_CLOSE}")));
    }

    const GOLDEN_TOOLS_JSON: &str = r#"[
        {"name": "get_weather", "description": "Get weather — café 世界", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"], "additionalProperties": false}},
        {"type": "function", "function": {"name": "搜索", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]}}}
    ]"#;

    // Golden output of the embedded template for the tools/tool-call/result
    // conversation built below (reference separators, insertion-order keys and
    // literal UTF-8 text).
    const GOLDEN_CASE_A: &str = concat!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n",
        "You may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather — café 世界\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"]}}, \"required\": [\"city\", \"unit\"], \"additionalProperties\": false}}}\n",
        "{\"type\": \"function\", \"function\": {\"name\": \"搜索\", \"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}, \"limit\": {\"type\": \"integer\", \"default\": 5}}, \"required\": [\"query\"]}}}\n",
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n",
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        "</tool_call><|im_end|>\n<|im_start|>user\nWhat's the weather in Paris? 你好<|im_end|>\n",
        "<|im_start|>assistant\n<think>Need to call the tool.</think><tool_call>\n<function=get_weather>\n",
        "<parameter=unit>\ncelsius\n</parameter>\n<parameter=city>\nParis\n</parameter>\n<parameter=nested>\n",
        "{\"b\": 2, \"a\": [1, 2, 3], \"note\": \"non-ASCII: café\"}\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        "<|im_start|>tool\n{\"temp\": 21, \"unit\": \"celsius\"}\n<|im_end|>\n<|im_start|>assistant\n<think></think>",
    );

    const GOLDEN_CASE_B_CONTENT: &str = concat!(
        "{\"z\": 1, \"a\": \"café 世界\", \"nested\": {\"b\": [1, 2, {\"y\": true, \"x\": null}], \"a\": false}, \"esc\": \"quote\\\" slash\\\\ newline\\n tab\\t ctrl\\u0001\"}",
    );

    const GOLDEN_CASE_C_CONTENT: &str =
        "hello café<|vision_start|><|image_pad|><|vision_end|> 世界";

    const GOLDEN_CASE_E: &str = concat!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n",
        "<think></think><tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n",
        "</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nA\n",
        "<|im_end|>\n<|im_start|>tool\nB\n<|im_end|>\n",
    );

    #[test]
    fn qwen4_native_renderer_matches_golden_tools_and_tool_calls() {
        let tools: serde_json::Value = serde_json::from_str(GOLDEN_TOOLS_JSON).unwrap();
        let tool_calls: serde_json::Value = serde_json::from_str(
            r#"[{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"unit": "celsius", "city": "Paris", "nested": {"b": 2, "a": [1, 2, 3], "note": "non-ASCII: café"}}}}]"#,
        )
        .unwrap();
        let mut assistant = ChatMessage::new("assistant", "");
        assistant.reasoning_content = Some("Need to call the tool.".into());
        assistant.tool_calls = Some(tool_calls);
        let mut tool_result = ChatMessage::new("tool", "{\"temp\": 21, \"unit\": \"celsius\"}");
        tool_result.tool_call_id = Some("call_1".into());
        let msgs = vec![
            ChatMessage::new("user", "What's the weather in Paris? 你好"),
            assistant,
            tool_result,
        ];
        let mut opts = qwen4_options(Some(false));
        opts.tools = Some(tools);
        let rendered = render_qwen4_template(&msgs, &opts).unwrap();
        assert_eq!(rendered, GOLDEN_CASE_A);

        // Golden tool-result ordering: results are reordered to the matching
        // assistant tool-call order even when they arrive reversed.
        let calls: serde_json::Value = serde_json::from_str(
            r#"[{"id": "a", "type": "function", "function": {"name": "f", "arguments": {"k": "v"}}}, {"id": "b", "type": "function", "function": {"name": "g", "arguments": {}}}]"#,
        )
        .unwrap();
        let mut assistant = ChatMessage::new("assistant", "");
        assistant.tool_calls = Some(calls);
        let mut result_b = ChatMessage::new("tool", "B");
        result_b.tool_call_id = Some("b".into());
        let mut result_a = ChatMessage::new("tool", "A");
        result_a.tool_call_id = Some("a".into());
        let msgs = vec![assistant, result_b, result_a];
        let mut opts = qwen4_options(Some(false));
        opts.add_generation_prompt = false;
        let rendered = render_qwen4_template(&msgs, &opts).unwrap();
        assert_eq!(rendered, GOLDEN_CASE_E);
    }

    #[test]
    fn qwen4_json_filter_matches_golden_separators_order_and_utf8() {
        // Parsed objects must keep insertion order (the `preserve_order`
        // feature) and serialize with `", "` / `": "` separators and literal
        // UTF-8 text, including standard escapes only.
        let value: serde_json::Value = serde_json::from_str(
            r#"{"z": 1, "a": "café 世界", "nested": {"b": [1, 2, {"y": true, "x": null}], "a": false}, "esc": "quote\" slash\\ newline\n tab\t ctrl\u0001"}"#,
        )
        .unwrap();
        assert_eq!(qwen4_json(&value), GOLDEN_CASE_B_CONTENT);
        assert_eq!(
            qwen4_render_content(Some(&value)).unwrap(),
            GOLDEN_CASE_B_CONTENT
        );
        let ordered: serde_json::Value = serde_json::from_str(r#"{"z":1,"a":2}"#).unwrap();
        assert_eq!(qwen4_json(&ordered), r#"{"z": 1, "a": 2}"#);
        // Arrays of content parts keep the template's markers and text.
        let parts: serde_json::Value = serde_json::from_str(
            r#"["hello ", {"type": "text", "text": "café"}, {"type": "image", "url": "x"}, " 世界"]"#,
        )
        .unwrap();
        assert_eq!(
            qwen4_render_content(Some(&parts)).unwrap(),
            GOLDEN_CASE_C_CONTENT
        );
        // Unknown part types fail like the template's raise_exception.
        let bad: serde_json::Value = serde_json::from_str(r#"[{"type": "blob"}]"#).unwrap();
        assert!(matches!(
            qwen4_render_content(Some(&bad)),
            Err(EngineError::Template(_))
        ));
        // Reasoning arrays render text parts and JSON-serialize other objects.
        let reasoning: serde_json::Value = serde_json::from_str(
            r#"["think ", {"type": "text", "text": "more"}, {"type": "blob", "z": 1, "a": 2}]"#,
        )
        .unwrap();
        assert_eq!(
            qwen4_render_reasoning(Some(&reasoning)).unwrap(),
            r#"think more{"type": "blob", "z": 1, "a": 2}"#
        );
    }

    const MIMO_TEMPLATE: &str = include_str!("../tests/fixtures/mimo2_chat_template.jinja");

    /// Normalize embedded `.jinja` fixture text to LF. `.gitattributes` pins
    /// `*.jinja` to `eol=lf`, but normalizing defensively keeps the LF goldens
    /// passing even if a checkout materializes CRLF on Windows.
    fn lf_fixture(raw: &str) -> String {
        raw.replace("\r\n", "\n")
    }

    fn render_python_tojson(args: &str, value: &serde_json::Value) -> Result<String, EngineError> {
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", template_tojson);
        let ctx = serde_json::json!({"v": value});
        env.render_str(
            &format!("{{{{ v | tojson({args}) }}}}"),
            minijinja::value::Serde(&ctx),
        )
        .map_err(|e| EngineError::Template(e.to_string()))
    }

    #[test]
    fn python_tojson_filter_matches_reference_json_semantics() {
        let value: serde_json::Value = serde_json::from_str(
            r#"{"z":1,"a":"café 世界","nested":{"b":[1,2,{"y":true,"x":null}],"a":false},"esc":"quote\" slash\\ newline\n tab\t ctrl\u0001","html":"<>&'"}"#,
        )
        .unwrap();
        assert_eq!(
            render_python_tojson("ensure_ascii=False", &value).unwrap(),
            "{\"z\": 1, \"a\": \"café 世界\", \"nested\": {\"b\": [1, 2, {\"y\": true, \"x\": null}], \"a\": false}, \"esc\": \"quote\\\" slash\\\\ newline\\n tab\\t ctrl\\u0001\", \"html\": \"<>&'\"}"
        );
        assert_eq!(
            render_python_tojson("", &value).unwrap(),
            render_python_tojson("ensure_ascii=False", &value).unwrap()
        );
        // ensure_ascii=True escapes non-ASCII and DEL but not HTML.
        let ascii = render_python_tojson("ensure_ascii=True", &value).unwrap();
        assert!(ascii.contains("\"caf\\u00e9 \\u4e16\\u754c\""), "{ascii}");
        assert!(ascii.contains("\"html\": \"<>&'\""), "{ascii}");
        assert_eq!(
            render_python_tojson(
                "ensure_ascii=True",
                &serde_json::Value::String("\u{7f}😀é".into())
            )
            .unwrap(),
            "\"\\u007f\\ud83d\\ude00\\u00e9\""
        );
        assert_eq!(
            render_python_tojson(
                "ensure_ascii=False",
                &serde_json::Value::String("\u{7f}😀é".into())
            )
            .unwrap(),
            "\"\u{7f}😀é\""
        );
        // sort_keys sorts recursively; insertion order is kept otherwise.
        let ordered: serde_json::Value = serde_json::from_str(r#"{"z":1,"a":2}"#).unwrap();
        assert_eq!(
            render_python_tojson("sort_keys=True", &ordered).unwrap(),
            r#"{"a": 2, "z": 1}"#
        );
        assert_eq!(
            render_python_tojson("ensure_ascii=False", &ordered).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        // separators and indentation follow Python json.dumps.
        assert_eq!(
            render_python_tojson("separators=[\",\", \": \"], ensure_ascii=False", &ordered)
                .unwrap(),
            r#"{"z": 1,"a": 2}"#
        );
        let pretty = "{\n  \"z\": 1,\n  \"a\": 2\n}";
        assert_eq!(
            render_python_tojson("indent=2, ensure_ascii=False", &ordered).unwrap(),
            pretty
        );
        assert_eq!(
            render_python_tojson("2, ensure_ascii=False", &ordered).unwrap(),
            pretty
        );
        let nested: serde_json::Value =
            serde_json::from_str(r#"{"b":[1,{"d":2,"c":[]}],"a":{}}"#).unwrap();
        assert_eq!(
            render_python_tojson("indent=2, sort_keys=True", &nested).unwrap(),
            "{\n  \"a\": {},\n  \"b\": [\n    1,\n    {\n      \"c\": [],\n      \"d\": 2\n    }\n  ]\n}"
        );
        // Python bool indent semantics: true -> 1 space, false -> 0 spaces
        // (still pretty-printed with newlines); none -> compact.
        assert_eq!(
            render_python_tojson("indent=True", &ordered).unwrap(),
            "{\n \"z\": 1,\n \"a\": 2\n}"
        );
        assert_eq!(
            render_python_tojson("indent=False", &ordered).unwrap(),
            "{\n\"z\": 1,\n\"a\": 2\n}"
        );
        assert_eq!(
            render_python_tojson("indent=0", &ordered).unwrap(),
            "{\n\"z\": 1,\n\"a\": 2\n}"
        );
        assert_eq!(
            render_python_tojson("indent=None, ensure_ascii=False", &ordered).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        assert_eq!(
            render_python_tojson("none, ensure_ascii=False", &ordered).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        assert_eq!(
            render_python_tojson("true", &ordered).unwrap(),
            "{\n \"z\": 1,\n \"a\": 2\n}"
        );
        assert_eq!(
            render_python_tojson("false", &ordered).unwrap(),
            "{\n\"z\": 1,\n\"a\": 2\n}"
        );
        assert_eq!(
            render_python_tojson("separators=None, ensure_ascii=False", &ordered).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        // Unknown keyword arguments are rejected like minijinja's builtin.
        assert!(matches!(
            render_python_tojson("foo=1", &ordered),
            Err(EngineError::Template(_))
        ));
    }

    #[test]
    fn tojson_default_arguments_and_non_mimo_templates_use_python_semantics() {
        // The `tojson` override is deliberately global for all minijinja chat
        // templates. With no arguments it writes literal UTF-8 and `<>&'` (no
        // minijinja HTML-safe escaping), `", "`/`": "` separators and
        // insertion-order object keys.
        let tools = serde_json::json!([{
            "name": "café",
            "html": "<>&'",
            "nested": {"z": 1, "a": 2}
        }]);
        let msgs = vec![ChatMessage::new("user", "hi")];
        let opts = ChatOptions {
            tools: Some(tools),
            ..ChatOptions::default()
        };
        let rendered = render_chat_template(
            Some("{{ tools | tojson }}"),
            &tiny_tokenizer(),
            &msgs,
            &opts,
        )
        .unwrap();
        assert_eq!(
            rendered,
            r#"[{"name": "café", "html": "<>&'", "nested": {"z": 1, "a": 2}}]"#
        );
        // Explicit ensure_ascii=True escapes with lowercase \uXXXX, still no HTML escapes.
        let rendered = render_chat_template(
            Some("{{ tools | tojson(ensure_ascii=True) }}"),
            &tiny_tokenizer(),
            &msgs,
            &opts,
        )
        .unwrap();
        assert_eq!(
            rendered,
            r#"[{"name": "caf\u00e9", "html": "<>&'", "nested": {"z": 1, "a": 2}}]"#
        );
        // Positional indent keeps Python bool-as-int semantics.
        let rendered = render_chat_template(
            Some("{{ tools | tojson(true, ensure_ascii=False) }}"),
            &tiny_tokenizer(),
            &msgs,
            &opts,
        )
        .unwrap();
        assert_eq!(
            rendered,
            "[\n {\n  \"name\": \"café\",\n  \"html\": \"<>&'\",\n  \"nested\": {\n   \"z\": 1,\n   \"a\": 2\n  }\n }\n]"
        );
    }

    #[test]
    fn mimo_chat_template_uses_python_tojson_for_tools() {
        let tools: serde_json::Value = serde_json::from_str(
            r#"[{"z": 1, "a": "café 世界", "nested": {"b": [1, 2, {"y": true, "x": null}], "a": false}, "esc": "quote\" slash\\ newline\n tab\t ctrl\u0001", "html": "<>&'", "emoji": "😀"}]"#,
        )
        .unwrap();
        let msgs = vec![ChatMessage::new("user", "hi")];
        let opts = ChatOptions {
            tools: Some(tools),
            ..ChatOptions::default()
        };
        let template = lf_fixture(MIMO_TEMPLATE);
        assert!(!template.contains('\r'));
        let rendered =
            render_chat_template(Some(&template), &tiny_tokenizer(), &msgs, &opts).unwrap();
        let expected = "<|im_start|>system\nYou are provided with the following tools:\n\n<tools>\n{\"z\": 1, \"a\": \"café 世界\", \"nested\": {\"b\": [1, 2, {\"y\": true, \"x\": null}], \"a\": false}, \"esc\": \"quote\\\" slash\\\\ newline\\n tab\\t ctrl\\u0001\", \"html\": \"<>&'\", \"emoji\": \"😀\"}\n</tools><|im_end|><|im_start|>user\nhi<|im_end|><|im_start|>assistant\n";
        assert_eq!(rendered, expected);
        assert!(!rendered.contains("\\u003c") && !rendered.contains("\\u0026"));
    }

    #[test]
    fn glm5_native_renderer_numeric_ids_and_tool_call_edges() {
        // Tool-call ids are compared as rendered Jinja strings, so numeric
        // `id: 1` matches a tool result `tool_call_id: "1"`; results are then
        // reordered to the assistant's call order.
        let calls = serde_json::json!([
            {"id": 1, "function": {"name": "f", "arguments": {"k": "v"}}},
            {"id": "2", "function": {"name": "g", "arguments": {}}}
        ]);
        let mut assistant = ChatMessage::new("assistant", "");
        assistant.tool_calls = Some(calls);
        let mut result_two = ChatMessage::new("tool", "two");
        result_two.tool_call_id = Some("2".into());
        let mut result_one = ChatMessage::new("tool", "one");
        result_one.tool_call_id = Some("1".into());
        let msgs = vec![assistant, result_two, result_one];
        let opts = ChatOptions {
            add_generation_prompt: false,
            ..ChatOptions::default()
        };
        let rendered = render_glm5_template(&msgs, &opts).unwrap();
        assert!(rendered.contains(
            "<|observation|><tool_response>one</tool_response><tool_response>two</tool_response>"
        ));

        // A truthy non-object `function` and a missing/non-string name raise
        // like the reference Jinja template instead of emitting an empty call.
        let mut bad = ChatMessage::new("assistant", "");
        bad.tool_calls = Some(
            serde_json::json!([{"id": "a", "function": "oops", "name": "x", "arguments": {}}]),
        );
        assert!(matches!(
            render_glm5_template(&[bad], &opts),
            Err(EngineError::Template(_))
        ));
        let mut bad = ChatMessage::new("assistant", "");
        bad.tool_calls =
            Some(serde_json::json!([{"id": "a", "function": {"arguments": {"k": "v"}}}]));
        assert!(matches!(
            render_glm5_template(&[bad], &opts),
            Err(EngineError::Template(_))
        ));
        let mut bad = ChatMessage::new("assistant", "");
        bad.tool_calls =
            Some(serde_json::json!([{"id": "a", "function": {"name": 7, "arguments": {}}}]));
        assert!(matches!(
            render_glm5_template(&[bad], &opts),
            Err(EngineError::Template(_))
        ));

        // The documented permissive extension still accepts missing/null or
        // JSON-string arguments for OpenAI-style tool-call payloads.
        let mut flexible = ChatMessage::new("assistant", "");
        flexible.tool_calls = Some(serde_json::json!([
            {"id": "a", "function": {"name": "f"}},
            {"id": "b", "function": {"name": "g", "arguments": "{\"k\":1}"}}
        ]));
        let rendered = render_glm5_template(&[flexible], &opts).unwrap();
        assert!(rendered.contains("<tool_call>f</tool_call>"), "{rendered}");
        assert!(
            rendered
                .contains("<tool_call>g<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>"),
            "{rendered}"
        );
    }

    const MINIMAX_TEMPLATE: &str = include_str!("../tests/data/minimaxm3_chat_template.jinja");
    const MINIMAX_GOLDENS: &str = include_str!("../tests/data/minimaxm3_chat_goldens.json");

    fn minimax_golden(name: &str) -> String {
        let values: serde_json::Value = serde_json::from_str(MINIMAX_GOLDENS).unwrap();
        values[name].as_str().unwrap().to_string()
    }

    #[test]
    fn minimax_template_matches_python_reference_goldens() {
        let tok = tiny_tokenizer();
        // `.gitattributes` pins `*.jinja` to LF; normalize defensively so a
        // CRLF checkout still matches the LF Python/Jinja2 goldens.
        let template = lf_fixture(MINIMAX_TEMPLATE);
        assert!(!template.contains('\r'));
        // A: simple user turn with default system/developer prompts.
        let msgs = vec![ChatMessage::new("user", "Hi there")];
        let opts = ChatOptions::default();
        let rendered = render_chat_template(Some(&template), &tok, &msgs, &opts).unwrap();
        assert_eq!(rendered, minimax_golden("A_simple"));

        // B: root system, developer, tools, tool-call with JSON-string arguments
        // and null keys, tool result, assistant without reasoning.
        let tools: serde_json::Value = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather <café> & more","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let mut assistant_call = ChatMessage::new("assistant", "");
        assistant_call.reasoning_content = Some("Check tool.".into());
        assistant_call.tool_calls = Some(serde_json::from_str(
            r#"[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"unit\": null, \"opts\": {\"a\": 1, \"b\": null}}"}}]"#,
        ).unwrap());
        let mut tool_result = ChatMessage::new("tool", "{\"temp\": 21}");
        tool_result.tool_call_id = Some("call_1".into());
        let msgs = vec![
            ChatMessage::new("root", "You are root system."),
            ChatMessage::new("developer", "Be brief."),
            ChatMessage::new("user", "Weather in Paris?"),
            assistant_call,
            tool_result,
            ChatMessage::new("assistant", "It is 21C."),
            ChatMessage::new("user", "Thanks"),
        ];
        let mut opts = ChatOptions::default();
        opts.tools = Some(tools);
        opts.extra = Some(serde_json::Map::from_iter([(
            "reasoning_effort".to_string(),
            serde_json::Value::String("high".into()),
        )]));
        let rendered = render_chat_template(Some(&template), &tok, &msgs, &opts).unwrap();
        assert_eq!(rendered, minimax_golden("B_full_tools"));

        // C: inline <mm:think> tags in assistant content are split with Python
        // split/strip semantics and re-rendered as a think block.
        let msgs = vec![
            ChatMessage::new("user", "Question"),
            ChatMessage::new(
                "assistant",
                "<mm:think>inner reasoning\n</mm:think>\nanswer text",
            ),
            ChatMessage::new("user", "Again"),
        ];
        let rendered =
            render_chat_template(Some(&template), &tok, &msgs, &ChatOptions::default()).unwrap();
        assert_eq!(rendered, minimax_golden("C_inline_think"));

        // D: top-level effort and model_identity pass through extra.
        let msgs = vec![ChatMessage::new("user", "look now")];
        let mut opts = ChatOptions::default();
        opts.extra = Some(serde_json::Map::from_iter([
            (
                "effort".to_string(),
                serde_json::Value::String("low".into()),
            ),
            (
                "model_identity".to_string(),
                serde_json::Value::String("Custom identity.".into()),
            ),
        ]));
        let rendered = render_chat_template(Some(&template), &tok, &msgs, &opts).unwrap();
        assert_eq!(rendered, minimax_golden("D_extra"));

        // Tool message without a preceding tool call raises a template error.
        let msgs = vec![ChatMessage::new("tool", "orphan")];
        assert!(matches!(
            render_chat_template(Some(&template), &tok, &msgs, &ChatOptions::default()),
            Err(EngineError::Template(_))
        ));
    }

    #[test]
    fn think_parser_mm_think_markers_and_stray_closing_prefix() {
        let mut p = ThinkParser::with_minimax(true, true);
        let mut all = Vec::new();
        for chunk in ["Hi <mm:thi", "nk>let me think</mm:th", "ink> there!"] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for (ch, text) in all {
            match ch {
                ThinkChannel::Reasoning => reasoning.push_str(&text),
                ThinkChannel::Content => content.push_str(&text),
            }
        }
        assert_eq!(reasoning, "let me think");
        assert_eq!(content, "Hi  there!");

        // Non-thinking MiniMax turns start with a stray closing marker that
        // must be dropped, including when split across deltas.
        let mut p = ThinkParser::with_minimax(true, true);
        let mut all = Vec::new();
        for chunk in ["</mm:th", "ink>answer", " done"] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let mut content = String::new();
        for (ch, text) in all {
            assert_eq!(ch, ThinkChannel::Content);
            content.push_str(&text);
        }
        assert_eq!(content, "answer done");
        assert!(!p.in_reasoning());

        // Partial but invalid marker is emitted literally.
        let mut p = ThinkParser::new(true);
        let mut all = p.feed("a <mm");
        all.extend(p.feed("x b"));
        all.extend(p.finish());
        let text: String = all.into_iter().map(|(_, t)| t).collect();
        assert_eq!(text, "a <mmx b");
    }

    #[test]
    fn think_parser_preserves_stray_closing_tags_for_non_minimax() {
        for raw in [
            "Use </think> in docs",
            "literal </mm:think> marker",
            "thinking\n\n</think\n\nAnswer",
        ] {
            let mut p = ThinkParser::new(true);
            let mut all = p.feed(raw);
            all.extend(p.finish());
            let mut content = String::new();
            for (ch, text) in all {
                assert_eq!(ch, ThinkChannel::Content, "raw {raw:?}");
                content.push_str(&text);
            }
            assert_eq!(content, raw);
        }
        // MiniMax still drops the leading stray marker.
        let mut p = ThinkParser::with_minimax(true, true);
        let mut all = p.feed("</mm:think>answer");
        all.extend(p.finish());
        let text: String = all.into_iter().map(|(_, t)| t).collect();
        assert_eq!(text, "answer");
    }

    #[test]
    fn tojson_keeps_text_unless_told_to_escape_it() {
        let tok = tiny_tokenizer();
        let msgs = [ChatMessage::new("user", "caf\u{e9} <b>")];
        for (filter, expected) in [
            ("tojson", "\"caf\u{e9} <b>\""),
            ("tojson(ensure_ascii=False)", "\"caf\u{e9} <b>\""),
            ("tojson(ensure_ascii=True)", "\"caf\\u00e9 <b>\""),
        ] {
            let template = format!("{{{{ messages[0].content | {filter} }}}}");
            let opts = ChatOptions::default();
            let rendered = render_chat_template(Some(&template), &tok, &msgs, &opts).unwrap();
            assert_eq!(rendered, expected);
        }
    }

    #[test]
    fn mappings_have_the_get_method() {
        let tok = tiny_tokenizer();
        let msgs = [ChatMessage::new("user", "Hi")];
        let template = r#"{% set m = messages[0] %}{{ m.get("role") }} {{ m.get("x") is none }} {{ m.get("x", 3) }}"#;
        let opts = ChatOptions::default();
        let rendered = render_chat_template(Some(template), &tok, &msgs, &opts).unwrap();
        assert_eq!(rendered, "user True 3");
    }

    #[test]
    fn tool_arguments_sent_as_json_text_reach_templates_as_mappings() {
        let tok = tiny_tokenizer();
        let render = |template: &str, arguments: &str| {
            let mut call = ChatMessage::new("assistant", "");
            call.tool_calls = Some(serde_json::json!([
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
            ]));
            let messages = [ChatMessage::new("user", "Hi"), call];
            let opts = ChatOptions::default();
            render_chat_template(Some(template), &tok, &messages, &opts).unwrap()
        };
        let head = "{% set a = messages[1].tool_calls[0].function.arguments %}";
        let args = "messages[1].tool_calls[0].function.arguments";
        let items =
            format!("{{% for k, v in {args}.items() %}}{{{{ k }}}}={{{{ v }}}};{{% endfor %}}");
        assert_eq!(render(&items, r#"{"b":1,"a":"x"}"#), "b=1;a=x;");
        assert_eq!(render(&items, " "), "");
        let json = format!("{{{{ {args} | tojson }}}}");
        assert_eq!(render(&json, r#"{"b":1}"#), r#"{"b": 1}"#);
        assert_eq!(render(&json, "oops"), r#""oops""#);
        // Templates that write the string themselves get it unchanged.
        let text = format!("{head}{{{{ a }}}}");
        assert_eq!(render(&text, r#"{"b":1}"#), r#"{"b":1}"#);
        let either = format!(
            "{{% if {args} is string %}}{{{{ {args} }}}}{{% else %}}{{{{ {args} | tojson }}}}{{% endif %}}"
        );
        assert_eq!(render(&either, r#"{"b":1}"#), r#"{"b":1}"#);

        let qwen4 = "{# Reasoning effort is set to preserve_thinking enable_thinking #}";
        let rendered = render(qwen4, r#"{"city":"Paris"}"#);
        assert!(
            rendered.contains("<function=f>\n<parameter=city>\nParis\n</parameter>\n</function>"),
            "{rendered}"
        );
        render(qwen4, "");
    }

    #[test]
    fn clients_may_name_efforts_that_a_template_does_not_know() {
        let resolve = |effort: &str, thinking: Option<bool>, known: &[&str]| {
            let mut opts = ChatOptions {
                enable_thinking: thinking,
                extra: Some(
                    [("reasoning_effort".to_string(), effort.into())]
                        .into_iter()
                        .collect(),
                ),
                ..ChatOptions::default()
            };
            use_known_effort(&mut opts, known);
            let effort = opts.extra.unwrap().get("reasoning_effort").cloned();
            (
                effort.map(|e| e.as_str().unwrap().to_string()),
                opts.enable_thinking,
            )
        };
        let some = |name: &str| (Some(name.to_string()), None);
        let deepseek = ["low", "high", "max"];
        assert_eq!(resolve("minimal", None, &deepseek), some("low"));
        assert_eq!(resolve("low", None, &deepseek), some("low"));
        assert_eq!(resolve("medium", None, &deepseek), some("high"));
        assert_eq!(resolve("xhigh", None, &deepseek), some("max"));
        assert_eq!(
            resolve("max", None, &["low", "high", "xhigh"]),
            some("xhigh")
        );
        assert_eq!(resolve("odd", None, &deepseek), some("odd"));
        assert_eq!(resolve("none", None, &deepseek), (None, Some(false)));
        assert_eq!(resolve("off", Some(false), &deepseek), (None, Some(false)));
        // Asking for both is a conflict that the template reports.
        let both = (Some("off".to_string()), Some(true));
        assert_eq!(resolve("off", Some(true), &deepseek), both);

        let qwen4 = "{# Reasoning effort is set to preserve_thinking enable_thinking #}";
        for effort in ["none", "medium", "max"] {
            let opts = ChatOptions {
                extra: Some(
                    [("reasoning_effort".to_string(), effort.into())]
                        .into_iter()
                        .collect(),
                ),
                ..ChatOptions::default()
            };
            let messages = [ChatMessage::new("user", "Hi")];
            render_chat_template(Some(qwen4), &tiny_tokenizer(), &messages, &opts).unwrap();
        }
    }

    #[test]
    fn answer_schema_reaches_the_system_message() {
        let tok = tiny_tokenizer();
        let schema = serde_json::json!({"type": "object"});
        let format = serde_json::json!({
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": schema},
        });
        let opts = ChatOptions {
            extra: Some(
                [("response_format".to_string(), format)]
                    .into_iter()
                    .collect(),
            ),
            ..ChatOptions::default()
        };
        let system = ChatMessage::new("system", "Be brief.");
        let user = ChatMessage::new("user", "Hi");
        let heading = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
        let plain =
            "{# DeepSeek-V4.1 #}{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}";
        let own = format!(
            "{{# <｜DSML｜ calls> #}}{{% for m in messages %}}[{{{{ m.role }}}}:{{{{ m.content }}}}{{% if m.get('response_format') %}}{}{{{{ m.response_format | tojson }}}}{{% endif %}}]{{% endfor %}}",
            heading
        );
        for template in [plain, &own] {
            let render = |messages: &[ChatMessage], opts: &ChatOptions| {
                render_chat_template(Some(template), &tok, messages, opts).unwrap()
            };
            assert_eq!(
                render(&[system.clone(), user.clone()], &opts),
                format!("[system:Be brief.{heading}{{\"type\": \"object\"}}][user:Hi]")
            );
            assert_eq!(
                render(&[user.clone()], &opts),
                format!("[system:{heading}{{\"type\": \"object\"}}][user:Hi]")
            );
            assert_eq!(
                render(&[user.clone()], &ChatOptions::default()),
                "[user:Hi]"
            );
        }
    }

    #[test]
    fn python_method_callback_supports_items_without_rewriting_template_text() {
        let tok = tiny_tokenizer();
        let msgs = [ChatMessage::new("user", "cafAc")];
        let opts = ChatOptions {
            add_generation_prompt: true,
            ..ChatOptions::default()
        };
        // Previously a blind `.replace(".items()", "|items")` corrupted this
        // literal string and any non-mapping receiver; the method callback must
        // leave literal text intact while still handling mapping `.items()`.
        let tpl = "literal .items() stays|{% for k, v in messages[0].items() %}{{ k }}={{ v }};{% endfor %}";
        let rendered = render_chat_template(Some(tpl), &tok, &msgs, &opts).unwrap();
        assert!(
            rendered.starts_with("literal .items() stays|"),
            "{rendered}"
        );
        assert!(rendered.contains("role=user;"), "{rendered}");
        assert!(rendered.contains("content=cafAc;"), "{rendered}");
        // A string literal containing `.items()` inside an expression is not
        // rewritten either.
        let rendered =
            render_chat_template(Some("{{ 'keep .items() here' }}"), &tok, &msgs, &opts).unwrap();
        assert_eq!(rendered, "keep .items() here");
        // Calling `.items()` on a non-mapping is a proper error, not a textual
        // rewrite into a filter on an unrelated receiver.
        let err =
            render_chat_template(Some("{{ 'abc'.items() }}"), &tok, &msgs, &opts).unwrap_err();
        assert!(matches!(err, EngineError::Template(_)), "{err:?}");
    }

    #[test]
    fn rendered_chat_starts_in_reasoning_only_for_generation_prompts() {
        assert!(!prompt_ends_with_open_think("abc"));
        assert!(prompt_ends_with_open_think("abc<think>"));
        assert!(rendered_chat_starts_in_reasoning(
            "<|Assistant|><think>",
            true
        ));
        assert!(!rendered_chat_starts_in_reasoning(
            "<|Assistant|><think>",
            false
        ));
        assert!(!rendered_chat_starts_in_reasoning(
            "<|Assistant|></think>",
            true
        ));
        // Raw prompts end with literal user text; only chat callers set the
        // initial-reasoning flag, so a raw prompt ending in `<think>` does not
        // start in reasoning (covered at the engine layer too).
        let tok = tiny_tokenizer();
        let msgs = [ChatMessage::new("user", "write <think> literally")];
        let rendered = render_chat_template(None, &tok, &msgs, &ChatOptions::default()).unwrap();
        assert!(rendered.contains("write <think> literally"));
        assert!(!rendered_chat_starts_in_reasoning(&rendered, false));
    }

    #[test]
    fn the_beginning_ends_before_the_first_message_of_the_user() {
        let messages = [
            ChatMessage::new("system", " Say hello.\nThen say more. "),
            ChatMessage::new("user", "\nSay hello. "),
            ChatMessage::new("assistant", "Hello."),
        ];
        let prompt = "<s>Say hello.\nThen say more.<u>Say hello.<a>Hello.";
        let at = before_the_user(prompt, &messages);
        assert_eq!(&prompt[at..], "Say hello.<a>Hello.");
        assert_eq!(beginnings_of(prompt, &messages), [at]);
        assert!(beginnings_of(prompt, &messages[..1]).is_empty());
        for text in ["ä", " "] {
            assert!(beginnings_of(prompt, &[ChatMessage::new("user", text)]).is_empty());
        }
    }

    #[test]
    fn what_the_instructions_say_about_the_computer_may_change() {
        let general =
            "Use paths like /home/me/file. See https://a.example/b, 12:\\ and 1-2-3. ".repeat(20);
        for (about, begin) in [
            (
                "Working directory: C:\\Users\\me\\project, today: 2026-12-25",
                "C:\\",
            ),
            ("cwd=/Users/me/project", "/Users"),
            ("It is the 2026-12-25 in /home/me", "/home"),
        ] {
            let general = general.replace("/home/me/file", "a/b");
            let system = format!("{general}{about}. Be brief.");
            let messages = [
                ChatMessage::new("system", system.clone()),
                ChatMessage::new("user", "Hi"),
            ];
            let prompt = format!("{system}\nuser: Hi");
            let ends = beginnings_of(&prompt, &messages);
            assert_eq!(ends.len(), 2, "{about}");
            assert!(
                prompt[ends[0]..].starts_with(begin),
                "{}",
                &prompt[ends[0]..]
            );
            assert_eq!(&prompt[ends[1]..], "Hi");
        }
    }

    fn tiny_tokenizer() -> Tokenizer {
        // Minimal placeholder tokenizer; the native renderer never inspects it.
        let mut b = loki_gguf::GgufBuilder::new();
        b.add_metadata(
            "tokenizer.ggml.model",
            loki_gguf::Value::String("gpt2".into()),
        );
        b.add_metadata(
            "tokenizer.ggml.tokens",
            loki_gguf::Value::Array {
                ty: 8,
                values: vec![loki_gguf::Value::String("a".into())],
            },
        );
        let bytes = b.build().unwrap();
        let gguf = loki_gguf::GgufFile::from_bytes(bytes).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    #[test]
    fn the_answer_starts_without_the_line_breaks_after_the_thinking() {
        for size in [1, 3, 100] {
            let mut parser = ThinkParser::new(true);
            let mut text = [String::new(), String::new()];
            let whole = "<think>\na\n\n</think>\n\n  x\n\ny";
            let pieces: Vec<char> = whole.chars().collect();
            let mut all = Vec::new();
            for piece in pieces.chunks(size) {
                all.extend(parser.feed(&piece.iter().collect::<String>()));
            }
            all.extend(parser.finish());
            for (channel, piece) in all {
                assert!(!piece.is_empty());
                text[usize::from(channel == ThinkChannel::Content)].push_str(&piece);
            }
            assert_eq!(text, ["a\n\n", "  x\n\ny"], "pieces of {size}");
        }
    }
}
