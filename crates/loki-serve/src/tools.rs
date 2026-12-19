//! Structured tool-call parsing for generated chat text.
//!
//! Qwen2.5/Qwen3/Hermes-style models emit tool calls in content as
//! `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks.
//! This module extracts valid blocks into structured calls while leaving
//! malformed blocks (and text without tools) untouched.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

pub const OPEN_TAG: &str = "<tool_call>";
pub const CLOSE_TAG: &str = "</tool_call>";

/// A parsed tool call normalized for both OpenAI and Anthropic responses.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Unique id (`call_...` for OpenAI, `toolu_...` for Anthropic).
    pub id: String,
    pub name: String,
    /// Compact JSON string of `input` (always a JSON object).
    pub arguments: String,
    /// Parsed arguments object (Anthropic `input`).
    pub input: Value,
}

/// Result of parsing a complete assistant message.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCalls {
    /// Remaining content outside valid `<tool_call>` blocks (trimmed when calls
    /// were found; unchanged when none were found).
    pub text: String,
    pub calls: Vec<ToolCall>,
}

/// Incremental action emitted while streaming text outside tool-call blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamAction {
    Text(String),
}

/// Result of finishing a [`StreamToolParser`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamFinish {
    pub calls: Vec<ToolCall>,
    /// Leftover text held back at end of stream (e.g. an unclosed
    /// `<tool_call>` block or a partial opening tag).
    pub text: String,
}

static TOOL_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a unique tool call id: `prefix` + 24 hex characters.
pub fn new_tool_id(prefix: &str) -> String {
    let n = TOOL_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!(
        "{prefix}{:016x}{:08x}",
        t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        (n & 0xffff_ffff) as u32
    )
}

/// Whether tool-call parsing should be enabled for a request.
///
/// Disabled when no tools were supplied or `tool_choice` explicitly requests
/// `"none"` (string `"none"` or object `{"type": "none"}`). Other forms
/// (`auto`, `required`, `any`, a specific tool object) keep parsing enabled.
pub fn tools_parse_enabled(tools_present: bool, tool_choice: Option<&Value>) -> bool {
    if !tools_present {
        return false;
    }
    let none = match tool_choice {
        Some(Value::String(s)) => s.trim().eq_ignore_ascii_case("none"),
        Some(Value::Object(o)) => o
            .get("type")
            .and_then(Value::as_str)
            .map(|t| t.trim().eq_ignore_ascii_case("none"))
            .unwrap_or(false),
        _ => false,
    };
    !none
}

/// True when an OpenAI `tools` value contains at least one tool.
pub fn openai_tools_present(tools: &Option<Value>) -> bool {
    match tools {
        None => false,
        Some(v) => !v.is_null() && v.as_array().map(|a| !a.is_empty()).unwrap_or(true),
    }
}

/// Normalize the `arguments` field of a tool-call object.
///
/// - missing/null/empty -> `{}`
/// - object -> as-is
/// - string -> parsed JSON object if valid; other valid JSON -> `{"value": v}`;
///   non-JSON string -> `{"arguments": "<string>"}`
/// - any other JSON value -> `{"value": v}`
///
/// The returned object is used both as Anthropic `input` and compactly
/// serialized as the OpenAI `arguments` string.
fn normalize_arguments(raw: Option<&Value>) -> Result<Map<String, Value>, String> {
    match raw {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(obj)) => Ok(obj.clone()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Map::new());
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(obj)) => Ok(obj),
                Ok(other) => {
                    let mut obj = Map::new();
                    obj.insert("value".to_string(), other);
                    Ok(obj)
                }
                Err(_) => {
                    let mut obj = Map::new();
                    obj.insert("arguments".to_string(), Value::String(s.clone()));
                    Ok(obj)
                }
            }
        }
        Some(other) => {
            let mut obj = Map::new();
            obj.insert("value".to_string(), other.clone());
            Ok(obj)
        }
    }
}

fn call_from_json(value: Value, id_prefix: &str) -> Result<ToolCall, String> {
    let Value::Object(obj) = value else {
        return Err("tool call is not a JSON object".to_string());
    };
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "tool call is missing a non-empty 'name'".to_string())?
        .to_string();
    let args = normalize_arguments(obj.get("arguments"))?;
    let input = Value::Object(args);
    let arguments = input.to_string();
    Ok(ToolCall {
        id: new_tool_id(id_prefix),
        name,
        arguments,
        input,
    })
}

/// Parse one `<tool_call>...</tool_call>` body. Supports one or more JSON
/// objects separated by whitespace. Any malformed value or invalid object
/// rejects the whole block.
fn parse_block_content(content: &str, id_prefix: &str) -> Result<Vec<ToolCall>, String> {
    let mut values = Vec::new();
    for item in serde_json::Deserializer::from_str(content).into_iter::<Value>() {
        values.push(item.map_err(|e| e.to_string())?);
    }
    if values.is_empty() {
        return Err("empty tool_call block".to_string());
    }
    let mut calls = Vec::with_capacity(values.len());
    for value in values {
        calls.push(call_from_json(value, id_prefix)?);
    }
    Ok(calls)
}

fn longest_suffix_prefix(buf: &str, tag: &str) -> usize {
    let bytes = buf.as_bytes();
    let max = (tag.len() - 1).min(bytes.len());
    for k in (1..=max).rev() {
        if &bytes[bytes.len() - k..] == &tag.as_bytes()[..k] {
            return k;
        }
    }
    0
}

/// True if `content` looks like a JSON prefix that could become valid with
/// more input (inside a string or with unclosed braces/brackets).
fn json_may_continue(content: &str) -> bool {
    let mut in_str = false;
    let mut esc = false;
    let mut braces: i32 = 0;
    let mut brackets: i32 = 0;
    let mut any = false;
    for ch in content.chars() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                any = true;
            }
            '{' => {
                braces += 1;
                any = true;
            }
            '}' => braces -= 1,
            '[' => {
                brackets += 1;
                any = true;
            }
            ']' => brackets -= 1,
            c if !c.is_whitespace() => any = true,
            _ => {}
        }
    }
    any && (in_str || braces > 0 || brackets > 0)
}

/// Parse generated assistant text into tool calls plus remaining text.
///
/// Valid `<tool_call>` blocks are stripped from `text` and converted to calls
/// with ids prefixed `call_`. Malformed or unrecognized blocks are kept as
/// literal text (other valid blocks are still parsed). When at least one call
/// is found, surrounding whitespace of the remaining text is trimmed and the
/// text is empty if only blocks were present; when no calls are found the
/// original text is returned unchanged.
pub fn parse_tool_calls(text: &str) -> ParsedToolCalls {
    parse_tool_calls_with_prefix(text, "call_")
}

/// Like [`parse_tool_calls`] with a custom id prefix (`toolu_` for Anthropic).
pub fn parse_tool_calls_with_prefix(text: &str, id_prefix: &str) -> ParsedToolCalls {
    let mut out_text = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let Some(rel) = text[i..].find(OPEN_TAG) else {
            out_text.push_str(&text[i..]);
            break;
        };
        let start = i + rel;
        out_text.push_str(&text[i..start]);
        let content_start = start + OPEN_TAG.len();
        let mut search = content_start;
        let mut first_close: Option<usize> = None;
        let mut chosen: Option<(usize, Vec<ToolCall>)> = None;
        while let Some(rel) = text[search..].find(CLOSE_TAG) {
            let idx = search + rel;
            if first_close.is_none() {
                first_close = Some(idx);
            }
            if let Ok(block_calls) = parse_block_content(&text[content_start..idx], id_prefix) {
                if !block_calls.is_empty() {
                    chosen = Some((idx, block_calls));
                    break;
                }
            }
            search = idx + 1;
        }
        match chosen {
            Some((idx, block_calls)) => {
                calls.extend(block_calls);
                i = idx + CLOSE_TAG.len();
            }
            None => {
                if let Some(idx) = first_close {
                    let end = idx + CLOSE_TAG.len();
                    out_text.push_str(&text[start..end]);
                    i = end;
                } else {
                    out_text.push_str(&text[start..]);
                    break;
                }
            }
        }
    }
    if calls.is_empty() {
        ParsedToolCalls {
            text: text.to_string(),
            calls,
        }
    } else {
        ParsedToolCalls {
            text: out_text.trim().to_string(),
            calls,
        }
    }
}

/// Incremental tool-call parser for streaming responses.
///
/// Text outside `<tool_call>` blocks is emitted promptly as [`StreamAction`]s
/// (holding back partial opening tags and trailing whitespace), while closed
/// valid blocks are stripped and accumulated. Malformed closed blocks are
/// emitted as literal text. [`StreamToolParser::finish`] returns all parsed
/// calls plus any leftover text (e.g. an unclosed block or partial tag).
pub struct StreamToolParser {
    id_prefix: String,
    pending: String,
    in_block: bool,
    calls: Vec<ToolCall>,
}

impl StreamToolParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            pending: String::new(),
            in_block: false,
            calls: Vec::new(),
        }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        let mut out = Vec::new();
        self.pending.push_str(delta);
        loop {
            if self.in_block {
                let mut search = 0usize;
                let mut first_close: Option<usize> = None;
                let mut chosen: Option<(usize, Vec<ToolCall>)> = None;
                while let Some(rel) = self.pending[search..].find(CLOSE_TAG) {
                    let idx = search + rel;
                    if first_close.is_none() {
                        first_close = Some(idx);
                    }
                    if let Ok(calls) = parse_block_content(&self.pending[..idx], &self.id_prefix) {
                        if !calls.is_empty() {
                            chosen = Some((idx, calls));
                            break;
                        }
                    }
                    search = idx + 1;
                }
                if let Some((idx, calls)) = chosen {
                    let end = idx + CLOSE_TAG.len();
                    self.pending = self.pending[end..].to_string();
                    self.in_block = false;
                    self.calls.extend(calls);
                    continue;
                }
                if let Some(idx) = first_close {
                    if json_may_continue(&self.pending[..idx]) {
                        break;
                    }
                    let raw = format!("{OPEN_TAG}{}{CLOSE_TAG}", &self.pending[..idx]);
                    out.push(StreamAction::Text(raw));
                    self.pending = self.pending[idx + CLOSE_TAG.len()..].to_string();
                    self.in_block = false;
                    continue;
                }
                break;
            }

            if let Some(pos) = self.pending.find(OPEN_TAG) {
                let before = self.pending[..pos].trim_end().to_string();
                if !before.is_empty() {
                    out.push(StreamAction::Text(before));
                }
                self.pending = self.pending[pos + OPEN_TAG.len()..].to_string();
                self.in_block = true;
                continue;
            }

            let keep = longest_suffix_prefix(&self.pending, OPEN_TAG);
            let safe_len = self.pending.len() - keep;
            let trimmed_len = self.pending[..safe_len].trim_end().len();
            if trimmed_len > 0 {
                let text = self.pending[..trimmed_len].to_string();
                self.pending = self.pending[trimmed_len..].to_string();
                out.push(StreamAction::Text(text));
            }
            break;
        }
        out
    }

    pub fn finish(self) -> StreamFinish {
        let mut leftover = String::new();
        if self.in_block {
            leftover.push_str(OPEN_TAG);
            leftover.push_str(&self.pending);
        } else {
            leftover.push_str(&self.pending);
        }
        if !self.calls.is_empty() {
            // Whitespace-only trailing text around tool blocks is not content.
            if leftover.trim().is_empty() {
                leftover.clear();
            }
        }
        StreamFinish {
            calls: self.calls,
            text: leftover,
        }
    }
}

impl Default for StreamToolParser {
    fn default() -> Self {
        Self::new("call_")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_single_tool_call_block() {
        let raw = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.calls.len(), 1);
        let call = &parsed.calls[0];
        assert!(call.id.starts_with("call_"));
        assert_eq!(call.id.len(), "call_".len() + 24);
        assert!(call.id["call_".len()..]
            .chars()
            .all(|c| c.is_ascii_hexdigit()));
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.input, json!({"city": "Paris"}));
        assert_eq!(call.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(
            serde_json::from_str::<Value>(&call.arguments).unwrap(),
            json!({"city": "Paris"})
        );
    }

    #[test]
    fn parses_multiple_blocks_text_and_unique_ids() {
        let raw = "Let me check.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>\nThen<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[1].name, "get_time");
        assert_eq!(parsed.calls[1].arguments, "{}");
        assert_ne!(parsed.calls[0].id, parsed.calls[1].id);
        assert!(parsed.text.starts_with("Let me check."));
        assert!(parsed.text.contains("Then"));
        assert!(!parsed.text.contains("<tool_call>"));
    }

    #[test]
    fn parses_multiple_objects_in_one_block() {
        let raw = "<tool_call>\n{\"name\":\"a\",\"arguments\":{}}\n  {\"name\":\"b\",\"arguments\":{\"x\":1}}\n</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].name, "a");
        assert_eq!(parsed.calls[1].name, "b");
        assert_eq!(parsed.calls[1].input, json!({"x": 1}));
        assert_eq!(parsed.text, "");
    }

    #[test]
    fn normalizes_arguments_variants() {
        // arguments as a JSON string object
        let raw = "<tool_call>{\"name\":\"f\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}</tool_call>";
        let p = parse_tool_calls(raw);
        assert_eq!(p.calls[0].input, json!({"city": "Paris"}));
        assert_eq!(p.calls[0].arguments, "{\"city\":\"Paris\"}");

        // missing arguments
        let p = parse_tool_calls("<tool_call>{\"name\":\"f\"}</tool_call>");
        assert_eq!(p.calls[0].input, json!({}));
        assert_eq!(p.calls[0].arguments, "{}");

        // non-JSON string arguments
        let p = parse_tool_calls("<tool_call>{\"name\":\"f\",\"arguments\":\"Paris\"}</tool_call>");
        assert_eq!(p.calls[0].input, json!({"arguments": "Paris"}));
        assert_eq!(p.calls[0].arguments, "{\"arguments\":\"Paris\"}");

        // JSON array arguments
        let p = parse_tool_calls("<tool_call>{\"name\":\"f\",\"arguments\":[1,2]}</tool_call>");
        assert_eq!(p.calls[0].input, json!({"value": [1, 2]}));

        // JSON string containing an array
        let p = parse_tool_calls("<tool_call>{\"name\":\"f\",\"arguments\":\"[1,2]\"}</tool_call>");
        assert_eq!(p.calls[0].input, json!({"value": [1, 2]}));
    }

    #[test]
    fn parses_nested_braces_escaped_quotes_and_tag_in_string() {
        let raw = "<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"He said \\\"hi\\\" and </tool_call>\",\"nested\":{\"a\":[1,2,{\"b\":true}]}}}</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "write");
        assert_eq!(
            parsed.calls[0].input["text"],
            json!("He said \"hi\" and </tool_call>")
        );
        assert_eq!(parsed.calls[0].input["nested"]["a"][2]["b"], json!(true));
        assert_eq!(parsed.text, "");
    }

    #[test]
    fn malformed_and_invalid_blocks_left_as_text() {
        let raw = "<tool_call>{\"name\": \"x\", \"arguments\": {</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, raw);

        let raw = "<tool_call>{\"arguments\": {}}</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, raw);

        let raw = "pre<tool_call>not json</tool_call>mid<tool_call>{\"name\":\"ok\",\"arguments\":{}}</tool_call>post";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "ok");
        assert!(parsed.text.contains("pre"));
        assert!(parsed.text.contains("<tool_call>not json</tool_call>"));
        assert!(parsed.text.contains("mid"));
        assert!(parsed.text.contains("post"));
        assert!(!parsed.text.contains("{\"name\":\"ok\""));
    }

    #[test]
    fn no_marker_passthrough() {
        let raw = "The capital of France is Paris.";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.text, raw);
        assert!(parsed.calls.is_empty());
    }

    #[test]
    fn stream_parser_incremental_arbitrary_splits() {
        let full = "Bonjour! Je vérifie. <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"café\"}}</tool_call> et <tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call> fin";
        // Split at every char boundary into 1-char, 2-char and pseudo-random chunks.
        let chars: Vec<char> = full.chars().collect();
        for step in [1usize, 2, 3, 7, 13] {
            let mut parser = StreamToolParser::new("call_");
            let mut text = String::new();
            let mut i = 0;
            while i < chars.len() {
                let end = (i + step).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                for action in parser.feed(&piece) {
                    match action {
                        StreamAction::Text(t) => text.push_str(&t),
                    }
                }
                i = end;
            }
            let finish = parser.finish();
            assert!(
                finish.text.is_empty(),
                "step {step} leftover {:?}",
                finish.text
            );
            assert_eq!(finish.calls.len(), 2, "step {step}");
            assert_eq!(finish.calls[0].name, "get_weather");
            assert_eq!(finish.calls[0].input, json!({"city":"Paris","note":"café"}));
            assert_eq!(finish.calls[1].name, "get_time");
            assert_eq!(
                finish.calls[0].arguments,
                "{\"city\":\"Paris\",\"note\":\"café\"}"
            );
            assert_eq!(text, "Bonjour! Je vérifie. et fin", "step {step}");
        }
    }

    #[test]
    fn stream_parser_pure_block_emits_no_text_and_handles_partials() {
        let mut parser = StreamToolParser::new("toolu_");
        let mut text = String::new();
        for piece in [
            "\n<tool",
            "_call>\n{\"name\":\"f\",",
            "\"arguments\":{}}\n</tool_call>\n",
        ] {
            for action in parser.feed(piece) {
                match action {
                    StreamAction::Text(t) => text.push_str(&t),
                }
            }
        }
        let finish = parser.finish();
        assert!(text.is_empty(), "unexpected text {text:?}");
        assert!(finish.text.is_empty());
        assert_eq!(finish.calls.len(), 1);
        assert!(finish.calls[0].id.starts_with("toolu_"));
        assert_eq!(finish.calls[0].name, "f");

        // Partial opening tag and unclosed block become leftover text.
        let mut parser = StreamToolParser::new("call_");
        let actions = parser.feed("hello <tool");
        assert_eq!(actions, vec![StreamAction::Text("hello".to_string())]);
        let finish = parser.finish();
        assert!(finish.calls.is_empty());
        assert_eq!(finish.text, " <tool");

        let mut parser = StreamToolParser::new("call_");
        let actions = parser.feed("hi <tool_call>{\"name\":\"x\"");
        assert_eq!(actions, vec![StreamAction::Text("hi".to_string())]);
        let finish = parser.finish();
        assert!(finish.calls.is_empty());
        assert_eq!(finish.text, "<tool_call>{\"name\":\"x\"");
    }

    #[test]
    fn stream_parser_malformed_block_passes_through() {
        let mut parser = StreamToolParser::new("call_");
        let mut text = String::new();
        for action in parser.feed("a<tool_call>not json</tool_call>b") {
            match action {
                StreamAction::Text(t) => text.push_str(&t),
            }
        }
        let finish = parser.finish();
        assert!(finish.calls.is_empty());
        assert_eq!(text, "a<tool_call>not json</tool_call>b");
        assert_eq!(finish.text, "");
    }

    #[test]
    fn tool_parse_enable_flags() {
        assert!(!tools_parse_enabled(false, None));
        assert!(tools_parse_enabled(true, None));
        assert!(tools_parse_enabled(true, Some(&json!("auto"))));
        assert!(tools_parse_enabled(true, Some(&json!("required"))));
        assert!(tools_parse_enabled(
            true,
            Some(&json!({"type": "function"}))
        ));
        assert!(!tools_parse_enabled(true, Some(&json!("none"))));
        assert!(!tools_parse_enabled(true, Some(&json!({"type": "none"}))));
        assert!(openai_tools_present(&Some(json!([{"type": "function"}]))));
        assert!(!openai_tools_present(&Some(json!([]))));
        assert!(!openai_tools_present(&Some(Value::Null)));
        assert!(!openai_tools_present(&None));
    }
}
