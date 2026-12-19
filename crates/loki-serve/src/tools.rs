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

/// Find the first `</tool_call>` in `text[start..]` that is outside a JSON
/// string literal. Quotes and backslash escapes inside the block content are
/// tracked so literal `</tool_call>` text inside JSON strings is ignored.
fn find_close_tag_outside_string(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let tag = CLOSE_TAG.as_bytes();
    let mut i = start;
    let mut in_string = false;
    let mut escape = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if bytes[i..].starts_with(tag) {
            return Some(i);
        }
        i += 1;
    }
    None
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
        match find_close_tag_outside_string(text, content_start) {
            Some(idx) => {
                let end = idx + CLOSE_TAG.len();
                match parse_block_content(&text[content_start..idx], id_prefix) {
                    Ok(block_calls) if !block_calls.is_empty() => {
                        calls.extend(block_calls);
                    }
                    _ => {
                        // Malformed/invalid block stays literal text (including tags).
                        out_text.push_str(&text[start..end]);
                    }
                }
                i = end;
            }
            None => {
                out_text.push_str(&text[start..]);
                break;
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

enum BlockScan {
    Candidate(usize),
    NeedMore,
}

/// Incremental tool-call parser for streaming responses.
///
/// Text outside `<tool_call>` blocks is emitted promptly as [`StreamAction`]s
/// while closing the same whitespace rules as [`parse_tool_calls`]: interior
/// whitespace around stripped blocks is preserved, outer whitespace is
/// trimmed when calls are found, and malformed blocks become literal text.
/// The concatenation of emitted text plus [`StreamToolParser::finish`]'s
/// `text` matches non-stream parsing for the same input and any chunking.
/// Closed valid blocks are stripped and accumulated; [`StreamToolParser::finish`]
/// returns all parsed calls plus any leftover text (e.g. an unclosed block or
/// partial tag).
pub struct StreamToolParser {
    id_prefix: String,
    pending: String,
    /// Logical start of unprocessed data in `pending` (avoids O(n) front copies).
    pending_pos: usize,
    in_block: bool,
    /// Incremental close-tag scanner state relative to `pending[pending_pos..]`.
    block_scan: usize,
    block_in_string: bool,
    block_escape: bool,
    calls: Vec<ToolCall>,
    /// Buffered output while the stream starts with whitespace and it is not
    /// yet known whether calls will trim that leading whitespace.
    leading_buffer: Option<String>,
    emitted_non_ws: bool,
    /// Trailing whitespace held back until more text arrives or the stream ends.
    pending_ws: String,
}

impl StreamToolParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            pending: String::new(),
            pending_pos: 0,
            in_block: false,
            block_scan: 0,
            block_in_string: false,
            block_escape: false,
            calls: Vec::new(),
            leading_buffer: None,
            emitted_non_ws: false,
            pending_ws: String::new(),
        }
    }

    fn pending_str(&self) -> &str {
        &self.pending[self.pending_pos..]
    }

    fn consume_pending(&mut self, n: usize) {
        debug_assert!(n <= self.pending.len() - self.pending_pos);
        self.pending_pos += n;
        if self.pending_pos == self.pending.len() {
            self.pending.clear();
            self.pending_pos = 0;
        } else if self.pending_pos >= 4096
            && self.pending_pos >= self.pending.len() - self.pending_pos
        {
            self.pending.drain(..self.pending_pos);
            self.pending_pos = 0;
        }
    }

    /// Append literal remaining-text content, preserving non-stream parity.
    fn append_text(&mut self, fragment: &str, out: &mut Vec<StreamAction>) {
        if fragment.is_empty() {
            return;
        }
        if let Some(buf) = self.leading_buffer.as_mut() {
            buf.push_str(fragment);
            return;
        }
        if self.calls.is_empty()
            && !self.emitted_non_ws
            && self.pending_ws.is_empty()
            && fragment.chars().next().is_some_and(char::is_whitespace)
        {
            // Leading whitespace is trimmed only if calls are found later;
            // buffer the stream until the first valid call or finish.
            self.leading_buffer = Some(fragment.to_string());
            return;
        }
        self.append_live_text(fragment, out);
    }

    fn append_live_text(&mut self, fragment: &str, out: &mut Vec<StreamAction>) {
        if fragment.is_empty() {
            return;
        }
        let trimmed_end = fragment.trim_end().len();
        let trimmed_start = fragment.len() - fragment.trim_start().len();
        if trimmed_start >= trimmed_end {
            self.pending_ws.push_str(fragment);
            return;
        }
        let lead = &fragment[..trimmed_start];
        let middle = &fragment[trimmed_start..trimmed_end];
        let trail = &fragment[trimmed_end..];
        if self.emitted_non_ws || self.calls.is_empty() {
            self.pending_ws.push_str(lead);
        } else {
            // Calls are known to exist and no remaining content has been
            // emitted yet, so outer trim removes leading whitespace.
            self.pending_ws.clear();
        }
        let mut emitted = String::with_capacity(self.pending_ws.len() + middle.len());
        emitted.push_str(&self.pending_ws);
        emitted.push_str(middle);
        self.pending_ws.clear();
        self.pending_ws.push_str(trail);
        self.emitted_non_ws = true;
        out.push(StreamAction::Text(emitted));
    }

    fn flush_leading_buffer(&mut self, out: &mut Vec<StreamAction>) {
        if let Some(buf) = self.leading_buffer.take() {
            self.append_live_text(&buf, out);
        }
    }

    /// Scan newly appended block content once for a `</tool_call>` outside a
    /// JSON string. Scan state carries across feeds, keeping unclosed blocks
    /// linear in the total input size.
    fn scan_block_close(&mut self) -> BlockScan {
        let pending = self.pending_str();
        let bytes = pending.as_bytes();
        let tag = CLOSE_TAG.as_bytes();
        let mut i = self.block_scan;
        let mut in_string = self.block_in_string;
        let mut escape = self.block_escape;
        let result = loop {
            if i >= bytes.len() {
                break BlockScan::NeedMore;
            }
            let b = bytes[i];
            if in_string {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_string = false;
                }
                i += 1;
                continue;
            }
            if b == b'"' {
                in_string = true;
                i += 1;
                continue;
            }
            if bytes[i..].starts_with(tag) {
                break BlockScan::Candidate(i);
            }
            if b == b'<' && bytes.len() - i < tag.len() && tag.starts_with(&bytes[i..]) {
                // A close tag split across deltas: leave `i` at '<' and wait.
                break BlockScan::NeedMore;
            }
            i += 1;
        };
        self.block_scan = i;
        self.block_in_string = in_string;
        self.block_escape = escape;
        result
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        let mut out = Vec::new();
        self.pending.push_str(delta);
        loop {
            if self.in_block {
                match self.scan_block_close() {
                    BlockScan::Candidate(idx) => {
                        let parsed = parse_block_content(
                            &self.pending[self.pending_pos..self.pending_pos + idx],
                            &self.id_prefix,
                        );
                        let tag_end = idx + CLOSE_TAG.len();
                        self.in_block = false;
                        self.block_scan = 0;
                        self.block_in_string = false;
                        self.block_escape = false;
                        match parsed {
                            Ok(calls) if !calls.is_empty() => {
                                self.consume_pending(tag_end);
                                self.calls.extend(calls);
                                self.flush_leading_buffer(&mut out);
                            }
                            _ => {
                                let raw = format!(
                                    "{OPEN_TAG}{}{CLOSE_TAG}",
                                    &self.pending[self.pending_pos..self.pending_pos + idx]
                                );
                                self.consume_pending(tag_end);
                                self.append_text(&raw, &mut out);
                            }
                        }
                        continue;
                    }
                    BlockScan::NeedMore => break,
                }
            }

            let Some(pos) = self.pending_str().find(OPEN_TAG) else {
                let pending = self.pending_str().to_string();
                let keep = longest_suffix_prefix(&pending, OPEN_TAG);
                let safe_len = pending.len() - keep;
                if safe_len > 0 {
                    self.append_text(&pending[..safe_len], &mut out);
                    self.consume_pending(safe_len);
                }
                break;
            };
            if pos > 0 {
                let text = self.pending_str()[..pos].to_string();
                self.append_text(&text, &mut out);
                self.consume_pending(pos);
            }
            self.consume_pending(OPEN_TAG.len());
            self.in_block = true;
            self.block_scan = 0;
            self.block_in_string = false;
            self.block_escape = false;
        }
        out
    }

    pub fn finish(mut self) -> StreamFinish {
        let leftover = if self.in_block {
            format!("{OPEN_TAG}{}", self.pending_str())
        } else {
            self.pending_str().to_string()
        };
        if self.leading_buffer.is_some() && self.calls.is_empty() {
            let mut buf = self.leading_buffer.take().expect("checked above");
            buf.push_str(&leftover);
            return StreamFinish {
                calls: self.calls,
                text: buf,
            };
        }
        let mut emitted = Vec::new();
        if let Some(buf) = self.leading_buffer.take() {
            self.append_live_text(&buf, &mut emitted);
        }
        if !leftover.is_empty() {
            self.append_text(&leftover, &mut emitted);
        }
        let mut text = String::new();
        for action in emitted {
            match action {
                StreamAction::Text(piece) => text.push_str(&piece),
            }
        }
        if self.calls.is_empty() {
            // Without calls non-stream parsing returns the original text
            // unchanged, including any held trailing whitespace.
            text.push_str(&self.pending_ws);
        }
        StreamFinish {
            calls: self.calls,
            text,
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
            assert_eq!(
                text, "Bonjour! Je vérifie.  et  fin",
                "step {step}: streaming must preserve interior whitespace like parse_tool_calls"
            );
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
        assert_eq!(finish.text, " <tool_call>{\"name\":\"x\"");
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

    fn run_stream_chunks(chunks: &[String]) -> (String, StreamFinish) {
        let mut parser = StreamToolParser::new("call_");
        let mut text = String::new();
        for chunk in chunks {
            for action in parser.feed(chunk) {
                match action {
                    StreamAction::Text(t) => text.push_str(&t),
                }
            }
        }
        let finish = parser.finish();
        text.push_str(&finish.text);
        (text, finish)
    }

    fn run_stream_chunk_size(raw: &str, chunk_chars: usize) -> (String, StreamFinish) {
        let chars: Vec<char> = raw.chars().collect();
        let mut chunks = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + chunk_chars).min(chars.len());
            chunks.push(chars[i..end].iter().collect::<String>());
            i = end;
        }
        if chunks.is_empty() {
            chunks.push(String::new());
        }
        run_stream_chunks(&chunks)
    }

    fn assert_stream_matches_non_stream(raw: &str, streamed_text: &str, finish: &StreamFinish) {
        let expected = parse_tool_calls(raw);
        assert_eq!(streamed_text, expected.text, "input: {raw:?}");
        assert_eq!(finish.calls.len(), expected.calls.len(), "input: {raw:?}");
        for (got, want) in finish.calls.iter().zip(&expected.calls) {
            assert_eq!(got.name, want.name);
            assert_eq!(got.arguments, want.arguments);
            assert_eq!(got.input, want.input);
        }
    }

    #[test]
    fn stream_and_non_stream_whitespace_parity_across_chunkings() {
        let cases = [
            "Bonjour! Je vérifie. <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"café\"}}</tool_call> et <tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call> fin",
            "  \n pre <tool_call>{\"name\":\"a\",\"arguments\":{\"x\":1}}</tool_call> mid <tool_call>not json</tool_call> post <tool_call>\n{\"name\":\"b\",\"arguments\":{}}\n{\"name\":\"c\",\"arguments\":{\"z\":\"</tool_call>\"}}\n</tool_call> tail \t\n ",
            "\n\t<tool_call>{\"name\":\"only\",\"arguments\":{}}</tool_call>\n",
            "\n   \t <tool_call>{\"name\":\"after\",\"arguments\":{}}</tool_call>   ",
            "   leading whitespace only with malformed <tool_call>bad</tool_call> and partial <tool",
            "plain text  ",
            "   leading plain text with no blocks",
            "\n",
            "",
        ];
        for raw in cases {
            let expected = parse_tool_calls(raw);
            for step in [1usize, 2, 3, 7, 13, 64, raw.chars().count().max(1)] {
                let (text, finish) = run_stream_chunk_size(raw, step);
                assert_stream_matches_non_stream(raw, &text, &finish);
                assert_eq!(finish.calls.len(), expected.calls.len(), "step {step}");
            }
            // Every two-way split at a char boundary, including splits inside
            // tags, JSON strings, leading whitespace, and malformed blocks.
            let chars: Vec<char> = raw.chars().collect();
            for split in 0..=chars.len() {
                let a: String = chars[..split].iter().collect();
                let b: String = chars[split..].iter().collect();
                let (text, finish) = run_stream_chunks(&[a, b]);
                assert_stream_matches_non_stream(raw, &text, &finish);
            }
        }
    }

    #[test]
    fn handles_pathological_tool_markup_linearly() {
        // Many openers with no closing tag: raw passthrough, no calls.
        let mut many_openers = String::from("start ");
        for _ in 0..4000 {
            many_openers.push_str("<tool_call>");
        }
        let parsed = parse_tool_calls(&many_openers);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, many_openers);
        let (text, finish) = run_stream_chunk_size(&many_openers, 257);
        assert_stream_matches_non_stream(&many_openers, &text, &finish);

        // Many closing tags inside an unterminated JSON string stay inside the
        // block; no valid call / no outside close tag exists.
        let close_tags = "</tool_call>".repeat(5000);
        let unterminated =
            format!("prefix <tool_call>{{\"name\":\"x\",\"arguments\":{{\"text\":\"{close_tags}");
        let parsed = parse_tool_calls(&unterminated);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, unterminated);
        let (text, finish) = run_stream_chunk_size(&unterminated, 311);
        assert_stream_matches_non_stream(&unterminated, &text, &finish);

        // Same tag-inside-string payload with a real terminator parses in one
        // call and streams identically across chunks.
        let valid = format!(
            "before <tool_call>{{\"name\":\"echo\",\"arguments\":{{\"text\":\"{close_tags}\"}}}}</tool_call> after"
        );
        let parsed = parse_tool_calls(&valid);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "echo");
        assert_eq!(parsed.calls[0].input["text"], json!(close_tags));
        for step in [1usize, 17, 97, 1024] {
            let (text, finish) = run_stream_chunk_size(&valid, step);
            assert_stream_matches_non_stream(&valid, &text, &finish);
        }

        // Very long unclosed block (~100 KiB) streamed in many chunks.
        let mut long_block =
            String::from("prefix <tool_call>{\"name\":\"slow\",\"arguments\":{\"text\":\"");
        for _ in 0..10_000 {
            long_block.push_str("abcdefghij");
        }
        let parsed = parse_tool_calls(&long_block);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, long_block);
        let (text, finish) = run_stream_chunk_size(&long_block, 1024);
        assert_stream_matches_non_stream(&long_block, &text, &finish);

        // Many malformed blocks in sequence remain literal and streamed once.
        let many_malformed = "<tool_call>bad</tool_call>".repeat(3000);
        let parsed = parse_tool_calls(&many_malformed);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, many_malformed);
        let (text, finish) = run_stream_chunk_size(&many_malformed, 509);
        assert_stream_matches_non_stream(&many_malformed, &text, &finish);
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
