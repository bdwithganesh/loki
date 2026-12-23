//! Structured tool-call parsing for generated chat text.
//!
//! Qwen2.5/Qwen3/Hermes-style models emit tool calls in content as
//! `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks. Qwen4,
//! MiMo and GLM use the same block with tagged arguments instead of JSON.
//! This module extracts valid blocks into structured calls while leaving
//! malformed blocks (and text without tools) untouched.

use std::collections::HashMap;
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
    /// Remaining content outside valid tool-call blocks (trimmed when calls
    /// were found; unchanged when none were found).
    pub text: String,
    pub calls: Vec<ToolCall>,
    /// Reasoning extracted by architecture-specific output parsers (for example
    /// Muse-Glimmer `to=self` messages). Empty for the generic parsers.
    pub reasoning: String,
    /// True when a parser observed an explicit end-of-turn marker.
    pub end_turn: bool,
}

/// Incremental action emitted while streaming text outside tool-call blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamAction {
    Text(String),
    Reasoning(String),
}

/// Result of finishing a [`StreamToolParser`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamFinish {
    pub calls: Vec<ToolCall>,
    /// Leftover text held back at end of stream (e.g. an unclosed
    /// `<tool_call>` block or a partial opening tag).
    pub text: String,
    /// Leftover reasoning held back at end of stream (Muse-Glimmer only).
    pub reasoning: String,
    /// True when an explicit end-of-turn marker was observed.
    pub end_turn: bool,
}

static TOOL_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a unique tool call id: `prefix` + 24 hex characters.
pub(crate) fn new_tool_id(prefix: &str) -> String {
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

/// Parameter types that a request declares for its tools.
///
/// Some models write arguments as plain text between tags. Whether `5` is a
/// number or a string then depends on the tool's schema.
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas(HashMap<String, HashMap<String, Vec<String>>>);

impl ToolSchemas {
    /// Read the tools of an OpenAI or Anthropic request.
    pub fn new(tools: Option<&Vec<Value>>) -> Self {
        Self(
            tools
                .into_iter()
                .flatten()
                .filter_map(|tool| {
                    let function = tool.get("function").unwrap_or(tool);
                    let name = function.get("name")?.as_str()?.to_string();
                    let schema = function
                        .get("parameters")
                        .or_else(|| function.get("input_schema"));
                    let properties = schema
                        .and_then(|schema| schema.get("properties"))
                        .and_then(Value::as_object);
                    let types = properties
                        .into_iter()
                        .flatten()
                        .map(|(key, schema)| (key.clone(), declared_types(schema)))
                        .collect();
                    Some((name, types))
                })
                .collect(),
        )
    }

    fn has_tool(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// The JSON value of an argument that was written as plain text.
    fn argument(&self, tool: &str, key: &str, raw: &str) -> Value {
        let text = raw.trim();
        let parsed = match text {
            "True" => Some(Value::Bool(true)),
            "False" => Some(Value::Bool(false)),
            "None" => Some(Value::Null),
            _ => serde_json::from_str::<Value>(text).ok(),
        };
        let types = self.0.get(tool).and_then(|types| types.get(key));
        let string = || Value::String(raw.to_string());
        let Some(types) = types.filter(|types| !types.is_empty()) else {
            return parsed.unwrap_or_else(string);
        };
        let matches = |value: &Value| {
            types.iter().any(|ty| match ty.as_str() {
                "number" => value.is_number(),
                "integer" => value.is_i64() || value.is_u64(),
                "boolean" => value.is_boolean(),
                "array" => value.is_array(),
                "object" => value.is_object(),
                "null" => value.is_null(),
                _ => false,
            })
        };
        match parsed {
            Some(value) if matches(&value) => value,
            Some(value) if !types.iter().any(|ty| ty == "string") => value,
            _ => string(),
        }
    }
}

/// The JSON types a parameter schema allows; empty when it does not say.
fn declared_types(schema: &Value) -> Vec<String> {
    let mut types = Vec::new();
    match schema.get("type") {
        Some(Value::String(ty)) => types.push(ty.clone()),
        Some(Value::Array(list)) => {
            types.extend(list.iter().filter_map(Value::as_str).map(str::to_string))
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        let variants = schema.get(key).and_then(Value::as_array);
        types.extend(variants.into_iter().flatten().flat_map(declared_types));
    }
    let choices = schema.get("enum").and_then(Value::as_array);
    if types.is_empty() && choices.is_some_and(|list| list.iter().all(Value::is_string)) {
        types.push("string".to_string());
    }
    types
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
    Ok(new_call(&name, args, id_prefix))
}

/// Take `open`, the text up to `close`, and `close` from the front of `rest`.
fn take_tagged<'a>(rest: &mut &'a str, open: &str, close: &str) -> Option<&'a str> {
    let (inner, after) = rest.trim_start().strip_prefix(open)?.split_once(close)?;
    *rest = after;
    Some(inner)
}

fn new_call(name: &str, input: Map<String, Value>, id_prefix: &str) -> ToolCall {
    let input = Value::Object(input);
    ToolCall {
        id: new_tool_id(id_prefix),
        name: name.to_string(),
        arguments: input.to_string(),
        input,
    }
}

/// Parse the tagged call formats, which carry argument values as plain text:
///
/// - `<function=NAME><parameter=KEY>VALUE</parameter>...</function>` (Qwen4, MiMo)
/// - `NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...` (GLM)
fn parse_tagged_calls(
    content: &str,
    id_prefix: &str,
    schemas: &ToolSchemas,
) -> Result<Vec<ToolCall>, String> {
    let content = content.trim();
    let mut calls = Vec::new();
    if !content.starts_with("<function=") {
        let (name, mut rest) = content.split_at(content.find("<arg_key>").unwrap_or(content.len()));
        let name = name.trim();
        if name.is_empty() || name.contains(|c: char| c.is_whitespace() || c == '<') {
            return Err("tool call has no name".to_string());
        }
        // Without arguments nothing but the name says that this is a call.
        if rest.is_empty() && !schemas.has_tool(name) {
            return Err(format!("'{name}' is not a tool of this request"));
        }
        let mut input = Map::new();
        while !rest.trim().is_empty() {
            let key = take_tagged(&mut rest, "<arg_key>", "</arg_key>").ok_or("missing arg_key")?;
            let value =
                take_tagged(&mut rest, "<arg_value>", "</arg_value>").ok_or("missing arg_value")?;
            let key = key.trim();
            input.insert(key.to_string(), schemas.argument(name, key, value));
        }
        calls.push(new_call(name, input, id_prefix));
        return Ok(calls);
    }
    let mut rest = content;
    while !rest.trim().is_empty() {
        let name = take_tagged(&mut rest, "<function=", ">").ok_or("missing function tag")?;
        let name = name.trim();
        if name.is_empty() {
            return Err("tool call has no name".to_string());
        }
        let mut input = Map::new();
        while let Some(parameter) = take_tagged(&mut rest, "<parameter=", "</parameter>") {
            let (key, value) = parameter.split_once('>').ok_or("unclosed parameter tag")?;
            // The templates put a value on lines of its own.
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let key = key.trim();
            input.insert(key.to_string(), schemas.argument(name, key, value));
        }
        take_tagged(&mut rest, "</function>", "").ok_or("missing closing function tag")?;
        calls.push(new_call(name, input, id_prefix));
    }
    Ok(calls)
}

/// Whether a `<tool_call>` body holds JSON (as opposed to tagged arguments).
/// `None` while only whitespace has been seen.
fn body_is_json(body: &[u8]) -> Option<bool> {
    let first = body.iter().find(|b| !b.is_ascii_whitespace())?;
    Some(*first == b'{')
}

/// Parse one `<tool_call>...</tool_call>` body. Supports one or more JSON
/// objects separated by whitespace, or tagged calls. Any malformed value or
/// invalid object rejects the whole block.
fn parse_block_content(
    content: &str,
    id_prefix: &str,
    schemas: &ToolSchemas,
) -> Result<Vec<ToolCall>, String> {
    if content.len() > crate::output::MAX_PARSER_BLOCK_BYTES {
        return Err("tool_call block exceeds the parser buffer limit".to_string());
    }
    if body_is_json(content.as_bytes()) == Some(false) {
        return parse_tagged_calls(content, id_prefix, schemas);
    }
    // The Qwen2.5 template shows its example in doubled braces, and the model
    // copies them.
    let content = content.trim();
    let content = match content.strip_prefix("{{").and(content.strip_suffix("}}")) {
        Some(_) => &content[1..content.len() - 1],
        None => content,
    };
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
/// Quotes mean nothing in tagged arguments, so those are not tracked.
fn find_close_tag_outside_string(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let tag = CLOSE_TAG.as_bytes();
    let json = body_is_json(&bytes[start..]) == Some(true);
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
        } else if json && b == b'"' {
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
#[allow(dead_code)]
pub fn parse_tool_calls(text: &str) -> ParsedToolCalls {
    parse_tool_calls_with_prefix(text, "call_")
}

/// Like [`parse_tool_calls`] with a custom id prefix (`toolu_` for Anthropic).
#[allow(dead_code)]
pub fn parse_tool_calls_with_prefix(text: &str, id_prefix: &str) -> ParsedToolCalls {
    parse_tool_calls_with_schemas(text, id_prefix, &ToolSchemas::default())
}

fn parse_tool_calls_with_schemas(
    text: &str,
    id_prefix: &str,
    schemas: &ToolSchemas,
) -> ParsedToolCalls {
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
                match parse_block_content(&text[content_start..idx], id_prefix, schemas) {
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
            reasoning: String::new(),
            end_turn: false,
        }
    } else {
        ParsedToolCalls {
            text: out_text.trim().to_string(),
            calls,
            reasoning: String::new(),
            end_turn: false,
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
    schemas: ToolSchemas,
    pending: String,
    /// Logical start of unprocessed data in `pending` (avoids O(n) front copies).
    pending_pos: usize,
    in_block: bool,
    /// Incremental close-tag scanner state relative to `pending[pending_pos..]`.
    block_scan: usize,
    /// Whether the block holds JSON, once its first character has arrived.
    block_json: Option<bool>,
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
            schemas: ToolSchemas::default(),
            pending: String::new(),
            pending_pos: 0,
            in_block: false,
            block_scan: 0,
            block_json: None,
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
        let json = self.block_json.or_else(|| body_is_json(&bytes[i..]));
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
            if b == b'"' && json == Some(true) {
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
        self.block_json = json;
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
                            &self.schemas,
                        );
                        let tag_end = idx + CLOSE_TAG.len();
                        self.in_block = false;
                        self.block_scan = 0;
                        self.block_json = None;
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
                    BlockScan::NeedMore => {
                        if self.pending_str().len() > crate::output::MAX_PARSER_BLOCK_BYTES {
                            let view = self.pending_str().to_string();
                            let raw = if let Some(idx) = view.rfind(CLOSE_TAG) {
                                let raw = format!("{OPEN_TAG}{}{CLOSE_TAG}", &view[..idx]);
                                self.consume_pending(idx + CLOSE_TAG.len());
                                raw
                            } else {
                                let raw = format!("{OPEN_TAG}{view}");
                                self.consume_pending(view.len());
                                raw
                            };
                            self.in_block = false;
                            self.block_scan = 0;
                            self.block_json = None;
                            self.block_in_string = false;
                            self.block_escape = false;
                            self.append_text(&raw, &mut out);
                            continue;
                        }
                        break;
                    }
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
            self.block_json = None;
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
                reasoning: String::new(),
                end_turn: false,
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
                StreamAction::Reasoning(_) => {}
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
            reasoning: String::new(),
            end_turn: false,
        }
    }
}

impl Default for StreamToolParser {
    fn default() -> Self {
        Self::new("call_")
    }
}

/// Namespace token emitted around MiniMax-M3 tool-call markup.
pub const MINIMAX_NS_TOKEN: &str = "]<]minimax[>[";
const MINIMAX_OPEN_TAG: &str = "<tool_call>";
const MINIMAX_CLOSE_TAG: &str = "</tool_call>";

/// Whether `arch` uses the MiniMax-M3 XML tool-call format.
pub fn is_minimax_architecture(arch: Option<&str>) -> bool {
    arch == Some("minimaxm31_sakura")
}

/// Parse generated text with the parser matching the model architecture.
#[allow(dead_code)]
pub fn parse_tool_calls_for_arch(
    arch: Option<&str>,
    text: &str,
    id_prefix: &str,
) -> ParsedToolCalls {
    parse_output_for_arch(arch, text, id_prefix, Some(&ToolSchemas::default()))
}

/// Parse generated output for `arch`, optionally extracting tool calls.
///
/// Muse-Glimmer always runs its ATEM output parser so reasoning/content
/// framing is stripped even when the request supplies no tools; tool blocks are
/// only extracted when `tools` is given. Other architectures delegate to their
/// tool-call parser when enabled, or return the input unchanged.
pub fn parse_output_for_arch(
    arch: Option<&str>,
    text: &str,
    id_prefix: &str,
    tools: Option<&ToolSchemas>,
) -> ParsedToolCalls {
    if crate::output::is_muse_architecture(arch) {
        return crate::output::parse_muse_output(text, id_prefix, tools.is_some());
    }
    let Some(schemas) = tools else {
        return ParsedToolCalls {
            text: text.to_string(),
            calls: Vec::new(),
            reasoning: String::new(),
            end_turn: false,
        };
    };
    if is_minimax_architecture(arch) {
        parse_minimax_tool_calls_with_prefix(text, id_prefix)
    } else if crate::output::is_deepseek_v41_architecture(arch) {
        crate::output::parse_deepseek_dsml(text, id_prefix)
    } else {
        parse_tool_calls_with_schemas(text, id_prefix, schemas)
    }
}

/// Streaming parser selected by model architecture.
pub enum ToolStreamParser {
    Json(StreamToolParser),
    MiniMax(MiniMaxStreamToolParser),
    Muse(crate::output::MuseStreamParser),
    DeepSeek(crate::output::DeepSeekDsmlStreamParser),
}

impl ToolStreamParser {
    /// Parser with tool-call extraction enabled (used by tests and callers that
    /// already decided parsing is enabled).
    #[allow(dead_code)]
    pub fn new(arch: Option<&str>, id_prefix: impl Into<String>) -> Self {
        Self::new_with_tool_parsing(arch, id_prefix, Some(ToolSchemas::default()))
    }

    /// Parser that extracts calls when the request has `tools`. Muse parses its
    /// output envelope in any case.
    pub fn new_with_tool_parsing(
        arch: Option<&str>,
        id_prefix: impl Into<String>,
        tools: Option<ToolSchemas>,
    ) -> Self {
        let parse_tools = tools.is_some();
        if crate::output::is_muse_architecture(arch) {
            ToolStreamParser::Muse(crate::output::MuseStreamParser::new(id_prefix, parse_tools))
        } else if parse_tools && is_minimax_architecture(arch) {
            ToolStreamParser::MiniMax(MiniMaxStreamToolParser::new(id_prefix))
        } else if parse_tools && crate::output::is_deepseek_v41_architecture(arch) {
            ToolStreamParser::DeepSeek(crate::output::DeepSeekDsmlStreamParser::new(id_prefix))
        } else {
            ToolStreamParser::Json(StreamToolParser {
                schemas: tools.unwrap_or_default(),
                ..StreamToolParser::new(id_prefix)
            })
        }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        match self {
            ToolStreamParser::Json(p) => p.feed(delta),
            ToolStreamParser::MiniMax(p) => p.feed(delta),
            ToolStreamParser::Muse(p) => p.feed(delta),
            ToolStreamParser::DeepSeek(p) => p.feed(delta),
        }
    }

    pub fn finish(self) -> StreamFinish {
        match self {
            ToolStreamParser::Json(p) => p.finish(),
            ToolStreamParser::MiniMax(p) => p.finish(),
            ToolStreamParser::Muse(p) => p.finish(),
            ToolStreamParser::DeepSeek(p) => p.finish(),
        }
    }
}

pub(crate) fn parse_xml_attr(attrs: &str, key: &str) -> Result<String, String> {
    let mut rest = attrs.trim_start();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else {
            return Err("malformed XML attribute".to_string());
        };
        let name = rest[..eq].trim();
        let after_eq = rest[eq + 1..].trim_start();
        let quote = after_eq
            .chars()
            .next()
            .ok_or_else(|| "missing attribute quote".to_string())?;
        if quote != '"' && quote != '\'' {
            return Err("attribute value must be quoted".to_string());
        }
        let value_start = &after_eq[quote.len_utf8()..];
        let end = value_start
            .find(quote)
            .ok_or_else(|| "unterminated attribute value".to_string())?;
        if name == key {
            return Ok(value_start[..end].to_string());
        }
        rest = value_start[end + quote.len_utf8()..].trim_start();
    }
    Err(format!("missing attribute '{key}'"))
}

/// Maximum XML element nesting accepted in a MiniMax tool-call block.
/// Deeper blocks are rejected as malformed instead of risking stack overflow.
const MINIMAX_XML_MAX_DEPTH: usize = 64;

struct MiniMaxXmlCursor<'a> {
    text: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> MiniMaxXmlCursor<'a> {
    fn skip_ws(&mut self) {
        while let Some(b) = self.text.as_bytes().get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_element(&mut self) -> Result<(String, Value), String> {
        debug_assert!(self.text[self.pos..].starts_with('<'));
        self.pos += 1;
        let end = self.text[self.pos..]
            .find('>')
            .map(|i| self.pos + i)
            .ok_or_else(|| "unterminated XML tag".to_string())?;
        let tag = self.text[self.pos..end].trim();
        if tag.is_empty()
            || tag.starts_with('/')
            || tag.contains('/')
            || tag.contains(char::is_whitespace)
        {
            return Err(format!("invalid XML element name '{tag}'"));
        }
        if self.depth >= MINIMAX_XML_MAX_DEPTH {
            return Err(format!(
                "XML nesting exceeds the maximum depth of {MINIMAX_XML_MAX_DEPTH}"
            ));
        }
        let name = tag.to_string();
        self.pos = end + 1;
        self.depth += 1;
        let parsed = self.parse_nodes(Some(&name));
        self.depth -= 1;
        let (children, text) = parsed?;
        let value = match children.is_empty() {
            // Leaf values keep their exact text so values with meaningful
            // leading/trailing whitespace round-trip through the template's
            // raw `<key>value</key>` rendering.
            true => Value::String(text),
            false if !text.trim().is_empty() => {
                return Err("mixed text and child elements in XML value".to_string())
            }
            false if children.iter().all(|(tag, _)| tag == "item") => {
                Value::Array(children.into_iter().map(|(_, value)| value).collect())
            }
            false => {
                let mut map = Map::new();
                for (tag, value) in children {
                    map.insert(tag, value);
                }
                Value::Object(map)
            }
        };
        Ok((name, value))
    }

    fn parse_nodes(
        &mut self,
        stop_tag: Option<&str>,
    ) -> Result<(Vec<(String, Value)>, String), String> {
        let mut children = Vec::new();
        let mut text = String::new();
        loop {
            if self.pos >= self.text.len() {
                if let Some(tag) = stop_tag {
                    return Err(format!("missing closing tag </{tag}>"));
                }
                break;
            }
            if let Some(tag) = stop_tag {
                let close = format!("</{tag}>");
                if self.text[self.pos..].starts_with(&close) {
                    self.pos += close.len();
                    return Ok((children, text));
                }
            }
            if self.text.as_bytes()[self.pos] == b'<' {
                if self.text[self.pos..].starts_with("</") {
                    return Err("unexpected closing XML tag".to_string());
                }
                let (name, value) = self.parse_element()?;
                children.push((name, value));
            } else {
                let next = self.text[self.pos..]
                    .find('<')
                    .map(|i| self.pos + i)
                    .unwrap_or(self.text.len());
                text.push_str(&self.text[self.pos..next]);
                self.pos = next;
            }
        }
        Ok((children, text))
    }
}

/// Parse the body of one MiniMax `<tool_call>...</tool_call>` block into one
/// call per `<invoke name="...">` element. The body may contain namespace
/// tokens between tags; they are ignored.
fn parse_minimax_block_content(body: &str, id_prefix: &str) -> Result<Vec<ToolCall>, String> {
    if body.len() > crate::output::MAX_PARSER_BLOCK_BYTES {
        return Err("MiniMax tool_call block exceeds the parser buffer limit".to_string());
    }
    let cleaned = body.replace(MINIMAX_NS_TOKEN, "");
    let mut cursor = MiniMaxXmlCursor {
        text: &cleaned,
        pos: 0,
        depth: 0,
    };
    let mut calls = Vec::new();
    loop {
        cursor.skip_ws();
        if cursor.pos >= cleaned.len() {
            break;
        }
        if !cleaned[cursor.pos..].starts_with("<invoke") {
            return Err("expected <invoke> element".to_string());
        }
        let after = cursor.pos + "<invoke".len();
        if let Some(b) = cleaned.as_bytes().get(after) {
            if !b.is_ascii_whitespace() && *b != b'>' {
                return Err("invalid <invoke> tag".to_string());
            }
        }
        let tag_end = cleaned[after..]
            .find('>')
            .map(|i| after + i)
            .ok_or_else(|| "unterminated <invoke> tag".to_string())?;
        let name = parse_xml_attr(&cleaned[after..tag_end], "name")?;
        let name = name.trim();
        if name.is_empty() {
            return Err("invoke name is empty".to_string());
        }
        let name = name.to_string();
        cursor.pos = tag_end + 1;
        let (children, text) = cursor.parse_nodes(Some("invoke"))?;
        if !text.trim().is_empty() {
            return Err("unexpected text between <invoke> parameters".to_string());
        }
        let mut args = Map::new();
        for (tag, value) in children {
            args.insert(tag, value);
        }
        let input = Value::Object(args);
        calls.push(ToolCall {
            id: new_tool_id(id_prefix),
            name,
            arguments: input.to_string(),
            input,
        });
    }
    if calls.is_empty() {
        return Err("tool_call block has no <invoke> elements".to_string());
    }
    Ok(calls)
}

/// Parse generated MiniMax-M3 text into tool calls plus remaining text.
/// Namespace tokens are ignored inside valid blocks and stripped from the
/// surrounding content when at least one call is parsed.
pub fn parse_minimax_tool_calls_with_prefix(text: &str, id_prefix: &str) -> ParsedToolCalls {
    let mut out_text = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let Some(rel) = text[i..].find(MINIMAX_OPEN_TAG) else {
            out_text.push_str(&text[i..].replace(MINIMAX_NS_TOKEN, ""));
            break;
        };
        let open_start = i + rel;
        let block_start = if text[..open_start].ends_with(MINIMAX_NS_TOKEN) {
            open_start - MINIMAX_NS_TOKEN.len()
        } else {
            open_start
        };
        out_text.push_str(&text[i..block_start].replace(MINIMAX_NS_TOKEN, ""));
        let content_start = open_start + MINIMAX_OPEN_TAG.len();
        match text[content_start..].find(MINIMAX_CLOSE_TAG) {
            Some(rel_close) => {
                let close_idx = content_start + rel_close;
                let end = close_idx + MINIMAX_CLOSE_TAG.len();
                match parse_minimax_block_content(&text[content_start..close_idx], id_prefix) {
                    Ok(block_calls) if !block_calls.is_empty() => calls.extend(block_calls),
                    // Malformed blocks stay literal (including namespace markup).
                    _ => out_text.push_str(&text[block_start..end]),
                }
                i = end;
            }
            None => {
                // Unterminated block: preserve it literally.
                out_text.push_str(&text[block_start..]);
                break;
            }
        }
    }
    if calls.is_empty() {
        ParsedToolCalls {
            text: out_text,
            calls,
            reasoning: String::new(),
            end_turn: false,
        }
    } else {
        ParsedToolCalls {
            text: out_text.trim().to_string(),
            calls,
            reasoning: String::new(),
            end_turn: false,
        }
    }
}

/// Incremental parser for the MiniMax-M3 XML tool-call format.
pub struct MiniMaxStreamToolParser {
    id_prefix: String,
    pending: String,
    pending_pos: usize,
    in_block: bool,
    block_prefix_ns: bool,
    calls: Vec<ToolCall>,
    leading_buffer: Option<String>,
    emitted_non_ws: bool,
    pending_ws: String,
}

impl MiniMaxStreamToolParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            pending: String::new(),
            pending_pos: 0,
            in_block: false,
            block_prefix_ns: false,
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

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        let mut out = Vec::new();
        self.pending.push_str(delta);
        loop {
            if self.in_block {
                let Some(idx) = self.pending_str().find(MINIMAX_CLOSE_TAG) else {
                    if self.pending_str().len() > crate::output::MAX_PARSER_BLOCK_BYTES {
                        let view = self.pending_str().to_string();
                        let mut raw = String::new();
                        if self.block_prefix_ns {
                            raw.push_str(MINIMAX_NS_TOKEN);
                        }
                        if let Some(idx) = view.rfind(MINIMAX_CLOSE_TAG) {
                            raw.push_str(MINIMAX_OPEN_TAG);
                            raw.push_str(&view[..idx]);
                            raw.push_str(MINIMAX_CLOSE_TAG);
                            self.consume_pending(idx + MINIMAX_CLOSE_TAG.len());
                        } else {
                            raw.push_str(MINIMAX_OPEN_TAG);
                            raw.push_str(&view);
                            self.consume_pending(view.len());
                        }
                        self.in_block = false;
                        self.block_prefix_ns = false;
                        self.append_text(&raw, &mut out);
                        continue;
                    }
                    break;
                };
                let body = self.pending_str()[..idx].to_string();
                let tag_end = idx + MINIMAX_CLOSE_TAG.len();
                let prefix_ns = self.block_prefix_ns;
                self.in_block = false;
                self.block_prefix_ns = false;
                match parse_minimax_block_content(&body, &self.id_prefix) {
                    Ok(calls) if !calls.is_empty() => {
                        self.consume_pending(tag_end);
                        self.calls.extend(calls);
                        self.flush_leading_buffer(&mut out);
                    }
                    _ => {
                        let mut raw = String::new();
                        if prefix_ns {
                            raw.push_str(MINIMAX_NS_TOKEN);
                        }
                        raw.push_str(MINIMAX_OPEN_TAG);
                        raw.push_str(&body);
                        raw.push_str(MINIMAX_CLOSE_TAG);
                        self.consume_pending(tag_end);
                        self.append_text(&raw, &mut out);
                    }
                }
                continue;
            }
            let pending = self.pending_str().to_string();
            let open_idx = pending.find(MINIMAX_OPEN_TAG);
            let ns_idx = pending.find(MINIMAX_NS_TOKEN);
            if let Some(n) = ns_idx {
                if open_idx.is_none_or(|o| n < o) {
                    let after_ns = n + MINIMAX_NS_TOKEN.len();
                    let rest = &pending[after_ns..];
                    if rest.starts_with(MINIMAX_OPEN_TAG) {
                        let text = pending[..n].to_string();
                        self.append_text(&text, &mut out);
                        self.consume_pending(after_ns + MINIMAX_OPEN_TAG.len());
                        self.in_block = true;
                        self.block_prefix_ns = true;
                        continue;
                    }
                    if rest.len() < MINIMAX_OPEN_TAG.len() && MINIMAX_OPEN_TAG.starts_with(rest) {
                        // A namespace token followed by a partial `<tool_call>`
                        // tag must stay pending as a unit: emit only the text
                        // before the namespace token and leave
                        // `NS + partial-tag` for the next delta (so malformed
                        // blocks keep their namespace prefix consistent with
                        // non-streaming parsing).
                        let text = pending[..n].to_string();
                        self.append_text(&text, &mut out);
                        self.consume_pending(n);
                        break;
                    }
                    let text = pending[..n].to_string();
                    self.append_text(&text, &mut out);
                    self.consume_pending(after_ns);
                    continue;
                }
            }
            if let Some(o) = open_idx {
                let text = pending[..o].to_string();
                self.append_text(&text, &mut out);
                self.consume_pending(o + MINIMAX_OPEN_TAG.len());
                self.in_block = true;
                self.block_prefix_ns = false;
                continue;
            }
            let keep = longest_suffix_prefix(&pending, MINIMAX_OPEN_TAG)
                .max(longest_suffix_prefix(&pending, MINIMAX_NS_TOKEN));
            let safe_len = pending.len() - keep;
            if safe_len > 0 {
                let text = pending[..safe_len].to_string();
                self.append_text(&text, &mut out);
                self.consume_pending(safe_len);
            }
            break;
        }
        out
    }

    pub fn finish(mut self) -> StreamFinish {
        let leftover = if self.in_block {
            let mut raw = String::new();
            if self.block_prefix_ns {
                raw.push_str(MINIMAX_NS_TOKEN);
            }
            raw.push_str(MINIMAX_OPEN_TAG);
            raw.push_str(self.pending_str());
            raw
        } else {
            // Outside a tool block, stray namespace tokens are stripped just
            // like non-streaming parsing (`parse_minimax_tool_calls_with_prefix`).
            // A partial namespace prefix at end of stream stays literal.
            self.pending_str().replace(MINIMAX_NS_TOKEN, "")
        };
        if self.leading_buffer.is_some() && self.calls.is_empty() {
            let mut buf = self.leading_buffer.take().expect("checked above");
            buf.push_str(&leftover);
            return StreamFinish {
                calls: self.calls,
                text: buf,
                reasoning: String::new(),
                end_turn: false,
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
                StreamAction::Reasoning(_) => {}
            }
        }
        if self.calls.is_empty() {
            text.push_str(&self.pending_ws);
        }
        StreamFinish {
            calls: self.calls,
            text,
            reasoning: String::new(),
            end_turn: false,
        }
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
                        StreamAction::Reasoning(_) => {}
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
                    StreamAction::Reasoning(_) => {}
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
                StreamAction::Reasoning(_) => {}
            }
        }
        let finish = parser.finish();
        assert!(finish.calls.is_empty());
        assert_eq!(text, "a<tool_call>not json</tool_call>b");
        assert_eq!(finish.text, "");
    }

    /// Qwen4/MiMo and GLM write arguments as text, typed by the tool's schema.
    #[test]
    fn tagged_calls_use_the_declared_types() {
        let tools = json!([{"type": "function", "function": {"name": "book", "parameters": {
            "type": "object",
            "properties": {
                "zip": {"type": "string"},
                "guests": {"type": "integer"},
                "late": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                "tags": {"type": "array"},
                "note": {"type": "string"}
            }
        }}}, {"type": "function", "function": {"name": "now"}}]);
        let schemas = ToolSchemas::new(tools.as_array());
        let input = json!({
            "zip": "01234", "guests": 3, "late": true, "tags": ["a", "b"],
            "note": "say \"hi\nthere", "extra": 1.5
        });
        let qwen = "Sure.\n<tool_call>\n<function=book>\n<parameter=zip>\n01234\n</parameter>\n\
            <parameter=guests>\n3\n</parameter>\n<parameter=late>\nTrue\n</parameter>\n\
            <parameter=tags>[\"a\", \"b\"]</parameter>\n\
            <parameter=note>\nsay \"hi\nthere\n</parameter>\n<parameter=extra>1.5</parameter>\n\
            </function>\n</tool_call>\n<tool_call><function=now></function></tool_call>";
        let glm = "Sure.<tool_call>book<arg_key>zip</arg_key><arg_value>01234</arg_value>\n\
            <arg_key>guests</arg_key><arg_value>3</arg_value>\
            <arg_key>late</arg_key><arg_value>true</arg_value>\
            <arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value>\
            <arg_key>note</arg_key><arg_value>say \"hi\nthere</arg_value>\
            <arg_key>extra</arg_key><arg_value>1.5</arg_value></tool_call>\
            <tool_call>now</tool_call>";
        for raw in [qwen, glm] {
            let parsed = parse_output_for_arch(Some("any"), raw, "call_", Some(&schemas));
            assert_eq!(parsed.text, "Sure.");
            let calls = |calls: &[ToolCall]| -> Vec<(String, Value)> {
                let call = |call: &ToolCall| (call.name.clone(), call.input.clone());
                calls.iter().map(call).collect()
            };
            let expected = vec![
                ("book".to_string(), input.clone()),
                ("now".into(), json!({})),
            ];
            assert_eq!(calls(&parsed.calls), expected);
            for size in [1, 2, 7, raw.len()] {
                let mut parser = ToolStreamParser::new_with_tool_parsing(
                    Some("any"),
                    "call_",
                    Some(schemas.clone()),
                );
                let mut text = String::new();
                for chunk in raw.as_bytes().chunks(size) {
                    for action in parser.feed(std::str::from_utf8(chunk).unwrap()) {
                        let StreamAction::Text(piece) = action else {
                            panic!("unexpected {action:?}")
                        };
                        text.push_str(&piece);
                    }
                }
                let finish = parser.finish();
                assert_eq!((text + &finish.text).as_str(), "Sure.", "chunk size {size}");
                assert_eq!(calls(&finish.calls), expected, "chunk size {size}");
            }
        }
    }

    #[test]
    fn malformed_tagged_calls_stay_text() {
        for raw in [
            "<tool_call>unknown_name</tool_call>",
            "<tool_call><function=f><parameter=a>1</function></tool_call>",
            "<tool_call><function=f><parameter=a>1</parameter></tool_call>",
            "<tool_call>f<arg_key>a</arg_key></tool_call>",
            "<tool_call><function=></function></tool_call>",
        ] {
            let parsed = parse_tool_calls(raw);
            assert!(parsed.calls.is_empty(), "{raw}");
            assert_eq!(parsed.text, raw);
        }
    }

    #[test]
    fn doubled_braces_of_the_qwen25_template_are_accepted() {
        let raw =
            "<tool_call>\n{{\"name\": \"f\", \"arguments\": {\"a\": {\"b\": 1}}}}\n</tool_call>";
        let parsed = parse_tool_calls(raw);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].input, json!({"a": {"b": 1}}));
    }

    fn run_stream_chunks(chunks: &[String]) -> (String, StreamFinish) {
        let mut parser = StreamToolParser::new("call_");
        let mut text = String::new();
        for chunk in chunks {
            for action in parser.feed(chunk) {
                match action {
                    StreamAction::Text(t) => text.push_str(&t),
                    StreamAction::Reasoning(_) => {}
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
    fn oversized_json_block_is_bounded_and_streams_identically() {
        let big = "x".repeat(crate::output::MAX_PARSER_BLOCK_BYTES + 4096);
        let raw = format!(
            "pre <tool_call>{{\"name\":\"f\",\"arguments\":{{\"x\":\"{big}\"}}}}</tool_call> post"
        );
        let parsed = parse_tool_calls(&raw);
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, raw);
        let mut parser = ToolStreamParser::new(None, "call_");
        let mut text = String::new();
        let chars: Vec<char> = raw.chars().collect();
        for chunk in chars.chunks(64 * 1024) {
            let piece: String = chunk.iter().collect();
            for action in parser.feed(&piece) {
                match action {
                    StreamAction::Text(t) => text.push_str(&t),
                    StreamAction::Reasoning(_) => {}
                }
            }
        }
        let finish = parser.finish();
        text.push_str(&finish.text);
        assert!(finish.calls.is_empty());
        assert_eq!(text, raw);
    }

    #[test]
    fn minimax_xml_parses_nested_args_and_multiple_invokes() {
        let raw = format!(
            "Let me check.\n{ns}<tool_call>\n{ns}<invoke name=\"get_weather\">{ns}<city>Paris{ns}</city>{ns}<opts>{ns}<unit>c{ns}</unit>{ns}<tags>{ns}<item>a{ns}</item>{ns}<item>b{ns}</item>{ns}</tags>{ns}<n>1{ns}</n>{ns}</opts>{ns}</invoke>\n{ns}<invoke name=\"get_time\">{ns}</invoke>\n{ns}</tool_call>\nDone",
            ns = MINIMAX_NS_TOKEN,
        );
        let parsed = parse_minimax_tool_calls_with_prefix(&raw, "call_");
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(
            parsed.calls[0].input,
            json!({
                "city": "Paris",
                "opts": {"unit": "c", "tags": ["a", "b"], "n": "1"}
            })
        );
        assert_eq!(parsed.calls[1].name, "get_time");
        assert_eq!(parsed.calls[1].input, json!({}));
        assert_eq!(parsed.text, "Let me check.\n\nDone");
        assert!(!parsed.text.contains(MINIMAX_NS_TOKEN));
        // Dispatch by architecture routes MiniMax to the XML parser and keeps
        // the JSON parser for other architectures.
        let dispatched = parse_tool_calls_for_arch(Some("minimaxm31_sakura"), &raw, "call_");
        assert_eq!(dispatched.calls.len(), 2);
        let json_raw = "<tool_call>{\"name\":\"f\",\"arguments\":{\"x\":1}}</tool_call>";
        assert_eq!(
            parse_tool_calls_for_arch(Some("qwen3"), json_raw, "call_")
                .calls
                .len(),
            1
        );
    }

    #[test]
    fn minimax_xml_malformed_blocks_pass_through() {
        for raw in [
            format!(
                "pre {}<tool_call>{}<invoke name=\"x\">no close</tool_call> post",
                MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN
            ),
            format!(
                "pre {}<tool_call>not xml</tool_call> post",
                MINIMAX_NS_TOKEN
            ),
            format!(
                "pre {}<tool_call>{}<invoke>missing name</invoke></tool_call> post",
                MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN
            ),
            format!(
                "pre {}<tool_call>{}<invoke name=\"x\">{}<a>1</b></invoke></tool_call> post",
                MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN
            ),
        ] {
            let parsed = parse_minimax_tool_calls_with_prefix(&raw, "call_");
            assert!(parsed.calls.is_empty(), "unexpected call for {raw:?}");
            assert_eq!(parsed.text, raw);
        }
        // Valid blocks still parse alongside malformed ones.
        let raw = format!(
            "{ns}<tool_call>{ns}<invoke name=\"a\">{ns}</invoke>{ns}</tool_call>mid<tool_call>bad</tool_call>{ns}<tool_call>{ns}<invoke name=\"b\">{ns}<k>v{ns}</k>{ns}</invoke>{ns}</tool_call>",
            ns = MINIMAX_NS_TOKEN,
        );
        let parsed = parse_minimax_tool_calls_with_prefix(&raw, "call_");
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].name, "a");
        assert_eq!(parsed.calls[1].input, json!({"k": "v"}));
        assert!(parsed.text.contains("bad"));
    }

    fn run_minimax_stream(raw: &str, chunk_chars: usize) -> (String, StreamFinish) {
        let mut parser = ToolStreamParser::new(Some("minimaxm31_sakura"), "call_");
        let mut text = String::new();
        let chars: Vec<char> = raw.chars().collect();
        for chunk in chars.chunks(chunk_chars.max(1)) {
            let delta: String = chunk.iter().collect();
            for action in parser.feed(&delta) {
                match action {
                    StreamAction::Text(piece) => text.push_str(&piece),
                    StreamAction::Reasoning(_) => {}
                }
            }
        }
        let finish = parser.finish();
        (text, finish)
    }

    #[test]
    fn minimax_xml_streaming_matches_non_stream_across_chunkings() {
        let raw = format!(
            "Hi.\n{ns}<tool_call>\n{ns}<invoke name=\"get_weather\">{ns}<city>Paris{ns}</city>{ns}<opts>{ns}<a>1{ns}</a>{ns}<b>x{ns}</b>{ns}</opts>{ns}</invoke>\n{ns}<invoke name=\"get_time\">{ns}</invoke>\n{ns}</tool_call>\nBye {ns}<tool_call>{ns}<invoke name=\"f\">{ns}</invoke>{ns}</tool_call>!",
            ns = MINIMAX_NS_TOKEN,
        );
        let expected = parse_minimax_tool_calls_with_prefix(&raw, "call_");
        assert_eq!(expected.calls.len(), 3);
        for chunk in [1usize, 2, 3, 5, 8, 13, 64, 1024] {
            let (text, finish) = run_minimax_stream(&raw, chunk);
            assert_eq!(finish.calls.len(), expected.calls.len(), "chunk {chunk}");
            for (a, b) in finish.calls.iter().zip(expected.calls.iter()) {
                assert_eq!(a.name, b.name);
                assert_eq!(a.input, b.input);
                assert_eq!(a.arguments, b.arguments);
            }
            let mut full = text;
            full.push_str(&finish.text);
            assert_eq!(full, expected.text, "chunk {chunk}");
        }
    }

    #[test]
    fn minimax_stream_malformed_passthrough_and_plain_text() {
        let raw = format!(
            "plain text {} no call and <tool_call>bad</tool_call> end",
            MINIMAX_NS_TOKEN
        );
        let expected = parse_minimax_tool_calls_with_prefix(&raw, "call_");
        assert!(expected.calls.is_empty());
        let (mut text, finish) = run_minimax_stream(&raw, 3);
        assert!(finish.calls.is_empty());
        text.push_str(&finish.text);
        assert_eq!(text, expected.text);
    }

    #[test]
    fn minimax_stream_chunk_boundary_namespace_parity() {
        for raw in [
            format!("pre {}<tool_call>bad</tool_call>", MINIMAX_NS_TOKEN),
            format!("hello {}", MINIMAX_NS_TOKEN),
            format!(
                "pre {}<tool_call>{}<invoke name=\"x\"></invoke></tool_call> tail {}",
                MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN, MINIMAX_NS_TOKEN
            ),
        ] {
            let expected = parse_minimax_tool_calls_with_prefix(&raw, "call_");
            for chunk in [1usize, 2, 3, 5, 7, 64] {
                let (mut text, finish) = run_minimax_stream(&raw, chunk);
                text.push_str(&finish.text);
                assert_eq!(
                    finish.calls.len(),
                    expected.calls.len(),
                    "chunk {chunk} raw {raw:?}"
                );
                for (a, b) in finish.calls.iter().zip(expected.calls.iter()) {
                    assert_eq!(a.name, b.name);
                    assert_eq!(a.input, b.input);
                }
                assert_eq!(text, expected.text, "chunk {chunk} raw {raw:?}");
            }
        }
    }

    #[test]
    fn minimax_xml_deep_nesting_is_rejected_as_malformed() {
        let deep = format!(
            "{}<tool_call>{}<invoke name=\"f\">{}{}{}{}</invoke></tool_call>",
            MINIMAX_NS_TOKEN,
            MINIMAX_NS_TOKEN,
            MINIMAX_NS_TOKEN,
            "<a>".repeat(10_000),
            "</a>".repeat(10_000),
            MINIMAX_NS_TOKEN,
        );
        let parsed = parse_minimax_tool_calls_with_prefix(&deep, "call_");
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, deep);
        // Streaming must also pass the malformed block through unchanged.
        let (mut text, finish) = run_minimax_stream(&deep, 4096);
        assert!(finish.calls.is_empty());
        text.push_str(&finish.text);
        assert_eq!(text, deep);
        // Just under the limit remains valid.
        let depth = MINIMAX_XML_MAX_DEPTH - 1;
        let nested = format!("{}{}{}", "<a>".repeat(depth), "x", "</a>".repeat(depth));
        let ok = format!(
            "{}<tool_call>{}<invoke name=\"f\">{}<deep>{}{}</deep>{}</invoke></tool_call>",
            MINIMAX_NS_TOKEN,
            MINIMAX_NS_TOKEN,
            MINIMAX_NS_TOKEN,
            nested,
            MINIMAX_NS_TOKEN,
            MINIMAX_NS_TOKEN,
        );
        let parsed = parse_minimax_tool_calls_with_prefix(&ok, "call_");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "f");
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
