//! Architecture-specific generated-output parsers.
//!
//! * [`MuseStreamParser`] parses Muse-Glimmer's native ATEM envelope:
//!   `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>/<|eot|>`. `to=self`
//!   bodies become reasoning, other recipients become content, and valid
//!   `<atem:function_calls>` blocks become tool calls. Malformed frames and
//!   blocks are passed through literally.
//! * [`DeepSeekDsmlStreamParser`] parses DeepSeek-V4.1 DSML tool calls:
//!   `<｜DSML｜ calls><｜DSML｜ invoke name="f">...<｜DSML｜ parameter ...>`.
//!   Parameter values are XML-unescaped; `string="true"` keeps the text while
//!   other parameters decode JSON (falling back to text when not valid JSON).
//!
//! Both parsers are incremental and are also used for non-streaming parsing by
//! feeding the whole text once, so streaming and non-streaming results agree for
//! every chunk boundary. Buffers are bounded to [`MAX_PARSER_BLOCK_BYTES`].

use serde_json::{Map, Value};

use crate::tools::{
    new_tool_id, parse_xml_attr, ParsedToolCalls, StreamAction, StreamFinish, ToolCall,
};

pub const MUSE_ARCH: &str = "muse-glimmer";
pub const DEEPSEEK_V41_ARCH: &str = "deepseek_v41";

/// Maximum buffered size of one tool-call block. Larger blocks are passed
/// through as literal text instead of being buffered without bound.
pub const MAX_PARSER_BLOCK_BYTES: usize = 1 << 20;
pub const MAX_TOOL_CALLS_PER_BLOCK: usize = 128;
pub const MAX_TOOL_PARAMETERS_PER_CALL: usize = 512;

pub fn is_muse_architecture(arch: Option<&str>) -> bool {
    arch == Some(MUSE_ARCH)
}

pub fn is_deepseek_v41_architecture(arch: Option<&str>) -> bool {
    arch == Some(DEEPSEEK_V41_ARCH)
}

/// Tells the thoughts from the answer in the text of a model that writes both as
/// messages of their own, for programs that show the text of the engine themselves.
pub struct AnswerSplitter(MuseStreamParser);

impl AnswerSplitter {
    /// `None` if the engine tells them apart for models of `architecture`.
    pub fn new(architecture: &str) -> Option<Self> {
        is_muse_architecture(Some(architecture)).then(|| Self(MuseStreamParser::new("", false)))
    }

    /// The next pieces of text. `true` marks thoughts.
    pub fn feed(&mut self, delta: &str) -> Vec<(String, bool)> {
        let actions = self.0.feed(delta).into_iter();
        actions
            .map(|action| match action {
                StreamAction::Text(text) => (text, false),
                StreamAction::Reasoning(text) => (text, true),
            })
            .collect()
    }

    /// What was held back because it could have become the head of a message.
    pub fn finish(self) -> [(String, bool); 2] {
        let rest = self.0.finish();
        [(rest.reasoning, true), (rest.text, false)]
    }
}

/// Longest suffix of `text` that is a proper prefix of `tag`, respecting UTF-8
/// character boundaries (safe for multi-byte markers such as DSML's `｜`).
fn suffix_prefix_len(text: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(text.len());
    let bytes = text.as_bytes();
    for k in (1..=max).rev() {
        let start = text.len() - k;
        if !text.is_char_boundary(start) {
            continue;
        }
        if &bytes[start..] == &tag.as_bytes()[..k] {
            return k;
        }
    }
    0
}

fn find_earliest<'a>(text: &str, needles: &'a [&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &needle in needles {
        if let Some(idx) = text.find(needle) {
            if best.is_none_or(|(b, _)| idx < b) {
                best = Some((idx, needle));
            }
        }
    }
    best
}

fn push_action(actions: &mut Vec<StreamAction>, action: StreamAction) {
    if let StreamAction::Text(t) = &action {
        if t.is_empty() {
            return;
        }
    }
    if let StreamAction::Reasoning(t) = &action {
        if t.is_empty() {
            return;
        }
    }
    // Merge adjacent pieces on the same channel to keep SSE chunk counts tidy.
    match (actions.last_mut(), action) {
        (Some(StreamAction::Text(prev)), StreamAction::Text(more)) => prev.push_str(&more),
        (Some(StreamAction::Reasoning(prev)), StreamAction::Reasoning(more)) => {
            prev.push_str(&more)
        }
        (_, action) => actions.push(action),
    }
}

fn finish_from_actions(
    calls: Vec<ToolCall>,
    actions: Vec<StreamAction>,
    end_turn: bool,
) -> StreamFinish {
    let mut text = String::new();
    let mut reasoning = String::new();
    for action in actions {
        match action {
            StreamAction::Text(t) => text.push_str(&t),
            StreamAction::Reasoning(r) => reasoning.push_str(&r),
        }
    }
    StreamFinish {
        calls,
        text,
        reasoning,
        end_turn,
    }
}

// ---------------------------------------------------------------------------
// Muse-Glimmer native ATEM output
// ---------------------------------------------------------------------------

const MUSE_START: &str = "<|start|>";
const MUSE_MESSAGE: &str = "<|message|>";
const MUSE_EOM: &str = "<|eom|>";
const MUSE_EOT: &str = "<|eot|>";
const MUSE_END_OF_TEXT: &str = "<|end_of_text|>";
const MUSE_BODY_TERMINATORS: &[&str] = &[MUSE_EOM, MUSE_EOT, MUSE_START, MUSE_END_OF_TEXT];
const MUSE_HEADER_MARKERS: &[&str] = &[MUSE_START, MUSE_EOM, MUSE_EOT, MUSE_END_OF_TEXT];
const MUSE_HEADER_MAX: usize = 1024;

const ATEM_OPEN: &str = "<atem:function_calls>";
const ATEM_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// Incremental extractor for `<atem:function_calls>` blocks inside a Muse
/// content channel. Malformed or unclosed blocks are emitted literally.
struct AtemBlockParser {
    id_prefix: String,
    pending: String,
    pending_pos: usize,
    in_block: bool,
    calls: Vec<ToolCall>,
}

impl AtemBlockParser {
    fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            pending: String::new(),
            pending_pos: 0,
            in_block: false,
            calls: Vec::new(),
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

    fn feed(&mut self, delta: &str, out: &mut Vec<StreamAction>) {
        if delta.is_empty() {
            return;
        }
        self.pending.push_str(delta);
        loop {
            if self.in_block {
                if let Some(idx) = self.pending_str().find(ATEM_CLOSE) {
                    let body = self.pending_str()[..idx].to_string();
                    let raw = format!("{ATEM_OPEN}{body}{ATEM_CLOSE}");
                    self.consume_pending(idx + ATEM_CLOSE.len());
                    self.in_block = false;
                    let parsed = if body.len() > MAX_PARSER_BLOCK_BYTES {
                        Err("tool block exceeds buffer limit".to_string())
                    } else {
                        parse_atem_block(&body, &self.id_prefix)
                    };
                    match parsed {
                        Ok(calls) if !calls.is_empty() => self.calls.extend(calls),
                        _ => push_action(out, StreamAction::Text(raw)),
                    }
                    continue;
                }
                if self.pending_str().len() > MAX_PARSER_BLOCK_BYTES {
                    let raw = format!("{ATEM_OPEN}{}", self.pending_str());
                    self.pending.clear();
                    self.pending_pos = 0;
                    self.in_block = false;
                    push_action(out, StreamAction::Text(raw));
                    break;
                }
                break;
            }
            if let Some(idx) = self.pending_str().find(ATEM_OPEN) {
                if idx > 0 {
                    let text = self.pending_str()[..idx].to_string();
                    self.consume_pending(idx);
                    push_action(out, StreamAction::Text(text));
                }
                self.consume_pending(ATEM_OPEN.len());
                self.in_block = true;
                continue;
            }
            let view = self.pending_str().to_string();
            let keep = suffix_prefix_len(&view, ATEM_OPEN);
            let safe_len = view.len() - keep;
            if safe_len > 0 {
                let text = view[..safe_len].to_string();
                self.consume_pending(safe_len);
                push_action(out, StreamAction::Text(text));
            }
            break;
        }
    }

    fn finish(self) -> (Vec<ToolCall>, String) {
        let leftover = if self.in_block {
            format!("{ATEM_OPEN}{}", self.pending_str())
        } else {
            self.pending_str().to_string()
        };
        (self.calls, leftover)
    }
}

/// Parse the body of one `<atem:function_calls>` block. The Muse prompt notes
/// that ATEM output is regex-parsed rather than required to be valid XML, so
/// parameters are scanned by tag name and keep their exact body text.
fn parse_atem_block(body: &str, id_prefix: &str) -> Result<Vec<ToolCall>, String> {
    let mut calls = Vec::new();
    let mut pos = 0usize;
    let len = body.len();
    loop {
        while pos < len
            && body
                .as_bytes()
                .get(pos)
                .is_some_and(|b| b.is_ascii_whitespace())
        {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let rest = &body[pos..];
        if !rest.starts_with(ATEM_INVOKE_OPEN) {
            return Err("expected <atem:invoke>".to_string());
        }
        let after_name = ATEM_INVOKE_OPEN.len();
        if let Some(b) = rest.as_bytes().get(after_name) {
            if !b.is_ascii_whitespace() && *b != b'>' {
                return Err("invalid <atem:invoke> tag".to_string());
            }
        }
        let tag_end = rest
            .find('>')
            .ok_or_else(|| "unterminated <atem:invoke> tag".to_string())?;
        let attrs = &rest[after_name..tag_end];
        let name = parse_xml_attr(attrs, "name")?;
        let name = name.trim();
        if name.is_empty() {
            return Err("invoke name is empty".to_string());
        }
        let name = name.to_string();
        let inner_start = pos + tag_end + 1;
        let close_rel = body[inner_start..]
            .find(ATEM_INVOKE_CLOSE)
            .ok_or_else(|| "missing </atem:invoke>".to_string())?;
        let inner = &body[inner_start..inner_start + close_rel];
        let args = parse_atem_parameters(inner)?;
        let input = Value::Object(args);
        calls.push(ToolCall {
            id: new_tool_id(id_prefix),
            name,
            arguments: input.to_string(),
            input,
        });
        if calls.len() > MAX_TOOL_CALLS_PER_BLOCK {
            return Err("too many tool calls in one block".to_string());
        }
        pos = inner_start + close_rel + ATEM_INVOKE_CLOSE.len();
    }
    if calls.is_empty() {
        return Err("function_calls block has no <atem:invoke> elements".to_string());
    }
    Ok(calls)
}

fn parse_atem_parameters(inner: &str) -> Result<Map<String, Value>, String> {
    let mut args = Map::new();
    let mut pos = 0usize;
    let len = inner.len();
    loop {
        while pos < len
            && inner
                .as_bytes()
                .get(pos)
                .is_some_and(|b| b.is_ascii_whitespace())
        {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let rest = &inner[pos..];
        if !rest.starts_with(ATEM_PARAM_OPEN) {
            return Err("unexpected text between <atem:parameter> elements".to_string());
        }
        let after_name = ATEM_PARAM_OPEN.len();
        if let Some(b) = rest.as_bytes().get(after_name) {
            if !b.is_ascii_whitespace() && *b != b'>' {
                return Err("invalid <atem:parameter> tag".to_string());
            }
        }
        let tag_end = rest
            .find('>')
            .ok_or_else(|| "unterminated <atem:parameter> tag".to_string())?;
        let attrs = &rest[after_name..tag_end];
        let key = parse_xml_attr(attrs, "name")?;
        let key = key.trim();
        if key.is_empty() {
            return Err("parameter name is empty".to_string());
        }
        let key = key.to_string();
        let value_start = pos + tag_end + 1;
        let close_rel = inner[value_start..]
            .find(ATEM_PARAM_CLOSE)
            .ok_or_else(|| "missing </atem:parameter>".to_string())?;
        let raw = &inner[value_start..value_start + close_rel];
        let value = decode_atem_parameter(raw);
        if args.insert(key, value).is_some() {
            return Err("duplicate parameter name".to_string());
        }
        if args.len() > MAX_TOOL_PARAMETERS_PER_CALL {
            return Err("too many parameters in one invoke".to_string());
        }
        pos = value_start + close_rel + ATEM_PARAM_CLOSE.len();
    }
    Ok(args)
}

/// ATEM renders strings and scalars as-is and lists/objects as JSON. Preserve
/// surrounding whitespace as a string (the template notes spaces are not
/// stripped); otherwise decode JSON values and fall back to a string.
fn decode_atem_parameter(raw: &str) -> Value {
    if raw.is_empty() {
        return Value::String(String::new());
    }
    let trimmed = raw.trim();
    if trimmed.len() != raw.len() {
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
                return value;
            }
        }
        return Value::String(raw.to_string());
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(value) => value,
        Err(_) => Value::String(raw.to_string()),
    }
}

#[derive(Debug)]
enum MuseState {
    Start,
    Header { raw_prefix: String },
    Body { reasoning: bool },
}

/// Incremental parser for Muse-Glimmer native ATEM frame output.
pub struct MuseStreamParser {
    parse_tools: bool,
    pending: String,
    pending_pos: usize,
    state: MuseState,
    atem: AtemBlockParser,
    end_turn: bool,
    /// An implicit ` to=RECIPIENT<|message|>` header is only legal at the very
    /// start of generation (the chat prompt ends with `<|start|>assistant`).
    allow_implicit_header: bool,
}

impl MuseStreamParser {
    pub fn new(id_prefix: impl Into<String>, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            pending: String::new(),
            pending_pos: 0,
            state: MuseState::Start,
            atem: AtemBlockParser::new(id_prefix),
            end_turn: false,
            allow_implicit_header: true,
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

    fn push_body(&mut self, text: &str, reasoning: bool, out: &mut Vec<StreamAction>) {
        if text.is_empty() {
            return;
        }
        if reasoning {
            push_action(out, StreamAction::Reasoning(text.to_string()));
        } else if self.parse_tools {
            self.atem.feed(text, out);
        } else {
            push_action(out, StreamAction::Text(text.to_string()));
        }
    }

    fn flush_plain_content(&mut self, text: String, out: &mut Vec<StreamAction>) {
        if text.is_empty() {
            return;
        }
        self.allow_implicit_header = false;
        if self.parse_tools {
            self.atem.feed(&text, out);
        } else {
            push_action(out, StreamAction::Text(text));
        }
    }

    fn enter_header(&mut self, raw_prefix: &str) {
        self.allow_implicit_header = false;
        self.state = MuseState::Header {
            raw_prefix: raw_prefix.to_string(),
        };
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        let mut out = Vec::new();
        if delta.is_empty() {
            return out;
        }
        self.pending.push_str(delta);
        loop {
            match self.state {
                MuseState::Start => {
                    let p = self.pending_str().to_string();
                    if p.is_empty() {
                        break;
                    }
                    if p.starts_with(MUSE_EOM) {
                        self.consume_pending(MUSE_EOM.len());
                        continue;
                    }
                    if p.starts_with(MUSE_EOT) {
                        self.consume_pending(MUSE_EOT.len());
                        self.end_turn = true;
                        continue;
                    }
                    if p.starts_with(MUSE_END_OF_TEXT) {
                        self.consume_pending(MUSE_END_OF_TEXT.len());
                        self.end_turn = true;
                        continue;
                    }
                    if p.starts_with(MUSE_START) {
                        self.consume_pending(MUSE_START.len());
                        self.enter_header(MUSE_START);
                        continue;
                    }
                    if self.allow_implicit_header {
                        if let Some(consumed) = self.match_implicit_header(&p) {
                            match consumed {
                                ImplicitHeader::Complete => {
                                    self.enter_header("");
                                    continue;
                                }
                                ImplicitHeader::NeedMore => break,
                                ImplicitHeader::No => {}
                            }
                        }
                    }
                    // Plain content (or a later frame marker inside plain text).
                    if let Some((idx, _)) = find_earliest(&p, MUSE_HEADER_MARKERS) {
                        if idx > 0 {
                            let text = p[..idx].to_string();
                            self.flush_plain_content(text, &mut out);
                            self.consume_pending(idx);
                            continue;
                        }
                    }
                    let keep = MUSE_HEADER_MARKERS
                        .iter()
                        .map(|marker| suffix_prefix_len(&p, marker))
                        .max()
                        .unwrap_or(0);
                    let safe_len = p.len() - keep;
                    if safe_len > 0 {
                        let text = p[..safe_len].to_string();
                        self.flush_plain_content(text, &mut out);
                        self.consume_pending(safe_len);
                    }
                    break;
                }
                MuseState::Header { ref raw_prefix } => {
                    let raw_prefix = raw_prefix.clone();
                    let p = self.pending_str().to_string();
                    if let Some(idx) = p.find(MUSE_MESSAGE) {
                        let header = p[..idx].to_string();
                        let reasoning = muse_recipient(&header) == "self";
                        self.consume_pending(idx + MUSE_MESSAGE.len());
                        self.state = MuseState::Body { reasoning };
                        continue;
                    }
                    if let Some((idx, term)) = find_earliest(&p, MUSE_BODY_TERMINATORS) {
                        let end = idx + term.len();
                        let raw = format!("{raw_prefix}{}", &p[..end]);
                        self.consume_pending(end);
                        if term == MUSE_EOT || term == MUSE_END_OF_TEXT {
                            self.end_turn = true;
                        }
                        self.state = MuseState::Start;
                        push_action(&mut out, StreamAction::Text(raw));
                        continue;
                    }
                    if raw_prefix.len() + p.len() > MUSE_HEADER_MAX {
                        let raw = format!("{raw_prefix}{p}");
                        self.consume_pending(p.len());
                        self.state = MuseState::Start;
                        push_action(&mut out, StreamAction::Text(raw));
                        continue;
                    }
                    break;
                }
                MuseState::Body { reasoning } => {
                    let p = self.pending_str().to_string();
                    if let Some((idx, term)) = find_earliest(&p, MUSE_BODY_TERMINATORS) {
                        let body = p[..idx].to_string();
                        if !body.is_empty() {
                            self.push_body(&body, reasoning, &mut out);
                        }
                        self.consume_pending(idx);
                        self.consume_pending(term.len());
                        match term {
                            MUSE_START => self.enter_header(MUSE_START),
                            MUSE_EOT | MUSE_END_OF_TEXT => {
                                self.end_turn = true;
                                self.state = MuseState::Start;
                            }
                            _ => self.state = MuseState::Start,
                        }
                        continue;
                    }
                    let keep = MUSE_BODY_TERMINATORS
                        .iter()
                        .map(|term| suffix_prefix_len(&p, term))
                        .max()
                        .unwrap_or(0);
                    let safe_len = p.len() - keep;
                    if safe_len > 0 {
                        let body = p[..safe_len].to_string();
                        self.push_body(&body, reasoning, &mut out);
                        self.consume_pending(safe_len);
                    }
                    break;
                }
            }
        }
        out
    }

    /// Detect the implicit continuation header emitted after Muse's
    /// `<|start|>assistant` generation prompt (for example ` to=user<|message|>`).
    fn match_implicit_header(&self, pending: &str) -> Option<ImplicitHeader> {
        let ws = pending
            .bytes()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        if ws > 64 {
            return None;
        }
        let rest = &pending[ws..];
        if rest.is_empty() {
            return Some(ImplicitHeader::NeedMore);
        }
        for prefix in ["to=", "assistant to="] {
            if rest.starts_with(prefix) {
                return Some(ImplicitHeader::Complete);
            }
            if prefix.starts_with(rest) {
                return Some(ImplicitHeader::NeedMore);
            }
            if rest.starts_with(prefix) {
                return Some(ImplicitHeader::Complete);
            }
        }
        // `assistant` followed by whitespace could still be `assistant to=`.
        if "assistant to=".starts_with(rest) || rest.starts_with("assistant ") {
            if rest.starts_with("assistant to=") || "assistant to=".starts_with(rest) {
                return Some(ImplicitHeader::NeedMore);
            }
        }
        if rest.starts_with("assistant") && "assistant to=".starts_with(rest) {
            return Some(ImplicitHeader::NeedMore);
        }
        Some(ImplicitHeader::No)
    }

    pub fn finish(mut self) -> StreamFinish {
        let mut out = Vec::new();
        let pending = self.pending_str().to_string();
        let reasoning = matches!(self.state, MuseState::Body { reasoning: true });
        match std::mem::replace(&mut self.state, MuseState::Start) {
            MuseState::Start => {
                if !pending.is_empty() {
                    self.allow_implicit_header = false;
                    self.push_body(&pending, false, &mut out);
                }
            }
            MuseState::Header { raw_prefix } => {
                let raw = format!("{raw_prefix}{pending}");
                if !raw.is_empty() {
                    push_action(&mut out, StreamAction::Text(raw));
                }
            }
            MuseState::Body { .. } => {
                if !pending.is_empty() {
                    self.push_body(&pending, reasoning, &mut out);
                }
            }
        }
        let (calls, atem_leftover) = self.atem.finish();
        if !atem_leftover.is_empty() {
            push_action(&mut out, StreamAction::Text(atem_leftover));
        }
        finish_from_actions(calls, out, self.end_turn)
    }
}

enum ImplicitHeader {
    Complete,
    NeedMore,
    No,
}

fn muse_recipient(header: &str) -> &str {
    for token in header.split_whitespace() {
        if let Some(recipient) = token.strip_prefix("to=") {
            if !recipient.is_empty() {
                return recipient;
            }
        }
    }
    "user"
}

/// Non-streaming Muse-Glimmer output parser (same state machine as streaming).
pub fn parse_muse_output(text: &str, id_prefix: &str, parse_tools: bool) -> ParsedToolCalls {
    let mut parser = MuseStreamParser::new(id_prefix, parse_tools);
    let actions = parser.feed(text);
    let finish = parser.finish();
    let mut content = String::new();
    let mut reasoning = String::new();
    for action in actions {
        match action {
            StreamAction::Text(t) => content.push_str(&t),
            StreamAction::Reasoning(r) => reasoning.push_str(&r),
        }
    }
    content.push_str(&finish.text);
    reasoning.push_str(&finish.reasoning);
    ParsedToolCalls {
        text: content,
        calls: finish.calls,
        reasoning,
        end_turn: finish.end_turn,
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 DSML tool calls
// ---------------------------------------------------------------------------

const DSML_MARKER: &str = "<\u{FF5C}DSML\u{FF5C}";
const DSML_CLOSE_MARKER: &str = "</\u{FF5C}DSML\u{FF5C}";
const DSML_ROOT_TAGS: &[&str] = &["calls", "function_calls"];
const DSML_MAX_TAG_BYTES: usize = 512;
const DSML_MAX_NAME_BYTES: usize = 64;

enum TagMatch {
    Complete {
        name: String,
        attrs: String,
        end: usize,
    },
    NeedMore,
    NotTag,
}

/// Match a tag immediately following a DSML marker. For a close tag
/// (`allowed` checked without attrs), pass `allow_attrs = false`.
fn match_tag(rest: &str, allowed: &[&str], allow_attrs: bool) -> TagMatch {
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return if rest.len() <= DSML_MAX_TAG_BYTES {
            TagMatch::NeedMore
        } else {
            TagMatch::NotTag
        };
    }
    let name_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
    {
        i += 1;
    }
    if i == name_start {
        return TagMatch::NotTag;
    }
    if i - name_start > DSML_MAX_NAME_BYTES {
        return TagMatch::NotTag;
    }
    let name = &rest[name_start..i];
    let exact = allowed.iter().any(|candidate| *candidate == name);
    if !exact {
        let is_prefix = allowed.iter().any(|candidate| candidate.starts_with(name));
        if i >= bytes.len() {
            return if is_prefix {
                TagMatch::NeedMore
            } else {
                TagMatch::NotTag
            };
        }
        let next = bytes[i];
        if is_prefix && (next.is_ascii_whitespace() || next == b'>') {
            return TagMatch::NeedMore;
        }
        return TagMatch::NotTag;
    }
    if i >= bytes.len() {
        return TagMatch::NeedMore;
    }
    let next = bytes[i];
    if !next.is_ascii_whitespace() && next != b'>' {
        return TagMatch::NotTag;
    }
    if !allow_attrs {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return TagMatch::NeedMore;
        }
        if bytes[i] != b'>' {
            return TagMatch::NotTag;
        }
        return TagMatch::Complete {
            name: name.to_string(),
            attrs: String::new(),
            end: i + 1,
        };
    }
    let gt = match rest[i..].find('>') {
        Some(rel) => i + rel,
        None => {
            return if rest.len() <= DSML_MAX_TAG_BYTES {
                TagMatch::NeedMore
            } else {
                TagMatch::NotTag
            }
        }
    };
    if gt > DSML_MAX_TAG_BYTES {
        return TagMatch::NotTag;
    }
    TagMatch::Complete {
        name: name.to_string(),
        attrs: rest[i..gt].to_string(),
        end: gt + 1,
    }
}

fn parse_open_tag_strict(s: &str) -> Result<(String, String, usize), String> {
    if !s.starts_with(DSML_MARKER) {
        return Err("expected DSML open tag".to_string());
    }
    match match_tag(&s[DSML_MARKER.len()..], &["invoke", "parameter"], true) {
        TagMatch::Complete { name, attrs, end } => Ok((name, attrs, DSML_MARKER.len() + end)),
        _ => Err("malformed DSML open tag".to_string()),
    }
}

fn parse_close_tag_strict(s: &str, name: &str) -> Result<usize, String> {
    if !s.starts_with(DSML_CLOSE_MARKER) {
        return Err("expected DSML close tag".to_string());
    }
    match match_tag(&s[DSML_CLOSE_MARKER.len()..], &[name], false) {
        TagMatch::Complete { end, .. } => Ok(DSML_CLOSE_MARKER.len() + end),
        _ => Err("malformed DSML close tag".to_string()),
    }
}

fn find_dsml_close(body: &str, name: &str) -> Result<(usize, usize), String> {
    let mut pos = 0usize;
    while let Some(rel) = body[pos..].find(DSML_CLOSE_MARKER) {
        let at = pos + rel;
        match match_tag(&body[at + DSML_CLOSE_MARKER.len()..], &[name], false) {
            TagMatch::Complete { end, .. } => {
                return Ok((at, DSML_CLOSE_MARKER.len() + end));
            }
            _ => pos = at + DSML_CLOSE_MARKER.len(),
        }
    }
    Err(format!("missing closing DSML {name} tag"))
}

fn skip_ws(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

/// Decode the XML entities emitted by the DeepSeek template (`&amp;`, `&lt;`,
/// `&gt;`, `&quot;`, `&apos;`, MarkupSafe `&#34;`/`&#39;`, and numeric forms).
pub fn unescape_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';').filter(|&i| i <= 12) else {
            out.push('&');
            rest = after;
            continue;
        };
        let entity = &after[..semi];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => {
                if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                {
                    u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                } else if let Some(dec) = entity.strip_prefix('#') {
                    dec.parse::<u32>().ok().and_then(char::from_u32)
                } else {
                    None
                }
            }
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &after[semi + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_dsml_block(body: &str, id_prefix: &str) -> Result<Vec<ToolCall>, String> {
    if body.len() > MAX_PARSER_BLOCK_BYTES {
        return Err("DSML block exceeds the parser buffer limit".to_string());
    }
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut pos = 0usize;
    loop {
        pos = skip_ws(body, pos);
        if pos >= body.len() {
            break;
        }
        if !body[pos..].starts_with(DSML_MARKER) {
            return Err("unexpected text outside DSML invoke".to_string());
        }
        let (tag, attrs, consumed) = parse_open_tag_strict(&body[pos..])?;
        if tag != "invoke" {
            return Err("expected DSML invoke".to_string());
        }
        if calls.len() >= MAX_TOOL_CALLS_PER_BLOCK {
            return Err("too many tool calls in one block".to_string());
        }
        let name = parse_xml_attr(&attrs, "name").map(|value| unescape_xml_entities(&value))?;
        let name = name.trim();
        if name.is_empty() {
            return Err("invoke name is empty".to_string());
        }
        let name = name.to_string();
        pos += consumed;
        let mut args = Map::new();
        loop {
            pos = skip_ws(body, pos);
            if pos >= body.len() {
                return Err("missing closing DSML invoke tag".to_string());
            }
            if body[pos..].starts_with(DSML_CLOSE_MARKER) {
                let consumed = parse_close_tag_strict(&body[pos..], "invoke")?;
                pos += consumed;
                break;
            }
            if !body[pos..].starts_with(DSML_MARKER) {
                return Err("unexpected text inside DSML invoke".to_string());
            }
            let (ptag, pattrs, consumed) = parse_open_tag_strict(&body[pos..])?;
            if ptag != "parameter" {
                return Err("expected DSML parameter".to_string());
            }
            let key = parse_xml_attr(&pattrs, "name").map(|value| unescape_xml_entities(&value))?;
            let key = key.trim();
            if key.is_empty() {
                return Err("parameter name is empty".to_string());
            }
            let key = key.to_string();
            let string_flag = match parse_xml_attr(&pattrs, "string") {
                Ok(value) => Some(unescape_xml_entities(&value)),
                Err(_) => None,
            };
            pos += consumed;
            let (value_rel, close_len) = find_dsml_close(&body[pos..], "parameter")?;
            let raw = &body[pos..pos + value_rel];
            let unescaped = unescape_xml_entities(raw);
            let is_string = string_flag
                .as_deref()
                .map(|s| s.trim().eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let value = if is_string {
                Value::String(unescaped)
            } else {
                match serde_json::from_str::<Value>(unescaped.trim()) {
                    Ok(value) => value,
                    Err(_) => Value::String(unescaped),
                }
            };
            if args.insert(key, value).is_some() {
                return Err("duplicate parameter name".to_string());
            }
            if args.len() > MAX_TOOL_PARAMETERS_PER_CALL {
                return Err("too many parameters in one invoke".to_string());
            }
            pos += value_rel + close_len;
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
        return Err("DSML calls block has no invokes".to_string());
    }
    Ok(calls)
}

/// Incremental parser for DeepSeek-V4.1 DSML tool-call blocks. Whitespace
/// handling matches the JSON `<tool_call>` parser: outer whitespace is trimmed
/// when calls are found, interior whitespace/plain text is preserved, and
/// malformed or unterminated blocks pass through literally.
pub struct DeepSeekDsmlStreamParser {
    id_prefix: String,
    pending: String,
    pending_pos: usize,
    in_block: bool,
    block_tag: String,
    block_raw_open: String,
    block_scan: usize,
    calls: Vec<ToolCall>,
    leading_buffer: Option<String>,
    emitted_non_ws: bool,
    pending_ws: String,
}

impl DeepSeekDsmlStreamParser {
    pub fn new(id_prefix: impl Into<String>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            pending: String::new(),
            pending_pos: 0,
            in_block: false,
            block_tag: String::new(),
            block_raw_open: String::new(),
            block_scan: 0,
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
        push_action(out, StreamAction::Text(emitted));
    }

    fn flush_leading_buffer(&mut self, out: &mut Vec<StreamAction>) {
        if let Some(buf) = self.leading_buffer.take() {
            self.append_live_text(&buf, out);
        }
    }

    /// Returns `Some((close_start, close_len))` when the matching root close
    /// tag is complete in the current pending block.
    fn scan_block_close(&mut self) -> Result<Option<(usize, usize)>, bool> {
        loop {
            let pending = self.pending_str();
            let search = self.block_scan;
            if search > pending.len() {
                self.block_scan = 0;
                continue;
            }
            let Some(rel) = pending[search..].find(DSML_CLOSE_MARKER) else {
                let keep = suffix_prefix_len(&pending[search..], DSML_CLOSE_MARKER);
                self.block_scan = pending.len().saturating_sub(keep);
                return Ok(None);
            };
            let cpos = search + rel;
            let root_tag = self.block_tag.clone();
            match match_tag(
                &pending[cpos + DSML_CLOSE_MARKER.len()..],
                &[root_tag.as_str()],
                false,
            ) {
                TagMatch::Complete { end, .. } => {
                    return Ok(Some((cpos, DSML_CLOSE_MARKER.len() + end)));
                }
                TagMatch::NeedMore => {
                    if pending.len() - cpos <= DSML_MAX_TAG_BYTES {
                        self.block_scan = cpos;
                        return Ok(None);
                    }
                    return Err(true);
                }
                TagMatch::NotTag => {
                    self.block_scan = cpos + DSML_CLOSE_MARKER.len();
                    continue;
                }
            }
        }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<StreamAction> {
        let mut out = Vec::new();
        self.pending.push_str(delta);
        loop {
            if self.in_block {
                match self.scan_block_close() {
                    Err(_) => {
                        // Oversized/malformed: pass the buffered block through literally.
                        let raw = format!("{}{}", self.block_raw_open, self.pending_str());
                        let n = self.pending_str().len();
                        self.consume_pending(n);
                        self.in_block = false;
                        self.block_scan = 0;
                        self.append_text(&raw, &mut out);
                        continue;
                    }
                    Ok(Some((close_start, close_len))) => {
                        let body = self.pending_str()[..close_start].to_string();
                        let close =
                            self.pending_str()[close_start..close_start + close_len].to_string();
                        let raw = format!("{}{}{}", self.block_raw_open, body, close);
                        self.consume_pending(close_start + close_len);
                        self.in_block = false;
                        self.block_scan = 0;
                        match parse_dsml_block(&body, &self.id_prefix) {
                            Ok(calls) if !calls.is_empty() => {
                                self.calls.extend(calls);
                                self.flush_leading_buffer(&mut out);
                            }
                            _ => self.append_text(&raw, &mut out),
                        }
                        continue;
                    }
                    Ok(None) => {
                        let len = self.pending_str().len();
                        if len > MAX_PARSER_BLOCK_BYTES {
                            let raw = format!("{}{}", self.block_raw_open, self.pending_str());
                            self.consume_pending(len);
                            self.in_block = false;
                            self.block_scan = 0;
                            self.append_text(&raw, &mut out);
                            continue;
                        }
                        break;
                    }
                }
            }

            let Some(rel) = self.pending_str().find(DSML_MARKER) else {
                let view = self.pending_str().to_string();
                let keep = suffix_prefix_len(&view, DSML_MARKER);
                let safe_len = view.len() - keep;
                if safe_len > 0 {
                    let text = view[..safe_len].to_string();
                    self.consume_pending(safe_len);
                    self.append_text(&text, &mut out);
                }
                break;
            };
            if rel > 0 {
                let text = self.pending_str()[..rel].to_string();
                self.consume_pending(rel);
                self.append_text(&text, &mut out);
            }
            // Pending now starts with the DSML marker.
            let rest = &self.pending_str()[DSML_MARKER.len()..];
            match match_tag(rest, DSML_ROOT_TAGS, true) {
                TagMatch::Complete { name, end, .. } => {
                    let total = DSML_MARKER.len() + end;
                    let raw_open = self.pending_str()[..total].to_string();
                    self.consume_pending(total);
                    self.in_block = true;
                    self.block_tag = name;
                    self.block_raw_open = raw_open;
                    self.block_scan = 0;
                    continue;
                }
                TagMatch::NeedMore => {
                    if self.pending_str().len() > DSML_MAX_TAG_BYTES {
                        let marker = DSML_MARKER.to_string();
                        self.consume_pending(DSML_MARKER.len());
                        self.append_text(&marker, &mut out);
                        continue;
                    }
                    break;
                }
                TagMatch::NotTag => {
                    let marker = DSML_MARKER.to_string();
                    self.consume_pending(DSML_MARKER.len());
                    self.append_text(&marker, &mut out);
                    continue;
                }
            }
        }
        out
    }

    pub fn finish(mut self) -> StreamFinish {
        let mut out = Vec::new();
        if self.in_block {
            let raw = format!("{}{}", self.block_raw_open, self.pending_str());
            self.consume_pending(self.pending_str().len());
            self.append_text(&raw, &mut out);
        } else {
            let rest = self.pending_str().to_string();
            self.consume_pending(self.pending_str().len());
            if !rest.is_empty() {
                self.append_text(&rest, &mut out);
            }
        }
        if let Some(buf) = self.leading_buffer.take() {
            if self.calls.is_empty() {
                let mut text = buf;
                for action in &out {
                    match action {
                        StreamAction::Text(t) => text.push_str(t),
                        StreamAction::Reasoning(_) => {}
                    }
                }
                return StreamFinish {
                    calls: self.calls,
                    text,
                    reasoning: String::new(),
                    end_turn: false,
                };
            }
            self.append_live_text(&buf, &mut out);
        }
        let mut text = String::new();
        for action in out {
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

/// Non-streaming DeepSeek-V4.1 DSML parser (same state machine as streaming).
pub fn parse_deepseek_dsml(text: &str, id_prefix: &str) -> ParsedToolCalls {
    let mut parser = DeepSeekDsmlStreamParser::new(id_prefix);
    let actions = parser.feed(text);
    let finish = parser.finish();
    let mut content = String::new();
    for action in actions {
        match action {
            StreamAction::Text(t) => content.push_str(&t),
            StreamAction::Reasoning(_) => {}
        }
    }
    content.push_str(&finish.text);
    ParsedToolCalls {
        text: content,
        calls: finish.calls,
        reasoning: finish.reasoning,
        end_turn: finish.end_turn,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thoughts_and_answer_are_split_for_other_programs() {
        assert!(AnswerSplitter::new("qwen3").is_none());
        let text =
            " to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>42 <|x<|eot|>";
        for size in [1, 5, text.len()] {
            let mut splitter = AnswerSplitter::new(MUSE_ARCH).unwrap();
            let mut pieces = Vec::new();
            for chunk in text.as_bytes().chunks(size) {
                pieces.extend(splitter.feed(std::str::from_utf8(chunk).unwrap()));
            }
            pieces.extend(splitter.finish());
            let all = |thoughts: bool| -> String {
                let pieces = pieces.iter().filter(|(_, own)| *own == thoughts);
                pieces.map(|(text, _)| text.as_str()).collect()
            };
            assert_eq!(all(true), "Easy.");
            assert_eq!(all(false), "42 <|x");
        }
    }
    use serde_json::json;

    fn stream_actions(actions: &[StreamAction]) -> (String, String) {
        let mut text = String::new();
        let mut reasoning = String::new();
        for action in actions {
            match action {
                StreamAction::Text(t) => text.push_str(t),
                StreamAction::Reasoning(r) => reasoning.push_str(r),
            }
        }
        (text, reasoning)
    }

    #[test]
    fn unescape_xml_entities_handles_named_numeric_and_unknown() {
        assert_eq!(
            unescape_xml_entities("a &amp; b &lt;c&gt; &quot;d&quot; &#39;e&#39; &#x41;"),
            "a & b <c> \"d\" 'e' A"
        );
        assert_eq!(
            unescape_xml_entities("keep &unknown; and & raw"),
            "keep &unknown; and & raw"
        );
        assert_eq!(unescape_xml_entities("&amp;lt;"), "&lt;");
    }

    #[test]
    fn atem_content_reasoning_tool_call_and_end_turn() {
        let raw = concat!(
            " to=self<|message|>Need weather.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"opts\">{\"a\": [1, 2]}</atem:parameter>\n",
            "<atem:parameter name=\"flag\">true</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let parsed = parse_muse_output(raw, "call_", true);
        assert_eq!(parsed.reasoning, "Need weather.");
        assert_eq!(parsed.text, "Checking.");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(
            parsed.calls[0].input,
            json!({"city": "Oslo", "days": 3, "opts": {"a": [1, 2]}, "flag": true})
        );
        assert!(parsed.end_turn);
        assert!(parsed.calls[0].id.starts_with("call_"));
    }

    #[test]
    fn atem_malformed_and_plain_passthrough() {
        let raw = "plain answer <|not-a-tag|> with text";
        let parsed = parse_muse_output(raw, "call_", true);
        assert_eq!(parsed.text, raw);
        assert!(parsed.calls.is_empty());

        let malformed_tool = concat!(
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">Oslo</atem:invoke></atem:function_calls>",
            "<|eom|><|start|>assistant to=user<|message|>Sorry"
        );
        let parsed = parse_muse_output(malformed_tool, "call_", true);
        assert!(parsed.calls.is_empty());
        assert!(parsed.text.contains("<atem:function_calls>"));
        assert!(parsed.text.ends_with("Sorry"));
        assert!(parsed.text.contains("Sorry"));
        assert!(!parsed.text.contains("<|start|>"));
        assert!(!parsed.text.contains("<|eom|>"));

        // Unterminated frame/header is passed through literally at end of stream.
        let partial = "<|start|>assistant to=user";
        let parsed = parse_muse_output(partial, "call_", true);
        assert_eq!(parsed.text, partial);
    }

    #[test]
    fn atem_tools_disabled_keeps_markup_as_content() {
        let raw = concat!(
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>",
            "</atem:invoke></atem:function_calls><|eot|>"
        );
        let parsed = parse_muse_output(raw, "call_", false);
        assert!(parsed.calls.is_empty());
        assert!(parsed.text.contains("<atem:function_calls>"));
        assert!(parsed.reasoning.is_empty());
    }

    fn chunked_muse(raw: &str, step: usize, parse_tools: bool) -> (String, String, StreamFinish) {
        let mut parser = MuseStreamParser::new("call_", parse_tools);
        let mut text = String::new();
        let mut reasoning = String::new();
        let chars: Vec<char> = raw.chars().collect();
        for chunk in chars.chunks(step.max(1)) {
            let delta: String = chunk.iter().collect();
            let (t, r) = stream_actions(&parser.feed(&delta));
            text.push_str(&t);
            reasoning.push_str(&r);
        }
        let finish = parser.finish();
        text.push_str(&finish.text);
        reasoning.push_str(&finish.reasoning);
        (text, reasoning, finish)
    }

    #[test]
    fn atem_streaming_parity_across_chunk_boundaries() {
        let cases = [
            concat!(
                " to=self<|message|>Reason <bridge> here.<|eom|>",
                "<|start|>assistant to=commentary<|message|>Part one.<|eom|>",
                "<|start|>assistant to=user<|message|>Part two.<|eot|>"
            ),
            concat!(
                "<|eom|><|start|>assistant to=get_weather<|message|>",
                "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
                "<atem:parameter name=\"city\">Oslo &amp; Bergen</atem:parameter>\n",
                "</atem:invoke>\n</atem:function_calls>"
            ),
            "plain <text> without frames",
            concat!(
                "<|start|>assistant to=get_weather<|message|><atem:function_calls>bad",
                "<|eom|><|start|>assistant to=user<|message|>tail"
            ),
        ];
        for raw in cases {
            let expected = parse_muse_output(raw, "call_", true);
            for step in [1usize, 2, 3, 5, 8, 17, 1024] {
                let (text, reasoning, finish) = chunked_muse(raw, step, true);
                assert_eq!(text, expected.text, "step {step} raw {raw:?}");
                assert_eq!(reasoning, expected.reasoning, "step {step} raw {raw:?}");
                assert_eq!(finish.calls.len(), expected.calls.len(), "step {step}");
                for (a, b) in finish.calls.iter().zip(expected.calls.iter()) {
                    assert_eq!(a.name, b.name);
                    assert_eq!(a.input, b.input);
                    assert_eq!(a.arguments, b.arguments);
                }
                assert_eq!(finish.end_turn, expected.end_turn);
            }
        }
    }

    #[test]
    fn atem_oversized_block_is_bounded_and_passthrough() {
        let mut raw = String::from(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"x\">",
        );
        let big = "a".repeat(MAX_PARSER_BLOCK_BYTES + 4096);
        raw.push_str(&big);
        raw.push_str("</atem:parameter></atem:invoke></atem:function_calls><|eot|>");
        let parsed = parse_muse_output(&raw, "call_", true);
        assert!(parsed.calls.is_empty());
        assert!(parsed.text.contains(&big));
        // Streaming large feeds stays identical to non-stream passthrough.
        let (text, _reasoning, finish) = chunked_muse(&raw, 64 * 1024, true);
        assert!(finish.calls.is_empty());
        assert_eq!(text, parsed.text);
    }

    fn dsml(s: &str) -> String {
        s.replace("|/M|", DSML_CLOSE_MARKER)
            .replace("|M|", DSML_MARKER)
    }

    #[test]
    fn dsml_parses_escaped_string_and_typed_parameters() {
        let raw = dsml(concat!(
            "Checking.\n|M| calls>\n",
            "|M| invoke name=\"get_weather\">\n",
            "|M| parameter name=\"city\" string=\"true\">A &amp; B &lt;C&gt;|/M| parameter>\n",
            "|M| parameter name=\"days\" string=\"false\">3|/M| parameter>\n",
            "|M| parameter name=\"opts\" string=\"false\">{\"q\":\"x &amp; y\",\"n\":[1,2]}|/M| parameter>\n",
            "|/M| invoke>\n|/M| calls>\nDone"
        ));
        let parsed = parse_deepseek_dsml(&raw, "call_");
        assert_eq!(parsed.text, "Checking.\n\nDone");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(
            parsed.calls[0].input,
            json!({"city": "A & B <C>", "days": 3, "opts": {"q": "x & y", "n": [1, 2]}})
        );
        assert!(parsed.calls[0].id.starts_with("call_"));

        // function_calls alias and string="true" keeps numeric-looking text.
        let raw = dsml(concat!(
            "|M| function_calls>",
            "|M| invoke name=\"second\">",
            "|M| parameter name=\"q\" string=\"true\">1|/M| parameter>",
            "|/M| invoke>|/M| function_calls>"
        ));
        let parsed = parse_deepseek_dsml(&raw, "call_");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "second");
        assert_eq!(parsed.calls[0].input, json!({"q": "1"}));
    }

    #[test]
    fn dsml_malformed_blocks_pass_through() {
        let cases = vec![
            "plain text with no calls".to_string(),
            dsml("pre  post"),
            dsml("pre |M| invoke name=\"x\">|/M| invoke> post"),
            dsml("pre |M| calls bad|/M| calls> post"),
            dsml("pre |M| calls>|M| invoke name=\"x\">|/M| invoke> post"),
            dsml("pre |M| calls>"),
            dsml("|M| call"),
        ];
        for raw in cases {
            let parsed = parse_deepseek_dsml(&raw, "call_");
            assert!(parsed.calls.is_empty(), "unexpected call for {raw:?}");
            assert_eq!(parsed.text, raw);
        }
        let raw = dsml(concat!(
            "abc|M| calls>|M| invoke name=\"ok\">|M| parameter name=\"x\" string=\"true\">1|/M| parameter>|/M| invoke>|/M| calls>",
            "mid|M| calls>bad|/M| calls>tail"
        ));
        let parsed = parse_deepseek_dsml(&raw, "call_");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "ok");
        assert!(parsed.text.contains("abc"));
        assert!(parsed.text.contains("bad"));
        assert!(parsed.text.contains("tail"));
    }

    fn chunked_dsml(raw: &str, step: usize) -> (String, StreamFinish) {
        let mut parser = DeepSeekDsmlStreamParser::new("call_");
        let mut text = String::new();
        let chars: Vec<char> = raw.chars().collect();
        for chunk in chars.chunks(step.max(1)) {
            let delta: String = chunk.iter().collect();
            let (t, _) = stream_actions(&parser.feed(&delta));
            text.push_str(&t);
        }
        let finish = parser.finish();
        text.push_str(&finish.text);
        (text, finish)
    }

    #[test]
    fn dsml_streaming_parity_across_chunk_boundaries() {
        let cases = [
            dsml(concat!(
                "Checking.\n\n",
                "|M| calls>\n|M| invoke name=\"get_weather\">\n",
                "|M| parameter name=\"city\" string=\"true\">A &amp; B|/M| parameter>\n",
                "|/M| invoke>\n|/M| calls>\nDone"
            )),
            dsml("  \n pre |M| calls>bad|/M| calls> mid \n"),
            dsml("stray |M| marker and partial <\u{FF5C}DSML"),
            "  \n plain text  \n".to_string(),
            "".to_string(),
        ];
        for raw in &cases {
            let expected = parse_deepseek_dsml(raw, "call_");
            for step in [1usize, 2, 3, 5, 7, 13, 64] {
                let (text, finish) = chunked_dsml(raw, step);
                assert_eq!(text, expected.text, "step {step} raw {raw:?}");
                assert_eq!(finish.calls.len(), expected.calls.len(), "step {step}");
                for (a, b) in finish.calls.iter().zip(expected.calls.iter()) {
                    assert_eq!(a.name, b.name);
                    assert_eq!(a.input, b.input);
                    assert_eq!(a.arguments, b.arguments);
                }
            }
        }
    }

    #[test]
    fn dsml_oversized_and_pathological_buffers_are_bounded() {
        let big = "x".repeat(MAX_PARSER_BLOCK_BYTES + 4096);
        let raw = format!(
            "pre {} post",
            dsml(&format!(
                "|M| calls>|M| invoke name=\"f\">|M| parameter name=\"x\" string=\"true\">{}|/M| parameter>|/M| invoke>|/M| calls>",
                big
            ))
        );
        let parsed = parse_deepseek_dsml(&raw, "call_");
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, raw);
        let (mut text, finish) = chunked_dsml(&raw, 32 * 1024);
        text.push_str(&finish.text);
        assert!(finish.calls.is_empty());
        assert_eq!(text, raw);

        // Many small malformed blocks remain literal and streamable.
        let many = dsml("|M| calls>bad|/M| calls>").repeat(500);
        let parsed = parse_deepseek_dsml(&many, "call_");
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.text, many);
        let (mut text, finish) = chunked_dsml(&many, 97);
        text.push_str(&finish.text);
        assert!(finish.calls.is_empty());
        assert_eq!(text, many);
    }

    #[test]
    fn atem_duplicate_and_deep_parameters_are_rejected_as_malformed() {
        let dup = concat!(
            "<atem:function_calls><atem:invoke name=\"f\">",
            "<atem:parameter name=\"a\">1</atem:parameter>",
            "<atem:parameter name=\"a\">2</atem:parameter>",
            "</atem:invoke></atem:function_calls>"
        );
        assert!(parse_atem_block(dup, "call_").is_err());
        let mut deep = String::from("<atem:function_calls><atem:invoke name=\"f\">");
        for i in 0..(MAX_TOOL_PARAMETERS_PER_CALL + 5) {
            deep.push_str(&format!("<atem:parameter name=\"p{i}\">v</atem:parameter>"));
        }
        deep.push_str("</atem:invoke></atem:function_calls>");
        assert!(parse_atem_block(&deep, "call_").is_err());
    }
}
