//! Constrained JSON generation: JSON-object mode + JSON Schema subset with
//! token-level logit masking.
//!
//! The supported schema subset is deliberately small and deterministic:
//!
//! * `type`: `"object"`, `"array"`, `"string"`, `"integer"`, `"number"`,
//!   `"boolean"`, `"null"` (string or array of these; omitted = any type).
//! * `properties`, `required`, `additionalProperties` (boolean; default true).
//! * `items` (a single schema object; omitted = any value).
//! * `enum` / `const`: JSON primitives only (`string`, `number`, `boolean`,
//!   `null`).
//!
//! Annotation keywords `title`, `description`, `$schema`, `default` and
//! `examples` are accepted and ignored. Every other keyword (including `$ref`,
//! `pattern`, `anyOf`/`oneOf`/`allOf`, `minimum`/`maximum`, `minLength`/
//! `maxLength`, `minItems`/`maxItems`) is rejected with a clear error.
//!
//! JSON-object mode accepts one top-level JSON object with arbitrary members
//! and optional leading/trailing JSON whitespace. Schema mode accepts one
//! top-level JSON value satisfying the schema with optional surrounding JSON
//! whitespace. Enum/const values are emitted using their canonical compact
//! JSON encoding. Property keys match their canonical JSON string encoding;
//! extra keys (when `additionalProperties` is true) must be plain UTF-8 JSON
//! strings without backslash escapes, which keeps decoded-key classification
//! exact without a second decoder.

use std::collections::HashMap;

use loki_tokenizer::Tokenizer;
use serde_json::Value;

const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum UTF-8 byte length of a property name (keys of `properties` and names in
/// `required`). Bounds key-trie size and recursive-stack-independent path work.
const MAX_PROPERTY_NAME_BYTES: usize = 256;
/// Maximum canonical JSON byte length of one `enum`/`const` literal.
const MAX_ENUM_LITERAL_BYTES: usize = 4096;
/// Maximum total canonical bytes of all matching `enum` literals in one schema node.
const MAX_ENUM_TOTAL_BYTES: usize = 64 * 1024;

const T_OBJECT: u8 = 1 << 0;
const T_ARRAY: u8 = 1 << 1;
const T_STRING: u8 = 1 << 2;
const T_INTEGER: u8 = 1 << 3;
const T_NUMBER: u8 = 1 << 4;
const T_BOOL: u8 = 1 << 5;
const T_NULL: u8 = 1 << 6;
const T_ALL: u8 = T_OBJECT | T_ARRAY | T_STRING | T_INTEGER | T_NUMBER | T_BOOL | T_NULL;

const SUPPORTED_KEYWORDS: &str =
    "type, properties, required, additionalProperties, items, enum, const";
const IGNORED_ANNOTATIONS: &[&str] = &["title", "description", "$schema", "default", "examples"];

/// Compiled JSON-object or JSON-Schema constraint.
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    nodes: Vec<Node>,
    enums: Vec<EnumNode>,
    keys: Vec<KeyNode>,
    root: u32,
}

#[derive(Debug, Clone)]
struct Node {
    types: u8,
    enum_root: Option<u32>,
    object: Option<ObjectSpec>,
    array_item: u32,
}

#[derive(Debug, Clone)]
struct ObjectSpec {
    /// Trie root for declared property names (`None` = arbitrary JSON string
    /// keys with any value, used by JSON mode and property-less schemas with
    /// `additionalProperties: true`).
    key_root: Option<u32>,
    additional: bool,
    required_mask: u64,
}

#[derive(Debug, Clone, Copy)]
struct KeyTerminal {
    child: u32,
    prop_bit: u8,
}

#[derive(Debug, Clone)]
struct KeyNode {
    edges: Vec<(u8, u32)>,
    terminal: Option<KeyTerminal>,
    /// Bitmask of all declared-property bits reachable from this trie node
    /// (including `terminal`). Maintained incrementally by `key_insert` (the
    /// bit is OR-ed into every node along the inserted key's path), so mask
    /// computation is iterative and never recurses over key length.
    terminals_mask: u64,
}

#[derive(Debug, Clone)]
struct EnumNode {
    terminal: bool,
    edges: Vec<(u8, u32)>,
}

fn any_node() -> Node {
    Node {
        types: T_ALL,
        enum_root: None,
        object: Some(ObjectSpec {
            key_root: None,
            additional: true,
            required_mask: 0,
        }),
        array_item: 0,
    }
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn type_bit(name: &str) -> Result<u8, String> {
    match name {
        "object" => Ok(T_OBJECT),
        "array" => Ok(T_ARRAY),
        "string" => Ok(T_STRING),
        "integer" => Ok(T_INTEGER),
        "number" => Ok(T_NUMBER),
        "boolean" => Ok(T_BOOL),
        "null" => Ok(T_NULL),
        other => Err(format!(
            "unsupported schema type '{other}' (supported: object, array, string, integer, number, boolean, null)"
        )),
    }
}

fn primitive_info(value: &Value) -> Result<(u8, Vec<u8>), String> {
    match value {
        Value::String(s) => Ok((
            T_STRING,
            serde_json::to_string(s)
                .map_err(|e| format!("cannot encode enum/const string: {e}"))?
                .into_bytes(),
        )),
        Value::Bool(true) => Ok((T_BOOL, b"true".to_vec())),
        Value::Bool(false) => Ok((T_BOOL, b"false".to_vec())),
        Value::Null => Ok((T_NULL, b"null".to_vec())),
        Value::Number(n) => Ok((
            if n.is_i64() || n.is_u64() {
                T_INTEGER
            } else {
                T_NUMBER
            },
            n.to_string().into_bytes(),
        )),
        _ => Err(
            "schema 'enum'/'const' supports only JSON primitives (string, number, boolean, null)"
                .to_string(),
        ),
    }
}

fn primitive_matches(kind: u8, types: u8) -> bool {
    if kind == T_INTEGER {
        types & (T_INTEGER | T_NUMBER) != 0
    } else if kind == T_NUMBER {
        types & T_NUMBER != 0
    } else {
        types & kind != 0
    }
}

struct Compiler {
    nodes: Vec<Node>,
    enums: Vec<EnumNode>,
    keys: Vec<KeyNode>,
}

impl Compiler {
    fn new() -> Self {
        Self {
            nodes: vec![any_node()],
            enums: Vec::new(),
            keys: Vec::new(),
        }
    }

    fn new_enum_node(&mut self) -> u32 {
        let id = self.enums.len() as u32;
        self.enums.push(EnumNode {
            terminal: false,
            edges: Vec::new(),
        });
        id
    }

    fn enum_insert(&mut self, root: u32, bytes: &[u8]) {
        let mut node = root;
        for &b in bytes {
            let existing = self.enums[node as usize]
                .edges
                .iter()
                .find(|(edge, _)| *edge == b)
                .map(|(_, next)| *next);
            node = if let Some(next) = existing {
                next
            } else {
                let next = self.new_enum_node();
                self.enums[node as usize].edges.push((b, next));
                next
            };
        }
        self.enums[node as usize].terminal = true;
    }

    fn new_key_node(&mut self) -> u32 {
        let id = self.keys.len() as u32;
        self.keys.push(KeyNode {
            edges: Vec::new(),
            terminal: None,
            terminals_mask: 0,
        });
        id
    }

    /// Insert one declared property key, OR-ing its property bit into the
    /// `terminals_mask` of every trie node on the path (including the terminal
    /// node). Because bits are unique per property and the trie only grows,
    /// this yields exactly the set of property bits reachable from each node
    /// without any post-insertion recursive traversal.
    fn key_insert(&mut self, root: u32, content: &[u8], term: KeyTerminal) {
        let bit = 1u64 << term.prop_bit;
        let mut node = root;
        self.keys[node as usize].terminals_mask |= bit;
        for &b in content {
            let existing = self.keys[node as usize]
                .edges
                .iter()
                .find(|(edge, _)| *edge == b)
                .map(|(_, next)| *next);
            node = if let Some(next) = existing {
                next
            } else {
                let next = self.new_key_node();
                self.keys[node as usize].edges.push((b, next));
                next
            };
            self.keys[node as usize].terminals_mask |= bit;
        }
        self.keys[node as usize].terminal = Some(term);
    }

    fn compile(&mut self, schema: &Value, depth: usize) -> Result<u32, String> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(format!("schema nesting exceeds {MAX_SCHEMA_DEPTH} levels"));
        }
        let obj = schema
            .as_object()
            .ok_or_else(|| "schema must be a JSON object".to_string())?;
        if obj.is_empty() {
            return Ok(0);
        }
        let mut has_constraints = false;
        for key in obj.keys() {
            if matches!(
                key.as_str(),
                "type"
                    | "properties"
                    | "required"
                    | "additionalProperties"
                    | "items"
                    | "enum"
                    | "const"
            ) {
                has_constraints = true;
            } else if !IGNORED_ANNOTATIONS.contains(&key.as_str()) {
                return Err(format!(
                    "unsupported JSON schema keyword '{key}' (supported: {SUPPORTED_KEYWORDS}; ignored annotations: {})",
                    IGNORED_ANNOTATIONS.join(", ")
                ));
            }
        }
        if !has_constraints {
            return Ok(0);
        }

        let types = match obj.get("type") {
            None => T_ALL,
            Some(Value::String(s)) => type_bit(s)?,
            Some(Value::Array(items)) => {
                if items.is_empty() {
                    return Err("schema 'type' array must not be empty".to_string());
                }
                let mut mask = 0u8;
                for item in items {
                    let name = item.as_str().ok_or_else(|| {
                        "schema 'type' array must contain only strings".to_string()
                    })?;
                    mask |= type_bit(name)?;
                }
                mask
            }
            Some(_) => return Err("schema 'type' must be a string or array of strings".to_string()),
        };

        // Compile unique schema children first (they get stable node ids).
        let mut props: Vec<(String, u32)> = Vec::new();
        if let Some(value) = obj.get("properties") {
            let map = value
                .as_object()
                .ok_or_else(|| "schema 'properties' must be an object".to_string())?;
            // Reject excessive property counts before compiling children or
            // building the key trie (same limit/message as the post-check below).
            if types & T_OBJECT != 0 && map.len() > 64 {
                return Err(
                    "schemas with more than 64 properties per object are not supported".to_string(),
                );
            }
            for (name, child_schema) in map {
                if name.len() > MAX_PROPERTY_NAME_BYTES {
                    return Err(format!(
                        "schema property name is too long ({} bytes; maximum is {MAX_PROPERTY_NAME_BYTES} bytes)",
                        name.len()
                    ));
                }
                let child = self.compile(child_schema, depth + 1)?;
                props.push((name.clone(), child));
            }
        }

        let mut required: Vec<String> = Vec::new();
        if let Some(value) = obj.get("required") {
            let arr = value
                .as_array()
                .ok_or_else(|| "schema 'required' must be an array of strings".to_string())?;
            for item in arr {
                let name = item
                    .as_str()
                    .ok_or_else(|| "schema 'required' must contain only strings".to_string())?;
                if name.len() > MAX_PROPERTY_NAME_BYTES {
                    return Err(format!(
                        "schema 'required' name is too long ({} bytes; maximum is {MAX_PROPERTY_NAME_BYTES} bytes)",
                        name.len()
                    ));
                }
                if !required.iter().any(|existing| existing == name) {
                    // Fail as soon as the 65th unique name appears so a large
                    // array of duplicates cannot make deduplication quadratic.
                    if required.len() >= 64 {
                        return Err(
                            "schemas with more than 64 required properties are not supported"
                                .to_string(),
                        );
                    }
                    required.push(name.to_string());
                }
            }
        }

        let additional = match obj.get("additionalProperties") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(
                "schema 'additionalProperties' must be a boolean (subschemas are not supported)"
                    .to_string(),
            ),
        };

        let array_item = match obj.get("items") {
            None => 0,
            Some(value) => {
                if !value.is_object() {
                    return Err(
                        "schema 'items' must be a schema object (tuple/boolean items are not supported)"
                            .to_string(),
                    );
                }
                self.compile(value, depth + 1)?
            }
        };

        let mut enum_literals: Vec<Vec<u8>> = Vec::new();
        let mut enum_total_bytes = 0usize;
        if let Some(value) = obj.get("enum") {
            let arr = value
                .as_array()
                .ok_or_else(|| "schema 'enum' must be an array".to_string())?;
            if arr.is_empty() {
                return Err("schema 'enum' must not be empty".to_string());
            }
            for item in arr {
                let (kind, bytes) = primitive_info(item)?;
                if primitive_matches(kind, types) {
                    if bytes.len() > MAX_ENUM_LITERAL_BYTES {
                        return Err(format!(
                            "schema 'enum' literal is too long ({} bytes; maximum is {MAX_ENUM_LITERAL_BYTES} bytes)",
                            bytes.len()
                        ));
                    }
                    enum_total_bytes = enum_total_bytes.saturating_add(bytes.len());
                    if enum_total_bytes > MAX_ENUM_TOTAL_BYTES {
                        return Err(format!(
                            "schema 'enum' literals exceed the total limit of {MAX_ENUM_TOTAL_BYTES} canonical bytes"
                        ));
                    }
                    enum_literals.push(bytes);
                }
            }
            if enum_literals.is_empty() {
                return Err(
                    "schema 'enum' has no primitive values matching its declared 'type'"
                        .to_string(),
                );
            }
        }

        let const_literal = match obj.get("const") {
            None => None,
            Some(value) => {
                let (kind, bytes) = primitive_info(value)?;
                if !primitive_matches(kind, types) {
                    return Err(
                        "schema 'const' value does not match its declared 'type'".to_string()
                    );
                }
                if bytes.len() > MAX_ENUM_LITERAL_BYTES {
                    return Err(format!(
                        "schema 'const' literal is too long ({} bytes; maximum is {MAX_ENUM_LITERAL_BYTES} bytes)",
                        bytes.len()
                    ));
                }
                Some(bytes)
            }
        };

        let enum_root = if let Some(bytes) = const_literal {
            if obj.contains_key("enum") && !enum_literals.iter().any(|lit| lit == &bytes) {
                return Err("schema 'const' value is not present in its 'enum'".to_string());
            }
            let root = self.new_enum_node();
            self.enum_insert(root, &bytes);
            Some(root)
        } else if !enum_literals.is_empty() {
            let root = self.new_enum_node();
            for literal in &enum_literals {
                self.enum_insert(root, literal);
            }
            Some(root)
        } else {
            None
        };

        // Build object key trie / required bookkeeping when object type is allowed.
        let object = if types & T_OBJECT != 0 {
            for req in &required {
                if !props.iter().any(|(name, _)| name == req) {
                    if !additional {
                        return Err(format!(
                            "schema 'required' lists property '{req}' that is not in 'properties' and additionalProperties is false"
                        ));
                    }
                    // Required additional property: it may hold any JSON value.
                    props.push((req.clone(), 0));
                }
            }
            if props.len() > 64 {
                return Err(
                    "schemas with more than 64 properties per object are not supported".to_string(),
                );
            }
            let mut required_mask = 0u64;
            for (i, (name, _)) in props.iter().enumerate() {
                if required.iter().any(|req| req == name) {
                    required_mask |= 1u64 << i;
                }
            }
            let key_root = if props.is_empty() && additional {
                None
            } else {
                let root = self.new_key_node();
                for (i, (name, child)) in props.iter().enumerate() {
                    let encoded = serde_json::to_string(name)
                        .map_err(|e| format!("cannot encode property name: {e}"))?;
                    let bytes = encoded.as_bytes();
                    if bytes.len() < 2 {
                        return Err("invalid encoded property name".to_string());
                    }
                    let content = &bytes[1..bytes.len() - 1];
                    self.key_insert(
                        root,
                        content,
                        KeyTerminal {
                            child: *child,
                            prop_bit: i as u8,
                        },
                    );
                }
                Some(root)
            };
            Some(ObjectSpec {
                key_root,
                additional,
                required_mask,
            })
        } else {
            None
        };

        let node = Node {
            types,
            enum_root,
            object,
            array_item,
        };
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        Ok(id)
    }
}

impl JsonConstraint {
    /// Constraint for JSON-object mode (one top-level object with any members).
    pub fn object_mode() -> Self {
        let mut compiler = Compiler::new();
        let schema = serde_json::json!({"type": "object"});
        let root = compiler
            .compile(&schema, 0)
            .expect("built-in object schema is valid");
        Self {
            nodes: compiler.nodes,
            enums: compiler.enums,
            keys: compiler.keys,
            root,
        }
    }

    /// Constraint for any single JSON value (no schema restrictions).
    pub fn any_value() -> Self {
        Self {
            nodes: vec![any_node()],
            enums: Vec::new(),
            keys: Vec::new(),
            root: 0,
        }
    }

    /// Compile the supported JSON Schema subset. Errors describe unsupported
    /// keywords/types with the supported list.
    pub fn from_schema(schema: &Value) -> Result<Self, String> {
        let mut compiler = Compiler::new();
        let root = compiler.compile(schema, 0)?;
        Ok(Self {
            nodes: compiler.nodes,
            enums: compiler.enums,
            keys: compiler.keys,
            root,
        })
    }

    /// Initial parser state (expecting optional leading whitespace + root value).
    pub fn initial_state(&self) -> JsonState {
        JsonState {
            stack: vec![Frame {
                state: FrameState::RootValue,
                node: self.root,
                child: 0,
                seen: 0,
            }],
            phase: Phase::Structural,
        }
    }

    /// Validate and advance `state` by a complete token piece. Returns `None`
    /// if the bytes would leave the language of valid schema-matching JSON
    /// prefixes.
    pub fn advance(&self, state: &JsonState, bytes: &[u8]) -> Option<JsonState> {
        let mut next = state.clone();
        for &b in bytes {
            if !self.step_byte(&mut next, b) {
                return None;
            }
        }
        Some(next)
    }

    /// True if the bytes consumed so far form one complete JSON value (plus
    /// optional surrounding whitespace) matching the constraint.
    pub fn is_complete(&self, state: &JsonState) -> bool {
        match state.phase {
            Phase::Structural => {
                state.stack.len() == 1 && state.stack[0].state == FrameState::RootComplete
            }
            Phase::Number(num) => {
                state.stack.len() == 1
                    && state.stack[0].state == FrameState::RootValue
                    && num.accepting()
            }
            Phase::Literal(lit) => {
                state.stack.len() == 1
                    && state.stack[0].state == FrameState::RootValue
                    && lit.pos as usize == lit.kind.bytes().len()
            }
            Phase::Enum(node) => {
                state.stack.len() == 1
                    && state.stack[0].state == FrameState::RootValue
                    && self.enums[node as usize].terminal
            }
            _ => false,
        }
    }

    /// Convenience check: does `bytes` form a complete valid output?
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        self.advance(&self.initial_state(), bytes)
            .map(|state| self.is_complete(&state))
            .unwrap_or(false)
    }

    /// Mask `logits` for a synthetic vocabulary given explicit token pieces.
    /// `pieces[i] = None` marks a special token (not usable as JSON text);
    /// `stop_ids[i] = true` marks a terminating token (allowed only once the
    /// JSON value is complete).
    ///
    /// The parser accepts optional JSON whitespace between tokens, but the
    /// generation mask rejects tokens made only of JSON whitespace while in a
    /// structural state (and after the top-level value is complete). This
    /// keeps whitespace from stalling generation (e.g. a thinking-mode prompt
    /// emitting indentation/newlines forever) while still allowing tokens that
    /// carry whitespace together with punctuation or value content. This is
    /// the tokenizer-independent core used by [`JsonTokenMasker`] and tests.
    pub fn mask_logits_with_pieces(
        &self,
        state: &JsonState,
        logits: &mut [f32],
        pieces: &[Option<&[u8]>],
        stop_ids: &[bool],
    ) -> Result<(), String> {
        let complete = self.is_complete(state);
        let mut scratch = self.initial_state();
        let mut allowed_count = 0usize;
        for id in 0..logits.len() {
            let allowed = if stop_ids.get(id).copied().unwrap_or(false) {
                complete
            } else if let Some(bytes) = pieces.get(id).copied().flatten() {
                self.allows_token(state, bytes, &mut scratch)
            } else {
                false
            };
            if allowed {
                allowed_count += 1;
            } else {
                logits[id] = f32::NEG_INFINITY;
            }
        }
        if allowed_count == 0 {
            return Err("JSON constraint allows no next token".to_string());
        }
        Ok(())
    }

    fn allows_token(&self, state: &JsonState, bytes: &[u8], scratch: &mut JsonState) -> bool {
        if bytes.is_empty() {
            return false;
        }
        // Pure structural whitespace never makes progress; disallow it so a
        // model cannot stall on indentation/newline tokens between tokens.
        if state.phase == Phase::Structural && bytes.iter().all(|&b| is_json_ws(b)) {
            return false;
        }
        scratch.stack.clear();
        scratch.stack.extend_from_slice(&state.stack);
        scratch.phase = state.phase;
        for &b in bytes {
            if !self.step_byte(scratch, b) {
                return false;
            }
        }
        true
    }

    fn enum_edge(&self, node: u32, b: u8) -> Option<u32> {
        self.enums[node as usize]
            .edges
            .iter()
            .find(|(edge, _)| *edge == b)
            .map(|(_, next)| *next)
    }

    fn key_edge(&self, node: u32, b: u8) -> Option<u32> {
        self.keys[node as usize]
            .edges
            .iter()
            .find(|(edge, _)| *edge == b)
            .map(|(_, next)| *next)
    }

    fn complete_value(&self, state: &mut JsonState) {
        let frame = state.stack.last_mut().expect("root frame always exists");
        frame.state = match frame.state {
            FrameState::RootValue => FrameState::RootComplete,
            FrameState::ObjValue => FrameState::ObjAfterValue,
            FrameState::ArrFirstOrEnd | FrameState::ArrNextItem => FrameState::ArrAfterValue,
            other => {
                debug_assert!(false, "complete_value in unexpected state {other:?}");
                other
            }
        };
    }

    fn step_byte(&self, state: &mut JsonState, b: u8) -> bool {
        match state.phase {
            Phase::Structural => self.step_structural(state, b),
            Phase::String(mut lex) => {
                if lex.escape != Escape::None {
                    if !lex.escape.step(b) {
                        return false;
                    }
                    state.phase = Phase::String(lex);
                    return true;
                }
                if b == b'"' {
                    if lex.utf8.rem != 0 {
                        return false;
                    }
                    self.complete_value(state);
                    state.phase = Phase::Structural;
                    return true;
                }
                if b == b'\\' {
                    lex.escape = Escape::Backslash;
                    state.phase = Phase::String(lex);
                    return true;
                }
                if b < 0x20 || !lex.utf8.step(b) {
                    return false;
                }
                state.phase = Phase::String(lex);
                true
            }
            Phase::Key(lex) => self.step_key(state, lex, b),
            Phase::Number(mut num) => match num.advance(b) {
                NumStep::Continue => {
                    state.phase = Phase::Number(num);
                    true
                }
                NumStep::Complete => {
                    self.complete_value(state);
                    state.phase = Phase::Structural;
                    self.step_byte(state, b)
                }
                NumStep::Invalid => false,
            },
            Phase::Literal(mut lit) => {
                let bytes = lit.kind.bytes();
                if lit.pos as usize >= bytes.len() {
                    self.complete_value(state);
                    state.phase = Phase::Structural;
                    return self.step_byte(state, b);
                }
                if b != bytes[lit.pos as usize] {
                    return false;
                }
                lit.pos += 1;
                state.phase = Phase::Literal(lit);
                true
            }
            Phase::Enum(node) => {
                if let Some(next) = self.enum_edge(node, b) {
                    state.phase = Phase::Enum(next);
                    true
                } else if self.enums[node as usize].terminal {
                    self.complete_value(state);
                    state.phase = Phase::Structural;
                    self.step_byte(state, b)
                } else {
                    false
                }
            }
        }
    }

    fn step_key(&self, state: &mut JsonState, mut lex: KeyLex, b: u8) -> bool {
        // Closing quote: only when not inside a JSON escape.
        if lex.escape == Escape::None && b == b'"' {
            let (child, required_bit) = match lex.mode {
                KeyMode::Generic => {
                    if lex.utf8.rem != 0 {
                        return false;
                    }
                    (0u32, None)
                }
                KeyMode::Restricted {
                    trie,
                    plain_ok,
                    additional,
                    seen_props,
                } => {
                    if let Some(node) = trie {
                        if let Some(term) = self.keys[node as usize].terminal {
                            if seen_props & (1u64 << term.prop_bit) != 0 {
                                // Duplicate declared property key: reject so the
                                // model cannot loop on one property.
                                return false;
                            }
                            (term.child, Some(term.prop_bit))
                        } else if additional && plain_ok && lex.utf8.rem == 0 {
                            (0u32, None)
                        } else {
                            return false;
                        }
                    } else if additional && plain_ok && lex.utf8.rem == 0 {
                        (0u32, None)
                    } else {
                        return false;
                    }
                }
            };
            let frame = state.stack.last_mut().expect("object frame");
            frame.child = child;
            if let Some(bit) = required_bit {
                frame.seen |= 1u64 << bit;
            }
            frame.state = FrameState::ObjColon;
            state.phase = Phase::Structural;
            return true;
        }

        match &mut lex.mode {
            KeyMode::Generic => {
                if lex.escape != Escape::None {
                    if !lex.escape.step(b) {
                        return false;
                    }
                } else if b == b'\\' {
                    lex.escape = Escape::Backslash;
                } else if b < 0x20 {
                    return false;
                } else if !lex.utf8.step(b) {
                    return false;
                }
            }
            KeyMode::Restricted {
                trie,
                plain_ok,
                additional,
                seen_props,
            } => {
                if let Some(node) = *trie {
                    *trie = self.key_edge(node, b);
                }
                if lex.escape == Escape::None {
                    if b == b'\\' || b < 0x20 {
                        *plain_ok = false;
                    } else if *plain_ok && !lex.utf8.step(b) {
                        *plain_ok = false;
                    }
                } else {
                    *plain_ok = false;
                }
                if lex.escape != Escape::None {
                    if !lex.escape.step(b) {
                        return false;
                    }
                } else if b == b'\\' {
                    lex.escape = Escape::Backslash;
                }
                let plain_viable = *additional && *plain_ok;
                let trie_viable = trie.is_some_and(|node| {
                    self.keys[node as usize].terminals_mask & !*seen_props != 0
                });
                if !plain_viable && !trie_viable {
                    return false;
                }
            }
        }
        state.phase = Phase::Key(lex);
        true
    }

    fn can_start_key(&self, frame: &Frame) -> bool {
        let spec = self.nodes[frame.node as usize]
            .object
            .as_ref()
            .expect("object schema exists");
        match spec.key_root {
            None => true,
            Some(root) => {
                // With additionalProperties=true arbitrary plain keys remain
                // possible; otherwise some declared property must be unseen.
                spec.additional || (self.keys[root as usize].terminals_mask & !frame.seen) != 0
            }
        }
    }

    fn begin_key(&self, state: &mut JsonState) -> bool {
        let frame = *state.stack.last().expect("object frame");
        let spec = self.nodes[frame.node as usize]
            .object
            .as_ref()
            .expect("object schema exists");
        let mode = match spec.key_root {
            None => KeyMode::Generic,
            Some(root) => {
                if !self.can_start_key(&frame) {
                    // Every declared property was already emitted and no
                    // additional keys are allowed.
                    return false;
                }
                KeyMode::Restricted {
                    trie: Some(root),
                    plain_ok: spec.additional,
                    additional: spec.additional,
                    seen_props: frame.seen,
                }
            }
        };
        state.phase = Phase::Key(KeyLex {
            mode,
            utf8: Utf8State::new(),
            escape: Escape::None,
        });
        true
    }

    fn begin_value(&self, state: &mut JsonState, b: u8) -> bool {
        let frame = *state.stack.last().expect("root frame");
        let node_id = match frame.state {
            FrameState::RootValue => frame.node,
            FrameState::ObjValue => frame.child,
            FrameState::ArrFirstOrEnd | FrameState::ArrNextItem => {
                self.nodes[frame.node as usize].array_item
            }
            _ => return false,
        };
        let node = &self.nodes[node_id as usize];
        if let Some(root) = node.enum_root {
            let Some(next) = self.enum_edge(root, b) else {
                return false;
            };
            state.phase = Phase::Enum(next);
            return true;
        }
        let types = node.types;
        if b == b'{' && types & T_OBJECT != 0 {
            state.stack.push(Frame {
                state: FrameState::ObjFirstKeyOrEnd,
                node: node_id,
                child: 0,
                seen: 0,
            });
            return true;
        }
        if b == b'[' && types & T_ARRAY != 0 {
            state.stack.push(Frame {
                state: FrameState::ArrFirstOrEnd,
                node: node_id,
                child: 0,
                seen: 0,
            });
            return true;
        }
        if b == b'"' && types & T_STRING != 0 {
            state.phase = Phase::String(StringLex::new());
            return true;
        }
        if types & (T_INTEGER | T_NUMBER) != 0 {
            let allow_frac_exp = types & T_NUMBER != 0;
            if b == b'-' {
                state.phase = Phase::Number(NumberLex {
                    phase: NumPhase::Sign,
                    allow_frac_exp,
                });
                return true;
            }
            if b.is_ascii_digit() {
                state.phase = Phase::Number(NumberLex {
                    phase: if b == b'0' {
                        NumPhase::Zero
                    } else {
                        NumPhase::Int
                    },
                    allow_frac_exp,
                });
                return true;
            }
        }
        if b == b't' && types & T_BOOL != 0 {
            state.phase = Phase::Literal(LiteralLex {
                kind: LiteralKind::True,
                pos: 0,
            });
            return self.step_byte(state, b);
        }
        if b == b'f' && types & T_BOOL != 0 {
            state.phase = Phase::Literal(LiteralLex {
                kind: LiteralKind::False,
                pos: 0,
            });
            return self.step_byte(state, b);
        }
        if b == b'n' && types & T_NULL != 0 {
            state.phase = Phase::Literal(LiteralLex {
                kind: LiteralKind::Null,
                pos: 0,
            });
            return self.step_byte(state, b);
        }
        false
    }

    fn step_structural(&self, state: &mut JsonState, b: u8) -> bool {
        if is_json_ws(b) {
            return true;
        }
        let frame = *state.stack.last().expect("root frame");
        match frame.state {
            FrameState::RootComplete => false,
            FrameState::RootValue | FrameState::ObjValue => self.begin_value(state, b),
            FrameState::ObjFirstKeyOrEnd => {
                if b == b'}' {
                    self.close_object(state)
                } else if b == b'"' {
                    self.begin_key(state)
                } else {
                    false
                }
            }
            FrameState::ObjKey => {
                if b == b'"' {
                    self.begin_key(state)
                } else {
                    false
                }
            }
            FrameState::ObjColon => {
                if b == b':' {
                    state.stack.last_mut().expect("object frame").state = FrameState::ObjValue;
                    true
                } else {
                    false
                }
            }
            FrameState::ObjAfterValue => match b {
                b',' => {
                    // A comma commits to another member; only allow it when a
                    // further key can actually be emitted (otherwise the model
                    // could get stuck in whitespace-only key state).
                    if !self.can_start_key(&frame) {
                        return false;
                    }
                    state.stack.last_mut().expect("object frame").state = FrameState::ObjKey;
                    true
                }
                b'}' => self.close_object(state),
                _ => false,
            },
            FrameState::ArrFirstOrEnd => {
                if b == b']' {
                    self.close_array(state)
                } else {
                    self.begin_value(state, b)
                }
            }
            FrameState::ArrNextItem => self.begin_value(state, b),
            FrameState::ArrAfterValue => match b {
                b',' => {
                    state.stack.last_mut().expect("array frame").state = FrameState::ArrNextItem;
                    true
                }
                b']' => self.close_array(state),
                _ => false,
            },
        }
    }

    fn close_object(&self, state: &mut JsonState) -> bool {
        let frame = *state.stack.last().expect("object frame");
        let spec = self.nodes[frame.node as usize]
            .object
            .as_ref()
            .expect("object schema exists");
        if (frame.seen & spec.required_mask) != spec.required_mask {
            return false;
        }
        state.stack.pop();
        self.complete_value(state);
        true
    }

    fn close_array(&self, state: &mut JsonState) -> bool {
        state.stack.pop();
        self.complete_value(state);
        true
    }
}

/// Incremental parser state; cheap to clone for grammar simulation/caching.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JsonState {
    stack: Vec<Frame>,
    phase: Phase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Frame {
    state: FrameState,
    node: u32,
    child: u32,
    seen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FrameState {
    RootValue,
    RootComplete,
    ObjFirstKeyOrEnd,
    ObjKey,
    ObjColon,
    ObjValue,
    ObjAfterValue,
    ArrFirstOrEnd,
    ArrNextItem,
    ArrAfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Phase {
    Structural,
    String(StringLex),
    Key(KeyLex),
    Number(NumberLex),
    Literal(LiteralLex),
    Enum(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Utf8State {
    rem: u8,
    min: u8,
    max: u8,
}

impl Utf8State {
    fn new() -> Self {
        Self {
            rem: 0,
            min: 0,
            max: 0,
        }
    }

    fn step(&mut self, b: u8) -> bool {
        if self.rem > 0 {
            if b < self.min || b > self.max {
                return false;
            }
            self.rem -= 1;
            self.min = 0x80;
            self.max = 0xBF;
            return true;
        }
        match b {
            0x00..=0x7F => true,
            0x80..=0xC1 => false,
            0xC2..=0xDF => {
                self.rem = 1;
                self.min = 0x80;
                self.max = 0xBF;
                true
            }
            0xE0 => {
                self.rem = 2;
                self.min = 0xA0;
                self.max = 0xBF;
                true
            }
            0xE1..=0xEC => {
                self.rem = 2;
                self.min = 0x80;
                self.max = 0xBF;
                true
            }
            0xED => {
                self.rem = 2;
                self.min = 0x80;
                self.max = 0x9F;
                true
            }
            0xEE..=0xEF => {
                self.rem = 2;
                self.min = 0x80;
                self.max = 0xBF;
                true
            }
            0xF0 => {
                self.rem = 3;
                self.min = 0x90;
                self.max = 0xBF;
                true
            }
            0xF1..=0xF3 => {
                self.rem = 3;
                self.min = 0x80;
                self.max = 0xBF;
                true
            }
            0xF4 => {
                self.rem = 3;
                self.min = 0x80;
                self.max = 0x8F;
                true
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Escape {
    None,
    Backslash,
    Unicode { remaining: u8, value: u16 },
    HighSlash,
    HighU,
    LowUnicode { remaining: u8, value: u16 },
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl Escape {
    fn step(&mut self, b: u8) -> bool {
        match *self {
            Escape::None => false,
            Escape::Backslash => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    *self = Escape::None;
                    true
                }
                b'u' => {
                    *self = Escape::Unicode {
                        remaining: 4,
                        value: 0,
                    };
                    true
                }
                _ => false,
            },
            Escape::Unicode { remaining, value } => {
                let Some(digit) = hex_val(b) else {
                    return false;
                };
                let value = (value << 4) | digit as u16;
                if remaining == 1 {
                    if (0xD800..=0xDBFF).contains(&value) {
                        *self = Escape::HighSlash;
                        true
                    } else if (0xDC00..=0xDFFF).contains(&value) {
                        false
                    } else {
                        *self = Escape::None;
                        true
                    }
                } else {
                    *self = Escape::Unicode {
                        remaining: remaining - 1,
                        value,
                    };
                    true
                }
            }
            Escape::HighSlash => {
                if b == b'\\' {
                    *self = Escape::HighU;
                    true
                } else {
                    false
                }
            }
            Escape::HighU => {
                if b == b'u' {
                    *self = Escape::LowUnicode {
                        remaining: 4,
                        value: 0,
                    };
                    true
                } else {
                    false
                }
            }
            Escape::LowUnicode { remaining, value } => {
                let Some(digit) = hex_val(b) else {
                    return false;
                };
                let value = (value << 4) | digit as u16;
                if remaining == 1 {
                    if !(0xDC00..=0xDFFF).contains(&value) {
                        return false;
                    }
                    *self = Escape::None;
                    true
                } else {
                    *self = Escape::LowUnicode {
                        remaining: remaining - 1,
                        value,
                    };
                    true
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StringLex {
    utf8: Utf8State,
    escape: Escape,
}

impl StringLex {
    fn new() -> Self {
        Self {
            utf8: Utf8State::new(),
            escape: Escape::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KeyLex {
    mode: KeyMode,
    utf8: Utf8State,
    escape: Escape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum KeyMode {
    Generic,
    Restricted {
        trie: Option<u32>,
        plain_ok: bool,
        additional: bool,
        seen_props: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NumberLex {
    phase: NumPhase,
    allow_frac_exp: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumPhase {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

enum NumStep {
    Continue,
    Complete,
    Invalid,
}

impl NumberLex {
    fn accepting(&self) -> bool {
        matches!(
            self.phase,
            NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::ExpDigits
        )
    }

    fn advance(&mut self, b: u8) -> NumStep {
        let digit = b.is_ascii_digit();
        match self.phase {
            NumPhase::Sign => {
                if digit {
                    self.phase = if b == b'0' {
                        NumPhase::Zero
                    } else {
                        NumPhase::Int
                    };
                    NumStep::Continue
                } else {
                    NumStep::Invalid
                }
            }
            NumPhase::Zero => {
                if digit {
                    NumStep::Invalid
                } else if b == b'.' && self.allow_frac_exp {
                    self.phase = NumPhase::Dot;
                    NumStep::Continue
                } else if (b == b'e' || b == b'E') && self.allow_frac_exp {
                    self.phase = NumPhase::Exp;
                    NumStep::Continue
                } else {
                    NumStep::Complete
                }
            }
            NumPhase::Int => {
                if digit {
                    NumStep::Continue
                } else if b == b'.' && self.allow_frac_exp {
                    self.phase = NumPhase::Dot;
                    NumStep::Continue
                } else if (b == b'e' || b == b'E') && self.allow_frac_exp {
                    self.phase = NumPhase::Exp;
                    NumStep::Continue
                } else {
                    NumStep::Complete
                }
            }
            NumPhase::Dot => {
                if digit {
                    self.phase = NumPhase::Frac;
                    NumStep::Continue
                } else {
                    NumStep::Invalid
                }
            }
            NumPhase::Frac => {
                if digit {
                    NumStep::Continue
                } else if (b == b'e' || b == b'E') && self.allow_frac_exp {
                    self.phase = NumPhase::Exp;
                    NumStep::Continue
                } else {
                    NumStep::Complete
                }
            }
            NumPhase::Exp => {
                if b == b'+' || b == b'-' {
                    self.phase = NumPhase::ExpSign;
                    NumStep::Continue
                } else if digit {
                    self.phase = NumPhase::ExpDigits;
                    NumStep::Continue
                } else {
                    NumStep::Invalid
                }
            }
            NumPhase::ExpSign => {
                if digit {
                    self.phase = NumPhase::ExpDigits;
                    NumStep::Continue
                } else {
                    NumStep::Invalid
                }
            }
            NumPhase::ExpDigits => {
                if digit {
                    NumStep::Continue
                } else {
                    NumStep::Complete
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LiteralLex {
    kind: LiteralKind,
    pos: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LiteralKind {
    True,
    False,
    Null,
}

impl LiteralKind {
    fn bytes(self) -> &'static [u8] {
        match self {
            LiteralKind::True => b"true",
            LiteralKind::False => b"false",
            LiteralKind::Null => b"null",
        }
    }
}

/// Tokenizer-backed logit masker with per-grammar-state allowed-token cache.
///
/// The grammar state is finite in structure (string/number/literal/enum
/// prefixes are compact scalar states), so repeated states hit the cache and
/// avoid rescanning all vocabulary tokens.
pub struct JsonTokenMasker<'a> {
    constraint: &'a JsonConstraint,
    tokenizer: &'a Tokenizer,
    stop: Vec<bool>,
    cache: HashMap<(JsonState, bool, usize), Vec<u64>>,
    scratch: JsonState,
}

impl<'a> JsonTokenMasker<'a> {
    pub fn new(
        constraint: &'a JsonConstraint,
        tokenizer: &'a Tokenizer,
        stop_ids: &[u32],
        vocab_len: usize,
    ) -> Self {
        let mut stop = vec![false; vocab_len];
        for &id in stop_ids {
            if (id as usize) < stop.len() {
                stop[id as usize] = true;
            }
        }
        Self {
            constraint,
            tokenizer,
            stop,
            cache: HashMap::new(),
            scratch: constraint.initial_state(),
        }
    }

    /// Advance `state` by token bytes, returning false if the token is not a
    /// valid continuation (should not happen after a successful mask).
    pub fn advance(&mut self, state: &mut JsonState, bytes: &[u8]) -> bool {
        self.scratch.stack.clear();
        self.scratch.stack.extend_from_slice(&state.stack);
        self.scratch.phase = state.phase;
        for &b in bytes {
            if !self.constraint.step_byte(&mut self.scratch, b) {
                return false;
            }
        }
        std::mem::swap(&mut self.scratch, state);
        true
    }

    /// Rule out the end of the generation.
    pub fn mask_stops(&self, logits: &mut [f32]) {
        for (logit, &stop) in logits.iter_mut().zip(&self.stop) {
            if stop {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Apply the grammar mask to `logits` in place, setting disallowed token
    /// logits to `-inf`. `first_non_special` must match the tokenizer's
    /// streaming decoder state for the next emitted token.
    pub fn mask_logits(
        &mut self,
        state: &JsonState,
        first_non_special: bool,
        logits: &mut [f32],
    ) -> Result<(), String> {
        let key = (state.clone(), first_non_special, logits.len());
        if !self.cache.contains_key(&key) {
            let bits = self.compute_bitset(state, first_non_special, logits.len())?;
            if self.cache.len() >= 2048 {
                self.cache.clear();
            }
            self.cache.insert(key.clone(), bits);
        }
        let bits = &self.cache[&key];
        let mut allowed_count = 0usize;
        for (id, logit) in logits.iter_mut().enumerate() {
            let allowed = (bits[id >> 6] >> (id & 63)) & 1 != 0;
            if allowed {
                allowed_count += 1;
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        if allowed_count == 0 {
            return Err("JSON constraint allows no next token".to_string());
        }
        Ok(())
    }

    fn compute_bitset(
        &mut self,
        state: &JsonState,
        first_non_special: bool,
        n: usize,
    ) -> Result<Vec<u64>, String> {
        let tok = self.tokenizer;
        let constraint = self.constraint;
        let stop = &self.stop;
        let scratch = &mut self.scratch;
        let complete = constraint.is_complete(state);
        let mut bits = vec![0u64; n.div_ceil(64)];
        let mut count = 0usize;
        let vocab_size = tok.vocab_size();
        for id in 0..n {
            let allowed = if stop.get(id).copied().unwrap_or(false) {
                complete
            } else if id >= vocab_size || tok.is_special(id as u32) {
                false
            } else {
                let bytes = tok.token_bytes(id as u32, first_non_special);
                constraint.allows_token(state, bytes, scratch)
            };
            if allowed {
                bits[id >> 6] |= 1u64 << (id & 63);
                count += 1;
            }
        }
        if count == 0 {
            return Err(format!(
                "JSON constraint allows no next token (complete={complete})"
            ));
        }
        Ok(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn compile(schema: Value) -> JsonConstraint {
        JsonConstraint::from_schema(&schema).unwrap()
    }

    fn accepts(c: &JsonConstraint, text: &str) -> bool {
        c.accepts_bytes(text.as_bytes())
    }

    fn prefix_state(c: &JsonConstraint, text: &str) -> JsonState {
        c.advance(&c.initial_state(), text.as_bytes())
            .unwrap_or_else(|| panic!("rejected prefix {text:?}"))
    }

    #[test]
    fn object_mode_requires_one_json_object() {
        let c = JsonConstraint::object_mode();
        assert!(accepts(&c, "{}"));
        assert!(accepts(
            &c,
            "  {\"a\":1,\"b\":[true,null,\"x\"],\"c\":{\"d\":-1.5e2}}"
        ));
        assert!(accepts(&c, "{\"k\":\"v\"}\n\t "));
        assert!(!accepts(&c, ""));
        assert!(!accepts(&c, "[]"));
        assert!(!accepts(&c, "\"str\""));
        assert!(!accepts(&c, "123"));
        assert!(!accepts(&c, "true"));
        assert!(!accepts(&c, "{} {}"));
        assert!(!accepts(&c, "{}{}"));
        assert!(!accepts(&c, "{\"a\":1"));
        assert!(!accepts(&c, "{\"a\":1,}"));
        assert!(!accepts(&c, "{\"a\":1}x"));
        // Leading whitespace is a valid prefix before the value starts.
        assert!(c.advance(&c.initial_state(), b"  \n").is_some());
    }

    #[test]
    fn schema_subset_objects_arrays_and_primitives() {
        let c = compile(json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "population_millions": {"type": "number"},
                "capital": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "nested": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                    "additionalProperties": false
                }
            },
            "required": ["city", "population_millions", "capital"],
            "additionalProperties": false
        }));
        let good = r#"{"city":"Paris","population_millions":2.16,"capital":true,"tags":["a","b"],"nested":{"id":1}}"#;
        assert!(accepts(&c, &good));
        assert!(accepts(
            &c,
            r#"{"capital":false,"city":"x","population_millions":1}"#
        ));
        assert!(accepts(
            &c,
            r#"{"city":"x","population_millions":-1.5e+2,"capital":true,"tags":[]}"#
        ));
        // Missing required property.
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2}"#
        ));
        // Wrong value type.
        assert!(!accepts(
            &c,
            r#"{"city":1,"population_millions":2.2,"capital":true}"#
        ));
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":"2.2","capital":true}"#
        ));
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2,"capital":true,"tags":[1]}"#
        ));
        // Additional property rejected when additionalProperties=false.
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2,"capital":true,"extra":1}"#
        ));
        // Nested required property.
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2,"capital":true,"nested":{}}"#
        ));
        // Trailing commas / invalid punctuation / extra trailing tokens.
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2,"capital":true,}"#
        ));
        assert!(!accepts(
            &c,
            r#"{"city":"Paris","population_millions":2.2,"capital":true} {}"#
        ));
    }

    #[test]
    fn additional_properties_default_true_and_required_extra() {
        let c = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a", "b"]
        }));
        assert!(accepts(&c, r#"{"a":"x","b":[1,2,{"z":null}]}"#));
        assert!(accepts(&c, r#"{"b":1,"a":"x","extra":true}"#));
        assert!(!accepts(&c, r#"{"a":"x","extra":true}"#));
        // Required key not listed in properties is allowed when
        // additionalProperties is true, but rejected when it is false.
        let err = JsonConstraint::from_schema(&json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["missing"],
            "additionalProperties": false
        }))
        .unwrap_err();
        assert!(err.contains("required"));
        assert!(err.contains("additionalProperties"));
    }

    #[test]
    fn types_numbers_enum_const_and_unions() {
        let s_or_null = compile(json!({"type": ["string", "null"]}));
        assert!(accepts(&s_or_null, "\"hi\""));
        assert!(accepts(&s_or_null, "null"));
        assert!(accepts(&s_or_null, "  \"caf\u{e9}\" \n"));
        assert!(!accepts(&s_or_null, "true"));
        assert!(!accepts(&s_or_null, "1"));
        assert!(!accepts(&s_or_null, "\"unterminated"));
        assert!(!accepts(&s_or_null, "\"bad\\q\""));

        let integer = compile(json!({"type": "integer"}));
        for good in ["0", "-1", "123456", " -42 ", "1 "] {
            assert!(accepts(&integer, good), "{good}");
        }
        for bad in ["1.0", "1e3", "01", "+1", "-", ".5", "1.", "1x"] {
            assert!(!accepts(&integer, bad), "{bad}");
        }

        let number = compile(json!({"type": "number"}));
        for good in ["1", "-1.25", "1e3", "1E-3", "1.5e+2", "0.0"] {
            assert!(accepts(&number, good), "{good}");
        }
        for bad in [".5", "1.", "1e", "1e+", "+1", "01", "NaN", "Infinity"] {
            assert!(!accepts(&number, bad), "{bad}");
        }

        let en = compile(json!({"enum": ["red", "green", 1, true, null]}));
        for good in ["\"red\"", "\"green\"", "1", "true", "null"] {
            assert!(accepts(&en, good), "{good}");
        }
        for bad in ["\"blue\"", "2", "false", "\"re\"", "10", "tru"] {
            assert!(!accepts(&en, bad), "{bad}");
        }

        let c = compile(json!({"const": "ok"}));
        assert!(accepts(&c, "\"ok\""));
        assert!(!accepts(&c, "\"no\""));
        let c_num = compile(json!({"const": 42}));
        assert!(accepts(&c_num, "42"));
        assert!(!accepts(&c_num, "43"));

        let union = compile(json!({"type": ["integer", "string", "null"]}));
        assert!(accepts(&union, "12"));
        assert!(accepts(&union, "\"x\""));
        assert!(accepts(&union, "null"));
        assert!(!accepts(&union, "true"));
        assert!(!accepts(&union, "1.5"));

        // Prefix of an enum literal is valid but incomplete.
        let st = prefix_state(&en, "\"gr");
        assert!(!en.is_complete(&st));
        assert!(!en.accepts_bytes(b"\"gr\""));

        // Empty schema = any JSON value.
        let any = compile(json!({}));
        assert!(accepts(&any, "{\"a\":[1,true,null]}"));
        assert!(accepts(&any, "\"x\""));
        assert!(accepts(&any, "-1.2e3"));
        assert!(!accepts(&any, "{"));
    }

    #[test]
    fn rejects_unsupported_schemas_and_invalid_values() {
        for (schema, needle) in [
            (json!({"type":"string","pattern":"^a"}), "pattern"),
            (json!({"$ref":"#/definitions/x"}), "$ref"),
            (json!({"anyOf":[{"type":"string"}]}), "anyOf"),
            (json!({"type":"bogus"}), "unsupported schema type"),
            (json!({"type":[]}), "must not be empty"),
            (json!({"enum":[]}), "must not be empty"),
            (json!({"enum":[{"a":1}]}), "primitives"),
            (json!({"const":[1,2]}), "primitives"),
            (
                json!({"properties":{"x":{"type":"string"}},"required":["y"],"additionalProperties":false}),
                "required",
            ),
            (json!({"additionalProperties":{"type":"string"}}), "boolean"),
            (json!({"items":[{"type":"string"}]}), "items"),
            (json!({"type":"string","minimum":1}), "minimum"),
            (json!({"enum":["a"],"const":"b"}), "enum"),
            (json!({"type":"integer","const":"x"}), "const"),
            (json!([]), "schema must be a JSON object"),
        ] {
            let err = JsonConstraint::from_schema(&schema).unwrap_err();
            assert!(err.contains(needle), "schema {schema}: error {err}");
        }
        // Annotation keywords are accepted and ignored.
        let c = compile(
            json!({"$schema":"https://json-schema.org/draft/2020-12/schema","title":"x","description":"d","type":"boolean"}),
        );
        assert!(accepts(&c, "true"));
        assert!(accepts(&c, "false"));
        assert!(!accepts(&c, "null"));

        // Excessive nesting is rejected.
        let mut nested = json!({"type":"string"});
        for _ in 0..34 {
            nested = json!({"type":"array","items":nested});
        }
        assert!(JsonConstraint::from_schema(&nested).is_err());
    }

    #[test]
    fn strings_escape_sequences_utf8_and_property_keys() {
        let str_c = compile(json!({"type": "string"}));
        assert!(accepts(&str_c, r#""plain""#));
        assert!(accepts(
            &str_c,
            r#""quote: \" slash: \\ n:\n tab:\t u:\u00e9""#
        ));
        assert!(accepts(&str_c, "\"raw caf\u{e9} \u{1F600}\""));
        assert!(accepts(&str_c, r#""surrogate pair \uD83D\uDE00""#));
        assert!(!accepts(&str_c, r#""lone high \uD83D""#));
        assert!(!accepts(&str_c, r#""lone low \uDE00""#));
        assert!(!accepts(&str_c, "\"raw\nnewline\""));
        assert!(!accepts(&str_c, "\"raw\u{1}control\""));

        // Split multi-byte UTF-8 across token/advance boundaries.
        let mut st = prefix_state(&str_c, "\"");
        st = str_c.advance(&st, &[0xC3]).unwrap();
        assert!(!str_c.is_complete(&st));
        st = str_c.advance(&st, &[0xA9]).unwrap();
        st = str_c.advance(&st, b"\"").unwrap();
        assert!(str_c.is_complete(&st));

        // Invalid UTF-8 and incomplete trailing UTF-8 before closing quote.
        assert!(str_c
            .advance(&prefix_state(&str_c, "\""), &[0xFF])
            .is_none());
        assert!(str_c
            .advance(&prefix_state(&str_c, "\""), &[0xC3, b'"'])
            .is_none());

        // Escapes/unicode in property names match canonical JSON encoding.
        let key_c = compile(json!({
            "type": "object",
            "properties": {
                "a\"b": {"type": "integer"},
                "plain": {"type": "string"}
            },
            "required": ["a\"b"],
            "additionalProperties": false
        }));
        assert!(accepts(&key_c, r#"{"a\"b":1}"#));
        assert!(accepts(&key_c, r#"{"a\"b":1,"plain":"x"}"#));
        assert!(!accepts(&key_c, r#"{"plain":"x"}"#));
        assert!(!accepts(&key_c, r#"{"a\"b":1,"other":2}"#));
        // Escaped form of a declared key name is rejected for extra keys.
        let extra_c = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "additionalProperties": true
        }));
        assert!(accepts(&extra_c, r#"{"a":1,"b":2}"#));
        assert!(!accepts(&extra_c, r#"{"a":1,"\u0062":2}"#));
    }

    #[test]
    fn token_mask_and_greedy_generation_with_synthetic_vocab() {
        let c = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        }));
        // Token ids: 0 `{`, 1 `"`, 2 `a`, 3 `:`, 4 `1`, 5 `2`, 6 `}`, 7 ` `, 8 `x`, 9 stop.
        let pieces: Vec<Option<&[u8]>> = vec![
            Some(b"{"),
            Some(b"\""),
            Some(b"a"),
            Some(b":"),
            Some(b"1"),
            Some(b"2"),
            Some(b"}"),
            Some(b" "),
            Some(b"x"),
            None,
        ];
        let mut stop = vec![false; pieces.len()];
        stop[9] = true;

        let mut state = c.initial_state();
        let mut logits = vec![0.5f32; pieces.len()];
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        // `{` is allowed; standalone structural whitespace is disallowed in
        // generated output; stop, `}`, quotes/keys/digits are blocked.
        assert!(logits[0].is_finite());
        assert!(logits[7] == f32::NEG_INFINITY);
        assert!(logits[9] == f32::NEG_INFINITY);
        assert!(logits[6] == f32::NEG_INFINITY);
        assert!(logits[1] == f32::NEG_INFINITY);

        state = c.advance(&state, b"{").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[1].is_finite()); // key quote
        assert!(logits[7] == f32::NEG_INFINITY); // standalone whitespace
        assert!(logits[6] == f32::NEG_INFINITY); // required a missing
        assert!(logits[9] == f32::NEG_INFINITY); // stop disallowed

        state = c.advance(&state, b"\"").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[2].is_finite()); // "a"
        assert!(logits[1] == f32::NEG_INFINITY); // closing empty key
        assert!(logits[0] == f32::NEG_INFINITY);

        state = c.advance(&state, b"a").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[1].is_finite()); // closing quote

        state = c.advance(&state, b"\"").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[3].is_finite()); // colon

        state = c.advance(&state, b":").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[4].is_finite()); // digit 1
        assert!(logits[5].is_finite()); // digit 2
        assert!(logits[7] == f32::NEG_INFINITY); // structural ws before value
        assert!(logits[6] == f32::NEG_INFINITY);

        state = c.advance(&state, b"1").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[5].is_finite()); // can extend number "12"
        assert!(logits[6].is_finite()); // close object
        assert!(logits[7].is_finite()); // space terminates the number
        assert!(logits[9] == f32::NEG_INFINITY); // incomplete object

        state = c.advance(&state, b"}").unwrap();
        assert!(c.is_complete(&state));
        logits.fill(0.5);
        c.mask_logits_with_pieces(&state, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[9].is_finite()); // stop allowed at complete value
        assert!(logits[7] == f32::NEG_INFINITY); // no trailing ws loop
        assert!(logits[6] == f32::NEG_INFINITY);
        assert!(logits[4] == f32::NEG_INFINITY);

        // Simulated greedy generation: logits favor token 0/1/... sequence;
        // mask forces only valid JSON tokens.
        let preferred = [0usize, 1, 2, 1, 3, 4, 6, 9];
        let mut st = c.initial_state();
        let mut out = String::new();
        for &want in &preferred {
            let mut logits = vec![0.0f32; pieces.len()];
            logits[want] = 10.0;
            // A disallowed high-logit distractor must not be selected.
            logits[8] = 20.0;
            c.mask_logits_with_pieces(&st, &mut logits, &pieces, &stop)
                .unwrap();
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(next, want);
            if stop[next] {
                break;
            }
            let bytes = pieces[next].unwrap();
            out.push_str(std::str::from_utf8(bytes).unwrap());
            st = c.advance(&st, bytes).unwrap();
        }
        assert_eq!(out, "{\"a\":1}");
        assert!(c.is_complete(&st));
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed, json!({"a": 1}));
    }

    #[test]
    fn comma_rejected_when_no_object_key_remains() {
        let c = compile(json!({
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "boolean"}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }));
        assert!(accepts(&c, r#"{"a":1,"b":true}"#));
        assert!(accepts(&c, r#"{"a":1,"b":false}"#));
        // No duplicate keys, extra keys, or trailing comma after the last one.
        assert!(!accepts(&c, r#"{"a":1,"b":true,}"#));
        assert!(!accepts(&c, r#"{"a":1,"b":true,"a":2}"#));
        assert!(!accepts(&c, r#"{"a":1,"b":true,"b":false}"#));
        assert!(!accepts(&c, r#"{"a":1,"b":true,"c":2}"#));
        // After the second property the comma itself is rejected...
        let st = prefix_state(&c, r#"{"a":1,"b":true"#);
        assert!(c.advance(&st, b",").is_none());
        // ...while before it, a comma can still start the remaining key.
        let st_one = prefix_state(&c, r#"{"a":1"#);
        assert!(c.advance(&st_one, b",").is_some());
        let closed = c.advance(&st, b"}").unwrap();
        assert!(c.is_complete(&closed));

        // With additionalProperties=true a comma remains possible after all
        // declared keys because arbitrary extra keys are allowed.
        let extra = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": true
        }));
        assert!(accepts(&extra, r#"{"a":1,"b":2}"#));
        assert!(accepts(&extra, r#"{"a":1,"b":2,"c":3}"#));

        // Token mask at ObjAfterValue once every declared key was seen:
        // comma, key quote and stop are blocked; `}` and whitespace allowed.
        let pieces: Vec<Option<&[u8]>> = vec![
            Some(b","),
            Some(b"}"),
            Some(b" "),
            Some(b"\""),
            Some(b"a"),
            Some(b"1"),
            None,
        ];
        let mut stop = vec![false; pieces.len()];
        stop[6] = true;
        let mut logits = vec![0.5f32; pieces.len()];
        c.mask_logits_with_pieces(&st, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[0] == f32::NEG_INFINITY);
        assert!(logits[1].is_finite());
        assert!(logits[2].is_finite()); // space completes the literal
        assert!(logits[3] == f32::NEG_INFINITY);
        assert!(logits[4] == f32::NEG_INFINITY);
        assert!(logits[6] == f32::NEG_INFINITY);

        // After a literal-terminating space we are in a structural state:
        // further whitespace-only tokens are blocked; `}` completes.
        let spaced = c.advance(&st, b" ").unwrap();
        logits.fill(0.5);
        c.mask_logits_with_pieces(&spaced, &mut logits, &pieces, &stop)
            .unwrap();
        assert!(logits[0] == f32::NEG_INFINITY);
        assert!(logits[1].is_finite());
        assert!(logits[2] == f32::NEG_INFINITY);
        assert!(logits[3] == f32::NEG_INFINITY);
        assert!(logits[6] == f32::NEG_INFINITY);
        let closed = c.advance(&spaced, b"}").unwrap();
        assert!(c.is_complete(&closed));
    }

    #[test]
    fn whitespace_padded_outputs_still_validate() {
        let c = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        }));
        assert!(accepts(&c, "  { \"a\" : 1 } \n\t"));
        assert!(accepts(&c, "{\n  \"a\": 1\n}"));
    }

    #[test]
    fn rejects_oversized_property_names_required_and_enum_literals() {
        // 30-100 KB property names must be rejected cheaply with a clear error (and the
        // key-trie / terminal-mask update is iterative, so nothing recurses per byte).
        for len in [MAX_PROPERTY_NAME_BYTES + 1, 4096, 100_000] {
            let name = "a".repeat(len);
            let mut props = serde_json::Map::new();
            props.insert(name, json!({"type": "string"}));
            let schema = json!({
                "type": "object",
                "properties": props,
                "additionalProperties": false
            });
            let err = JsonConstraint::from_schema(&schema).unwrap_err();
            assert!(err.contains("property name is too long"), "{len}: {err}");
            assert!(
                err.contains(&MAX_PROPERTY_NAME_BYTES.to_string()),
                "{len}: {err}"
            );
        }
        // A 256-byte name is accepted; deeper/shared prefixes exercise the incremental
        // terminal masks maintained by key_insert.
        let ok_name = "k".repeat(MAX_PROPERTY_NAME_BYTES);
        let mut ok_props = serde_json::Map::new();
        ok_props.insert(ok_name.clone(), json!({"type": "integer"}));
        let schema = json!({
            "type": "object",
            "properties": ok_props,
            "required": [ok_name.clone()],
            "additionalProperties": false
        });
        let c = compile(schema);
        assert!(accepts(&c, &format!("{{\"{ok_name}\":7}}")));
        let prefix = "p".repeat(200);
        let mut props = serde_json::Map::new();
        for suffix in ["", "a", "ab", "abc", "b", "bc", "c"] {
            props.insert(format!("{prefix}{suffix}"), json!({"type": "integer"}));
        }
        let shared = compile(json!({
            "type": "object",
            "properties": props,
            "required": [format!("{prefix}abc")],
            "additionalProperties": false
        }));
        assert!(accepts(&shared, &format!("{{\"{prefix}abc\":1}}")));
        assert!(!accepts(&shared, &format!("{{\"{prefix}ab\":1}}"))); // missing required
        assert!(!accepts(&shared, &format!("{{\"{prefix}abcd\":1}}"))); // undeclared key

        // Long required names are rejected even when not listed in properties.
        let long_req = "r".repeat(MAX_PROPERTY_NAME_BYTES + 1);
        let err = JsonConstraint::from_schema(&json!({
            "type": "object",
            "required": [long_req]
        }))
        .unwrap_err();
        assert!(err.contains("'required' name is too long"), "{err}");

        // More than 64 unique required names fail early with the existing message;
        // duplicate entries within the limit are still accepted.
        let many_req: Vec<String> = (0..65).map(|i| format!("r{i}")).collect();
        let err = JsonConstraint::from_schema(&json!({
            "type": "object",
            "required": many_req
        }))
        .unwrap_err();
        assert!(err.contains("more than 64 required properties"), "{err}");
        let ok_required = compile(json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a", "a", "a"],
            "additionalProperties": true
        }));
        assert!(accepts(&ok_required, r#"{"a":1}"#));

        // Excessive property counts fail before trie construction.
        let mut many_props = serde_json::Map::new();
        for i in 0..65 {
            many_props.insert(format!("p{i}"), json!({"type": "integer"}));
        }
        let err = JsonConstraint::from_schema(&json!({
            "type": "object",
            "properties": many_props
        }))
        .unwrap_err();
        assert!(err.contains("more than 64 properties"), "{err}");

        // Oversized enum/const literals and oversized total enum bytes are rejected.
        let long_lit = "e".repeat(MAX_ENUM_LITERAL_BYTES + 1);
        let err = JsonConstraint::from_schema(&json!({
            "type": "string",
            "enum": [long_lit]
        }))
        .unwrap_err();
        assert!(err.contains("'enum' literal is too long"), "{err}");
        let long_lit = "e".repeat(MAX_ENUM_LITERAL_BYTES + 1);
        let err = JsonConstraint::from_schema(&json!({
            "type": "string",
            "const": long_lit
        }))
        .unwrap_err();
        assert!(err.contains("'const' literal is too long"), "{err}");
        let many_lits: Vec<String> = (0..17).map(|i| format!("{i:0>4000}")).collect();
        let err = JsonConstraint::from_schema(&json!({
            "type": "string",
            "enum": many_lits
        }))
        .unwrap_err();
        assert!(err.contains("'enum' literals exceed"), "{err}");
        // Normal enums/consts still work.
        let c = compile(json!({"type": "string", "enum": ["red", "green", "blue"]}));
        assert!(accepts(&c, "\"green\""));
        assert!(!accepts(&c, "\"yellow\""));
    }
}
