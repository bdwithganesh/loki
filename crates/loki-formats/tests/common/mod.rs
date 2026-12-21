//! Shared synthetic fixture builders for `loki-formats` integration tests.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

static COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("loki-formats-{}-{}-{}", std::process::id(), tag, n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// One logical tensor to serialize into a synthetic SafeTensors file.
#[derive(Clone)]
pub struct StTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

impl StTensor {
    pub fn new(name: impl Into<String>, dtype: &str, shape: &[u64], data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            data,
        }
    }

    pub fn f32(name: impl Into<String>, shape: &[u64], values: &[f32]) -> Self {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new(name, "F32", shape, data)
    }

    pub fn bf16(name: impl Into<String>, shape: &[u64], values: &[f32]) -> Self {
        let data = values
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        Self::new(name, "BF16", shape, data)
    }

    pub fn f16(name: impl Into<String>, shape: &[u64], values: &[f32]) -> Self {
        let data = values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        Self::new(name, "F16", shape, data)
    }
}

/// Wrap a JSON header with its 8-byte little-endian length prefix and payload.
pub fn wrap_header(header: &Value, data: &[u8]) -> Vec<u8> {
    let json = serde_json::to_string(header).unwrap();
    let mut out = Vec::with_capacity(8 + json.len() + data.len());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Serialize tensors in list order (data offsets tile the data section).
pub fn build_safetensors_with_metadata(
    tensors: &[StTensor],
    metadata: Option<&[(&str, &str)]>,
) -> Vec<u8> {
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    if let Some(md) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in md {
            m.insert((*k).to_string(), Value::String((*v).to_string()));
        }
        header.insert("__metadata__".to_string(), Value::Object(m));
    }
    for t in tensors {
        let begin = data.len() as u64;
        data.extend_from_slice(&t.data);
        let end = data.len() as u64;
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [begin, end],
            }),
        );
    }
    wrap_header(&Value::Object(header), &data)
}

pub fn build_safetensors(tensors: &[StTensor]) -> Vec<u8> {
    build_safetensors_with_metadata(tensors, Some(&[("format", "pt")]))
}

pub fn write_safetensors(path: &Path, tensors: &[StTensor]) {
    fs::write(path, build_safetensors(tensors)).unwrap();
}

// ---------------------------------------------------------------------------
// Tokenizer fixtures
// ---------------------------------------------------------------------------

/// The 256 GPT-2 byte-level unicode token strings (id == byte value).
pub fn gpt2_byte_tokens() -> Vec<String> {
    let table = loki_tokenizer::gpt2_byte_to_unicode();
    table.iter().map(|c| c.to_string()).collect()
}

/// Build a `tokenizer.json` byte-level BPE tokenizer with optional merges
/// (merge results get ids 256..) and special added tokens (ids after merges).
/// Returns `(bytes, added_token_ids)`.
pub fn tiny_bpe_tokenizer_json(
    merges: &[(&str, &str)],
    added: &[(&str, bool)],
    pre_tokenizer: Value,
) -> (Vec<u8>, Vec<u32>) {
    let base = gpt2_byte_tokens();
    let mut vocab = serde_json::Map::new();
    for (i, tok) in base.iter().enumerate() {
        vocab.insert(tok.clone(), json!(i));
    }
    let mut merge_strings = Vec::new();
    let mut next_id = base.len() as u32;
    for (a, b) in merges {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged, json!(next_id));
            next_id += 1;
        }
        merge_strings.push(json!(format!("{a} {b}")));
    }
    let mut added_tokens = Vec::new();
    let mut added_ids = Vec::new();
    for (content, special) in added {
        let id = next_id;
        next_id += 1;
        vocab.insert((*content).to_string(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": special,
        }));
        added_ids.push(id);
    }
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": Value::Object(vocab),
            "merges": merge_strings,
        },
    });
    (serde_json::to_vec(&doc).unwrap(), added_ids)
}

pub fn byte_level_pre_tokenizer() -> Value {
    json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true})
}

pub fn qwen2_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

pub fn llama3_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

pub fn qwen4_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]++|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

pub fn classic_gpt2_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

// --- SentencePiece protobuf encoding ---

pub fn proto_varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
    out
}

pub fn proto_field_varint(field: u64, v: u64) -> Vec<u8> {
    let mut out = proto_varint((field << 3) | 0);
    out.extend_from_slice(&proto_varint(v));
    out
}

pub fn proto_field_fixed32(field: u64, v: f32) -> Vec<u8> {
    let mut out = proto_varint((field << 3) | 5);
    out.extend_from_slice(&v.to_bits().to_le_bytes());
    out
}

pub fn proto_field_len(field: u64, data: &[u8]) -> Vec<u8> {
    let mut out = proto_varint((field << 3) | 2);
    out.extend_from_slice(&proto_varint(data.len() as u64));
    out.extend_from_slice(data);
    out
}

/// pieces: `(piece, score, sentencepiece type)` where type is the raw
/// SentencePiece enum (1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED,
/// 5 BYTE, 6 UNUSED).
pub fn build_tokenizer_model(
    pieces: &[(&str, f32, u32)],
    model_type: u32,
    add_dummy_prefix: bool,
) -> Vec<u8> {
    let mut model = Vec::new();
    for (piece, score, ty) in pieces {
        let mut msg = Vec::new();
        msg.extend_from_slice(&proto_field_len(1, piece.as_bytes()));
        msg.extend_from_slice(&proto_field_fixed32(2, *score));
        msg.extend_from_slice(&proto_field_varint(3, *ty as u64));
        model.extend_from_slice(&proto_field_len(1, &msg));
    }
    let trainer = proto_field_varint(3, model_type as u64);
    model.extend_from_slice(&proto_field_len(2, &trainer));
    let mut norm = proto_field_varint(3, u64::from(add_dummy_prefix));
    norm.extend_from_slice(&proto_field_varint(4, 1));
    norm.extend_from_slice(&proto_field_varint(5, 1));
    model.extend_from_slice(&proto_field_len(3, &norm));
    model
}

// ---------------------------------------------------------------------------
// Config + synthetic HF checkpoint helpers
// ---------------------------------------------------------------------------

/// Minimal supported HF config JSON for a tiny model.
pub fn tiny_config(model_type: &str, arch_class: &str) -> Value {
    json!({
        "model_type": model_type,
        "architectures": [arch_class],
        "_name_or_path": "tiny-test",
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 259,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "bos_token_id": 256,
        "eos_token_id": 257,
        "pad_token_id": null,
    })
}

pub fn tiny_tokenizer_json() -> (Vec<u8>, Vec<u32>) {
    tiny_bpe_tokenizer_json(
        &[],
        &[("</s>", true), ("<|im_start|>", true), ("<|im_end|>", true)],
        byte_level_pre_tokenizer(),
    )
}

/// Build a tiny dense `qwen2` HF directory with F32 weights and a GPT-2 BPE
/// tokenizer. Returns the directory path.
pub fn write_tiny_dense_hf_dir(tag: &str, dtype: &str) -> PathBuf {
    let dir = temp_dir(tag);
    let mut cfg = tiny_config("qwen2", "Qwen2ForCausalLM");
    cfg["eos_token_id"] = json!(256);
    cfg["bos_token_id"] = Value::Null;
    write_file(
        &dir,
        "config.json",
        serde_json::to_string_pretty(&cfg).unwrap().as_bytes(),
    );

    let (tok, added) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    let tok_cfg = json!({
        "eos_token": "</s>",
        "bos_token": null,
        "pad_token": null,
        "unk_token": null,
        "add_bos_token": false,
        "add_eos_token": false,
        "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    });
    write_file(
        &dir,
        "tokenizer_config.json",
        serde_json::to_string(&tok_cfg).unwrap().as_bytes(),
    );
    let _ = added;

    let e = 16usize;
    let vocab = 259usize;
    let q_dim = 16usize;
    let kv_dim = 8usize;
    let ff = 32usize;
    let mut tensors: Vec<StTensor> = Vec::new();
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = (0..n)
            .map(|i| {
                let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                v * 0.01
            })
            .collect();
        seed += 1;
        out
    };
    let add = |tensors: &mut Vec<StTensor>, name: &str, shape: &[u64], values: &[f32]| {
        let t = match dtype {
            "F32" => StTensor::f32(name, shape, values),
            "BF16" => StTensor::bf16(name, shape, values),
            "F16" => StTensor::f16(name, shape, values),
            other => panic!("unsupported test dtype {other}"),
        };
        tensors.push(t);
    };
    add(
        &mut tensors,
        "model.embed_tokens.weight",
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    add(
        &mut tensors,
        "model.norm.weight",
        &[e as u64],
        &vec![1.0; e],
    );
    add(
        &mut tensors,
        "lm_head.weight",
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        add(
            &mut tensors,
            &p("input_layernorm.weight"),
            &[e as u64],
            &vec![1.0; e],
        );
        add(
            &mut tensors,
            &p("post_attention_layernorm.weight"),
            &[e as u64],
            &vec![1.0; e],
        );
        add(
            &mut tensors,
            &p("self_attn.q_proj.weight"),
            &[q_dim as u64, e as u64],
            &vals(q_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.k_proj.weight"),
            &[kv_dim as u64, e as u64],
            &vals(kv_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.v_proj.weight"),
            &[kv_dim as u64, e as u64],
            &vals(kv_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.o_proj.weight"),
            &[e as u64, q_dim as u64],
            &vals(e * q_dim),
        );
        add(
            &mut tensors,
            &p("self_attn.q_proj.bias"),
            &[q_dim as u64],
            &vals(q_dim),
        );
        add(
            &mut tensors,
            &p("self_attn.k_proj.bias"),
            &[kv_dim as u64],
            &vals(kv_dim),
        );
        add(
            &mut tensors,
            &p("self_attn.v_proj.bias"),
            &[kv_dim as u64],
            &vals(kv_dim),
        );
        add(
            &mut tensors,
            &p("mlp.gate_proj.weight"),
            &[ff as u64, e as u64],
            &vals(ff * e),
        );
        add(
            &mut tensors,
            &p("mlp.up_proj.weight"),
            &[ff as u64, e as u64],
            &vals(ff * e),
        );
        add(
            &mut tensors,
            &p("mlp.down_proj.weight"),
            &[e as u64, ff as u64],
            &vals(e * ff),
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    dir
}

/// Build a tiny `qwen3moe` HF directory whose per-expert tensors are laid out
/// interleaved (gate/up/down per expert), forcing materialization. Returns
/// `(dir, expected_materialize_bytes)`.
pub fn write_tiny_qwen3moe_interleaved(tag: &str) -> (PathBuf, u64) {
    let dir = temp_dir(tag);
    let mut cfg = tiny_config("qwen3_moe", "Qwen3MoeForCausalLM");
    cfg["vocab_size"] = json!(259);
    cfg["num_experts"] = json!(4);
    cfg["num_experts_per_tok"] = json!(2);
    cfg["moe_intermediate_size"] = json!(8);
    cfg["norm_topk_prob"] = json!(true);
    cfg["eos_token_id"] = json!(256);
    write_file(
        &dir,
        "config.json",
        serde_json::to_string_pretty(&cfg).unwrap().as_bytes(),
    );
    let (tok, _) = tiny_tokenizer_json();
    write_file(&dir, "tokenizer.json", &tok);
    write_file(&dir, "tokenizer_config.json", br#"{"eos_token":"</s>"}"#);

    let e = 16usize;
    let vocab = 259usize;
    let q_dim = 16usize;
    let kv_dim = 8usize;
    let ff = 8usize;
    let ne = 4usize;
    let mut tensors: Vec<StTensor> = Vec::new();
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * 0.01)
            .collect();
        seed += 1;
        out
    };
    let add = |tensors: &mut Vec<StTensor>, name: &str, shape: &[u64], values: &[f32]| {
        tensors.push(StTensor::f32(name, shape, values));
    };
    add(
        &mut tensors,
        "model.embed_tokens.weight",
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    add(
        &mut tensors,
        "model.norm.weight",
        &[e as u64],
        &vec![1.0; e],
    );
    add(
        &mut tensors,
        "lm_head.weight",
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        add(
            &mut tensors,
            &p("input_layernorm.weight"),
            &[e as u64],
            &vec![1.0; e],
        );
        add(
            &mut tensors,
            &p("post_attention_layernorm.weight"),
            &[e as u64],
            &vec![1.0; e],
        );
        add(
            &mut tensors,
            &p("self_attn.q_proj.weight"),
            &[q_dim as u64, e as u64],
            &vals(q_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.k_proj.weight"),
            &[kv_dim as u64, e as u64],
            &vals(kv_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.v_proj.weight"),
            &[kv_dim as u64, e as u64],
            &vals(kv_dim * e),
        );
        add(
            &mut tensors,
            &p("self_attn.o_proj.weight"),
            &[e as u64, q_dim as u64],
            &vals(e * q_dim),
        );
        add(
            &mut tensors,
            &p("self_attn.q_norm.weight"),
            &[8],
            &vec![1.0; 8],
        );
        add(
            &mut tensors,
            &p("self_attn.k_norm.weight"),
            &[8],
            &vec![1.0; 8],
        );
        add(
            &mut tensors,
            &p("mlp.gate.weight"),
            &[ne as u64, e as u64],
            &vals(ne * e),
        );
        for expert in 0..ne {
            let ep = |s: &str| format!("model.layers.{l}.mlp.experts.{expert}.{s}");
            add(
                &mut tensors,
                &ep("gate_proj.weight"),
                &[ff as u64, e as u64],
                &vals(ff * e),
            );
            add(
                &mut tensors,
                &ep("up_proj.weight"),
                &[ff as u64, e as u64],
                &vals(ff * e),
            );
            add(
                &mut tensors,
                &ep("down_proj.weight"),
                &[e as u64, ff as u64],
                &vals(e * ff),
            );
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    let per_matrix = (ff * e * 4) as u64;
    // 3 projections * 4 experts * per-matrix bytes * 2 layers
    (dir, 3 * ne as u64 * per_matrix * 2)
}
