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

/// GPT-4o / Llama-4 (o200k) pre-tokenizer used by Muse-Glimmer (`tokenizer.ggml.pre = llama4`).
pub fn llama4_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {
                    "Regex": r"(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                },
                "behavior": "isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]
    })
}

pub const MUSE_VOCAB: usize = 259;
pub const MUSE_E: usize = 32;
pub const MUSE_LAYERS: usize = 2;
pub const MUSE_FF: usize = 48;
pub const MUSE_HEADS: usize = 4;
pub const MUSE_HEADS_KV: usize = 2;
pub const MUSE_HEAD_DIM: usize = 8;
pub const MUSE_SLIDING_WINDOW: usize = 4;
pub const MUSE_QK_SCALE: f32 = 3.87;
pub const MUSE_EOS: u32 = 256;
pub const MUSE_EOT: u32 = 257;

/// Build a tiny Muse-Glimmer Hugging Face directory (`MuseGlimmerTextConfig`
/// shape, or the multimodal `MuseGlimmerConfig` wrapper with ignored vision
/// tensors). Returns `(dir, source_tensors)`.
pub fn write_tiny_muse_glimmer_hf_dir(
    tag: &str,
    dtype: &str,
    wrapper: bool,
) -> (PathBuf, Vec<StTensor>) {
    let dir = temp_dir(tag);
    let text_cfg = json!({
        "model_type": "muse_glimmer_text",
        "vocab_size": MUSE_VOCAB,
        "hidden_size": MUSE_E,
        "intermediate_size": MUSE_FF,
        "num_hidden_layers": MUSE_LAYERS,
        "num_attention_heads": MUSE_HEADS,
        "num_key_value_heads": MUSE_HEADS_KV,
        "head_dim": MUSE_HEAD_DIM,
        "hidden_activation": "silu",
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": MUSE_QK_SCALE,
        "output_multiplier": 0.19611613513818404,
        "attention_bias": false,
        "sliding_window": MUSE_SLIDING_WINDOW,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "layer_rope_theta": [500000.0, 0],
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": MUSE_EOS,
        "pad_token_id": null,
    });
    let cfg = if wrapper {
        json!({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "_name_or_path": "tiny-muse-glimmer",
            "text_config": text_cfg,
            "vision_config": {"model_type": "muse_glimmer_vision"},
            "image_token_id": 258,
        })
    } else {
        let mut c = text_cfg;
        c["architectures"] = json!(["MuseGlimmerTextModel"]);
        c["_name_or_path"] = json!("tiny-muse-glimmer");
        c
    };
    write_file(
        &dir,
        "config.json",
        serde_json::to_string_pretty(&cfg).unwrap().as_bytes(),
    );
    let (tok, _) = tiny_bpe_tokenizer_json(
        &[],
        &[
            ("</s>", true),
            ("<|eot|>", true),
            ("<|begin_of_text|>", true),
        ],
        llama4_pre_tokenizer(),
    );
    write_file(&dir, "tokenizer.json", &tok);
    let tok_cfg = json!({
        "eos_token": "</s>",
        "bos_token": null,
        "pad_token": null,
        "unk_token": null,
        "add_bos_token": false,
        "add_eos_token": false,
        "chat_template": "{% for m in messages %}<|begin_of_text|>{{ m['role'] }}: {{ m['content'] }}<|eot|>{% endfor %}{% if add_generation_prompt %}<|begin_of_text|>assistant: {% endif %}"
    });
    write_file(
        &dir,
        "tokenizer_config.json",
        serde_json::to_string(&tok_cfg).unwrap().as_bytes(),
    );

    let e = MUSE_E;
    let vocab = MUSE_VOCAB;
    let q_dim = MUSE_HEADS * MUSE_HEAD_DIM;
    let kv_dim = MUSE_HEADS_KV * MUSE_HEAD_DIM;
    let ff = MUSE_FF;
    let mut seed = 1usize;
    let mut vals = |n: usize| -> Vec<f32> {
        let out: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i * 2654435761usize + seed * 40503 + 17) % 1009) as f32 / 1009.0;
                (x - 0.5) * 0.16
            })
            .collect();
        seed += 1;
        out
    };
    let mut tensors: Vec<StTensor> = Vec::new();
    let add = |tensors: &mut Vec<StTensor>, name: &str, shape: &[u64], values: &[f32]| match dtype {
        "F32" => tensors.push(StTensor::f32(name, shape, values)),
        "BF16" => tensors.push(StTensor::bf16(name, shape, values)),
        "F16" => tensors.push(StTensor::f16(name, shape, values)),
        other => panic!("unsupported dtype {other}"),
    };
    let prefix = if wrapper {
        "model.language_model."
    } else {
        "model."
    };
    add(
        &mut tensors,
        &format!("{prefix}embed_tokens.weight"),
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    // Ordinary final RMSNorm gain (no +1 shift).
    add(
        &mut tensors,
        &format!("{prefix}norm.weight"),
        &[e as u64],
        &vals(e).iter().map(|v| 1.0 + v).collect::<Vec<_>>(),
    );
    add(
        &mut tensors,
        "lm_head.weight",
        &[vocab as u64, e as u64],
        &vals(e * vocab),
    );
    for l in 0..MUSE_LAYERS {
        let p = |s: &str| format!("{prefix}layers.{l}.{s}");
        // Centered norms whose HF weights are zero-centered (GGUF stores 1+w).
        add(
            &mut tensors,
            &p("input_layernorm.weight"),
            &[e as u64],
            &vals(e),
        );
        add(
            &mut tensors,
            &p("post_attention_layernorm.weight"),
            &[e as u64],
            &vals(e),
        );
        add(
            &mut tensors,
            &p("pre_feedforward_layernorm.weight"),
            &[e as u64],
            &vals(e),
        );
        add(
            &mut tensors,
            &p("post_feedforward_layernorm.weight"),
            &[e as u64],
            &vals(e),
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
            &p("self_attn.gate_proj.weight"),
            &[q_dim as u64, e as u64],
            &vals(q_dim * e),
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
    if wrapper {
        // Vision tensors ignored by the text-only synthesis, exercising the
        // multimodal checkpoint skip path.
        add(
            &mut tensors,
            "model.vision_tower.layers.0.attn.q_proj.weight",
            &[4, 4],
            &vals(16),
        );
        add(
            &mut tensors,
            "model.vision_adapter.fc1.weight",
            &[4, 4],
            &vals(16),
        );
        add(
            &mut tensors,
            "model.vision_projection.weight",
            &[4, 4],
            &vals(16),
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    (dir, tensors)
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

// ---------------------------------------------------------------------------
// ZIP / PyTorch .bin synthetic archive builders
// ---------------------------------------------------------------------------

use flate2::write::DeflateEncoder;
use flate2::Compression;
use std::io::Write as _;

pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = flate2::Crc::new();
    crc.update(bytes);
    crc.sum()
}

pub fn deflate_raw(bytes: &[u8]) -> Vec<u8> {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(bytes).unwrap();
    enc.finish().unwrap()
}

/// Low-level ZIP member specification for handcrafted archives (including
/// intentionally corrupt header fields for negative tests).
#[derive(Clone)]
pub struct ZipSpec {
    pub name: String,
    /// Bytes written after the local header (stored bytes or raw deflate stream).
    pub payload: Vec<u8>,
    pub method: u16,
    pub flags: u16,
    pub crc: u32,
    pub comp_size: u64,
    pub uncomp_size: u64,
    /// Override the name written in the local file header (mismatch tests).
    pub local_name: Option<String>,
    /// Force ZIP64 records for the whole archive.
    pub zip64: bool,
}

impl ZipSpec {
    pub fn stored(name: impl Into<String>, data: &[u8]) -> Self {
        Self {
            name: name.into(),
            payload: data.to_vec(),
            method: 0,
            flags: 0,
            crc: crc32(data),
            comp_size: data.len() as u64,
            uncomp_size: data.len() as u64,
            local_name: None,
            zip64: false,
        }
    }

    pub fn deflated(name: impl Into<String>, data: &[u8]) -> Self {
        let payload = deflate_raw(data);
        Self {
            name: name.into(),
            payload,
            method: 8,
            flags: 0,
            crc: crc32(data),
            comp_size: 0, // filled below
            uncomp_size: data.len() as u64,
            local_name: None,
            zip64: false,
        }
        .with_payload_len()
    }

    fn with_payload_len(mut self) -> Self {
        self.comp_size = self.payload.len() as u64;
        self
    }

    /// Raw method/payload with explicit declared sizes and CRC.
    pub fn raw(
        name: impl Into<String>,
        method: u16,
        payload: Vec<u8>,
        uncomp_size: u64,
        crc: u32,
    ) -> Self {
        Self {
            name: name.into(),
            comp_size: payload.len() as u64,
            payload,
            method,
            flags: 0,
            crc,
            uncomp_size,
            local_name: None,
            zip64: false,
        }
    }

    pub fn with_flags(mut self, flags: u16) -> Self {
        self.flags = flags;
        self
    }

    pub fn with_zip64(mut self, zip64: bool) -> Self {
        self.zip64 = zip64;
        self
    }

    pub fn with_local_name(mut self, name: impl Into<String>) -> Self {
        self.local_name = Some(name.into());
        self
    }
}

/// Build a complete ZIP archive from member specs. Supports stored/deflate,
/// arbitrary declared metadata, local-name mismatches and ZIP64 records.
pub fn build_zip(specs: &[ZipSpec]) -> Vec<u8> {
    let zip64 = specs.iter().any(|s| s.zip64);
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for spec in specs {
        let local_off = out.len() as u64;
        let local_name = spec.local_name.as_deref().unwrap_or(&spec.name);
        assert!(spec.name.len() <= u16::MAX as usize);
        let mut extra = Vec::new();
        if zip64 {
            extra.extend_from_slice(&0x0001u16.to_le_bytes());
            extra.extend_from_slice(&16u16.to_le_bytes());
            extra.extend_from_slice(&spec.uncomp_size.to_le_bytes());
            extra.extend_from_slice(&spec.comp_size.to_le_bytes());
        }
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&(if zip64 { 45u16 } else { 20u16 }).to_le_bytes());
        out.extend_from_slice(&spec.flags.to_le_bytes());
        out.extend_from_slice(&spec.method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&spec.crc.to_le_bytes());
        if zip64 {
            out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else {
            out.extend_from_slice(&(spec.comp_size as u32).to_le_bytes());
            out.extend_from_slice(&(spec.uncomp_size as u32).to_le_bytes());
        }
        out.extend_from_slice(&(local_name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        out.extend_from_slice(local_name.as_bytes());
        out.extend_from_slice(&extra);
        out.extend_from_slice(&spec.payload);

        let mut cextra = Vec::new();
        if zip64 {
            cextra.extend_from_slice(&0x0001u16.to_le_bytes());
            cextra.extend_from_slice(&24u16.to_le_bytes());
            cextra.extend_from_slice(&spec.uncomp_size.to_le_bytes());
            cextra.extend_from_slice(&spec.comp_size.to_le_bytes());
            cextra.extend_from_slice(&local_off.to_le_bytes());
        }
        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&(if zip64 { 45u16 } else { 20u16 }).to_le_bytes());
        central.extend_from_slice(&(if zip64 { 45u16 } else { 20u16 }).to_le_bytes());
        central.extend_from_slice(&spec.flags.to_le_bytes());
        central.extend_from_slice(&spec.method.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&spec.crc.to_le_bytes());
        if zip64 {
            central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else {
            central.extend_from_slice(&(spec.comp_size as u32).to_le_bytes());
            central.extend_from_slice(&(spec.uncomp_size as u32).to_le_bytes());
        }
        central.extend_from_slice(&(spec.name.len() as u16).to_le_bytes());
        central.extend_from_slice(&(cextra.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        if zip64 {
            central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else {
            central.extend_from_slice(&(local_off as u32).to_le_bytes());
        }
        central.extend_from_slice(&spec.name.as_bytes());
        central.extend_from_slice(&cextra);
    }
    let cd_off = out.len() as u64;
    let cd_size = central.len() as u64;
    out.extend_from_slice(&central);
    if zip64 {
        let eocd64_off = out.len() as u64;
        out.extend_from_slice(&0x06064b50u32.to_le_bytes());
        out.extend_from_slice(&44u64.to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0x07064b50u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&eocd64_off.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x06054b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    } else {
        out.extend_from_slice(&0x06054b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(specs.len() as u16).to_le_bytes());
        out.extend_from_slice(&(specs.len() as u16).to_le_bytes());
        out.extend_from_slice(&(cd_size as u32).to_le_bytes());
        out.extend_from_slice(&(cd_off as u32).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TorchTensorKind {
    TensorV2,
    TensorV3,
    Parameter,
    ParameterWithState,
}

#[derive(Clone)]
pub struct TorchTensorSpec {
    pub name: String,
    pub storage_key: String,
    /// Torch storage class name, e.g. `FloatStorage`, `HalfStorage`.
    pub storage_class: String,
    pub offset: i64,
    pub size: Vec<u64>,
    pub stride: Vec<i64>,
    pub kind: TorchTensorKind,
    /// `torch.float32`-style dtype name for `_rebuild_tensor_v3`.
    pub v3_dtype: Option<String>,
    pub requires_grad: bool,
}

impl TorchTensorSpec {
    /// Contiguous tensor referencing its own storage.
    pub fn new(
        name: impl Into<String>,
        key: impl Into<String>,
        storage_class: &str,
        shape: &[u64],
    ) -> Self {
        let stride = contiguous_stride(shape);
        Self {
            name: name.into(),
            storage_key: key.into(),
            storage_class: storage_class.to_string(),
            offset: 0,
            size: shape.to_vec(),
            stride,
            kind: TorchTensorKind::TensorV2,
            v3_dtype: None,
            requires_grad: false,
        }
    }

    pub fn offset(mut self, offset: i64) -> Self {
        self.offset = offset;
        self
    }

    pub fn stride(mut self, stride: &[i64]) -> Self {
        self.stride = stride.to_vec();
        self
    }

    pub fn kind(mut self, kind: TorchTensorKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn v3_dtype(mut self, dtype: &str) -> Self {
        self.v3_dtype = Some(dtype.to_string());
        self
    }
}

pub fn contiguous_stride(shape: &[u64]) -> Vec<i64> {
    let mut stride = vec![1i64; shape.len()];
    let mut acc = 1i64;
    for i in (0..shape.len()).rev() {
        stride[i] = acc;
        acc *= shape[i] as i64;
    }
    stride
}

fn p_unicode(out: &mut Vec<u8>, s: &str) {
    out.push(b'X');
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn p_global(out: &mut Vec<u8>, module: &str, name: &str) {
    out.push(b'c');
    out.extend_from_slice(module.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(name.as_bytes());
    out.push(b'\n');
}

fn p_int(out: &mut Vec<u8>, v: i64) {
    if (0..=255).contains(&v) {
        out.push(b'K');
        out.push(v as u8);
    } else if (0..=65535).contains(&v) {
        out.push(b'M');
        out.extend_from_slice(&(v as u16).to_le_bytes());
    } else if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
        out.push(b'J');
        out.extend_from_slice(&(v as i32).to_le_bytes());
    } else {
        // LONG1 signed little-endian.
        let mut bytes = v.to_le_bytes().to_vec();
        while bytes.len() > 1
            && ((bytes.last() == Some(&0) && bytes[bytes.len() - 2] & 0x80 == 0)
                || (bytes.last() == Some(&0xff) && bytes[bytes.len() - 2] & 0x80 != 0))
        {
            bytes.pop();
        }
        out.push(0x8a);
        out.push(bytes.len() as u8);
        out.extend_from_slice(&bytes);
    }
}

fn p_int_tuple(out: &mut Vec<u8>, vals: &[i64]) {
    if vals.is_empty() {
        out.push(b')');
        return;
    }
    out.push(b'(');
    for &v in vals {
        p_int(out, v);
    }
    out.push(b't');
}

fn p_hooks(out: &mut Vec<u8>) {
    p_global(out, "collections", "OrderedDict");
    out.push(b')');
    out.push(b'R');
}

fn p_tensor(out: &mut Vec<u8>, t: &TorchTensorSpec, numel: u64) {
    if t.kind == TorchTensorKind::TensorV3 {
        p_global(out, "torch._utils", "_rebuild_tensor_v3");
    } else {
        p_global(out, "torch._utils", "_rebuild_tensor_v2");
    }
    out.push(b'(');
    // Persistent id tuple.
    out.push(b'(');
    p_unicode(out, "storage");
    p_global(out, "torch", &t.storage_class);
    p_unicode(out, &t.storage_key);
    p_unicode(out, "cpu");
    p_int(out, numel as i64);
    out.push(b't');
    out.push(b'Q');
    p_int(out, t.offset);
    let size: Vec<i64> = t.size.iter().map(|&d| d as i64).collect();
    p_int_tuple(out, &size);
    p_int_tuple(out, &t.stride);
    out.push(if t.requires_grad { 0x88 } else { 0x89 });
    p_hooks(out);
    match t.kind {
        TorchTensorKind::TensorV3 => {
            let dtype = t.v3_dtype.as_deref().unwrap_or("float32");
            p_global(out, "torch", dtype);
        }
        TorchTensorKind::ParameterWithState => {
            // state: empty OrderedDict
            p_hooks(out);
        }
        _ => {}
    }
    out.push(b't');
    out.push(b'R');
}

/// Emit a complete protocol-2 state-dict pickle for the given tensor specs.
/// `numels` maps storage key -> storage element count (declared in persistent
/// ids).
pub fn torch_pickle_bytes(
    tensors: &[TorchTensorSpec],
    numels: &[(String, u64)],
    with_metadata_state: bool,
) -> Vec<u8> {
    torch_pickle_bytes_with_extras(tensors, numels, with_metadata_state, &[])
}

/// Like [`torch_pickle_bytes`] but appends non-tensor string entries
/// (`extras`) to the top-level OrderedDict (for warning/ignored-entry tests).
pub fn torch_pickle_bytes_with_extras(
    tensors: &[TorchTensorSpec],
    numels: &[(String, u64)],
    with_metadata_state: bool,
    extras: &[(&str, &str)],
) -> Vec<u8> {
    let numel_of = |key: &str| -> u64 {
        numels
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, n)| *n)
            .unwrap_or(0)
    };
    let mut out = Vec::new();
    out.push(0x80);
    out.push(2); // PROTO 2
                 // OrderedDict()
    p_global(&mut out, "collections", "OrderedDict");
    out.push(b'q');
    out.push(0);
    out.push(b')');
    out.push(b'R');
    out.push(b'q');
    out.push(1);
    // items
    out.push(b'(');
    for t in tensors {
        p_unicode(&mut out, &t.name);
        match t.kind {
            TorchTensorKind::TensorV2 | TorchTensorKind::TensorV3 => {
                p_tensor(&mut out, t, numel_of(&t.storage_key));
            }
            TorchTensorKind::Parameter => {
                // _rebuild_parameter(_rebuild_tensor_v2(...), bool, hooks)
                p_global(&mut out, "torch._utils", "_rebuild_parameter");
                out.push(b'(');
                let mut inner = t.clone();
                inner.kind = TorchTensorKind::TensorV2;
                p_tensor(&mut out, &inner, numel_of(&t.storage_key));
                out.push(if t.requires_grad { 0x88 } else { 0x89 });
                p_hooks(&mut out);
                out.push(b't');
                out.push(b'R');
            }
            TorchTensorKind::ParameterWithState => {
                p_global(&mut out, "torch._utils", "_rebuild_parameter_with_state");
                out.push(b'(');
                let mut inner = t.clone();
                inner.kind = TorchTensorKind::TensorV2;
                p_tensor(&mut out, &inner, numel_of(&t.storage_key));
                out.push(if t.requires_grad { 0x88 } else { 0x89 });
                p_hooks(&mut out);
                p_hooks(&mut out); // state: OrderedDict()
                out.push(b't');
                out.push(b'R');
            }
        }
    }
    for (k, v) in extras {
        p_unicode(&mut out, k);
        p_unicode(&mut out, v);
    }
    out.push(b'u');
    if with_metadata_state {
        // BUILD with state {"_metadata": {"": {"version": 1}}}
        out.push(b'}');
        p_unicode(&mut out, "_metadata");
        out.push(b'}');
        p_unicode(&mut out, "");
        out.push(b'}');
        p_unicode(&mut out, "version");
        p_int(&mut out, 1);
        out.push(b's');
        out.push(b's');
        out.push(b's');
        out.push(b'b');
    }
    out.push(b'.');
    out
}

/// Build a complete synthetic PyTorch zip archive.
///
/// `storages` are `(key, storage_class, raw_bytes)`. `pickle` overrides the
/// generated pickle stream when set (for malicious/corrupt pickle tests).
pub struct TorchArchiveSpec {
    /// Archive member prefix without slash (e.g. `pytorch_model`); empty for root.
    pub prefix: String,
    pub storages: Vec<(String, String, Vec<u8>)>,
    pub tensors: Vec<TorchTensorSpec>,
    pub pickle: Option<Vec<u8>>,
    pub deflate: bool,
    pub include_version: bool,
    pub version_text: String,
    pub byteorder: Option<String>,
    /// Extra members with names relative to the prefix.
    pub extra_members: Vec<(String, Vec<u8>)>,
    pub metadata_state: bool,
    pub zip64: bool,
}

impl TorchArchiveSpec {
    pub fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_string(),
            storages: Vec::new(),
            tensors: Vec::new(),
            pickle: None,
            deflate: false,
            include_version: true,
            version_text: "3\n".into(),
            byteorder: Some("little".into()),
            extra_members: Vec::new(),
            metadata_state: false,
            zip64: false,
        }
    }

    pub fn storage(mut self, key: &str, storage_class: &str, bytes: Vec<u8>) -> Self {
        self.storages
            .push((key.to_string(), storage_class.to_string(), bytes));
        self
    }

    pub fn tensor(mut self, tensor: TorchTensorSpec) -> Self {
        self.tensors.push(tensor);
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let p = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix)
        };
        let numels: Vec<(String, u64)> = self
            .storages
            .iter()
            .map(|(k, class, bytes)| {
                let elem = storage_elem_size(class);
                (k.clone(), (bytes.len() as u64) / elem)
            })
            .collect();
        let pkl = self
            .pickle
            .clone()
            .unwrap_or_else(|| torch_pickle_bytes(&self.tensors, &numels, self.metadata_state));
        let mut specs = Vec::new();
        let add = |specs: &mut Vec<ZipSpec>, name: String, data: &[u8]| {
            let spec = if self.deflate {
                ZipSpec::deflated(name, data)
            } else {
                ZipSpec::stored(name, data)
            };
            specs.push(spec.with_zip64(self.zip64));
        };
        add(&mut specs, format!("{p}data.pkl"), &pkl);
        if self.include_version {
            add(
                &mut specs,
                format!("{p}version"),
                self.version_text.as_bytes(),
            );
        }
        if let Some(bo) = &self.byteorder {
            add(&mut specs, format!("{p}byteorder"), bo.as_bytes());
        }
        for (key, _class, bytes) in &self.storages {
            add(&mut specs, format!("{p}data/{key}"), bytes);
        }
        for (name, bytes) in &self.extra_members {
            add(&mut specs, format!("{p}{name}"), bytes);
        }
        build_zip(&specs)
    }
}

pub fn storage_elem_size(class: &str) -> u64 {
    match class {
        "FloatStorage" | "IntStorage" => 4,
        "HalfStorage" | "BFloat16Storage" | "ShortStorage" => 2,
        "DoubleStorage" | "LongStorage" => 8,
        _ => 1, // CharStorage, ByteStorage, BoolStorage
    }
}

pub fn storage_class_for_dtype(dtype: &str) -> &'static str {
    match dtype {
        "F32" => "FloatStorage",
        "F16" => "HalfStorage",
        "BF16" => "BFloat16Storage",
        "F64" => "DoubleStorage",
        "I64" => "LongStorage",
        "I32" => "IntStorage",
        "I16" => "ShortStorage",
        "I8" => "CharStorage",
        "U8" => "ByteStorage",
        "BOOL" => "BoolStorage",
        other => panic!("unsupported torch storage dtype {other}"),
    }
}

/// Build a synthetic PyTorch archive for a list of logical tensors (each gets
/// its own storage). Used for HF-dir parity tests.
pub fn build_torch_bin(tensors: &[StTensor], prefix: &str, deflate: bool) -> Vec<u8> {
    let mut spec = TorchArchiveSpec::new(prefix);
    spec.deflate = deflate;
    for (i, t) in tensors.iter().enumerate() {
        let key = i.to_string();
        let class = storage_class_for_dtype(&t.dtype);
        spec = spec.storage(&key, class, t.data.clone());
        spec = spec.tensor(TorchTensorSpec::new(t.name.clone(), key, class, &t.shape));
    }
    spec.build()
}

pub fn write_torch_bin(path: &Path, tensors: &[StTensor], deflate: bool) {
    let prefix = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("archive");
    fs::write(path, build_torch_bin(tensors, prefix, deflate)).unwrap();
}

/// Write a tiny dense `qwen2` HF directory using PyTorch `.bin` weights.
/// Tensor data mirrors `write_tiny_dense_hf_dir` layout but allows custom
/// geometry through `dtype` and `deflate`.
pub fn write_tiny_dense_hf_torch_dir(tag: &str, dtype: &str, deflate: bool) -> PathBuf {
    let dir = write_tiny_dense_hf_dir(tag, dtype);
    let st = dir.join("model.safetensors");
    let bytes = fs::read(&st).unwrap();
    let tensors = parse_safetensors_fixture(&bytes);
    fs::remove_file(&st).unwrap();
    write_torch_bin(&dir.join("pytorch_model.bin"), &tensors, deflate);
    dir
}

/// Decode a SafeTensors fixture written by [`build_safetensors`] back into
/// logical tensors (test helper for re-encoding as PyTorch `.bin`).
pub fn parse_safetensors_fixture(bytes: &[u8]) -> Vec<StTensor> {
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + hlen]).unwrap();
    let data = &bytes[8 + hlen..];
    let mut out = Vec::new();
    for (name, v) in header.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap().to_string();
        let shape: Vec<u64> = v["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap())
            .collect();
        let begin = v["data_offsets"][0].as_u64().unwrap() as usize;
        let end = v["data_offsets"][1].as_u64().unwrap() as usize;
        out.push(StTensor::new(
            name.clone(),
            &dtype,
            &shape,
            data[begin..end].to_vec(),
        ));
    }
    out
}
