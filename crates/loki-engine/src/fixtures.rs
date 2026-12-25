//! Tiny synthetic model fixtures for compatibility tests (`fixtures` feature).
//!
//! Everything here is synthetic, deterministic, and small enough for
//! memory-light workspace tests. No real checkpoint weights or downloads are
//! involved. The fixtures cover every supported architecture for header/CLI
//! inspection and provide engine-loadable tiny models where the architecture's
//! metadata contract is parameterized (dense, MoE, MiniMax-M3.1, Muse-Glimmer,
//! DeepSeek-V4.1). Fixed-real-geometry adapters (`qwen4exp`, `mimo2`,
//! `glm5-next`) use header-only fixtures for inspection/validation paths; full
//! execution tests for those remain env-gated on real checkpoints.

#![allow(clippy::needless_range_loop)]

use loki_gguf::{GgmlType, GgufBuilder, Value};

/// Every architecture the engine/inspect surface recognizes.
pub const ALL_ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "mixtral",
    "qwen4exp",
    "mimo2",
    "minimaxm31_sakura",
    "glm5-next",
    "deepseek_v41",
    "muse-glimmer",
];

/// Fixed-real-geometry adapters whose metadata validators require the real
/// checkpoint constants (no tiny parameterized GGUF yet).
pub const FIXED_GEOMETRY_ARCHITECTURES: &[&str] = &["qwen4exp", "mimo2", "glm5-next"];

/// Architectures with an engine-loadable tiny fixture produced by this module.
pub const ENGINE_TINY_ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "mixtral",
    "minimaxm31_sakura",
    "muse-glimmer",
    "deepseek_v41",
];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn seeded(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 2654435761usize + seed * 40503 + 17) % 1009) as f32 / 1009.0;
            (x - 0.5) * scale
        })
        .collect()
}

fn norm_vals(n: usize, seed: usize) -> Vec<f32> {
    seeded(n, seed, 0.16).into_iter().map(|v| 1.0 + v).collect()
}

fn add_tensor_f32(b: &mut GgufBuilder, name: &str, dims: &[u64], vals: &[f32]) {
    b.add_tensor(name, dims, GgmlType::F32, f32_bytes(vals));
}

fn tiny_gpt2_tokens() -> (Vec<String>, Vec<Value>) {
    let table = loki_tokenizer::gpt2_byte_to_unicode();
    let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
    tokens.push("</s>".into());
    tokens.push("<|im_start|>".into());
    tokens.push("<|im_end|>".into());
    let mut types = vec![Value::I32(1); tokens.len()];
    for t in &mut types[256..] {
        *t = Value::I32(3);
    }
    (tokens, types)
}

/// Add a tiny GPT-2 tokenizer metadata block (259 tokens) understood by
/// `loki-tokenizer` and the CLI tokenize/chat commands.
pub fn add_tiny_gpt2_tokenizer(b: &mut GgufBuilder, pre: &str, template: &str) {
    let (tokens, types) = tiny_gpt2_tokens();
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String(pre.into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens.into_iter().map(Value::String).collect(),
        },
    );
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: types,
        },
    );
    b.add_metadata(
        "tokenizer.ggml.merges",
        Value::Array {
            ty: 8,
            values: Vec::new(),
        },
    );
    b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(256));
    b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(false));
    b.add_metadata("tokenizer.ggml.add_eos_token", Value::Bool(false));
    b.add_metadata("tokenizer.ggml.add_space_prefix", Value::Bool(false));
    b.add_metadata("tokenizer.chat_template", Value::String(template.into()));
}

/// Tiny dense model for `llama`, `mistral`, `qwen2` or `qwen3`.
pub fn dense_tiny_gguf_bytes(arch: &str) -> Result<Vec<u8>, String> {
    if !matches!(arch, "llama" | "mistral" | "qwen2" | "qwen3") {
        return Err(format!("unsupported dense fixture architecture '{arch}'"));
    }
    const E: usize = 16;
    const N_LAYER: usize = 2;
    const N_HEAD: usize = 2;
    const N_HEAD_KV: usize = 1;
    const HEAD_DIM: usize = 8;
    const FF: usize = 32;
    const VOCAB: usize = 259;

    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.into()));
    b.add_metadata("general.name", Value::String(format!("tiny-{arch}")));
    let key = |suffix: &str| format!("{arch}.{suffix}");
    b.add_metadata(key("embedding_length"), Value::U32(E as u32));
    b.add_metadata(key("block_count"), Value::U32(N_LAYER as u32));
    b.add_metadata(key("feed_forward_length"), Value::U32(FF as u32));
    b.add_metadata(key("attention.head_count"), Value::U32(N_HEAD as u32));
    b.add_metadata(key("attention.head_count_kv"), Value::U32(N_HEAD_KV as u32));
    b.add_metadata(key("attention.key_length"), Value::U32(HEAD_DIM as u32));
    b.add_metadata(key("attention.value_length"), Value::U32(HEAD_DIM as u32));
    b.add_metadata(key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
    b.add_metadata(key("context_length"), Value::U32(64));
    b.add_metadata(key("rope.freq_base"), Value::F32(10_000.0));
    b.add_metadata(key("rope.dimension_count"), Value::U32(HEAD_DIM as u32));
    let template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    add_tiny_gpt2_tokenizer(&mut b, "qwen2", template);

    let mut seed = 1usize;
    let mut next_seed = || {
        seed += 1;
        seed
    };
    add_tensor_f32(
        &mut b,
        "token_embd.weight",
        &[E as u64, VOCAB as u64],
        &seeded(E * VOCAB, next_seed(), 0.16),
    );
    add_tensor_f32(
        &mut b,
        "output_norm.weight",
        &[E as u64],
        &norm_vals(E, next_seed()),
    );
    add_tensor_f32(
        &mut b,
        "output.weight",
        &[E as u64, VOCAB as u64],
        &seeded(E * VOCAB, next_seed(), 0.1),
    );
    let q_dim = N_HEAD * HEAD_DIM;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    for l in 0..N_LAYER {
        let p = |s: &str| format!("blk.{l}.{s}");
        add_tensor_f32(
            &mut b,
            &p("attn_norm.weight"),
            &[E as u64],
            &norm_vals(E, next_seed()),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_norm.weight"),
            &[E as u64],
            &norm_vals(E, next_seed()),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_q.weight"),
            &[E as u64, q_dim as u64],
            &seeded(E * q_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_k.weight"),
            &[E as u64, kv_dim as u64],
            &seeded(E * kv_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_v.weight"),
            &[E as u64, kv_dim as u64],
            &seeded(E * kv_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_output.weight"),
            &[q_dim as u64, E as u64],
            &seeded(q_dim * E, next_seed(), 0.12),
        );
        if arch == "qwen3" {
            add_tensor_f32(
                &mut b,
                &p("attn_q_norm.weight"),
                &[HEAD_DIM as u64],
                &vec![1.0; HEAD_DIM],
            );
            add_tensor_f32(
                &mut b,
                &p("attn_k_norm.weight"),
                &[HEAD_DIM as u64],
                &vec![1.0; HEAD_DIM],
            );
        }
        add_tensor_f32(
            &mut b,
            &p("ffn_gate.weight"),
            &[E as u64, FF as u64],
            &seeded(E * FF, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_up.weight"),
            &[E as u64, FF as u64],
            &seeded(E * FF, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_down.weight"),
            &[FF as u64, E as u64],
            &seeded(FF * E, next_seed(), 0.12),
        );
    }
    Ok(b.build().map_err(|e| e.to_string())?)
}

/// Tiny MoE model for `qwen3moe` or `mixtral`.
pub fn moe_tiny_gguf_bytes(arch: &str) -> Result<Vec<u8>, String> {
    if !matches!(arch, "qwen3moe" | "mixtral") {
        return Err(format!("unsupported MoE fixture architecture '{arch}'"));
    }
    const E: usize = 16;
    const N_LAYER: usize = 2;
    const N_HEAD: usize = 2;
    const N_HEAD_KV: usize = 1;
    const HEAD_DIM: usize = 8;
    const FF: usize = 16;
    const N_EXPERT: usize = 4;
    const N_EXPERT_USED: usize = 2;
    const VOCAB: usize = 259;

    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.into()));
    b.add_metadata("general.name", Value::String(format!("tiny-{arch}")));
    let key = |suffix: &str| format!("{arch}.{suffix}");
    b.add_metadata(key("embedding_length"), Value::U32(E as u32));
    b.add_metadata(key("block_count"), Value::U32(N_LAYER as u32));
    b.add_metadata(key("feed_forward_length"), Value::U32(FF as u32));
    b.add_metadata(key("attention.head_count"), Value::U32(N_HEAD as u32));
    b.add_metadata(key("attention.head_count_kv"), Value::U32(N_HEAD_KV as u32));
    b.add_metadata(key("attention.key_length"), Value::U32(HEAD_DIM as u32));
    b.add_metadata(key("attention.value_length"), Value::U32(HEAD_DIM as u32));
    b.add_metadata(key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5));
    b.add_metadata(key("context_length"), Value::U32(64));
    b.add_metadata(key("rope.freq_base"), Value::F32(10_000.0));
    b.add_metadata(key("rope.dimension_count"), Value::U32(HEAD_DIM as u32));
    b.add_metadata(key("expert_count"), Value::U32(N_EXPERT as u32));
    b.add_metadata(key("expert_used_count"), Value::U32(N_EXPERT_USED as u32));
    b.add_metadata(key("expert_feed_forward_length"), Value::U32(FF as u32));
    let template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    add_tiny_gpt2_tokenizer(&mut b, "qwen2", template);

    let mut seed = 1usize;
    let mut next_seed = || {
        seed += 1;
        seed
    };
    add_tensor_f32(
        &mut b,
        "token_embd.weight",
        &[E as u64, VOCAB as u64],
        &seeded(E * VOCAB, next_seed(), 0.16),
    );
    add_tensor_f32(
        &mut b,
        "output_norm.weight",
        &[E as u64],
        &norm_vals(E, next_seed()),
    );
    add_tensor_f32(
        &mut b,
        "output.weight",
        &[E as u64, VOCAB as u64],
        &seeded(E * VOCAB, next_seed(), 0.1),
    );
    let q_dim = N_HEAD * HEAD_DIM;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    for l in 0..N_LAYER {
        let p = |s: &str| format!("blk.{l}.{s}");
        add_tensor_f32(
            &mut b,
            &p("attn_norm.weight"),
            &[E as u64],
            &norm_vals(E, next_seed()),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_norm.weight"),
            &[E as u64],
            &norm_vals(E, next_seed()),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_q.weight"),
            &[E as u64, q_dim as u64],
            &seeded(E * q_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_k.weight"),
            &[E as u64, kv_dim as u64],
            &seeded(E * kv_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_v.weight"),
            &[E as u64, kv_dim as u64],
            &seeded(E * kv_dim, next_seed(), 0.12),
        );
        add_tensor_f32(
            &mut b,
            &p("attn_output.weight"),
            &[q_dim as u64, E as u64],
            &seeded(q_dim * E, next_seed(), 0.12),
        );
        if arch == "qwen3moe" {
            add_tensor_f32(
                &mut b,
                &p("attn_q_norm.weight"),
                &[HEAD_DIM as u64],
                &vec![1.0; HEAD_DIM],
            );
            add_tensor_f32(
                &mut b,
                &p("attn_k_norm.weight"),
                &[HEAD_DIM as u64],
                &vec![1.0; HEAD_DIM],
            );
        }
        add_tensor_f32(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[E as u64, N_EXPERT as u64],
            &seeded(E * N_EXPERT, next_seed(), 0.25),
        );
        let exps = E * FF * N_EXPERT;
        add_tensor_f32(
            &mut b,
            &p("ffn_gate_exps.weight"),
            &[E as u64, FF as u64, N_EXPERT as u64],
            &seeded(exps, next_seed(), 0.1),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_up_exps.weight"),
            &[E as u64, FF as u64, N_EXPERT as u64],
            &seeded(exps, next_seed(), 0.1),
        );
        add_tensor_f32(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[FF as u64, E as u64, N_EXPERT as u64],
            &seeded(exps, next_seed(), 0.1),
        );
    }
    Ok(b.build().map_err(|e| e.to_string())?)
}

// ---------------------------------------------------------------------------
// Muse-Glimmer tiny fixture (mirrors the synthetic HF oracle specification).
// ---------------------------------------------------------------------------

struct MuseTinySpec {
    name: &'static str,
    n_vocab: usize,
    n_embd: usize,
    n_ff: usize,
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    context_length: usize,
    sliding_window: usize,
    sliding: Vec<bool>,
}

fn muse_main_spec() -> MuseTinySpec {
    MuseTinySpec {
        name: "tiny-muse-glimmer",
        n_vocab: 64,
        n_embd: 32,
        n_ff: 48,
        n_layer: 8,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 8,
        context_length: 128,
        sliding_window: 4,
        sliding: vec![true, true, true, false, true, true, true, false],
    }
}

impl MuseTinySpec {
    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

fn fnv1a64(name: &str) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn lcg_values(n: usize, seed: u64, scale: f64, bias: f64) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f64 / 16_777_216.0) * 2.0 - 1.0;
            (bias + scale * u) as f32
        })
        .collect()
}

fn muse_tensor_values(name: &str, dims: &[u64]) -> Vec<f32> {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let seed = fnv1a64(name);
    if name == "token_embd.weight" {
        lcg_values(n, seed, 0.9, 0.0)
    } else if name == "output.weight" {
        lcg_values(n, seed, 0.25, 0.0)
    } else if name.ends_with(".attn_q_norm.weight") {
        vec![3.87f32; n]
    } else if name.ends_with(".attn_k_norm.weight") {
        vec![1.0f32; n]
    } else if name.ends_with(".attn_norm.weight")
        || name.ends_with(".post_attention_norm.weight")
        || name.ends_with(".ffn_norm.weight")
        || name.ends_with(".post_ffw_norm.weight")
        || name == "output_norm.weight"
    {
        lcg_values(n, seed, 0.1, 1.0)
    } else {
        lcg_values(n, seed, 0.15, 0.0)
    }
}

fn muse_tensor_specs(spec: &MuseTinySpec) -> Vec<(String, Vec<u64>)> {
    let d = spec.n_embd as u64;
    let v = spec.n_vocab as u64;
    let ff = spec.n_ff as u64;
    let q = spec.q_dim() as u64;
    let kv = spec.kv_dim() as u64;
    let hd = spec.head_dim as u64;
    let mut out = vec![
        ("token_embd.weight".to_string(), vec![d, v]),
        ("output_norm.weight".to_string(), vec![d]),
        ("output.weight".to_string(), vec![d, v]),
    ];
    for layer in 0..spec.n_layer {
        let p = format!("blk.{layer}.");
        out.push((format!("{p}attn_norm.weight"), vec![d]));
        out.push((format!("{p}attn_q.weight"), vec![d, q]));
        out.push((format!("{p}attn_k.weight"), vec![d, kv]));
        out.push((format!("{p}attn_v.weight"), vec![d, kv]));
        out.push((format!("{p}attn_output.weight"), vec![q, d]));
        out.push((format!("{p}attn_gate.weight"), vec![d, q]));
        out.push((format!("{p}attn_q_norm.weight"), vec![hd]));
        out.push((format!("{p}attn_k_norm.weight"), vec![hd]));
        out.push((format!("{p}post_attention_norm.weight"), vec![d]));
        out.push((format!("{p}ffn_norm.weight"), vec![d]));
        out.push((format!("{p}ffn_gate.weight"), vec![d, ff]));
        out.push((format!("{p}ffn_up.weight"), vec![d, ff]));
        out.push((format!("{p}ffn_down.weight"), vec![ff, d]));
        out.push((format!("{p}post_ffw_norm.weight"), vec![d]));
    }
    out
}

fn str_array(items: &[&str]) -> Value {
    Value::Array {
        ty: 8,
        values: items.iter().map(|s| Value::String((*s).into())).collect(),
    }
}

fn add_muse_tiny_metadata(b: &mut GgufBuilder, spec: &MuseTinySpec) {
    let mut add = |k: &str, v: Value| {
        b.add_metadata(k, v);
    };
    add("general.architecture", Value::String("muse-glimmer".into()));
    add("general.type", Value::String("model".into()));
    add("general.name", Value::String(spec.name.into()));
    add("general.file_type", Value::U32(30));
    add("general.quantization_version", Value::U32(2));
    add("muse-glimmer.block_count", Value::U32(spec.n_layer as u32));
    add(
        "muse-glimmer.context_length",
        Value::U32(spec.context_length as u32),
    );
    add(
        "muse-glimmer.embedding_length",
        Value::U32(spec.n_embd as u32),
    );
    add(
        "muse-glimmer.feed_forward_length",
        Value::U32(spec.n_ff as u32),
    );
    add(
        "muse-glimmer.attention.head_count",
        Value::U32(spec.n_head as u32),
    );
    add(
        "muse-glimmer.attention.head_count_kv",
        Value::U32(spec.n_head_kv as u32),
    );
    add(
        "muse-glimmer.attention.key_length",
        Value::U32(spec.head_dim as u32),
    );
    add(
        "muse-glimmer.attention.value_length",
        Value::U32(spec.head_dim as u32),
    );
    add(
        "muse-glimmer.attention.layer_norm_rms_epsilon",
        Value::F32(1e-5),
    );
    add(
        "muse-glimmer.attention.sliding_window",
        Value::U32(spec.sliding_window as u32),
    );
    add(
        "muse-glimmer.attention.sliding_window_pattern",
        Value::Array {
            ty: 7,
            values: spec.sliding.iter().map(|&s| Value::Bool(s)).collect(),
        },
    );
    add("muse-glimmer.rope.freq_base", Value::F32(500_000.0));
    add("muse-glimmer.final_logit_softcapping", Value::F32(20.0));
    add("muse-glimmer.logit_scale", Value::F32(0.19611613513818404));
    add("tokenizer.ggml.model", Value::String("gpt2".into()));
    add("tokenizer.ggml.pre", Value::String("llama4".into()));
    // Keep the six special ids for the tiny template contract, then fill the
    // remaining vocabulary with GPT-2 byte symbols so CLI chat/tokenize tests
    // can encode ordinary ASCII prompts on the tiny fixture.
    let table = loki_tokenizer::gpt2_byte_to_unicode();
    let mut tokens: Vec<String> = vec![
        "<|begin_of_text|>".into(),
        "<|end_of_text|>".into(),
        "<|eom|>".into(),
        "<|eot|>".into(),
        "<|start|>".into(),
        "<|message|>".into(),
    ];
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend(b'a'..=b'z');
    bytes.extend(b'0'..=b'9');
    bytes.extend_from_slice(b" {}[]\"':,.-_<>|!\n");
    bytes.push(b'H');
    // Pad to the fixture vocabulary with remaining ASCII letters/punctuation
    // not already present.
    for b in b'A'..=b'Z' {
        if !bytes.contains(&b) {
            bytes.push(b);
        }
    }
    for b in 33u8..=126 {
        if !bytes.contains(&b) {
            bytes.push(b);
        }
    }
    for b in bytes {
        if tokens.len() >= spec.n_vocab {
            break;
        }
        tokens.push(table[b as usize].to_string());
    }
    assert_eq!(tokens.len(), spec.n_vocab, "muse tiny vocab size");
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    add("tokenizer.ggml.tokens", str_array(&token_refs));
    add(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: tokens
                .iter()
                .enumerate()
                .map(|(i, _)| Value::I32(if i < 6 { 3 } else { 1 }))
                .collect(),
        },
    );
    add("tokenizer.ggml.merges", str_array(&[]));
    add("tokenizer.ggml.bos_token_id", Value::U32(0));
    add("tokenizer.ggml.eos_token_id", Value::U32(1));
    add("tokenizer.ggml.padding_token_id", Value::U32(1));
    add("tokenizer.ggml.eot_token_id", Value::U32(3));
    add("tokenizer.ggml.add_bos_token", Value::Bool(false));
    add("tokenizer.ggml.add_eos_token", Value::Bool(false));
    add(
        "tokenizer.chat_template",
        Value::String(
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
                .into(),
        ),
    );
}

/// Tiny F32 Muse-Glimmer fixture accepted by the CPU/GPU engine loader.
pub fn muse_glimmer_tiny_gguf_bytes() -> Vec<u8> {
    muse_gguf_bytes(muse_main_spec())
}

/// Like [`muse_glimmer_tiny_gguf_bytes`] with heads for which there are all GPU kernels.
pub fn muse_glimmer_small_gguf_bytes() -> Vec<u8> {
    muse_gguf_bytes(MuseTinySpec {
        n_embd: 64,
        n_ff: 96,
        head_dim: 32,
        context_length: 256,
        sliding_window: 24,
        ..muse_main_spec()
    })
}

fn muse_gguf_bytes(spec: MuseTinySpec) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    add_muse_tiny_metadata(&mut b, &spec);
    for (name, dims) in muse_tensor_specs(&spec) {
        let values = muse_tensor_values(&name, &dims);
        add_tensor_f32(&mut b, &name, &dims, &values);
    }
    b.build().expect("build tiny muse fixture")
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 tiny quant fixture (shared with engine unit tests).
// ---------------------------------------------------------------------------

#[path = "deepseek_v41/test_fixture.rs"]
mod deepseek_fixture;

/// Build byte-level token strings for the 61 non-special IDs (ids 3..=63) so
/// the tiny DeepSeek fixture can actually tokenize ASCII prompts/templates.
fn deepseek_byte_tokens() -> (Value, Value) {
    let table = loki_tokenizer::gpt2_byte_to_unicode();
    let mut bytes: Vec<u8> = (b'a'..=b'z').chain(b'A'..=b'Z').collect();
    bytes.extend_from_slice(b" []{}\":,");
    bytes.push(b'\n');
    assert_eq!(bytes.len(), 61);
    let mut tokens = vec![
        Value::String("<bos>".into()),
        Value::String("<eos>".into()),
        Value::String("<pad>".into()),
    ];
    let mut types = vec![Value::I32(3), Value::I32(3), Value::I32(3)];
    for b in bytes {
        tokens.push(Value::String(table[b as usize].to_string()));
        types.push(Value::I32(1));
    }
    (
        Value::Array {
            ty: 8,
            values: tokens,
        },
        Value::Array {
            ty: 5,
            values: types,
        },
    )
}

/// Tiny quant-typed DeepSeek-V4.1 GGUF. Load via `--no-engram` (degraded) or
/// with an Engram companion; the header/validation surface is fully exercised.
/// The tokenizer metadata is overridden with ASCII byte tokens so CLI
/// tokenize/chat/serve paths can encode real prompts on the tiny fixture.
/// Uses the 256-wide block-aligned quantized fixture so CPU generation works.
pub fn deepseek_v41_tiny_quant_gguf_bytes() -> Vec<u8> {
    let (tokens, token_types) = deepseek_byte_tokens();
    deepseek_fixture::gpu_quant_gguf_bytes_with_metadata(&[
        ("tokenizer.ggml.tokens", tokens),
        ("tokenizer.ggml.token_type", token_types),
    ])
}

/// Tiny MetaMiniMax-M3.1 reference fixture bytes (committed under
/// `tests/fixtures/minimaxm3_tiny.gguf`).
pub fn minimaxm3_tiny_gguf_bytes() -> Vec<u8> {
    include_bytes!("../tests/fixtures/minimaxm3_tiny.gguf").to_vec()
}

/// Header-only tiny GGUF for any supported architecture, with a valid tiny
/// tokenizer and one F32 tensor. Suitable for `loki inspect` and option
/// validation paths that reject before architecture metadata parsing.
pub fn header_only_gguf_bytes(arch: &str) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String(arch.into()));
    b.add_metadata("general.name", Value::String(format!("tiny-{arch}")));
    add_tiny_gpt2_tokenizer(
        &mut b,
        "qwen2",
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}",
    );
    add_tensor_f32(&mut b, "token_embd.weight", &[2, 2], &seeded(4, 1, 0.1));
    b.build().expect("build tiny header fixture")
}

/// Bytes for an engine-loadable tiny fixture for `arch`, if one exists.
pub fn engine_tiny_gguf_bytes(arch: &str) -> Option<Vec<u8>> {
    match arch {
        "llama" | "mistral" | "qwen2" | "qwen3" => dense_tiny_gguf_bytes(arch).ok(),
        "qwen3moe" | "mixtral" => moe_tiny_gguf_bytes(arch).ok(),
        "minimaxm31_sakura" => Some(minimaxm3_tiny_gguf_bytes()),
        "muse-glimmer" => Some(muse_glimmer_tiny_gguf_bytes()),
        "deepseek_v41" => Some(deepseek_v41_tiny_quant_gguf_bytes()),
        _ => None,
    }
}

/// Write a tiny fixture to `path` and return the path.
pub fn write_tiny_fixture(
    dir: &std::path::Path,
    arch: &str,
) -> std::io::Result<std::path::PathBuf> {
    let path = dir.join(format!("tiny-{arch}.gguf"));
    let bytes = engine_tiny_gguf_bytes(arch).unwrap_or_else(|| header_only_gguf_bytes(arch));
    std::fs::write(&path, bytes)?;
    Ok(path)
}
