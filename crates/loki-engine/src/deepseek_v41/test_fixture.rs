//! Shared synthetic DeepSeek-V4.1 GGUF fixture used by the integration tests
//! and the in-crate forward regression tests. All tensors are tiny F32 blocks.
#![allow(dead_code)]

use loki_gguf::{tensor_byte_len, GgmlType, GgufBuilder, GgufFile, Value};

pub const HIDDEN: u64 = 32;
pub const VOCAB: u64 = 64;
pub const LAYERS: usize = 4;
pub const HEADS: u64 = 2;
pub const HEAD_DIM: u64 = 32;
pub const ROPE_DIM: u64 = 8;
pub const Q_LORA: u64 = 16;
pub const O_LORA: u64 = 8;
pub const O_GROUPS: u64 = 2;
pub const WINDOW: u64 = 4;
pub const HC: u64 = 2;
pub const HC_ITER: u64 = 3;
pub const MOE_INTER: u64 = 8;
pub const EXPERTS: u64 = 4;
pub const EXPERTS_USED: u64 = 2;
pub const INDEX_HEADS: u64 = 2;
pub const INDEX_HEAD_DIM: u64 = 32;
pub const INDEX_TOPK: u64 = 4;
pub const CAND_BLOCKS: u64 = 4;
pub const CAND_BLOCK_SIZE: u64 = 2;
pub const CAND_SOURCE: u64 = 2;
pub const ENGRAM_LAYER: u64 = 1;
pub const ENGRAM_NGRAM: u64 = 3;
pub const ENGRAM_HEADS: u64 = 2;
pub const ENGRAM_HEAD_DIM: u64 = 32;
pub const ENGRAM_TABLE_ROWS: u64 = 36;

pub fn values(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut x = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(0x94D0_49BB_1331_11EB)
                ^ (seed << 13);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            let u = ((x >> 33) & 0xffff) as f32 / 32768.0 - 1.0;
            bias + u * scale
        })
        .collect()
}

pub fn add_f32(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: u64, scale: f32, bias: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let vals = values(n, seed, scale, bias);
    let mut bytes = Vec::with_capacity(n * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b.add_tensor(name, dims, GgmlType::F32, bytes);
}

fn quant_type_for(name: &str) -> GgmlType {
    if name == "engram_token_map" {
        return GgmlType::I32;
    }
    if name == "engram_table.weight" {
        return GgmlType::IQ4_NL;
    }
    if name.contains(".indexer.") {
        return GgmlType::F32;
    }
    if name.ends_with("token_embd.weight")
        || name.ends_with("output.weight")
        || name.ends_with("attn_q_b.weight")
        || name.ends_with("attn_output_a.weight")
        || name.ends_with("ffn_gate_shexp.weight")
        || name.ends_with("ffn_up_shexp.weight")
        || name.ends_with("ffn_down_shexp.weight")
        || name.ends_with("engram_kv.weight")
    {
        return GgmlType::Q5_K;
    }
    if name.ends_with("attn_q_a.weight")
        || name.ends_with("attn_kv.weight")
        || name.ends_with("attn_output_b.weight")
    {
        return GgmlType::Q8_0;
    }
    if name.ends_with("ffn_gate_up_exps.weight") || name.ends_with("ffn_down_exps.weight") {
        return GgmlType::IQ2_XXS;
    }
    GgmlType::F32
}

/// Add a fixture tensor using canonical quant types (zeroed payload) when
/// `quant` is true, otherwise random F32 values for the tiny runner fixture.
fn add_w(
    b: &mut GgufBuilder,
    name: &str,
    dims: &[u64],
    seed: u64,
    scale: f32,
    bias: f32,
    quant: bool,
) {
    if !quant {
        add_f32(b, name, dims, seed, scale, bias);
        return;
    }
    let ty = quant_type_for(name);
    let n = dims.iter().product::<u64>();
    let len = tensor_byte_len(ty, n).unwrap() as usize;
    // F32 vectors (norms, mHC bases, etc.) keep deterministic non-zero values.
    let bytes = if ty == GgmlType::F32 {
        let mut out = Vec::with_capacity(len);
        for v in values(n as usize, seed, scale, bias) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    } else {
        vec![0u8; len]
    };
    b.add_tensor(name, dims, ty, bytes);
}

pub fn add_u32_array(b: &mut GgufBuilder, name: &str, vals: &[u32]) {
    b.add_metadata(
        name,
        Value::Array {
            ty: 4,
            values: vals.iter().map(|&v| Value::U32(v)).collect(),
        },
    );
}

pub fn add_u64_array(b: &mut GgufBuilder, name: &str, vals: &[u64]) {
    b.add_metadata(
        name,
        Value::Array {
            ty: 10,
            values: vals.iter().map(|&v| Value::U64(v)).collect(),
        },
    );
}

pub fn add_f32_array(b: &mut GgufBuilder, name: &str, vals: &[f32]) {
    b.add_metadata(
        name,
        Value::Array {
            ty: 6,
            values: vals.iter().map(|&v| Value::F32(v)).collect(),
        },
    );
}

pub fn tiny_metadata(b: &mut GgufBuilder, extra: Option<(&str, Value)>) {
    macro_rules! add {
        ($k:expr, $v:expr) => {
            b.add_metadata($k, $v)
        };
    }
    add!("general.architecture", Value::String("deepseek_v41".into()));
    add!("general.type", Value::String("model".into()));
    add!("general.name", Value::String("tiny-ds41".into()));
    add!("deepseek_v41.block_count", Value::U32(LAYERS as u32));
    add!("deepseek_v41.context_length", Value::U32(64));
    add!("deepseek_v41.embedding_length", Value::U32(HIDDEN as u32));
    add!("deepseek_v41.vocab_size", Value::U32(VOCAB as u32));
    add!(
        "deepseek_v41.attention.head_count",
        Value::U32(HEADS as u32)
    );
    add!("deepseek_v41.attention.head_count_kv", Value::U32(1));
    add!(
        "deepseek_v41.attention.key_length",
        Value::U32(HEAD_DIM as u32)
    );
    add!(
        "deepseek_v41.attention.value_length",
        Value::U32(HEAD_DIM as u32)
    );
    add!(
        "deepseek_v41.rope.dimension_count",
        Value::U32(ROPE_DIM as u32)
    );
    add!("deepseek_v41.rope.freq_base", Value::F32(10000.0));
    add!(
        "deepseek_v41.rope.scaling.type",
        Value::String("yarn".into())
    );
    add!("deepseek_v41.rope.scaling.factor", Value::F32(16.0));
    add!(
        "deepseek_v41.rope.scaling.original_context_length",
        Value::U32(65536)
    );
    add!("deepseek_v41.rope.scaling.yarn_beta_fast", Value::F32(32.0));
    add!("deepseek_v41.rope.scaling.yarn_beta_slow", Value::F32(1.0));
    add!(
        "deepseek_v41.attention.compress_rope_freq_base",
        Value::F32(160000.0)
    );
    add!(
        "deepseek_v41.attention.layer_norm_rms_epsilon",
        Value::F32(1e-20)
    );
    add!(
        "deepseek_v41.attention.sliding_window",
        Value::U32(WINDOW as u32)
    );
    add!(
        "deepseek_v41.attention.compress_ratios",
        Value::Array {
            ty: 5,
            values: vec![Value::I32(0), Value::I32(2), Value::I32(1), Value::I32(1)],
        }
    );
    add_u32_array(b, "deepseek_v41.kv_source_layer_ids", &[1, 2]);
    add_u32_array(b, "deepseek_v41.index_source_layer_ids", &[1, 2, 3]);
    add!(
        "deepseek_v41.attention.indexer.head_count",
        Value::U32(INDEX_HEADS as u32)
    );
    add!(
        "deepseek_v41.attention.indexer.key_length",
        Value::U32(INDEX_HEAD_DIM as u32)
    );
    add!(
        "deepseek_v41.attention.indexer.top_k",
        Value::U32(INDEX_TOPK as u32)
    );
    add!(
        "deepseek_v41.attention.candidate_block_size",
        Value::U32(CAND_BLOCK_SIZE as u32)
    );
    add!(
        "deepseek_v41.attention.candidate_topk_blocks",
        Value::U32(CAND_BLOCKS as u32)
    );
    add!(
        "deepseek_v41.attention.candidate_source_layer_id",
        Value::U32(CAND_SOURCE as u32)
    );
    add!(
        "deepseek_v41.attention.q_lora_rank",
        Value::U32(Q_LORA as u32)
    );
    add!(
        "deepseek_v41.attention.output_group_count",
        Value::U32(O_GROUPS as u32)
    );
    add!(
        "deepseek_v41.attention.output_lora_rank",
        Value::U32(O_LORA as u32)
    );
    add!("deepseek_v41.expert_count", Value::U32(EXPERTS as u32));
    add!(
        "deepseek_v41.expert_used_count",
        Value::U32(EXPERTS_USED as u32)
    );
    add!(
        "deepseek_v41.expert_feed_forward_length",
        Value::U32(MOE_INTER as u32)
    );
    add!("deepseek_v41.expert_shared_count", Value::U32(1));
    add!("deepseek_v41.expert_gating_func", Value::U32(4));
    add!("deepseek_v41.expert_weights_norm", Value::Bool(true));
    add!("deepseek_v41.expert_weights_scale", Value::F32(1.5));
    add_f32_array(b, "deepseek_v41.swiglu_clamp_exp", &[10.0; LAYERS]);
    add_f32_array(b, "deepseek_v41.swiglu_clamp_shexp", &[10.0; LAYERS]);
    add!("deepseek_v41.hyper_connection.count", Value::U32(HC as u32));
    add!(
        "deepseek_v41.hyper_connection.sinkhorn_iterations",
        Value::U32(HC_ITER as u32)
    );
    add!("deepseek_v41.hyper_connection.epsilon", Value::F32(1e-6));
    add_u32_array(b, "deepseek_v41.engram_layer_ids", &[ENGRAM_LAYER as u32]);
    add_u64_array(
        b,
        "deepseek_v41.engram_num_embeddings",
        &[ENGRAM_TABLE_ROWS],
    );
    add!(
        "deepseek_v41.engram_max_ngram_size",
        Value::U32(ENGRAM_NGRAM as u32)
    );
    add!(
        "deepseek_v41.engram_n_heads",
        Value::U32(ENGRAM_HEADS as u32)
    );
    add!(
        "deepseek_v41.engram_head_dim",
        Value::U32(ENGRAM_HEAD_DIM as u32)
    );
    add!("deepseek_v41.engram_pad_token_id", Value::U32(2));
    add!("deepseek_v41.engram_compressed_vocab_size", Value::U32(16));
    add_u64_array(b, "deepseek_v41.engram.multipliers", &[3, 5, 7]);
    add_u64_array(b, "deepseek_v41.engram.primes", &[5, 7, 11, 13]);
    add_u64_array(b, "deepseek_v41.engram.offsets", &[0, 5, 12, 23]);
    add!(
        "deepseek_v41.engram.table_rows",
        Value::U64(ENGRAM_TABLE_ROWS)
    );
    add!("deepseek_v41.engram.hot_profile", Value::Bool(false));
    add!("deepseek_v41.table_attached", Value::Bool(true));
    // Tokenizer contract.
    add!("tokenizer.ggml.pre", Value::String("deepseek-v41".into()));
    add!("tokenizer.ggml.model", Value::String("gpt2".into()));
    let tokens: Vec<Value> = (0..VOCAB as usize)
        .map(|i| Value::String(format!("t{i}")))
        .collect();
    add!(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens
        }
    );
    add!("tokenizer.ggml.bos_token_id", Value::U32(0));
    add!("tokenizer.ggml.eos_token_id", Value::U32(1));
    add!("tokenizer.ggml.padding_token_id", Value::U32(2));
    add!("tokenizer.ggml.add_bos_token", Value::Bool(false));
    add!("tokenizer.ggml.add_eos_token", Value::Bool(false));
    add!(
        "tokenizer.chat_template",
        Value::String("{{ messages }}".into())
    );
    if let Some((k, v)) = extra {
        add!(k, v);
    }
}

#[allow(dead_code)]
pub fn tiny_config_gguf(extra: Option<(&str, Value)>) -> GgufFile {
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, extra);
    let bytes = b.build().unwrap();
    GgufFile::from_bytes(bytes).unwrap()
}

/// Build metadata-only GGUF applying multiple overriding metadata keys (later
/// entries win for keys already emitted by `tiny_metadata`).
#[allow(dead_code)]
pub fn tiny_config_gguf_multi(extras: &[(&str, Value)]) -> GgufFile {
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, None);
    for (key, value) in extras {
        b.add_metadata(*key, value.clone());
    }
    let bytes = b.build().unwrap();
    GgufFile::from_bytes(bytes).unwrap()
}

pub fn tiny_gguf() -> GgufFile {
    tiny_gguf_with_metadata(&[])
}

/// Build the full tiny tensor fixture with overriding metadata keys appended
/// after the defaults (later entries win).
pub fn tiny_gguf_with_metadata(extras: &[(&str, Value)]) -> GgufFile {
    tiny_gguf_impl(extras, false)
}

/// Build the full tiny fixture using canonical DeepSeek-V4.1 tensor types
/// (zeroed quant payloads) so `Engine::load_with_engram` strict type checks
/// pass; deterministic F32 vectors are kept for load-time norms/bases.
#[allow(dead_code)]
pub fn tiny_quant_gguf_with_metadata(extras: &[(&str, Value)]) -> GgufFile {
    tiny_gguf_impl(extras, true)
}

fn tiny_gguf_impl(extras: &[(&str, Value)], quant: bool) -> GgufFile {
    GgufFile::from_bytes(tiny_gguf_bytes_impl(extras, quant)).unwrap()
}

/// Serialized bytes of the quant-typed tiny fixture (for Engine::load tests).
#[allow(dead_code)]
pub fn tiny_quant_gguf_bytes_with_metadata(extras: &[(&str, Value)]) -> Vec<u8> {
    tiny_gguf_bytes_impl(extras, true)
}

fn tiny_gguf_bytes_impl(extras: &[(&str, Value)], quant: bool) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, None);
    for (key, value) in extras {
        b.add_metadata(*key, value.clone());
    }
    let mut seed = 1u64;
    let mut next = || {
        seed += 13;
        seed
    };
    // Globals.
    add_w(
        &mut b,
        "token_embd.weight",
        &[HIDDEN, VOCAB],
        next(),
        0.2,
        0.0,
        quant,
    );
    add_w(
        &mut b,
        "output.weight",
        &[HIDDEN, VOCAB],
        next(),
        0.15,
        0.0,
        quant,
    );
    add_w(
        &mut b,
        "output_norm.weight",
        &[HIDDEN],
        next(),
        0.05,
        1.0,
        quant,
    );
    // Virtual Engram token map: compressed ids below 16 with pad token 2 -> 2.
    let mut map = Vec::with_capacity(VOCAB as usize * 4);
    for i in 0..VOCAB as u32 {
        let v = i % 8;
        map.extend_from_slice(&v.to_le_bytes());
    }
    b.add_tensor("engram_token_map", &[VOCAB], GgmlType::I32, map);
    add_w(
        &mut b,
        "engram_table.weight",
        &[ENGRAM_HEAD_DIM, ENGRAM_TABLE_ROWS],
        next(),
        0.4,
        0.0,
        quant,
    );
    for layer in 0..LAYERS as u64 {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let mix = (2 + HC) * HC;
        let hc_width = HC * HIDDEN;
        let q_rows = HEADS * HEAD_DIM;
        let group_dim = q_rows / O_GROUPS;
        let o_rows = O_GROUPS * O_LORA;
        add_w(
            &mut b,
            &p("attn_norm.weight"),
            &[HIDDEN],
            next(),
            0.05,
            1.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_norm.weight"),
            &[HIDDEN],
            next(),
            0.05,
            1.0,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_attn_fn.weight"),
            &[hc_width, mix],
            next(),
            0.05,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_attn_base.weight"),
            &[mix],
            next(),
            0.05,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_attn_scale.weight"),
            &[3],
            next(),
            0.05,
            0.5,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_ffn_fn.weight"),
            &[hc_width, mix],
            next(),
            0.05,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_ffn_base.weight"),
            &[mix],
            next(),
            0.05,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("hc_ffn_scale.weight"),
            &[3],
            next(),
            0.05,
            0.5,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_q_a.weight"),
            &[HIDDEN, Q_LORA],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_kv.weight"),
            &[HIDDEN, HEAD_DIM],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_q_a_norm.weight"),
            &[Q_LORA],
            next(),
            0.05,
            1.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_kv_a_norm.weight"),
            &[HEAD_DIM],
            next(),
            0.05,
            1.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_q_b.weight"),
            &[Q_LORA, q_rows],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_output_a.weight"),
            &[group_dim, o_rows],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_output_b.weight"),
            &[o_rows, HIDDEN],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("attn_sinks.weight"),
            &[HEADS],
            next(),
            0.3,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[HIDDEN, EXPERTS],
            next(),
            0.3,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("exp_probs_b.bias"),
            &[EXPERTS],
            next(),
            0.1,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_gate_up_exps.weight"),
            &[HIDDEN, 2 * MOE_INTER, EXPERTS],
            next(),
            0.15,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[MOE_INTER, HIDDEN, EXPERTS],
            next(),
            0.15,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_gate_shexp.weight"),
            &[HIDDEN, MOE_INTER],
            next(),
            0.15,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_up_shexp.weight"),
            &[HIDDEN, MOE_INTER],
            next(),
            0.15,
            0.0,
            quant,
        );
        add_w(
            &mut b,
            &p("ffn_down_shexp.weight"),
            &[MOE_INTER, HIDDEN],
            next(),
            0.15,
            0.0,
            quant,
        );
        if layer == 1 || layer == 2 {
            add_w(
                &mut b,
                &p("attn_compressor_kv.weight"),
                &[HIDDEN, HEAD_DIM],
                next(),
                0.1,
                0.0,
                quant,
            );
            add_w(
                &mut b,
                &p("attn_compressor_norm.weight"),
                &[HEAD_DIM],
                next(),
                0.05,
                1.0,
                quant,
            );
            if layer == 1 {
                add_w(
                    &mut b,
                    &p("attn_compressor_gate.weight"),
                    &[HIDDEN, HEAD_DIM],
                    next(),
                    0.1,
                    0.0,
                    quant,
                );
            }
        }
        if layer == 1 || layer == 2 || layer == 3 {
            add_w(
                &mut b,
                &p("indexer.attn_q_b.weight"),
                &[Q_LORA, INDEX_HEADS * INDEX_HEAD_DIM],
                next(),
                0.1,
                0.0,
                quant,
            );
            add_w(
                &mut b,
                &p("indexer.proj.weight"),
                &[HIDDEN, INDEX_HEADS],
                next(),
                0.2,
                0.0,
                quant,
            );
            if layer == 1 || layer == 2 {
                add_w(
                    &mut b,
                    &p("indexer.attn_k.weight"),
                    &[HEAD_DIM, INDEX_HEAD_DIM],
                    next(),
                    0.1,
                    0.0,
                    quant,
                );
                add_w(
                    &mut b,
                    &p("indexer.k_norm.weight"),
                    &[INDEX_HEAD_DIM],
                    next(),
                    0.05,
                    1.0,
                    quant,
                );
            }
        }
        if layer == ENGRAM_LAYER {
            let hash_in = (ENGRAM_NGRAM - 1) * ENGRAM_HEADS * ENGRAM_HEAD_DIM;
            add_w(
                &mut b,
                &p("engram_kv.weight"),
                &[hash_in, (HC + 1) * HIDDEN],
                next(),
                0.1,
                0.0,
                quant,
            );
            add_w(
                &mut b,
                &p("engram_gate.weight"),
                &[HIDDEN, HC],
                next(),
                0.1,
                0.0,
                quant,
            );
        }
    }
    b.build().unwrap()
}

// ---------------------------------------------------------------------------
// Block-aligned quantized GPU parity fixture (Q5_K/Q8_0 dense, IQ1_M/IQ2_XXS/
// IQ2_XS routed experts, F32 vectors/compressor/indexer).
// ---------------------------------------------------------------------------

pub const Q_HIDDEN: u64 = 256;
pub const Q_VOCAB: u64 = 64;
pub const Q_LAYERS: usize = 2;
pub const Q_HEADS: u64 = 2;
pub const Q_HEAD_DIM: u64 = 256;
pub const Q_ROPE_DIM: u64 = 64;
pub const Q_Q_LORA: u64 = 256;
pub const Q_O_LORA: u64 = 256;
pub const Q_O_GROUPS: u64 = 1;
pub const Q_WINDOW: u64 = 4;
pub const Q_HC: u64 = 2;
pub const Q_MOE_INTER: u64 = 256;
pub const Q_EXPERTS: u64 = 4;
pub const Q_EXPERTS_USED: u64 = 2;
pub const Q_INDEX_HEADS: u64 = 2;
pub const Q_INDEX_HEAD_DIM: u64 = 128;
pub const Q_ENGRAM_LAYER: u64 = 1;
pub const Q_ENGRAM_NGRAM: u64 = 2;
pub const Q_ENGRAM_HEADS: u64 = 2;
pub const Q_ENGRAM_HEAD_DIM: u64 = 256;
pub const Q_ENGRAM_TABLE_ROWS: u64 = 36;

fn prng_next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fill_prng(buf: &mut [u8], state: &mut u64) {
    for chunk in buf.chunks_mut(8) {
        let v = prng_next(state).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
}

fn make_quant_payload(ty: GgmlType, numel: usize, seed: u64, dscale: f32) -> Vec<u8> {
    use loki_gguf::quant::f32_to_f16;
    let bs = ty.block_size();
    let ts = ty.type_size();
    assert!(numel % bs == 0, "fixture numel {numel} not block aligned");
    let blocks = numel / bs;
    let mut out = vec![0u8; blocks * ts];
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let dbits = f32_to_f16(dscale).to_le_bytes();
    for bi in 0..blocks {
        let blk = &mut out[bi * ts..(bi + 1) * ts];
        match ty {
            GgmlType::Q8_0 => {
                blk[0..2].copy_from_slice(&dbits);
                fill_prng(&mut blk[2..], &mut state);
            }
            GgmlType::Q5_K => {
                blk[0..2].copy_from_slice(&dbits);
                blk[2..4].copy_from_slice(&dbits);
                fill_prng(&mut blk[4..], &mut state);
            }
            GgmlType::IQ1_M => {
                fill_prng(&mut blk[0..48], &mut state);
                let bits = u16::from_le_bytes(dbits) as u32;
                let r0 = prng_next(&mut state) as u32;
                let r1 = prng_next(&mut state) as u32;
                let r2 = prng_next(&mut state) as u32;
                let r3 = prng_next(&mut state) as u32;
                let s0 = (((bits & 0x000f) << 12) | (r0 & 0x0fff)) as u16;
                let s1 = (((bits & 0x00f0) << 8) | (r1 & 0x0fff)) as u16;
                let s2 = (((bits & 0x0f00) << 4) | (r2 & 0x0fff)) as u16;
                let s3 = ((bits & 0xf000) | (r3 & 0x0fff)) as u16;
                blk[48..50].copy_from_slice(&s0.to_le_bytes());
                blk[50..52].copy_from_slice(&s1.to_le_bytes());
                blk[52..54].copy_from_slice(&s2.to_le_bytes());
                blk[54..56].copy_from_slice(&s3.to_le_bytes());
            }
            GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ4_NL => {
                blk[0..2].copy_from_slice(&dbits);
                fill_prng(&mut blk[2..], &mut state);
            }
            _ => panic!("unsupported fixture quant type {ty:?}"),
        }
    }
    out
}

fn add_quant(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: u64, ty: GgmlType, dscale: f32) {
    let numel = dims.iter().product::<u64>() as usize;
    let bytes = make_quant_payload(ty, numel, seed, dscale);
    b.add_tensor(name, dims, ty, bytes);
}

pub fn gpu_quant_gguf_bytes() -> Vec<u8> {
    gpu_quant_gguf_bytes_with_metadata(&[])
}

pub fn gpu_quant_gguf_bytes_with_metadata(extra: &[(&str, Value)]) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, None);
    macro_rules! set {
        ($k:expr, $v:expr) => {
            b.add_metadata($k, $v)
        };
    }
    set!("deepseek_v41.block_count", Value::U32(Q_LAYERS as u32));
    set!("deepseek_v41.embedding_length", Value::U32(Q_HIDDEN as u32));
    set!(
        "deepseek_v41.attention.head_count",
        Value::U32(Q_HEADS as u32)
    );
    set!(
        "deepseek_v41.attention.key_length",
        Value::U32(Q_HEAD_DIM as u32)
    );
    set!(
        "deepseek_v41.attention.value_length",
        Value::U32(Q_HEAD_DIM as u32)
    );
    set!(
        "deepseek_v41.rope.dimension_count",
        Value::U32(Q_ROPE_DIM as u32)
    );
    set!(
        "deepseek_v41.attention.sliding_window",
        Value::U32(Q_WINDOW as u32)
    );
    set!(
        "deepseek_v41.attention.compress_ratios",
        Value::Array {
            ty: 5,
            values: vec![Value::I32(0), Value::I32(2)],
        }
    );
    add_u32_array(&mut b, "deepseek_v41.kv_source_layer_ids", &[1]);
    add_u32_array(&mut b, "deepseek_v41.index_source_layer_ids", &[1]);
    set!(
        "deepseek_v41.attention.indexer.head_count",
        Value::U32(Q_INDEX_HEADS as u32)
    );
    set!(
        "deepseek_v41.attention.indexer.key_length",
        Value::U32(Q_INDEX_HEAD_DIM as u32)
    );
    set!("deepseek_v41.attention.indexer.top_k", Value::U32(4));
    set!("deepseek_v41.attention.candidate_block_size", Value::U32(2));
    set!(
        "deepseek_v41.attention.candidate_topk_blocks",
        Value::U32(4)
    );
    set!(
        "deepseek_v41.attention.candidate_source_layer_id",
        Value::U32(Q_ENGRAM_LAYER as u32)
    );
    set!(
        "deepseek_v41.attention.q_lora_rank",
        Value::U32(Q_Q_LORA as u32)
    );
    set!(
        "deepseek_v41.attention.output_group_count",
        Value::U32(Q_O_GROUPS as u32)
    );
    set!(
        "deepseek_v41.attention.output_lora_rank",
        Value::U32(Q_O_LORA as u32)
    );
    set!("deepseek_v41.expert_count", Value::U32(Q_EXPERTS as u32));
    set!(
        "deepseek_v41.expert_used_count",
        Value::U32(Q_EXPERTS_USED as u32)
    );
    set!(
        "deepseek_v41.expert_feed_forward_length",
        Value::U32(Q_MOE_INTER as u32)
    );
    add_f32_array(&mut b, "deepseek_v41.swiglu_clamp_exp", &[10.0; Q_LAYERS]);
    add_f32_array(&mut b, "deepseek_v41.swiglu_clamp_shexp", &[10.0; Q_LAYERS]);
    set!(
        "deepseek_v41.hyper_connection.count",
        Value::U32(Q_HC as u32)
    );
    set!(
        "deepseek_v41.hyper_connection.sinkhorn_iterations",
        Value::U32(3)
    );
    add_u32_array(
        &mut b,
        "deepseek_v41.engram_layer_ids",
        &[Q_ENGRAM_LAYER as u32],
    );
    add_u64_array(
        &mut b,
        "deepseek_v41.engram_num_embeddings",
        &[Q_ENGRAM_TABLE_ROWS],
    );
    set!(
        "deepseek_v41.engram_max_ngram_size",
        Value::U32(Q_ENGRAM_NGRAM as u32)
    );
    set!(
        "deepseek_v41.engram_n_heads",
        Value::U32(Q_ENGRAM_HEADS as u32)
    );
    set!(
        "deepseek_v41.engram_head_dim",
        Value::U32(Q_ENGRAM_HEAD_DIM as u32)
    );
    add_u64_array(&mut b, "deepseek_v41.engram.multipliers", &[3, 5]);
    add_u64_array(&mut b, "deepseek_v41.engram.primes", &[17, 19]);
    add_u64_array(&mut b, "deepseek_v41.engram.offsets", &[0, 17]);
    for (key, value) in extra {
        b.add_metadata(*key, value.clone());
    }

    let mut seed = 1u64;
    let mut next = || {
        seed += 17;
        seed
    };
    let q5k = GgmlType::Q5_K;
    let q8 = GgmlType::Q8_0;
    add_quant(
        &mut b,
        "token_embd.weight",
        &[Q_HIDDEN, Q_VOCAB],
        next(),
        q5k,
        0.002,
    );
    add_quant(
        &mut b,
        "output.weight",
        &[Q_HIDDEN, Q_VOCAB],
        next(),
        q5k,
        0.002,
    );
    add_f32(&mut b, "output_norm.weight", &[Q_HIDDEN], next(), 0.05, 1.0);
    let mut map = Vec::with_capacity(Q_VOCAB as usize * 4);
    for i in 0..Q_VOCAB as u32 {
        map.extend_from_slice(&(i % 8).to_le_bytes());
    }
    b.add_tensor("engram_token_map", &[Q_VOCAB], GgmlType::I32, map);
    add_quant(
        &mut b,
        "engram_table.weight",
        &[Q_ENGRAM_HEAD_DIM, Q_ENGRAM_TABLE_ROWS],
        next(),
        GgmlType::IQ4_NL,
        0.002,
    );
    for layer in 0..Q_LAYERS as u64 {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let mix = (2 + Q_HC) * Q_HC;
        let hc_width = Q_HC * Q_HIDDEN;
        let q_rows = Q_HEADS * Q_HEAD_DIM;
        let group_dim = q_rows / Q_O_GROUPS;
        let o_rows = Q_O_GROUPS * Q_O_LORA;
        add_f32(
            &mut b,
            &p("attn_norm.weight"),
            &[Q_HIDDEN],
            next(),
            0.05,
            1.0,
        );
        add_f32(
            &mut b,
            &p("ffn_norm.weight"),
            &[Q_HIDDEN],
            next(),
            0.05,
            1.0,
        );
        add_f32(
            &mut b,
            &p("hc_attn_fn.weight"),
            &[hc_width, mix],
            next(),
            0.03,
            0.0,
        );
        add_f32(&mut b, &p("hc_attn_base.weight"), &[mix], next(), 0.05, 0.0);
        add_f32(&mut b, &p("hc_attn_scale.weight"), &[3], next(), 0.05, 0.5);
        add_f32(
            &mut b,
            &p("hc_ffn_fn.weight"),
            &[hc_width, mix],
            next(),
            0.03,
            0.0,
        );
        add_f32(&mut b, &p("hc_ffn_base.weight"), &[mix], next(), 0.05, 0.0);
        add_f32(&mut b, &p("hc_ffn_scale.weight"), &[3], next(), 0.05, 0.5);
        add_quant(
            &mut b,
            &p("attn_q_a.weight"),
            &[Q_HIDDEN, Q_Q_LORA],
            next(),
            q8,
            0.002,
        );
        add_quant(
            &mut b,
            &p("attn_kv.weight"),
            &[Q_HIDDEN, Q_HEAD_DIM],
            next(),
            q8,
            0.002,
        );
        add_f32(
            &mut b,
            &p("attn_q_a_norm.weight"),
            &[Q_Q_LORA],
            next(),
            0.05,
            1.0,
        );
        add_f32(
            &mut b,
            &p("attn_kv_a_norm.weight"),
            &[Q_HEAD_DIM],
            next(),
            0.05,
            1.0,
        );
        add_quant(
            &mut b,
            &p("attn_q_b.weight"),
            &[Q_Q_LORA, q_rows],
            next(),
            q5k,
            0.002,
        );
        add_quant(
            &mut b,
            &p("attn_output_a.weight"),
            &[group_dim, o_rows],
            next(),
            q5k,
            0.002,
        );
        let ob_ty = q8;
        add_quant(
            &mut b,
            &p("attn_output_b.weight"),
            &[o_rows, Q_HIDDEN],
            next(),
            ob_ty,
            0.002,
        );
        add_f32(
            &mut b,
            &p("attn_sinks.weight"),
            &[Q_HEADS],
            next(),
            0.3,
            0.0,
        );
        add_f32(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[Q_HIDDEN, Q_EXPERTS],
            next(),
            0.2,
            0.0,
        );
        add_f32(
            &mut b,
            &p("exp_probs_b.bias"),
            &[Q_EXPERTS],
            next(),
            0.05,
            0.0,
        );
        let gate_ty = if layer == 0 {
            GgmlType::IQ1_M
        } else {
            GgmlType::IQ2_XS
        };
        let down_ty = if layer == 0 {
            GgmlType::IQ2_XXS
        } else {
            GgmlType::IQ1_M
        };
        add_quant(
            &mut b,
            &p("ffn_gate_up_exps.weight"),
            &[Q_HIDDEN, 2 * Q_MOE_INTER, Q_EXPERTS],
            next(),
            gate_ty,
            0.002,
        );
        add_quant(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[Q_MOE_INTER, Q_HIDDEN, Q_EXPERTS],
            next(),
            down_ty,
            0.002,
        );
        add_quant(
            &mut b,
            &p("ffn_gate_shexp.weight"),
            &[Q_HIDDEN, Q_MOE_INTER],
            next(),
            q5k,
            0.002,
        );
        add_quant(
            &mut b,
            &p("ffn_up_shexp.weight"),
            &[Q_HIDDEN, Q_MOE_INTER],
            next(),
            q5k,
            0.002,
        );
        let sd_ty = q5k;
        add_quant(
            &mut b,
            &p("ffn_down_shexp.weight"),
            &[Q_MOE_INTER, Q_HIDDEN],
            next(),
            sd_ty,
            0.002,
        );
        if layer == 1 {
            add_f32(
                &mut b,
                &p("attn_compressor_kv.weight"),
                &[Q_HIDDEN, Q_HEAD_DIM],
                next(),
                0.03,
                0.0,
            );
            add_f32(
                &mut b,
                &p("attn_compressor_gate.weight"),
                &[Q_HIDDEN, Q_HEAD_DIM],
                next(),
                0.03,
                0.0,
            );
            add_f32(
                &mut b,
                &p("attn_compressor_norm.weight"),
                &[Q_HEAD_DIM],
                next(),
                0.05,
                1.0,
            );
            add_f32(
                &mut b,
                &p("indexer.attn_q_b.weight"),
                &[Q_Q_LORA, Q_INDEX_HEADS * Q_INDEX_HEAD_DIM],
                next(),
                0.03,
                0.0,
            );
            add_f32(
                &mut b,
                &p("indexer.proj.weight"),
                &[Q_HIDDEN, Q_INDEX_HEADS],
                next(),
                0.05,
                0.0,
            );
            add_f32(
                &mut b,
                &p("indexer.attn_k.weight"),
                &[Q_HEAD_DIM, Q_INDEX_HEAD_DIM],
                next(),
                0.03,
                0.0,
            );
            add_f32(
                &mut b,
                &p("indexer.k_norm.weight"),
                &[Q_INDEX_HEAD_DIM],
                next(),
                0.05,
                1.0,
            );
            let hash_in = (Q_ENGRAM_NGRAM - 1) * Q_ENGRAM_HEADS * Q_ENGRAM_HEAD_DIM;
            add_quant(
                &mut b,
                &p("engram_kv.weight"),
                &[hash_in, (Q_HC + 1) * Q_HIDDEN],
                next(),
                q5k,
                0.002,
            );
            add_f32(
                &mut b,
                &p("engram_gate.weight"),
                &[Q_HIDDEN, Q_HC],
                next(),
                0.05,
                0.0,
            );
        }
    }
    b.build().unwrap()
}

#[allow(dead_code)]
pub fn gpu_quant_gguf() -> GgufFile {
    GgufFile::from_bytes(gpu_quant_gguf_bytes()).unwrap()
}
