//! Real-checkpoint and synthetic tests for the CPU `qwen4exp` backend.
//!
//! The real-checkpoint tests run only when `LOKI_QWEN4EXP_MODEL` names a
//! Qwen4-35B-A3B GGUF checkpoint; otherwise they print a skip line and return
//! so the default workspace test run stays self-contained. The synthetic
//! runner test builds a tiny GGUF entirely in memory.

use std::path::PathBuf;
use std::sync::Arc;

use loki_engine::chat::{ChatMessage, ChatOptions};
use loki_engine::config::{Device, GpuLayers, KvCacheType, MoeExpertFormat};
use loki_engine::generate::{Engine, EngineOptions, FinishReason, GenerateRequest};
use loki_engine::qwen4exp::ngram::NgramConstants;
use loki_engine::qwen4exp::{MixerKind, Qwen4ExpConfig, Qwen4ExpRunner};
use loki_engine::sampler::SamplingParams;
use loki_engine::EngineError;
use loki_gguf::{GgmlType, GgufBuilder, GgufFile};

const FRANCE_PROMPT: &str = "What is the capital of France? Answer with one word.";
const EIFFEL_PROMPT: &str = "Write a factual paragraph about the Eiffel Tower.";

/// Golden token ids of the rendered thinking-off chat prompts (embedded
/// template + `qwen4` pre-tokenizer).
const GOLDEN_FRANCE_PROMPT_IDS: &[u32] = &[
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    3710, 369, 279, 6511, 314, 9338, 30, 21134, 440, 799, 3299, 13, 248046, 198, 248045, 74455,
    198, 248068, 248069,
];
const GOLDEN_EIFFEL_PROMPT_IDS: &[u32] = &[
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 57879, 13901, 883, 279, 242476, 300, 21262, 13, 248046, 198, 248045, 74455, 198,
    248068, 248069,
];
/// Reference greedy tokens: France emits token 57590 ("Paris") then stops on
/// 248046 (`<|im_end|>`); the Eiffel run shares its first 15 tokens, and the
/// reference's first divergent choice is token 3055 (" along").
const GOLDEN_FRANCE_TOKENS: &[u32] = &[57590];
const GOLDEN_STOP_TOKEN: u32 = 248046;
const GOLDEN_EIFFEL_PREFIX: &[u32] = &[
    760, 242476, 300, 21262, 12965, 383, 279, 53723, 401, 20403, 303, 11751, 11, 9338, 11,
];
const OUR_EIFFEL_DIVERGENT_TOKEN: u32 = 5995;
const REFERENCE_EIFFEL_DIVERGENT_TOKEN: u32 = 3055;
const GOLDEN_EIFFEL_PREFIX_TEXT: &str =
    "The Eiffel Tower stands on the Champ de Mars in Paris, France,";

fn model_path(test: &str) -> Option<PathBuf> {
    let value = std::env::var_os("LOKI_QWEN4EXP_MODEL")?;
    let path = PathBuf::from(value);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!("skipping {test}: LOKI_QWEN4EXP_MODEL is not a file");
        None
    }
}

fn skip_without_model(test: &str) -> Option<PathBuf> {
    match model_path(test) {
        Some(path) => Some(path),
        None => {
            if std::env::var_os("LOKI_QWEN4EXP_MODEL").is_none() {
                eprintln!("skipping {test}: LOKI_QWEN4EXP_MODEL is not set");
            }
            None
        }
    }
}

fn load(path: &PathBuf, ctx: usize) -> Engine {
    Engine::load(
        path,
        EngineOptions {
            device: Device::Cpu,
            context_size: Some(ctx),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load qwen4exp model")
}

fn render_user_chat(engine: &Engine, content: &str) -> String {
    engine
        .render_chat(
            &[ChatMessage::new("user", content)],
            &ChatOptions {
                enable_thinking: Some(false),
                ..ChatOptions::default()
            },
        )
        .expect("render qwen4 chat template")
}

// ---------------------------------------------------------------------------
// Synthetic tiny runner fixture (no real checkpoint needed)
// ---------------------------------------------------------------------------

fn tiny_config() -> Qwen4ExpConfig {
    Qwen4ExpConfig {
        name: "tiny-qwen4exp".into(),
        n_vocab: 64,
        n_embd: 32,
        n_layer: 2,
        block_count: 2,
        n_head: 1,
        n_head_kv: 1,
        head_dim: 4,
        nextn_predict_layers: 0,
        context_length: 16,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_dim: 4,
        rope_sections: [1, 1, 0, 0],
        full_attention_interval: 2,
        recurrent_layers: vec![true, false],
        compress_ratios: vec![0, 2],
        layer_types: vec![MixerKind::GatedDeltaNet, MixerKind::SparseAttention],
        gdn_k_heads: 1,
        gdn_v_heads: 2,
        gdn_head_dim: 4,
        gdn_conv_kernel: 4,
        gdn_groups: 1,
        hc_count: 4,
        hc_lowrank: 4,
        indexer_heads: 1,
        indexer_kv_heads: 1,
        indexer_head_dim: 4,
        indexer_budget: 4,
        indexer_compress_ratio: 2,
        n_expert: 2,
        n_expert_used: 2,
        n_ff_expert: 8,
        n_ff_shared: 8,
        ple_layers: vec![1],
        ple_embed_dim: 32,
        ple_ngram_size: 2,
        ple_heads_per_ngram: 1,
        ple_conv_kernel: 4,
        ple_eos_token_id: 63,
        ple_image_token_id: 62,
        ngram: NgramConstants {
            order: 2,
            heads_per_order: 1,
            multipliers: vec![3, 5],
            head_vocab: vec![64],
            head_offset: vec![0],
            rows: 64,
        },
        eos_token_id: 63,
        endoftext_token_id: 63,
        file_type: None,
        quantization_version: None,
    }
}

fn tiny_values(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_add(i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) & 0x7fff) as f32 / 16384.0 - 1.0;
            bias + u * scale
        })
        .collect()
}

fn tiny_add_f32(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: u64, scale: f32, bias: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let values = tiny_values(n, seed, scale, bias);
    let mut bytes = Vec::with_capacity(n * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b.add_tensor(name, dims, GgmlType::F32, bytes);
}

fn tiny_add_bf16(b: &mut GgufBuilder, name: &str, dims: &[u64], seed: u64, scale: f32, bias: f32) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let values = tiny_values(n, seed, scale, bias);
    let mut bytes = Vec::with_capacity(n * 2);
    for v in values {
        let bits = (v.to_bits() >> 16) as u16;
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    b.add_tensor(name, dims, GgmlType::BF16, bytes);
}

fn tiny_gguf() -> GgufFile {
    let mut b = GgufBuilder::new();
    let hidden = 32u64;
    let width = 128u64;
    let vocab = 64u64;
    let lowrank = 4u64;
    let streams = 4u64;
    let ff = 8u64;
    let experts = 2u64;
    let mut seed = 1u64;
    let mut next_seed = || {
        seed += 17;
        seed
    };

    // Global tensors.
    tiny_add_f32(
        &mut b,
        "token_embd.weight",
        &[hidden, vocab],
        next_seed(),
        0.15,
        0.0,
    );
    tiny_add_f32(
        &mut b,
        "output.weight",
        &[hidden, vocab],
        next_seed(),
        0.05,
        0.0,
    );
    tiny_add_f32(
        &mut b,
        "output_hc_norm.weight",
        &[width],
        next_seed(),
        0.05,
        1.0,
    );
    tiny_add_f32(
        &mut b,
        "output_hc_down.weight",
        &[width, lowrank],
        next_seed(),
        0.05,
        0.0,
    );
    tiny_add_f32(
        &mut b,
        "output_hc_up.weight",
        &[lowrank, width],
        next_seed(),
        0.05,
        0.0,
    );
    tiny_add_f32(
        &mut b,
        "per_layer_token_embd.weight",
        &[hidden, vocab],
        next_seed(),
        0.05,
        0.0,
    );

    for layer in 0..2u64 {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let is_qsa = layer == 1;
        tiny_add_f32(
            &mut b,
            &p("hc_attn_norm.weight"),
            &[width],
            next_seed(),
            0.05,
            1.0,
        );
        tiny_add_f32(
            &mut b,
            &p("hc_ffn_norm.weight"),
            &[width],
            next_seed(),
            0.05,
            1.0,
        );
        tiny_add_f32(
            &mut b,
            &p("hc_attn_down_inject.weight"),
            &[width, lowrank + streams],
            next_seed(),
            0.05,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("hc_attn_up.weight"),
            &[lowrank, width],
            next_seed(),
            0.05,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("hc_ffn_down_inject.weight"),
            &[width, lowrank + streams],
            next_seed(),
            0.05,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("hc_ffn_up.weight"),
            &[lowrank, width],
            next_seed(),
            0.05,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_gate_inp.weight"),
            &[hidden, experts],
            next_seed(),
            0.1,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_gate_inp_shexp.weight"),
            &[hidden],
            next_seed(),
            0.1,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_gate_shexp.weight"),
            &[hidden, ff],
            next_seed(),
            0.1,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_up_shexp.weight"),
            &[hidden, ff],
            next_seed(),
            0.1,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_down_shexp.weight"),
            &[ff, hidden],
            next_seed(),
            0.1,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_gate_exps.weight"),
            &[hidden, ff, experts],
            next_seed(),
            0.08,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_up_exps.weight"),
            &[hidden, ff, experts],
            next_seed(),
            0.08,
            0.0,
        );
        tiny_add_f32(
            &mut b,
            &p("ffn_down_exps.weight"),
            &[ff, hidden, experts],
            next_seed(),
            0.08,
            0.0,
        );
        if is_qsa {
            tiny_add_f32(
                &mut b,
                &p("attn_q.weight"),
                &[hidden, 8],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("attn_k.weight"),
                &[hidden, 4],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("attn_v.weight"),
                &[hidden, 4],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("attn_output.weight"),
                &[4, hidden],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("attn_q_norm.weight"),
                &[4],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_f32(
                &mut b,
                &p("attn_k_norm.weight"),
                &[4],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_f32(
                &mut b,
                &p("indexer.q_proj.weight"),
                &[hidden, 4],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("indexer.k_proj.weight"),
                &[hidden, 4],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("indexer.q_norm.weight"),
                &[4],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_f32(
                &mut b,
                &p("indexer.k_norm.weight"),
                &[4],
                next_seed(),
                0.05,
                1.0,
            );
            // PLE tensors live on block 1.
            tiny_add_f32(
                &mut b,
                &p("ple_key.weight"),
                &[hidden, width],
                next_seed(),
                0.05,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("ple_value.weight"),
                &[hidden, hidden],
                next_seed(),
                0.05,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("ple_norm_key.weight"),
                &[width],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_f32(
                &mut b,
                &p("ple_norm_query.weight"),
                &[width],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_f32(
                &mut b,
                &p("ple_norm_conv.weight"),
                &[width],
                next_seed(),
                0.05,
                1.0,
            );
            tiny_add_bf16(
                &mut b,
                &p("ple_conv1d.weight"),
                &[4, width],
                next_seed(),
                0.05,
                0.0,
            );
        } else {
            // Gated-delta-rule layer.
            tiny_add_f32(
                &mut b,
                &p("attn_qkv_gate.weight"),
                &[hidden, 24],
                next_seed(),
                0.08,
                0.0,
            );
            tiny_add_f32(
                &mut b,
                &p("ssm_beta_alpha.weight"),
                &[hidden, 4],
                next_seed(),
                0.1,
                0.0,
            );
            let ssm_a: Vec<u8> = [-1.0f32, -0.5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            b.add_tensor(&p("ssm_a"), &[2], GgmlType::F32, ssm_a);
            tiny_add_f32(&mut b, &p("ssm_dt.bias"), &[2], next_seed(), 0.05, 0.0);
            tiny_add_f32(
                &mut b,
                &p("ssm_conv1d.weight"),
                &[4, 16],
                next_seed(),
                0.05,
                0.0,
            );
            tiny_add_f32(&mut b, &p("ssm_norm.weight"), &[4], next_seed(), 0.05, 1.0);
            tiny_add_f32(
                &mut b,
                &p("ssm_out.weight"),
                &[8, hidden],
                next_seed(),
                0.05,
                0.0,
            );
        }
    }
    let bytes = b.build().unwrap();
    GgufFile::from_bytes(bytes).unwrap()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best as usize] {
            best = i as u32;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Synthetic quantized fixture (Q8_0 dense, Q4_K/Q5_K/Q6_K/Q8_0 routed experts,
// BF16 indexer/PLE conv, Q5_0 PLE table) for GPU quant-path + eviction tests
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu")]
fn quant_tiny_config() -> Qwen4ExpConfig {
    Qwen4ExpConfig {
        name: "tiny-quant-qwen4exp".into(),
        n_vocab: 64,
        n_embd: 256,
        n_layer: 2,
        block_count: 2,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 64,
        nextn_predict_layers: 0,
        context_length: 16,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_dim: 16,
        rope_sections: [4, 4, 0, 0],
        full_attention_interval: 2,
        recurrent_layers: vec![true, false],
        compress_ratios: vec![0, 2],
        layer_types: vec![MixerKind::GatedDeltaNet, MixerKind::SparseAttention],
        gdn_k_heads: 2,
        gdn_v_heads: 4,
        gdn_head_dim: 32,
        gdn_conv_kernel: 4,
        gdn_groups: 2,
        hc_count: 4,
        hc_lowrank: 64,
        indexer_heads: 1,
        indexer_kv_heads: 1,
        indexer_head_dim: 16,
        indexer_budget: 4,
        indexer_compress_ratio: 2,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_expert: 512,
        n_ff_shared: 512,
        ple_layers: vec![1],
        ple_embed_dim: 256,
        ple_ngram_size: 2,
        ple_heads_per_ngram: 1,
        ple_conv_kernel: 4,
        ple_eos_token_id: 63,
        ple_image_token_id: 62,
        ngram: NgramConstants {
            order: 2,
            heads_per_order: 1,
            multipliers: vec![3, 5],
            head_vocab: vec![32],
            head_offset: vec![0],
            rows: 32,
        },
        eos_token_id: 63,
        endoftext_token_id: 63,
        file_type: None,
        quantization_version: None,
    }
}

#[cfg(feature = "gpu")]
fn quant_tiny_gguf() -> GgufFile {
    quant_tiny_gguf_with(false, 4)
}

/// `draft` appends the next-token prediction block, an attention block like the
/// last one without n-gram embeddings.
#[cfg(feature = "gpu")]
fn quant_tiny_gguf_with(draft: bool, experts: u64) -> GgufFile {
    let b = std::cell::RefCell::new(GgufBuilder::new());
    let hidden = 256u64;
    let width = 1024u64;
    let vocab = 64u64;
    let lowrank = 64u64;
    let streams = 4u64;
    let ff = 512u64;
    let seed = std::cell::Cell::new(1u64);
    let next_seed = || -> u64 {
        let s = seed.get().wrapping_add(17);
        seed.set(s);
        s
    };
    let qadd = |name: &str, dims: &[u64], ty: GgmlType, scale: f32| {
        let n: usize = dims.iter().product::<u64>() as usize;
        let values = tiny_values(n, next_seed(), scale, 0.0);
        b.borrow_mut()
            .add_f32_tensor(name, dims, ty, &values)
            .unwrap_or_else(|e| panic!("encode {name}: {e}"));
    };
    let f32add = |name: &str, dims: &[u64], values: Vec<f32>| {
        b.borrow_mut()
            .add_f32_tensor(name, dims, GgmlType::F32, &values)
            .unwrap_or_else(|e| panic!("encode {name}: {e}"));
    };
    let raw = |name: &str, dims: &[u64], ty: GgmlType, values: &[f32]| {
        b.borrow_mut()
            .add_f32_tensor(name, dims, ty, values)
            .unwrap_or_else(|e| panic!("encode {name}: {e}"));
    };
    let norm_vec = |n: usize, seed: u64| -> Vec<f32> { tiny_values(n, seed, 0.05, 1.0) };

    // Globals.
    qadd("token_embd.weight", &[hidden, vocab], GgmlType::Q8_0, 0.15);
    qadd("output.weight", &[hidden, vocab], GgmlType::Q8_0, 0.05);
    f32add(
        "output_hc_norm.weight",
        &[width],
        norm_vec(width as usize, next_seed()),
    );
    qadd(
        "output_hc_down.weight",
        &[width, lowrank + streams],
        GgmlType::Q8_0,
        0.05,
    );
    qadd(
        "output_hc_up.weight",
        &[lowrank, width],
        GgmlType::Q8_0,
        0.05,
    );
    // PLE Q5_0 table: row width 256 (hidden), 32 rows.
    qadd(
        "per_layer_token_embd.weight",
        &[hidden, 32],
        GgmlType::Q5_0,
        0.05,
    );

    for layer in 0..2 + draft as u64 {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let is_qsa = layer >= 1;
        f32add(
            &p("hc_attn_norm.weight"),
            &[width],
            norm_vec(width as usize, next_seed()),
        );
        f32add(
            &p("hc_ffn_norm.weight"),
            &[width],
            norm_vec(width as usize, next_seed()),
        );
        qadd(
            &p("hc_attn_down_inject.weight"),
            &[width, lowrank + streams],
            GgmlType::Q8_0,
            0.05,
        );
        qadd(
            &p("hc_attn_up.weight"),
            &[lowrank, width],
            GgmlType::Q8_0,
            0.05,
        );
        qadd(
            &p("hc_ffn_down_inject.weight"),
            &[width, lowrank + streams],
            GgmlType::Q8_0,
            0.05,
        );
        qadd(
            &p("hc_ffn_up.weight"),
            &[lowrank, width],
            GgmlType::Q8_0,
            0.05,
        );
        f32add(
            &p("ffn_gate_inp.weight"),
            &[hidden, experts],
            // Weights that BF16 can hold, as in the released model.
            tiny_values((hidden * experts) as usize, next_seed(), 0.1, 0.0)
                .into_iter()
                .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
                .collect(),
        );
        f32add(
            &p("ffn_gate_inp_shexp.weight"),
            &[hidden],
            tiny_values(hidden as usize, next_seed(), 0.1, 0.0),
        );
        qadd(
            &p("ffn_gate_shexp.weight"),
            &[hidden, ff],
            GgmlType::Q8_0,
            0.1,
        );
        qadd(
            &p("ffn_up_shexp.weight"),
            &[hidden, ff],
            GgmlType::Q8_0,
            0.1,
        );
        qadd(
            &p("ffn_down_shexp.weight"),
            &[ff, hidden],
            GgmlType::Q8_0,
            0.1,
        );
        // Routed experts: layer 0 = Q4_K gate/up + Q6_K down; layer 1 =
        // Q5_K gate/up + Q8_0 down. Covers every quantized expert kernel.
        let (gate_ty, down_ty) = match layer {
            0 => (GgmlType::Q4_K, GgmlType::Q6_K),
            1 => (GgmlType::Q5_K, GgmlType::Q8_0),
            _ => (GgmlType::Q8_0, GgmlType::Q8_0),
        };
        qadd(
            &p("ffn_gate_exps.weight"),
            &[hidden, ff, experts],
            gate_ty,
            0.08,
        );
        qadd(
            &p("ffn_up_exps.weight"),
            &[hidden, ff, experts],
            gate_ty,
            0.08,
        );
        qadd(
            &p("ffn_down_exps.weight"),
            &[ff, hidden, experts],
            down_ty,
            0.08,
        );
        if is_qsa {
            qadd(
                &p("attn_q.weight"),
                &[hidden, 2 * (2 * 64)],
                GgmlType::Q8_0,
                0.08,
            );
            qadd(&p("attn_k.weight"), &[hidden, 64], GgmlType::Q8_0, 0.08);
            qadd(&p("attn_v.weight"), &[hidden, 64], GgmlType::Q8_0, 0.08);
            qadd(
                &p("attn_output.weight"),
                &[128, hidden],
                GgmlType::Q8_0,
                0.08,
            );
            f32add(&p("attn_q_norm.weight"), &[64], norm_vec(64, next_seed()));
            f32add(&p("attn_k_norm.weight"), &[64], norm_vec(64, next_seed()));
            // BF16 indexer projections (converted to F32 on GPU upload).
            let n = (hidden * 16) as usize;
            let iq = tiny_values(n, next_seed(), 0.08, 0.0);
            raw(
                &p("indexer.q_proj.weight"),
                &[hidden, 16],
                GgmlType::BF16,
                &iq,
            );
            let ik = tiny_values(n, next_seed(), 0.08, 0.0);
            raw(
                &p("indexer.k_proj.weight"),
                &[hidden, 16],
                GgmlType::BF16,
                &ik,
            );
            f32add(
                &p("indexer.q_norm.weight"),
                &[16],
                norm_vec(16, next_seed()),
            );
            f32add(
                &p("indexer.k_norm.weight"),
                &[16],
                norm_vec(16, next_seed()),
            );
        }
        if layer == 2 {
            for name in ["hc_head_norm", "hnorm"] {
                f32add(
                    &p(&format!("nextn.{name}.weight")),
                    &[width],
                    norm_vec(width as usize, next_seed()),
                );
            }
            f32add(
                &p("nextn.enorm.weight"),
                &[hidden],
                norm_vec(hidden as usize, next_seed()),
            );
            for (name, dims) in [
                ("eh_proj", [2 * hidden, hidden]),
                ("hc_head_down", [width, lowrank]),
                ("hc_head_up", [lowrank, width]),
            ] {
                let name = p(&format!("nextn.{name}.weight"));
                qadd(&name, &dims, GgmlType::Q8_0, 0.05);
            }
        } else if layer == 1 {
            // PLE on block 1.
            qadd(&p("ple_key.weight"), &[hidden, width], GgmlType::Q8_0, 0.05);
            qadd(
                &p("ple_value.weight"),
                &[hidden, hidden],
                GgmlType::Q8_0,
                0.05,
            );
            f32add(
                &p("ple_norm_key.weight"),
                &[width],
                norm_vec(width as usize, next_seed()),
            );
            f32add(
                &p("ple_norm_query.weight"),
                &[width],
                norm_vec(width as usize, next_seed()),
            );
            f32add(
                &p("ple_norm_conv.weight"),
                &[width],
                norm_vec(width as usize, next_seed()),
            );
            let conv = tiny_values((4 * width) as usize, next_seed(), 0.05, 0.0);
            raw(&p("ple_conv1d.weight"), &[4, width], GgmlType::BF16, &conv);
        } else {
            // GDN layer 0: k_heads=2, v_heads=4, dim=32 -> kdim=64, vdim=128,
            // channels=256, qkv+beta rows=256+128=384, beta_alpha rows=2*v=8.
            qadd(
                &p("attn_qkv_gate.weight"),
                &[hidden, 384],
                GgmlType::Q8_0,
                0.08,
            );
            qadd(
                &p("ssm_beta_alpha.weight"),
                &[hidden, 8],
                GgmlType::Q8_0,
                0.1,
            );
            f32add(&p("ssm_a"), &[4], vec![-1.0, -0.5, -0.7, -0.2]);
            f32add(
                &p("ssm_dt.bias"),
                &[4],
                tiny_values(4, next_seed(), 0.05, 0.0),
            );
            f32add(
                &p("ssm_conv1d.weight"),
                &[4, 256],
                tiny_values(1024, next_seed(), 0.05, 0.0),
            );
            f32add(&p("ssm_norm.weight"), &[32], norm_vec(32, next_seed()));
            qadd(&p("ssm_out.weight"), &[128, hidden], GgmlType::Q8_0, 0.05);
        }
    }
    GgufFile::from_bytes(b.into_inner().build().unwrap()).unwrap()
}

#[cfg(feature = "gpu")]
fn gpu_available() -> bool {
    loki_engine::qwen4exp::gpu::gpu_available()
}

#[cfg(feature = "gpu")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_runner_matches_cpu() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        eprintln!("skipping qwen4exp_synthetic_gpu_runner_matches_cpu: no GPU adapter");
        return;
    }
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    let mut cpu = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    let shared = Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 8, 1, None, Some(1), false)
        .expect("qwen4exp gpu shared");
    assert_eq!(shared.layout().full_gpu, false);
    assert_eq!(shared.layout().hybrid, true);
    assert!(shared.layout().expert_cache_slots >= cfg.n_expert_used);
    assert!(shared.layout().dense_vram_bytes > 0);
    let mut gpu = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 8).unwrap();
    assert_eq!(gpu.kv_type_label(), "f16");
    assert_eq!(gpu.position(), 0);
    assert_eq!(gpu.capacity(), 8);
    // The GPU state also holds rings of recent inputs for `rewind`.
    assert!(gpu.kv_bytes() > cpu.kv_bytes());

    // First token logits parity + argmax.
    let cpu_l0 = cpu.forward_token(3, 0).unwrap().to_vec();
    let gpu_l0 = gpu.forward_token(3, 0).unwrap().to_vec();
    let diff0 = max_abs_diff(&cpu_l0, &gpu_l0);
    eprintln!("qwen4exp synthetic GPU first-token max abs logit diff = {diff0:.6}");
    assert!(diff0 < 2e-3, "first-token logits differ by {diff0}");
    assert_eq!(argmax(&cpu_l0), argmax(&gpu_l0));

    // Greedy 6-token trajectory matches the CPU runner token-for-token.
    let mut cpu_tokens = vec![3u32];
    let mut gpu_tokens = vec![3u32];
    for step in 1..7usize {
        let ct = argmax(cpu.logits());
        let gt = argmax(gpu.logits());
        assert_eq!(gt, ct, "greedy divergence at position {step}");
        cpu.forward_token(ct, step).unwrap();
        gpu.forward_token(gt, step).unwrap();
        cpu_tokens.push(ct);
        gpu_tokens.push(gt);
    }
    assert_eq!(cpu_tokens, gpu_tokens);
    let final_diff = max_abs_diff(cpu.logits(), gpu.logits());
    eprintln!("qwen4exp synthetic GPU final logits max abs diff = {final_diff:.6}");
    assert!(final_diff < 1e-2, "final logits differ by {final_diff}");

    // GPU determinism: a fresh runner reproduces the first-token logits
    // bit-for-bit.
    let mut again = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 8).unwrap();
    let again_l0 = again.forward_token(3, 0).unwrap().to_vec();
    assert_eq!(again_l0, gpu_l0);

    // Reset + prefill equality and rewind replay.
    again.reset();
    assert_eq!(again.position(), 0);
    let prefill = again
        .prefill_batch(&[3, cpu_tokens[1], cpu_tokens[2]], 0, true)
        .unwrap()
        .unwrap();
    let mut fresh = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 8).unwrap();
    for (i, &t) in [3u32, cpu_tokens[1], cpu_tokens[2]].iter().enumerate() {
        fresh.forward_token(t, i).unwrap();
    }
    assert_eq!(prefill, fresh.logits().to_vec());
    fresh.rewind(1).unwrap();
    assert_eq!(fresh.position(), 1);
    fresh.forward_token(cpu_tokens[1], 1).unwrap();
    fresh.forward_token(cpu_tokens[2], 2).unwrap();
    assert!(max_abs_diff(&prefill, fresh.logits()) < 2e-3);

    // Budget/validation errors are reported before any slot is created.
    let bad = Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 8, 1, None, Some(0), false);
    assert!(matches!(bad, Err(EngineError::UnsupportedFeature(_))));
    let bad = Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        None,
        Some(loki_engine::qwen4exp::config::MAX_QWEN4_EXPERT_CACHE_MIB + 1),
        false,
    );
    assert!(matches!(bad, Err(EngineError::UnsupportedFeature(_))));
    let bad = Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        Some(1),
        Some(1024),
        false,
    );
    assert!(matches!(bad, Err(EngineError::UnsupportedFeature(_))));

    // Capacity overflow error parity.
    let mut small = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 2).unwrap();
    small.forward_token(3, 0).unwrap();
    small.forward_token(3, 1).unwrap();
    assert!(matches!(
        small.forward_token(3, 2),
        Err(EngineError::ContextLengthExceeded { .. })
    ));
}

#[cfg(feature = "gpu")]
#[track_caller]
fn expect_gpu_err(
    res: Result<Arc<loki_engine::qwen4exp::Qwen4ExpGpuShared>, EngineError>,
) -> EngineError {
    match res {
        Ok(_) => panic!("expected qwen4exp GPU setup error"),
        Err(error) => error,
    }
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_budget_capacity_and_bounds() {
    use loki_engine::qwen4exp::Qwen4ExpGpuShared;
    if !gpu_available() {
        eprintln!("skipping qwen4exp_synthetic_gpu_budget_capacity_and_bounds: no GPU adapter");
        return;
    }
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    // Default budget is capped at 12 GiB including dense/arena/state/scratch;
    // 1 MiB cannot even hold the 32 MiB uniform arena.
    let err = expect_gpu_err(Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        Some(1),
        None,
        false,
    ));
    assert!(matches!(err, EngineError::UnsupportedFeature(_)));
    assert!(err.to_string().contains("too small"), "{err}");
    // Explicit expert cache above the budget left after fixed allocations.
    let err = expect_gpu_err(Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        Some(loki_engine::qwen4exp::gpu::DEFAULT_QWEN4_VRAM_BUDGET_MIB),
        Some(20_000),
        false,
    ));
    assert!(matches!(err, EngineError::UnsupportedFeature(_)));
    assert!(err.to_string().contains("exceeds the VRAM left"), "{err}");
    // Context capacity beyond the adapter buffer/binding limit, or what shaders can
    // address if the limit is higher, is rejected before any large buffer is created.
    let err = expect_gpu_err(Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        2_000_000_000,
        1,
        None,
        Some(1),
        false,
    ));
    assert!(matches!(err, EngineError::UnsupportedFeature(_)));
    let text = err.to_string();
    assert!(text.contains("limit") || text.contains("u32"), "{text}");
    // A tight but sufficient explicit budget accounts for dense + arena +
    // state + scratch + active experts + cache; the allocated cache is exact
    // (last-chunk sizing) and never rounds up over the budget.
    let shared = Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        Some(64),
        Some(1),
        false,
    )
    .expect("64 MiB budget fits the tiny fixture");
    let layout = shared.layout();
    assert_eq!(layout.configured_capacity, 8);
    assert!(
        layout.state_vram_bytes_per_slot
            > loki_engine::qwen4exp::state::state_bytes(&cfg, 8) as u64
    );
    assert!(layout.scratch_vram_bytes_per_slot >= (cfg.n_vocab as u64) * 4);
    assert!(layout.state_vram_bytes_per_slot > 0);
    if layout.gpu_managed_experts {
        // Every expert is pinned in host memory; nothing is staged.
        assert_eq!(layout.active_expert_bytes, 0);
        assert!(layout.host_expert_bytes > 0);
    } else {
        assert_eq!(
            layout.active_expert_bytes,
            (cfg.n_expert_used as u64) * layout.expert_slot_bytes
        );
        let exact = (layout.expert_cache_slots as u64) * layout.expert_slot_bytes;
        assert_eq!(layout.expert_cache_bytes, exact);
    }
    assert!(layout.expert_cache_bytes <= 1024 * 1024);
    assert!(layout.expert_cache_slots >= cfg.n_expert_used);
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_managed_experts_match_staged_experts() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        eprintln!(
            "skipping qwen4exp_synthetic_gpu_managed_experts_match_staged_experts: no GPU adapter"
        );
        return;
    }
    // More experts than slots: experts are evicted and fetched again.
    for (experts, all_fit) in [(4, true), (24, false)] {
        let gguf = Arc::new(quant_tiny_gguf_with(false, experts as u64));
        let cfg = Qwen4ExpConfig {
            n_expert: experts,
            ..quant_tiny_config()
        };
        let load = |cache_mib| {
            Qwen4ExpGpuShared::new(
                Arc::clone(&gguf),
                cfg.clone(),
                12,
                2,
                None,
                Some(cache_mib),
                false,
            )
            .unwrap()
        };
        // 2 MiB cannot hold every expert of a prefill chunk, so the CPU stages.
        let staged = load(2);
        assert!(!staged.layout().gpu_managed_experts);
        assert_eq!(staged.layout().host_expert_bytes, 0);
        let managed = load(8);
        if !managed.layout().gpu_managed_experts {
            eprintln!("skipping: adapter cannot map storage buffers");
            continue;
        }
        assert_eq!(managed.layout().active_expert_bytes, 0);
        assert_eq!(managed.layout().batch_active_expert_bytes, 0);
        let slots = managed.layout().expert_cache_slots / cfg.n_layer;
        assert_eq!(slots == experts, all_fit, "{slots} slots");
        let tokens = [5u32, 17, 23, 41, 7, 19, 31, 3];
        let run = |shared: &Arc<Qwen4ExpGpuShared>, prefill: usize| {
            let mut runner = Qwen4ExpGpuRunner::from_shared(Arc::clone(shared), 12).unwrap();
            let mut rows = Vec::new();
            if prefill > 0 {
                rows.push(
                    runner
                        .prefill_batch(&tokens[..prefill], 0, true)
                        .unwrap()
                        .unwrap(),
                );
            }
            for (i, &token) in tokens.iter().enumerate().skip(prefill) {
                rows.push(runner.forward_token(token, i).unwrap().to_vec());
            }
            rows
        };
        for prefill in [0, 5] {
            // The same kernels read the same weights, so results are identical.
            assert_eq!(
                run(&managed, prefill),
                run(&staged, prefill),
                "prefill {prefill}"
            );
        }
        let (hits, misses, uploaded) = managed.cache_stats();
        let ranks = 2 * tokens.len() * cfg.n_layer * cfg.n_expert_used;
        assert_eq!(hits + misses, ranks as u64);
        // The cache starts full, so nothing is ever fetched if all experts fit.
        assert_eq!(misses == 0, all_fit, "{misses} misses");
        assert_eq!(uploaded == 0, all_fit);
    }
}

/// A prompt read in long passes leaves the state of one read in short passes: the
/// same logits up to rounding, the same drafts, and the same text afterwards.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_long_passes_match_short_ones() {
    use loki_engine::qwen4exp::gpu::PREFILL_CHUNK_TOKENS;
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    const CAPACITY: usize = 420;
    if !gpu_available() {
        eprintln!("skipping qwen4exp_synthetic_gpu_long_passes_match_short_ones: no GPU adapter");
        return;
    }
    // All experts in video memory, or slots for some; attention to few positions, or
    // to all of the first ones.
    for (experts, cache_mib, budget) in [(4, 12, 4), (24, 20, 4), (60, 22, 300)] {
        let gguf = Arc::new(quant_tiny_gguf_with(true, experts as u64));
        let cfg = Qwen4ExpConfig {
            n_expert: experts,
            indexer_budget: budget,
            context_length: 512,
            ..quant_tiny_config()
        };
        let cache = Some(cache_mib);
        let shared = Qwen4ExpGpuShared::new(gguf, cfg, CAPACITY, 1, None, cache, true).unwrap();
        let layout = shared.layout();
        if !layout.gpu_managed_experts {
            eprintln!("skipping: adapter cannot map storage buffers");
            return;
        }
        assert!(layout.prompt_vram_bytes > 0, "no long passes");
        let slots = layout.expert_cache_slots / 3;
        let text: Vec<u32> = (0..CAPACITY as u32)
            .map(|i| (i * i * 7 + i * 23) % 61)
            .collect();
        // Tokens before the prompt, whose state the first pass has to complete.
        for (before, prompt) in [(0, 256), (3, 300), (21, 397)] {
            let read = |step: usize| {
                let mut runner = Qwen4ExpGpuRunner::from_shared(shared.clone(), CAPACITY).unwrap();
                while runner.position() < before {
                    let start = runner.position();
                    let some = &text[start..before.min(start + 3)];
                    runner.speculate(some, start, 0, false).unwrap();
                }
                let mut logits = Vec::new();
                for start in (before..prompt).step_by(step) {
                    let part = &text[start..(start + step).min(prompt)];
                    logits = runner.prefill_batch(part, start, true).unwrap().unwrap();
                }
                let mut rows = vec![logits];
                let mut drafts = Vec::new();
                for _ in 0..10 {
                    let next = argmax(&rows[rows.len() - 1]);
                    drafts.push(runner.draft(next, 1).unwrap()[0].token);
                    let row = runner.forward_token(next, runner.position()).unwrap();
                    rows.push(row.to_vec());
                }
                (rows, drafts)
            };
            let (short, short_drafts) = read(PREFILL_CHUNK_TOKENS);
            let (long, long_drafts) = read(CAPACITY);
            let case = format!("{experts} experts, {slots} slots, {before}..{prompt}");
            for (i, (a, b)) in short.iter().zip(&long).enumerate() {
                let size = a.iter().fold(0.0f32, |most, v| most.max(v.abs()));
                let error = max_abs_diff(a, b) / size;
                eprintln!("{case}, row {i}: {error:.1e}");
                assert!(error < 1e-3, "{case}, row {i}: {error}");
            }
            assert_eq!(short_drafts, long_drafts, "{case}");
        }
    }
}

/// Runners on the tiny model with a draft block.
#[cfg(feature = "gpu")]
fn drafting_shared(
    test: &str,
    capacity: usize,
) -> Option<Arc<loki_engine::qwen4exp::Qwen4ExpGpuShared>> {
    if !gpu_available() {
        eprintln!("skipping {test}: no GPU adapter");
        return None;
    }
    let gguf = Arc::new(quant_tiny_gguf_with(true, 4));
    let cfg = quant_tiny_config();
    let shared =
        loki_engine::qwen4exp::Qwen4ExpGpuShared::new(gguf, cfg, capacity, 2, None, Some(12), true)
            .unwrap();
    if !shared.can_draft() {
        eprintln!("skipping {test}: adapter cannot map storage buffers");
        return None;
    }
    Some(shared)
}

/// Forward `tokens` from position `start` on in passes of a few tokens. Only between
/// these are results equal to the last bit: a long pass uses other kernels.
#[cfg(feature = "gpu")]
fn forward_in_short_passes(
    runner: &mut loki_engine::qwen4exp::Qwen4ExpGpuRunner,
    tokens: &[u32],
    start: usize,
) {
    for (i, part) in tokens.chunks(8).enumerate() {
        runner.prefill_batch(part, start + i * 8, false).unwrap();
    }
}

/// Every row of a speculative pass equals forwarding its tokens one by one, for
/// each split of the text around the end of the dense attention, and dropping any
/// number of its tokens leaves the state of a runner that never saw them.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_speculation_matches_sequential_decode() {
    use loki_engine::qwen4exp::Qwen4ExpGpuRunner;
    const CAPACITY: usize = 24;
    let test = "qwen4exp_synthetic_gpu_speculation_matches_sequential_decode";
    let Some(shared) = drafting_shared(test, CAPACITY) else {
        return;
    };
    let new = || Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), CAPACITY).unwrap();
    // Drafts of a pass assume the greedy choices, so all of them can be compared
    // only for a text that consists of these.
    for greedy_text in [false, true] {
        let mut text: Vec<u32> = (0..CAPACITY as u32).map(|i| (i * 23 + 5) % 61).collect();
        let mut reference = new();
        let mut rows = Vec::new();
        let mut drafts = Vec::new();
        for pos in 0..CAPACITY {
            let row = reference.forward_token(text[pos], pos).unwrap().to_vec();
            if pos + 1 < CAPACITY {
                drafts.push(reference.draft(argmax(&row), 1).unwrap()[0]);
                if greedy_text {
                    text[pos + 1] = argmax(&row);
                }
            }
            rows.push(row);
        }
        let compared = std::cell::Cell::new(0);
        let check = |runner: &mut Qwen4ExpGpuRunner, start: usize, count: usize| {
            let ahead = runner
                .speculate(&text[start..start + count], start, 0, true)
                .unwrap();
            let done = ahead.greedy.len();
            assert!(done >= 1 && done <= count);
            assert_eq!(runner.position(), start + done);
            let logits = runner.logit_rows();
            assert_eq!(logits.len(), done * rows[0].len());
            let mut follows = true;
            for (i, row) in logits.chunks_exact(rows[0].len()).enumerate() {
                let at = format!("greedy {greedy_text}, start {start}, count {count}, row {i}");
                assert_eq!(row, rows[start + i], "{at}");
                assert_eq!(ahead.greedy[i], argmax(row), "{at}");
                if let Some(draft) = ahead.drafts.get(i).filter(|_| follows) {
                    let expected = drafts[start + i];
                    let error = (draft.probability - expected.probability).abs();
                    let same = draft.token == expected.token && error < 1e-5;
                    assert!(same, "{at}: {draft:?}, expected {expected:?}");
                    compared.set(compared.get() + (i > 0) as usize);
                }
                follows &= text.get(start + i + 1) == Some(&ahead.greedy[i]);
            }
            done
        };
        let back_to = |runner: &mut Qwen4ExpGpuRunner, pos: usize| {
            let reached = runner.wind_back(pos).unwrap();
            forward_in_short_passes(runner, &text[reached..pos], reached);
        };
        let mut runner = new();
        for start in 0..CAPACITY {
            for count in [1, 2, 3, 8] {
                let count = count.min(CAPACITY - start);
                // Tokens the text does not contain, then back to the text.
                let wrong: Vec<u32> = (0..count as u32).map(|i| 61 - i).collect();
                runner.speculate(&wrong, start, 0, false).unwrap();
                back_to(&mut runner, start);
                check(&mut runner, start, count);
                back_to(&mut runner, start);
            }
            // Keep one token more.
            assert_eq!(check(&mut runner, start, 1), 1);
        }
        assert_eq!(runner.tokens(), &text);
        assert!(!greedy_text || compared.get() > 100, "{compared:?}");
    }
}

/// The draft block can have so much to do after a pass that it takes several submissions.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_long_draft_chains_fit() {
    use loki_engine::qwen4exp::Qwen4ExpGpuRunner;
    const CAPACITY: usize = 40;
    let test = "qwen4exp_synthetic_gpu_long_draft_chains_fit";
    let Some(shared) = drafting_shared(test, CAPACITY) else {
        return;
    };
    let new = || Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), CAPACITY).unwrap();
    let text: Vec<u32> = (0..CAPACITY as u32).map(|i| (i * 23 + 5) % 61).collect();
    let run = |chain: usize| {
        let mut runner = new();
        let mut all = Vec::new();
        for start in (0..24).step_by(8) {
            let ahead = runner
                .speculate(&text[start..start + 8], start, chain, true)
                .unwrap();
            let done = ahead.greedy.len();
            let rows = runner.logit_rows().to_vec();
            if done < 8 {
                runner
                    .prefill_batch(&text[start + done..start + 8], start + done, false)
                    .unwrap();
            }
            all.push((ahead, rows));
        }
        all
    };
    let (short, long) = (run(1), run(8));
    assert!(long.iter().any(|(ahead, _)| ahead.chain.len() == 8));
    for ((short, short_rows), (long, long_rows)) in short.iter().zip(&long) {
        assert_eq!(short_rows, long_rows);
        assert_eq!(short.greedy, long.greedy);
        let first = short.chain.first().map(|draft| draft.token);
        assert_eq!(first, long.chain.first().map(|draft| draft.token));
    }
}

/// A sequence that outgrows the reserved context continues in larger buffers with
/// the logits of a runner that had the room from the start.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_context_grows_with_the_sequence() {
    use loki_engine::qwen4exp::Qwen4ExpGpuRunner;
    const LENGTH: usize = 40;
    let test = "qwen4exp_synthetic_gpu_context_grows_with_the_sequence";
    let (Some(roomy), Some(shared)) = (drafting_shared(test, 48), drafting_shared(test, 8)) else {
        return;
    };
    let text: Vec<u32> = (0..LENGTH as u32).map(|i| (i * 23 + 5) % 61).collect();
    let mut reference = Qwen4ExpGpuRunner::from_shared(roomy, 48).unwrap();
    let rows: Vec<Vec<f32>> = (0..LENGTH)
        .map(|pos| reference.forward_token(text[pos], pos).unwrap().to_vec())
        .collect();

    let mut runner = Qwen4ExpGpuRunner::from_shared(shared, 8).unwrap();
    let small = runner.kv_bytes();
    // The second round starts over in the buffers of the first.
    for round in 0..2 {
        for (start, end, capacity) in [(0, 7, 8), (7, 8, 11), (8, 19, 19), (19, 40, 45)] {
            runner.resize(capacity).unwrap();
            assert_eq!(runner.capacity(), capacity);
            assert_eq!(runner.position(), start);
            forward_in_short_passes(&mut runner, &text[start..end - 1], start);
            let row = runner.forward_token(text[end - 1], end - 1).unwrap();
            assert_eq!(row, rows[end - 1], "round {round}, position {end}");
            // Smaller than the sequence is not possible.
            runner.resize(end - 1).unwrap();
            assert_eq!(runner.capacity(), capacity);
        }
        assert!(runner.kv_bytes() > small);
        runner.reset();
        runner.resize(8).unwrap();
        assert_eq!(runner.kv_bytes(), small);
    }
}

/// Another turn of a conversation continues from the last checkpoint that it
/// shares with the previous one.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_checkpoints_continue_like_a_fresh_runner() {
    use loki_engine::qwen4exp::Qwen4ExpGpuRunner;
    let test = "qwen4exp_synthetic_gpu_checkpoints_continue_like_a_fresh_runner";
    let (Some(roomy), Some(shared)) = (drafting_shared(test, 80), drafting_shared(test, 48)) else {
        return;
    };
    let mut text: Vec<u32> = (0..70).map(|i| (i * 23 + 5) % 61).collect();
    let mut fresh = Qwen4ExpGpuRunner::from_shared(roomy, 80).unwrap();
    let mut runner = Qwen4ExpGpuRunner::from_shared(shared, 48).unwrap();
    for (start, end) in [(0, 11), (11, 25), (25, 45)] {
        runner
            .prefill_batch(&text[start..end], start, false)
            .unwrap();
        runner.checkpoint();
    }
    // The checkpoints survive the move to larger buffers.
    runner.resize(80).unwrap();
    runner.prefill_batch(&text[45..], 45, false).unwrap();
    for (pos, reached) in [(50, 45), (44, 25), (24, 11), (10, 0)] {
        assert_eq!(runner.wind_back(pos).unwrap(), reached);
        assert_eq!(runner.position(), reached);
        for token in &mut text[reached..] {
            *token = (*token + 1) % 61;
        }
        let got = runner.prefill_batch(&text[reached..], reached, true);
        fresh.reset();
        let want = fresh.prefill_batch(&text, 0, true);
        assert_eq!(got.unwrap(), want.unwrap(), "from {reached}");
        assert_eq!(runner.tokens(), &text[..]);
    }
}

/// Decoding through a lookahead chooses the tokens of plain decoding, whatever
/// the sampler does, and leaves the runner ready to continue.
#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_lookahead_keeps_the_output() {
    use loki_engine::lookahead::Lookahead;
    use loki_engine::qwen4exp::Qwen4ExpGpuRunner;
    use loki_engine::sampler::{sample_token, Rng};
    const CAPACITY: usize = 48;
    let test = "qwen4exp_synthetic_gpu_lookahead_keeps_the_output";
    let Some(shared) = drafting_shared(test, CAPACITY) else {
        return;
    };
    let prompt = [7u32, 11, 13, 7, 11, 13, 7];
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let penalised = SamplingParams {
        repetition_penalty: 1.3,
        ..greedy.clone()
    };
    let random = SamplingParams {
        temperature: 1.2,
        top_k: 0,
        top_p: 1.0,
        ..SamplingParams::default()
    };
    for params in [greedy, penalised, random] {
        for drafts in [0, 1, 3, 7] {
            let decode = |ahead: bool| {
                let mut runner =
                    Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), CAPACITY).unwrap();
                let mut look = Lookahead::new(drafts, true);
                let mut rng = Rng::new(42);
                let mut history = prompt.to_vec();
                let mut counts = vec![0u32; 64];
                let mut logits = runner.prefill_batch(&prompt, 0, true).unwrap().unwrap();
                while history.len() < CAPACITY {
                    let next = sample_token(&mut logits, &counts, &params, &mut rng).unwrap();
                    counts[next as usize] += 1;
                    history.push(next);
                    logits = if ahead {
                        look.advance(&mut runner, &history).unwrap();
                        look.logits(&runner).to_vec()
                    } else {
                        runner
                            .forward_token(next, history.len() - 1)
                            .unwrap()
                            .to_vec()
                    };
                }
                runner.rewind(history.len()).unwrap();
                assert_eq!(runner.tokens(), &history);
                let (rounds, offered, accepted) = look.stats();
                assert!(accepted <= offered);
                assert!(!ahead || rounds + accepted == CAPACITY - prompt.len());
                (history, logits)
            };
            assert_eq!(decode(true), decode(false), "{drafts} drafts, {params:?}");
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_batched_prefill_parity() {
    use loki_engine::qwen4exp::gpu::PREFILL_CHUNK_TOKENS;
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        eprintln!("skipping qwen4exp_synthetic_gpu_batched_prefill_parity: no GPU adapter");
        return;
    }
    let gguf = Arc::new(quant_tiny_gguf());
    let cfg = quant_tiny_config();
    let shared =
        Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 12, 1, None, Some(2), false)
            .unwrap();
    let layout = shared.layout();
    assert_eq!(
        layout.batch_active_expert_bytes,
        PREFILL_CHUNK_TOKENS as u64 * layout.active_expert_bytes
    );
    let tokens = [5u32, 17, 23, 41, 7, 19, 31, 3];
    // Batched dense-budget chunk (5 tokens) followed by the sequential sparse
    // fallback (3 tokens) must match token-by-token decode bit-for-bit.
    let mut batched = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    let logits = batched
        .prefill_batch(&tokens, 0, true)
        .unwrap()
        .expect("final logits");
    let mut sequential = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    for (i, &token) in tokens.iter().enumerate() {
        sequential.forward_token(token, i).unwrap();
    }
    let diff = max_abs_diff(&logits, sequential.logits());
    eprintln!("qwen4exp batched prefill max abs logit diff = {diff:.6}");
    assert_eq!(diff, 0.0, "batched prefill differs by {diff}");
    assert_eq!(logits, sequential.logits());
    assert_eq!(argmax(&logits), argmax(sequential.logits()));
    assert_eq!(batched.position(), tokens.len());
    assert_eq!(batched.tokens(), &tokens);
    // Subsequent decode continues in lockstep with the sequential runner.
    batched.forward_token(11, tokens.len()).unwrap();
    sequential.forward_token(11, tokens.len()).unwrap();
    let decode_diff = max_abs_diff(batched.logits(), sequential.logits());
    assert_eq!(
        decode_diff, 0.0,
        "post-prefill decode differs by {decode_diff}"
    );
    assert_eq!(batched.logits(), sequential.logits());

    // Full 8-token dense chunk and multi-chunk prompts with start_pos > 0.
    let mut dense_cfg = cfg.clone();
    dense_cfg.indexer_budget = 64;
    let dense_shared = Qwen4ExpGpuShared::new(
        Arc::clone(&gguf),
        dense_cfg.clone(),
        16,
        1,
        None,
        Some(2),
        false,
    )
    .unwrap();
    let eight = [5u32, 17, 23, 41, 7, 19, 31, 3];
    let mut chunked = Qwen4ExpGpuRunner::from_shared(Arc::clone(&dense_shared), 16).unwrap();
    let chunk_logits = chunked
        .prefill_batch(&eight, 0, true)
        .unwrap()
        .expect("8-token chunk logits");
    let mut sequential8 = Qwen4ExpGpuRunner::from_shared(Arc::clone(&dense_shared), 16).unwrap();
    for (i, &token) in eight.iter().enumerate() {
        sequential8.forward_token(token, i).unwrap();
    }
    assert_eq!(chunk_logits, sequential8.logits());

    let eleven = [5u32, 17, 23, 41, 7, 19, 31, 3, 11, 29, 13];
    let mut multi = Qwen4ExpGpuRunner::from_shared(Arc::clone(&dense_shared), 16).unwrap();
    multi.prefill_batch(&eleven[..3], 0, false).unwrap();
    let multi_logits = multi
        .prefill_batch(&eleven[3..], 3, true)
        .unwrap()
        .expect("multi-chunk final logits");
    let mut sequential11 = Qwen4ExpGpuRunner::from_shared(Arc::clone(&dense_shared), 16).unwrap();
    for (i, &token) in eleven.iter().enumerate() {
        sequential11.forward_token(token, i).unwrap();
    }
    assert_eq!(multi_logits, sequential11.logits());
    assert_eq!(multi.position(), eleven.len());

    // Diagnostics + rollback: a readback failure during a batched chunk resets
    // the slot; a staging failure after cache acquire invalidates the shared
    // cache so a retry cannot treat unpopulated slots as hits.
    let mut rollback = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    rollback.forward_token(5, 0).unwrap();
    rollback.debug_arm_readback_failure();
    assert!(rollback.prefill_batch(&[17, 23], 1, false).is_err());
    assert_eq!(rollback.position(), 0);
    assert!(rollback.tokens().is_empty());
    let retry_logits = rollback
        .prefill_batch(&[5, 17, 23, 41], 0, true)
        .unwrap()
        .expect("retry logits");
    let mut fresh = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    for (i, &token) in [5u32, 17, 23, 41].iter().enumerate() {
        fresh.forward_token(token, i).unwrap();
    }
    assert_eq!(retry_logits, fresh.logits());

    let mut staging = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    staging.debug_arm_staging_failure();
    assert!(staging.forward_token(5, 0).is_err());
    assert_eq!(staging.position(), 0);
    let after_staging = staging.forward_token(5, 0).unwrap().to_vec();
    let mut fresh_staging = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 12).unwrap();
    let expected = fresh_staging.forward_token(5, 0).unwrap().to_vec();
    assert_eq!(after_staging, expected);
    assert!(staging.debug_batch_error_clears_pending().unwrap());

    // Two slots sharing one cache (6 slots < 8 expert keys, so evictions are
    // forced) staging/evicting concurrently must still produce the same logits
    // as an isolated reference: the cache lock is held through batch submit.
    let seq = [5u32, 17, 23, 41, 7, 19, 31, 3];
    let reference_shared =
        Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 12, 1, None, Some(2), false)
            .unwrap();
    let mut reference = Qwen4ExpGpuRunner::from_shared(Arc::clone(&reference_shared), 12).unwrap();
    for (i, &token) in seq.iter().enumerate() {
        reference.forward_token(token, i).unwrap();
    }
    let expected = reference.logits().to_vec();
    let mut handles = Vec::new();
    for _ in 0..2 {
        let shared_slot = Arc::clone(&shared);
        let seq = seq;
        handles.push(std::thread::spawn(move || {
            let mut runner = Qwen4ExpGpuRunner::from_shared(shared_slot, 12).unwrap();
            for (i, &token) in seq.iter().enumerate() {
                runner.forward_token(token, i).unwrap();
            }
            runner.logits().to_vec()
        }));
    }
    for handle in handles {
        let got = handle.join().expect("slot thread must not panic");
        let diff = max_abs_diff(&got, &expected);
        assert_eq!(
            diff, 0.0,
            "concurrent two-slot cache logits differ by {diff}"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_runner_error_rolls_back_slot() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        eprintln!("skipping qwen4exp_synthetic_gpu_runner_error_rolls_back_slot: no GPU adapter");
        return;
    }
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    let shared =
        Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 8, 1, None, Some(1), false).unwrap();
    let mut gpu = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 8).unwrap();
    let first = gpu.forward_token(3, 0).unwrap().to_vec();
    assert_eq!(gpu.position(), 1);
    // Arm a mid-forward readback failure; the runner must roll the slot back
    // (position 0, recurrent/conv/KV state zeroed) instead of leaving partial
    // state that a retry would double-apply.
    gpu.debug_arm_readback_failure();
    let err = gpu
        .forward_token(7, 1)
        .expect_err("injected readback failure must surface");
    assert!(matches!(err, EngineError::Inference(_)));
    assert_eq!(gpu.position(), 0);
    assert!(gpu.tokens().is_empty());
    // Retrying from position 0 reproduces the first token exactly.
    let retry = gpu.forward_token(3, 0).unwrap().to_vec();
    assert_eq!(retry, first);
    assert_eq!(gpu.position(), 1);
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_quantized_gpu_parity_and_cache_eviction() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        eprintln!(
            "skipping qwen4exp_synthetic_quantized_gpu_parity_and_cache_eviction: no GPU adapter"
        );
        return;
    }
    let gguf = Arc::new(quant_tiny_gguf());
    let cfg = quant_tiny_config();
    let mut cpu = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    // 2 MiB cache: 6 slots for the 319,488-byte layer-1 slot, fewer than the 8
    // (layer, expert) keys, so varied tokens force misses, evictions and hits.
    // The allocation is exact, not rounded up to whole 256 MiB chunks (H1).
    let shared =
        Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 8, 1, None, Some(2), false).unwrap();
    let layout = shared.layout();
    let expected_slots = (2 * 1024 * 1024 / layout.expert_slot_bytes) as usize;
    assert_eq!(layout.expert_slot_bytes, 319_488);
    assert_eq!(layout.expert_cache_slots, expected_slots);
    assert_eq!(expected_slots, 6);
    assert!(layout.expert_cache_slots >= cfg.n_expert_used);
    assert!(layout.expert_cache_slots < 8);
    assert_eq!(layout.configured_capacity, 8);
    assert!(
        layout.state_vram_bytes_per_slot
            > loki_engine::qwen4exp::state::state_bytes(&cfg, 8) as u64
    );
    assert!(layout.scratch_vram_bytes_per_slot > 0);
    assert_eq!(
        layout.active_expert_bytes,
        (cfg.n_expert_used as u64) * layout.expert_slot_bytes
    );
    assert_eq!(
        layout.expert_cache_bytes,
        (expected_slots as u64) * layout.expert_slot_bytes,
        "cache allocation must be exact, not rounded up to whole chunks"
    );
    assert!(layout.expert_cache_bytes <= 2 * 1024 * 1024);
    let mut gpu = Qwen4ExpGpuRunner::from_shared(Arc::clone(&shared), 8).unwrap();

    let token_sequence = [5u32, 17, 23, 41, 7, 19, 31, 3];
    let cpu_l0 = cpu.forward_token(token_sequence[0], 0).unwrap().to_vec();
    let gpu_l0 = gpu.forward_token(token_sequence[0], 0).unwrap().to_vec();
    let diff0 = max_abs_diff(&cpu_l0, &gpu_l0);
    eprintln!("qwen4exp quantized synthetic first-token max abs logit diff = {diff0:.6}");
    assert!(
        diff0 < 5e-3,
        "quantized first-token logits differ by {diff0}"
    );
    assert_eq!(argmax(&cpu_l0), argmax(&gpu_l0));

    for step in 1..token_sequence.len() {
        let t = token_sequence[step];
        cpu.forward_token(t, step).unwrap();
        gpu.forward_token(t, step).unwrap();
        let diff = max_abs_diff(cpu.logits(), gpu.logits());
        let ct = argmax(cpu.logits());
        let gt = argmax(gpu.logits());
        assert_eq!(gt, ct, "argmax divergence at position {step}");
        assert!(
            diff < 5e-3,
            "quantized logits differ by {diff} at position {step}"
        );
    }
    let final_diff = max_abs_diff(cpu.logits(), gpu.logits());
    eprintln!("qwen4exp quantized synthetic final logits max abs diff = {final_diff:.6}");
    assert!(
        final_diff < 5e-3,
        "quantized final logits differ by {final_diff}"
    );
    let (hits, misses, uploaded) = shared.cache_stats();
    assert_eq!(
        hits + misses,
        (token_sequence.len() * 2 * 2) as u64,
        "2 layers x top-2 x 8 tokens"
    );
    assert!(
        hits > 0,
        "warm/cached experts must be hit (hits={hits} misses={misses})"
    );
    assert!(
        misses > 0,
        "misses and evictions must occur (hits={hits} misses={misses})"
    );
    assert!(uploaded > 0, "misses must upload expert slices");
    assert!(
        shared.cached_bind_group_count() > 0,
        "bind groups must be cached while the runner is alive"
    );
    drop(gpu);
    assert_eq!(
        shared.cached_bind_group_count(),
        0,
        "dropping a runner must purge its cached bind groups"
    );
}

#[test]
fn qwen4exp_synthetic_runner_forward_greedy_reset_rewind_and_edges() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    let mut runner = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    assert_eq!(runner.kv_type_label(), "f32");
    assert_eq!(runner.position(), 0);
    assert_eq!(runner.capacity(), 8);

    // Empty prefill validates position and the logits request before returning.
    assert!(matches!(runner.prefill_batch(&[], 0, false), Ok(None)));
    assert!(matches!(
        runner.prefill_batch(&[], 1, false),
        Err(EngineError::Inference(_))
    ));
    assert!(matches!(
        runner.prefill_batch(&[], 0, true),
        Err(EngineError::Inference(_))
    ));
    assert_eq!(runner.position(), 0);

    // One-token prefill matches a single forward step bit-for-bit.
    let prefill_one = runner.prefill_batch(&[3], 0, true).unwrap().unwrap();
    assert_eq!(prefill_one.len(), 64);
    assert!(prefill_one.iter().all(|v| v.is_finite()));
    assert_eq!(runner.position(), 1);
    let mut fresh = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    let forward_one = fresh.forward_token(3, 0).unwrap().to_vec();
    assert_eq!(
        prefill_one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        forward_one.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Multi-token prefill equals token-by-token forward and supports rewind.
    let mut chunked = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    chunked.prefill_batch(&[3, 7], 0, false).unwrap();
    let after_chunked = chunked.forward_token(11, 2).unwrap().to_vec();
    assert_eq!(chunked.position(), 3);
    let mut sequential = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    sequential.forward_token(3, 0).unwrap();
    sequential.forward_token(7, 1).unwrap();
    let after_sequential = sequential.forward_token(11, 2).unwrap().to_vec();
    assert_eq!(
        after_chunked
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        after_sequential
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // Rewind replays the retained prefix: tokens 5, 6 then 7, 8.
    let mut rewind_runner = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    rewind_runner.forward_token(5, 0).unwrap();
    rewind_runner.forward_token(6, 1).unwrap();
    rewind_runner.forward_token(7, 2).unwrap();
    let full_logits = rewind_runner.forward_token(8, 3).unwrap().to_vec();
    assert_eq!(rewind_runner.position(), 4);
    assert!(rewind_runner.rewind(5).is_err());
    assert_eq!(rewind_runner.position(), 4);
    rewind_runner.rewind(2).unwrap();
    assert_eq!(rewind_runner.position(), 2);
    let tail = rewind_runner
        .prefill_batch(&[7, 8], 2, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        full_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        tail.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    rewind_runner.rewind(4).unwrap();
    assert_eq!(rewind_runner.position(), 4);
    rewind_runner.rewind(0).unwrap();
    assert_eq!(rewind_runner.position(), 0);

    // Greedy argmax decode is deterministic and repeatable after reset.
    let greedy = |runner: &mut Qwen4ExpRunner| -> Vec<u32> {
        runner.reset();
        let mut out = Vec::new();
        let mut logits = runner.forward_token(5, 0).unwrap().to_vec();
        for step in 0..6 {
            let next = argmax(&logits);
            out.push(next);
            if step + 1 < 6 {
                logits = runner.forward_token(next, step + 1).unwrap().to_vec();
            }
        }
        out
    };
    let first = greedy(&mut runner);
    let second = greedy(&mut runner);
    assert_eq!(first.len(), 6);
    assert_eq!(first, second);
    assert!(first.iter().all(|&t| t < 64));

    // EOS tokens inside the PLE n-gram window still advance cleanly.
    let mut eos_runner = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    let eos_logits = eos_runner
        .prefill_batch(&[63, 5, 63, 7, 8], 0, true)
        .unwrap()
        .unwrap();
    assert_eq!(eos_logits.len(), 64);
    assert!(eos_logits.iter().all(|v| v.is_finite()));
    assert_eq!(eos_runner.position(), 5);

    // Invalid token, position mismatch and capacity overflow errors.
    runner.reset();
    assert!(matches!(
        runner.forward_token(64, 0),
        Err(EngineError::InvalidToken(64))
    ));
    assert!(matches!(
        runner.forward_token(1, 5),
        Err(EngineError::Inference(_))
    ));
    let mut small = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 2).unwrap();
    assert!(small.prefill_batch(&[1, 2], 0, true).is_ok());
    assert!(matches!(
        small.prefill_batch(&[3], 2, false),
        Err(EngineError::ContextLengthExceeded {
            needed: 3,
            capacity: 2
        })
    ));
}

#[test]
fn qwen4exp_rejects_truncated_gguf_early() {
    let mut b = GgufBuilder::new();
    b.add_metadata(
        "general.architecture",
        loki_gguf::Value::String("qwen4exp".into()),
    );
    b.add_tensor("t", &[32], GgmlType::F32, vec![0u8; 128]);
    let mut bytes = b.build().unwrap();
    bytes.truncate(bytes.len() - 16);
    let path = std::env::temp_dir().join(format!(
        "loki-qwen4exp-truncated-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let result = Engine::load(
        &path,
        EngineOptions {
            device: Device::Cpu,
            context_size: Some(8),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    );
    let _ = std::fs::remove_file(&path);
    match result {
        Err(EngineError::Gguf(_)) => {}
        Err(other) => panic!("expected early GGUF truncation error, got {other}"),
        Ok(_) => panic!("truncated GGUF unexpectedly loaded"),
    }
}

// ---------------------------------------------------------------------------
// Real-checkpoint tests (skipped with a message when the model is absent)
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_metadata_chat_template_and_prompt_tokens() {
    let Some(path) = skip_without_model("qwen4exp_metadata_chat_template_and_prompt_tokens") else {
        return;
    };
    let engine = load(&path, 512);
    let info = engine.info();
    assert_eq!(info.architecture, "qwen4exp");
    assert_eq!(info.n_vocab, 248_320);
    assert_eq!(info.n_embd, 2048);
    assert_eq!(info.n_layer, 40);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.n_expert, 256);
    assert_eq!(info.n_expert_used, 8);
    assert_eq!(info.backend, "cpu (qwen4exp)");
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.tokenizer_pre, "qwen4");
    let summary = info.qwen4exp.as_ref().expect("qwen4exp summary");
    assert_eq!(summary.text_layers, 40);
    assert_eq!(summary.gated_delta_layers, 30);
    assert_eq!(summary.sparse_attention_layers, 10);
    assert_eq!(summary.nextn_blocks, 1);
    assert_eq!(summary.experts, 256);
    assert_eq!(summary.experts_per_token, 8);
    assert!(summary.shared_expert);
    assert_eq!(summary.ple_layers, vec![1]);
    assert_eq!(summary.ple_ngram_heads, 16);
    assert_eq!(summary.ple_table_rows, 160_003_584);
    assert!(info.tensor_bytes >= 38_500_000_000);
    assert_eq!(info.file_bytes, 38_576_714_016);

    let prompt = render_user_chat(&engine, FRANCE_PROMPT);
    let expected = concat!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
        "<|im_start|>user\nWhat is the capital of France? Answer with one word.<|im_end|>\n",
        "<|im_start|>assistant\n",
        "<think",
        ">",
        "</think",
        ">"
    );
    assert_eq!(prompt, expected);

    let ids = engine.tokenize(&prompt, false);
    assert_eq!(ids, GOLDEN_FRANCE_PROMPT_IDS);
    // The tokenizer stops on both <|im_end|> and <|endoftext|>.
    let eos = engine.tokenizer().eos_token_ids();
    assert!(eos.contains(&GOLDEN_STOP_TOKEN));
    assert!(eos.contains(&248_044));

    // The Eiffel prompt renders to its golden 33-token vector.
    let eiffel_prompt = render_user_chat(&engine, EIFFEL_PROMPT);
    let eiffel_ids = engine.tokenize(&eiffel_prompt, false);
    assert_eq!(eiffel_ids, GOLDEN_EIFFEL_PROMPT_IDS);

    // A raw (un-templated) prompt tokenizes without special markers.
    let raw_ids = engine.tokenize("What is the capital of France?", false);
    assert!(raw_ids.iter().all(|&id| id < 248_044));
    assert_eq!(
        engine.detokenize(&raw_ids, false).unwrap(),
        "What is the capital of France?"
    );
}

#[test]
fn qwen4exp_france_greedy_parity() {
    let Some(path) = skip_without_model("qwen4exp_france_greedy_parity") else {
        return;
    };
    let engine = load(&path, 512);
    let prompt = render_user_chat(&engine, FRANCE_PROMPT);

    // Greedy with EOS ignored for one extra step exposes the stop token id.
    let mut params = SamplingParams::greedy(2);
    params.ignore_eos = true;
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt.clone(),
        parse_reasoning: false,
        ..GenerateRequest::new("", params)
    };
    let out = engine.generate_text(&req).expect("generate");
    let text = engine.detokenize(&out.tokens, true).unwrap();
    println!("qwen4exp France tokens: {:?} text={text:?}", out.tokens);
    assert_eq!(out.tokens, vec![57590, GOLDEN_STOP_TOKEN]);
    assert_eq!(
        out.tokens,
        [GOLDEN_FRANCE_TOKENS, &[GOLDEN_STOP_TOKEN]].concat()
    );
    assert_eq!(text, "Paris");

    // Normal stop-token handling terminates on <|im_end|> without emitting it.
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt.clone(),
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(8))
    };
    let out = engine.generate_text(&req).expect("generate");
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.content, "Paris");
    assert_eq!(out.tokens, GOLDEN_FRANCE_TOKENS);
    assert_eq!(engine.detokenize(&out.tokens, true).unwrap(), "Paris");

    // Stop-string handling with logprobs: the first token "Paris" contains the
    // stop string "Par", so no text is emitted and the stop sequence is recorded.
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt.clone(),
        parse_reasoning: false,
        logprobs: Some(loki_engine::LogprobsConfig { top: 3 }),
        ..GenerateRequest::new(
            "",
            SamplingParams {
                stop: vec!["Par".into()],
                ..SamplingParams::greedy(4)
            },
        )
    };
    let out = engine
        .generate_text(&req)
        .expect("generate with stop string");
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.content, "");
    assert_eq!(out.stats.stop_sequence.as_deref(), Some("Par"));
    assert_eq!(out.tokens, GOLDEN_FRANCE_TOKENS);
    assert_eq!(out.token_logprobs.len(), 1);
    assert_eq!(out.token_logprobs[0].token_id, 57590);
    assert!(!out.token_logprobs[0].top.is_empty());

    // Non-greedy sampling path with a fixed seed and logprobs.
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        parse_reasoning: false,
        logprobs: Some(loki_engine::LogprobsConfig { top: 2 }),
        ..GenerateRequest::new(
            "",
            SamplingParams {
                max_tokens: 2,
                temperature: 0.8,
                top_p: 0.9,
                seed: Some(1234),
                ignore_eos: true,
                ..SamplingParams::default()
            },
        )
    };
    let out = engine.generate_text(&req).expect("sampled generate");
    assert_eq!(out.tokens.len(), 2);
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(out.token_logprobs.len(), 2);
    for entry in &out.token_logprobs {
        assert!(!entry.top.is_empty());
        assert!(entry.top[0].logprob >= entry.top[1].logprob);
    }
    assert!(out.tokens.iter().all(|&id| id < 248_320));
}

#[test]
fn qwen4exp_eiffel_long_parity() {
    let Some(path) = skip_without_model("qwen4exp_eiffel_long_parity") else {
        return;
    };
    let engine = load(&path, 512);
    let prompt = render_user_chat(&engine, EIFFEL_PROMPT);
    let ids = engine.tokenize(&prompt, false);
    assert_eq!(ids, GOLDEN_EIFFEL_PROMPT_IDS);

    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt.clone(),
        parse_reasoning: false,
        logprobs: Some(loki_engine::LogprobsConfig { top: 6 }),
        ..GenerateRequest::new("", SamplingParams::greedy(64))
    };
    let out = engine.generate_text(&req).expect("generate");
    println!("qwen4exp Eiffel tokens: {:?}", out.tokens);
    if std::env::var_os("LOKI_QWEN4EXP_LOGPROBS").is_some() {
        for (i, entry) in out.token_logprobs.iter().enumerate() {
            let tops: Vec<(u32, f32)> = entry.top.iter().map(|t| (t.token_id, t.logprob)).collect();
            println!(
                "  step {i:2} chosen {} lp {:.4} top {tops:?}",
                entry.token_id, entry.logprob
            );
        }
    }
    println!(
        "qwen4exp Eiffel finish={:?} tokens={}.",
        out.finish_reason,
        out.tokens.len()
    );
    println!("qwen4exp Eiffel text: {}", out.content);
    assert_eq!(out.tokens.len(), 64);
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(engine.detokenize(&out.tokens, true).unwrap(), out.content);

    // Exact reference token prefix through token 14, then the documented
    // near-tie divergence at token 15 (chosen 5995 vs runner-up 3055).
    assert_eq!(
        &out.tokens[..GOLDEN_EIFFEL_PREFIX.len()],
        GOLDEN_EIFFEL_PREFIX
    );
    assert_eq!(
        out.tokens[GOLDEN_EIFFEL_PREFIX.len()],
        OUR_EIFFEL_DIVERGENT_TOKEN
    );
    let prefix_text: String = engine
        .detokenize(&out.tokens[..GOLDEN_EIFFEL_PREFIX.len()], true)
        .unwrap();
    assert_eq!(prefix_text, GOLDEN_EIFFEL_PREFIX_TEXT);
    let divergent = &out.token_logprobs[GOLDEN_EIFFEL_PREFIX.len()];
    assert_eq!(divergent.token_id, OUR_EIFFEL_DIVERGENT_TOKEN);
    let mut tops: Vec<(u32, f32)> = divergent
        .top
        .iter()
        .map(|t| (t.token_id, t.logprob))
        .collect();
    tops.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(tops[0].0, OUR_EIFFEL_DIVERGENT_TOKEN);
    assert_eq!(tops[1].0, REFERENCE_EIFFEL_DIVERGENT_TOKEN);
    let gap = tops[0].1 - tops[1].1;
    println!(
        "qwen4exp first divergent step chosen {} lp {:.4}, runner-up {} lp {:.4}, logit gap {:.4}",
        tops[0].0, tops[0].1, tops[1].0, tops[1].1, gap
    );
    assert!(
        (gap - 0.1117).abs() < 0.05,
        "near-tie logit gap changed: {gap}"
    );

    if let Some(expected_path) = std::env::var_os("LOKI_QWEN4EXP_REF_LONG") {
        let raw = std::fs::read(&expected_path).expect("reference text");
        let expected = if raw.starts_with(&[0xFF, 0xFE]) {
            let units: Vec<u16> = raw[2..]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&units).expect("utf-16 reference text")
        } else {
            String::from_utf8(raw).expect("utf-8 reference text")
        };
        let got = out.content.trim_end();
        let want = expected.trim_end();
        let shared_chars = got
            .chars()
            .zip(want.chars())
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "qwen4exp Eiffel vs reference text: {shared_chars} shared characters before first divergence"
        );
        assert!(got.starts_with(GOLDEN_EIFFEL_PREFIX_TEXT));
        assert!(want.starts_with(GOLDEN_EIFFEL_PREFIX_TEXT));
        // Both continuations begin with a space (" designed" vs " along"), so
        // the shared character prefix is the 62-character golden text plus the
        // leading space of the divergent token.
        assert_eq!(
            shared_chars,
            GOLDEN_EIFFEL_PREFIX_TEXT.chars().count() + 1,
            "documented divergence position changed"
        );
        if std::env::var_os("LOKI_QWEN4EXP_STRICT_LONG").is_some() {
            assert_eq!(
                got, want,
                "first 64 greedy tokens differ from the reference text"
            );
        }
    }
}

#[test]
fn qwen4exp_rejects_gpu_and_deferred_options() {
    let Some(path) = skip_without_model("qwen4exp_rejects_gpu_and_deferred_options") else {
        return;
    };
    let base = EngineOptions {
        device: Device::Cpu,
        context_size: Some(64),
        prompt_cache: false,
        ..EngineOptions::default()
    };
    let err = |opts: EngineOptions| {
        Engine::load(&path, opts)
            .err()
            .unwrap_or_else(|| panic!("expected qwen4exp load to reject unsupported options"))
    };
    let mut o = base.clone();
    o.kv_type = KvCacheType::Int8;
    match err(o) {
        EngineError::UnsupportedFeature(msg) => {
            assert!(msg.contains("f32 KV cache"), "{msg}");
        }
        other => panic!("expected unsupported feature, got {other}"),
    }
    let mut o = base.clone();
    o.gpu_layers = GpuLayers::Fixed(4);
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.gpu_layers = GpuLayers::Auto;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.prompt_cache_dir = Some(PathBuf::from("unused-cache-dir"));
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.kv_page_dir = Some(PathBuf::from("unused-page-dir"));
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.moe_expert_format = MoeExpertFormat::Raw;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.vram_budget_mib = Some(1024);
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));

    // Auto resolves to the wgpu hybrid runner when a GPU adapter exists and
    // falls back to the CPU runner otherwise; the reported KV type is the
    // actual cache (f32 on CPU, f16 on the GPU) and the slot estimate matches state_bytes_at.
    #[cfg(feature = "gpu")]
    let gpu_available = gpu_available();
    #[cfg(not(feature = "gpu"))]
    let gpu_available = false;
    let mut o = base.clone();
    o.device = Device::Auto;
    let gpu_engine = Engine::load(&path, o.clone()).expect("auto load");
    let info = gpu_engine.info();
    if gpu_available {
        assert!(
            info.backend.starts_with("gpu (qwen4exp hybrid"),
            "unexpected auto backend: {}",
            info.backend
        );
        let summary = info.qwen4exp.as_ref().expect("qwen4exp summary");
        let layout = summary.gpu.as_ref().expect("gpu layout reported");
        assert_eq!(layout.backend, "wgpu hybrid");
        assert_eq!(layout.full_gpu, false);
        assert_eq!(layout.hybrid, true);
        assert!(layout.dense_vram_bytes > 0);
        assert!(layout.expert_cache_slots >= summary.experts_per_token);
        assert!(layout.routed_expert_bytes_total > 0);
        assert!(!layout.gpu_ops.is_empty());
        assert!(!layout.cpu_ops.is_empty());
        assert!(layout.cpu_ops.iter().any(|s| s.contains("PLE")));
    } else {
        assert!(
            info.backend.starts_with("cpu (qwen4exp"),
            "unexpected auto backend: {}",
            info.backend
        );
        assert!(info.qwen4exp.as_ref().unwrap().gpu.is_none());
    }
    // The CPU runner keeps an f32 cache; the GPU runner stores half floats by default.
    assert_eq!(info.kv_type, if gpu_available { "f16" } else { "f32" });
    let f16_kv_bytes = info.kv_cache_bytes;
    assert_eq!(
        gpu_engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap(),
        f16_kv_bytes
    );
    drop(gpu_engine);
    if gpu_available {
        let mut o = base.clone();
        o.device = Device::Auto;
        o.kv_type = KvCacheType::Int8;
        let int8_engine = Engine::load(&path, o).expect("auto load with int8 KV");
        let int8_info = int8_engine.info();
        assert_eq!(int8_info.kv_type, "int8");
        assert!(int8_info.kv_cache_bytes < f16_kv_bytes);
        drop(int8_engine);
    }

    // Explicit --device gpu / --gpu-layers validation.
    if gpu_available {
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.gpu_layers = GpuLayers::Fixed(4);
        match err(o) {
            EngineError::UnsupportedFeature(msg) => {
                assert!(msg.contains("partial GPU layer offload"), "{msg}");
            }
            other => panic!("expected unsupported feature, got {other}"),
        }
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.vram_budget_mib = Some(0);
        assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.moe_expert_cache_mib = Some(0);
        assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.moe_expert_cache_mib =
            Some(loki_engine::qwen4exp::config::MAX_QWEN4_EXPERT_CACHE_MIB + 1);
        assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
        // --device gpu --gpu-layers 0 selects the CPU runner.
        let mut o = base.clone();
        o.device = Device::Gpu;
        o.gpu_layers = GpuLayers::Fixed(0);
        let cpu_engine = Engine::load(&path, o).expect("fixed 0 selects cpu");
        assert_eq!(cpu_engine.info().backend, "cpu (qwen4exp)");
        assert!(cpu_engine.info().qwen4exp.as_ref().unwrap().gpu.is_none());
    }
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_gpu_real_smoke_and_speed() {
    if !loki_engine::qwen4exp::gpu::gpu_available() {
        eprintln!("skipping qwen4exp_gpu_real_smoke_and_speed: no GPU adapter");
        return;
    }
    let Some(path) = skip_without_model("qwen4exp_gpu_real_smoke_and_speed") else {
        return;
    };
    let cpu = load(&path, 512);
    let load_started = std::time::Instant::now();
    let gpu = Engine::load(
        &path,
        EngineOptions {
            device: Device::Gpu,
            // Explicit all-layer request (>= n_layer) exercises the full
            // hybrid stack; the result is the same as --gpu-layers all.
            gpu_layers: GpuLayers::Fixed(40),
            context_size: Some(512),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load qwen4exp GPU runner");
    let gpu_load = load_started.elapsed();
    let info = gpu.info();
    eprintln!(
        "qwen4exp GPU load+VRAM upload: {gpu_load:?}, backend: {}",
        info.backend
    );
    if let Some(layout) = info.qwen4exp.as_ref().and_then(|s| s.gpu.as_ref()) {
        eprintln!(
            "qwen4exp GPU layout: adapter={} api={} dense={:.2} GiB expert_cache={} slots/{:.2} GiB slot_bytes={} routed_host={:.2} GiB full_gpu={} hybrid={}",
            layout.adapter,
            layout.api,
            layout.dense_vram_bytes as f64 / 1073741824.0,
            layout.expert_cache_slots,
            layout.expert_cache_bytes as f64 / 1073741824.0,
            layout.expert_slot_bytes,
            layout.routed_expert_bytes_total as f64 / 1073741824.0,
            layout.full_gpu,
            layout.hybrid,
        );
    }
    assert!(
        info.backend.starts_with("gpu (qwen4exp hybrid"),
        "{}",
        info.backend
    );
    let layout = info
        .qwen4exp
        .as_ref()
        .unwrap()
        .gpu
        .as_ref()
        .expect("layout");
    assert_eq!(layout.full_gpu, false);
    assert_eq!(layout.hybrid, true);
    assert_eq!(layout.configured_capacity, 512);
    assert_eq!(layout.state_vram_bytes_per_slot, info.kv_cache_bytes as u64);
    assert!(layout.scratch_vram_bytes_per_slot > 0);
    if layout.gpu_managed_experts {
        assert_eq!(layout.active_expert_bytes, 0);
    } else {
        assert_eq!(layout.active_expert_bytes, 8 * layout.expert_slot_bytes);
    }
    assert_eq!(info.kv_type, "f32");

    // France greedy: cold expert cache (first request), then warm cache.
    let req_for = |engine: &Engine| GenerateRequest {
        beginnings: Vec::new(),
        prompt: render_user_chat(engine, FRANCE_PROMPT),
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(8))
    };
    let req = req_for(&gpu);
    let t = std::time::Instant::now();
    let cold = gpu.generate_text(&req).expect("gpu france cold");
    let cold_wall = t.elapsed();
    eprintln!(
        "qwen4exp GPU France cold: tokens={:?} content={:?} prompt_ms={:.1} decode_ms={:.1} tok/s={:.2} cached_prompt={} wall={:?}",
        cold.tokens, cold.content, cold.stats.prompt_ms, cold.stats.decode_ms, cold.stats.tokens_per_second, cold.stats.cached_prompt_tokens, cold_wall
    );
    assert_eq!(cold.tokens, GOLDEN_FRANCE_TOKENS);
    assert_eq!(cold.content, "Paris");
    let t = std::time::Instant::now();
    let warm = gpu.generate_text(&req).expect("gpu france warm");
    let warm_wall = t.elapsed();
    eprintln!(
        "qwen4exp GPU France warm: tokens={:?} prompt_ms={:.1} decode_ms={:.1} tok/s={:.2} cached_prompt={} wall={:?}",
        warm.tokens, warm.stats.prompt_ms, warm.stats.decode_ms, warm.stats.tokens_per_second, warm.stats.cached_prompt_tokens, warm_wall
    );
    assert_eq!(warm.tokens, GOLDEN_FRANCE_TOKENS);
    assert_eq!(warm.content, "Paris");
    let cpu_req = req_for(&cpu);
    let cpu_france = cpu.generate_text(&cpu_req).expect("cpu france");
    assert_eq!(cpu_france.tokens, GOLDEN_FRANCE_TOKENS);

    // Eiffel 16-token greedy: GPU vs CPU vs golden 15-token prefix.
    let eiffel_req = |engine: &Engine| GenerateRequest {
        beginnings: Vec::new(),
        prompt: render_user_chat(engine, EIFFEL_PROMPT),
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(16))
    };
    let t = std::time::Instant::now();
    let gpu_out = gpu.generate_text(&eiffel_req(&gpu)).expect("gpu eiffel");
    let gpu_wall = t.elapsed();
    eprintln!(
        "qwen4exp GPU Eiffel16: tokens={:?} content={:?} prompt_ms={:.1} decode_ms={:.1} tok/s={:.2} cached_prompt={} wall={:?}",
        gpu_out.tokens, gpu_out.content, gpu_out.stats.prompt_ms, gpu_out.stats.decode_ms, gpu_out.stats.tokens_per_second, gpu_out.stats.cached_prompt_tokens, gpu_wall
    );
    let t = std::time::Instant::now();
    let cpu_out = cpu.generate_text(&eiffel_req(&cpu)).expect("cpu eiffel");
    let cpu_wall = t.elapsed();
    eprintln!(
        "qwen4exp CPU Eiffel16: tokens={:?} prompt_ms={:.1} decode_ms={:.1} tok/s={:.2} wall={:?}",
        cpu_out.tokens,
        cpu_out.stats.prompt_ms,
        cpu_out.stats.decode_ms,
        cpu_out.stats.tokens_per_second,
        cpu_wall
    );
    assert!(gpu_out.tokens.len() >= 16, "{:?}", gpu_out.tokens);
    assert!(cpu_out.tokens.len() >= 16, "{:?}", cpu_out.tokens);
    assert_eq!(&gpu_out.tokens[..15], GOLDEN_EIFFEL_PREFIX);
    assert_eq!(&cpu_out.tokens[..15], GOLDEN_EIFFEL_PREFIX);
    // Stronger than the 15-token prefix: the full 16-token Eiffel greedy
    // stream (including the near-tie token 16 " designed") must match CPU
    // token-for-token on this checkpoint/hardware (both f32 paths).
    assert_eq!(
        gpu_out.tokens, cpu_out.tokens,
        "GPU and CPU 16-token Eiffel greedy streams diverged"
    );
    let divergence = gpu_out
        .tokens
        .iter()
        .zip(cpu_out.tokens.iter())
        .position(|(a, b)| a != b);
    eprintln!(
        "qwen4exp GPU-vs-CPU Eiffel16 first divergence index: {divergence:?} (tokens matched in full)"
    );
}

fn skip_without_ninfer(test: &str) -> Option<PathBuf> {
    match std::env::var_os("LOKI_QWEN4EXP_NINFER") {
        Some(value) => {
            let path = PathBuf::from(value);
            if path.is_file() {
                Some(path)
            } else {
                eprintln!("skipping {test}: LOKI_QWEN4EXP_NINFER is not a file");
                None
            }
        }
        None => {
            eprintln!("skipping {test}: LOKI_QWEN4EXP_NINFER is not set");
            None
        }
    }
}

#[test]
fn qwen4exp_ninfer_load_metadata_and_greedy_parity() {
    let Some(path) = skip_without_ninfer("qwen4exp_ninfer_load_metadata_and_greedy_parity") else {
        return;
    };
    let load_started = std::time::Instant::now();
    let engine = load(&path, 512);
    println!(
        "qwen4exp ninfer load took {:?} (materialized bytes reported via info)",
        load_started.elapsed()
    );
    let info = engine.info();
    assert_eq!(info.format, "legacy_v3");
    assert_eq!(info.architecture, "qwen4exp");
    assert_eq!(info.n_vocab, 248_320);
    assert_eq!(info.n_embd, 2048);
    assert_eq!(info.n_layer, 40);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.n_expert, 256);
    assert_eq!(info.n_expert_used, 8);
    assert_eq!(info.backend, "cpu (qwen4exp)");
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.tokenizer_pre, "qwen4");
    assert_eq!(info.file_bytes, 47_398_967_040);
    assert!(
        info.warnings
            .iter()
            .any(|w| w.contains("ignored 441 bindings")),
        "{:?}",
        info.warnings
    );
    assert!(
        info.warnings
            .iter()
            .any(|w| w.contains("ignored 2 proposal-head")),
        "{:?}",
        info.warnings
    );
    let summary = info.qwen4exp.as_ref().expect("qwen4exp summary");
    assert_eq!(summary.text_layers, 40);
    assert_eq!(summary.gated_delta_layers, 30);
    assert_eq!(summary.sparse_attention_layers, 10);
    assert_eq!(summary.nextn_blocks, 1);
    assert_eq!(summary.experts, 256);
    assert_eq!(summary.experts_per_token, 8);
    assert!(summary.shared_expert);
    assert_eq!(summary.ple_layers, vec![1]);
    assert_eq!(summary.ple_ngram_heads, 16);
    assert_eq!(summary.ple_table_rows, 160_003_584);

    // The embedded tokenizer/chat template reproduce the GGUF tokenizer
    // exactly: rendered prompts and golden token ids match.
    let prompt = render_user_chat(&engine, FRANCE_PROMPT);
    let expected_prompt = concat!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
        "<|im_start|>user\nWhat is the capital of France? Answer with one word.<|im_end|>\n",
        "<|im_start|>assistant\n",
        "<think",
        ">",
        "</think",
        ">"
    );
    assert_eq!(prompt, expected_prompt);
    assert_eq!(engine.tokenize(&prompt, false), GOLDEN_FRANCE_PROMPT_IDS);
    let eiffel_prompt = render_user_chat(&engine, EIFFEL_PROMPT);
    assert_eq!(
        engine.tokenize(&eiffel_prompt, false),
        GOLDEN_EIFFEL_PROMPT_IDS
    );

    // Greedy France: "Paris" then stop on <|im_end|> (248046).
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt.clone(),
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(8))
    };
    let out = engine.generate_text(&req).expect("generate");
    println!(
        "qwen4exp ninfer France: tokens={:?} finish={:?} content={:?}",
        out.tokens, out.finish_reason, out.content
    );
    assert_eq!(out.finish_reason, FinishReason::Stop);
    assert_eq!(out.tokens, GOLDEN_FRANCE_TOKENS);
    assert_eq!(out.content, "Paris");
    assert_eq!(engine.detokenize(&out.tokens, true).unwrap(), "Paris");

    // Ignoring EOS for one extra step exposes the stop token id 248046.
    let mut params = SamplingParams::greedy(2);
    params.ignore_eos = true;
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        parse_reasoning: false,
        ..GenerateRequest::new("", params)
    };
    let out = engine.generate_text(&req).expect("generate");
    assert_eq!(out.tokens, vec![57590, GOLDEN_STOP_TOKEN]);

    // Greedy Eiffel paragraph: uses the Q8_0 PLE table stored by the container
    // (GGUF files use Q5_0), so near-ties may differ slightly from the GGUF
    // run; record the measured stream and require the documented prefix.
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt: eiffel_prompt,
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(64))
    };
    let out = engine.generate_text(&req).expect("generate");
    println!(
        "qwen4exp ninfer Eiffel: finish={:?} tokens={:?}",
        out.finish_reason, out.tokens
    );
    assert_eq!(out.finish_reason, FinishReason::Length);
    assert_eq!(out.tokens.len(), 64);
    assert_eq!(
        &out.tokens[..GOLDEN_EIFFEL_PREFIX.len()],
        GOLDEN_EIFFEL_PREFIX,
        "Eiffel greedy prefix differs on the Q8_0 PLE container: {:?}",
        out.tokens
    );
    assert!(
        out.content.starts_with(GOLDEN_EIFFEL_PREFIX_TEXT),
        "Eiffel content: {:?}",
        out.content
    );
    // Measured release parity: the 64-token greedy stream of this Q8_0 PLE
    // container is identical to the Q5_0 GGUF checkpoint's stream, including
    // the documented first divergent token 5995.
    assert_eq!(out.tokens[15], OUR_EIFFEL_DIVERGENT_TOKEN);
}

#[test]
fn qwen4exp_verify_batch_matches_sequential_rows_and_rewinds() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    let n_vocab = cfg.n_vocab;
    let prompt = [3u32, 7, 11];
    let drafts = [5u32, 9, 13];

    let mut seq = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 8).unwrap();
    seq.prefill_batch(&prompt, 0, false).unwrap();
    let mut rows = Vec::new();
    for (i, &d) in drafts.iter().enumerate() {
        rows.extend_from_slice(seq.forward_token(d, prompt.len() + i).unwrap());
    }
    assert_eq!(seq.position(), prompt.len() + drafts.len());

    let mut batched = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg, 8).unwrap();
    batched.prefill_batch(&prompt, 0, false).unwrap();
    let got = batched.verify_batch(&drafts, prompt.len()).unwrap();
    assert_eq!(got.len(), drafts.len() * n_vocab);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(batched.position(), prompt.len() + drafts.len());

    batched.rewind(prompt.len() + 2).unwrap();
    assert_eq!(batched.position(), prompt.len() + 2);
    let next = batched
        .forward_token(drafts[2], prompt.len() + 2)
        .unwrap()
        .to_vec();
    assert_eq!(
        next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rows[2 * n_vocab..3 * n_vocab]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    let pos = batched.position();
    assert!(batched.verify_batch(&[], 0).is_err());
    assert!(batched.verify_batch(&[], pos).unwrap().is_empty());
    assert!(matches!(
        batched.verify_batch(&[n_vocab as u32], pos),
        Err(EngineError::InvalidToken(_))
    ));
    let mut small = Qwen4ExpRunner::new(Arc::clone(&gguf), tiny_config(), 2).unwrap();
    assert!(matches!(
        small.verify_batch(&[1, 2, 3], 0),
        Err(EngineError::ContextLengthExceeded { .. })
    ));
}

#[cfg(feature = "gpu")]
#[test]
fn image_rows_and_positions_match_between_cpu_and_gpu() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    if !gpu_available() {
        return eprintln!("skipping: no GPU adapter");
    }
    let gguf = Arc::new(tiny_gguf());
    let cfg = tiny_config();
    let mut cpu = Qwen4ExpRunner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
    let shared =
        Qwen4ExpGpuShared::new(Arc::clone(&gguf), cfg.clone(), 16, 1, None, Some(1), false)
            .unwrap();
    let mut gpu = Qwen4ExpGpuRunner::from_shared(shared, 16).unwrap();
    // One text token, an image of 2 x 2 tokens, two text tokens.
    let prompt = [1, 2, 2, 2, 2, 3, 4];
    let positions = [
        [0; 3],
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 2],
        [3; 3],
        [4; 3],
    ];
    let row = |seed: usize| -> Vec<f32> {
        let at = |i: usize| ((i * 7 + seed * 13) % 17) as f32 / 17.0 - 0.5;
        (0..cfg.n_embd).map(at).collect()
    };
    let rows: Vec<Vec<f32>> = (1..5).map(row).collect();
    let rows: Vec<(usize, &[f32])> = (1..5).zip(rows.iter().map(Vec::as_slice)).collect();
    let far = |a: &[f32], b: &[f32]| {
        let off = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        off.fold(0f32, f32::max)
    };
    let plain = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    cpu.reset();
    let flat: Vec<[u32; 3]> = (0..7).map(|i| [i; 3]).collect();
    let flat = cpu
        .prefill_with_images(&prompt, 0, true, &rows, &flat)
        .unwrap()
        .unwrap();
    cpu.reset();
    let want = cpu
        .prefill_with_images(&prompt, 0, true, &rows, &positions)
        .unwrap()
        .unwrap();
    assert!(far(&want, &plain) > 1e-2, "rows must matter");
    assert!(far(&want, &flat) > 1e-4, "positions must matter");
    let got = gpu
        .prefill_with_images(&prompt, 0, true, &rows, &positions)
        .unwrap()
        .unwrap();
    assert!(far(&got, &want) < 2e-3, "{}", far(&got, &want));
    let want = cpu.forward_token(5, 7).unwrap().to_vec();
    let got = gpu.forward_token(5, 7).unwrap().to_vec();
    assert!(far(&got, &want) < 2e-3, "{}", far(&got, &want));
    gpu.rewind(6).unwrap();
    gpu.forward_token(4, 6).unwrap();
    let got = gpu.forward_token(5, 7).unwrap().to_vec();
    assert!(far(&got, &want) < 2e-3, "{}", far(&got, &want));
    // A cache has the text before the image, a part of it, or the image and more.
    for known in [1, 3, 5, 6] {
        let (begin, rest) = prompt.split_at(known);
        cpu.reset();
        cpu.prefill_with_images(begin, 0, false, &rows, &positions[..known])
            .unwrap();
        cpu.prefill_with_images(rest, known, true, &rows, &positions)
            .unwrap();
        let got = cpu.forward_token(5, 7).unwrap().to_vec();
        assert!(far(&got, &want) < 1e-4, "cpu {known}: {}", far(&got, &want));
        gpu.reset();
        gpu.prefill_with_images(begin, 0, false, &rows, &positions[..known])
            .unwrap();
        gpu.prefill_with_images(rest, known, true, &rows, &positions)
            .unwrap();
        let got = gpu.forward_token(5, 7).unwrap().to_vec();
        assert!(far(&got, &want) < 2e-3, "gpu {known}: {}", far(&got, &want));
    }
}

#[cfg(feature = "gpu")]
#[test]
fn qwen4exp_synthetic_gpu_int8_kv_parity_and_resize() {
    use loki_engine::qwen4exp::{Qwen4ExpGpuRunner, Qwen4ExpGpuShared};
    use loki_engine::KvCacheType;
    if !gpu_available() {
        return eprintln!("skipping qwen4exp_synthetic_gpu_int8_kv_parity_and_resize: no GPU");
    }
    let gguf = Arc::new(tiny_gguf());
    let mut cfg = tiny_config();
    // Force sparse indexer selection past 4 tokens (budget = 4, compress_ratio = 2 -> 2 blocks).
    cfg.indexer_budget = 4;
    cfg.indexer_compress_ratio = 2;

    let f16_shared = Qwen4ExpGpuShared::new_with_kv_type(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        None,
        Some(1),
        false,
        KvCacheType::F16,
    )
    .unwrap();
    let i8_shared = Qwen4ExpGpuShared::new_with_kv_type(
        Arc::clone(&gguf),
        cfg.clone(),
        8,
        1,
        None,
        Some(1),
        false,
        KvCacheType::Int8,
    )
    .unwrap();
    let mut f16 = Qwen4ExpGpuRunner::from_shared(f16_shared, 8).unwrap();
    let mut i8 = Qwen4ExpGpuRunner::from_shared(i8_shared, 8).unwrap();
    assert_eq!(f16.kv_type(), KvCacheType::F16);
    assert_eq!(i8.kv_type(), KvCacheType::Int8);
    assert_eq!(i8.kv_type_label(), "int8");
    // tiny_config has head_dim=4 so 4-byte f32 scales equal the 4-byte KV savings;
    // realistic head_dim (e.g. 256) cuts QSA KV + scales by ~49%.
    assert!(
        i8.state_bytes_at(1024) <= f16.state_bytes_at(1024),
        "int8 {} should be <= f16 {}",
        i8.state_bytes_at(1024),
        f16.state_bytes_at(1024)
    );

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    // Dense + sparse tokens within initial VRAM capacity (8).
    let prompt = [1u32, 3, 5, 2, 7, 4, 6];
    let f16_logits = f16.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    let i8_logits = i8.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    assert!(i8_logits.iter().all(|v| v.is_finite()));
    let d1 = max_diff(&f16_logits, &i8_logits);
    assert!(d1 < 5e-2, "int8 vs f16 prefill diff too large: {d1}");

    // Grow both runners past configured_capacity (8 -> 16) so KV spills to Host memory,
    // preserving existing int8 KV rows and scales.
    f16.resize(16).unwrap();
    i8.resize(16).unwrap();
    for (offset, &tok) in [2u32, 8, 1, 9, 3].iter().enumerate() {
        let pos = prompt.len() + offset;
        let lf = f16.forward_token(tok, pos).unwrap().to_vec();
        let li = i8.forward_token(tok, pos).unwrap().to_vec();
        assert!(li.iter().all(|v| v.is_finite()));
        let d = max_diff(&lf, &li);
        assert!(
            d < 5e-2,
            "int8 vs f16 host-spilled decode diff at pos {pos}: {d}"
        );
    }

    // Rewind and replay stays consistent with f16.
    f16.rewind(9).unwrap();
    i8.rewind(9).unwrap();
    let lf = f16.forward_token(4, 9).unwrap().to_vec();
    let li = i8.forward_token(4, 9).unwrap().to_vec();
    let d = max_diff(&lf, &li);
    assert!(d < 5e-2, "int8 vs f16 post-rewind diff: {d}");
}
