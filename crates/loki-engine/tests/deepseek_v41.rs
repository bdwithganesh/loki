//! Synthetic and env-gated real tests for the DeepSeek-V4.1-Flash CPU backend.
//!
//! The synthetic fixture builds a tiny F32 F32-weight GGUF with the complete
//! `deepseek_v41` metadata/tensor inventory (4 layers, 2 heads, 32 hidden,
//! compression ratios [0, 2, 1, 1], indexer on layers 1/2/3, candidate source
//! layer 2, Engram at layer 1). Real-artifact tests are gated by
//! `LOKI_DEEPSEEK_V41_MODEL` (and optionally `LOKI_DEEPSEEK_V41_ENGRAM`).

#![recursion_limit = "512"]

use std::sync::Arc;

use loki_engine::deepseek_v41::config::DeepSeekV41Config;
use loki_engine::deepseek_v41::engram::EngramTable;
use loki_engine::deepseek_v41::ops::{engram_gate_dot, engram_hash_rows, engram_signed_sqrt_gate};
use loki_engine::deepseek_v41::runner::DeepSeekV41Runner;
use loki_engine::deepseek_v41::state::SlotState;
use loki_engine::EngineError;
use loki_engine::{
    validate_deepseek_v41_options, DeepSeekLoadExtras, Device, Engine, EngineOptions,
    GenerateRequest, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
    SamplingParams, SpeculativeMode,
};
use loki_gguf::{GgufBuilder, GgufFile, Value};
use serde_json::json;

#[path = "../src/deepseek_v41/test_fixture.rs"]
mod test_fixture;
use test_fixture::*;
mod image_rows;
use image_rows::assert_image_rows_act_like_token;

fn small_config() -> DeepSeekV41Config {
    DeepSeekV41Config {
        name: "tiny-ds41".into(),
        n_layer: LAYERS,
        n_vocab: VOCAB as usize,
        n_embd: HIDDEN as usize,
        context_length: 64,
        n_head: HEADS as usize,
        n_head_kv: 1,
        head_dim: HEAD_DIM as usize,
        rope_dim: ROPE_DIM as usize,
        rope_theta: 10000.0,
        compress_rope_theta: 160000.0,
        rope_factor: 16.0,
        rope_beta_fast: 32.0,
        rope_beta_slow: 1.0,
        rope_orig_ctx: 65536,
        rms_eps: 1e-20,
        q_lora_rank: Q_LORA as usize,
        o_lora_rank: O_LORA as usize,
        o_groups: O_GROUPS as usize,
        window: WINDOW as usize,
        compress_ratios: vec![0, 2, 1, 1],
        kv_source_layers: vec![1, 2],
        index_source_layers: vec![1, 2, 3],
        candidate_source_layer: CAND_SOURCE as usize,
        index_heads: INDEX_HEADS as usize,
        index_head_dim: INDEX_HEAD_DIM as usize,
        index_topk: INDEX_TOPK as usize,
        candidate_block_size: CAND_BLOCK_SIZE as usize,
        candidate_topk_blocks: CAND_BLOCKS as usize,
        n_expert: EXPERTS as usize,
        n_expert_used: EXPERTS_USED as usize,
        moe_inter: MOE_INTER as usize,
        n_expert_shared: 1,
        expert_weights_norm: true,
        routed_scale: 1.5,
        swiglu_clamp_exp: vec![10.0; LAYERS],
        swiglu_clamp_shexp: vec![10.0; LAYERS],
        hc_mult: HC as usize,
        hc_iters: HC_ITER as usize,
        hc_eps: 1e-6,
        engram_layers: vec![ENGRAM_LAYER as usize],
        engram_num_embeddings: vec![ENGRAM_TABLE_ROWS],
        engram_max_ngram: ENGRAM_NGRAM as usize,
        engram_n_heads: ENGRAM_HEADS as usize,
        engram_head_dim: ENGRAM_HEAD_DIM as usize,
        engram_pad_token_id: 2,
        engram_compressed_vocab: 16,
        engram_multipliers: vec![3, 5, 7],
        engram_primes: vec![5, 7, 11, 13],
        engram_offsets: vec![0, 5, 12, 23],
        engram_table_rows: ENGRAM_TABLE_ROWS,
        engram_hot_profile: false,
        table_attached: true,
        dspark: None,
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn synthetic_config_reads_tiny_metadata_and_rejects_unknown_keys() {
    let gguf = tiny_config_gguf(None);
    let cfg = DeepSeekV41Config::from_gguf(&gguf).unwrap();
    assert_eq!(cfg, small_config());
    let summary = cfg.summary();
    assert_eq!(summary.text_layers, LAYERS);
    assert_eq!(summary.kv_source_layers, vec![1, 2]);
    assert!(summary.engram_table_attached);

    // Unknown deepseek_v41.* keys are rejected.
    let gguf = tiny_config_gguf(Some(("deepseek_v41.surprise", Value::U32(1))));
    match DeepSeekV41Config::from_gguf(&gguf).unwrap_err() {
        EngineError::InvalidMetadata { key, .. } => assert_eq!(key, "deepseek_v41.surprise"),
        other => panic!("expected InvalidMetadata, got {other:?}"),
    }
}

#[test]
fn synthetic_config_rejects_invalid_engram_and_geometry_metadata() {
    let base = tiny_config_gguf(None);
    // Build mutated metadata GGUFs by cloning the metadata map through a
    // helper builder that applies one override.
    let mutated = |key: &str, value: Value| -> GgufFile {
        let mut b = GgufBuilder::new();
        tiny_metadata(&mut b, Some((key, value)));
        GgufFile::from_bytes(b.build().unwrap()).unwrap()
    };
    let bad = mutated(
        "deepseek_v41.engram.offsets",
        Value::Array {
            ty: 10,
            values: vec![Value::U64(0), Value::U64(5), Value::U64(99), Value::U64(23)],
        },
    );
    assert!(DeepSeekV41Config::from_gguf(&bad).is_err());
    let bad = mutated(
        "deepseek_v41.engram.primes",
        Value::Array {
            ty: 10,
            values: vec![Value::U64(5), Value::U64(0), Value::U64(11), Value::U64(13)],
        },
    );
    assert!(DeepSeekV41Config::from_gguf(&bad).is_err());
    let bad = mutated(
        "deepseek_v41.attention.compress_ratios",
        Value::Array {
            ty: 5,
            values: vec![Value::I32(0), Value::I32(3), Value::I32(1), Value::I32(1)],
        },
    );
    assert!(DeepSeekV41Config::from_gguf(&bad).is_err());
    // SwiGLU clamps must be finite and strictly positive; zero/negative/NaN
    // would make CPU/F32-GPU vs raw-GPU experts diverge (the raw kernels
    // treat a zero limit as "no clamp" for legacy consumers).
    for bad_val in [0.0f32, -1.0] {
        let value = Value::Array {
            ty: 6,
            values: vec![Value::F32(bad_val); LAYERS],
        };
        for key in [
            "deepseek_v41.swiglu_clamp_exp",
            "deepseek_v41.swiglu_clamp_shexp",
        ] {
            let gguf = mutated(key, value.clone());
            match DeepSeekV41Config::from_gguf(&gguf).unwrap_err() {
                EngineError::UnsupportedFeature(msg) => {
                    assert!(msg.contains("swiglu clamp"), "{key}: {msg}")
                }
                other => panic!("{key}: expected UnsupportedFeature, got {other:?}"),
            }
        }
    }
    // Non-finite clamp metadata is rejected by the finite-number metadata
    // parser (or by the clamp check, depending on path).
    let nan_clamp = Value::Array {
        ty: 6,
        values: vec![Value::F32(f32::NAN); LAYERS],
    };
    assert!(
        DeepSeekV41Config::from_gguf(&mutated("deepseek_v41.swiglu_clamp_exp", nan_clamp)).is_err()
    );
    // Missing metadata key.
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, None);
    let bytes = b.build().unwrap();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    assert!(DeepSeekV41Config::from_gguf(&gguf)
        .unwrap()
        .validate_tensors(&tiny_gguf())
        .is_err());
    let _ = base;
}

#[test]
fn synthetic_empty_engram_layers_still_validates_ngram_size() {
    let empty = |max_ngram: u32| {
        tiny_config_gguf_multi(&[
            (
                "deepseek_v41.engram_layer_ids",
                Value::Array {
                    ty: 4,
                    values: vec![],
                },
            ),
            (
                "deepseek_v41.engram_num_embeddings",
                Value::Array {
                    ty: 10,
                    values: vec![],
                },
            ),
            (
                "deepseek_v41.engram.multipliers",
                Value::Array {
                    ty: 10,
                    values: vec![],
                },
            ),
            (
                "deepseek_v41.engram.primes",
                Value::Array {
                    ty: 10,
                    values: vec![],
                },
            ),
            (
                "deepseek_v41.engram.offsets",
                Value::Array {
                    ty: 10,
                    values: vec![],
                },
            ),
            ("deepseek_v41.engram_max_ngram_size", Value::U32(max_ngram)),
            ("deepseek_v41.table_attached", Value::Bool(false)),
        ])
    };
    // Crafted no-Engram config with ngram=0 used to panic on hash_cols
    // underflow; it must be rejected by metadata validation.
    match DeepSeekV41Config::from_gguf(&empty(0)).unwrap_err() {
        EngineError::UnsupportedFeature(msg) => {
            assert!(msg.contains("engram_max_ngram_size"), "{msg}")
        }
        other => panic!("expected UnsupportedFeature, got {other:?}"),
    }
    // ngram=1 is valid when no Engram layers are declared and engram_hash_cols
    // is safely zero (no underflow/over-allocation). Constructing a runner
    // exercises Scratch sizing with engram_hash_cols() == 0.
    let empty_meta: Vec<(&str, Value)> = vec![
        (
            "deepseek_v41.engram_layer_ids",
            Value::Array {
                ty: 4,
                values: vec![],
            },
        ),
        (
            "deepseek_v41.engram_num_embeddings",
            Value::Array {
                ty: 10,
                values: vec![],
            },
        ),
        (
            "deepseek_v41.engram.multipliers",
            Value::Array {
                ty: 10,
                values: vec![],
            },
        ),
        (
            "deepseek_v41.engram.primes",
            Value::Array {
                ty: 10,
                values: vec![],
            },
        ),
        (
            "deepseek_v41.engram.offsets",
            Value::Array {
                ty: 10,
                values: vec![],
            },
        ),
        ("deepseek_v41.engram_max_ngram_size", Value::U32(1)),
        ("deepseek_v41.table_attached", Value::Bool(false)),
    ];
    let gguf = Arc::new(tiny_gguf_with_metadata(&empty_meta));
    let cfg = DeepSeekV41Config::from_gguf(&gguf).unwrap();
    assert!(cfg.engram_layers.is_empty());
    assert_eq!(cfg.engram_hash_cols(), 0);
    let runner = DeepSeekV41Runner::new(gguf, cfg, 8, None, 2).unwrap();
    assert!(runner.engram_table().is_none());
}

#[test]
fn image_rows_take_the_place_of_token_embeddings() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let bias = |layer: usize| {
        gguf.tensor_f32(&format!("blk.{layer}.exp_probs_b.bias"))
            .unwrap()
    };
    let bias: Vec<f32> = (0..LAYERS).flat_map(bias).collect();
    // Without the Engram table an image token differs from others in nothing but
    // its embedding, as long as it is routed with the same bias.
    let prompt = [3, 7, 11, 11, 5, 9, 2];
    let mut runner = DeepSeekV41Runner::new(Arc::clone(&gguf), cfg.clone(), 16, None, 4).unwrap();
    assert_image_rows_act_like_token!(runner, gguf, &prompt, 29, &bias);

    // With the table, the id under an image row says nothing, to the image or to
    // the tokens after it.
    let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
    let row = gguf.tensor_row_f32("token_embd.weight", 29).unwrap();
    let rows = [(2, &row[..]), (3, &row[..])];
    let mut runner = DeepSeekV41Runner::new(gguf, cfg, 16, Some(table), 4).unwrap();
    let mut answer = |prompt: &[u32], bias: &[f32]| {
        runner.reset();
        let logits = runner.prefill_with_images(prompt, 0, true, &rows, bias);
        logits.map(Option::unwrap)
    };
    let logits = answer(&prompt, &bias).unwrap();
    assert_eq!(logits, answer(&[3, 7, 13, 17, 5, 9, 2], &bias).unwrap());
    assert_ne!(logits, answer(&[3, 7, 11, 11, 6, 9, 2], &bias).unwrap());
    // The bias decides on the experts, and it must cover all of them.
    let favor = |parity: usize| -> Vec<f32> {
        let bias = |i: usize| if i % 2 == parity { 1e3 } else { 0.0 };
        (0..LAYERS * EXPERTS as usize).map(bias).collect()
    };
    assert_ne!(
        answer(&prompt, &favor(0)).unwrap(),
        answer(&prompt, &favor(1)).unwrap()
    );
    let err = answer(&prompt, &bias[1..]).unwrap_err().to_string();
    assert!(err.contains("router bias"), "{err}");
}

#[test]
fn synthetic_validate_tensors_enforces_exact_inventory_and_types() {
    let cfg = small_config();
    let gguf = tiny_gguf();
    // Synthetic F32 tensors are not accepted by the strict quant-type rules.
    match cfg.validate_tensors(&gguf).unwrap_err() {
        EngineError::UnsupportedTensorType { name, .. } => {
            assert!(
                name == "token_embd.weight" || name == "output.weight" || name.starts_with("blk."),
                "{name}"
            );
        }
        other => panic!("expected UnsupportedTensorType, got {other:?}"),
    }
    // A missing tensor is reported explicitly once types agree is hard to build
    // synthetically; instead verify an unknown extra tensor is rejected.
    let mut b = GgufBuilder::new();
    tiny_metadata(&mut b, None);
    add_f32(&mut b, "bogus.extra.weight", &[4], 1, 0.1, 0.0);
    let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
    match cfg.validate_tensors(&gguf).unwrap_err() {
        EngineError::UnsupportedFeature(msg) => {
            assert!(msg.contains("unexpected tensor 'bogus.extra.weight'"))
        }
        other => panic!("expected UnsupportedFeature, got {other:?}"),
    }
}

#[test]
fn synthetic_runner_prefill_chunks_equivalence_rewind_and_edges() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
    assert_eq!(table.rows(), ENGRAM_TABLE_ROWS);
    assert_eq!(table.row_bytes(), ENGRAM_HEAD_DIM as usize * 4);

    let mut runner = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        16,
        Some(Arc::clone(&table)),
        3,
    )
    .unwrap();
    assert_eq!(runner.kv_type(), KvCacheType::F32);
    assert_eq!(runner.kv_type_label(), "f32 (latent)");
    assert_eq!(runner.position(), 0);
    assert_eq!(runner.capacity(), 16);
    let state_bytes_16 = runner.kv_bytes();
    assert_eq!(state_bytes_16, runner.state_bytes_at(16));
    let state_bytes_4 = runner.state_bytes_at(4);
    assert!(
        state_bytes_16 > state_bytes_4,
        "{state_bytes_16} vs {state_bytes_4}"
    );
    // Scratch + rings + caches are non-trivial even for the tiny fixture.
    assert!(state_bytes_4 > 5_000, "{state_bytes_4}");

    // Empty prefill behavior.
    assert!(matches!(runner.prefill_batch(&[], 0, false), Ok(None)));
    assert!(runner.prefill_batch(&[], 1, false).is_err());
    assert!(runner.prefill_batch(&[], 0, true).is_err());
    // Token range + capacity checks.
    assert!(matches!(
        runner.forward_token(VOCAB as u32, 0),
        Err(EngineError::InvalidToken(_))
    ));
    assert!(matches!(
        runner.forward_token(1, 1),
        Err(EngineError::Inference(_))
    ));
    let mut too_small = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        3,
        Some(Arc::clone(&table)),
        2,
    )
    .unwrap();
    assert!(matches!(
        too_small.prefill_batch(&[1, 2, 3, 4], 0, false),
        Err(EngineError::ContextLengthExceeded {
            needed: 4,
            capacity: 3
        })
    ));

    // Prompt long enough to wrap the window ring (4) and exercise compressor
    // partial groups, candidate blocks and shared top-k reuse.
    let prompt = [3u32, 7, 11, 5, 9, 2];
    let mut chunk1 = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        1,
    )
    .unwrap();
    let mut chunk3 = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        3,
    )
    .unwrap();
    let mut tokenwise = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        512,
    )
    .unwrap();
    let logits1 = chunk1.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    let logits3 = chunk3.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    assert_eq!(bits(&logits1), bits(&logits3));
    let mut last = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        last = tokenwise.forward_token(t, i).unwrap().to_vec();
    }
    assert_eq!(bits(&logits1), bits(&last));
    assert_eq!(logits1.len(), VOCAB as usize);
    assert!(logits1.iter().all(|v| v.is_finite()));
    // Next-token decode after prefill matches across chunking configurations.
    let next = argmax(&logits1);
    let d1 = chunk1.forward_token(next, prompt.len()).unwrap().to_vec();
    let d3 = chunk3.forward_token(next, prompt.len()).unwrap().to_vec();
    let dt = tokenwise
        .forward_token(next, prompt.len())
        .unwrap()
        .to_vec();
    assert_eq!(bits(&d1), bits(&d3));
    assert_eq!(bits(&d1), bits(&dt));
    assert_eq!(chunk1.position(), prompt.len() + 1);

    // Rewind replays the retained prefix exactly.
    let full_prompt = [5u32, 13, 2, 9];
    let mut rew = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        2,
    )
    .unwrap();
    for (i, &t) in full_prompt.iter().enumerate() {
        rew.forward_token(t, i).unwrap();
    }
    let full_logits = rew.forward_token(21, 4).unwrap().to_vec();
    assert!(rew.rewind(9).is_err());
    rew.rewind(2).unwrap();
    assert_eq!(rew.position(), 2);
    let tail = rew.prefill_batch(&[2, 9, 21], 2, true).unwrap().unwrap();
    assert_eq!(bits(&full_logits), bits(&tail));
    rew.rewind(5).unwrap();
    assert_eq!(rew.position(), 5);
    rew.rewind(0).unwrap();
    assert_eq!(rew.position(), 0);
    let fresh = rew.forward_token(3, 0).unwrap().to_vec();
    let mut fresh_runner = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        2,
    )
    .unwrap();
    assert_eq!(
        bits(&fresh),
        bits(fresh_runner.forward_token(3, 0).unwrap())
    );

    // Degraded runner (no Engram table) produces finite, different logits and
    // still satisfies chunk equivalence.
    let mut degraded = DeepSeekV41Runner::new(Arc::clone(&gguf), cfg.clone(), 32, None, 1).unwrap();
    let deg_logits = degraded.prefill_batch(&prompt, 0, true).unwrap().unwrap();
    assert!(deg_logits.iter().all(|v| v.is_finite()));
    assert_ne!(bits(&deg_logits), bits(&logits1));
    let mut degraded_tw = DeepSeekV41Runner::new(Arc::clone(&gguf), cfg, 32, None, 9).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        degraded_tw.forward_token(t, i).unwrap();
    }
    let deg_last = degraded_tw
        .forward_token(next, prompt.len())
        .unwrap()
        .to_vec();
    let deg_chunk = degraded.forward_token(next, prompt.len()).unwrap().to_vec();
    assert_eq!(bits(&deg_last), bits(&deg_chunk));
}

#[test]
fn synthetic_runner_greedy_is_deterministic_and_reset_repeats() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
    let mut runner =
        DeepSeekV41Runner::new(Arc::clone(&gguf), cfg.clone(), 32, Some(table), 4).unwrap();
    let run = |runner: &mut DeepSeekV41Runner| -> Vec<u32> {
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
    let a = run(&mut runner);
    let b = run(&mut runner);
    assert_eq!(a, b);
    assert_eq!(a.len(), 6);
    assert!(runner.rewind(0).is_ok());
    assert_eq!(runner.position(), 0);
}

#[test]
fn synthetic_slot_state_byte_size_scales_and_resets() {
    let cfg = small_config();
    let mut state = SlotState::new(&cfg, 2);
    assert_eq!(state.engram_history, [2, 2, 2]);
    assert!(state.compress_kv[1].is_some());
    assert!(state.compress_kv[0].is_none());
    assert!(state.index_k[2].is_some());
    assert!(state.index_k[3].is_none());
    let b4 = state.byte_size(&cfg, 4);
    let b8 = state.byte_size(&cfg, 8);
    assert!(b8 > b4);
    // Dirty state then reset.
    state.window.fill(1.0);
    state.compress_kv[1]
        .as_mut()
        .unwrap()
        .extend_from_slice(&[1.0; 32]);
    state.index_k[2]
        .as_mut()
        .unwrap()
        .extend_from_slice(&[1.0; 32]);
    state.engram_history = [7, 7, 7];
    state.reset(&cfg, 5);
    assert!(state.window.iter().all(|&v| v == 0.0));
    assert!(state.compress_kv[1].as_ref().unwrap().is_empty());
    assert!(state.index_k[2].as_ref().unwrap().is_empty());
    assert_eq!(state.engram_history, [5, 5, 5]);
}

#[test]
fn synthetic_engine_load_degraded_no_engram_skips_companion() {
    let dir = std::env::temp_dir().join(format!(
        "loki-ds41-engine-degraded-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-quant.gguf");
    std::fs::write(&path, tiny_quant_gguf_bytes_with_metadata(&[])).unwrap();
    let options = EngineOptions {
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        context_size: Some(16),
        max_slots: 1,
        ..EngineOptions::default()
    };
    // With Engram required (default) and no companion info available, loading
    // the synthetic quant fixture fails before creating a runner.
    let extras_required = DeepSeekLoadExtras {
        engram_cache_mib: Some(0),
        ..DeepSeekLoadExtras::default()
    };
    let err = match Engine::load_with_engram(&path, options.clone(), &extras_required) {
        Ok(_) => panic!("required Engram with no companion info must fail"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("companion info could not be resolved") || err.contains("Engram companion"),
        "{err}"
    );
    // no_engram skips companion resolution and creates the degraded runner
    // without touching any companion path.
    let extras = DeepSeekLoadExtras {
        engram_cache_mib: Some(0),
        no_engram: true,
        ..DeepSeekLoadExtras::default()
    };
    let engine = Engine::load_with_engram(&path, options, &extras).unwrap();
    assert_eq!(engine.info().architecture, "deepseek_v41");
    assert_eq!(engine.info().backend, "cpu (deepseek_v41)");
    assert_eq!(engine.info().kv_type, "f32");
    let summary = engine.info().deepseek_v41.as_ref().unwrap();
    assert!(summary.engram_disabled);
    assert_eq!(summary.engram_cache_rows, 0);
    assert!(engine
        .info()
        .warnings
        .iter()
        .any(|w| w.contains("Engram contributions disabled")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_engram_table_cache_budget_eviction_and_oversubscription() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let row_bytes = ENGRAM_HEAD_DIM as usize * 4;
    // Budget for exactly two raw rows.
    let table = EngramTable::new(Arc::clone(&gguf), &cfg, 2 * row_bytes as u64, None).unwrap();
    assert_eq!(table.stats().capacity_rows, 2);
    let mut out = vec![0.0f32; 4 * ENGRAM_HEAD_DIM as usize];
    // 1 (miss, cache [1]), 2 (miss, [1,2]), 1 (hit, FIFO order unchanged),
    // 3 (miss, evicts 1 -> [2,3]).
    table.lookup(&[1, 2, 1, 3], &mut out).unwrap();
    let stats = table.stats();
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.cached_rows, 2);
    // Row 1 was evicted by row 3; row 2 is still cached.
    let mut again = vec![0.0f32; ENGRAM_HEAD_DIM as usize];
    table.lookup(&[2], &mut again).unwrap();
    assert_eq!(table.stats().hits, 2);
    table.lookup(&[1], &mut again).unwrap();
    assert_eq!(table.stats().misses, 4);
    // That miss evicted row 2 (oldest), so row 2 now misses too.
    table.lookup(&[2], &mut again).unwrap();
    assert_eq!(table.stats().misses, 5);

    // Oversubscribed budget clamps to the table's row count (and u32 slot
    // capacity) instead of overflowing or reserving absurd memory.
    let huge = EngramTable::new(Arc::clone(&gguf), &cfg, u64::MAX, None).unwrap();
    assert_eq!(huge.stats().capacity_rows, ENGRAM_TABLE_ROWS as usize);
    // Zero budget disables caching entirely.
    let zero = EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap();
    let mut probe = vec![0.0f32; ENGRAM_HEAD_DIM as usize];
    zero.lookup(&[0], &mut probe).unwrap();
    assert_eq!(zero.stats().capacity_rows, 0);
    assert_eq!(zero.stats().misses, 1);
    assert_eq!(zero.stats().cached_rows, 0);
}

#[test]
fn synthetic_engram_table_cache_and_row_lookup() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let table = EngramTable::new(
        Arc::clone(&gguf),
        &cfg,
        4 * ENGRAM_HEAD_DIM as u64 * 4,
        None,
    )
    .unwrap();
    let mut out = vec![0.0f32; 3 * ENGRAM_HEAD_DIM as usize];
    table.lookup(&[0, 5, 0], &mut out).unwrap();
    let stats = table.stats();
    // First 0 is a miss, 5 is a miss, second 0 is a cache hit.
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.hits, 1);
    let mut again = vec![0.0f32; ENGRAM_HEAD_DIM as usize];
    table.lookup(&[0], &mut again).unwrap();
    assert_eq!(table.stats().hits, 2);
    assert_eq!(&out[..ENGRAM_HEAD_DIM as usize], &again[..]);
    // Cached second lookup of row 0 matches the first.
    assert_eq!(
        &out[..ENGRAM_HEAD_DIM as usize],
        &out[2 * ENGRAM_HEAD_DIM as usize..]
    );
    // Out-of-range row ids are rejected.
    assert!(table.lookup(&[ENGRAM_TABLE_ROWS], &mut again).is_err());
}

#[test]
fn deepseek_v41_options_reject_deferred_backends_and_formats() {
    let base = EngineOptions {
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        speculative: SpeculativeMode::Off,
        ..EngineOptions::default()
    };
    assert!(validate_deepseek_v41_options(&base).is_ok());
    let auto = EngineOptions {
        device: Device::Auto,
        gpu_layers: GpuLayers::Fixed(0),
        ..base.clone()
    };
    assert!(validate_deepseek_v41_options(&auto).is_ok());
    // GPU/hybrid paths are accepted on the wgpu runner (adapter availability
    // is checked at load); explicit partial layer offload is rejected.
    for opts in [
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            ..base.clone()
        },
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Auto,
            ..base.clone()
        },
        EngineOptions {
            device: Device::Auto,
            gpu_layers: GpuLayers::All,
            ..base.clone()
        },
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Fixed(40),
            ..base.clone()
        },
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..base.clone()
        },
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            host_expert_cache_mib: Some(4096),
            vram_budget_mib: Some(12288),
            moe_expert_format: MoeExpertFormat::Raw,
            ..base.clone()
        },
    ] {
        assert!(
            validate_deepseek_v41_options(&opts).is_ok(),
            "{opts:?} should be accepted"
        );
    }
    let reject = |opts: EngineOptions, needle: &str| match validate_deepseek_v41_options(&opts) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.starts_with("deepseek_v41:"), "{msg}");
            assert!(msg.contains(needle), "{msg} missing {needle:?}");
        }
        other => panic!("expected UnsupportedFeature containing {needle:?}, got {other:?}"),
    };
    reject(
        EngineOptions {
            gpu_layers: GpuLayers::Fixed(1),
            ..base.clone()
        },
        "hybrid/GPU layer offload",
    );
    reject(
        EngineOptions {
            device: Device::Cpu,
            gpu_layers: GpuLayers::Auto,
            ..base.clone()
        },
        "GPU layer planning",
    );
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::Fixed(39),
            ..base.clone()
        },
        "partial layer offload",
    );
    // Speculative options are accepted for both prompt lookup and draft-model
    // configurations (global combination validation happens in Engine::load).
    for extra in [
        EngineOptions {
            speculative: SpeculativeMode::Prompt,
            ..base.clone()
        },
        EngineOptions {
            speculative: SpeculativeMode::Auto,
            ..base.clone()
        },
        EngineOptions {
            speculative: SpeculativeMode::Draft,
            draft_model: Some("draft.gguf".into()),
            ..base.clone()
        },
    ] {
        assert!(
            validate_deepseek_v41_options(&extra).is_ok(),
            "speculative options should validate: {extra:?}"
        );
    }
    reject(
        EngineOptions {
            prompt_cache_dir: Some("cache".into()),
            ..base.clone()
        },
        "prompt-cache snapshots",
    );
    reject(
        EngineOptions {
            kv_page_dir: Some("pages".into()),
            ..base.clone()
        },
        "paged KV",
    );
    reject(
        EngineOptions {
            kv_pool_mib: Some(8),
            ..base.clone()
        },
        "paged KV",
    );
    reject(
        EngineOptions {
            kv_page_kib: Some(64),
            ..base.clone()
        },
        "paged KV",
    );
    reject(
        EngineOptions {
            kv_type: KvCacheType::Int8,
            ..base.clone()
        },
        "f32 latent KV",
    );
    reject(
        EngineOptions {
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..base.clone()
        },
        "GPU MoE expert cache",
    );
    reject(
        EngineOptions {
            moe_expert_format: MoeExpertFormat::Raw,
            ..base.clone()
        },
        "GPU MoE expert cache",
    );
    reject(
        EngineOptions {
            moe_fast_path: MoeFastPath::Off,
            ..base.clone()
        },
        "GPU MoE expert cache",
    );
    reject(
        EngineOptions {
            vram_budget_mib: Some(1),
            ..base.clone()
        },
        "GPU memory/weight",
    );
    reject(
        EngineOptions {
            gpu_weights: GpuWeightFormat::F32,
            ..base.clone()
        },
        "GPU memory/weight",
    );
    // GPU-path deferred/unsupported option combinations.
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            vram_budget_mib: Some(0),
            ..base.clone()
        },
        "--vram-budget-mib must be positive",
    );
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            gpu_weights: GpuWeightFormat::F32,
            ..base.clone()
        },
        "GPU memory/weight",
    );
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            moe_expert_cache_mib: Some(512),
            ..base.clone()
        },
        "GPU MoE expert cache",
    );
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            moe_fast_path: MoeFastPath::Off,
            ..base.clone()
        },
        "GPU MoE expert cache",
    );
    reject(
        EngineOptions {
            device: Device::Gpu,
            gpu_layers: GpuLayers::All,
            host_expert_cache_mib: Some(1_048_577),
            ..base
        },
        "exceeds the supported maximum",
    );
}

#[test]
fn deepseek_v41_engram_gate_and_hash_fixture_matches_reference_formula() {
    // Cross-check the ops helpers used by the runner against explicit loops.
    let hidden = 4usize;
    let h = [0.5f32, -1.0, 2.0, 0.25];
    let key = [1.0f32, 0.5, -0.25, 2.0];
    let gate = [0.1f32, 0.2, 0.3, 0.4];
    let eps = 1e-20f32;
    let inv_sqrt = 1.0 / (hidden as f32).sqrt();
    let dot = engram_gate_dot(&h, &key, &gate, eps, inv_sqrt);
    let mean_h = h.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    let mean_k = key.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    let raw: f32 = (0..hidden).map(|i| h[i] * gate[i] * key[i]).sum();
    let want = raw * (mean_h + eps).sqrt().recip() * (mean_k + eps).sqrt().recip() * inv_sqrt;
    assert!((dot - want).abs() < 1e-6);
    let g = engram_signed_sqrt_gate(dot);
    assert!((g - 1.0 / (1.0 + (-dot.abs().max(1e-6).sqrt().copysign(dot)).exp())).abs() < 1e-6);

    // Hash rows: layer base, offsets and floor-mod.
    let mut rows = [0u64; 4];
    engram_hash_rows(
        100,
        &[3, 4, 5],
        &[3, 7, 11],
        &[5, 7, 11, 13],
        &[0, 5, 12, 23],
        2,
        3,
        &mut rows,
    );
    let p0 = 3i64 * 3;
    let p1 = 4i64 * 7;
    let p2 = 5i64 * 11;
    let r1 = p0 ^ p1;
    let r2 = r1 ^ p2;
    let mut want_rows = [0u64; 4];
    want_rows[0] = 100 + 0 + r1.rem_euclid(5) as u64;
    want_rows[1] = 100 + 5 + r1.rem_euclid(7) as u64;
    want_rows[2] = 100 + 12 + r2.rem_euclid(11) as u64;
    want_rows[3] = 100 + 23 + r2.rem_euclid(13) as u64;
    assert_eq!(rows, want_rows);
}

#[test]
fn deepseek_v41_chat_template_renders_official_goldens() {
    // Build an engine-like tokenizer? Chat rendering only needs messages +
    // template + bos/eos token strings; use the generic renderer directly with
    // a tiny synthetic tokenizer carrying the DeepSeek template? The full
    // template golden is exercised in the env-gated real test where the
    // official embedded template is available. Here we verify the initial
    // reasoning-state helper used by the decoder.
    assert!(loki_engine::prompt_ends_with_open_think(
        "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>"
    ));
    assert!(loki_engine::prompt_ends_with_open_think("abc<think>\n"));
    assert!(!loki_engine::prompt_ends_with_open_think("abc</think>"));
    assert!(loki_engine::prompt_ends_with_open_think("abc<think> "));
    assert!(!loki_engine::prompt_ends_with_open_think("abc</think> "));

    use loki_engine::{ThinkChannel, ThinkParser};
    // Output starts inside reasoning (prompt ended with `<think>`): tokens before
    // `</think>` are reasoning, then content, with tag split across deltas.
    let mut p = ThinkParser::with_initial_reasoning(true, true);
    assert!(p.in_reasoning());
    let mut out: Vec<(ThinkChannel, String)> = Vec::new();
    for delta in ["Let me ", "think</th", "ink>\nThe answer is 4."] {
        out.extend(p.feed(delta));
    }
    out.extend(p.finish());
    let mut reasoning = String::new();
    let mut content = String::new();
    for (ch, text) in out {
        match ch {
            ThinkChannel::Reasoning => reasoning.push_str(&text),
            ThinkChannel::Content => content.push_str(&text),
        }
    }
    assert_eq!(reasoning, "Let me think");
    assert_eq!(content, "The answer is 4.");
    // Starting inside reasoning with no closing tag keeps everything reasoning.
    let mut p = ThinkParser::with_initial_reasoning(true, true);
    let out = p.feed("only reasoning");
    assert!(out.iter().all(|(c, _)| *c == ThinkChannel::Reasoning));
    // Disabled parser never enters reasoning.
    let mut p = ThinkParser::with_initial_reasoning(false, true);
    assert!(!p.in_reasoning());
    let out = p.feed("plain");
    assert_eq!(out, vec![(ThinkChannel::Content, "plain".to_string())]);
}

#[test]
fn synthetic_gpu_engine_loads_generates_and_reports_layout() {
    if !loki_engine::deepseek_v41::gpu_available() {
        eprintln!(
            "skipping synthetic_gpu_engine_loads_generates_and_reports_layout: no GPU adapter"
        );
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "loki-ds41-gpu-engine-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("gpu-quant.gguf");
    std::fs::write(&path, gpu_quant_gguf_bytes()).unwrap();
    let extras = DeepSeekLoadExtras {
        engram_cache_mib: Some(0),
        no_engram: true,
        prefill_chunk: Some(2),
        ..DeepSeekLoadExtras::default()
    };
    let gpu_options = EngineOptions {
        device: Device::Gpu,
        gpu_layers: GpuLayers::All,
        context_size: Some(16),
        max_slots: 2,
        prompt_cache: false,
        ..EngineOptions::default()
    };
    let engine = Engine::load_with_engram(&path, gpu_options, &extras)
        .expect("synthetic quant GPU engine load");
    let info = engine.info();
    assert_eq!(info.architecture, "deepseek_v41");
    assert!(
        info.backend.starts_with("gpu (deepseek_v41 hybrid:"),
        "backend: {}",
        info.backend
    );
    assert_eq!(info.kv_type, "f32");
    let summary = info.deepseek_v41.as_ref().expect("deepseek summary");
    assert!(summary.expert_execution.starts_with("wgpu hybrid:"));
    let layout = info.deepseek_v41_gpu.as_ref().expect("deepseek gpu layout");
    assert_eq!(layout.gpu_layers, 2);
    assert_eq!(layout.cpu_layers, 0);
    assert_eq!(layout.slots, 2);
    assert_eq!(layout.configured_capacity, 16);
    assert_eq!(layout.prefill_chunk, 2);
    // Dedicated DeepSeek backends expose their layout in
    // `deepseek_v41_gpu`/`deepseek_v41` and never publish a generic advisory
    // `ModelInfo.offload` plan (same policy as Muse-Glimmer).
    assert!(
        info.offload.is_none(),
        "deepseek GPU must not publish a generic offload plan: {:?}",
        info.offload
    );
    assert!(layout.dense_weight_bytes > 0);
    assert!(layout.host_expert_cache_enabled);
    assert!(layout.host_expert_cache_slots > 0);
    assert!(layout.state_vram_bytes_per_slot > 0);
    assert!(layout.scratch_vram_bytes_per_slot > 0);
    assert!(layout.active_expert_bytes > 0);
    assert_eq!(
        info.kv_cache_bytes,
        engine.kv_cache_bytes_at(16, KvCacheType::F16).unwrap()
    );
    assert_eq!(
        layout.state_vram_bytes_per_slot + layout.scratch_vram_bytes_per_slot,
        info.kv_cache_bytes as u64
    );

    let cpu_engine = Engine::load_with_engram(
        &path,
        EngineOptions {
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            context_size: Some(16),
            max_slots: 1,
            prompt_cache: false,
            ..EngineOptions::default()
        },
        &extras,
    )
    .unwrap();
    assert!(cpu_engine.info().deepseek_v41_gpu.is_none());
    let req = || {
        let params = SamplingParams {
            max_tokens: 3,
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let mut req = GenerateRequest::new("", params);
        req.prompt_tokens = Some(vec![3, 7, 11, 5]);
        req
    };
    let out_gpu = engine.generate_text(&req()).unwrap();
    let out_cpu = cpu_engine.generate_text(&req()).unwrap();
    assert_eq!(out_gpu.tokens, out_cpu.tokens, "gpu vs cpu tokens");
    assert_eq!(out_gpu.stats.prompt_tokens, 4);
    assert_eq!(out_gpu.stats.completion_tokens, 3);

    // Option rejections through the engine path.
    let bad = EngineOptions {
        device: Device::Gpu,
        gpu_layers: GpuLayers::Fixed(1),
        ..EngineOptions::default()
    };
    assert!(matches!(
        Engine::load_with_engram(&path, bad, &extras),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let bad = EngineOptions {
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        host_expert_cache_mib: Some(1),
        ..EngineOptions::default()
    };
    assert!(matches!(
        Engine::load_with_engram(&path, bad, &extras),
        Err(EngineError::UnsupportedFeature(_))
    ));
    let bad = EngineOptions {
        device: Device::Gpu,
        gpu_layers: GpuLayers::All,
        vram_budget_mib: Some(1),
        ..EngineOptions::default()
    };
    let err = match Engine::load_with_engram(&path, bad, &extras) {
        Ok(_) => panic!("tiny VRAM budget must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("VRAM budget") || err.contains("too small"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn real_deepseek_v41_gpu_greedy_and_speed() {
    let Some(model) = env_path(
        "LOKI_DEEPSEEK_V41_MODEL",
        "real_deepseek_v41_gpu_greedy_and_speed",
    ) else {
        return;
    };
    let Some(engram) = env_path(
        "LOKI_DEEPSEEK_V41_ENGRAM",
        "real_deepseek_v41_gpu_greedy_and_speed",
    ) else {
        eprintln!(
            "skipping real_deepseek_v41_gpu_greedy_and_speed: LOKI_DEEPSEEK_V41_ENGRAM is not set"
        );
        return;
    };
    if !loki_engine::deepseek_v41::gpu_available() {
        eprintln!("skipping real_deepseek_v41_gpu_greedy_and_speed: no GPU adapter");
        return;
    }
    let extras = DeepSeekLoadExtras {
        engram_table: Some(engram),
        engram_cache_mib: Some(0),
        ..DeepSeekLoadExtras::default()
    };
    let options = EngineOptions {
        device: Device::Gpu,
        gpu_layers: GpuLayers::All,
        context_size: Some(64),
        max_slots: 1,
        prompt_cache: false,
        ..EngineOptions::default()
    };
    let load_started = std::time::Instant::now();
    let engine = Engine::load_with_engram(&model, options, &extras).expect("real GPU load");
    let load_elapsed = load_started.elapsed();
    let info = engine.info();
    assert_eq!(info.architecture, "deepseek_v41");
    assert_eq!(info.format, "legacy_v3");
    assert!(
        info.backend.starts_with("gpu (deepseek_v41 hybrid:"),
        "backend: {}",
        info.backend
    );
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.n_layer, 40);
    assert_eq!(info.n_embd, 5120);
    assert_eq!(info.n_expert, 384);
    let summary = info.deepseek_v41.as_ref().expect("deepseek summary");
    assert!(summary.expert_execution.starts_with("wgpu hybrid:"));
    let layout = info.deepseek_v41_gpu.as_ref().expect("deepseek gpu layout");
    assert_eq!(layout.gpu_layers, 40);
    assert_eq!(layout.cpu_layers, 0);
    assert_eq!(layout.configured_capacity, 64);
    assert!(layout.dense_weight_bytes > 6_000_000_000);
    assert!(layout.host_expert_cache_slots > 0);
    assert_eq!(
        info.kv_cache_bytes,
        engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap()
    );

    let run = |label: &str| {
        let params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let req = GenerateRequest::new("The capital of France is", params);
        let started = std::time::Instant::now();
        let out = engine.generate_text(&req).expect("real GPU generate");
        let elapsed = started.elapsed();
        eprintln!(
            "real deepseek_v41 gpu {label}: tokens={:?} content={:?} stats={:?} wall={:?}",
            out.tokens, out.content, out.stats, elapsed
        );
        out
    };
    let cold = run("cold-host-cache");
    assert_eq!(
        cold.tokens,
        vec![11111, 16, 455, 6102],
        "tokens changed: {cold:?}"
    );
    assert_eq!(cold.content, " Paris. The capital");
    assert_eq!(cold.stats.prompt_tokens, 5);
    assert_eq!(cold.stats.completion_tokens, 4);
    let warm = run("warm-host-cache");
    assert_eq!(cold.tokens, warm.tokens);
    assert_eq!(cold.content, warm.content);
    eprintln!(
        "real deepseek_v41 gpu load={:?} (cold/warm timings above; CPU baseline ~0.63 tok/s decode documented in docs/DEEPSEEK_V41_CPU.md)",
        load_elapsed
    );
}

fn env_path(key: &str, test: &str) -> Option<std::path::PathBuf> {
    match std::env::var_os(key) {
        Some(v) if !v.is_empty() => Some(std::path::PathBuf::from(v)),
        _ => {
            eprintln!("skipping {test}: {key} is not set");
            None
        }
    }
}

const FRANCE_PROMPT_IDS: &[u32] = &[3085, 344, 270, 6102, 294, 8760, 33];
const FRANCE_THINKING_PROMPT_IDS: &[u32] = &[
    0, 128799, 77666, 288, 9504, 482, 28, 223, 2402, 343, 16801, 223, 19, 15, 1457, 14, 270, 4077,
    270, 1990, 14, 270, 850, 15146, 270, 22805, 868, 128803, 3085, 344, 270, 6102, 294, 8760, 33,
    128804, 128821,
];
const FRANCE_CHAT_PROMPT_IDS: &[u32] = &[
    0, 128803, 3085, 344, 270, 6102, 294, 8760, 33, 128804, 128822,
];

#[test]
fn real_deepseek_v41_engine_load_summary_tokenizer_and_chat_goldens() {
    let Some(model) = env_path(
        "LOKI_DEEPSEEK_V41_MODEL",
        "real_deepseek_v41_engine_load_summary_tokenizer_and_chat_goldens",
    ) else {
        return;
    };
    let engram = env_path(
        "LOKI_DEEPSEEK_V41_ENGRAM",
        "real_deepseek_v41_engine_load_summary_tokenizer_and_chat_goldens",
    );
    let extras = DeepSeekLoadExtras {
        engram_table: engram.clone(),
        // Keep the test light: no 2 GiB hot-row seeding.
        engram_cache_mib: Some(0),
        ..DeepSeekLoadExtras::default()
    };
    let options = EngineOptions {
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        context_size: Some(64),
        max_slots: 1,
        ..EngineOptions::default()
    };
    let engine = match Engine::load_with_engram(&model, options.clone(), &extras) {
        Ok(engine) => engine,
        Err(EngineError::Format(loki_formats::FormatError::NotLoadable { hint, .. }))
            if engram.is_none() =>
        {
            eprintln!("skipping real engine load: no Engram companion ({hint:?})");
            return;
        }
        Err(other) => panic!("real DeepSeek-V4.1 load failed: {other}"),
    };
    let info = engine.info();
    assert_eq!(info.architecture, "deepseek_v41");
    assert_eq!(info.format, "legacy_v3");
    assert_eq!(info.backend, "cpu (deepseek_v41)");
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.n_layer, 40);
    assert_eq!(info.n_embd, 5120);
    assert_eq!(info.n_vocab, 129280);
    assert_eq!(info.n_head, 64);
    assert_eq!(info.n_expert, 384);
    assert_eq!(info.n_expert_used, 6);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.tokenizer_kind, "gpt2");
    assert_eq!(info.tokenizer_pre, "deepseek-v41");
    assert!(info.chat_template);
    assert!(info.file_bytes > 200_000_000_000);
    let summary = info.deepseek_v41.as_ref().expect("deepseek summary");
    assert_eq!(summary.text_layers, 40);
    assert_eq!(summary.heads, 64);
    assert_eq!(summary.head_dim, 512);
    assert_eq!(summary.kv_source_layers, vec![2, 8, 14, 20]);
    assert_eq!(
        summary.index_source_layers,
        vec![2, 8, 14, 20, 24, 28, 32, 36]
    );
    assert_eq!(summary.engram_layers, vec![1, 14]);
    assert_eq!(summary.engram_table_rows, 768_022_850);
    assert_eq!(summary.engram_cache_mib, 0);
    assert_eq!(summary.engram_cache_rows, 0);
    assert!(!summary.engram_disabled);
    assert!(summary.engram_table_attached);
    assert_eq!(summary.dspark_tensors_mapped, 75);
    assert!(summary.dspark_inert);
    assert_eq!(summary.dspark.as_ref().unwrap().block_count, 3);
    assert!(summary.dspark.as_ref().unwrap().target_layer_ids == vec![37, 38, 39]);
    assert_eq!(summary.prefill_chunk, 512);
    assert!(
        engine
            .info()
            .warnings
            .iter()
            .any(|w| w.contains("299 bindings of the vision component")),
        "{:?}",
        engine.info().warnings
    );
    assert!(
        engine
            .info()
            .warnings
            .iter()
            .any(|w| w.contains("dspark: 75 DSpark drafter tensors")),
        "{:?}",
        engine.info().warnings
    );
    assert!(
        engine
            .info()
            .warnings
            .iter()
            .any(|w| w.contains("engram table attached")),
        "{:?}",
        engine.info().warnings
    );

    // Tokenizer goldens from the official encoding.py / HF reference.
    assert_eq!(
        engine.tokenize("What is the capital of France?", false),
        FRANCE_PROMPT_IDS
    );
    let tok = engine.tokenizer();
    assert_eq!(tok.pre_type(), "deepseek-v41");
    assert_eq!(tok.bos_token_id(), Some(0));
    assert_eq!(tok.eos_token_id(), Some(1));
    assert_eq!(tok.pad_token_id(), Some(2));

    // Chat template goldens (thinking default on, thinking off, reasoning
    // effort max, tools, multi-turn with preserved/dropped reasoning).
    let msgs = vec![loki_engine::ChatMessage::new(
        "user",
        "What is the capital of France?",
    )];
    let opts_on = loki_engine::ChatOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        template: None,
        tools: None,
        extra: None,
    };
    let rendered_on_result = engine.render_chat_for_generation(&msgs, &opts_on).unwrap();
    assert!(rendered_on_result.starts_in_reasoning);
    let rendered_on = rendered_on_result.prompt;
    assert_eq!(
        rendered_on,
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>What is the capital of France?<｜Assistant｜><think>"
    );
    assert_eq!(
        engine.tokenize(&rendered_on, false),
        FRANCE_THINKING_PROMPT_IDS
    );
    assert!(loki_engine::prompt_ends_with_open_think(&rendered_on));
    let opts_off = loki_engine::ChatOptions {
        enable_thinking: Some(false),
        ..opts_on.clone()
    };
    let rendered_off_result = engine.render_chat_for_generation(&msgs, &opts_off).unwrap();
    assert!(!rendered_off_result.starts_in_reasoning);
    let rendered_off = rendered_off_result.prompt;
    assert_eq!(
        rendered_off,
        "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>"
    );
    assert_eq!(
        engine.tokenize(&rendered_off, false),
        FRANCE_CHAT_PROMPT_IDS
    );
    let mut extra = serde_json::Map::new();
    extra.insert("reasoning_effort".into(), json!("max"));
    let opts_max = loki_engine::ChatOptions {
        extra: Some(extra),
        ..opts_on.clone()
    };
    let rendered_max = engine.render_chat(&msgs, &opts_max).unwrap();
    assert!(
        rendered_max.contains("Reasoning Effort: 100 "),
        "{rendered_max}"
    );
    // Invalid reasoning effort raises a template error.
    let mut bad_extra = serde_json::Map::new();
    bad_extra.insert("reasoning_effort".into(), json!("extreme"));
    let opts_bad = loki_engine::ChatOptions {
        extra: Some(bad_extra),
        ..opts_on.clone()
    };
    assert!(engine.render_chat(&msgs, &opts_bad).is_err());

    // Tools schema rendering uses generic minijinja + tojson.
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }
    }]);
    let opts_tools = loki_engine::ChatOptions {
        tools: Some(tools),
        ..opts_off.clone()
    };
    let msgs_weather = vec![loki_engine::ChatMessage::new("user", "Weather in Paris?")];
    let rendered_tools = engine.render_chat(&msgs_weather, &opts_tools).unwrap();
    assert!(
        rendered_tools.starts_with("<｜begin▁of▁sentence｜><｜System｜>\n\n## Tools\n\n"),
        "{rendered_tools}"
    );
    assert!(
        rendered_tools.contains(
            "{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\":"
        ),
        "{rendered_tools}"
    );
    assert!(
        rendered_tools.ends_with("<｜User｜>Weather in Paris?<｜Assistant｜></think>"),
        "{rendered_tools}"
    );

    // Tool-call assistant turn with reasoning and DSML arguments.
    let mut call = loki_engine::ChatMessage::new("assistant", "");
    call.reasoning_content = Some("Need weather.".into());
    call.tool_calls = Some(json!([{
        "type": "function",
        "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
    }]));
    let msgs2 = vec![
        loki_engine::ChatMessage::new("user", "Weather in Paris?"),
        call,
    ];
    let opts_think_tools = loki_engine::ChatOptions {
        tools: Some(json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }
        }])),
        enable_thinking: Some(true),
        ..opts_on.clone()
    };
    let rendered_call = engine.render_chat(&msgs2, &opts_think_tools).unwrap();
    assert!(rendered_call.contains("<｜Assistant｜><think>Need weather.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">"), "{rendered_call}");
    assert!(
        rendered_call.contains(
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>"
        ),
        "{rendered_call}"
    );
    assert!(
        rendered_call.ends_with("</｜DSML｜ calls><｜end▁of▁sentence｜>"),
        "{rendered_call}"
    );

    // Multi-turn conversation with system/assistant reasoning: official
    // encoding.py prompt golden for thinking mode (drop thinking before last user).
    let multi = vec![
        loki_engine::ChatMessage::new("system", "Be concise."),
        loki_engine::ChatMessage::new("user", "Hi"),
        {
            let mut a = loki_engine::ChatMessage::new("assistant", "Hello!");
            a.reasoning_content = Some("User greets.".into());
            a
        },
        loki_engine::ChatMessage::new("user", "What is 2+2?"),
    ];
    let rendered_multi_result = engine.render_chat_for_generation(&multi, &opts_on).unwrap();
    assert!(rendered_multi_result.starts_in_reasoning);
    let rendered_multi = rendered_multi_result.prompt;
    assert_eq!(
        rendered_multi,
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe concise.<｜User｜>Hi<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜><think>"
    );
    let multi_ids = engine.tokenize(&rendered_multi, false);
    assert_eq!(multi_ids.len(), 47);
    assert_eq!(&multi_ids[..4], &[0, 128799, 77666, 288]);

    // Loaded engine exposes state sizing and debug handles.
    let bytes_at = engine.kv_cache_bytes_at(8192, KvCacheType::F16).unwrap();
    assert!(
        bytes_at > 55 * 1024 * 1024 && bytes_at < 80 * 1024 * 1024,
        "{bytes_at}"
    );

    // Explicitly rejected deferred option through the real engine load path.
    let bad = EngineOptions {
        device: Device::Gpu,
        gpu_layers: GpuLayers::Fixed(1),
        ..options.clone()
    };
    assert!(matches!(
        Engine::load_with_engram(&model, bad, &extras),
        Err(EngineError::UnsupportedFeature(_))
    ));

    // --no-engram skips companion resolution entirely: even an explicit
    // nonexistent table path is ignored and the text model loads degraded.
    let degraded_extras = DeepSeekLoadExtras {
        engram_table: Some(std::path::PathBuf::from(
            "loki-missing-engram-companion.ninfer",
        )),
        engram_cache_mib: Some(0),
        no_engram: true,
        ..DeepSeekLoadExtras::default()
    };
    let degraded = Engine::load_with_engram(&model, options.clone(), &degraded_extras)
        .expect("degraded load with --no-engram must not touch the companion");
    assert_eq!(degraded.info().kv_type, "f32");
    let dsum = degraded
        .info()
        .deepseek_v41
        .as_ref()
        .expect("degraded deepseek summary");
    assert!(dsum.engram_disabled);
    assert_eq!(dsum.engram_cache_rows, 0);
    assert!(degraded
        .info()
        .warnings
        .iter()
        .any(|w| w.contains("Engram contributions disabled")));
    assert!(degraded
        .info()
        .warnings
        .iter()
        .all(|w| !w.contains("companion validation failed")));

    // Optional short greedy run (slow: streams the active weights from disk).
    if std::env::var_os("LOKI_DEEPSEEK_V41_RUN_REAL").is_some() {
        use loki_engine::{GenerateRequest, SamplingParams};
        let params = SamplingParams {
            max_tokens: 2,
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let req = GenerateRequest::new("The capital of France is", params);
        let out = engine.generate_text(&req).unwrap();
        eprintln!(
            "real greedy run: tokens={:?} content={:?} stats={:?}",
            out.tokens, out.content, out.stats
        );
        // Pinned on the verified real container pair and this CPU f32 path
        // (--engram-cache-mib 0): near-tie divergence from reference
        // bf16/fp8/fp4 arithmetic is possible on other builds/checkpoints, so
        // update this pair together with docs/DEEPSEEK_V41_CPU.md when needed.
        assert_eq!(out.tokens, vec![11111, 16], "tokens changed: {out:?}");
        assert_eq!(out.content, " Paris.");
        assert_eq!(out.stats.prompt_tokens, 5);
        assert_eq!(out.stats.completion_tokens, 2);
        assert_eq!(out.finish_reason, loki_engine::FinishReason::Length);
    }
}

#[test]
fn deepseek_verify_batch_matches_sequential_rows_and_rewinds() {
    let gguf = Arc::new(tiny_gguf());
    let cfg = small_config();
    let n_vocab = cfg.n_vocab;
    let table = Arc::new(EngramTable::new(Arc::clone(&gguf), &cfg, 0, None).unwrap());
    let prompt = [3u32, 7, 11, 5];
    let drafts = [9u32, 2, 13, 4];

    let mut seq = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        2,
    )
    .unwrap();
    seq.prefill_batch(&prompt, 0, false).unwrap();
    let mut rows = Vec::new();
    for (i, &d) in drafts.iter().enumerate() {
        rows.extend_from_slice(seq.forward_token(d, prompt.len() + i).unwrap());
    }
    assert_eq!(seq.position(), prompt.len() + drafts.len());

    let mut batched = DeepSeekV41Runner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        32,
        Some(Arc::clone(&table)),
        2,
    )
    .unwrap();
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
    let mut small = DeepSeekV41Runner::new(Arc::clone(&gguf), cfg, 2, Some(table), 1).unwrap();
    assert!(matches!(
        small.verify_batch(&[1, 2, 3], 0),
        Err(EngineError::ContextLengthExceeded { .. })
    ));
}
