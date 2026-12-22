//! Fixture, synthetic, and env-gated real-checkpoint tests for the CPU
//! MiniMax-M3.1-Flash (`minimaxm31_sakura`) backend.
//!
//! The fixture is a tiny F32 GGUF exported from the PyTorch
//! `MiniMaxM3VLForCausalLM` reference (`tests/fixtures/minimaxm3_tiny.gguf`)
//! with expected logits in `tests/data/minimaxm3_tiny_logits.json`. Real-checkpoint
//! tests run only when `LOKI_MINIMAX_M3_MODEL` names a split GGUF directory or
//! its first shard; the heavy generation test additionally requires
//! `LOKI_MINIMAX_M3_RUN=1`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use loki_engine::config::{Device, GpuLayers, KvCacheType};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest};
use loki_engine::minimaxm3::{MinimaxM3Config, MinimaxM3Model, MinimaxM3Runner, ARCH};
use loki_engine::sampler::SamplingParams;
use loki_engine::EngineError;
use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};
use serde_json::Value as JsonValue;

fn data_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(name)
}

fn tiny_gguf() -> (GgufFile, MinimaxM3Config) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("minimaxm3_tiny.gguf");
    let gguf = GgufFile::open(path).expect("open tiny fixture");
    let cfg = MinimaxM3Config::from_gguf(&gguf).expect("tiny config");
    cfg.validate_tensors(&gguf).expect("tiny tensors");
    (gguf, cfg)
}

fn golden_logits() -> (Vec<u32>, Vec<Vec<f32>>) {
    let text = std::fs::read_to_string(data_path("minimaxm3_tiny_logits.json")).unwrap();
    let value: JsonValue = serde_json::from_str(&text).unwrap();
    let ids: Vec<u32> = value["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let logits: Vec<Vec<f32>> = value["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    (ids, logits)
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max_diff = 0.0f32;
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "non-finite logit at {i}: {a}");
        let diff = (a - e).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= tol,
            "logit {i}: actual {a} vs expected {e} (diff {diff} > tol {tol})"
        );
    }
    max_diff
}

#[test]
fn tiny_fixture_config_and_inventory() {
    let (gguf, cfg) = tiny_gguf();
    assert_eq!(cfg.name, "Tiny-MiniMax-M3.1");
    assert_eq!(cfg.n_layer, 2);
    assert_eq!(cfg.n_embd, 64);
    assert_eq!(cfg.n_ff, 48);
    assert_eq!(cfg.n_ff_expert, 16);
    assert_eq!(cfg.n_head, 4);
    assert_eq!(cfg.n_head_kv, 2);
    assert_eq!(cfg.head_dim, 16);
    assert_eq!(cfg.rope_dim, 8);
    assert_eq!(cfg.n_expert, 4);
    assert_eq!(cfg.n_expert_used, 2);
    assert_eq!(cfg.leading_dense_blocks, 1);
    assert_eq!(cfg.indexer_heads, 2);
    assert_eq!(cfg.indexer_block_size, 4);
    assert_eq!(cfg.indexer_top_k, 2);
    assert_eq!(cfg.indexer_local_blocks, 1);
    assert_eq!(cfg.indexer_first_layer, 0);
    assert_eq!(gguf.tensors().len(), 38);
    let summary = cfg.summary(0);
    assert_eq!(summary.dense_layers, 1);
    assert_eq!(summary.sparse_layers, 1);
    assert_eq!(summary.hidden, 64);
    assert_eq!(summary.vocab, 32);
    assert_eq!(summary.experts, 4);
    assert_eq!(summary.experts_per_token, 2);
    assert!(summary.shared_expert);
    assert_eq!(summary.indexer_heads, 2);
    assert_eq!(summary.indexer_block_size, 4);
    assert_eq!(summary.indexer_topk_blocks, 2);
    assert_eq!(summary.indexer_local_blocks, 1);
    assert_eq!(summary.rope_dim, 8);
    assert_eq!(summary.kv_state_bytes_per_token, 384);
    assert!(!summary.sharded);
    assert_eq!(cfg.validate_capacity(256).unwrap(), 256 * 384);
}

fn tiny_tensor_specs(gguf: &GgufFile) -> Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> {
    gguf.tensors()
        .iter()
        .map(|info| {
            (
                info.name.clone(),
                info.dims.clone(),
                info.ty,
                gguf.tensor_bytes(&info.name).unwrap().to_vec(),
            )
        })
        .collect()
}

fn build_gguf_from_specs(specs: &[(String, Vec<u64>, GgmlType, Vec<u8>)]) -> GgufFile {
    let mut b = GgufBuilder::new();
    for (name, dims, ty, data) in specs {
        b.add_tensor(name.clone(), dims, *ty, data.clone());
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

fn rebuilt_tiny_tensors(
    mutate: impl FnOnce(&mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>),
) -> GgufFile {
    let (gguf, _) = tiny_gguf();
    let mut specs = tiny_tensor_specs(&gguf);
    mutate(&mut specs);
    build_gguf_from_specs(&specs)
}

#[test]
fn tiny_tensor_validation_rejects_missing_extra_shape_and_type() {
    let (_, cfg) = tiny_gguf();

    let missing = rebuilt_tiny_tensors(|specs| {
        specs.retain(|(name, _, _, _)| name != "blk.1.ffn_gate_exps.weight");
    });
    let err = cfg.validate_tensors(&missing).unwrap_err();
    assert!(
        matches!(&err, EngineError::MissingTensor(name) if name == "blk.1.ffn_gate_exps.weight"),
        "{err}"
    );

    let extra = rebuilt_tiny_tensors(|specs| {
        specs.push((
            "blk.2.attn_norm.weight".into(),
            vec![64],
            GgmlType::F32,
            vec![0u8; 64 * 4],
        ));
    });
    let err = cfg.validate_tensors(&extra).unwrap_err();
    assert!(
        matches!(&err, EngineError::UnsupportedFeature(msg) if msg.contains("blk.2.attn_norm.weight")),
        "{err}"
    );

    let wrong_shape = rebuilt_tiny_tensors(|specs| {
        let (_, dims, ty, data) = specs
            .iter_mut()
            .find(|(name, _, _, _)| name == "blk.0.attn_q.weight")
            .unwrap();
        *dims = vec![64, 32];
        *ty = GgmlType::F32;
        *data = vec![0u8; 64 * 32 * 4];
    });
    let err = cfg.validate_tensors(&wrong_shape).unwrap_err();
    assert!(
        matches!(&err, EngineError::TensorShape { name, .. } if name == "blk.0.attn_q.weight"),
        "{err}"
    );

    let wrong_type = rebuilt_tiny_tensors(|specs| {
        let (_, _, ty, data) = specs
            .iter_mut()
            .find(|(name, _, _, _)| name == "blk.0.attn_norm.weight")
            .unwrap();
        *ty = GgmlType::F16;
        *data = vec![0u8; 64 * 2];
    });
    let err = cfg.validate_tensors(&wrong_type).unwrap_err();
    assert!(
        matches!(&err, EngineError::UnsupportedTensorType { name, ty } if name == "blk.0.attn_norm.weight" && ty.contains("F16")),
        "{err}"
    );
}

#[test]
fn tiny_multichunk_prefill_matches_sequential_and_split_prefill() {
    let (gguf, cfg) = tiny_gguf();
    let model = Arc::new(MinimaxM3Model::new(Arc::new(gguf), cfg, 0).unwrap());
    // 70 tokens exercise 32-token chunks and MSA selection across >16 blocks
    // (block size 4, top-2 blocks, 1 forced local block).
    let ids: Vec<u32> = (0..70).map(|i| ((i * 7 + 3) % 30 + 1) as u32).collect();

    let mut sequential = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    let mut seq_last = Vec::new();
    for (pos, &token) in ids.iter().enumerate() {
        seq_last = sequential.forward_token(token, pos).unwrap().to_vec();
    }
    assert_eq!(sequential.position(), ids.len());

    // One prefill call spanning 3 chunks (32 + 32 + 6).
    let mut chunked = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    let chunk_last = chunked.prefill_batch(&ids, 0, true).unwrap().unwrap();
    assert_eq!(chunked.position(), ids.len());
    assert_eq!(
        chunk_last, seq_last,
        "chunked prefill must match sequential"
    );

    // Two explicit prefill calls (35 + 35) spanning chunk boundaries.
    let mut split = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    split.prefill_batch(&ids[..35], 0, false).unwrap();
    let split_last = split.prefill_batch(&ids[35..], 35, true).unwrap().unwrap();
    assert_eq!(split.position(), ids.len());
    assert_eq!(split_last, seq_last, "split prefill must match sequential");

    // Rewind to a chunk boundary and replay the tail bit-exactly.
    chunked.rewind(35).unwrap();
    let replayed = chunked
        .prefill_batch(&ids[35..], 35, true)
        .unwrap()
        .unwrap();
    assert_eq!(replayed, seq_last);
}

#[test]
fn tiny_prefill_failure_after_first_chunk_rolls_back_and_retry_is_identical() {
    // Build a model whose embedding table has 32 rows but whose vocabulary is
    // 40 tokens (output head padded to 40 rows). Tokens < 32 work; token 35
    // fails in the embedding lookup during the second prefill chunk.
    let (_, cfg) = tiny_gguf();
    let padded_output = {
        let (gguf, _) = tiny_gguf();
        let mut specs = tiny_tensor_specs(&gguf);
        let (_, dims, ty, data) = specs
            .iter_mut()
            .find(|(name, _, _, _)| name == "output.weight")
            .unwrap();
        assert_eq!(*dims, vec![64, 32]);
        *dims = vec![64, 40];
        *ty = GgmlType::F32;
        let mut padded = data.clone();
        padded.resize(40 * 64 * 4, 0);
        *data = padded;
        build_gguf_from_specs(&specs)
    };
    let mut bad_cfg = cfg;
    bad_cfg.n_vocab = 40;
    let bad_model = Arc::new(MinimaxM3Model::new(Arc::new(padded_output), bad_cfg, 0).unwrap());
    let prefix: Vec<u32> = (0..10).map(|i| (i % 30 + 1) as u32).collect();
    let tail: Vec<u32> = (0..70).map(|i| ((i * 5 + 2) % 30 + 1) as u32).collect();

    let mut runner = MinimaxM3Runner::new(Arc::clone(&bad_model), 256).unwrap();
    runner.prefill_batch(&prefix, 0, false).unwrap();
    assert_eq!(runner.position(), prefix.len());

    let mut attempted = tail.clone();
    attempted[40] = 35; // valid for cfg (40) but outside the 32-row embedding
    let err = runner.prefill_batch(&attempted, prefix.len(), true);
    assert!(err.is_err(), "token 35 must fail during the second chunk");
    // Rollback restores the pre-call position (not the second chunk start).
    assert_eq!(runner.position(), prefix.len());

    // Retrying valid tokens from the restored position succeeds and produces
    // the same logits as a fresh runner doing prefix + tail.
    let retry = runner
        .prefill_batch(&tail, prefix.len(), true)
        .unwrap()
        .unwrap();
    assert_eq!(runner.position(), prefix.len() + tail.len());
    let mut fresh = MinimaxM3Runner::new(bad_model, 256).unwrap();
    fresh.prefill_batch(&prefix, 0, false).unwrap();
    let expected = fresh
        .prefill_batch(&tail, prefix.len(), true)
        .unwrap()
        .unwrap();
    assert_eq!(retry, expected);
}

#[test]
fn tiny_fixture_matches_reference_logits_all_positions() {
    let (gguf, cfg) = tiny_gguf();
    let (ids, expected) = golden_logits();
    assert_eq!(ids.len(), 12);
    let model = Arc::new(MinimaxM3Model::new(Arc::new(gguf), cfg.clone(), 0).unwrap());
    let mut runner = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    assert_eq!(runner.position(), 0);
    assert_eq!(runner.capacity(), 256);
    assert_eq!(runner.kv_type(), KvCacheType::F16);
    assert_eq!(runner.kv_type_label(), "f16");
    assert_eq!(runner.kv_bytes(), 256 * 384);

    let mut max_diff = 0.0f32;
    let mut sequential = Vec::new();
    for (pos, &token) in ids.iter().enumerate() {
        let logits = runner.forward_token(token, pos).unwrap().to_vec();
        assert_eq!(runner.position(), pos + 1);
        // The reference uses f32 K/V while the Loki state stores K/V as f16;
        // observed max absolute logit error is printed below (7.019e-4).
        let diff = assert_close(&logits, &expected[pos], 1.0e-3);
        max_diff = max_diff.max(diff);
        sequential.push(logits);
    }
    eprintln!("tiny minimaxm3 max abs logit diff vs HF reference: {max_diff:.3e}");

    // Prefill in chunks produces the same last-position logits bit-exactly.
    let mut prefill_runner = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    let last = prefill_runner
        .prefill_batch(&ids, 0, true)
        .unwrap()
        .expect("logits");
    assert_eq!(prefill_runner.position(), ids.len());
    assert_eq!(last, *sequential.last().unwrap());
    assert_close(&last, &expected[ids.len() - 1], 1.0e-3);

    // Rewind without replay and re-run produces identical logits.
    let rewind_to = 5usize;
    prefill_runner.rewind(rewind_to).unwrap();
    assert_eq!(prefill_runner.position(), rewind_to);
    assert!(prefill_runner.rewind(rewind_to + 1).is_err());
    let mut tail_logits = Vec::new();
    for (i, &token) in ids[rewind_to..].iter().enumerate() {
        tail_logits = prefill_runner
            .forward_token(token, rewind_to + i)
            .unwrap()
            .to_vec();
    }
    assert_eq!(tail_logits, *sequential.last().unwrap());
    prefill_runner.reset();
    assert_eq!(prefill_runner.position(), 0);
    let again = prefill_runner
        .prefill_batch(&ids, 0, true)
        .unwrap()
        .unwrap();
    assert_eq!(again, last);

    // Errors: wrong position, invalid token, capacity exceeded, empty prefill.
    let mut r = MinimaxM3Runner::new(Arc::clone(&model), ids.len()).unwrap();
    assert!(r.forward_token(1, 1).is_err());
    assert!(r.forward_token(999, 0).is_err());
    assert!(r.prefill_batch(&[], 0, true).is_err());
    assert!(r.prefill_batch(&[], 0, false).unwrap().is_none());
    r.prefill_batch(&ids, 0, false).unwrap();
    assert!(r.forward_token(1, ids.len()).is_err());
    // Out-of-vocabulary tokens are rejected before any chunk runs.
    let mut r2 = MinimaxM3Runner::new(Arc::clone(&model), 256).unwrap();
    let mut bad = ids.clone();
    bad.extend_from_slice(&[1u32; 40]); // > PREFILL_CHUNK
    bad.push(999); // invalid token in second chunk
    assert!(r2.prefill_batch(&bad, 0, true).is_err());
    assert_eq!(r2.position(), 0);
}

#[test]
fn tiny_fixture_expert_cache_invariance_is_bit_exact() {
    let (gguf, cfg) = tiny_gguf();
    let (ids, expected) = golden_logits();
    let gguf = Arc::new(gguf);
    let uncached = Arc::new(MinimaxM3Model::new(Arc::clone(&gguf), cfg.clone(), 0).unwrap());
    let cached = Arc::new(MinimaxM3Model::new(Arc::clone(&gguf), cfg.clone(), 32).unwrap());
    assert!(!uncached.expert_cache().is_enabled());
    assert!(cached.expert_cache().is_enabled());
    let mut r_uncached = MinimaxM3Runner::new(uncached, 256).unwrap();
    let mut r_cached = MinimaxM3Runner::new(cached, 256).unwrap();
    let split = 6;
    r_uncached.prefill_batch(&ids[..split], 0, false).unwrap();
    let l1 = r_uncached
        .prefill_batch(&ids[split..], split, true)
        .unwrap()
        .unwrap();
    r_cached.prefill_batch(&ids[..split], 0, false).unwrap();
    let l2 = r_cached
        .prefill_batch(&ids[split..], split, true)
        .unwrap()
        .unwrap();
    assert_eq!(l1, l2, "cache must not change semantics");
    assert_close(&l2, &expected[ids.len() - 1], 1.0e-3);
    let stats = r_cached.expert_cache_stats();
    assert!(stats.misses > 0, "expected cache misses: {stats:?}");
    assert!(stats.hits > 0, "expected cache hits: {stats:?}");
    assert!(stats.entries <= cfg.n_expert);
    assert_eq!(stats.slot_bytes, 12_288);
}

fn engine_options(ctx: usize) -> EngineOptions {
    EngineOptions {
        context_size: Some(ctx),
        device: Device::Cpu,
        max_slots: 2,
        prompt_cache: true,
        gpu_layers: GpuLayers::Fixed(0),
        ..EngineOptions::default()
    }
}

#[test]
fn tiny_engine_loads_generates_and_rejects_deferred_options() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("minimaxm3_tiny.gguf");
    let engine = Engine::load(&path, engine_options(128)).expect("load tiny minimax engine");
    let info = engine.info();
    assert_eq!(info.architecture, ARCH);
    assert_eq!(info.backend, "cpu (minimaxm3)");
    assert_eq!(info.kv_type, "f16+f32");
    assert_eq!(info.n_layer, 2);
    assert_eq!(info.n_vocab, 32);
    assert_eq!(info.n_embd, 64);
    assert_eq!(info.n_ff, 48);
    assert_eq!(info.n_expert, 4);
    assert_eq!(info.n_expert_used, 2);
    assert!(info.is_moe);
    assert_eq!(info.kv_cache_bytes, 128 * 384);
    assert_eq!(
        engine.kv_cache_bytes_at(8192, KvCacheType::F16),
        Some(8192 * 384)
    );
    let summary = info.minimaxm3.as_ref().expect("minimax summary");
    assert_eq!(summary.dense_layers, 1);
    assert_eq!(summary.sparse_layers, 1);
    assert_eq!(summary.kv_state_bytes_per_token, 384);
    assert_eq!(
        summary.expert_cache_mib,
        loki_engine::minimaxm3::DEFAULT_EXPERT_CACHE_MIB
    );
    assert!(info.chat_template);
    assert_eq!(engine.tokenizer().pre_type(), "minimax-m2");

    let (ids, _) = golden_logits();
    let mut params = SamplingParams::greedy(4);
    params.max_tokens = 4;
    let req = GenerateRequest {
        prompt_tokens: Some(ids.clone()),
        ..GenerateRequest::new("", params)
    };
    let out = engine.generate_text(&req).expect("generate tiny");
    assert!(!out.tokens.is_empty());
    assert!(out.tokens.len() <= 4);
    // First greedy token equals the reference argmax (13).
    assert_eq!(out.tokens[0], 13);
    // Deterministic across a fresh engine with cache disabled.
    let engine2 = Engine::load(
        &path,
        EngineOptions {
            moe_expert_cache_mib: Some(0),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..engine_options(128)
        },
    )
    .unwrap();
    let out2 = engine2.generate_text(&req).unwrap();
    assert_eq!(out.tokens, out2.tokens);
    assert_eq!(out.content, out2.content);

    // Chat rendering through the embedded template.
    let rendered = engine
        .render_chat(
            &[loki_engine::ChatMessage::new("user", "Hi there")],
            &Default::default(),
        )
        .unwrap();
    assert!(rendered.starts_with("]~!b[]~b]system\n"));
    assert!(rendered.ends_with("]~b]user\nHi there[e~[\n]~b]ai\n"));

    // Deferred / unsupported options are rejected clearly.
    let bad = |options: EngineOptions| -> String {
        match Engine::load(&path, options) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected unsupported option error"),
        }
    };
    let mut o = engine_options(128);
    o.gpu_layers = GpuLayers::Fixed(1);
    assert!(bad(o).contains("--gpu-layers 1 on the CPU path is not supported"));
    let mut o = engine_options(128);
    o.gpu_layers = GpuLayers::Auto;
    assert!(bad(o).contains("GPU layer planning requires --device auto|gpu"));
    let mut o = engine_options(128);
    o.vram_budget_mib = Some(1024);
    assert!(bad(o).contains("--vram-budget-mib is only supported"));
    let mut o = engine_options(128);
    o.moe_expert_format = loki_engine::MoeExpertFormat::Raw;
    assert!(bad(o).contains("GPU MoE expert format"));
    let mut o = engine_options(128);
    o.host_expert_cache_mib = Some(1);
    assert!(bad(o).contains("--host-expert-cache-mib"));
    let mut o = engine_options(128);
    o.moe_host_cache_mib = Some(loki_engine::minimaxm3::MAX_HOST_EXPERT_CACHE_MIB + 1);
    assert!(bad(o).contains("host expert cache budget"));
    let mut o = engine_options(128);
    o.kv_type = KvCacheType::Int8;
    assert!(bad(o).contains("int8 KV option is not implemented"));
    let mut o = engine_options(128);
    o.prompt_cache_dir = Some(PathBuf::from("cache"));
    assert!(bad(o).contains("persistent prompt-cache snapshots"));
    let mut o = engine_options(128);
    o.kv_page_dir = Some(PathBuf::from("pages"));
    assert!(bad(o).contains("paged KV cache"));
    let mut o = engine_options(128);
    o.speculative = loki_engine::SpeculativeMode::Auto;
    assert!(bad(o).contains("speculative decoding and DSpark"));
    let mut o = engine_options(128);
    o.moe_expert_cache_mib = Some(loki_engine::minimaxm3::config::MAX_EXPERT_CACHE_MIB + 1);
    assert!(bad(o).contains("expert cache budget"));
    // Context capacity guard.
    let err = Engine::load(&path, engine_options(32769)).err().unwrap();
    assert!(err.to_string().contains("exceeds the supported CPU limit"));
    // Snapshot save is unsupported on the CPU backend (slot 0 still holds the
    // cached prompt tokens from the generation above).
    let snap = data_path("minimaxm3_tiny_snapshot_should_not_exist.lokikv");
    let err = engine.save_slot_to(0, &snap).err().unwrap();
    assert!(
        err.to_string().contains("minimaxm3 slot snapshots"),
        "{err}"
    );
    let _ = std::fs::remove_file(&snap);
}

#[cfg(feature = "gpu")]
#[test]
fn tiny_engine_gpu_and_hybrid_loads_generate_and_validates_options() {
    if !loki_engine::minimaxm3::gpu::gpu_available() {
        eprintln!("skipping tiny_engine_gpu_and_hybrid_loads_generate_and_validates_options: no GPU adapter");
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("minimaxm3_tiny.gguf");
    let (ids, _) = golden_logits();
    let cpu_engine = Engine::load(&path, engine_options(128)).unwrap();
    let req = GenerateRequest {
        prompt_tokens: Some(ids.clone()),
        ..GenerateRequest::new("", SamplingParams::greedy(4))
    };
    let cpu_tokens = cpu_engine.generate_text(&req).unwrap().tokens;

    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.moe_expert_cache_mib = Some(1);
    o.moe_host_cache_mib = Some(1);
    let engine = Engine::load(&path, o).expect("load tiny GPU engine");
    let info = engine.info();
    assert!(
        info.backend.starts_with("gpu (minimaxm3:"),
        "{}",
        info.backend
    );
    assert_eq!(info.kv_type, "f16+f32");
    assert_eq!(info.kv_cache_bytes, 128 * 384);
    assert_eq!(
        engine.kv_cache_bytes_at(8192, KvCacheType::F16),
        Some(8192 * 384)
    );
    let g = info
        .minimaxm3
        .as_ref()
        .unwrap()
        .gpu
        .as_ref()
        .expect("gpu summary");
    assert_eq!(g.backend, "gpu");
    assert_eq!(g.gpu_layers, 2);
    assert_eq!(g.cpu_layers, 0);
    assert_eq!(g.slots, 2);
    assert_eq!(g.kv_bytes_gpu, 128 * 384);
    assert_eq!(g.kv_bytes_gpu_total, 2 * 128 * 384);
    assert_eq!(g.kv_bytes_cpu, 0);
    assert_eq!(g.expert_cache_slots, 4);
    assert_eq!(g.host_expert_cache_slots, 4);
    assert_eq!(g.prefill_chunk, 1);
    assert!(g.expert_format.contains("raw"));
    let out = engine.generate_text(&req).expect("tiny GPU generate");
    assert_eq!(out.tokens, cpu_tokens);
    // Second slot reuses the shared weights/expert cache.
    let out2 = engine
        .generate_text(&GenerateRequest {
            prompt_tokens: Some(ids[..5].to_vec()),
            ..GenerateRequest::new("", SamplingParams::greedy(2))
        })
        .unwrap();
    assert!(!out2.tokens.is_empty());

    // Hybrid prefix (GPU layer 0 + CPU tail layer 1) with explicit host cache
    // disabled still runs (streaming from mmap).
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::Fixed(1);
    o.moe_host_cache_mib = Some(0);
    let hyb = Engine::load(&path, o).expect("load tiny hybrid engine");
    let hinfo = hyb.info();
    assert!(
        hinfo.backend.starts_with("hybrid (minimaxm3:"),
        "{}",
        hinfo.backend
    );
    let hg = hinfo.minimaxm3.as_ref().unwrap().gpu.as_ref().unwrap();
    assert_eq!(hg.backend, "hybrid");
    assert_eq!(hg.gpu_layers, 1);
    assert_eq!(hg.cpu_layers, 1);
    assert_eq!(hg.kv_bytes_gpu, 128 * 192);
    assert_eq!(hg.kv_bytes_cpu, 128 * 192);
    assert_eq!(hinfo.kv_cache_bytes, 128 * 384);
    assert_eq!(hg.host_expert_cache_slots, 0);
    let hout = hyb.generate_text(&req).expect("tiny hybrid generate");
    assert_eq!(hout.tokens, cpu_tokens);

    // Device::Auto resolves to the GPU backend when an adapter is available.
    let mut o = engine_options(128);
    o.device = Device::Auto;
    o.gpu_layers = GpuLayers::All;
    let auto = Engine::load(&path, o).expect("load tiny auto engine");
    assert!(
        auto.info().backend.starts_with("gpu (minimaxm3:"),
        "{}",
        auto.info().backend
    );
    // Advisory offload plan is reconciled with the actual GPU layer count.
    assert_eq!(g.gpu_layers, 2);
    let plan = engine
        .info()
        .offload
        .as_ref()
        .expect("advisory offload plan");
    assert!(plan.executed, "reconciled plan must be marked executed");
    assert_eq!(plan.n_gpu_layers, 2);
    let hplan = hyb.info().offload.as_ref().expect("hybrid offload plan");
    assert!(hplan.executed);
    assert_eq!(hplan.n_gpu_layers, 1);

    // Auto planner selects the largest fitting prefix.
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::Auto;
    o.vram_budget_mib = Some(1024);
    let planned = Engine::load(&path, o).expect("auto plan load");
    assert!(
        planned.info().backend.starts_with("gpu (minimaxm3:"),
        "{}",
        planned.info().backend
    );
    assert_eq!(
        planned
            .info()
            .minimaxm3
            .as_ref()
            .unwrap()
            .gpu
            .as_ref()
            .unwrap()
            .gpu_layers,
        2
    );

    // Option/budget validation errors are explicit (no silent CPU fallback).
    let err_of = |o: EngineOptions| -> String {
        match Engine::load(&path, o) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected error"),
        }
    };
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::Fixed(3);
    assert!(err_of(o).contains("outside 1..=2"));
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.vram_budget_mib = Some(1);
    let msg = err_of(o);
    assert!(
        msg.contains("VRAM budget") || msg.contains("needs"),
        "{msg}"
    );
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.gpu_weights = loki_engine::GpuWeightFormat::F32;
    assert!(err_of(o).contains("GPU memory/weight format"));
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    o.gpu_layers = GpuLayers::All;
    o.moe_expert_cache_mib = Some(loki_engine::minimaxm3::config::MAX_EXPERT_CACHE_MIB + 1);
    assert!(err_of(o).contains("expert cache budget"));
}

// ---------------------------------------------------------------------------
// Quantized synthetic fixture (hidden/FF multiples of 256 for K-quants)
// ---------------------------------------------------------------------------

struct SyntheticSpec {
    hidden: usize,
    ff: usize,
    ff_exp: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_dim: usize,
    n_layer: usize,
    leading_dense: usize,
    n_expert: usize,
    n_expert_used: usize,
    indexer_head_dim: usize,
    block_size: usize,
    top_k: usize,
    local_blocks: usize,
    vocab: usize,
}

const QUANT_SPEC: SyntheticSpec = SyntheticSpec {
    hidden: 256,
    ff: 512,
    ff_exp: 256,
    n_head: 2,
    n_head_kv: 1,
    head_dim: 128,
    rope_dim: 64,
    n_layer: 2,
    leading_dense: 1,
    n_expert: 4,
    n_expert_used: 2,
    indexer_head_dim: 128,
    block_size: 4,
    top_k: 2,
    local_blocks: 1,
    vocab: 32,
};

fn pseudo_values(seed: u64, len: usize, scale: f32, offset: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 33) as u32 as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(offset + unit * scale);
    }
    out
}

fn pick_type(quantized: bool, ty: GgmlType) -> GgmlType {
    if quantized {
        ty
    } else {
        GgmlType::F32
    }
}

fn add_pseudo_tensor(
    b: &mut GgufBuilder,
    seed: &mut u64,
    name: &str,
    dims: &[u64],
    ty: GgmlType,
    scale: f32,
    offset: f32,
) {
    let len: usize = dims.iter().map(|d| *d as usize).product();
    let vals = pseudo_values(*seed, len, scale, offset);
    *seed += 1;
    b.add_f32_tensor(name, dims, ty, &vals).unwrap();
}

fn build_synthetic_gguf(quantized: bool) -> GgufFile {
    let s = &QUANT_SPEC;
    let mut b = GgufBuilder::new();
    let add_str = |b: &mut GgufBuilder, k: &str, v: &str| {
        b.add_metadata(k, Value::String(v.into()));
    };
    add_str(&mut b, "general.architecture", ARCH);
    add_str(&mut b, "general.type", "model");
    add_str(&mut b, "general.name", "synthetic-minimax");
    let u32_meta = |b: &mut GgufBuilder, k: &str, v: u32| {
        b.add_metadata(k, Value::U32(v));
    };
    u32_meta(&mut b, "minimax-m3.block_count", s.n_layer as u32);
    u32_meta(&mut b, "minimax-m3.context_length", 128);
    u32_meta(&mut b, "minimax-m3.embedding_length", s.hidden as u32);
    u32_meta(&mut b, "minimax-m3.feed_forward_length", s.ff as u32);
    u32_meta(&mut b, "minimax-m3.attention.head_count", s.n_head as u32);
    u32_meta(
        &mut b,
        "minimax-m3.attention.head_count_kv",
        s.n_head_kv as u32,
    );
    u32_meta(&mut b, "minimax-m3.attention.key_length", s.head_dim as u32);
    u32_meta(
        &mut b,
        "minimax-m3.attention.value_length",
        s.head_dim as u32,
    );
    b.add_metadata(
        "minimax-m3.attention.layer_norm_rms_epsilon",
        Value::F32(1e-6),
    );
    b.add_metadata("minimax-m3.rope.freq_base", Value::F32(1e7));
    u32_meta(&mut b, "minimax-m3.rope.dimension_count", s.rope_dim as u32);
    u32_meta(&mut b, "minimax-m3.expert_count", s.n_expert as u32);
    u32_meta(
        &mut b,
        "minimax-m3.expert_used_count",
        s.n_expert_used as u32,
    );
    u32_meta(&mut b, "minimax-m3.expert_gating_func", 2);
    u32_meta(
        &mut b,
        "minimax-m3.expert_feed_forward_length",
        s.ff_exp as u32,
    );
    u32_meta(&mut b, "minimax-m3.expert_shared_count", 1);
    b.add_metadata("minimax-m3.expert_weights_scale", Value::F32(2.0));
    b.add_metadata("minimax-m3.expert_weights_norm", Value::Bool(true));
    u32_meta(
        &mut b,
        "minimax-m3.leading_dense_block_count",
        s.leading_dense as u32,
    );
    u32_meta(
        &mut b,
        "minimax-m3.attention.indexer.head_count",
        s.n_head_kv as u32,
    );
    u32_meta(
        &mut b,
        "minimax-m3.attention.indexer.key_length",
        s.indexer_head_dim as u32,
    );
    u32_meta(&mut b, "minimax-m3.attention.indexer.top_k", s.top_k as u32);
    u32_meta(
        &mut b,
        "minimax-m3.attention.indexer.block_size",
        s.block_size as u32,
    );
    u32_meta(
        &mut b,
        "minimax-m3.attention.indexer.local_blocks",
        s.local_blocks as u32,
    );
    u32_meta(&mut b, "minimax-m3.attention.indexer.first_layer", 0);
    add_str(&mut b, "tokenizer.ggml.model", "gpt2");
    add_str(&mut b, "tokenizer.ggml.pre", "minimax-m2");
    let tokens: Vec<Value> = (0..s.vocab)
        .map(|i| Value::String(format!("t{i}")))
        .collect();
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens,
        },
    );
    u32_meta(&mut b, "tokenizer.ggml.bos_token_id", 1);
    u32_meta(&mut b, "tokenizer.ggml.eos_token_id", 2);
    u32_meta(&mut b, "tokenizer.ggml.padding_token_id", 0);
    u32_meta(&mut b, "tokenizer.ggml.unknown_token_id", 2);
    b.add_metadata("tokenizer.ggml.normalizer.nfc", Value::Bool(true));
    b.add_metadata("tokenizer.ggml.clean_spaces", Value::Bool(false));
    add_str(&mut b, "tokenizer.chat_template", "synthetic");

    let mut seed = 1u64;
    let h = s.hidden as u64;
    let v = s.vocab as u64;
    // Values are quantized from the same f32 source for both fixtures.
    add_pseudo_tensor(
        &mut b,
        &mut seed,
        "token_embd.weight",
        &[h, v],
        pick_type(quantized, GgmlType::Q3_K),
        0.08,
        0.0,
    );
    add_pseudo_tensor(
        &mut b,
        &mut seed,
        "output.weight",
        &[h, v],
        pick_type(quantized, GgmlType::Q6_K),
        0.08,
        0.0,
    );
    add_pseudo_tensor(
        &mut b,
        &mut seed,
        "output_norm.weight",
        &[h],
        GgmlType::F32,
        0.2,
        1.0,
    );
    for layer in 0..s.n_layer {
        let p = |suffix: &str| format!("blk.{layer}.{suffix}");
        let q_rows = (s.n_head * s.head_dim) as u64;
        let kv_rows = (s.n_head_kv * s.head_dim) as u64;
        let idx_q_rows = (s.n_head_kv * s.indexer_head_dim) as u64;
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_norm.weight"),
            &[h],
            GgmlType::F32,
            0.1,
            1.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("ffn_norm.weight"),
            &[h],
            GgmlType::F32,
            0.1,
            1.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_q.weight"),
            &[h, q_rows],
            pick_type(quantized, GgmlType::Q3_K),
            0.06,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_k.weight"),
            &[h, kv_rows],
            pick_type(quantized, GgmlType::Q4_K),
            0.06,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_v.weight"),
            &[h, kv_rows],
            pick_type(quantized, GgmlType::Q5_K),
            0.06,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_output.weight"),
            &[q_rows, h],
            pick_type(quantized, GgmlType::Q4_K),
            0.06,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_q_norm.weight"),
            &[s.head_dim as u64],
            GgmlType::F32,
            0.1,
            1.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("attn_k_norm.weight"),
            &[s.head_dim as u64],
            GgmlType::F32,
            0.1,
            1.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("indexer.q_proj.weight"),
            &[h, idx_q_rows],
            GgmlType::F32,
            0.04,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("indexer.k_proj.weight"),
            &[h, s.indexer_head_dim as u64],
            GgmlType::F32,
            0.04,
            0.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("indexer.q_norm.weight"),
            &[s.indexer_head_dim as u64],
            GgmlType::F32,
            0.1,
            1.0,
        );
        add_pseudo_tensor(
            &mut b,
            &mut seed,
            &p("indexer.k_norm.weight"),
            &[s.indexer_head_dim as u64],
            GgmlType::F32,
            0.1,
            1.0,
        );
        if layer < s.leading_dense {
            let ff = s.ff as u64;
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_gate.weight"),
                &[h, ff],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_up.weight"),
                &[h, ff],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_down.weight"),
                &[ff, h],
                pick_type(quantized, GgmlType::Q5_K),
                0.06,
                0.0,
            );
        } else {
            let e = s.n_expert as u64;
            let fe = s.ff_exp as u64;
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_gate_inp.weight"),
                &[h, e],
                GgmlType::F32,
                0.05,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("exp_probs_b.bias"),
                &[e],
                GgmlType::F32,
                0.2,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_gate_exps.weight"),
                &[h, fe, e],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_up_exps.weight"),
                &[h, fe, e],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_down_exps.weight"),
                &[fe, h, e],
                pick_type(quantized, GgmlType::Q4_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_gate_shexp.weight"),
                &[h, fe],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_up_shexp.weight"),
                &[h, fe],
                pick_type(quantized, GgmlType::Q3_K),
                0.06,
                0.0,
            );
            add_pseudo_tensor(
                &mut b,
                &mut seed,
                &p("ffn_down_shexp.weight"),
                &[fe, h],
                pick_type(quantized, GgmlType::Q4_K),
                0.06,
                0.0,
            );
        }
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

#[test]
fn quantized_kquants_match_f32_reference_and_cache_is_exact() {
    let f32_gguf = Arc::new(build_synthetic_gguf(false));
    let q_gguf = Arc::new(build_synthetic_gguf(true));
    let f32_cfg = MinimaxM3Config::from_gguf(&f32_gguf).unwrap();
    let q_cfg = MinimaxM3Config::from_gguf(&q_gguf).unwrap();
    f32_cfg.validate_tensors(&f32_gguf).unwrap();
    q_cfg.validate_tensors(&q_gguf).unwrap();
    // Confirm the quantized fixture actually uses the real K-quant types.
    let q3 = q_gguf
        .tensors()
        .iter()
        .filter(|t| t.ty == GgmlType::Q3_K)
        .count();
    let q4 = q_gguf
        .tensors()
        .iter()
        .filter(|t| t.ty == GgmlType::Q4_K)
        .count();
    let q5 = q_gguf
        .tensors()
        .iter()
        .filter(|t| t.ty == GgmlType::Q5_K)
        .count();
    let q6 = q_gguf
        .tensors()
        .iter()
        .filter(|t| t.ty == GgmlType::Q6_K)
        .count();
    assert!(q3 > 0 && q4 > 0 && q5 > 0 && q6 > 0, "{q3} {q4} {q5} {q6}");

    let ids = [1u32, 3, 7, 11, 2, 5, 9, 4, 6, 8];
    let f32_model = Arc::new(MinimaxM3Model::new(f32_gguf, f32_cfg, 0).unwrap());
    let mut r_f32 = MinimaxM3Runner::new(f32_model, 64).unwrap();
    let l_f32 = r_f32.prefill_batch(&ids, 0, true).unwrap().unwrap();

    let q_model = Arc::new(MinimaxM3Model::new(Arc::clone(&q_gguf), q_cfg.clone(), 0).unwrap());
    let mut r_q = MinimaxM3Runner::new(Arc::clone(&q_model), 64).unwrap();
    let split = 5;
    r_q.prefill_batch(&ids[..split], 0, false).unwrap();
    let l_q = r_q
        .prefill_batch(&ids[split..], split, true)
        .unwrap()
        .unwrap();
    assert!(l_q.iter().all(|v| v.is_finite()));
    let max_abs_ref = l_f32.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
    let max_diff = l_q
        .iter()
        .zip(l_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "synthetic K-quant vs f32 max abs diff {max_diff:.4e} (reference max {max_abs_ref:.4e})"
    );
    assert!(
        max_diff <= 0.25 * max_abs_ref,
        "quantized logits diverged too far: {max_diff} vs {max_abs_ref}"
    );

    // Cached expert slices (mat_view_from_bytes over raw K-quants) must be
    // bit-identical to the uncached mmap path.
    let q_cached_model = Arc::new(MinimaxM3Model::new(Arc::clone(&q_gguf), q_cfg, 1).unwrap());
    assert!(q_cached_model.expert_cache().is_enabled());
    let mut r_q_cached = MinimaxM3Runner::new(q_cached_model, 64).unwrap();
    r_q_cached.prefill_batch(&ids[..split], 0, false).unwrap();
    let l_q_cached = r_q_cached
        .prefill_batch(&ids[split..], split, true)
        .unwrap()
        .unwrap();
    assert_eq!(l_q_cached, l_q, "expert cache must be bit-exact");
    let stats = r_q_cached.expert_cache_stats();
    assert!(stats.misses > 0 && stats.hits > 0, "{stats:?}");
}

// ---------------------------------------------------------------------------
// Env-gated real checkpoint tests
// ---------------------------------------------------------------------------

fn real_model_path(test: &str) -> Option<PathBuf> {
    let value = std::env::var_os("LOKI_MINIMAX_M3_MODEL")?;
    let path = PathBuf::from(value);
    if path.is_file() {
        return Some(path);
    }
    if path.is_dir() {
        let mut hits: Vec<PathBuf> = std::fs::read_dir(&path)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".gguf") && n.contains("-00001-of-"))
            })
            .collect();
        hits.sort();
        if let Some(first) = hits.into_iter().next() {
            return Some(first);
        }
    }
    eprintln!("skipping {test}: LOKI_MINIMAX_M3_MODEL is not a GGUF file/directory with part 1");
    None
}

#[test]
fn real_checkpoint_inspect_config_tokenizer_and_chat() {
    let Some(path) = real_model_path("real_checkpoint_inspect_config_tokenizer_and_chat") else {
        return;
    };
    let report = loki_formats::inspect(&path).expect("inspect real minimax model");
    assert_eq!(report.format, "gguf");
    assert_eq!(report.container, "gguf-sharded");
    assert_eq!(report.architecture.as_deref(), Some(ARCH));
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert_eq!(report.tensor_count, 1188);
    assert_eq!(report.shards.len(), 5);
    assert_eq!(report.shards.iter().map(|s| s.tensors).sum::<usize>(), 1188);
    assert_eq!(report.dtypes.get("f32"), Some(&595));
    assert_eq!(report.dtypes.get("q3_K"), Some(&355));
    assert_eq!(report.dtypes.get("q4_K"), Some(&232));
    assert_eq!(report.dtypes.get("q5_K"), Some(&5));
    assert_eq!(report.dtypes.get("q6_K"), Some(&1));

    let gguf = GgufFile::open(&path).expect("open split gguf");
    let cfg = MinimaxM3Config::from_gguf(&gguf).expect("real config");
    cfg.validate_tensors(&gguf).expect("real tensor inventory");
    assert_eq!(cfg.n_layer, 60);
    assert_eq!(cfg.n_embd, 6144);
    assert_eq!(cfg.n_ff, 12288);
    assert_eq!(cfg.n_head, 64);
    assert_eq!(cfg.n_head_kv, 4);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.rope_dim, 64);
    assert_eq!(cfg.n_expert, 128);
    assert_eq!(cfg.n_expert_used, 4);
    assert_eq!(cfg.n_ff_expert, 3072);
    assert_eq!(cfg.leading_dense_blocks, 3);
    assert_eq!(cfg.indexer_heads, 4);
    assert_eq!(cfg.indexer_head_dim, 128);
    assert_eq!(cfg.indexer_top_k, 16);
    assert_eq!(cfg.indexer_block_size, 128);
    assert_eq!(cfg.indexer_local_blocks, 1);
    assert_eq!(cfg.indexer_first_layer, 0);
    assert_eq!(cfg.n_vocab, 200_064);
    assert_eq!(cfg.bos_token_id, 200_019);
    assert_eq!(cfg.eos_token_id, 200_020);
    assert_eq!(cfg.pad_token_id, 200_000);
    assert_eq!(cfg.context_length, 1_048_576);
    assert_eq!(cfg.kv_state_bytes_per_token(), 153_600);
    assert_eq!(cfg.state_bytes(8192), Some(1_258_291_200));
    let summary = cfg.summary(32 * 1024);
    assert_eq!(summary.dense_layers, 3);
    assert_eq!(summary.sparse_layers, 57);
    assert_eq!(summary.experts, 128);
    assert_eq!(summary.experts_per_token, 4);
    assert!(summary.shared_expert);
    assert_eq!(summary.kv_state_bytes_per_token, 153_600);
    assert!(summary.sharded);

    // Tokenizer/chat goldens against the reference pre-tokenizer oracle.
    let tok = loki_tokenizer::Tokenizer::from_gguf(&gguf).expect("real tokenizer");
    assert_eq!(tok.pre_type(), "minimax-m2");
    let gold_text = std::fs::read_to_string(data_path("minimaxm3_tokenizer_goldens.json")).unwrap();
    let gold: JsonValue = serde_json::from_str(&gold_text).unwrap();
    for (text, expected) in gold.as_object().unwrap() {
        let expected: Vec<u32> = expected
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok.encode(text);
        assert_eq!(got, expected, "token ids mismatch for {text:?}");
    }
    assert_eq!(
        tok.encode("cafe\u{0301}"),
        tok.encode("caf\u{00e9}"),
        "NFC normalization must fold combining sequences"
    );

    // Engine load at capacity 1 (metadata/state validation only, no weight
    // read-ahead) and chat template golden.
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(1),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        },
    )
    .expect("load real minimax engine header");
    let info = engine.info();
    assert_eq!(info.architecture, ARCH);
    assert_eq!(info.backend, "cpu (minimaxm3)");
    assert_eq!(info.kv_type, "f16+f32");
    assert_eq!(info.n_layer, 60);
    assert_eq!(info.n_expert, 128);
    assert_eq!(info.n_expert_used, 4);
    assert_eq!(info.n_ff, 12288);
    assert_eq!(engine.config().n_ff_expert, 3072);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.kv_cache_bytes, 153_600);
    assert_eq!(
        engine.kv_cache_bytes_at(8192, KvCacheType::F16),
        Some(1_258_291_200)
    );
    let summary = info.minimaxm3.as_ref().unwrap();
    assert_eq!(summary.dense_layers, 3);
    assert_eq!(summary.sparse_layers, 57);
    assert!(summary.sharded);
    assert_eq!(summary.kv_state_bytes_per_token, 153_600);
    let payload_gb = report.total_tensor_bytes as f64 / 1e9;
    assert!(
        (payload_gb - 203.530).abs() < 0.05,
        "unexpected tensor payload {payload_gb:.3} GB"
    );
    let gold_text = std::fs::read_to_string(data_path("minimaxm3_chat_goldens.json")).unwrap();
    let gold: JsonValue = serde_json::from_str(&gold_text).unwrap();
    let rendered = engine
        .render_chat(
            &[loki_engine::ChatMessage::new("user", "Hi there")],
            &Default::default(),
        )
        .unwrap();
    assert_eq!(rendered, gold["A_simple"].as_str().unwrap());
    // Capacity guard: 1M context is rejected before allocating state.
    let err = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(1_048_576),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        },
    )
    .err()
    .expect("oversized context must be rejected");
    assert!(err.to_string().contains("exceeds the supported CPU limit"));
}

#[test]
fn real_checkpoint_short_cpu_run() {
    if std::env::var("LOKI_MINIMAX_M3_RUN").ok().as_deref() != Some("1") {
        eprintln!("skipping real_checkpoint_short_cpu_run: set LOKI_MINIMAX_M3_RUN=1 to run");
        return;
    }
    let Some(path) = real_model_path("real_checkpoint_short_cpu_run") else {
        return;
    };
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(0),
            moe_expert_cache_mib: Some(0),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            ..EngineOptions::default()
        },
    )
    .expect("load real minimax engine");
    let prompt_ids = engine.tokenize("The capital of France is", false);
    assert!(!prompt_ids.is_empty());
    let start = std::time::Instant::now();
    let out = engine
        .generate_text(&GenerateRequest {
            prompt_tokens: Some(prompt_ids),
            ..GenerateRequest::new("", SamplingParams::greedy(3))
        })
        .expect("real CPU generation");
    eprintln!(
        "real minimaxm3 short run: {} tokens in {:.2}s: {:?} ({:?})",
        out.tokens.len(),
        start.elapsed().as_secs_f64(),
        out.tokens,
        out.content
    );
    // Greedy parity with the pinned patched reference runtime on the same
    // GGUF/prompt (CPU, f16 K/V, no sampling): " a ___ of" = [258, 92517, 300].
    // This is a real-checkpoint parity check, not a quality claim for the
    // lossy Q3_K_M requantization; near-ties can diverge on other prompts.
    assert_eq!(
        out.tokens,
        vec![258, 92517, 300],
        "content: {:?}",
        out.content
    );
}

// ---------------------------------------------------------------------------
// GPU / hybrid backend tests (cfg gpu; skip cleanly when no adapter)
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu")]
mod gpu_tests {
    use super::*;
    use loki_engine::minimaxm3::gpu::{MinimaxM3GpuOptions, MinimaxM3GpuShared};

    fn have_gpu(test: &str) -> bool {
        if !loki_engine::minimaxm3::gpu::gpu_available() {
            eprintln!("skipping {test}: no GPU adapter");
            return false;
        }
        true
    }

    fn opts(vram: u64, cache: Option<u64>, host: Option<u64>) -> MinimaxM3GpuOptions {
        MinimaxM3GpuOptions {
            vram_budget_mib: Some(vram),
            expert_cache_mib: cache,
            host_expert_cache_mib: host,
            ..MinimaxM3GpuOptions::default()
        }
    }

    fn cpu_logits_trajectory(
        gguf: &Arc<GgufFile>,
        cfg: &MinimaxM3Config,
        ids: &[u32],
        capacity: usize,
    ) -> Vec<Vec<f32>> {
        let model = Arc::new(MinimaxM3Model::new(Arc::clone(gguf), cfg.clone(), 0).unwrap());
        let mut runner = MinimaxM3Runner::new(model, capacity).unwrap();
        let mut out = Vec::new();
        for (pos, &t) in ids.iter().enumerate() {
            out.push(runner.forward_token(t, pos).unwrap().to_vec());
        }
        out
    }

    #[test]
    fn tiny_fixture_gpu_parity_hybrid_rewind() {
        if !have_gpu("tiny_fixture_gpu_parity_hybrid_rewind") {
            return;
        }
        let (gguf, cfg) = tiny_gguf();
        let gguf = Arc::new(gguf);
        let (ids, expected) = golden_logits();
        let cpu_traj = cpu_logits_trajectory(&gguf, &cfg, &ids, 256);

        let shared = MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            256,
            1,
            2,
            opts(1024, Some(1), Some(1)),
        )
        .expect("gpu shared tiny");
        let mut runner = shared.create_runner(256).expect("gpu runner tiny");
        let summary = runner.summary();
        assert_eq!(summary.backend, "gpu");
        assert_eq!(summary.gpu_layers, 2);
        assert_eq!(summary.cpu_layers, 0);
        assert_eq!(summary.kv_bytes_gpu, 256 * 384);
        assert_eq!(summary.kv_bytes_cpu, 0);
        assert_eq!(runner.kv_bytes(), 256 * 384);
        assert_eq!(runner.state_bytes_at(256), 256 * 384);
        assert_eq!(runner.kv_type_label(), "f16+f32");
        assert_eq!(runner.expert_cache_stats().host.hits.max(0), 0); // fresh
        let mut gpu_traj = Vec::new();
        let mut max_diff = 0.0f32;
        for (pos, &token) in ids.iter().enumerate() {
            let logits = runner.forward_token(token, pos).unwrap().to_vec();
            max_diff = max_diff.max(assert_close(&logits, &cpu_traj[pos], 2.0e-3));
            max_diff = max_diff.max(assert_close(&logits, &expected[pos], 2.5e-3));
            gpu_traj.push(logits);
        }
        eprintln!("tiny GPU vs CPU max abs logit diff {max_diff:.3e}");
        assert_eq!(runner.position(), ids.len());
        // Palindromic token sequence so rewind+replay is comparable to the
        // reference logits as well as the CPU trajectory.
        let stats = runner.expert_cache_stats();
        assert!(stats.vram_misses > 0, "expected expert misses: {stats:?}");
        assert!(stats.host.misses > 0, "expected host misses: {stats:?}");

        // Reset + replay determinism.
        runner.reset();
        assert_eq!(runner.position(), 0);
        for (pos, &token) in ids.iter().enumerate() {
            let logits = runner.forward_token(token, pos).unwrap();
            assert_eq!(logits, gpu_traj[pos].as_slice(), "replay must be exact");
        }

        // Rewind to 6 and replay: position-indexed state overwritten in place.
        runner.rewind(6).unwrap();
        assert_eq!(runner.position(), 6);
        assert!(runner.rewind(7).is_err());
        for (i, &token) in ids[6..].iter().enumerate() {
            let pos = 6 + i;
            let logits = runner.forward_token(token, pos).unwrap();
            assert_eq!(logits, gpu_traj[pos].as_slice(), "rewind replay exact");
        }

        // Prefill batch matches token-sequential GPU output.
        let mut pf = shared.create_runner(256).unwrap();
        let last = pf.prefill_batch(&ids, 0, true).unwrap().expect("logits");
        assert_eq!(last, gpu_traj[ids.len() - 1]);
        assert_eq!(pf.position(), ids.len());
        assert_close(&last, &cpu_traj[ids.len() - 1], 2.0e-3);

        // Position errors.
        let mut pe = shared.create_runner(256).unwrap();
        assert!(pe.forward_token(1, 1).is_err());
        assert!(pe.forward_token(9999, 0).is_err());
        assert!(pe.prefill_batch(&[], 0, true).is_err());
        assert!(pe.prefill_batch(&[], 0, false).unwrap().is_none());

        // Hybrid: GPU executes layer 0, CPU tail executes layer 1 + head.
        let hybrid = MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            256,
            1,
            1,
            opts(1024, None, None),
        )
        .expect("gpu shared hybrid");
        let mut hr = hybrid.create_runner(256).unwrap();
        let hs = hr.summary();
        assert_eq!(hs.backend, "hybrid");
        assert_eq!(hs.gpu_layers, 1);
        assert_eq!(hs.cpu_layers, 1);
        assert_eq!(hs.kv_bytes_gpu, 256 * 192);
        assert_eq!(hs.kv_bytes_cpu, 256 * 192);
        assert_eq!(hr.kv_bytes(), 256 * 384);
        let mut hmax = 0.0f32;
        let mut hybrid_traj = Vec::new();
        for (pos, &token) in ids.iter().enumerate() {
            let logits = hr.forward_token(token, pos).unwrap().to_vec();
            hmax = hmax.max(assert_close(&logits, &cpu_traj[pos], 3.0e-3));
            hybrid_traj.push(logits);
        }
        eprintln!("tiny hybrid vs CPU max abs logit diff {hmax:.3e}");
        hr.rewind(6).unwrap();
        for (i, &token) in ids[6..].iter().enumerate() {
            let pos = 6 + i;
            let logits = hr.forward_token(token, pos).unwrap();
            assert_eq!(logits, hybrid_traj[pos].as_slice());
        }
        let mut hpf = hybrid.create_runner(256).unwrap();
        let hlast = hpf.prefill_batch(&ids, 0, true).unwrap().unwrap();
        assert_eq!(hlast, hybrid_traj[ids.len() - 1]);

        // Invalid geometry/budget errors are clean.
        let mut bad = opts(1024, Some(1), Some(1));
        bad.vram_budget_mib = Some(0);
        assert!(MinimaxM3GpuShared::new(Arc::clone(&gguf), cfg.clone(), 256, 1, 2, bad).is_err());
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            256,
            1,
            0,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            256,
            1,
            3,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
    }

    #[test]
    fn gpu_error_rollback_and_prefill_retry() {
        if !have_gpu("gpu_error_rollback_and_prefill_retry") {
            return;
        }
        let (gguf, cfg) = tiny_gguf();
        let gguf = Arc::new(gguf);
        let (ids, _) = golden_logits();
        let shared = MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            128,
            1,
            2,
            opts(1024, Some(1), Some(1)),
        )
        .unwrap();
        let mut reference = shared.create_runner(128).unwrap();
        let mut ref_logits = Vec::new();
        for (pos, &t) in ids.iter().enumerate() {
            ref_logits.push(reference.forward_token(t, pos).unwrap().to_vec());
        }
        let mut r = shared.create_runner(128).unwrap();
        r.forward_token(ids[0], 0).unwrap();
        assert_eq!(r.position(), 1);
        // Router readback failure mid-token: position unchanged, retry exact.
        r.debug_arm_readback_failure();
        let err = r.forward_token(ids[1], 1).unwrap_err();
        assert!(
            err.to_string().contains("injected router readback failure"),
            "{err}"
        );
        assert_eq!(r.position(), 1);
        let logits = r.forward_token(ids[1], 1).unwrap();
        assert_eq!(logits, ref_logits[1].as_slice());
        // Expert staging failure: no stale cache hit, retry exact.
        r.debug_arm_staging_failure();
        let err = r.forward_token(ids[2], 2).unwrap_err();
        assert!(
            err.to_string().contains("injected expert staging failure"),
            "{err}"
        );
        assert_eq!(r.position(), 2);
        let logits = r.forward_token(ids[2], 2).unwrap();
        assert_eq!(logits, ref_logits[2].as_slice());
        // Prefill failure after a successful partial call rolls back to the
        // pre-call position and retries identically.
        let mut p = shared.create_runner(128).unwrap();
        p.prefill_batch(&ids[..3], 0, false).unwrap();
        assert_eq!(p.position(), 3);
        p.debug_arm_readback_failure();
        let err = p.prefill_batch(&ids[3..8], 3, true).unwrap_err();
        assert!(
            err.to_string().contains("injected router readback failure"),
            "{err}"
        );
        assert_eq!(p.position(), 3);
        let last = p.prefill_batch(&ids[3..8], 3, true).unwrap().unwrap();
        assert_eq!(last, ref_logits[7]);
        assert_eq!(p.position(), 8);
        // Validation errors leave position untouched.
        assert!(p.forward_token(9999, 8).is_err());
        assert_eq!(p.position(), 8);
        assert!(p.prefill_batch(&[ids[0], 9999], 8, true).is_err());
        assert_eq!(p.position(), 8);
        // Capacity rollback: fill to capacity then fail cleanly.
        let mut small = shared.create_runner(6).unwrap_or_else(|_| {
            // Shared capacity is fixed; a fresh shared with capacity 6 works.
            let shared6 = MinimaxM3GpuShared::new(
                Arc::clone(&gguf),
                cfg.clone(),
                6,
                1,
                2,
                opts(1024, Some(1), Some(1)),
            )
            .unwrap();
            shared6.create_runner(6).unwrap()
        });
        small.prefill_batch(&ids[..6], 0, false).unwrap();
        assert_eq!(small.position(), 6);
        let err = small.forward_token(ids[6], 6).unwrap_err();
        assert!(
            matches!(err, EngineError::ContextLengthExceeded { .. }),
            "{err}"
        );
        assert_eq!(small.position(), 6);

        // Hybrid hidden-readback failure: GPU prefix + CPU tail stay in sync.
        let hybrid = MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            128,
            1,
            1,
            opts(1024, None, None),
        )
        .unwrap();
        let mut href = hybrid.create_runner(128).unwrap();
        let mut href_logits = Vec::new();
        for (pos, &t) in ids.iter().enumerate() {
            href_logits.push(href.forward_token(t, pos).unwrap().to_vec());
        }
        let mut h = hybrid.create_runner(128).unwrap();
        h.forward_token(ids[0], 0).unwrap();
        h.debug_arm_hidden_readback_failure();
        let err = h.forward_token(ids[1], 1).unwrap_err();
        assert!(
            err.to_string().contains("injected hidden readback failure"),
            "{err}"
        );
        assert_eq!(h.position(), 1);
        let logits = h.forward_token(ids[1], 1).unwrap();
        assert_eq!(logits, href_logits[1].as_slice());
        let mut hp = hybrid.create_runner(128).unwrap();
        hp.prefill_batch(&ids[..2], 0, false).unwrap();
        hp.debug_arm_hidden_readback_failure();
        let err = hp.prefill_batch(&ids[2..5], 2, true).unwrap_err();
        assert!(
            err.to_string().contains("injected hidden readback failure"),
            "{err}"
        );
        assert_eq!(hp.position(), 2);
        let last = hp.prefill_batch(&ids[2..5], 2, true).unwrap().unwrap();
        assert_eq!(last, href_logits[4]);
        assert_eq!(hp.position(), 5);
    }

    #[test]
    fn gpu_budget_cache_shard_and_planner_edges() {
        if !have_gpu("gpu_budget_cache_shard_and_planner_edges") {
            return;
        }
        let (gguf, cfg) = tiny_gguf();
        let gguf = Arc::new(gguf);
        // Pure planner: default large budget selects all layers; an explicit
        // oversized cache budget fails; zero budget fails.
        let plan_opts = MinimaxM3GpuOptions::default();
        assert_eq!(
            loki_engine::minimaxm3::plan_minimaxm3_gpu_layers(&gguf, &cfg, 64, 1, 1024, &plan_opts)
                .unwrap(),
            2
        );
        let mut huge = plan_opts;
        huge.expert_cache_mib = Some(loki_engine::minimaxm3::config::MAX_EXPERT_CACHE_MIB);
        assert!(
            loki_engine::minimaxm3::plan_minimaxm3_gpu_layers(&gguf, &cfg, 64, 1, 1024, &huge)
                .is_err()
        );
        assert!(loki_engine::minimaxm3::plan_minimaxm3_gpu_layers(
            &gguf, &cfg, 64, 1, 0, &plan_opts
        )
        .is_err());

        // Constructor validation.
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            0,
            1,
            2,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            64,
            0,
            2,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            64,
            1,
            0,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
        assert!(MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            64,
            1,
            3,
            opts(1024, Some(1), Some(1))
        )
        .is_err());
        let mut zero_budget = opts(1024, Some(1), Some(1));
        zero_budget.vram_budget_mib = Some(0);
        assert!(
            MinimaxM3GpuShared::new(Arc::clone(&gguf), cfg.clone(), 64, 1, 2, zero_budget).is_err()
        );
        let err = MinimaxM3GpuShared::new(
            Arc::clone(&gguf),
            cfg.clone(),
            64,
            1,
            2,
            opts(1024, Some(2048), Some(1)),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("exceeds the usable"), "{err}");
        let mut huge_cache = opts(1024, None, Some(1));
        huge_cache.expert_cache_mib = Some(loki_engine::minimaxm3::config::MAX_EXPERT_CACHE_MIB);
        assert!(
            MinimaxM3GpuShared::new(Arc::clone(&gguf), cfg.clone(), 64, 1, 2, huge_cache).is_err()
        );
        // Dense-only GPU prefix rejects explicit expert-cache requests.
        for (cache, host) in [(Some(1), None), (None, Some(1))] {
            let err = MinimaxM3GpuShared::new(
                Arc::clone(&gguf),
                cfg.clone(),
                64,
                1,
                1,
                opts(1024, cache, host),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(err.contains("no MoE layers"), "{err}");
        }

        // Sharded/limited VRAM cache with forced evictions must not change
        // outputs relative to a fully resident cache (quantized synthetic
        // fixture has four routed experts selected across a longer token run).
        let qgguf = Arc::new(build_synthetic_gguf(true));
        let qcfg = MinimaxM3Config::from_gguf(&qgguf).unwrap();
        let qids: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 31 + 1) as u32).collect();
        let full = MinimaxM3GpuShared::new(
            Arc::clone(&qgguf),
            qcfg.clone(),
            64,
            1,
            2,
            opts(1024, Some(1), Some(1)),
        )
        .unwrap();
        let mut capped_opts = opts(1024, Some(1), Some(1));
        capped_opts.max_cache_slots = Some(1);
        capped_opts.shard_slot_limit = Some(1);
        let capped =
            MinimaxM3GpuShared::new(Arc::clone(&qgguf), qcfg.clone(), 64, 1, 2, capped_opts)
                .unwrap();
        let cs = capped.summary();
        assert_eq!(cs.expert_cache_slots, 1);
        assert_eq!(cs.expert_cache_shards, 1);
        assert!(cs.host_expert_cache_slots > 0);
        let mut r_full = full.create_runner(64).unwrap();
        let mut r_cap = capped.create_runner(64).unwrap();
        for (pos, &t) in qids.iter().enumerate() {
            let a = r_full.forward_token(t, pos).unwrap().to_vec();
            let b = r_cap.forward_token(t, pos).unwrap().to_vec();
            assert_eq!(a, b, "cache tiering must be bit-exact");
        }
        let st = r_cap.expert_cache_stats();
        assert!(st.vram_evictions > 0, "{st:?}");
        assert!(st.host.hits > 0, "{st:?}");
        assert_eq!(r_cap.position(), qids.len());
    }
    #[test]
    fn quantized_synthetic_gpu_parity_cache_and_hybrid() {
        if !have_gpu("quantized_synthetic_gpu_parity_cache_and_hybrid") {
            return;
        }
        let q_gguf = Arc::new(build_synthetic_gguf(true));
        let cfg = MinimaxM3Config::from_gguf(&q_gguf).unwrap();
        cfg.validate_tensors(&q_gguf).unwrap();
        // 20 tokens cross multiple indexer blocks (block_size 4, top_k 2,
        // local 1) and wrap past the forced-local window.
        let ids: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 31 + 1) as u32).collect();
        let cpu_traj = cpu_logits_trajectory(&q_gguf, &cfg, &ids, 64);

        let shared = MinimaxM3GpuShared::new(
            Arc::clone(&q_gguf),
            cfg.clone(),
            64,
            1,
            2,
            opts(1024, Some(1), Some(1)),
        )
        .expect("gpu shared quant");
        let mut runner = shared.create_runner(64).unwrap();
        let mut gpu_traj = Vec::new();
        let mut max_diff = 0.0f32;
        let mut max_abs = 1.0f32;
        for (pos, &token) in ids.iter().enumerate() {
            let logits = runner.forward_token(token, pos).unwrap().to_vec();
            max_abs = max_abs.max(logits.iter().fold(0.0f32, |m, v| m.max(v.abs())));
            max_diff = max_diff.max(assert_close(&logits, &cpu_traj[pos], 5.0e-2));
            gpu_traj.push(logits);
        }
        eprintln!(
            "quantized synthetic GPU vs CPU max abs diff {max_diff:.3e} (max logit {max_abs:.3e})"
        );
        assert!(max_diff <= 5.0e-3 * max_abs.max(1.0), "{max_diff}");
        let stats = runner.expert_cache_stats();
        assert!(stats.vram_misses > 0 && stats.host.misses > 0, "{stats:?}");

        // Streaming (VRAM + host cache disabled) must match cached output.
        let stream_shared = MinimaxM3GpuShared::new(
            Arc::clone(&q_gguf),
            cfg.clone(),
            64,
            1,
            2,
            opts(1024, Some(0), Some(0)),
        )
        .unwrap();
        let mut srunner = stream_shared.create_runner(64).unwrap();
        for (pos, &token) in ids.iter().enumerate() {
            let logits = srunner.forward_token(token, pos).unwrap();
            assert_eq!(logits, gpu_traj[pos].as_slice(), "streaming exact");
        }
        assert_eq!(srunner.expert_cache_stats().vram_hits, 0);

        // Hybrid prefix split=1: GPU executes dense layer 0 only.
        let hybrid = MinimaxM3GpuShared::new(
            Arc::clone(&q_gguf),
            cfg.clone(),
            64,
            1,
            1,
            opts(1024, None, None),
        )
        .unwrap();
        let mut hr = hybrid.create_runner(64).unwrap();
        let hs = hr.summary();
        assert_eq!(hs.backend, "hybrid");
        assert_eq!(hs.gpu_layers, 1);
        assert_eq!(hs.expert_cache_slots, 0, "GPU prefix has no MoE layers");
        let mut hdiff = 0.0f32;
        for (pos, &token) in ids.iter().enumerate() {
            let logits = hr.forward_token(token, pos).unwrap().to_vec();
            hdiff = hdiff.max(assert_close(&logits, &cpu_traj[pos], 5.0e-2));
        }
        eprintln!("quantized synthetic hybrid vs CPU max abs diff {hdiff:.3e}");
        let last = hr.prefill_batch(&ids[..1], 1, false);
        assert!(last.is_err(), "position mismatch must be rejected");

        // Multi-slot runner state is independent and shares weight/cache.
        let mut r0 = shared.create_runner(64).unwrap();
        let mut r1 = shared.create_runner(64).unwrap();
        for (pos, &token) in ids[..5].iter().enumerate() {
            let a = r0.forward_token(token, pos).unwrap().to_vec();
            let b = r1.forward_token(token, pos).unwrap().to_vec();
            assert_eq!(a, b);
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn real_checkpoint_gpu_hybrid_short_run() {
    if std::env::var("LOKI_MINIMAX_M3_RUN").ok().as_deref() != Some("1") {
        eprintln!(
            "skipping real_checkpoint_gpu_hybrid_short_run: set LOKI_MINIMAX_M3_RUN=1 to run"
        );
        return;
    }
    if !loki_engine::minimaxm3::gpu::gpu_available() {
        eprintln!("skipping real_checkpoint_gpu_hybrid_short_run: no GPU adapter");
        return;
    }
    let Some(path) = real_model_path("real_checkpoint_gpu_hybrid_short_run") else {
        return;
    };
    let prompt = "The capital of France is";
    let cpu_engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(0),
            moe_expert_cache_mib: Some(0),
            ..EngineOptions::default()
        },
    )
    .expect("load real minimax CPU engine");
    let prompt_ids = cpu_engine.tokenize(prompt, false);

    let t_load = std::time::Instant::now();
    let gpu_engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::All,
            ..EngineOptions::default()
        },
    )
    .expect("load real minimax GPU engine");
    let load_s = t_load.elapsed().as_secs_f64();
    let info = gpu_engine.info();
    assert!(
        info.backend.starts_with("gpu (minimaxm3:"),
        "{}",
        info.backend
    );
    assert_eq!(info.kv_type, "f16+f32");
    assert_eq!(info.kv_cache_bytes, 64 * 153_600);
    assert_eq!(
        gpu_engine.kv_cache_bytes_at(8192, KvCacheType::F16),
        Some(1_258_291_200)
    );
    let g = info.minimaxm3.as_ref().unwrap().gpu.as_ref().unwrap();
    assert_eq!(g.backend, "gpu");
    assert_eq!(g.gpu_layers, 60);
    assert_eq!(g.cpu_layers, 0);
    assert_eq!(g.kv_bytes_gpu, 64 * 153_600);
    assert_eq!(g.kv_bytes_gpu_total, 64 * 153_600);
    assert_eq!(g.kv_bytes_cpu, 0);
    assert!(g.expert_cache_slots > 0, "{g:?}");
    eprintln!(
        "real minimaxm3 GPU: load {load_s:.2}s; {}",
        gpu_engine.info().backend
    );

    let req = || GenerateRequest {
        prompt_tokens: Some(prompt_ids.clone()),
        ..GenerateRequest::new("", SamplingParams::greedy(3))
    };
    let t_run = std::time::Instant::now();
    let out = gpu_engine
        .generate_text(&req())
        .expect("real GPU generation");
    let first_s = t_run.elapsed().as_secs_f64();
    eprintln!(
        "real minimaxm3 GPU run 1: {:.2}s tokens {:?} content {:?}",
        first_s, out.tokens, out.content
    );
    assert_eq!(
        out.tokens,
        vec![258, 92517, 300],
        "content {:?}",
        out.content
    );
    let t_run2 = std::time::Instant::now();
    let out2 = gpu_engine
        .generate_text(&req())
        .expect("real GPU generation 2");
    let second_s = t_run2.elapsed().as_secs_f64();
    assert_eq!(out2.tokens, out.tokens);
    eprintln!(
        "real minimaxm3 GPU run 2 (warm): {:.2}s ({:.2} tok/s incl. prompt); final stats {:?}",
        second_s,
        3.0 / second_s.max(1e-9),
        gpu_engine.info().backend
    );

    // Short CPU greedy parity for the first token.
    let cpu_req = GenerateRequest {
        prompt_tokens: Some(prompt_ids.clone()),
        ..GenerateRequest::new("", SamplingParams::greedy(1))
    };
    let t_cpu = std::time::Instant::now();
    let cout = cpu_engine
        .generate_text(&cpu_req)
        .expect("real CPU generation");
    let cpu_s = t_cpu.elapsed().as_secs_f64();
    eprintln!(
        "real minimaxm3 CPU 1-token run (warm pages): {:.2}s tokens {:?}",
        cpu_s, cout.tokens
    );
    assert_eq!(cout.tokens, vec![258]);
    assert_eq!(out.tokens[0], cout.tokens[0]);
    // Release the full-GPU and CPU engines before loading a second GPU
    // layout: two full dense weight sets would exceed 16 GiB of VRAM.
    drop(gpu_engine);
    drop(cpu_engine);

    // Hybrid prefix: 59 GPU layers + CPU tail layer 59 + head.
    let hyb = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_layers: GpuLayers::Fixed(59),
            ..EngineOptions::default()
        },
    )
    .expect("load real minimax hybrid engine");
    let hi = hyb.info();
    assert!(
        hi.backend.starts_with("hybrid (minimaxm3:"),
        "{}",
        hi.backend
    );
    let hg = hi.minimaxm3.as_ref().unwrap().gpu.as_ref().unwrap();
    assert_eq!(hg.backend, "hybrid");
    assert_eq!(hg.gpu_layers, 59);
    assert_eq!(hg.cpu_layers, 1);
    assert_eq!(hi.kv_cache_bytes, 64 * 153_600);
    assert_eq!(hg.kv_bytes_gpu, 59 * 163_840);
    assert_eq!(hg.kv_bytes_cpu, 163_840);
    let t_hyb = std::time::Instant::now();
    let hout = hyb
        .generate_text(&GenerateRequest {
            prompt_tokens: Some(prompt_ids.clone()),
            ..GenerateRequest::new("", SamplingParams::greedy(1))
        })
        .expect("real hybrid generation");
    let hyb_s = t_hyb.elapsed().as_secs_f64();
    eprintln!(
        "real minimaxm3 hybrid 59 GPU + 1 CPU token: {:.2}s tokens {:?}",
        hyb_s, hout.tokens
    );
    assert_eq!(hout.tokens, vec![258]);
}

#[test]
fn minimaxm3_advisory_offload_geometry_handles_leading_dense_layers() {
    let (gguf, cfg) = tiny_gguf();
    let config = cfg.to_model_config();
    let geom = loki_engine::geometry_from_gguf_with_dense_layers(
        &gguf,
        &config,
        64,
        1,
        KvCacheType::F16,
        loki_engine::GpuWeightFormat::F16,
    )
    .expect("mixed dense/MoE minimax geometry");
    assert!(geom.is_moe());
    assert_eq!(geom.n_layer, 2);
    assert_eq!(geom.layer_expert_bytes[0], 0);
    assert!(geom.layer_expert_bytes[1] > 0);
    // Strict geometry keeps rejecting expert-less MoE layers for standard
    // architectures.
    assert!(loki_engine::geometry_from_gguf(
        &gguf,
        &config,
        64,
        1,
        KvCacheType::F16,
        loki_engine::GpuWeightFormat::F16
    )
    .is_err());
    let plan = loki_engine::plan_offload(&geom, &loki_engine::OffloadPolicy::default())
        .expect("default advisory plan");
    assert!(plan.estimate.tokens_per_sec_upper > 0.0);
}
