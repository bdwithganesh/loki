//! Fixture, synthetic, and env-gated real-checkpoint tests for the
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
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest, LogprobsConfig, StreamEvent};
use loki_engine::minimaxm3::{MinimaxM3Config, MinimaxM3Model, MinimaxM3Runner, ARCH};
use loki_engine::sampler::SamplingParams;
use loki_engine::{EngineError, SpeculativeMode};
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

/// A context that grows with the sequence gives the logits of a roomy one and
/// gives its memory back.
#[test]
fn context_grows_with_the_sequence() {
    const LENGTH: usize = 40;
    let (gguf, cfg) = tiny_gguf();
    let text: Vec<u32> = (0..LENGTH)
        .map(|i| ((i * 23 + 5) % cfg.n_vocab) as u32)
        .collect();
    let model = Arc::new(MinimaxM3Model::new(Arc::new(gguf), cfg, 16).unwrap());
    let mut reference = MinimaxM3Runner::new(Arc::clone(&model), 64).unwrap();
    let mut runner = MinimaxM3Runner::new(model, 4).unwrap();
    let small = runner.kv_bytes();
    // The second round starts over in the buffers of the first.
    for round in 0..2 {
        reference.reset();
        for (start, end, capacity) in [(0, 3, 4), (3, 4, 7), (4, 19, 19), (19, 40, 45)] {
            runner.resize(capacity).unwrap();
            assert_eq!((runner.capacity(), runner.position()), (capacity, start));
            let want = reference.prefill_batch(&text[start..end], start, true);
            let got = runner.prefill_batch(&text[start..end], start, true);
            assert_eq!(got.unwrap(), want.unwrap(), "round {round} to {end}");
            // Smaller than the sequence is not possible.
            runner.resize(end - 1).unwrap();
            assert_eq!(runner.capacity(), capacity);
        }
        assert!(runner.kv_bytes() > small);
        runner.reset();
        runner.resize(4).unwrap();
        assert_eq!(runner.kv_bytes(), small);
    }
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
    assert!(!uncached.expert_cache_enabled());
    assert!(cached.expert_cache_enabled());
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
    // The background fill may load an expert before it is first routed to, so
    // only the total number of lookups is fixed.
    assert!(
        stats.hits + stats.misses > 0,
        "tier was not used: {stats:?}"
    );
    assert!(stats.entries <= cfg.n_expert);
    assert!(stats.resident_bytes > 0, "{stats:?}");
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
    assert_eq!(info.kv_type, "f16");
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
    assert!(
        summary.expert_cache_mib > 0,
        "the RAM tier is on by default"
    );
    assert!(info.chat_template);
    assert_eq!(engine.tokenizer().pre_type(), "minimax-m2");

    let (ids, _) = golden_logits();
    let mut params = SamplingParams::greedy(4);
    params.max_tokens = 4;
    let req = GenerateRequest {
        beginnings: Vec::new(),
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

    // The matrices of the tiny fixture are too small for the GPU kernels: `auto`
    // falls back to the CPU, `gpu` reports why it cannot load.
    let on_gpu = |device: Device| EngineOptions {
        device,
        gpu_layers: GpuLayers::All,
        ..engine_options(128)
    };
    let auto = Engine::load(&path, on_gpu(Device::Auto)).expect("auto falls back to the CPU");
    assert_eq!(auto.info().backend, "cpu (minimaxm3)");
    assert!(Engine::load(&path, on_gpu(Device::Gpu)).is_err());

    // Deferred / unsupported options are rejected clearly.
    let bad = |options: EngineOptions| -> String {
        match Engine::load(&path, options) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected unsupported option error"),
        }
    };
    let mut o = engine_options(128);
    o.device = Device::Gpu;
    assert!(bad(o).contains("--device gpu conflicts with --gpu-layers 0"));
    let mut o = engine_options(128);
    o.gpu_layers = GpuLayers::Fixed(1);
    assert!(bad(o).contains("partial GPU layer offload"));
    let mut o = engine_options(128);
    o.gpu_layers = GpuLayers::Auto;
    assert!(bad(o).contains("GPU layer planning"));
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
    o.moe_expert_cache_mib = Some(loki_engine::minimaxm3::config::MAX_EXPERT_CACHE_MIB + 1);
    assert!(bad(o).contains("expert cache budget"));
    // The memory of a long context is not taken at once.
    let long = Engine::load(&path, engine_options(100_000)).unwrap();
    assert_eq!(long.info().context_capacity, 100_000);
    assert_eq!(long.info().context_reserved, 8192);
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

#[test]
fn tiny_runner_verify_batch_matches_sequential_logits() {
    let (gguf, cfg) = tiny_gguf();
    let gguf = Arc::new(gguf);
    let prompt = [3u32, 7, 11, 5, 9, 2];
    let drafts = [1u32, 4, 8, 13];
    let n_vocab = cfg.n_vocab;

    let mut seq = MinimaxM3Runner::new(
        Arc::new(MinimaxM3Model::new(Arc::clone(&gguf), cfg.clone(), 0).unwrap()),
        128,
    )
    .unwrap();
    seq.prefill_batch(&prompt, 0, false).unwrap();
    let mut rows = Vec::with_capacity(drafts.len() * n_vocab);
    for (i, &tok) in drafts.iter().enumerate() {
        let row = seq.forward_token(tok, prompt.len() + i).unwrap();
        rows.extend_from_slice(row);
    }
    assert_eq!(seq.position(), prompt.len() + drafts.len());

    let mut batched = MinimaxM3Runner::new(
        Arc::new(MinimaxM3Model::new(Arc::clone(&gguf), cfg, 0).unwrap()),
        128,
    )
    .unwrap();
    batched.prefill_batch(&prompt, 0, false).unwrap();
    let got = batched.verify_batch(&drafts, prompt.len()).unwrap();
    assert_eq!(got.len(), drafts.len() * n_vocab);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "batched verify rows must be bit-identical to sequential forwards"
    );
    assert_eq!(batched.position(), prompt.len() + drafts.len());

    // Rewind to the accepted prefix (two drafts) and continue from there.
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

    // Shape/position/range validation.
    assert!(batched.verify_batch(&[], 0).is_err());
    let pos = batched.position();
    assert!(batched.verify_batch(&[], pos).unwrap().is_empty());
    assert!(batched.verify_batch(&[1], 0).is_err());
    assert!(matches!(
        batched.verify_batch(&[n_vocab as u32], pos),
        Err(EngineError::InvalidToken(_))
    ));
    let (gguf2, cfg2) = tiny_gguf();
    let mut small = MinimaxM3Runner::new(
        Arc::new(MinimaxM3Model::new(Arc::new(gguf2), cfg2, 0).unwrap()),
        4,
    )
    .unwrap();
    assert!(matches!(
        small.verify_batch(&[1, 2, 3, 4, 5], 0),
        Err(EngineError::ContextLengthExceeded { .. })
    ));
}

#[test]
fn tiny_engine_adapter_speculative_parity_stream_cache_and_disables() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("minimaxm3_tiny.gguf");
    let load = |opts: EngineOptions| Engine::load(&path, opts).expect("load tiny minimax");
    let mut base = engine_options(128);
    base.max_slots = 1;
    base.prompt_cache = true;
    let plain = load(EngineOptions {
        speculative: SpeculativeMode::Off,
        ..base.clone()
    });
    let spec = load(EngineOptions {
        speculative: SpeculativeMode::Prompt,
        draft_max: 4,
        ..base.clone()
    });

    let prompt = vec![1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
    let mut params = SamplingParams::greedy(8);
    params.ignore_eos = true;
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt_tokens: Some(prompt.clone()),
        ..GenerateRequest::new("", params)
    };
    let plain_out = plain.generate_text(&req).unwrap();
    let spec_out = spec.generate_text(&req).unwrap();
    assert!(
        spec_out.stats.speculative_rounds >= 1,
        "adapter speculative prompt-lookup did not run: {:?}",
        spec_out.stats
    );
    assert!(spec_out.stats.draft_tokens_offered >= 1);
    assert_eq!(spec_out.tokens, plain_out.tokens);
    assert_eq!(spec_out.content, plain_out.content);
    assert_eq!(spec_out.finish_reason, plain_out.finish_reason);
    assert_eq!(plain_out.tokens.len(), 8);

    // Streaming deltas are sequence-identical between baseline and speculative.
    let collect_stream = |engine: &Engine, req: &GenerateRequest| -> (String, String) {
        let mut content = String::new();
        let mut reasoning = String::new();
        engine
            .generate(req, None, |event| {
                if let StreamEvent::Delta { text, reasoning: r } = event {
                    if r {
                        reasoning.push_str(&text);
                    } else {
                        content.push_str(&text);
                    }
                }
            })
            .unwrap();
        (content, reasoning)
    };
    let plain_stream = collect_stream(&plain, &req);
    let spec_stream = collect_stream(&spec, &req);
    assert_eq!(spec_stream, plain_stream);
    assert_eq!(spec_stream.0, plain_out.content);

    // Prefix-cache reuse with speculation still emits identical tokens.
    let repeat = spec.generate_text(&req).unwrap();
    assert!(
        repeat.stats.cached_prompt_tokens > 0,
        "adapter speculative prompt-cache reuse failed: {:?}",
        repeat.stats
    );
    assert_eq!(repeat.tokens, plain_out.tokens);
    assert_eq!(repeat.content, plain_out.content);

    // Logprobs, logit bias and non-greedy sampling disable speculation and
    // match the baseline request exactly.
    let mut req_lp = req.clone();
    req_lp.logprobs = Some(LogprobsConfig { top: 2 });
    let plain_lp = plain.generate_text(&req_lp).unwrap();
    let spec_lp = spec.generate_text(&req_lp).unwrap();
    assert_eq!(spec_lp.stats.speculative_rounds, 0);
    assert_eq!(spec_lp.tokens, plain_lp.tokens);
    assert_eq!(spec_lp.token_logprobs, plain_lp.token_logprobs);

    let mut req_bias = req.clone();
    req_bias.logit_bias = vec![(1, 0.5)];
    let plain_bias = plain.generate_text(&req_bias).unwrap();
    let spec_bias = spec.generate_text(&req_bias).unwrap();
    assert_eq!(spec_bias.stats.speculative_rounds, 0);
    assert_eq!(spec_bias.tokens, plain_bias.tokens);
    assert_eq!(spec_bias.content, plain_bias.content);

    let mut req_ng = req.clone();
    req_ng.params.temperature = 0.7;
    req_ng.params.seed = Some(1234);
    req_ng.params.max_tokens = 5;
    let plain_ng = plain.generate_text(&req_ng).unwrap();
    let spec_ng = spec.generate_text(&req_ng).unwrap();
    assert_eq!(spec_ng.stats.speculative_rounds, 0);
    assert_eq!(spec_ng.tokens, plain_ng.tokens);
    assert_eq!(spec_ng.content, plain_ng.content);
    assert_eq!(spec_ng.finish_reason, plain_ng.finish_reason);

    // Negative speculative configuration is rejected clearly at load time.
    let mut o = base.clone();
    o.speculative = SpeculativeMode::Draft;
    match Engine::load(&path, o).err().unwrap() {
        EngineError::InvalidSpeculative(msg) => {
            assert!(msg.contains("requires --draft-model"), "{msg}");
        }
        other => panic!("expected InvalidSpeculative, got {other:?}"),
    }
    let mut o = base.clone();
    o.speculative = SpeculativeMode::Prompt;
    o.draft_model = Some(PathBuf::from("unused-draft.gguf"));
    match Engine::load(&path, o).err().unwrap() {
        EngineError::InvalidSpeculative(msg) => {
            assert!(
                msg.contains("cannot be combined with --speculative prompt"),
                "{msg}"
            );
        }
        other => panic!("expected InvalidSpeculative, got {other:?}"),
    }
    for bad in [0usize, 9usize] {
        let mut o = base.clone();
        o.speculative = SpeculativeMode::Prompt;
        o.draft_max = bad;
        match Engine::load(&path, o).err().unwrap() {
            EngineError::InvalidSpeculative(msg) => {
                assert!(msg.contains("draft_max must be between"), "{msg}");
            }
            other => panic!("expected InvalidSpeculative for draft_max {bad}, got {other:?}"),
        }
    }
    let mut o = base;
    o.speculative = SpeculativeMode::Draft;
    o.draft_model = Some(PathBuf::from("missing-draft-model.gguf"));
    match Engine::load(&path, o).err().unwrap() {
        EngineError::DraftModel(msg) => {
            assert!(msg.contains("failed to open draft model"), "{msg}")
        }
        other => panic!("expected DraftModel error, got {other:?}"),
    }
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

/// Row sizes that the GPU matrix kernels accept for every weight type.
#[cfg(feature = "gpu")]
const GPU_SPEC: SyntheticSpec = SyntheticSpec {
    hidden: 512,
    ff_exp: 512,
    n_layer: 4,
    leading_dense: 2,
    n_expert: 8,
    n_expert_used: 3,
    ..QUANT_SPEC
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

fn build_synthetic_gguf(s: &SyntheticSpec, quantized: bool) -> GgufFile {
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
fn quantized_kquants_match_f32_reference_with_and_without_cache() {
    let f32_gguf = Arc::new(build_synthetic_gguf(&QUANT_SPEC, false));
    let q_gguf = Arc::new(build_synthetic_gguf(&QUANT_SPEC, true));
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

    // Experts in main memory give the same as those in the mapped file, up to the
    // order in which their kernel for several tokens adds the products.
    let q_cached_model = Arc::new(MinimaxM3Model::new(Arc::clone(&q_gguf), q_cfg, 1).unwrap());
    assert!(q_cached_model.expert_cache_enabled());
    let mut r_q_cached = MinimaxM3Runner::new(q_cached_model, 64).unwrap();
    r_q_cached.prefill_batch(&ids[..split], 0, false).unwrap();
    let l_q_cached = r_q_cached
        .prefill_batch(&ids[split..], split, true)
        .unwrap()
        .unwrap();
    for (cached, mapped) in l_q_cached.iter().zip(&l_q) {
        assert!(
            (cached - mapped).abs() <= 1e-6 * max_abs_ref,
            "{cached} from the cache instead of {mapped}"
        );
    }
    let stats = r_q_cached.expert_cache_stats();
    assert!(stats.hits + stats.misses > 0, "{stats:?}");
}

// ---------------------------------------------------------------------------
// Env-gated real checkpoint tests
// ---------------------------------------------------------------------------

/// The GPU keeps the dense weights, the CPU the attention and routed experts:
/// both backends must agree for every chunk size, up to rounding.
#[cfg(feature = "gpu")]
#[test]
fn gpu_dense_weights_match_the_cpu_backend() {
    if loki_engine::gpu::list_adapters().is_empty() {
        eprintln!("skipping: no GPU adapter");
        return;
    }
    // Two full chunks, a partial one, then single tokens.
    let prompt: Vec<u32> = (0..75).map(|i| (i * 7 + 3) % 32).collect();
    for quantized in [false, true] {
        let gguf = Arc::new(build_synthetic_gguf(&GPU_SPEC, quantized));
        let cfg = MinimaxM3Config::from_gguf(&gguf).unwrap();
        let cpu = MinimaxM3Model::new(Arc::clone(&gguf), cfg.clone(), 0).unwrap();
        let mut cpu = MinimaxM3Runner::new(Arc::new(cpu), 128).unwrap();
        for cache_mib in [0, 64] {
            let gpu =
                MinimaxM3Model::with_gpu(Arc::clone(&gguf), cfg.clone(), cache_mib, None).unwrap();
            assert!(gpu.gpu_weights().is_some_and(|(_, bytes)| bytes > 0));
            let mut gpu = MinimaxM3Runner::new(Arc::new(gpu), 128).unwrap();
            cpu.reset();
            let expected = cpu
                .prefill_batch(&prompt, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let actual = gpu
                .prefill_batch(&prompt, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let mut worst = assert_close(&actual, &expected, 2e-4);
            for pos in prompt.len()..prompt.len() + 8 {
                let token = (pos as u32 * 5) % 32;
                let expected = cpu.forward_token(token, pos).unwrap().to_vec();
                let actual = gpu.forward_token(token, pos).unwrap();
                worst = worst.max(assert_close(actual, &expected, 2e-4));
            }
            eprintln!("quantized {quantized}, cache {cache_mib} MiB: max logit diff {worst:.2e}");
        }
        // A budget below the dense weights is refused instead of paging.
        let error = MinimaxM3Model::with_gpu(Arc::clone(&gguf), cfg.clone(), 0, Some(1))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("more than the budget"),
            "{error}"
        );
    }
}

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
    assert_eq!(info.kv_type, "f16");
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
            beginnings: Vec::new(),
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
