//! Synthetic, golden-fixture and env-gated real-checkpoint tests for the CPU
//! `mimo2` backend.
//!
//! The real-checkpoint tests run only when `LOKI_MIMO2_MODEL` names a
//! complete 151,608,437,152-byte GGUF checkpoint; otherwise they print a skip
//! line and return so the default workspace test run stays self-contained.

use std::path::PathBuf;
use std::sync::Arc;

use loki_engine::chat::{render_chat_template, ChatMessage, ChatOptions};
use loki_engine::config::{
    Device, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
};
use loki_engine::generate::{Engine, EngineOptions, FinishReason, GenerateRequest};
use loki_engine::mimo2::{LayerKind, Mimo2Config, Mimo2Runner};
use loki_engine::sampler::SamplingParams;
use loki_engine::EngineError;
use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};
use serde_json::{json, Value as Json};

const TINY_GOLDEN: &str = include_str!("fixtures/mimo2_tiny_golden.json");
const CHAT_GOLDENS: &str = include_str!("fixtures/mimo2_chat_goldens.json");
const CHAT_TEMPLATE: &str = include_str!("fixtures/mimo2_chat_template.jinja");
const SPARSE_TOKENIZER: &str = include_str!("fixtures/mimo2_tokenizer_sparse.json");

const REAL_MODEL_BYTES: u64 = 151_608_437_152;

// ---------------------------------------------------------------------------
// Tiny reference golden fixture
// ---------------------------------------------------------------------------

struct TinyGolden {
    cfg: Mimo2Config,
    tokens: Vec<u32>,
    tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
    logits: Vec<Vec<f32>>,
}

fn parse_tiny_golden() -> TinyGolden {
    let v: Json = serde_json::from_str(TINY_GOLDEN).expect("tiny golden fixture JSON");
    let c = &v["config"];
    let usz = |key: &str| c[key].as_u64().unwrap_or_else(|| panic!("config.{key}")) as usize;
    let f32v = |key: &str| c[key].as_f64().unwrap_or_else(|| panic!("config.{key}")) as f32;
    let layers = c["layers"].as_array().expect("config.layers");
    let mut layer_kinds = Vec::with_capacity(layers.len());
    let mut moe_layers = Vec::with_capacity(layers.len());
    for layer in layers {
        layer_kinds.push(match layer["type"].as_str().expect("layer type") {
            "full" => LayerKind::Full,
            "swa" | "sliding" => LayerKind::Sliding,
            other => panic!("unexpected layer type {other:?}"),
        });
        moe_layers.push(match layer["mlp"].as_str().expect("layer mlp") {
            "dense" => false,
            "moe" | "sparse" => true,
            other => panic!("unexpected mlp type {other:?}"),
        });
    }
    let swa_prev = usz("swa_prev");
    let cfg = Mimo2Config {
        name: "tiny-mimo2".into(),
        n_vocab: usz("vocab"),
        n_embd: usz("hidden"),
        text_layers: layers.len(),
        block_count: layers.len(),
        nextn_layers: 0,
        n_head: usz("n_head"),
        head_dim: usz("head_dim"),
        v_head_dim: usz("v_head_dim"),
        kv_full: usz("kv_full"),
        kv_swa: usz("kv_swa"),
        n_ff_dense: usz("dense_ff"),
        n_expert: usz("experts"),
        n_expert_used: usz("top_k"),
        n_ff_expert: usz("expert_ff"),
        context_length: 64,
        rms_eps: f32v("rms_eps"),
        rope_theta: f32v("full_theta"),
        rope_theta_swa: f32v("swa_theta"),
        rope_dim: usz("rope_dim"),
        swa_prev,
        swa_span: swa_prev + 1,
        value_scale: f32v("value_scale"),
        gating_func: 2,
        layer_kinds,
        moe_layers,
        eos_token_id: 47,
        pad_token_id: 46,
        file_type: None,
        quantization_version: None,
    };
    let tokens: Vec<u32> = v["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let mut tensors = Vec::new();
    for (name, t) in v["tensors"].as_object().expect("tensors") {
        let dims: Vec<u64> = t["dims"]
            .as_array()
            .expect("dims")
            .iter()
            .map(|d| d.as_u64().unwrap())
            .collect();
        let data: Vec<f32> = t["data"]
            .as_array()
            .expect("data")
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(
            data.len() as u64,
            dims.iter().product::<u64>(),
            "tensor {name} data length"
        );
        tensors.push((name.clone(), dims, data));
    }
    let logits: Vec<Vec<f32>> = v["logits"]
        .as_array()
        .expect("logits")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("logit row")
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    TinyGolden {
        cfg,
        tokens,
        tensors,
        logits,
    }
}

fn add_f32_tensor(b: &mut GgufBuilder, name: &str, dims: &[u64], values: &[f32]) {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b.add_tensor(name, dims, GgmlType::F32, bytes);
}

fn tiny_gguf(g: &TinyGolden) -> GgufFile {
    let mut b = GgufBuilder::new();
    for (name, dims, data) in &g.tensors {
        add_f32_tensor(&mut b, name, dims, data);
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

fn synth_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_add(i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) & 0x7fff) as f32 / 16384.0 - 1.0;
            u * scale
        })
        .collect()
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn mimo2_tiny_golden_matches_reference_logits_and_ring_wrap() {
    let g = parse_tiny_golden();
    let gguf = Arc::new(tiny_gguf(&g));
    g.cfg.validate_tensors(&gguf).expect("tiny inventory valid");

    let mut runner = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 16).unwrap();
    assert_eq!(runner.kv_type_label(), "f32");
    assert_eq!(runner.kv_type(), KvCacheType::F16);
    assert_eq!(runner.position(), 0);
    assert_eq!(runner.capacity(), 16);
    // 1 full layer (kv=1, head 16+8) = 96 B/pos; 1 SWA layer (kv=2) = 192 B/row
    // over a 5-row ring.
    assert_eq!(runner.state_bytes_at(8), 8 * 96 + 5 * 192);
    assert_eq!(runner.kv_bytes(), 16 * 96 + 5 * 192);

    // Token-by-token forward against every reference position. The 8 tokens
    // cross the 5-row sliding ring boundary.
    let mut token_runner = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 16).unwrap();
    let mut max_err = 0.0f32;
    for (pos, &tok) in g.tokens.iter().enumerate() {
        let got = token_runner.forward_token(tok, pos).unwrap().to_vec();
        let want = &g.logits[pos];
        let err = max_abs_diff(&got, want);
        max_err = max_err.max(err);
        assert!(
            err < 1e-4,
            "position {pos}: max abs logit error {err} (got argmax {}, want {})",
            argmax(&got),
            argmax(want)
        );
        assert_eq!(
            argmax(&got),
            argmax(want),
            "argmax mismatch at position {pos}"
        );
    }
    println!("mimo2 tiny golden max abs logit error: {max_err:e}");
    assert_eq!(token_runner.position(), g.tokens.len());

    // Batch prefill produces the same final logits bit-for-bit.
    let prefill = runner
        .prefill_batch(&g.tokens, 0, true)
        .unwrap()
        .expect("last logits");
    assert_eq!(prefill.len(), g.cfg.n_vocab);
    let last = &g.logits[g.tokens.len() - 1];
    assert!(max_abs_diff(&prefill, last) < 1e-4);

    // The reference applies `value_scale` to V before caching; disabling it
    // must move the logits away from the golden output.
    let mut unscaled_cfg = g.cfg.clone();
    unscaled_cfg.value_scale = 1.0;
    let mut unscaled = Mimo2Runner::new(Arc::clone(&gguf), unscaled_cfg, 16).unwrap();
    let shifted = unscaled
        .prefill_batch(&g.tokens, 0, true)
        .unwrap()
        .expect("logits");
    assert!(
        max_abs_diff(&shifted, last) > 1e-2,
        "value_scale did not affect attention output"
    );

    let token_last = &token_runner.logits().to_vec();
    assert_eq!(
        prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        token_last.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(runner.position(), g.tokens.len());

    // Reset, rewind replay and error semantics.
    runner.rewind(5).unwrap();
    assert_eq!(runner.position(), 5);
    let tail = runner
        .prefill_batch(&g.tokens[5..], 5, true)
        .unwrap()
        .unwrap();
    assert!(max_abs_diff(&tail, last) < 1e-4);
    assert!(runner.rewind(g.tokens.len() + 1).is_err());
    runner.rewind(0).unwrap();
    assert_eq!(runner.position(), 0);
    runner.prefill_batch(&g.tokens[..3], 0, false).unwrap();
    assert_eq!(runner.position(), 3);
    let step = runner.forward_token(g.tokens[3], 3).unwrap().to_vec();
    assert!(max_abs_diff(&step, &g.logits[3]) < 1e-4);

    assert!(matches!(runner.prefill_batch(&[], 4, false), Ok(None)));
    assert!(matches!(
        runner.prefill_batch(&[], 4, true),
        Err(EngineError::Inference(_))
    ));
    assert!(matches!(
        runner.prefill_batch(&[], 5, false),
        Err(EngineError::Inference(_))
    ));
    runner.reset();
    assert!(matches!(
        runner.forward_token(48, 0),
        Err(EngineError::InvalidToken(48))
    ));
    assert!(matches!(
        runner.forward_token(1, 5),
        Err(EngineError::Inference(_))
    ));
    let mut small = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 3).unwrap();
    assert!(small.prefill_batch(&[1, 2, 3], 0, true).is_ok());
    assert!(matches!(
        small.prefill_batch(&[4], 3, false),
        Err(EngineError::ContextLengthExceeded {
            needed: 4,
            capacity: 3
        })
    ));
    assert!(matches!(
        Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 0),
        Err(EngineError::Inference(_))
    ));
}

#[test]
fn mimo2_tiny_nextn_block_is_validated_and_never_executed() {
    let g = parse_tiny_golden();
    let mut cfg = g.cfg.clone();
    cfg.block_count = 3;
    cfg.nextn_layers = 1;
    cfg.layer_kinds.push(LayerKind::Sliding);
    cfg.moe_layers.push(false);

    let mut b = GgufBuilder::new();
    for (name, dims, data) in &g.tensors {
        add_f32_tensor(&mut b, name, dims, data);
    }
    // NextN block 2: sliding attention (kv 2), dense FFN, NextN glue.
    let h = 16u64;
    let nextn: Vec<(&str, Vec<u64>, u64)> = vec![
        ("blk.2.attn_norm.weight", vec![h], 101),
        ("blk.2.ffn_norm.weight", vec![h], 102),
        ("blk.2.attn_qkv.weight", vec![h, 80], 103),
        ("blk.2.attn_output.weight", vec![16, h], 104),
        ("blk.2.attn_sinks.weight", vec![2], 105),
        ("blk.2.ffn_gate.weight", vec![h, 24], 106),
        ("blk.2.ffn_up.weight", vec![h, 24], 107),
        ("blk.2.ffn_down.weight", vec![24, h], 108),
        ("blk.2.layer_output_norm.weight", vec![h], 109),
        ("blk.2.nextn.eh_proj.weight", vec![32, h], 110),
        ("blk.2.nextn.enorm.weight", vec![h], 111),
        ("blk.2.nextn.hnorm.weight", vec![h], 112),
    ];
    for (name, dims, seed) in &nextn {
        let n: usize = dims.iter().product::<u64>() as usize;
        let scale = if name.contains("norm") { 0.05 } else { 0.2 };
        let bias = if name.contains("norm") { 1.0 } else { 0.0 };
        let mut values = synth_values(n, *seed, scale);
        if bias != 0.0 {
            for v in values.iter_mut() {
                *v += bias;
            }
        }
        add_f32_tensor(&mut b, name, dims, &values);
    }
    let gguf = Arc::new(GgufFile::from_bytes(b.build().unwrap()).unwrap());
    cfg.validate_tensors(&gguf).expect("32-tensor layout valid");

    let mut runner = Mimo2Runner::new(Arc::clone(&gguf), cfg, 16).unwrap();
    assert!(runner.nextn_norm_weights(2).is_some());
    assert!(runner.nextn_norm_weights(1).is_none());
    let (enorm, hnorm, out_norm) = runner.nextn_norm_weights(2).unwrap();
    assert_eq!((enorm.len(), hnorm.len(), out_norm.len()), (16, 16, 16));

    let logits = runner
        .prefill_batch(&g.tokens, 0, true)
        .unwrap()
        .expect("last logits");
    let last = &g.logits[g.tokens.len() - 1];
    assert!(max_abs_diff(&logits, last) < 1e-4);
    // State only covers the two text layers (no NextN ring allocated).
    assert_eq!(runner.state_bytes_at(8), 8 * 96 + 5 * 192);
}

// ---------------------------------------------------------------------------
// Quantized synthetic geometry (block-aligned dimensions)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct QuantTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    values: Vec<f32>,
}

fn qmat(name: &str, dims: &[u64], ty: GgmlType, seed: u64, scale: f32) -> QuantTensor {
    let n: usize = dims.iter().product::<u64>() as usize;
    QuantTensor {
        name: name.to_string(),
        dims: dims.to_vec(),
        ty,
        values: synth_values(n, seed, scale),
    }
}

fn quant_config(n_ff_dense: usize) -> Mimo2Config {
    Mimo2Config {
        name: "synthetic-quant-mimo2".into(),
        n_vocab: 32,
        n_embd: 256,
        text_layers: 3,
        block_count: 3,
        nextn_layers: 0,
        n_head: 8,
        head_dim: 32,
        v_head_dim: 32,
        kv_full: 2,
        kv_swa: 4,
        n_ff_dense,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_expert: 256,
        context_length: 64,
        rms_eps: 1e-6,
        rope_theta: 1.0e7,
        rope_theta_swa: 1.0e4,
        rope_dim: 8,
        swa_prev: 4,
        swa_span: 5,
        value_scale: 0.707,
        gating_func: 2,
        layer_kinds: vec![LayerKind::Full, LayerKind::Sliding, LayerKind::Sliding],
        moe_layers: vec![false, true, true],
        eos_token_id: 31,
        pad_token_id: 30,
        file_type: None,
        quantization_version: None,
    }
}

fn quant_tensors(n_ff_dense: usize) -> Vec<QuantTensor> {
    let h = 256u64;
    let vocab = 32u64;
    let ff_dense = n_ff_dense as u64;
    let mut t = Vec::new();
    let mut seed = 1u64;
    let mut next = || {
        seed += 17;
        seed
    };
    t.push(qmat(
        "token_embd.weight",
        &[h, vocab],
        GgmlType::Q8_0,
        next(),
        0.15,
    ));
    t.push(qmat(
        "output.weight",
        &[h, vocab],
        GgmlType::Q8_0,
        next(),
        0.1,
    ));
    t.push(qmat(
        "output_norm.weight",
        &[h],
        GgmlType::F32,
        next(),
        0.05,
    ));
    for layer in 0..3u64 {
        let p = format!("blk.{layer}.");
        let is_moe = layer > 0;
        let kv = if is_moe { 4u64 } else { 2u64 };
        let qkv_rows = 8 * 32 + kv * 32 + kv * 32;
        t.push(qmat(
            &format!("{p}attn_norm.weight"),
            &[h],
            GgmlType::F32,
            next(),
            0.05,
        ));
        t.push(qmat(
            &format!("{p}ffn_norm.weight"),
            &[h],
            GgmlType::F32,
            next(),
            0.05,
        ));
        t.push(qmat(
            &format!("{p}attn_qkv.weight"),
            &[h, qkv_rows],
            GgmlType::Q8_0,
            next(),
            0.12,
        ));
        t.push(qmat(
            &format!("{p}attn_output.weight"),
            &[256, h],
            GgmlType::Q8_0,
            next(),
            0.1,
        ));
        if is_moe {
            t.push(qmat(
                &format!("{p}attn_sinks.weight"),
                &[8],
                GgmlType::F32,
                next(),
                0.4,
            ));
            t.push(qmat(
                &format!("{p}ffn_gate_inp.weight"),
                &[h, 4],
                GgmlType::F32,
                next(),
                0.2,
            ));
            t.push(qmat(
                &format!("{p}exp_probs_b.bias"),
                &[4],
                GgmlType::F32,
                next(),
                0.25,
            ));
            t.push(qmat(
                &format!("{p}ffn_gate_exps.weight"),
                &[h, 256, 4],
                GgmlType::Q3_K,
                next(),
                0.15,
            ));
            t.push(qmat(
                &format!("{p}ffn_up_exps.weight"),
                &[h, 256, 4],
                GgmlType::Q3_K,
                next(),
                0.15,
            ));
            let down_ty = if layer == 1 {
                GgmlType::Q4_K
            } else {
                GgmlType::Q5_K
            };
            t.push(qmat(
                &format!("{p}ffn_down_exps.weight"),
                &[256, h, 4],
                down_ty,
                next(),
                0.15,
            ));
        } else {
            t.push(qmat(
                &format!("{p}ffn_gate.weight"),
                &[h, ff_dense],
                GgmlType::Q8_0,
                next(),
                0.12,
            ));
            t.push(qmat(
                &format!("{p}ffn_up.weight"),
                &[h, ff_dense],
                GgmlType::Q8_0,
                next(),
                0.12,
            ));
            t.push(qmat(
                &format!("{p}ffn_down.weight"),
                &[ff_dense, h],
                GgmlType::Q8_0,
                next(),
                0.12,
            ));
        }
    }
    t
}

fn quant_gguf(table: &[QuantTensor]) -> GgufFile {
    let mut b = GgufBuilder::new();
    for t in table {
        b.add_f32_tensor(&t.name, &t.dims, t.ty, &t.values)
            .unwrap_or_else(|e| panic!("encode {}: {e}", t.name));
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

#[test]
fn mimo2_quantized_synthetic_runner_executes_dense_moe_and_ring_paths() {
    let cfg = quant_config(256);
    let table = quant_tensors(256);
    let gguf = Arc::new(quant_gguf(&table));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");

    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let mut runner = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
    // Full layer 1 x kv 2 x (32+32) x 4B = 512 B/pos; two SWA layers
    // x kv 4 x 64 x 4B = 1024 B/row over a 5-row ring.
    assert_eq!(runner.state_bytes_at(16), 16 * 512 + 2 * 5 * 1024);

    let prefill = runner
        .prefill_batch(&tokens, 0, true)
        .unwrap()
        .expect("logits");
    assert_eq!(prefill.len(), 32);
    assert!(prefill.iter().all(|v| v.is_finite()));

    let mut seq = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
    let mut last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        last = seq.forward_token(tok, i).unwrap().to_vec();
    }
    assert_eq!(
        prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        last.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // Deterministic across reset and rewind replay.
    runner.reset();
    let again = runner
        .prefill_batch(&tokens, 0, true)
        .unwrap()
        .expect("logits");
    assert_eq!(
        prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        again.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    runner.rewind(4).unwrap();
    let tail = runner
        .prefill_batch(&tokens[4..], 4, true)
        .unwrap()
        .expect("logits");
    assert_eq!(
        prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        tail.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn mimo2_validate_tensors_rejects_missing_extra_bad_dims_types_and_alignment() {
    let cfg = quant_config(256);
    let table = quant_tensors(256);
    let gguf = quant_gguf(&table);
    cfg.validate_tensors(&gguf).expect("accepted");

    // Missing tensor.
    let mut t = table.clone();
    t.retain(|x| x.name != "blk.1.attn_sinks.weight");
    let g = quant_gguf(&t);
    match cfg.validate_tensors(&g) {
        Err(EngineError::MissingTensor(name)) => assert_eq!(name, "blk.1.attn_sinks.weight"),
        other => panic!("expected missing tensor, got {other:?}"),
    }

    // Unexpected extra tensor.
    let mut t = table.clone();
    t.push(qmat("extra.weight", &[256], GgmlType::F32, 999, 0.01));
    let g = quant_gguf(&t);
    assert!(matches!(
        cfg.validate_tensors(&g),
        Err(EngineError::UnsupportedFeature(msg)) if msg.contains("extra.weight")
    ));

    // Wrong shape.
    let mut t = table.clone();
    for x in t.iter_mut() {
        if x.name == "blk.0.attn_norm.weight" {
            x.dims = vec![128];
            x.values = synth_values(128, 5, 0.05);
        }
    }
    let g = quant_gguf(&t);
    assert!(matches!(
        cfg.validate_tensors(&g),
        Err(EngineError::TensorShape { name, .. }) if name == "blk.0.attn_norm.weight"
    ));

    // Non-F32 storage for a tensor that must be F32.
    let mut t = table.clone();
    for x in t.iter_mut() {
        if x.name == "blk.0.attn_norm.weight" {
            x.ty = GgmlType::Q8_0;
        }
    }
    let g = quant_gguf(&t);
    assert!(matches!(
        cfg.validate_tensors(&g),
        Err(EngineError::UnsupportedTensorType { name, .. }) if name == "blk.0.attn_norm.weight"
    ));

    // Routed gate and up must share one storage type per MoE block.
    let mut t = table.clone();
    for x in t.iter_mut() {
        if x.name == "blk.1.ffn_up_exps.weight" {
            x.ty = GgmlType::Q4_K;
        }
    }
    let g = quant_gguf(&t);
    match cfg.validate_tensors(&g) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.contains("differs from up"), "{msg}");
        }
        other => panic!("expected gate/up mismatch rejection, got {other:?}"),
    }

    // Matrix row length not a multiple of the storage block size.
    let cfg240 = quant_config(240);
    let table240 = quant_tensors(240);
    let g = quant_gguf(&table240);
    match cfg240.validate_tensors(&g) {
        Err(EngineError::InvalidMetadata { key, reason }) => {
            assert!(key.contains("ffn_down.weight"), "{key}");
            assert!(reason.contains("not a multiple"), "{reason}");
        }
        other => panic!("expected block-alignment rejection, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer / chat template goldens
// ---------------------------------------------------------------------------

const SPECIAL_TOKENS: &[(u32, &str)] = &[
    (151_643, "<|endoftext|>"),
    (151_644, "<|im_start|>"),
    (151_645, "<|im_end|>"),
    (151_657, "<tool_call>"),
    (151_658, "</tool_call>"),
    (151_667, "<think>"),
    (151_668, "</think>"),
];

fn sparse_tokenizer_gguf() -> GgufFile {
    let fixture: Json = serde_json::from_str(SPARSE_TOKENIZER).expect("sparse tokenizer JSON");
    let vocab_size = fixture["vocab_size"].as_u64().unwrap() as usize;
    assert_eq!(vocab_size, 152_576);
    let mut tokens: Vec<Value> = vec![Value::String(String::new()); vocab_size];
    let mut token_types: Vec<Value> = vec![Value::I32(5); vocab_size];
    for (id, text) in SPECIAL_TOKENS {
        tokens[*id as usize] = Value::String((*text).into());
        token_types[*id as usize] = Value::I32(3);
    }
    for (id, text) in fixture["token_ids"].as_object().expect("token_ids") {
        let id: usize = id.parse().expect("token id");
        tokens[id] = Value::String(text.as_str().expect("token string").into());
        token_types[id] = Value::I32(1);
    }
    let merges: Vec<Value> = fixture["merges"]
        .as_array()
        .expect("merges")
        .iter()
        .map(|m| Value::String(m.as_str().expect("merge string").into()))
        .collect();
    let mut b = GgufBuilder::new();
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String("qwen2".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: tokens,
        },
    );
    b.add_metadata(
        "tokenizer.ggml.token_type",
        Value::Array {
            ty: 5,
            values: token_types,
        },
    );
    b.add_metadata(
        "tokenizer.ggml.merges",
        Value::Array {
            ty: 8,
            values: merges,
        },
    );
    b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(151_645));
    b.add_metadata("tokenizer.ggml.padding_token_id", Value::U32(151_643));
    b.add_metadata("tokenizer.ggml.add_bos_token", Value::Bool(false));
    b.add_metadata("tokenizer.ggml.add_eos_token", Value::Bool(false));
    b.add_metadata(
        "tokenizer.chat_template",
        Value::String(CHAT_TEMPLATE.into()),
    );
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

fn chat_scenario(name: &str) -> (Vec<ChatMessage>, ChatOptions) {
    let default_opts = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        template: None,
        tools: None,
        extra: None,
    };
    match name {
        "france" => (
            vec![ChatMessage::new(
                "user",
                "What is the capital of France? Answer with one word.",
            )],
            default_opts,
        ),
        "france_nothink" => (
            vec![ChatMessage::new(
                "user",
                "What is the capital of France? Answer with one word.",
            )],
            ChatOptions {
                enable_thinking: Some(false),
                ..default_opts
            },
        ),
        "system_tools" => {
            let tools = json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }]);
            (
                vec![
                    ChatMessage::new("system", "Be helpful."),
                    ChatMessage::new("user", "What is the weather in Paris?"),
                ],
                ChatOptions {
                    tools: Some(tools),
                    ..default_opts
                },
            )
        }
        "assistant_hist" => {
            let mut assistant = ChatMessage::new("assistant", "Hello!");
            assistant.reasoning_content = Some("thinking...".into());
            assistant.tool_calls = Some(json!([{
                "function": {"name": "f", "arguments": "{\"a\": 1}"}
            }]));
            (
                vec![
                    ChatMessage::new("user", "Hi"),
                    assistant,
                    ChatMessage::new("tool", "ok"),
                ],
                default_opts,
            )
        }
        other => panic!("unknown chat scenario {other}"),
    }
}

#[test]
fn mimo2_chat_template_and_tokenizer_goldens_match() {
    let gguf = sparse_tokenizer_gguf();
    let tokenizer = loki_tokenizer::Tokenizer::from_gguf(&gguf).expect("tokenizer");
    assert_eq!(tokenizer.vocab_size(), 152_576);
    assert_eq!(tokenizer.pre_type(), "qwen2");
    assert_eq!(tokenizer.eos_token_id(), Some(151_645));
    assert_eq!(tokenizer.pad_token_id(), Some(151_643));

    let goldens: Json = serde_json::from_str(CHAT_GOLDENS).expect("chat goldens");
    for name in ["france", "france_nothink", "system_tools", "assistant_hist"] {
        let (messages, opts) = chat_scenario(name);
        let rendered = render_chat_template(Some(CHAT_TEMPLATE), &tokenizer, &messages, &opts)
            .unwrap_or_else(|e| panic!("render {name}: {e}"));
        let want_text = goldens[name]["text"].as_str().expect("golden text");
        assert_eq!(rendered, want_text, "rendered text mismatch for {name}");
        let want_ids: Vec<u32> = goldens[name]["ids"]
            .as_array()
            .expect("golden ids")
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids = tokenizer.encode(&rendered);
        assert_eq!(ids, want_ids, "token ids mismatch for {name}");
    }
    // Exact lengths documented by the fixture.
    let count = |name: &str| goldens[name]["ids"].as_array().unwrap().len();
    assert_eq!(count("france"), 19);
    assert_eq!(count("france_nothink"), 21);
    assert_eq!(count("system_tools"), 92);
    assert_eq!(count("assistant_hist"), 36);
}

#[test]
fn mimo2_chat_template_handles_content_parts_and_unknown_thinking_var() {
    let tokenizer = loki_tokenizer::Tokenizer::from_gguf(&sparse_tokenizer_gguf()).unwrap();
    // enable_thinking is undefined in this render (no kwarg) and must not
    // trigger an error in the template's `enable_thinking is false` test.
    let msg = ChatMessage::new("user", "plain");
    let rendered = render_chat_template(
        Some(CHAT_TEMPLATE),
        &tokenizer,
        &[msg],
        &ChatOptions::default(),
    )
    .unwrap();
    assert_eq!(
        rendered,
        "<|im_start|>user\nplain<|im_end|><|im_start|>assistant\n"
    );
    // Content-part rendering: ChatMessage.content is a string, so exercise
    // the template's own macros through a direct render with array content.
    let mut env = minijinja::Environment::new();
    env.add_filter(
        "tojson",
        |v: &minijinja::Value, args: minijinja::value::Kwargs| {
            args.assert_all_used()?;
            Ok(minijinja::Value::from(
                serde_json::to_string(v).unwrap_or_default(),
            ))
        },
    );
    let ctx = json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "look "},
            {"type": "image", "url": "x"},
            {"type": "video", "url": "y"},
            {"type": "audio", "url": "z"},
            " tail"
        ]}],
        "add_generation_prompt": true,
    });
    let out = env
        .render_str(CHAT_TEMPLATE, minijinja::value::Serde(&ctx))
        .unwrap();
    assert_eq!(
        out,
        "<|im_start|>user\nlook <|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|mimo_audio_start|><|audio_pad|><|mimo_audio_end|> tail<|im_end|><|im_start|>assistant\n"
    );
}

// ---------------------------------------------------------------------------
// Format inspection and early error handling
// ---------------------------------------------------------------------------

#[test]
fn mimo2_inspect_reports_loadable_architecture() {
    let g = parse_tiny_golden();
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("mimo2".into()));
    b.add_metadata("general.type", Value::String("model".into()));
    b.add_metadata("general.name", Value::String("tiny mimo2".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: vec![Value::String("a".into())],
        },
    );
    for (name, dims, data) in g.tensors.iter().take(2) {
        add_f32_tensor(&mut b, name, dims, data);
    }
    let bytes = b.build().unwrap();
    let path = std::env::temp_dir().join(format!("loki-mimo2-inspect-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let report = loki_formats::inspect(&path);
    let _ = std::fs::remove_file(&path);
    let report = report.expect("inspect tiny mimo2 gguf");
    assert_eq!(report.architecture.as_deref(), Some("mimo2"));
    assert!(report.loadable, "hint: {:?}", report.hint);
    assert_eq!(report.tensor_count, 2);
}

#[test]
fn mimo2_rejects_truncated_gguf_early() {
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("mimo2".into()));
    b.add_tensor("t", &[32], GgmlType::F32, vec![0u8; 128]);
    let mut bytes = b.build().unwrap();
    bytes.truncate(bytes.len() - 16);
    let path =
        std::env::temp_dir().join(format!("loki-mimo2-truncated-{}.gguf", std::process::id()));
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
// Real-checkpoint tests (skipped with a message when the model is absent or
// the download is incomplete)
// ---------------------------------------------------------------------------

fn skip_without_real_model(test: &str) -> Option<PathBuf> {
    let Some(value) = std::env::var_os("LOKI_MIMO2_MODEL") else {
        eprintln!("skipping {test}: LOKI_MIMO2_MODEL is not set");
        return None;
    };
    let path = PathBuf::from(value);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() && meta.len() == REAL_MODEL_BYTES => Some(path),
        Ok(meta) if meta.is_file() => {
            eprintln!(
                "skipping {test}: {} is {} bytes, expected {REAL_MODEL_BYTES} (download incomplete)",
                path.display(),
                meta.len()
            );
            None
        }
        _ => {
            eprintln!("skipping {test}: LOKI_MIMO2_MODEL is not a file");
            None
        }
    }
}

fn load_real(path: &PathBuf, ctx: usize) -> Engine {
    Engine::load(
        path,
        EngineOptions {
            device: Device::Cpu,
            context_size: Some(ctx),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .expect("load mimo2 model")
}

#[test]
fn mimo2_metadata_chat_template_and_prompt_tokens() {
    let Some(path) = skip_without_real_model("mimo2_metadata_chat_template_and_prompt_tokens")
    else {
        return;
    };
    let engine = load_real(&path, 64);
    let info = engine.info();
    assert_eq!(info.architecture, "mimo2");
    assert_eq!(info.n_vocab, 152_576);
    assert_eq!(info.n_embd, 4096);
    assert_eq!(info.n_layer, 48);
    assert_eq!(info.n_head, 64);
    assert_eq!(info.n_head_kv, 4);
    assert_eq!(info.key_length, 192);
    assert_eq!(info.value_length, 128);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.n_expert, 256);
    assert_eq!(info.n_expert_used, 8);
    assert!(info.is_moe);
    assert_eq!(info.backend, "cpu (mimo2)");
    assert_eq!(info.kv_type, "f32");
    assert_eq!(info.tokenizer_pre, "qwen2");
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap(),
        info.kv_cache_bytes
    );
    assert!(
        info.warnings.iter().any(|w| w.contains("NextN")),
        "expected NextN warning, got {:?}",
        info.warnings
    );
    let info_json = serde_json::to_value(info).unwrap();
    assert!(info_json.get("mimo2").is_some());
    assert!(info_json.get("qwen4exp").is_none());
    let summary = info.mimo2.as_ref().expect("mimo2 summary");
    assert_eq!(summary.hidden_size, 4096);
    assert_eq!(summary.vocab_size, 152_576);
    assert_eq!(summary.text_layers, 48);
    assert_eq!(summary.nextn_blocks, 3);
    assert_eq!(summary.dense_layers, 4);
    assert_eq!(summary.moe_layers, 47);
    assert_eq!(summary.full_attention_layers, 9);
    assert_eq!(summary.sliding_attention_layers, 42);
    assert_eq!(summary.kv_heads_full, 4);
    assert_eq!(summary.kv_heads_swa, 8);
    assert_eq!(summary.head_dim, 192);
    assert_eq!(summary.v_head_dim, 128);
    assert_eq!(summary.rotary_dim, 64);
    assert_eq!(summary.experts, 256);
    assert_eq!(summary.experts_per_token, 8);
    assert_eq!(summary.expert_ff, 2048);
    assert_eq!(summary.dense_ff, 16_384);
    assert!(!summary.shared_expert);
    assert_eq!(summary.sliding_window_prev, 128);
    assert_eq!(summary.gating, "sigmoid");
    assert!((summary.value_scale - 0.707).abs() < 1e-4);
    assert_eq!(summary.context_length, 1_048_576);
    assert!((summary.rope_theta_full - 1.0e7).abs() < 1.0);
    assert!((summary.rope_theta_swa - 1.0e4).abs() < 1.0);

    let goldens: Json = serde_json::from_str(CHAT_GOLDENS).expect("chat goldens");
    for name in ["france", "france_nothink", "system_tools", "assistant_hist"] {
        let (messages, opts) = chat_scenario(name);
        let rendered = engine.render_chat(&messages, &opts).unwrap();
        assert_eq!(
            rendered,
            goldens[name]["text"].as_str().unwrap(),
            "rendered text mismatch for {name}"
        );
        let want_ids: Vec<u32> = goldens[name]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids = engine.tokenize(&rendered, true);
        assert_eq!(ids, want_ids, "token ids mismatch for {name}");
    }
}

#[test]
fn mimo2_france_greedy_sanity() {
    let Some(path) = skip_without_real_model("mimo2_france_greedy_sanity") else {
        return;
    };
    let engine = load_real(&path, 256);
    let goldens: Json = serde_json::from_str(CHAT_GOLDENS).unwrap();
    let ids: Vec<u32> = goldens["france_nothink"]["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let prompt = goldens["france_nothink"]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let req = GenerateRequest::new("", SamplingParams::greedy(4));
    let req = GenerateRequest {
        prompt,
        prompt_tokens: Some(ids),
        parse_reasoning: false,
        ..req
    };
    let started = std::time::Instant::now();
    let out = engine.generate_text(&req).expect("greedy decode");
    let text = engine.detokenize(&out.tokens, true).unwrap();
    println!(
        "mimo2 France tokens: {:?} text={text:?} finish={:?} elapsed={:?}",
        out.tokens,
        out.finish_reason,
        started.elapsed()
    );
    assert!(!out.tokens.is_empty());
    assert!(out.tokens.len() <= 4);
    assert!(out.tokens.iter().all(|&t| (t as usize) < 152_576));
    assert!(matches!(
        out.finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));
}

#[test]
fn mimo2_rejects_gpu_and_deferred_options() {
    let Some(path) = skip_without_real_model("mimo2_rejects_gpu_and_deferred_options") else {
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
            .unwrap_or_else(|| panic!("expected mimo2 load to reject unsupported options"))
    };
    let mut o = base.clone();
    o.device = Device::Gpu;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.kv_type = KvCacheType::Int8;
    match err(o) {
        EngineError::UnsupportedFeature(msg) => assert!(msg.contains("f32 KV cache"), "{msg}"),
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
    o.speculative = loki_engine::SpeculativeMode::Prompt;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.moe_expert_format = MoeExpertFormat::Raw;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.moe_fast_path = MoeFastPath::Off;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.vram_budget_mib = Some(1024);
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));
    let mut o = base.clone();
    o.gpu_weights = GpuWeightFormat::F32;
    assert!(matches!(err(o), EngineError::UnsupportedFeature(_)));

    let mut o = base;
    o.device = Device::Auto;
    let engine = Engine::load(&path, o).expect("auto selects cpu");
    assert_eq!(engine.info().backend, "cpu (mimo2)");
    assert_eq!(engine.info().kv_type, "f32");
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap(),
        engine.info().kv_cache_bytes
    );
}
