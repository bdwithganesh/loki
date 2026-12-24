//! Synthetic, golden-fixture and env-gated real-checkpoint tests for the CPU
//! `mimo2` backend.
//!
//! The real-checkpoint tests run only when `LOKI_MIMO2_MODEL` names a
//! complete 151,608,437,152-byte GGUF checkpoint; otherwise they print a skip
//! line and return so the default workspace test run stays self-contained.

mod image_rows;
use image_rows::assert_image_rows_act_like_token;

use std::collections::BTreeMap;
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

/// Normalize embedded `.jinja` fixture text to LF. `.gitattributes` pins
/// `*.jinja` to `eol=lf`, but normalizing defensively keeps the LF goldens
/// passing even if a checkout materializes CRLF on Windows.
fn lf_fixture(raw: &str) -> String {
    raw.replace("\r\n", "\n")
}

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

#[cfg(feature = "gpu")]
#[test]
fn mimo2_tiny_golden_gpu_parity_determinism_and_hybrid() {
    use loki_engine::mimo2::{Mimo2GpuRunner, Mimo2HybridRunner};
    let g = parse_tiny_golden();
    let gguf = Arc::new(tiny_gguf(&g));
    let mut gpu = match Mimo2GpuRunner::new(
        Arc::clone(&gguf),
        g.cfg.clone(),
        16,
        g.cfg.text_layers,
        None,
        None,
    ) {
        Ok(r) => r,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("no suitable GPU adapter")
                || msg.contains("request_device failed")
                || msg.contains("GPU support is not compiled")
            {
                eprintln!("skipping mimo2_tiny_golden_gpu_parity_determinism_and_hybrid: {msg}");
                return;
            }
            panic!("tiny mimo2 GPU runner init failed: {msg}");
        }
    };
    let mut max_err = 0.0f32;
    for (pos, &tok) in g.tokens.iter().enumerate() {
        let got = gpu.forward_token(tok, pos).expect("gpu token").to_vec();
        let want = &g.logits[pos];
        let err = max_abs_diff(&got, want);
        max_err = max_err.max(err);
        assert_eq!(argmax(&got), argmax(want), "argmax at pos {pos}");
    }
    println!("mimo2 tiny GPU max abs logit error vs golden: {max_err:e}");
    assert!(max_err < 5e-3, "tiny GPU logits max abs error {max_err}");

    // Batch prefill matches sequential forward bit-for-bit on the GPU.
    gpu.reset();
    let batch = gpu
        .prefill_batch(&g.tokens, 0, true)
        .unwrap()
        .expect("logits");
    assert!(
        gpu.forward_hidden(g.tokens[0], 0).is_err(),
        "forward_hidden must reject a full-GPU runner"
    );
    gpu.reset();
    let mut last = Vec::new();
    for (pos, &tok) in g.tokens.iter().enumerate() {
        last = gpu.forward_token(tok, pos).unwrap().to_vec();
    }
    assert_eq!(
        batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        last.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "GPU prefill_batch must equal sequential forward bit-for-bit"
    );
    // Repeat for deterministic GPU output.
    gpu.reset();
    let again = gpu.prefill_batch(&g.tokens, 0, true).unwrap().unwrap();
    assert_eq!(
        batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "GPU output must be deterministic"
    );
    // Rewind replays exactly.
    gpu.rewind(4).unwrap();
    let tail = gpu.prefill_batch(&g.tokens[4..], 4, true).unwrap().unwrap();
    assert_eq!(
        tail.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        last.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Hybrid GPU-prefix + CPU-tail at every split matches the CPU/golden
    // output within the GPU tolerance.
    for split in 1..g.cfg.text_layers {
        let mut hyb =
            Mimo2HybridRunner::new(Arc::clone(&gguf), g.cfg.clone(), 16, split, None, None)
                .expect("hybrid runner");
        let got = hyb.prefill_batch(&g.tokens, 0, true).unwrap().unwrap();
        let err = max_abs_diff(&got, &last);
        println!("mimo2 tiny hybrid split {split} max abs logit diff vs GPU: {err:e}");
        assert!(err < 5e-3, "hybrid split {split} max abs diff {err}");
        assert_eq!(argmax(&got), argmax(&last), "hybrid split {split} argmax");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_quantized_synthetic_gpu_parity_and_hybrid() {
    use loki_engine::mimo2::{Mimo2GpuRunner, Mimo2HybridRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let cpu_steps: Vec<Vec<f32>> = (0..tokens.len())
        .map(|i| cpu_logits_at(&tokens[..=i], &gguf, &cfg))
        .collect();
    let mut gpu = match Mimo2GpuRunner::new(
        Arc::clone(&gguf),
        cfg.clone(),
        16,
        cfg.text_layers,
        None,
        None,
    ) {
        Ok(r) => r,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("no suitable GPU adapter")
                || msg.contains("request_device failed")
                || msg.contains("GPU support is not compiled")
            {
                eprintln!("skipping mimo2_quantized_synthetic_gpu_parity_and_hybrid: {msg}");
                return;
            }
            panic!("quant mimo2 GPU runner init failed: {msg}");
        }
    };
    let mut max_diff = 0.0f32;
    let mut last_seq = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        let got = gpu.forward_token(tok, i).expect("gpu token").to_vec();
        let cpu_step = &cpu_steps[i];
        let d = max_abs_diff(&got, cpu_step);
        max_diff = max_diff.max(d);
        assert_eq!(argmax(&got), argmax(cpu_step), "argmax at pos {i}");
        if i + 1 == tokens.len() {
            last_seq = got;
        }
    }
    println!("mimo2 quantized GPU vs CPU max abs logit diff: {max_diff:e}");
    assert!(max_diff < 5e-2, "quantized GPU vs CPU max diff {max_diff}");
    gpu.reset();
    let batch = gpu.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let batch_vs_seq = max_abs_diff(&batch, &last_seq);
    let batch_vs_cpu = max_abs_diff(&batch, cpu_steps.last().unwrap());
    println!(
        "mimo2 quantized batched prefill vs sequential GPU diff: {batch_vs_seq:e}, vs CPU: {batch_vs_cpu:e}"
    );
    assert!(
        batch_vs_seq < 1e-4,
        "batched prefill vs sequential {batch_vs_seq}"
    );
    assert!(batch_vs_cpu < 5e-2, "batched prefill vs CPU {batch_vs_cpu}");
    assert_eq!(argmax(&batch), argmax(&last_seq));
    // How the CPU and the GPU divide the experts depends on how fast they were before,
    // so the last bits may differ.
    gpu.reset();
    let again = gpu.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let again_vs_batch = max_abs_diff(&again, &batch);
    assert!(again_vs_batch < 1e-5, "second prefill {again_vs_batch}");
    // Hybrid splits (2 GPU layers + 1 CPU tail, 1 GPU + 2 CPU).
    for split in 1..cfg.text_layers {
        let mut hyb = Mimo2HybridRunner::new(Arc::clone(&gguf), cfg.clone(), 16, split, None, None)
            .unwrap_or_else(|e| panic!("hybrid split {split}: {e}"));
        let got = hyb.prefill_batch(&tokens, 0, true).unwrap().unwrap();
        let diff = max_abs_diff(&got, &batch);
        println!("mimo2 quantized hybrid split {split} max abs diff vs GPU: {diff:e}");
        assert!(diff < 1e-2, "hybrid split {split} diff {diff}");
        assert_eq!(argmax(&got), argmax(&batch));
    }
}

#[cfg(feature = "gpu")]
fn skip_gpu_error<T>(result: Result<T, EngineError>, test: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            let msg = error.to_string();
            if msg.contains("no suitable GPU adapter")
                || msg.contains("request_device failed")
                || msg.contains("GPU support is not compiled")
            {
                eprintln!("skipping {test}: {msg}");
                None
            } else {
                panic!("{test}: {msg}");
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_batched_prefill_chunks_ring_cache_and_options() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner, Mimo2HybridRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens: Vec<u32> = vec![
        3, 7, 11, 13, 17, 19, 23, 3, 5, 9, 15, 21, 27, 29, 31, 2, 4, 6, 8, 10, 12, 14, 16, 18,
    ];
    let capacity = 64usize;
    let Some(mut seq) = skip_gpu_error(
        Mimo2GpuRunner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            None,
            None,
        ),
        "mimo2_gpu_batched_prefill_chunks_ring_cache_and_options",
    ) else {
        return;
    };
    let mut last_seq = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        let got = seq.forward_token(tok, i).unwrap().to_vec();
        if i + 1 == tokens.len() {
            last_seq = got;
        }
    }
    // Default chunk (16, two chunks crossing the 5-row sliding ring) and
    // explicit chunk sizes 4/8/16 all match the sequential GPU output.
    for chunk in [None, Some(4usize), Some(8), Some(16)] {
        let mut runner = match skip_gpu_error(
            Mimo2GpuRunner::new_with_options(
                Arc::clone(&gguf),
                cfg.clone(),
                capacity,
                cfg.text_layers,
                Mimo2GpuOptions {
                    prefill_chunk: chunk,
                    host_expert_cache_mib: Some(0),
                    ..Mimo2GpuOptions::default()
                },
            ),
            "mimo2_gpu_batched_prefill_chunks_ring_cache_and_options",
        ) {
            Some(r) => r,
            None => return,
        };
        let got = runner.prefill_batch(&tokens, 0, true).unwrap().unwrap();
        let diff = max_abs_diff(&got, &last_seq);
        println!("mimo2 batched prefill chunk {chunk:?} vs sequential GPU diff: {diff:e}");
        assert!(diff < 1e-4, "chunk {chunk:?} diff {diff}");
        assert_eq!(argmax(&got), argmax(&last_seq));
        // Continue with one decode token after batched prefill.
        let pos = tokens.len();
        let next = 9u32;
        let batch_next = runner.forward_token(next, pos).unwrap().to_vec();
        assert_eq!(argmax(&batch_next), {
            seq.reset();
            for (i, &tok) in tokens.iter().enumerate() {
                seq.forward_token(tok, i).unwrap();
            }
            argmax(seq.forward_token(next, pos).unwrap())
        });
        if chunk == Some(8) {
            // Mixed decode-replay prefix + batched tail (rewind resets KV and
            // replays the retained prefix token-by-token on the decode path).
            runner.rewind(8).unwrap();
            let tail = runner
                .prefill_batch(&tokens[8..], 8, true)
                .unwrap()
                .unwrap();
            let diff = max_abs_diff(&tail, &last_seq);
            assert!(diff < 1e-4, "rewind+batch diff {diff}");
            assert_eq!(argmax(&tail), argmax(&last_seq));
        }
    }

    // The host tier shares the routed experts among CPU and GPU so that both are
    // done early, which changes no more than the rounding.
    let mut no_host = Mimo2GpuRunner::new_with_options(
        Arc::clone(&gguf),
        cfg.clone(),
        capacity,
        cfg.text_layers,
        Mimo2GpuOptions {
            prefill_chunk: Some(8),
            expert_cache_mib: Some(0),
            host_expert_cache_mib: Some(0),
            ..Mimo2GpuOptions::default()
        },
    )
    .expect("no-host runner");
    let out_nohost = no_host.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let st0 = no_host.expert_cache_stats();
    assert_eq!(st0.host_slots, 0);
    assert_eq!(st0.host_hits, 0);
    assert_eq!(st0.host_misses, 0);

    let mut with_host = Mimo2GpuRunner::new_with_options(
        Arc::clone(&gguf),
        cfg.clone(),
        capacity,
        cfg.text_layers,
        Mimo2GpuOptions {
            prefill_chunk: Some(8),
            expert_cache_mib: Some(0),
            ..Mimo2GpuOptions::default()
        },
    )
    .expect("host-cache runner");
    let summary = with_host.summary();
    assert!(summary.host_expert_cache_slots > 0, "{summary:?}");
    assert!(summary.host_expert_cache_bytes > 0, "{summary:?}");
    let out_first = with_host.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let diff = max_abs_diff(&out_first, &out_nohost);
    assert!(diff < 1e-3, "host tier vs streaming diff {diff}");
    assert_eq!(argmax(&out_first), argmax(&out_nohost));
    let st1 = with_host.expert_cache_stats();
    assert!(st1.host_slots > 0, "{st1:?}");
    assert!(st1.host_resident > 0, "{st1:?}");
    assert!(st1.host_hits + st1.host_misses > 0, "{st1:?}");
    with_host.reset();
    let out_second = with_host.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let diff = max_abs_diff(&out_second, &out_first);
    assert!(diff < 1e-6, "second pass diff {diff}");
    let st2 = with_host.expert_cache_stats();
    assert!(
        st2.host_hits > 0,
        "second run should hit host cache: {st2:?}"
    );

    // Hybrid GPU-prefix + CPU-tail shared cache across chunks matches the
    // sequential hybrid path.
    let Some(mut hyb_seq) = skip_gpu_error(
        Mimo2HybridRunner::new(Arc::clone(&gguf), cfg.clone(), capacity, 1, None, None),
        "mimo2_gpu_batched_prefill_chunks_ring_cache_and_options",
    ) else {
        return;
    };
    let mut hyb_last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        let got = hyb_seq.forward_token(tok, i).unwrap().to_vec();
        if i + 1 == tokens.len() {
            hyb_last = got;
        }
    }
    let mut hyb = Mimo2HybridRunner::new_with_options(
        Arc::clone(&gguf),
        cfg.clone(),
        capacity,
        1,
        Mimo2GpuOptions {
            prefill_chunk: Some(8),
            host_expert_cache_mib: Some(0),
            ..Mimo2GpuOptions::default()
        },
    )
    .expect("hybrid batched runner");
    let got = hyb.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let diff = max_abs_diff(&got, &hyb_last);
    println!("mimo2 hybrid batched prefill vs sequential hybrid diff: {diff:e}");
    assert!(diff < 1e-4, "hybrid batched diff {diff}");
    assert_eq!(argmax(&got), argmax(&hyb_last));
    let full_batched = got.clone();
    hyb.rewind(8).unwrap();
    let tail = hyb.prefill_batch(&tokens[8..], 8, true).unwrap().unwrap();
    let mixed_diff = max_abs_diff(&tail, &full_batched);
    assert!(mixed_diff < 1e-4, "hybrid rewind+batch diff {mixed_diff}");
    assert_eq!(argmax(&tail), argmax(&full_batched));
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_batched_prefill_f32_dense_path_parity() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let mut table = quant_tensors(256);
    for t in table.iter_mut() {
        let dense = t.name == "token_embd.weight"
            || t.name == "output.weight"
            || t.name.ends_with("attn_qkv.weight")
            || t.name.ends_with("attn_output.weight")
            || t.name.ends_with("ffn_gate.weight")
            || t.name.ends_with("ffn_up.weight")
            || t.name.ends_with("ffn_down.weight");
        if dense {
            t.ty = GgmlType::F32;
        }
    }
    let gguf = Arc::new(quant_gguf(&table));
    cfg.validate_tensors(&gguf)
        .expect("mixed f32 dense inventory valid");
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let Some(mut seq) = skip_gpu_error(
        Mimo2GpuRunner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            cfg.text_layers,
            None,
            None,
        ),
        "mimo2_gpu_batched_prefill_f32_dense_path_parity",
    ) else {
        return;
    };
    let mut last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        let got = seq.forward_token(tok, i).unwrap().to_vec();
        if i + 1 == tokens.len() {
            last = got;
        }
    }
    let Some(mut batched) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(8),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_batched_prefill_f32_dense_path_parity",
    ) else {
        return;
    };
    let got = batched.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let diff = max_abs_diff(&got, &last);
    println!("mimo2 f32-dense batched prefill vs sequential GPU diff: {diff:e}");
    assert!(diff < 1e-4, "f32 dense batch diff {diff}");
    assert_eq!(argmax(&got), argmax(&last));
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens: Vec<u32> = vec![
        3, 7, 11, 13, 17, 19, 23, 3, 5, 9, 15, 21, 27, 29, 31, 2, 4, 6, 8, 10, 12, 14, 16, 18,
    ];
    let capacity = 64usize;
    let Some(mut reference) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(1),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks",
    ) else {
        return;
    };
    let last_seq = reference.prefill_batch(&tokens, 0, true).unwrap().unwrap();

    // Chunk sizes not divisible by the 4-token GEMV tile, chunk 32, default.
    for chunk in [Some(2usize), Some(3), Some(5), Some(15), Some(32), None] {
        let Some(mut runner) = skip_gpu_error(
            Mimo2GpuRunner::new_with_options(
                Arc::clone(&gguf),
                cfg.clone(),
                capacity,
                cfg.text_layers,
                Mimo2GpuOptions {
                    prefill_chunk: chunk,
                    host_expert_cache_mib: Some(0),
                    ..Mimo2GpuOptions::default()
                },
            ),
            "mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks",
        ) else {
            return;
        };
        assert_ne!(runner.summary().prefill_chunk, 1, "chunk {chunk:?}");
        let got = runner.prefill_batch(&tokens, 0, true).unwrap().unwrap();
        let diff = max_abs_diff(&got, &last_seq);
        println!("mimo2 prefill chunk {chunk:?} vs sequential diff: {diff:e}");
        assert!(diff < 1e-4, "chunk {chunk:?} diff {diff}");
        assert_eq!(argmax(&got), argmax(&last_seq));
    }

    // `prefill_chunk == 1` reports the sequential fallback in the summary.
    assert_eq!(reference.summary().prefill_chunk, 1);
    reference.reset();
    assert_eq!(
        reference
            .prefill_batch(&tokens, 0, true)
            .unwrap()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        last_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Start position > 0 continuation via a manually split batch prefill.
    let Some(mut continued) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(7),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks",
    ) else {
        return;
    };
    assert!(continued
        .prefill_batch(&tokens[..8], 0, false)
        .unwrap()
        .is_none());
    let tail = continued
        .prefill_batch(&tokens[8..], 8, true)
        .unwrap()
        .unwrap();
    let diff = max_abs_diff(&tail, &last_seq);
    assert!(diff < 1e-4, "start_pos continuation diff {diff}");
    assert_eq!(argmax(&tail), argmax(&last_seq));

    // Cache-limited wave cap (2 slots < active wave slots 4) forces multiple
    // MoE waves per chunk; output must remain identical to sequential decode.
    let Some(mut multiwave) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(7),
                max_cache_slots: Some(2),
                shard_slot_limit: Some(1),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks",
    ) else {
        return;
    };
    assert_eq!(multiwave.summary().expert_cache_slots, 2);
    let got = multiwave.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let diff = max_abs_diff(&got, &last_seq);
    println!("mimo2 multi-wave cache-limited prefill diff: {diff:e}");
    assert!(diff < 1e-4, "multi-wave diff {diff}");
    assert_eq!(argmax(&got), argmax(&last_seq));
    let mw_stats = multiwave.expert_cache_stats();
    assert_eq!(mw_stats.slots, 2);
    assert!(mw_stats.uploads > 0 && mw_stats.hits + mw_stats.misses > 0);

    // Streaming (no VRAM cache) statistics count unique keys per wave:
    // misses and uploads agree one-for-one.
    let Some(mut streaming) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(7),
                expert_cache_mib: Some(0),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_prefill_chunk_edges_multiwave_and_fallbacks",
    ) else {
        return;
    };
    let got = streaming.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    assert!(max_abs_diff(&got, &last_seq) < 1e-4);
    let st = streaming.expert_cache_stats();
    assert_eq!(st.slots, 0);
    assert!(st.misses > 0, "{st:?}");
    assert_eq!(st.uploads, st.misses, "{st:?}");
    assert_eq!(st.uploaded_bytes, st.misses * st.slot_bytes, "{st:?}");

    // Invalid chunk sizes are rejected by both the runner and option validation.
    for bad in [0usize, loki_engine::mimo2::MAX_MIMO2_PREFILL_CHUNK + 1] {
        assert!(Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(bad),
                ..Mimo2GpuOptions::default()
            },
        )
        .is_err());
    }
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_mixed_raw_f32_experts_use_sequential_prefill_fallback() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let mut table = quant_tensors(256);
    for t in table.iter_mut() {
        if t.name.starts_with("blk.1.ffn_gate_exps.weight")
            || t.name.starts_with("blk.1.ffn_up_exps.weight")
            || t.name.starts_with("blk.1.ffn_down_exps.weight")
        {
            t.ty = GgmlType::F32;
        }
    }
    let gguf = Arc::new(quant_gguf(&table));
    cfg.validate_tensors(&gguf).expect("mixed inventory valid");
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let Some(mut mixed) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            32,
            cfg.text_layers,
            Mimo2GpuOptions {
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_mixed_raw_f32_experts_use_sequential_prefill_fallback",
    ) else {
        return;
    };
    assert_eq!(
        mixed.summary().prefill_chunk,
        1,
        "mixed raw/F32 experts must fall back to sequential prefill"
    );
    assert!(mixed.summary().expert_cache_slots > 0);
    let got = mixed.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    mixed.reset();
    let mut last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        let out = mixed.forward_token(tok, i).unwrap().to_vec();
        if i + 1 == tokens.len() {
            last = out;
        }
    }
    let diff = max_abs_diff(&got, &last);
    println!("mixed raw/F32 sequential-parity diff: {diff:e}");
    assert!(diff < 1e-4, "mixed sequential parity diff {diff}");
    assert_eq!(argmax(&got), argmax(&last));
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_budget_fallback_disables_batching_when_batch_scratch_does_not_fit() {
    use loki_engine::mimo2::Mimo2GpuRunner;
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let capacity = 8192usize;
    // Probe adapter availability first (also exercises the batched configuration).
    let Some(probe) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            loki_engine::mimo2::Mimo2GpuOptions {
                vram_budget_mib: Some(48),
                host_expert_cache_mib: Some(0),
                ..loki_engine::mimo2::Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_budget_fallback_disables_batching_when_batch_scratch_does_not_fit",
    ) else {
        return;
    };
    assert_eq!(
        probe.summary().prefill_chunk,
        loki_engine::mimo2::DEFAULT_MIMO2_PREFILL_CHUNK
    );
    drop(probe);
    let mut fallback: Option<Mimo2GpuRunner> = None;
    let mut saw_batched = false;
    for budget in 1u64..=48 {
        match Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            loki_engine::mimo2::Mimo2GpuOptions {
                vram_budget_mib: Some(budget),
                host_expert_cache_mib: Some(0),
                ..loki_engine::mimo2::Mimo2GpuOptions::default()
            },
        ) {
            Ok(runner) => {
                let chunk = runner.summary().prefill_chunk;
                if chunk == 16 {
                    saw_batched = true;
                } else {
                    assert_eq!(chunk, 1, "unexpected effective chunk {chunk}");
                    fallback = Some(runner);
                    break;
                }
            }
            Err(_) => {}
        }
    }
    let Some(mut fallback) = fallback else {
        panic!(
            "expected a VRAM budget where sequential fallback fits but batched scratch does not"
        );
    };
    assert_eq!(fallback.summary().prefill_chunk, 1);
    let got = fallback.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    assert!(got.iter().all(|v| v.is_finite()));
    // Verify a larger budget genuinely re-enables batching (the early break
    // above proves the fallback window exists below the batch-capable budget).
    let batched = Mimo2GpuRunner::new_with_options(
        Arc::clone(&gguf),
        cfg.clone(),
        capacity,
        cfg.text_layers,
        loki_engine::mimo2::Mimo2GpuOptions {
            vram_budget_mib: Some(48),
            host_expert_cache_mib: Some(0),
            ..loki_engine::mimo2::Mimo2GpuOptions::default()
        },
    );
    if let Ok(batched) = batched {
        assert_eq!(
            batched.summary().prefill_chunk,
            loki_engine::mimo2::DEFAULT_MIMO2_PREFILL_CHUNK
        );
        saw_batched = true;
    }
    assert!(saw_batched, "larger budget should enable batched prefill");
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_batched_prefill_microbench() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    use std::time::Instant;
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens: Vec<u32> = (0..32).map(|i| (((i * 7 + 3) % 31) + 1) as u32).collect();
    let capacity = 64usize;
    let Some(mut seq_runner) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(1),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_batched_prefill_microbench",
    ) else {
        return;
    };
    let Some(mut batch_runner) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            Mimo2GpuOptions {
                prefill_chunk: Some(16),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_batched_prefill_microbench",
    ) else {
        return;
    };
    // Warm both runners once (VRAM/host caches + pipelines).
    let _ = seq_runner.prefill_batch(&tokens, 0, true).unwrap();
    let _ = batch_runner.prefill_batch(&tokens, 0, true).unwrap();
    // Guard against silently measuring the sequential fallback for both.
    assert_eq!(seq_runner.summary().prefill_chunk, 1);
    assert_eq!(batch_runner.summary().prefill_chunk, 16);
    let batch_summary = batch_runner.summary();
    assert!(batch_summary.host_expert_cache_slots > 0);
    let batch_cache = batch_runner.expert_cache_stats();
    assert!(batch_cache.host_resident > 0, "{batch_cache:?}");
    assert!(
        batch_cache.host_hits + batch_cache.host_misses > 0,
        "{batch_cache:?}"
    );
    let iters = 3u32;
    let mut seq_ns = 0u128;
    let mut batch_ns = 0u128;
    let mut seq_logits = Vec::new();
    let mut batch_logits = Vec::new();
    for _ in 0..iters {
        seq_runner.reset();
        let t = Instant::now();
        seq_logits = seq_runner.prefill_batch(&tokens, 0, true).unwrap().unwrap();
        seq_ns += t.elapsed().as_nanos();
        batch_runner.reset();
        let t = Instant::now();
        batch_logits = batch_runner
            .prefill_batch(&tokens, 0, true)
            .unwrap()
            .unwrap();
        batch_ns += t.elapsed().as_nanos();
    }
    let diff = max_abs_diff(&seq_logits, &batch_logits);
    let seq_ms = seq_ns as f64 / iters as f64 / 1e6;
    let batch_ms = batch_ns as f64 / iters as f64 / 1e6;
    println!(
        "mimo2 synthetic 32-token prefill microbench: sequential {seq_ms:.2} ms ({:.1} tok/s), batched-16 {batch_ms:.2} ms ({:.1} tok/s), speedup {:.2}x, max logit diff {diff:e}",
        tokens.len() as f64 / (seq_ms / 1000.0),
        tokens.len() as f64 / (batch_ms / 1000.0),
        seq_ms / batch_ms,
    );
    assert_eq!(argmax(&seq_logits), argmax(&batch_logits));
    assert!(diff < 1e-4, "microbench batched diff {diff}");
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_kv_accounting_is_half_of_the_cpu_for_capacities() {
    use loki_engine::mimo2::{Mimo2GpuRunner, Mimo2HybridRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let cpu = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 8192).unwrap();
    let Some(gpu) = skip_gpu_error(
        Mimo2GpuRunner::new(
            Arc::clone(&gguf),
            cfg.clone(),
            8192,
            cfg.text_layers,
            None,
            None,
        ),
        "mimo2_gpu_kv_accounting_is_half_of_the_cpu_for_capacities",
    ) else {
        return;
    };
    let Some(hybrid) = skip_gpu_error(
        Mimo2HybridRunner::new(Arc::clone(&gguf), cfg.clone(), 8192, 1, None, None),
        "mimo2_gpu_kv_accounting_is_half_of_the_cpu_for_capacities",
    ) else {
        return;
    };
    // ctx 3/4 are below the 5-row sliding ring; 16/64/128/8192 are above it.
    for capacity in [3usize, 4, 5, 16, 64, 128, 8192] {
        // The GPU keeps half floats, the CPU f32.
        let cpu_bytes = cpu.state_bytes_at(capacity);
        assert_eq!(
            gpu.kv_bytes_at(capacity),
            cpu_bytes / 2,
            "GPU full KV mismatch at capacity {capacity}"
        );
        assert_eq!(
            hybrid.gpu_kv_bytes_at(capacity) * 2 + hybrid.cpu_kv_bytes_at(capacity),
            cpu_bytes,
            "hybrid KV mismatch at capacity {capacity}"
        );
        assert_eq!(
            hybrid.kv_bytes_at(capacity),
            hybrid.gpu_kv_bytes_at(capacity) + hybrid.cpu_kv_bytes_at(capacity)
        );
    }
    assert_eq!(gpu.kv_bytes(), gpu.kv_bytes_at(8192));
    assert_eq!(hybrid.kv_bytes(), hybrid.kv_bytes_at(8192));
    let gs = gpu.summary();
    assert_eq!(gs.slots, 1);
    assert_eq!(gs.kv_bytes_gpu, gpu.kv_bytes());
    assert_eq!(gs.kv_bytes_gpu_total, gpu.kv_bytes());
    assert_eq!(gs.kv_bytes_cpu, 0);
    let hs = hybrid.summary();
    assert_eq!(hs.kv_bytes_gpu + hs.kv_bytes_cpu, hybrid.kv_bytes());
}

/// Another turn of a conversation continues from the last checkpoint that it
/// shares with the previous one.
#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_checkpoints_continue_like_a_fresh_runner() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    let runner = |capacity| {
        // Experts always run on the GPU, so not a bit may change.
        let options = Mimo2GpuOptions {
            host_expert_cache_mib: Some(0),
            ..Mimo2GpuOptions::default()
        };
        let (gguf, cfg) = (Arc::clone(&gguf), cfg.clone());
        let layers = cfg.text_layers;
        Mimo2GpuRunner::new_with_options(gguf, cfg, capacity, layers, options)
    };
    let vocab = cfg.n_vocab as u32;
    let mut text: Vec<u32> = (0..40).map(|i| (i * 23 + 5) % vocab).collect();
    let test = "mimo2_gpu_checkpoints_continue_like_a_fresh_runner";
    let Some(mut fresh) = skip_gpu_error(runner(44), test) else {
        return;
    };
    let mut runner = runner(24).unwrap();
    for pos in 0..40 {
        if [10, 20, 30].contains(&pos) {
            runner.checkpoint();
        }
        if pos == 24 {
            // The checkpoints survive the move to larger buffers.
            runner.resize(44).unwrap();
        }
        runner.forward_token(text[pos], pos).unwrap();
    }
    for (pos, reached) in [(35, 30), (29, 20), (12, 10), (9, 0)] {
        assert_eq!(runner.wind_back(pos), reached);
        assert_eq!(runner.position(), reached);
        for token in &mut text[reached..] {
            *token = (*token + 1) % vocab;
        }
        fresh.reset();
        for (pos, &token) in text.iter().enumerate() {
            let want = fresh.forward_token(token, pos).unwrap();
            if pos >= reached {
                let got = runner.forward_token(token, pos).unwrap();
                assert_eq!(got, want, "from {reached}, position {pos}");
            }
        }
    }
}

/// A context that grows with the sequence gives the logits of a roomy one, on
/// the GPU, the CPU and both, and gives its memory back.
#[cfg(feature = "gpu")]
#[test]
fn mimo2_context_grows_with_the_sequence() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner, Mimo2HybridRunner};
    const LENGTH: usize = 40;
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    let text: Vec<u32> = (0..LENGTH)
        .map(|i| ((i * 23 + 5) % cfg.n_vocab) as u32)
        .collect();
    // Experts always run on the GPU, so not a bit may change.
    let options = || Mimo2GpuOptions {
        host_expert_cache_mib: Some(0),
        prefill_chunk: Some(4),
        ..Mimo2GpuOptions::default()
    };
    let (gguf, cfg) = (&gguf, &cfg);
    let cpu = |capacity| Mimo2Runner::new(Arc::clone(gguf), cfg.clone(), capacity).unwrap();
    let gpu = |capacity| {
        Mimo2GpuRunner::new_with_options(
            Arc::clone(gguf),
            cfg.clone(),
            capacity,
            cfg.text_layers,
            options(),
        )
    };
    let hybrid = |capacity| {
        Mimo2HybridRunner::new_with_options(Arc::clone(gguf), cfg.clone(), capacity, 1, options())
            .unwrap()
    };
    // The sliding ring has 5 rows, so it grows in the first step only.
    let steps = [(0, 3, 4), (3, 4, 7), (4, 19, 19), (19, 40, 45)];
    macro_rules! check {
        ($name:literal, $roomy:expr, $small:expr) => {
            let mut reference = $roomy;
            let mut runner = $small;
            let small = runner.kv_bytes();
            // The second round starts over in the buffers of the first.
            for round in 0..2 {
                reference.reset();
                for (start, end, capacity) in steps {
                    runner.resize(capacity).unwrap();
                    assert_eq!((runner.capacity(), runner.position()), (capacity, start));
                    let want = reference.prefill_batch(&text[start..end - 1], start, true);
                    let got = runner.prefill_batch(&text[start..end - 1], start, true);
                    assert_eq!(got.ok(), want.ok(), "{} round {round} to {end}", $name);
                    let want = reference.forward_token(text[end - 1], end - 1).unwrap();
                    let got = runner.forward_token(text[end - 1], end - 1).unwrap();
                    assert_eq!(got, want, "{} round {round} pos {}", $name, end - 1);
                    // Smaller than the sequence is not possible.
                    runner.resize(end - 1).unwrap();
                    assert_eq!(runner.capacity(), capacity);
                }
                assert!(runner.kv_bytes() > small);
                runner.reset();
                runner.resize(4).unwrap();
                assert_eq!(runner.kv_bytes(), small);
            }
        };
    }
    check!("cpu", cpu(64), cpu(4));
    let Some(small) = skip_gpu_error(gpu(4), "mimo2_context_grows_with_the_sequence") else {
        return;
    };
    check!("gpu", gpu(64).unwrap(), small);
    check!("hybrid", hybrid(64), hybrid(4));
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let cpu_steps: Vec<Vec<f32>> = (0..tokens.len())
        .map(|i| cpu_logits_at(&tokens[..=i], &gguf, &cfg))
        .collect();

    // Streaming path: VRAM expert cache disabled (--moe-expert-cache-mib 0).
    let Some(mut stream) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                expert_cache_mib: Some(0),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging",
    ) else {
        return;
    };
    for (i, &tok) in tokens.iter().enumerate() {
        let got = stream.forward_token(tok, i).unwrap().to_vec();
        assert!(max_abs_diff(&got, &cpu_steps[i]) < 5e-2);
        assert_eq!(argmax(&got), argmax(&cpu_steps[i]));
    }
    let st = stream.expert_cache_stats();
    assert_eq!(st.slots, 0);
    assert_eq!(st.hits, 0);
    assert!(st.misses > 0 && st.uploads > 0);

    // Tiny 3-slot cache split across 3 shards (1 slot/shard) forces both
    // evictions and cross-shard hit copies while keeping topk=2 <= 3 slots.
    let Some(mut evict) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                max_cache_slots: Some(3),
                shard_slot_limit: Some(1),
                prefill_chunk: Some(1),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging",
    ) else {
        return;
    };
    let mut last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        last = evict.forward_token(tok, i).unwrap().to_vec();
        assert!(max_abs_diff(&last, &cpu_steps[i]) < 5e-2);
        assert_eq!(argmax(&last), argmax(&cpu_steps[i]));
    }
    let est = evict.expert_cache_stats();
    assert_eq!(est.slots, 3);
    assert_eq!(est.shards, 3);
    assert_eq!(est.resident, 3);
    assert!(est.evictions > 0, "expected evictions: {est:?}");
    assert!(est.misses > 0);
    // Output is independent of cache state and deterministic across replays.
    evict.reset();
    let replay = evict.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    assert_eq!(
        replay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        last.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Serial host staging (--moe-fast-path off) is bit-identical to parallel
    // staging with the same streaming cache configuration.
    let Some(mut par) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                expert_cache_mib: Some(0),
                fast_path: MoeFastPath::Auto,
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging",
    ) else {
        return;
    };
    let Some(mut serial) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                expert_cache_mib: Some(0),
                fast_path: MoeFastPath::Off,
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_cache_eviction_sharding_streaming_and_serial_staging",
    ) else {
        return;
    };
    assert!(par.summary().prefetch);
    assert!(!serial.summary().prefetch);
    let par_out = par.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    let ser_out = serial.prefill_batch(&tokens, 0, true).unwrap().unwrap();
    assert_eq!(
        par_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ser_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_host_tier_promotes_hot_experts_and_matches_cpu() {
    use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner};
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let Some(mut runner) = skip_gpu_error(
        Mimo2GpuRunner::new_with_options(
            Arc::clone(&gguf),
            cfg.clone(),
            16,
            cfg.text_layers,
            Mimo2GpuOptions {
                max_cache_slots: Some(3),
                shard_slot_limit: Some(2),
                ..Mimo2GpuOptions::default()
            },
        ),
        "mimo2_gpu_host_tier_promotes_hot_experts_and_matches_cpu",
    ) else {
        return;
    };
    assert!(runner.summary().host_expert_cache_slots > 0);
    // The first pass starts on the CPU and fills the VRAM slots; the second one
    // mixes cached experts from both shards with CPU-evaluated ones.
    for _ in 0..2 {
        runner.reset();
        for (i, &tok) in tokens.iter().enumerate() {
            let got = runner.forward_token(tok, i).unwrap().to_vec();
            let want = cpu_logits_at(&tokens[..=i], &gguf, &cfg);
            assert!(max_abs_diff(&got, &want) < 5e-2, "token {i}");
            assert_eq!(argmax(&got), argmax(&want), "token {i}");
        }
    }
    let st = runner.expert_cache_stats();
    assert_eq!((st.slots, st.shards), (3, 2));
    assert_eq!(st.resident, 3, "{st:?}");
    assert!(st.hits > 0 && st.misses > 0, "{st:?}");
}

#[cfg(feature = "gpu")]
#[test]
fn mimo2_gpu_runner_new_rejects_invalid_hand_built_configs() {
    use loki_engine::mimo2::Mimo2GpuRunner;
    let base = quant_config(256);
    let empty = Arc::new(GgufFile::from_bytes(GgufBuilder::new().build().unwrap()).unwrap());
    let check_err = |cfg: Mimo2Config, needle: &str| match Mimo2GpuRunner::new(
        Arc::clone(&empty),
        cfg,
        8,
        2,
        None,
        None,
    ) {
        Err(EngineError::Inference(msg)) => {
            assert!(msg.contains("mimo2 config"), "{msg}");
            assert!(msg.contains(needle), "{msg}");
        }
        Err(other) => panic!("expected config Inference error, got {other:?}"),
        Ok(_) => panic!("invalid hand-built GPU config was accepted"),
    };
    let mut c = base.clone();
    c.kv_full = 0;
    check_err(c, "KV head counts");
    let mut c = base.clone();
    c.kv_swa = 0;
    check_err(c, "KV head counts");
    let mut c = base.clone();
    c.rope_dim = 64;
    check_err(c, "rotary dimension");
    let mut c = base.clone();
    c.swa_span = 0;
    check_err(c, "sliding-window span");
    let mut c = base.clone();
    c.n_head = 0;
    check_err(c, "dimensions");
    // Layer-count bounds are rejected before tensor loading.
    match Mimo2GpuRunner::new(Arc::clone(&empty), base.clone(), 8, 0, None, None) {
        Err(EngineError::Inference(msg)) => assert!(msg.contains("outside 1..="), "{msg}"),
        Ok(_) => panic!("expected layer bound error, got Ok"),
        Err(other) => panic!("expected layer bound error, got {other:?}"),
    }
    match Mimo2GpuRunner::new(
        Arc::clone(&empty),
        base.clone(),
        8,
        base.text_layers + 1,
        None,
        None,
    ) {
        Err(EngineError::Inference(msg)) => assert!(msg.contains("outside 1..="), "{msg}"),
        Ok(_) => panic!("expected layer bound error, got Ok"),
        Err(other) => panic!("expected layer bound error, got {other:?}"),
    }
}

#[cfg(feature = "gpu")]
fn cpu_logits_at(tokens: &[u32], gguf: &Arc<GgufFile>, cfg: &Mimo2Config) -> Vec<f32> {
    let mut r = Mimo2Runner::new(Arc::clone(gguf), cfg.clone(), 16).unwrap();
    let mut last = Vec::new();
    for (i, &tok) in tokens.iter().enumerate() {
        last = r.forward_token(tok, i).unwrap().to_vec();
    }
    last
}

#[test]
fn mimo2_tiny_golden_matches_reference_logits_and_ring_wrap() {
    let g = parse_tiny_golden();
    let gguf = Arc::new(tiny_gguf(&g));
    g.cfg.validate_tensors(&gguf).expect("tiny inventory valid");

    let mut runner = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 16).unwrap();
    assert_eq!(runner.kv_type_label(), "f32");
    assert_eq!(runner.kv_type(), KvCacheType::F32);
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

/// Build an F32 twin whose matrix/vector values are the dequantized values of
/// every tensor in `gguf` (norms and F32 tensors are copied unchanged).
fn dequantized_twin_gguf(gguf: &GgufFile) -> GgufFile {
    let mut b = GgufBuilder::new();
    for info in gguf.tensors() {
        let values = gguf
            .tensor_f32(&info.name)
            .unwrap_or_else(|e| panic!("dequantize {}: {e}", info.name));
        add_f32_tensor(&mut b, &info.name, &info.dims, &values);
    }
    GgufFile::from_bytes(b.build().unwrap()).unwrap()
}

#[test]
fn mimo2_quantized_synthetic_runner_executes_dense_moe_and_ring_paths() {
    let cfg = quant_config(256);
    let table = quant_tensors(256);
    let gguf = Arc::new(quant_gguf(&table));
    cfg.validate_tensors(&gguf).expect("quant inventory valid");
    // F32 twin of the same weights (dequantized rows) as an independent
    // numeric oracle for the quantized runner beyond the tiny fp32 golden.
    let twin_gguf = Arc::new(dequantized_twin_gguf(&gguf));
    cfg.validate_tensors(&twin_gguf)
        .expect("dequantized F32 twin inventory valid");

    let tokens = [3u32, 7, 11, 13, 17, 19, 23];
    let mut runner = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
    // Full layer 1 x kv 2 x (32+32) x 4B = 512 B/pos; two SWA layers
    // x kv 4 x 64 x 4B = 1024 B/row over a 5-row ring.
    assert_eq!(runner.state_bytes_at(16), 16 * 512 + 2 * 5 * 1024);
    assert_eq!(runner.kv_type(), KvCacheType::F32);

    let prefill = runner
        .prefill_batch(&tokens, 0, true)
        .unwrap()
        .expect("logits");
    assert_eq!(prefill.len(), 32);
    assert!(prefill.iter().all(|v| v.is_finite()));

    let mut seq = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
    let mut twin_seq = Mimo2Runner::new(Arc::clone(&twin_gguf), cfg.clone(), 16).unwrap();
    let mut last = Vec::new();
    let mut twin_last = Vec::new();
    let mut twin_diff = 0.0f32;
    for (i, &tok) in tokens.iter().enumerate() {
        last = seq.forward_token(tok, i).unwrap().to_vec();
        twin_last = twin_seq.forward_token(tok, i).unwrap().to_vec();
        let diff = max_abs_diff(&last, &twin_last);
        twin_diff = twin_diff.max(diff);
        assert!(
            diff < 2e-2,
            "position {i}: quantized vs dequantized F32 twin max abs logit diff {diff}"
        );
        assert_eq!(
            argmax(&last),
            argmax(&twin_last),
            "position {i}: argmax differs from dequantized F32 twin"
        );
    }
    println!("mimo2 quantized vs F32 twin max abs logit diff: {twin_diff:e}");
    assert!(max_abs_diff(&prefill, &twin_last) < 2e-2);
    assert_eq!(argmax(&prefill), argmax(&twin_last));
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
// Independent expert-slicing reference and runner-config validation
// ---------------------------------------------------------------------------

fn expert_fixture_config() -> Mimo2Config {
    Mimo2Config {
        name: "synthetic-expert-slicing".into(),
        n_vocab: 4,
        n_embd: 512,
        text_layers: 2,
        block_count: 2,
        nextn_layers: 0,
        n_head: 8,
        head_dim: 32,
        v_head_dim: 32,
        kv_full: 2,
        kv_swa: 4,
        n_ff_dense: 256,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_expert: 256,
        context_length: 16,
        rms_eps: 1e-6,
        rope_theta: 1.0e7,
        rope_theta_swa: 1.0e4,
        rope_dim: 8,
        swa_prev: 4,
        swa_span: 5,
        value_scale: 0.707,
        gating_func: 2,
        layer_kinds: vec![LayerKind::Sliding, LayerKind::Sliding],
        moe_layers: vec![true, true],
        eos_token_id: 3,
        pad_token_id: 2,
        file_type: None,
        quantization_version: None,
    }
}

/// Two-layer MoE fixture with zero attention (so the residual stream is a
/// simple embedding -> MoE -> MoE -> norm -> head chain), hidden 512 and
/// expert width 256 (so gate/up expert row stride `expert*ff` differs from
/// down expert row stride `expert*hidden`). Router weights and selection bias
/// make the four tokens select all four experts.
fn expert_fixture_tensors() -> Vec<QuantTensor> {
    let hidden = 512usize;
    let vocab = 4usize;
    let ff = 256usize;
    let n_expert = 4usize;
    let mut lcg = 987_654_321u64;
    let mut rnd = |scale: f32| {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((lcg >> 33) & 0x7fff) as f32 / 16384.0 - 1.0) * scale
    };
    let mut t = Vec::new();
    let f32t = |t: &mut Vec<QuantTensor>, name: &str, dims: Vec<u64>, values: Vec<f32>| {
        t.push(QuantTensor {
            name: name.to_string(),
            dims,
            ty: GgmlType::F32,
            values,
        });
    };

    // Token embeddings: distinct strong coordinate per token plus small noise.
    let mut emb = vec![0.0f32; hidden * vocab];
    for tok in 0..vocab {
        for d in 0..hidden {
            emb[tok * hidden + d] = rnd(0.04);
        }
        emb[tok * hidden + tok] = 2.0;
    }
    f32t(
        &mut t,
        "token_embd.weight",
        vec![hidden as u64, vocab as u64],
        emb,
    );
    // Output head rows read coordinates 0..3.
    let mut out = vec![0.0f32; hidden * vocab];
    for j in 0..vocab {
        for d in 0..hidden {
            out[j * hidden + d] = rnd(0.05);
        }
        out[j * hidden + j] = 1.5;
    }
    f32t(
        &mut t,
        "output.weight",
        vec![hidden as u64, vocab as u64],
        out,
    );
    let mut out_norm: Vec<f32> = (0..hidden).map(|_| 1.0 + rnd(0.2)).collect();
    out_norm[0] = 1.0;
    f32t(&mut t, "output_norm.weight", vec![hidden as u64], out_norm);

    for layer in 0..2usize {
        let p = format!("blk.{layer}.");
        let attn_norm: Vec<f32> = (0..hidden).map(|_| 1.0 + rnd(0.15)).collect();
        let ffn_norm: Vec<f32> = (0..hidden).map(|_| 1.0 + rnd(0.15)).collect();
        f32t(
            &mut t,
            &format!("{p}attn_norm.weight"),
            vec![hidden as u64],
            attn_norm,
        );
        f32t(
            &mut t,
            &format!("{p}ffn_norm.weight"),
            vec![hidden as u64],
            ffn_norm,
        );
        // Zero attention weights keep the residual stream deterministic.
        let qkv_rows = (8 * 32 + 4 * 32 + 4 * 32) as u64;
        f32t(
            &mut t,
            &format!("{p}attn_qkv.weight"),
            vec![hidden as u64, qkv_rows],
            vec![0.0; hidden * qkv_rows as usize],
        );
        f32t(
            &mut t,
            &format!("{p}attn_output.weight"),
            vec![256, hidden as u64],
            vec![0.0; 256 * hidden],
        );
        f32t(
            &mut t,
            &format!("{p}attn_sinks.weight"),
            vec![8],
            vec![0.0; 8],
        );

        let mut router = vec![0.0f32; hidden * n_expert];
        for e in 0..n_expert {
            for d in 0..hidden {
                router[e * hidden + d] = rnd(0.03);
            }
            router[e * hidden + e] = 3.0;
        }
        f32t(
            &mut t,
            &format!("{p}ffn_gate_inp.weight"),
            vec![hidden as u64, n_expert as u64],
            router,
        );
        f32t(
            &mut t,
            &format!("{p}exp_probs_b.bias"),
            vec![n_expert as u64],
            vec![0.0, 0.2, 0.4, 0.6],
        );
        t.push(qmat(
            &format!("{p}ffn_gate_exps.weight"),
            &[hidden as u64, ff as u64, n_expert as u64],
            GgmlType::Q3_K,
            10_000 + layer as u64 * 100,
            0.12,
        ));
        t.push(qmat(
            &format!("{p}ffn_up_exps.weight"),
            &[hidden as u64, ff as u64, n_expert as u64],
            GgmlType::Q3_K,
            20_000 + layer as u64 * 100,
            0.12,
        ));
        let down_ty = if layer == 0 {
            GgmlType::Q4_K
        } else {
            GgmlType::Q5_K
        };
        t.push(qmat(
            &format!("{p}ffn_down_exps.weight"),
            &[ff as u64, hidden as u64, n_expert as u64],
            down_ty,
            30_000 + layer as u64 * 100,
            0.12,
        ));
    }
    t
}

fn ref_rms_norm(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / n as f64 + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &g)| v * inv * g as f64)
        .collect()
}

fn ref_matvec(w: &[f32], cols: usize, row_start: usize, rows: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let base = (row_start + r) * cols;
        assert!(
            base + cols <= w.len(),
            "reference matvec slice out of range: base={base} cols={cols} len={}",
            w.len()
        );
        let mut s = 0.0f64;
        for c in 0..cols {
            s += w[base + c] as f64 * x[c];
        }
        *dst = s;
    }
    out
}

/// Independent f64 reference forward for the zero-attention MoE fixture:
/// embedding -> RMSNorm -> sigmoid+bias top-k routing -> per-expert SwiGLU
/// with explicit expert-major row slices (`expert*ff` for gate/up,
/// `expert*hidden` for down) -> residual -> final norm -> output head.
fn reference_mimo2_logits(gguf: &GgufFile, cfg: &Mimo2Config, token: u32) -> Vec<f64> {
    let hidden = cfg.n_embd;
    let emb = gguf.tensor_f32("token_embd.weight").unwrap();
    let mut h: Vec<f64> = emb[(token as usize) * hidden..(token as usize + 1) * hidden]
        .iter()
        .map(|&v| v as f64)
        .collect();
    for layer in 0..cfg.text_layers {
        let p = format!("blk.{layer}.");
        let ffn_norm = gguf.tensor_f32(&format!("{p}ffn_norm.weight")).unwrap();
        let x = ref_rms_norm(&h, &ffn_norm, cfg.rms_eps as f64);
        let router = gguf.tensor_f32(&format!("{p}ffn_gate_inp.weight")).unwrap();
        let logits = ref_matvec(&router, hidden, 0, cfg.n_expert, &x);
        let bias = gguf.tensor_f32(&format!("{p}exp_probs_b.bias")).unwrap();
        let scores: Vec<f64> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut order: Vec<usize> = (0..cfg.n_expert).collect();
        order.sort_by(|&a, &b| {
            let ca = scores[a] + bias[a] as f64;
            let cb = scores[b] + bias[b] as f64;
            cb.total_cmp(&ca).then_with(|| a.cmp(&b))
        });
        let mut selected = order[..cfg.n_expert_used].to_vec();
        selected.sort_unstable();
        let denom: f64 = selected.iter().map(|&e| scores[e]).sum::<f64>() + 1e-20;
        let ff = cfg.n_ff_expert;
        let gate_w = gguf
            .tensor_f32(&format!("{p}ffn_gate_exps.weight"))
            .unwrap();
        let up_w = gguf.tensor_f32(&format!("{p}ffn_up_exps.weight")).unwrap();
        let down_w = gguf
            .tensor_f32(&format!("{p}ffn_down_exps.weight"))
            .unwrap();
        for &e in &selected {
            let w = scores[e] / denom;
            let gate = ref_matvec(&gate_w, hidden, e * ff, ff, &x);
            let up = ref_matvec(&up_w, hidden, e * ff, ff, &x);
            let act: Vec<f64> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = ref_matvec(&down_w, ff, e * hidden, hidden, &act);
            for i in 0..hidden {
                h[i] += w * down[i];
            }
        }
    }
    let out_norm = gguf.tensor_f32("output_norm.weight").unwrap();
    let x = ref_rms_norm(&h, &out_norm, cfg.rms_eps as f64);
    let out_w = gguf.tensor_f32("output.weight").unwrap();
    ref_matvec(&out_w, hidden, 0, cfg.n_vocab, &x)
}

fn assert_logits_close(got: &[f32], want: &[f32], label: &str) {
    let scale = want.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
    let diff = max_abs_diff(got, want);
    assert!(
        diff <= 5e-3 * scale + 5e-3,
        "{label}: max abs diff {diff} (scale {scale})"
    );
}

#[test]
fn mimo2_expert_slicing_matches_independent_reference_across_experts_and_quant_types() {
    let cfg = expert_fixture_config();
    let baseline_table = expert_fixture_tensors();
    let tokens = [0u32, 1, 2, 3];

    let run_and_check = |table: &[QuantTensor], label: &str| -> Vec<Vec<f32>> {
        let gguf = Arc::new(quant_gguf(table));
        cfg.validate_tensors(&gguf)
            .expect("fixture inventory valid");
        let mut runner = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 16).unwrap();
        let mut rows = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let got = runner.forward_token(tok, pos).unwrap().to_vec();
            let want: Vec<f32> = reference_mimo2_logits(&gguf, &cfg, tok)
                .iter()
                .map(|&v| v as f32)
                .collect();
            assert_logits_close(&got, &want, &format!("{label} token {tok}"));
            assert_eq!(
                argmax(&got),
                argmax(&want),
                "{label} token {tok}: argmax mismatch vs independent reference"
            );
            rows.push(got);
        }
        rows
    };

    let baseline = run_and_check(&baseline_table, "baseline");
    // Perturb one expert block at a time in both layers (gate/up Q3_K and
    // down Q4_K/Q5_K); every expert must affect at least one token, and the
    // quantized runner must continue matching the independent reference.
    for expert in 0..4usize {
        let mut perturbed = baseline_table.clone();
        for t in &mut perturbed {
            if t.name.ends_with("ffn_gate_exps.weight")
                || t.name.ends_with("ffn_up_exps.weight")
                || t.name.ends_with("ffn_down_exps.weight")
            {
                let block = (t.dims[0] * t.dims[1]) as usize;
                let start = expert * block;
                for v in &mut t.values[start..start + block] {
                    *v = *v * 1.5 + 0.05;
                }
            }
        }
        let changed = run_and_check(&perturbed, &format!("expert {expert} perturbed"));
        let mut max_change = 0.0f32;
        for (a, b) in baseline.iter().zip(changed.iter()) {
            max_change = max_change.max(max_abs_diff(a, b));
        }
        println!("mimo2 expert {expert} perturbation max logit change: {max_change:e}");
        assert!(
            max_change > 1e-3,
            "expert {expert} did not affect any token output (max change {max_change})"
        );
    }
}

#[test]
fn mimo2_runner_new_rejects_invalid_hand_built_configs() {
    let base = quant_config(256);
    let empty = Arc::new(GgufFile::from_bytes(GgufBuilder::new().build().unwrap()).unwrap());
    let check_err =
        |cfg: Mimo2Config, needle: &str| match Mimo2Runner::new(Arc::clone(&empty), cfg, 8) {
            Err(EngineError::Inference(msg)) => {
                assert!(msg.contains("mimo2 config"), "{msg}");
                assert!(msg.contains(needle), "{msg}");
            }
            Err(other) => panic!("expected config Inference error, got {other:?}"),
            Ok(_) => panic!("invalid hand-built config was accepted"),
        };
    let mut c = base.clone();
    c.kv_full = 0;
    check_err(c, "KV head counts");
    let mut c = base.clone();
    c.kv_swa = 0;
    check_err(c, "KV head counts");
    let mut c = base.clone();
    c.kv_swa = 3; // 8 % 3 != 0
    check_err(c, "divisible");
    let mut c = base.clone();
    c.kv_full = 16; // > n_head, not dividing 8
    check_err(c, "divisible");
    let mut c = base.clone();
    c.rope_dim = 64; // > head_dim 32
    check_err(c, "rotary dimension");
    let mut c = base.clone();
    c.rope_dim = 7; // odd
    check_err(c, "rotary dimension");
    let mut c = base.clone();
    c.swa_span = 4; // != swa_prev + 1
    check_err(c, "sliding-window span");
    let mut c = base.clone();
    c.n_head = 0;
    check_err(c, "dimensions");
    let mut c = base.clone();
    c.n_expert_used = 5; // > n_expert 4
    check_err(c, "expert");
    let mut c = base.clone();
    c.n_expert = 0;
    c.n_expert_used = 1;
    check_err(c, "expert");
    let mut c = base.clone();
    c.n_ff_expert = 0;
    check_err(c, "feed-forward");
    let mut c = base.clone();
    c.rms_eps = f32::NAN;
    check_err(c, "RMS epsilon");
    let mut c = base;
    c.value_scale = f32::INFINITY;
    check_err(c, "value scale");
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
        Value::String(lf_fixture(CHAT_TEMPLATE)),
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

    // `.gitattributes` pins `*.jinja` to LF; normalize defensively so a CRLF
    // checkout still matches the LF goldens.
    let template = lf_fixture(CHAT_TEMPLATE);
    assert!(!template.contains('\r'));
    let goldens: Json = serde_json::from_str(CHAT_GOLDENS).expect("chat goldens");
    for name in ["france", "france_nothink", "system_tools", "assistant_hist"] {
        let (messages, opts) = chat_scenario(name);
        let rendered = render_chat_template(Some(&template), &tokenizer, &messages, &opts)
            .unwrap_or_else(|e| panic!("render {name}: {e}"));
        let want_text = goldens[name]["text"].as_str().expect("golden text");
        // The template writes arguments that arrive as JSON text without a change.
        // They are parsed before, so that the model reads the format it writes.
        let parsed = want_text.replace(r#"{"a": 1}"#, "<parameter=a>1</parameter>");
        assert_eq!(parsed != want_text, name == "assistant_hist");
        assert_eq!(rendered, parsed, "rendered text mismatch for {name}");
        let want_ids: Vec<u32> = goldens[name]["ids"]
            .as_array()
            .expect("golden ids")
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ids = tokenizer.encode(want_text);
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
    let template = lf_fixture(CHAT_TEMPLATE);
    assert!(!template.contains('\r'));
    // enable_thinking is undefined in this render (no kwarg) and must not
    // trigger an error in the template's `enable_thinking is false` test.
    let msg = ChatMessage::new("user", "plain");
    let rendered =
        render_chat_template(Some(&template), &tokenizer, &[msg], &ChatOptions::default()).unwrap();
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
        .render_str(&template, minijinja::value::Serde(&ctx))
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
// Real-checkpoint tests
// ---------------------------------------------------------------------------

/// Expected `mimo2.*` metadata key set in the reference checkpoint header.
const EXPECTED_MIMO2_KEYS: [&str; 22] = [
    "mimo2.attention.head_count",
    "mimo2.attention.head_count_kv",
    "mimo2.attention.key_length",
    "mimo2.attention.layer_norm_rms_epsilon",
    "mimo2.attention.sliding_window",
    "mimo2.attention.sliding_window_pattern",
    "mimo2.attention.value_length",
    "mimo2.attention.value_scale",
    "mimo2.block_count",
    "mimo2.context_length",
    "mimo2.embedding_length",
    "mimo2.expert_count",
    "mimo2.expert_feed_forward_length",
    "mimo2.expert_gating_func",
    "mimo2.expert_group_count",
    "mimo2.expert_group_used_count",
    "mimo2.expert_used_count",
    "mimo2.feed_forward_length",
    "mimo2.nextn_predict_layers",
    "mimo2.rope.dimension_count",
    "mimo2.rope.freq_base",
    "mimo2.rope.freq_base_swa",
];

fn mimo2_base_options() -> EngineOptions {
    EngineOptions {
        device: Device::Cpu,
        context_size: Some(64),
        max_slots: 1,
        prompt_cache: false,
        ..EngineOptions::default()
    }
}

fn check_mimo2_rejected_cases(validate: impl Fn(&EngineOptions) -> Result<(), EngineError>) {
    let base = mimo2_base_options();
    let reject = |opts: EngineOptions, needle: &str, label: &str| match validate(&opts) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.starts_with("mimo2:"), "{label}: {msg}");
            assert!(
                msg.contains(needle),
                "{label}: expected {needle:?} in {msg}"
            );
        }
        other => panic!("{label}: expected UnsupportedFeature, got {other:?}"),
    };
    // CPU-path GPU/cache options are still rejected when the CPU backend is
    // selected explicitly.
    let mut o = base.clone();
    o.gpu_layers = GpuLayers::Fixed(4);
    reject(o, "hybrid/GPU layer offload", "fixed gpu layers");
    let mut o = base.clone();
    o.gpu_layers = GpuLayers::Fixed(49);
    reject(o, "exceeds mimo2 text layers", "fixed gpu layers above 48");
    let mut o = base.clone();
    o.gpu_layers = GpuLayers::Auto;
    reject(o, "GPU layer planning", "auto gpu layers");
    let mut o = base.clone();
    o.moe_expert_cache_mib = Some(1024);
    reject(o, "MoE expert cache", "moe cache budget");
    let mut o = base.clone();
    o.moe_expert_format = MoeExpertFormat::Raw;
    reject(o, "MoE expert cache", "moe expert format");
    let mut o = base.clone();
    o.moe_fast_path = MoeFastPath::Off;
    reject(o, "MoE expert cache", "moe fast path");
    let mut o = base.clone();
    o.vram_budget_mib = Some(1024);
    reject(o, "GPU memory/weight", "vram budget");
    let mut o = base.clone();
    o.gpu_weights = GpuWeightFormat::F32;
    reject(o, "GPU memory/weight", "gpu weights");
    // GPU path rejects packed expert formats and non-default weight formats.
    let mut o = base.clone();
    o.device = Device::Gpu;
    o.moe_expert_format = MoeExpertFormat::Q8_0;
    reject(o, "MoE expert cache", "gpu moe packed format");
    let mut o = base.clone();
    o.device = Device::Gpu;
    o.gpu_weights = GpuWeightFormat::F32;
    reject(o, "GPU memory/weight", "gpu weights gpu path");
    // Speculative decoding/draft options are accepted for the adapter now;
    // other deferred features fail on both CPU and GPU paths.
    for device in [Device::Cpu, Device::Gpu] {
        let mut o = base.clone();
        o.device = device;
        o.speculative = loki_engine::SpeculativeMode::Prompt;
        assert!(
            loki_engine::generate::validate_mimo2_options(&o).is_ok(),
            "speculative prompt must be accepted"
        );
        let mut o = base.clone();
        o.device = device;
        o.speculative = loki_engine::SpeculativeMode::Draft;
        o.draft_model = Some(PathBuf::from("draft.gguf"));
        assert!(
            loki_engine::generate::validate_mimo2_options(&o).is_ok(),
            "speculative draft options must be accepted"
        );
        let mut o = base.clone();
        o.device = device;
        o.prompt_cache_dir = Some(PathBuf::from("unused-cache-dir"));
        reject(o, "prompt-cache snapshots", "prompt cache dir");
        let mut o = base.clone();
        o.device = device;
        o.kv_page_dir = Some(PathBuf::from("unused-page-dir"));
        reject(o, "paged KV cache", "paged kv dir");
        let mut o = base.clone();
        o.device = device;
        o.kv_pool_mib = Some(64);
        reject(o, "paged KV cache", "kv pool mib");
        let mut o = base.clone();
        o.device = device;
        o.kv_page_kib = Some(16);
        reject(o, "paged KV cache", "kv page kib");
        let mut o = base.clone();
        o.device = device;
        o.kv_type = KvCacheType::Int8;
        reject(o, "f32 KV cache", "int8 kv");
        let mut o = base.clone();
        o.device = device;
        o.kv_type = KvCacheType::F32;
        reject(o, "f32 KV cache", "f32 request");
    }
}

fn check_mimo2_rejections(validate: impl Fn(&EngineOptions) -> Result<(), EngineError>) {
    let base = mimo2_base_options();
    validate(&base).expect("base CPU options accepted for mimo2");
    let mut auto = base.clone();
    auto.device = Device::Auto;
    validate(&auto).expect("Device::Auto accepted for mimo2");
    let mut fixed0 = base.clone();
    fixed0.gpu_layers = GpuLayers::Fixed(0);
    validate(&fixed0).expect("Fixed(0) accepted for mimo2");
    // Accepted GPU/hybrid option combinations.
    let mut gpu_all = base.clone();
    gpu_all.device = Device::Gpu;
    gpu_all.gpu_layers = GpuLayers::All;
    validate(&gpu_all).expect("Device::Gpu All accepted for mimo2");
    let mut gpu_auto = base.clone();
    gpu_auto.device = Device::Auto;
    gpu_auto.gpu_layers = GpuLayers::Auto;
    gpu_auto.vram_budget_mib = Some(8192);
    gpu_auto.moe_expert_cache_mib = Some(1024);
    gpu_auto.moe_expert_format = MoeExpertFormat::Raw;
    gpu_auto.moe_fast_path = MoeFastPath::Off;
    validate(&gpu_auto).expect("Auto GPU planning/cache options accepted for mimo2");
    let mut gpu_hybrid = base.clone();
    gpu_hybrid.device = Device::Gpu;
    gpu_hybrid.gpu_layers = GpuLayers::Fixed(4);
    validate(&gpu_hybrid).expect("hybrid Fixed(4) accepted for mimo2");
    let mut gpu0 = base;
    gpu0.device = Device::Gpu;
    gpu0.gpu_layers = GpuLayers::Fixed(0);
    validate(&gpu0).expect("Device::Gpu Fixed(0) accepted for mimo2");
    check_mimo2_rejected_cases(validate);
}

/// Resolve `LOKI_MIMO2_MODEL` for header-only tests: the path may be the final
/// file or an in-progress `.incomplete` file whose header/tensor directory is
/// complete. Skips only when the variable is unset, unreadable, or the header
/// cannot be parsed.
fn header_model_for_test(test: &str) -> Option<(PathBuf, GgufFile)> {
    let Some(value) = std::env::var_os("LOKI_MIMO2_MODEL") else {
        eprintln!("skipping {test}: LOKI_MIMO2_MODEL is not set");
        return None;
    };
    let path = PathBuf::from(value);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => {}
        Ok(meta) if meta.is_file() => {
            eprintln!("skipping {test}: {} is empty", path.display());
            return None;
        }
        _ => {
            eprintln!("skipping {test}: LOKI_MIMO2_MODEL is not a file");
            return None;
        }
    }
    match GgufFile::open_header_only(&path) {
        Ok(header) => Some((path, header)),
        Err(error) => {
            eprintln!(
                "skipping {test}: header unavailable/unparsable from {}: {error}",
                path.display()
            );
            None
        }
    }
}

#[test]
fn mimo2_real_header_metadata_inventory_tokenizer_and_options() {
    let Some((path, header)) =
        header_model_for_test("mimo2_real_header_metadata_inventory_tokenizer_and_options")
    else {
        return;
    };
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert_eq!(header.file_len(), file_len);
    let metadata = header.metadata();

    // Exact 22-key architecture namespace, no vision/audio keys in this header.
    let mut mimo2_keys: Vec<&str> = metadata
        .keys()
        .filter(|k| k.starts_with("mimo2."))
        .map(String::as_str)
        .collect();
    mimo2_keys.sort_unstable();
    let mut expected_keys = EXPECTED_MIMO2_KEYS.to_vec();
    expected_keys.sort_unstable();
    assert_eq!(mimo2_keys, expected_keys);
    assert_eq!(
        metadata
            .keys()
            .filter(|k| k.starts_with("mimo2.vision"))
            .count(),
        0
    );

    // Raw general metadata values.
    assert_eq!(header.architecture(), Some("mimo2"));
    assert_eq!(header.get_str("general.type"), Some("model"));
    assert_eq!(header.get_str("general.name"), Some("MiMo V2.6 Flash MOPD"));
    assert_eq!(header.get_u32("general.file_type"), Some(12));
    assert_eq!(header.get_u32("general.quantization_version"), Some(2));

    // Raw architecture values (GGUF is authoritative over older reference configs).
    assert_eq!(header.get_u32("mimo2.block_count"), Some(51));
    assert_eq!(header.get_u32("mimo2.nextn_predict_layers"), Some(3));
    assert_eq!(header.get_u32("mimo2.context_length"), Some(1_048_576));
    assert_eq!(header.get_u32("mimo2.embedding_length"), Some(4096));
    assert_eq!(header.get_u32("mimo2.feed_forward_length"), Some(16_384));
    assert_eq!(header.get_u32("mimo2.attention.head_count"), Some(64));
    assert_eq!(header.get_u32("mimo2.attention.key_length"), Some(192));
    assert_eq!(header.get_u32("mimo2.attention.value_length"), Some(128));
    assert_eq!(header.get_u32("mimo2.rope.dimension_count"), Some(64));
    assert_eq!(header.get_u32("mimo2.attention.sliding_window"), Some(128));
    assert_eq!(header.get_u32("mimo2.expert_count"), Some(256));
    assert_eq!(header.get_u32("mimo2.expert_used_count"), Some(8));
    assert_eq!(header.get_u32("mimo2.expert_group_count"), Some(1));
    assert_eq!(header.get_u32("mimo2.expert_group_used_count"), Some(1));
    assert_eq!(header.get_u32("mimo2.expert_gating_func"), Some(2));
    assert_eq!(
        header.get_u32("mimo2.expert_feed_forward_length"),
        Some(2048)
    );
    let eps = header
        .get("mimo2.attention.layer_norm_rms_epsilon")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!((eps - 1e-6).abs() < 1e-12, "eps = {eps}");
    assert!(
        (eps - 1e-5).abs() > 1e-6,
        "GGUF stores 1e-6; the older 1e-5 reference-config value must not be accepted"
    );
    let theta = header
        .get("mimo2.rope.freq_base")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!((theta - 1.0e7).abs() < 1.0, "theta = {theta}");
    assert!(
        (theta - 5.0e6).abs() > 1.0,
        "GGUF stores 1e7, not the older 5e6 reference-config default"
    );
    let theta_swa = header
        .get("mimo2.rope.freq_base_swa")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!((theta_swa - 1.0e4).abs() < 1.0, "theta_swa = {theta_swa}");
    let value_scale = header
        .get("mimo2.attention.value_scale")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(
        (value_scale - 0.707).abs() < 1e-4,
        "value_scale = {value_scale}"
    );
    let full_layers = [0usize, 5, 11, 17, 23, 29, 35, 41, 47];
    let pattern: Vec<u64> = header
        .get("mimo2.attention.sliding_window_pattern")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(pattern.len(), 51);
    assert_eq!(
        pattern,
        (0..51)
            .map(|i| u64::from(!full_layers.contains(&i)))
            .collect::<Vec<_>>()
    );
    let kv_heads: Vec<u64> = header
        .get("mimo2.attention.head_count_kv")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(kv_heads.len(), 51);
    assert_eq!(
        kv_heads,
        (0..51)
            .map(|i| if full_layers.contains(&i) { 4 } else { 8 })
            .collect::<Vec<_>>()
    );

    // Raw tokenizer metadata values.
    assert_eq!(header.get_str("tokenizer.ggml.model"), Some("gpt2"));
    assert_eq!(header.get_str("tokenizer.ggml.pre"), Some("qwen2"));
    assert_eq!(
        header
            .get("tokenizer.ggml.tokens")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        152_576
    );
    assert_eq!(
        header
            .get("tokenizer.ggml.token_type")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        152_576
    );
    assert_eq!(
        header
            .get("tokenizer.ggml.merges")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        151_387
    );
    assert_eq!(header.get_u32("tokenizer.ggml.eos_token_id"), Some(151_645));
    assert_eq!(
        header.get_u32("tokenizer.ggml.padding_token_id"),
        Some(151_643)
    );
    assert_eq!(header.get_bool("tokenizer.ggml.add_bos_token"), Some(false));
    assert_eq!(header.get_bool("tokenizer.ggml.add_eos_token"), Some(false));
    let template = header
        .get_str("tokenizer.chat_template")
        .expect("chat template");
    assert_eq!(template.len(), 3867);

    // Strict config validation accepts the real header and derives the schedule.
    let cfg = Mimo2Config::from_gguf(&header).expect("strict mimo2 metadata validation");
    let summary = cfg.summary();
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
    assert_eq!(cfg.swa_span, 129);
    assert_eq!(cfg.layer_kinds.len(), 51);

    // Header-only tensor-directory validation (no payload byte-range check).
    assert_eq!(header.tensors().len(), 508);
    let mut type_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for info in header.tensors() {
        *type_counts.entry(info.ty.name()).or_insert(0) += 1;
    }
    assert_eq!(type_counts.get("q8_0"), Some(&119));
    assert_eq!(type_counts.get("f32"), Some(&248));
    assert_eq!(type_counts.get("q3_K"), Some(&94));
    assert_eq!(type_counts.get("q4_K"), Some(&45));
    assert_eq!(type_counts.get("q5_K"), Some(&2));
    let check_tensor = |name: &str, dims: &[u64], ty: GgmlType| {
        let info = header
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        assert_eq!(info.dims, dims, "{name} dims");
        assert_eq!(info.ty, ty, "{name} type");
    };
    check_tensor("token_embd.weight", &[4096, 152_576], GgmlType::Q8_0);
    check_tensor("output.weight", &[4096, 152_576], GgmlType::Q8_0);
    check_tensor("output_norm.weight", &[4096], GgmlType::F32);
    check_tensor("blk.0.attn_qkv.weight", &[4096, 13_568], GgmlType::Q8_0);
    check_tensor("blk.1.attn_qkv.weight", &[4096, 14_848], GgmlType::Q8_0);
    check_tensor("blk.1.attn_sinks.weight", &[64], GgmlType::F32);
    check_tensor(
        "blk.1.ffn_gate_exps.weight",
        &[4096, 2048, 256],
        GgmlType::Q3_K,
    );
    check_tensor(
        "blk.1.ffn_down_exps.weight",
        &[2048, 4096, 256],
        GgmlType::Q5_K,
    );
    check_tensor(
        "blk.3.ffn_down_exps.weight",
        &[2048, 4096, 256],
        GgmlType::Q4_K,
    );
    check_tensor("blk.48.attn_qkv.weight", &[4096, 14_848], GgmlType::Q8_0);
    check_tensor("blk.48.layer_output_norm.weight", &[4096], GgmlType::F32);
    check_tensor("blk.48.nextn.eh_proj.weight", &[8192, 4096], GgmlType::Q8_0);
    cfg.validate_tensor_directory(&header)
        .expect("real tensor directory matches mimo2 inventory");
    if file_len == REAL_MODEL_BYTES {
        cfg.validate_tensors(&header)
            .expect("complete file payload byte ranges valid");
    } else {
        assert!(
            cfg.validate_tensors(&header).is_err(),
            "partial file must fail full payload byte-range validation"
        );
    }

    // Real tokenizer and chat-template goldens are available from the header alone.
    let tokenizer = loki_tokenizer::Tokenizer::from_gguf(&header).expect("real tokenizer");
    assert_eq!(tokenizer.vocab_size(), 152_576);
    assert_eq!(tokenizer.pre_type(), "qwen2");
    assert_eq!(tokenizer.eos_token_id(), Some(151_645));
    assert_eq!(tokenizer.pad_token_id(), Some(151_643));
    let goldens: Json = serde_json::from_str(CHAT_GOLDENS).expect("chat goldens");
    for name in ["france", "france_nothink", "system_tools", "assistant_hist"] {
        let (messages, opts) = chat_scenario(name);
        let rendered = render_chat_template(Some(template), &tokenizer, &messages, &opts)
            .unwrap_or_else(|e| panic!("render {name}: {e}"));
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
        assert_eq!(
            tokenizer.encode(&rendered),
            want_ids,
            "token ids mismatch for {name}"
        );
    }

    // Deferred option rejection + Device::Auto acceptance are validated without
    // needing tensor payloads (complete-file Engine::load also asserts Auto).
    check_mimo2_rejections(|opts| loki_engine::generate::validate_mimo2_options(opts));
    println!(
        "mimo2 real header evidence: {} bytes present, 508 tensors, 22 mimo2 keys, tokenizer goldens ok",
        file_len
    );

    // Complete-file sanity: full validation includes payload byte ranges.
    let _ = path;
}

#[test]
fn mimo2_engine_load_rejects_deferred_options_before_metadata_validation() {
    // Minimal complete GGUF with enough tokenizer metadata for the loader to
    // reach the mimo2 branch but without any `mimo2.*` architecture keys.
    let mut b = GgufBuilder::new();
    b.add_metadata("general.architecture", Value::String("mimo2".into()));
    b.add_metadata("general.type", Value::String("model".into()));
    b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
    b.add_metadata("tokenizer.ggml.pre", Value::String("qwen2".into()));
    b.add_metadata(
        "tokenizer.ggml.tokens",
        Value::Array {
            ty: 8,
            values: vec![
                Value::String("a".into()),
                Value::String("<|im_end|>".into()),
            ],
        },
    );
    b.add_metadata("tokenizer.ggml.eos_token_id", Value::U32(1));
    let bytes = b.build().unwrap();
    let path = std::env::temp_dir().join(format!("loki-mimo2-options-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    check_mimo2_rejected_cases(|opts| Engine::load(&path, opts.clone()).map(|_| ()));
    let mut valid = mimo2_base_options();
    valid.device = Device::Auto;
    match Engine::load(&path, valid) {
        Err(EngineError::MissingMetadata(key)) => {
            assert!(key.starts_with("mimo2."), "unexpected missing key {key}");
        }
        Err(other) => panic!("expected strict mimo2 metadata rejection, got {other:?}"),
        Ok(_) => panic!("model without mimo2 architecture metadata unexpectedly loaded"),
    }
    let _ = std::fs::remove_file(&path);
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

#[cfg(feature = "gpu")]
#[test]
fn mimo2_real_gpu_greedy_reports_speed() {
    let Some(path) = skip_without_real_model("mimo2_real_gpu_greedy_reports_speed") else {
        return;
    };
    let options = EngineOptions {
        device: Device::Gpu,
        context_size: Some(128),
        max_slots: 1,
        prompt_cache: false,
        ..EngineOptions::default()
    };
    let engine = match Engine::load(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("no suitable GPU adapter")
                || msg.contains("request_device failed")
                || msg.contains("GPU support is not compiled")
            {
                eprintln!("skipping mimo2_real_gpu_greedy_reports_speed: {msg}");
                return;
            }
            panic!("real mimo2 GPU load failed: {msg}");
        }
    };
    let info = engine.info();
    let gpu = info
        .mimo2_gpu
        .as_ref()
        .expect("real GPU engine must report mimo2_gpu layout");
    assert_eq!(gpu.backend, "gpu");
    assert_eq!(gpu.gpu_layers, 48);
    assert_eq!(gpu.cpu_layers, 0);
    assert!(
        gpu.expert_cache_slots >= 376,
        "cache should hold one token's experts: {gpu:?}"
    );
    assert!(gpu.expert_format.contains("Q3_K"));
    assert!(info.backend.starts_with("gpu (mimo2"), "{}", info.backend);
    assert_eq!(info.kv_type, "f32");
    assert_eq!(
        engine.kv_cache_bytes_at(128, KvCacheType::F16).unwrap(),
        info.kv_cache_bytes,
        "info.kv_cache_bytes must match kv_cache_bytes_at for the full GPU runner"
    );
    let backend_label = info.backend.clone();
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
    let ids_hybrid = ids.clone();
    let prompt_hybrid = prompt.clone();
    let mut params = SamplingParams::greedy(4);
    params.ignore_eos = true;
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        prompt_tokens: Some(ids),
        parse_reasoning: false,
        ..GenerateRequest::new("", params)
    };
    let started = std::time::Instant::now();
    let out = engine.generate_text(&req).expect("GPU greedy decode");
    let text = engine.detokenize(&out.tokens, true).unwrap();
    let elapsed = started.elapsed();
    println!(
        "mimo2 real GPU tokens={:?} text={text:?} elapsed={elapsed:?} prompt_tokens={} prompt_ms={:.1} decode_tokens={} decode_ms={:.1} tok/s={:.3} backend={backend_label}",
        out.tokens,
        out.stats.prompt_tokens,
        out.stats.prompt_ms,
        out.stats.completion_tokens,
        out.stats.decode_ms,
        out.stats.tokens_per_second,
    );
    assert!(!out.tokens.is_empty());
    assert!(out.tokens.iter().all(|&t| (t as usize) < 152_576));
    assert!(
        text.to_lowercase().contains("paris"),
        "expected Paris from GPU decode, got {text:?} tokens {:?}",
        out.tokens
    );
    drop(engine);

    // Real hybrid smoke: 47 GPU prefix layers + 1 CPU tail layer + CPU head.
    let hybrid_opts = EngineOptions {
        device: Device::Gpu,
        context_size: Some(128),
        max_slots: 1,
        prompt_cache: false,
        gpu_layers: GpuLayers::Fixed(47),
        ..EngineOptions::default()
    };
    let hybrid = Engine::load(&path, hybrid_opts).expect("real hybrid mimo2 load");
    let hinfo = hybrid.info();
    let hgpu = hinfo
        .mimo2_gpu
        .as_ref()
        .expect("hybrid engine must report mimo2_gpu layout");
    assert_eq!(hgpu.backend, "hybrid");
    assert_eq!(hgpu.gpu_layers, 47);
    assert_eq!(hgpu.cpu_layers, 1);
    assert!(hgpu.kv_bytes_cpu > 0);
    assert_eq!(hgpu.kv_bytes_gpu + hgpu.kv_bytes_cpu, hinfo.kv_cache_bytes);
    assert!(
        hinfo.backend.starts_with("hybrid (mimo2"),
        "{}",
        hinfo.backend
    );
    assert_eq!(
        hybrid.kv_cache_bytes_at(128, KvCacheType::F16).unwrap(),
        hinfo.kv_cache_bytes,
        "info.kv_cache_bytes must match kv_cache_bytes_at for the hybrid runner"
    );
    let hreq = GenerateRequest {
        beginnings: Vec::new(),
        prompt: prompt_hybrid,
        prompt_tokens: Some(ids_hybrid),
        parse_reasoning: false,
        ..GenerateRequest::new("", SamplingParams::greedy(1))
    };
    let hstarted = std::time::Instant::now();
    let hout = hybrid.generate_text(&hreq).expect("hybrid greedy decode");
    let htext = hybrid.detokenize(&hout.tokens, true).unwrap();
    println!(
        "mimo2 real hybrid(47+1) tokens={:?} text={htext:?} elapsed={:?} prompt_ms={:.1} backend={}",
        hout.tokens,
        hstarted.elapsed(),
        hout.stats.prompt_ms,
        hinfo.backend
    );
    assert!(!hout.tokens.is_empty());
    assert!(
        htext.to_lowercase().contains("paris"),
        "expected Paris from hybrid decode, got {htext:?} tokens {:?}",
        hout.tokens
    );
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
    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        prompt_tokens: Some(ids),
        parse_reasoning: false,
        logprobs: Some(loki_engine::LogprobsConfig { top: 4 }),
        ..GenerateRequest::new("", SamplingParams::greedy(8))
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
    if let Some(first) = out.token_logprobs.first() {
        let top: Vec<(u32, f32)> = first.top.iter().map(|t| (t.token_id, t.logprob)).collect();
        println!("mimo2 France first-token top-k: {top:?}");
        assert_eq!(first.token_id, out.tokens[0]);
        assert!(!first.top.is_empty());
    }
    assert!(!out.tokens.is_empty());
    assert!(out.tokens.len() <= 8);
    assert!(out.tokens.iter().all(|&t| (t as usize) < 152_576));
    assert!(matches!(
        out.finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));
    // Reference expectation for the thinking-off France prompt: the answer is
    // "Paris" (tokenized as token 59604 or 12095 " Paris"). Wrong QKV/RoPE/
    // attention/softmax behavior would not reproduce this.
    assert!(
        text.to_lowercase().contains("paris"),
        "expected a Paris answer, got {text:?} tokens {:?}",
        out.tokens
    );
}

#[test]
fn mimo2_rejects_gpu_and_deferred_options() {
    let Some(path) = skip_without_real_model("mimo2_rejects_gpu_and_deferred_options") else {
        return;
    };
    check_mimo2_rejected_cases(|opts| Engine::load(&path, opts.clone()).map(|_| ()));

    // Explicit CPU remains the unchanged CPU backend.
    let mut cpu = mimo2_base_options();
    cpu.device = Device::Cpu;
    let cpu_engine = Engine::load(&path, cpu).expect("cpu mimo2 load");
    assert_eq!(cpu_engine.info().backend, "cpu (mimo2)");
    assert!(cpu_engine.info().mimo2_gpu.is_none());

    // Auto selects the GPU/hybrid backend when available, else falls back to
    // the CPU backend; either way KV metadata stays honest (f32).
    let mut o = mimo2_base_options();
    o.device = Device::Auto;
    let engine = Engine::load(&path, o).expect("auto mimo2 load");
    let info = engine.info();
    if let Some(gpu) = info.mimo2_gpu.as_ref() {
        assert!(
            info.backend.starts_with("gpu (mimo2") || info.backend.starts_with("hybrid (mimo2"),
            "unexpected gpu backend label: {}",
            info.backend
        );
        assert_eq!(gpu.gpu_layers + gpu.cpu_layers, 48);
        assert_eq!(
            gpu.kv_bytes_cpu, 0,
            "default Auto fits all 48 layers on GPU"
        );
        assert!(gpu.expert_cache_slots > 0);
        assert!(gpu.expert_format.contains("Q3_K"));
    } else {
        assert_eq!(info.backend, "cpu (mimo2)");
    }
    assert_eq!(info.kv_type, "f32");
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16).unwrap(),
        info.kv_cache_bytes
    );
}

#[test]
fn mimo2_verify_batch_matches_sequential_and_rewinds() {
    let g = parse_tiny_golden();
    let gguf = Arc::new(tiny_gguf(&g));
    let n_vocab = g.cfg.n_vocab;
    let prompt = &g.tokens[..3];
    let drafts = &g.tokens[3..6];

    let mut seq = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 16).unwrap();
    seq.prefill_batch(prompt, 0, false).unwrap();
    let mut rows = Vec::new();
    for (i, &d) in drafts.iter().enumerate() {
        rows.extend_from_slice(seq.forward_token(d, prompt.len() + i).unwrap());
    }
    assert_eq!(seq.position(), prompt.len() + drafts.len());

    let mut batched = Mimo2Runner::new(Arc::clone(&gguf), g.cfg.clone(), 16).unwrap();
    batched.prefill_batch(prompt, 0, false).unwrap();
    let got = batched.verify_batch(drafts, prompt.len()).unwrap();
    assert_eq!(got.len(), drafts.len() * n_vocab);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(batched.position(), prompt.len() + drafts.len());

    // Rewind replays the retained token prefix (including ring history) and
    // the replayed suffix is bit-identical to the sequential forward rows.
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
    let mut small = Mimo2Runner::new(Arc::clone(&gguf), g.cfg, 2).unwrap();
    assert!(matches!(
        small.verify_batch(&[1, 2, 3], 0),
        Err(EngineError::ContextLengthExceeded { .. })
    ));
}

#[test]
fn image_rows_take_the_place_of_token_embeddings() {
    let cfg = quant_config(256);
    let gguf = Arc::new(quant_gguf(&quant_tensors(256)));
    let prompt = [3, 7, 11, 11, 17, 19, 23];
    let mut cpu = Mimo2Runner::new(Arc::clone(&gguf), cfg.clone(), 32).unwrap();
    assert_image_rows_act_like_token!(cpu, gguf, &prompt, 29);
    #[cfg(feature = "gpu")]
    {
        use loki_engine::mimo2::{Mimo2GpuOptions, Mimo2GpuRunner, Mimo2HybridRunner};
        // A chunk of one token at a time, of a part of the prompt, and of all of it.
        for chunk in [1, 3, 16] {
            let options = || Mimo2GpuOptions {
                prefill_chunk: Some(chunk),
                host_expert_cache_mib: Some(0),
                ..Mimo2GpuOptions::default()
            };
            let layers = cfg.text_layers;
            let gpu = Mimo2GpuRunner::new_with_options(
                Arc::clone(&gguf),
                cfg.clone(),
                32,
                layers,
                options(),
            );
            let Some(mut gpu) = skip_gpu_error(gpu, "image_rows") else {
                return;
            };
            assert_image_rows_act_like_token!(gpu, gguf, &prompt, 29);
            let mut hybrid = Mimo2HybridRunner::new_with_options(
                Arc::clone(&gguf),
                cfg.clone(),
                32,
                1,
                options(),
            )
            .unwrap();
            assert_image_rows_act_like_token!(hybrid, gguf, &prompt, 29);
        }
    }
}
