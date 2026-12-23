//! Env-gated real-checkpoint hybrid GPU/CPU-tail test for GLM-5.3-Flash.
//!
//! Kept in a separate integration-test binary so a full-GPU engine and a
//! hybrid engine are never created in the same process/device on a 16 GB card.
//! Set `LOKI_GLM5_MODEL` to a shard or split directory to run it.

#![cfg(feature = "gpu")]

use std::path::PathBuf;

use loki_engine::config::{Device, GpuLayers, KvCacheType};
use loki_engine::generate::{Engine, EngineOptions, GenerateRequest};
use loki_engine::sampler::SamplingParams;
use loki_engine::{EngineError, LogprobsConfig};

fn skip_without_model(test: &str) -> Option<PathBuf> {
    let Some(value) = std::env::var_os("LOKI_GLM5_MODEL") else {
        eprintln!("skipping {test}: LOKI_GLM5_MODEL is not set");
        return None;
    };
    let path = PathBuf::from(value);
    if path.is_file() || path.is_dir() {
        Some(path)
    } else {
        eprintln!("skipping {test}: LOKI_GLM5_MODEL is not a file or directory");
        None
    }
}

#[test]
fn glm5_real_gpu_hybrid_raw_hi_parity_and_speed() {
    let Some(path) = skip_without_model("glm5_real_gpu_hybrid_raw_hi_parity_and_speed") else {
        return;
    };
    if !loki_engine::glm5_next::gpu::gpu_available() {
        eprintln!("skipping glm5_real_gpu_hybrid_raw_hi_parity_and_speed: no non-CPU GPU adapter");
        return;
    }
    let load_started = std::time::Instant::now();
    let engine = Engine::load(
        &path,
        EngineOptions {
            context_size: Some(64),
            device: Device::Gpu,
            gpu_layers: GpuLayers::Fixed(40),
            prompt_cache: true,
            host_expert_cache_mib: Some(2048),
            ..EngineOptions::default()
        },
    )
    .expect("load real glm5-next hybrid GPU/CPU-tail engine");
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    let info = engine.info();
    assert!(
        info.backend.starts_with("hybrid (glm5-next"),
        "expected hybrid backend label, got {}",
        info.backend
    );
    let layout = info
        .glm5_next
        .as_ref()
        .and_then(|s| s.gpu.as_ref())
        .expect("hybrid ModelInfo.glm5_next.gpu layout");
    assert_eq!(layout.backend, "hybrid");
    assert_eq!(layout.gpu_layers, 40);
    assert_eq!(layout.cpu_layers, 5);
    assert!(
        info.offload.is_none(),
        "dedicated glm5-next hybrid backend must not publish a generic advisory offload plan"
    );
    assert_eq!(
        engine.kv_cache_bytes_at(64, KvCacheType::F16),
        Some(info.kv_cache_bytes)
    );
    assert_eq!(
        layout.state_vram_bytes_per_slot + layout.cpu_state_bytes_per_slot,
        info.kv_cache_bytes as u64
    );

    let mut req = GenerateRequest::new("Hi", SamplingParams::greedy(1));
    req.parse_reasoning = false;
    req.logprobs = Some(LogprobsConfig { top: 3 });
    let started = std::time::Instant::now();
    let raw = engine
        .generate_text(&req)
        .expect("hybrid GPU/CPU-tail raw Hi greedy");
    let wall = started.elapsed();
    assert_eq!(raw.stats.prompt_tokens, 1);
    assert_eq!(raw.tokens, vec![154_822], "hybrid raw Hi token");
    assert_eq!(raw.content, "[gMASK]");
    let entry = &raw.token_logprobs[0];
    assert_eq!(entry.token_id, 154_822);
    let top_ids: Vec<u32> = entry.top.iter().map(|t| t.token_id).collect();
    assert_eq!(top_ids, vec![154_822, 315, 304], "hybrid raw Hi top-3");
    assert!(
        entry.top[0].logprob > -0.01 && entry.top[0].logprob <= 0.0,
        "hybrid raw Hi top-1 logprob {}",
        entry.top[0].logprob
    );
    eprintln!(
        "glm5-next real hybrid (40 GPU + 5 CPU layers) load {:.1} ms: backend={} dense={:.2} GiB cache={} slots/{:.2} GiB; raw Hi prompt_ms={:.1} wall_ms={:.1} token={} top3={:?} logprob={:.6}",
        load_ms,
        info.backend,
        layout.dense_vram_bytes as f64 / 1_073_741_824.0,
        layout.expert_cache_slots,
        layout.expert_cache_bytes as f64 / 1_073_741_824.0,
        raw.stats.prompt_ms,
        wall.as_secs_f64() * 1000.0,
        raw.tokens[0],
        top_ids,
        entry.top[0].logprob,
    );
    // Snapshot rejection still uses the shared hybrid error path.
    let snap_path = std::env::temp_dir().join(format!(
        "loki_glm5_hybrid_snapshot_reject_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&snap_path);
    match engine.save_slot_to(0, &snap_path) {
        Err(EngineError::UnsupportedFeature(msg)) => {
            assert!(msg.contains("glm5-next slot snapshots"), "{msg}");
        }
        other => panic!("expected unsupported glm5-next slot snapshot, got {other:?}"),
    }
    assert!(!snap_path.exists());
}
