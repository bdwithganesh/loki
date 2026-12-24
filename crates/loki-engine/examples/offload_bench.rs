//! Synthetic MoE offload-tier benchmark (host RAM LRU vs NVMe expert pack).
//!
//! Builds a deterministic synthetic `qwen3moe` fixture (tiny/mid/large preset),
//! then measures greedy decode on:
//! * CPU baseline (mmap demand paging, no tier);
//! * CPU + host RAM LRU expert cache (`--moe-host-cache-mib`);
//! * CPU + `--low-memory` automatic RAM-aware host-cache default;
//! * CPU + disk expert pack (`--moe-expert-dir`, 3-slot prefetch ring), cold
//!   and warm (with a host cache);
//! * GPU baseline (full-GPU mmap experts) and GPU+disk MoE expert streaming
//!   (`--offload-mode gpu+disk --moe-expert-dir --prefetch-slots 3`), cold and
//!   warm (with a host cache) when a GPU adapter is available.
//!
//! All runs compare generated token ids against the baseline and abort if they
//! differ. Numbers are synthetic-fixture measurements and are not samples from
//! a real checkpoint.
//!
//! Usage:
//! `cargo run --release --features fixtures --example offload_bench -- [tiny|mid|large] [tokens] [host_mib]`

use std::path::PathBuf;
use std::time::Instant;

use loki_engine::{
    Device, Engine, EngineOptions, GenerateRequest, GpuLayers, OffloadMode, SamplingParams,
    SyntheticMoeSpec,
};

fn temp_root(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("loki-offload-bench-{}-{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_options() -> EngineOptions {
    EngineOptions {
        context_size: Some(128),
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        prompt_cache: false,
        ..EngineOptions::default()
    }
}

fn request(max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        beginnings: Vec::new(),
        prompt: String::new(),
        prompt_tokens: Some(
            b"The capital of France is"
                .iter()
                .map(|&b| b as u32)
                .collect(),
        ),
        params: SamplingParams {
            ignore_eos: true,
            ..SamplingParams::greedy(max_tokens)
        },
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    }
}

fn run(
    label: &str,
    model: &PathBuf,
    options: EngineOptions,
    max_tokens: usize,
) -> (String, Vec<u32>, f64, f64, serde_json::Value) {
    let t = Instant::now();
    let engine = Engine::load(model, options).expect("engine load");
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let out = engine
        .generate_text(&request(max_tokens))
        .expect("generate");
    let tps = if out.stats.decode_ms > 0.0 {
        out.stats.completion_tokens as f64 / (out.stats.decode_ms / 1000.0)
    } else {
        0.0
    };
    let stats = serde_json::json!({
        "mode": label,
        "load_ms": load_ms,
        "prompt_tokens": out.stats.prompt_tokens,
        "completion_tokens": out.stats.completion_tokens,
        "prefill_ms": out.stats.prompt_ms,
        "decode_ms": out.stats.decode_ms,
        "decode_tps": tps,
        "tier": engine.expert_tier_stats(),
        "dense_tier": engine.dense_tier_stats(),
        "plan_resolved_mode": engine.offload_plan().map(|p| p.resolved_mode.as_str()),
        "plan_executed": engine.offload_plan().map(|p| p.executed),
        "low_memory": engine.offload_plan().map(|p| {
            p.notes.iter().any(|n| n.to_ascii_lowercase().contains("low-memory"))
        }),
    });
    eprintln!(
        "{label}: decode {:.2} tok/s ({:.2} ms for {} tokens)",
        tps, out.stats.decode_ms, out.stats.completion_tokens
    );
    (label.to_string(), out.tokens, tps, load_ms, stats)
}

/// Run a mode that depends on an optional backend (GPU); returns `None` with
/// a skip line when the backend is unavailable.
fn run_optional(
    label: &str,
    model: &PathBuf,
    options: EngineOptions,
    max_tokens: usize,
) -> Option<(String, Vec<u32>, f64, f64, serde_json::Value)> {
    let probe = Engine::load(model, options.clone());
    match probe {
        Ok(engine) => {
            let t = Instant::now();
            let out = engine
                .generate_text(&request(max_tokens))
                .expect("generate");
            let tps = if out.stats.decode_ms > 0.0 {
                out.stats.completion_tokens as f64 / (out.stats.decode_ms / 1000.0)
            } else {
                0.0
            };
            let stats = serde_json::json!({
                "mode": label,
                "prompt_tokens": out.stats.prompt_tokens,
                "completion_tokens": out.stats.completion_tokens,
                "prefill_ms": out.stats.prompt_ms,
                "decode_ms": out.stats.decode_ms,
                "decode_tps": tps,
                "tier": engine.expert_tier_stats(),
                "dense_tier": engine.dense_tier_stats(),
                "plan_resolved_mode": engine.offload_plan().map(|p| p.resolved_mode.as_str()),
                "plan_executed": engine.offload_plan().map(|p| p.executed),
                "generation_wall_ms": t.elapsed().as_secs_f64() * 1000.0,
            });
            eprintln!(
                "{label}: decode {:.2} tok/s ({:.2} ms for {} tokens){}",
                tps, out.stats.decode_ms, out.stats.completion_tokens, ""
            );
            Some((label.to_string(), out.tokens, tps, 0.0, stats))
        }
        Err(e) => {
            eprintln!("skipping {label}: {e}");
            None
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let preset = args.get(1).map(|s| s.as_str()).unwrap_or("tiny");
    let tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let host_mib: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);

    let spec = SyntheticMoeSpec::from_preset(preset).expect("preset");
    let root = temp_root(preset);
    let model = root.join("synthetic-moe.gguf");
    loki_engine::write_synthetic_moe(&model, &spec).expect("write fixture");
    let pack_dir = root.join("expert-pack");
    let model_bytes = std::fs::metadata(&model).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "synthetic MoE preset {preset}: {} layers x {} experts top-{}, {} MiB GGUF",
        spec.n_layer,
        spec.n_expert,
        spec.n_expert_used,
        model_bytes / (1024 * 1024)
    );

    let (_, baseline_tokens, _, _, baseline_stats) =
        run("cpu_baseline", &model, make_options(), tokens);

    let mut host_opts = make_options();
    host_opts.offload_mode = OffloadMode::Cpu;
    host_opts.moe_host_cache_mib = Some(host_mib);
    let (_, host_tokens, _, _, host_stats) = run("cpu_host_ram", &model, host_opts, tokens);
    assert_eq!(host_tokens, baseline_tokens, "host RAM tier changed tokens");

    let mut disk_opts = make_options();
    disk_opts.offload_mode = OffloadMode::CpuDisk;
    disk_opts.moe_expert_dir = Some(pack_dir.clone());
    disk_opts.moe_host_cache_mib = Some(0);
    disk_opts.prefetch_slots = 3;
    let (_, disk_cold_tokens, _, _, disk_cold_stats) =
        run("cpu_disk_nocache", &model, disk_opts.clone(), tokens);
    assert_eq!(
        disk_cold_tokens, baseline_tokens,
        "disk tier changed tokens"
    );

    let mut disk_warm_opts = disk_opts;
    disk_warm_opts.moe_host_cache_mib = Some(host_mib);
    let engine = Engine::load(&model, disk_warm_opts).expect("warm disk engine load");
    let cold = engine
        .generate_text(&request(tokens))
        .expect("cold generate");
    let cold_tps = cold.stats.completion_tokens as f64 / (cold.stats.decode_ms / 1000.0);
    let warm = engine
        .generate_text(&request(tokens))
        .expect("warm generate");
    let warm_tps = warm.stats.completion_tokens as f64 / (warm.stats.decode_ms / 1000.0);
    assert_eq!(
        cold.tokens, baseline_tokens,
        "disk cold tier changed tokens"
    );
    assert_eq!(
        warm.tokens, baseline_tokens,
        "disk warm tier changed tokens"
    );
    let tier = engine.expert_tier_stats();
    eprintln!(
        "cpu_disk_hostcache: cold {:.2} tok/s, warm {:.2} tok/s",
        cold_tps, warm_tps
    );

    // --low-memory automatic RAM-aware host-cache default.
    let mut low_opts = make_options();
    low_opts.offload_mode = OffloadMode::Cpu;
    low_opts.low_memory = true;
    let (_, low_tokens, _, _, low_stats) = run("cpu_low_memory_auto", &model, low_opts, tokens);
    assert_eq!(
        low_tokens, baseline_tokens,
        "low-memory host tier changed tokens"
    );

    // GPU baseline and GPU+disk MoE expert streaming (optional backend).
    let mut gpu_opts = make_options();
    gpu_opts.device = Device::Gpu;
    gpu_opts.gpu_layers = GpuLayers::All;
    gpu_opts.vram_budget_mib = Some(4096);
    let gpu_baseline = run_optional("gpu_baseline", &model, gpu_opts.clone(), tokens);
    let mut gpu_disk_report = serde_json::Value::Null;
    if let Some((_, gpu_tokens, _, _, _)) = &gpu_baseline {
        assert_eq!(gpu_tokens, &baseline_tokens, "GPU baseline changed tokens");
        let gpu_pack_dir = root.join("gpu-expert-pack");
        let mut gpu_disk_opts = gpu_opts.clone();
        gpu_disk_opts.offload_mode = OffloadMode::GpuDisk;
        gpu_disk_opts.moe_expert_dir = Some(gpu_pack_dir.clone());
        gpu_disk_opts.moe_host_cache_mib = Some(0);
        gpu_disk_opts.prefetch_slots = 3;
        let gpu_disk_cold = run_optional("gpu_disk_nocache", &model, gpu_disk_opts.clone(), tokens);
        if let Some((_, disk_tokens, disk_tps, _, disk_stats)) = &gpu_disk_cold {
            assert_eq!(disk_tokens, &baseline_tokens, "GPU+disk changed tokens");
            let mut gpu_warm_opts = gpu_disk_opts;
            gpu_warm_opts.moe_host_cache_mib = Some(host_mib);
            gpu_warm_opts.prefetch_slots = 2;
            let gpu_warm = match Engine::load(&model, gpu_warm_opts) {
                Ok(engine) => engine,
                Err(e) => {
                    eprintln!("skipping gpu_disk_hostcache: {e}");
                    let report = serde_json::json!({
                        "synthetic": true,
                        "preset": preset,
                        "model_mib": model_bytes / (1024 * 1024),
                        "host_cache_mib": host_mib,
                        "prefetch_slots": 3,
                        "baseline": baseline_stats,
                        "host_ram": host_stats,
                        "low_memory_auto": low_stats,
                        "disk_nocache": disk_cold_stats,
                        "disk_hostcache": {
                            "cold_decode_tps": cold_tps,
                            "cold_decode_ms": cold.stats.decode_ms,
                            "warm_decode_tps": warm_tps,
                            "warm_decode_ms": warm.stats.decode_ms,
                            "tier": tier,
                        },
                        "gpu_baseline": gpu_baseline,
                        "gpu_disk": {
                            "nocache": disk_stats,
                            "note": "host-cache reload failed",
                            "decode_tps": disk_tps,
                        },
                        "gpu_tested": true,
                        "tokens_match_baseline": true,
                    });
                    println!("{}", serde_json::to_string_pretty(&report).unwrap());
                    let _ = std::fs::remove_dir_all(&root);
                    return;
                }
            };
            let gpu_cold_disk = gpu_warm
                .generate_text(&request(tokens))
                .expect("gpu disk cold");
            let gpu_warm_out = gpu_warm.generate_text(&request(tokens)).expect("gpu warm");
            assert_eq!(
                gpu_cold_disk.tokens, baseline_tokens,
                "GPU+disk host-cache tier changed tokens"
            );
            assert_eq!(
                gpu_warm_out.tokens, baseline_tokens,
                "GPU+disk warm tier changed tokens"
            );
            let gpu_cold_tps = if gpu_cold_disk.stats.decode_ms > 0.0 {
                gpu_cold_disk.stats.completion_tokens as f64
                    / (gpu_cold_disk.stats.decode_ms / 1000.0)
            } else {
                0.0
            };
            let gpu_warm_tps = if gpu_warm_out.stats.decode_ms > 0.0 {
                gpu_warm_out.stats.completion_tokens as f64
                    / (gpu_warm_out.stats.decode_ms / 1000.0)
            } else {
                0.0
            };
            eprintln!(
                "gpu_disk_hostcache: request1 {:.2} tok/s, request2 {:.2} tok/s",
                gpu_cold_tps, gpu_warm_tps
            );
            gpu_disk_report = serde_json::json!({
                "nocache": disk_stats,
                "hostcache": {
                    "request1_decode_tps": gpu_cold_tps,
                    "request1_decode_ms": gpu_cold_disk.stats.decode_ms,
                    "request2_decode_tps": gpu_warm_tps,
                    "request2_decode_ms": gpu_warm_out.stats.decode_ms,
                    "tier": gpu_warm.expert_tier_stats(),
                },
            });
        }
    }

    let report = serde_json::json!({
        "synthetic": true,
        "preset": preset,
        "model_mib": model_bytes / (1024 * 1024),
        "host_cache_mib": host_mib,
        "prefetch_slots": 3,
        "baseline": baseline_stats,
        "host_ram": host_stats,
        "low_memory_auto": low_stats,
        "disk_nocache": disk_cold_stats,
        "disk_hostcache": {
            "cold_decode_tps": cold_tps,
            "cold_decode_ms": cold.stats.decode_ms,
            "warm_decode_tps": warm_tps,
            "warm_decode_ms": warm.stats.decode_ms,
            "tier": tier,
        },
        "gpu_baseline": gpu_baseline,
        "gpu_disk": gpu_disk_report,
        "gpu_tested": gpu_baseline.is_some(),
        "tokens_match_baseline": true,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    let _ = std::fs::remove_dir_all(&root);
}
