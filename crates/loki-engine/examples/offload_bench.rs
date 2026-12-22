//! Synthetic MoE offload-tier benchmark (host RAM LRU vs NVMe expert pack).
//!
//! Builds a deterministic synthetic `qwen3moe` fixture (tiny/mid/large preset),
//! then measures greedy decode on:
//! * CPU baseline (mmap demand paging, no tier);
//! * CPU + host RAM LRU expert cache (`--host-expert-cache-mib`);
//! * CPU + disk expert pack (`--moe-expert-dir`, 3-slot prefetch ring), cold
//!   and warm (with a host cache).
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
        "plan_resolved_mode": engine.offload_plan().map(|p| p.resolved_mode.as_str()),
    });
    eprintln!(
        "{label}: decode {:.2} tok/s ({:.2} ms for {} tokens)",
        tps, out.stats.decode_ms, out.stats.completion_tokens
    );
    (label.to_string(), out.tokens, tps, load_ms, stats)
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
    host_opts.host_expert_cache_mib = Some(host_mib);
    let (_, host_tokens, _, _, host_stats) = run("cpu_host_ram", &model, host_opts, tokens);
    assert_eq!(host_tokens, baseline_tokens, "host RAM tier changed tokens");

    let mut disk_opts = make_options();
    disk_opts.offload_mode = OffloadMode::CpuDisk;
    disk_opts.moe_expert_dir = Some(pack_dir.clone());
    disk_opts.host_expert_cache_mib = Some(0);
    disk_opts.prefetch_slots = 3;
    let (_, disk_cold_tokens, _, _, disk_cold_stats) =
        run("cpu_disk_nocache", &model, disk_opts.clone(), tokens);
    assert_eq!(
        disk_cold_tokens, baseline_tokens,
        "disk tier changed tokens"
    );

    let mut disk_warm_opts = disk_opts;
    disk_warm_opts.host_expert_cache_mib = Some(host_mib);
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

    let report = serde_json::json!({
        "synthetic": true,
        "preset": preset,
        "model_mib": model_bytes / (1024 * 1024),
        "host_cache_mib": host_mib,
        "prefetch_slots": 3,
        "baseline": baseline_stats,
        "host_ram": host_stats,
        "disk_nocache": disk_cold_stats,
        "disk_hostcache": {
            "cold_decode_tps": cold_tps,
            "cold_decode_ms": cold.stats.decode_ms,
            "warm_decode_tps": warm_tps,
            "warm_decode_ms": warm.stats.decode_ms,
            "tier": tier,
        },
        "tokens_match_baseline": true,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    let _ = std::fs::remove_dir_all(&root);
}
