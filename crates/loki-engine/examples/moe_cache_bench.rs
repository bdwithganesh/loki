//! Synthetic MoE GPU benchmark (Phase 2B/2B-1/2B-2/2C-1/2C-2).
//!
//! All fixtures are synthetic `qwen3moe` GGUFs (byte ASCII tokenizer, dense
//! F16 attention/router, mixed raw Q4_K gate/up + Q6_K down experts) written
//! on demand under `%TEMP%\loki-moe-bench` (or `--fixture-dir`). Results are
//! synthetic smoke/throughput indicators, not real-model claims.
//!
//! Run with:
//! `cargo run --release -p loki-engine --features fixtures --example moe_cache_bench -- --preset tiny --mode decode --cache-frac 100,50,25`
//!
//! Flags: `--preset tiny|mid|large`, `--mode decode|prefill|multi-slot`,
//! `--slots N[,N...]`, `--format raw|f16`, `--cache-frac PCT[,PCT...]`,
//! `--runs N`, `--prompt-len N`, `--decode-tokens N`, `--context N`,
//! `--fixture-dir DIR`, `--json`, `--fast-path auto|off` (Phase 2B-2: `auto`
//! uses the device-routed resident fast path once the layer-aligned cache is
//! complete; Phase 2C-1: `auto` also pins/preloads a layer prefix on partial
//! caches; `off` forces the legacy host-routed path with no pinning).

use std::path::PathBuf;
use std::time::Instant;

use loki_engine::{
    write_synthetic_moe, Device, Engine, EngineOptions, GenerateRequest, GenerationOutput,
    GpuLayers, GpuWeightFormat, KvCacheType, MoeCacheStats, MoeExpertFormat, MoeFastPath,
    MoePerfStats, SamplingParams, SpeculativeMode, SyntheticMoeSpec,
};
use serde_json::json;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone)]
struct Cli {
    preset: String,
    mode: String,
    slots: Vec<usize>,
    format: String,
    cache_fracs: Vec<f64>,
    fast_path: String,
    fixture_dir: PathBuf,
    runs: usize,
    prompt_len: usize,
    decode_tokens: usize,
    context: usize,
    json: bool,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            preset: "tiny".to_string(),
            mode: "decode".to_string(),
            slots: vec![1],
            format: "raw".to_string(),
            cache_fracs: vec![100.0],
            fast_path: "auto".to_string(),
            fixture_dir: std::env::temp_dir().join("loki-moe-bench"),
            runs: 3,
            prompt_len: 16,
            decode_tokens: 16,
            context: 512,
            json: false,
        }
    }
}

fn parse_list<T: std::str::FromStr>(value: &str, what: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for part in value.split(',') {
        let p = part.trim().trim_end_matches('%');
        if p.is_empty() {
            continue;
        }
        out.push(
            p.parse::<T>()
                .map_err(|_| format!("invalid {what} value '{part}'"))?,
        );
    }
    if out.is_empty() {
        return Err(format!("empty {what} list"));
    }
    Ok(out)
}

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut next = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match arg.as_str() {
            "--preset" => cli.preset = next("--preset")?,
            "--mode" => cli.mode = next("--mode")?,
            "--slots" => cli.slots = parse_list(&next("--slots")?, "slots")?,
            "--format" => cli.format = next("--format")?.to_ascii_lowercase(),
            "--cache-frac" => cli.cache_fracs = parse_list(&next("--cache-frac")?, "cache-frac")?,
            "--fixture-dir" => cli.fixture_dir = PathBuf::from(next("--fixture-dir")?),
            "--runs" => {
                cli.runs = next("--runs")?
                    .parse()
                    .map_err(|_| "invalid --runs".to_string())?
            }
            "--prompt-len" => {
                cli.prompt_len = next("--prompt-len")?
                    .parse()
                    .map_err(|_| "invalid --prompt-len".to_string())?
            }
            "--decode-tokens" => {
                cli.decode_tokens = next("--decode-tokens")?
                    .parse()
                    .map_err(|_| "invalid --decode-tokens".to_string())?
            }
            "--context" => {
                cli.context = next("--context")?
                    .parse()
                    .map_err(|_| "invalid --context".to_string())?
            }
            "--json" => cli.json = true,
            "--fast-path" => {
                let v = next("--fast-path")?;
                if v != "off" && v != "auto" {
                    return Err(format!("invalid --fast-path '{v}' (expected auto|off)"));
                }
                cli.fast_path = v;
            }
            "-h" | "--help" => {
                println!(
                    "synthetic MoE GPU bench: --preset tiny|mid|large --mode decode|prefill|multi-slot --slots N --format raw|f16 --cache-frac PCT[,PCT] --runs N --prompt-len N --decode-tokens N --context N --fast-path auto|off --fixture-dir DIR --json"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    if !matches!(cli.mode.as_str(), "decode" | "prefill" | "multi-slot") {
        return Err(format!(
            "invalid --mode '{}' (expected decode|prefill|multi-slot)",
            cli.mode
        ));
    }
    if !matches!(cli.format.as_str(), "raw" | "f16") {
        return Err(format!(
            "invalid --format '{}' (expected raw|f16)",
            cli.format
        ));
    }
    if cli.runs == 0 {
        return Err("--runs must be positive".into());
    }
    if cli.prompt_len == 0 || cli.decode_tokens == 0 {
        return Err("--prompt-len and --decode-tokens must be positive".into());
    }
    if cli.context < cli.prompt_len + cli.decode_tokens + 4 {
        return Err(format!(
            "--context {} too small for prompt {} + decode {} + slack",
            cli.context, cli.prompt_len, cli.decode_tokens
        ));
    }
    if cli.mode != "multi-slot" && cli.slots.len() != 1 {
        return Err("--slots accepts one value unless --mode multi-slot".into());
    }
    if cli.mode == "multi-slot" && cli.slots.iter().any(|&s| s == 0 || s > 16) {
        return Err("multi-slot --slots values must be in 1..=16".into());
    }
    Ok(cli)
}

fn ascii_prompt(len: usize, salt: usize) -> String {
    const ALPHABET: &[u8] = b"The quick brown fox jumps over the lazy dog 0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    (0..len)
        .map(|i| {
            let idx = (i * 7 + salt * 13 + 3) % ALPHABET.len();
            ALPHABET[idx] as char
        })
        .collect()
}

fn synthetic_request(prompt_tokens: Vec<u32>, max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        beginnings: Vec::new(),
        prompt: String::new(),
        prompt_tokens: Some(prompt_tokens),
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

fn cache_delta(before: &MoeCacheStats, after: &MoeCacheStats) -> MoeCacheStats {
    MoeCacheStats {
        slots: after.slots,
        shards: after.shards,
        keys: after.keys,
        resident: after.resident,
        hits: after.hits.saturating_sub(before.hits),
        misses: after.misses.saturating_sub(before.misses),
        evictions: after.evictions.saturating_sub(before.evictions),
        uploads: after.uploads.saturating_sub(before.uploads),
        uploaded_bytes: after.uploaded_bytes.saturating_sub(before.uploaded_bytes),
        waves: after.waves.saturating_sub(before.waves),
        storage: after.storage.clone(),
        expert_format: after.expert_format.clone(),
        gate_type: after.gate_type.clone(),
        down_type: after.down_type.clone(),
        slot_bytes: after.slot_bytes,
        pinned_layers: after.pinned_layers,
        pinned_slots: after.pinned_slots,
        upload_ring_slots: after.upload_ring_slots,
        upload_ring_bytes: after.upload_ring_bytes,
        poisoned: after.poisoned.clone(),
    }
}

fn perf_delta(before: &MoePerfStats, after: &MoePerfStats) -> MoePerfStats {
    MoePerfStats {
        router_syncs: after.router_syncs.saturating_sub(before.router_syncs),
        ffn_submits: after.ffn_submits.saturating_sub(before.ffn_submits),
        wave_submits: after.wave_submits.saturating_sub(before.wave_submits),
        upload_submits: after.upload_submits.saturating_sub(before.upload_submits),
        host_router_sync_ns: after
            .host_router_sync_ns
            .saturating_sub(before.host_router_sync_ns),
        host_plan_ns: after.host_plan_ns.saturating_sub(before.host_plan_ns),
        host_pack_copy_ns: after
            .host_pack_copy_ns
            .saturating_sub(before.host_pack_copy_ns),
        host_upload_submit_ns: after
            .host_upload_submit_ns
            .saturating_sub(before.host_upload_submit_ns),
        host_ffn_encode_submit_ns: after
            .host_ffn_encode_submit_ns
            .saturating_sub(before.host_ffn_encode_submit_ns),
        upload_ring_misses: after
            .upload_ring_misses
            .saturating_sub(before.upload_ring_misses),
        upload_ring_fallbacks: after
            .upload_ring_fallbacks
            .saturating_sub(before.upload_ring_fallbacks),
        upload_ring_stalls: after
            .upload_ring_stalls
            .saturating_sub(before.upload_ring_stalls),
        upload_ring_inflight_reuses: after
            .upload_ring_inflight_reuses
            .saturating_sub(before.upload_ring_inflight_reuses),
        upload_ring_stall_ns: after
            .upload_ring_stall_ns
            .saturating_sub(before.upload_ring_stall_ns),
        fast_layers: after.fast_layers.saturating_sub(before.fast_layers),
        fast_calls: after.fast_calls.saturating_sub(before.fast_calls),
        fast_submits: after.fast_submits.saturating_sub(before.fast_submits),
        preload_ns: after.preload_ns.saturating_sub(before.preload_ns),
        preload_slots: after.preload_slots.saturating_sub(before.preload_slots),
        preload_bytes: after.preload_bytes.saturating_sub(before.preload_bytes),
        batch_pair_groups: after
            .batch_pair_groups
            .saturating_sub(before.batch_pair_groups),
        batch_pairs: after.batch_pairs.saturating_sub(before.batch_pairs),
        batch_weight_passes: after
            .batch_weight_passes
            .saturating_sub(before.batch_weight_passes),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// Per-run `batch_*` counter agreement: returns `(median, min, max)` using the
/// same upper-median rule as `median`. Counters are deterministic per measured
/// run in normal operation (`min == max == median`); reporting the range makes
/// any run-0 vs steady-state divergence explicit instead of hiding it behind
/// `records[0]`.
fn counter_summary(values: &[u64]) -> (u64, u64, u64) {
    if values.is_empty() {
        return (0, 0, 0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    (
        sorted[sorted.len() / 2],
        sorted[0],
        sorted[sorted.len() - 1],
    )
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

struct RunRecord {
    run: usize,
    wall_ms: f64,
    prompt_tokens: usize,
    completion_tokens: usize,
    prompt_ms: f64,
    decode_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_s: f64,
    e2e_tok_per_s: f64,
    misses_per_token: f64,
    uploaded_kib_per_token: f64,
    cache: MoeCacheStats,
    perf: MoePerfStats,
}

fn run_decode_once(
    engine: &Engine,
    prompt_tokens: &[u32],
    max_tokens: usize,
    run_idx: usize,
) -> (RunRecord, Vec<u32>) {
    let cache_before = engine.moe_cache_stats().unwrap();
    let perf_before = engine.moe_perf_stats().unwrap();
    let wall = Instant::now();
    let out = engine
        .generate_text(&synthetic_request(prompt_tokens.to_vec(), max_tokens))
        .expect("synthetic decode generation failed");
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
    let cache_after = engine.moe_cache_stats().unwrap();
    let perf_after = engine.moe_perf_stats().unwrap();
    let cache = cache_delta(&cache_before, &cache_after);
    let perf = perf_delta(&perf_before, &perf_after);
    let completion = out.stats.completion_tokens.max(1);
    let decode_ms_per_tok = out.stats.decode_ms / completion as f64;
    let decode_tok_per_s = if decode_ms_per_tok > 0.0 {
        1000.0 / decode_ms_per_tok
    } else {
        0.0
    };
    let total_tokens = prompt_tokens.len() + out.tokens.len();
    let e2e_tok_per_s = if wall_ms > 0.0 {
        out.tokens.len() as f64 * 1000.0 / wall_ms
    } else {
        0.0
    };
    let rec = RunRecord {
        run: run_idx + 1,
        wall_ms,
        prompt_tokens: prompt_tokens.len(),
        completion_tokens: out.tokens.len(),
        prompt_ms: out.stats.prompt_ms,
        decode_ms: out.stats.decode_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        e2e_tok_per_s,
        misses_per_token: cache.misses as f64 / total_tokens.max(1) as f64,
        uploaded_kib_per_token: cache.uploaded_bytes as f64 / 1024.0 / total_tokens.max(1) as f64,
        cache,
        perf,
    };
    (rec, out.tokens)
}

fn run_multislot_once(
    engine: &Engine,
    prompts: &[Vec<u32>],
    max_tokens: usize,
    run_idx: usize,
) -> (RunRecord, Vec<Vec<u32>>) {
    let cache_before = engine.moe_cache_stats().unwrap();
    let perf_before = engine.moe_perf_stats().unwrap();
    let wall = Instant::now();
    let handles: Vec<_> = prompts
        .iter()
        .cloned()
        .map(|tokens| {
            let e = engine.clone();
            std::thread::spawn(move || {
                e.generate_text(&synthetic_request(tokens, max_tokens))
                    .expect("synthetic multi-slot generation failed")
            })
        })
        .collect();
    let outputs: Vec<GenerationOutput> = handles
        .into_iter()
        .map(|h| h.join().expect("bench slot thread panicked"))
        .collect();
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
    let cache_after = engine.moe_cache_stats().unwrap();
    let perf_after = engine.moe_perf_stats().unwrap();
    let cache = cache_delta(&cache_before, &cache_after);
    let perf = perf_delta(&perf_before, &perf_after);
    let completion: usize = outputs.iter().map(|o| o.tokens.len()).sum();
    let prompt_tokens: usize = prompts.iter().map(|p| p.len()).sum();
    let decode_ms: f64 = outputs.iter().map(|o| o.stats.decode_ms).sum();
    let decode_ms_per_tok = decode_ms / completion.max(1) as f64;
    // Pure decode throughput uses the sum of per-slot decode times (excludes
    // prefill); wall/e2e throughput is reported separately.
    let decode_tok_per_s = if decode_ms > 0.0 {
        completion as f64 * 1000.0 / decode_ms
    } else {
        0.0
    };
    let e2e_tok_per_s = if wall_ms > 0.0 {
        completion as f64 * 1000.0 / wall_ms
    } else {
        0.0
    };
    let rec = RunRecord {
        run: run_idx + 1,
        wall_ms,
        prompt_tokens,
        completion_tokens: completion,
        prompt_ms: outputs.iter().map(|o| o.stats.prompt_ms).sum(),
        decode_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        e2e_tok_per_s,
        misses_per_token: cache.misses as f64 / (prompt_tokens + completion).max(1) as f64,
        uploaded_kib_per_token: cache.uploaded_bytes as f64
            / 1024.0
            / (prompt_tokens + completion).max(1) as f64,
        cache,
        perf,
    };
    let tokens = outputs.into_iter().map(|o| o.tokens).collect();
    (rec, tokens)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("moe_cache_bench error: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let cli = parse_cli()?;
    let spec = SyntheticMoeSpec::from_preset(&cli.preset)?;
    spec.validate()?;
    std::fs::create_dir_all(&cli.fixture_dir).map_err(|e| format!("create fixture dir: {e}"))?;
    let model_path = cli.fixture_dir.join(spec.fixture_filename());
    if !model_path.exists() {
        if spec.name == "large" {
            eprintln!(
                "[synthetic] warning: generating the large preset builds a ~1 GiB GGUF in memory (raw expert pool {:.1} MiB, {} keys); ensure enough RAM/disk",
                spec.raw_pool_bytes()? as f64 / MIB as f64,
                spec.keys()
            );
        }
        eprintln!(
            "[synthetic] generating fixture {} ({:.1} MiB raw expert pool, {} keys)",
            model_path.display(),
            spec.raw_pool_bytes()? as f64 / MIB as f64,
            spec.keys()
        );
        let t = Instant::now();
        write_synthetic_moe(&model_path, &spec)?;
        eprintln!(
            "[synthetic] fixture written in {:.2}s ({:.1} MiB file)",
            t.elapsed().as_secs_f64(),
            std::fs::metadata(&model_path)
                .map(|m| m.len() as f64 / MIB as f64)
                .unwrap_or(0.0)
        );
    }
    let raw_slot = spec.raw_slot_bytes()?;
    let packed_f16_slot = 6 * spec.n_embd as u64 * spec.n_ff_expert as u64;
    let keys = spec.keys();
    let format_mode = if cli.format == "raw" {
        MoeExpertFormat::Raw
    } else {
        MoeExpertFormat::F16
    };
    let slot_bytes = if cli.format == "raw" {
        raw_slot
    } else {
        packed_f16_slot
    };
    let mut json_results = Vec::new();

    let modes: Vec<String> = if cli.mode == "multi-slot" {
        cli.slots
            .iter()
            .map(|s| format!("multi-slot:{s}"))
            .collect()
    } else {
        vec![cli.mode.clone()]
    };
    for mode_spec in &modes {
        let (mode, slots) = match mode_spec.split_once(':') {
            Some((m, s)) => (m.to_string(), s.parse::<usize>().unwrap()),
            None => (mode_spec.clone(), cli.slots[0]),
        };
        for &frac in &cli.cache_fracs {
            if !(0.0 < frac && frac <= 100.0) {
                return Err(format!("cache fraction {frac} must be in (0, 100]"));
            }
            let target_slots = (((keys as f64) * frac / 100.0).ceil() as u64).clamp(1, keys as u64);
            let target_bytes = target_slots.saturating_mul(slot_bytes);
            let cache_mib = target_bytes.div_ceil(MIB).max(1);
            let options = EngineOptions {
                context_size: Some(cli.context),
                device: Device::Gpu,
                max_slots: slots,
                prompt_cache: false,
                gpu_weights: GpuWeightFormat::F16,
                gpu_layers: GpuLayers::All,
                kv_type: KvCacheType::F16,
                vram_budget_mib: None,
                speculative: SpeculativeMode::Off,
                draft_model: None,
                mmproj: None,
                image_max_pixels: None,
                draft_max: loki_engine::DEFAULT_DRAFT_MAX,
                prompt_cache_dir: None,
                parking_mib: None,
                disk_cache: None,
                kv_page_dir: None,
                kv_pool_mib: None,
                kv_page_kib: None,
                moe_expert_cache_mib: Some(cache_mib),
                host_expert_cache_mib: None,
                mimo2_prefill_chunk: None,
                moe_expert_format: format_mode,
                moe_fast_path: if cli.fast_path == "off" {
                    MoeFastPath::Off
                } else {
                    MoeFastPath::Auto
                },
                max_materialize_bytes: None,
                offload_mode: loki_engine::OffloadMode::Auto,
                ram_budget_mib: None,
                moe_host_cache_mib: None,
                moe_expert_dir: None,
                prefetch_slots: 0,
                low_memory: false,
            };
            let engine = Engine::load(&model_path, options)
                .map_err(|e| format!("load synthetic fixture: {e}"))?;
            let initial_cache = engine
                .moe_cache_stats()
                .ok_or_else(|| "GPU MoE cache stats unavailable".to_string())?;
            if initial_cache.poisoned.is_some() {
                return Err(format!("cache poisoned at load: {initial_cache:?}"));
            }
            let initial_perf = engine.moe_perf_stats().unwrap_or_default();
            let ring_slots = initial_cache.upload_ring_slots.unwrap_or(0);
            let ring_bytes = initial_cache.upload_ring_bytes.unwrap_or(0);
            let total_cache_mib = (cache_mib * MIB + ring_bytes) as f64 / MIB as f64;
            let prompt_text = ascii_prompt(cli.prompt_len, 0);
            let prompt_tokens = engine.tokenize(&prompt_text, false);
            if prompt_tokens.is_empty() {
                return Err("synthetic prompt tokenized to empty".into());
            }
            let prompts: Vec<Vec<u32>> = (0..slots)
                .map(|s| engine.tokenize(&ascii_prompt(cli.prompt_len, s), false))
                .collect();

            // One warmup request fills the steady-state cache/JIT before
            // measured runs; stats deltas cover measured runs only.
            match mode.as_str() {
                "decode" => {
                    let _ = run_decode_once(&engine, &prompt_tokens, cli.decode_tokens, 0);
                }
                "prefill" => {
                    let _ = run_decode_once(&engine, &prompt_tokens, 1, 0);
                }
                "multi-slot" => {
                    let _ = run_multislot_once(&engine, &prompts, cli.decode_tokens, 0);
                }
                _ => unreachable!(),
            }
            let mut records = Vec::new();
            let mut generated_tokens: Option<Vec<Vec<u32>>> = None;
            for r in 0..cli.runs {
                match mode.as_str() {
                    "decode" => {
                        let (rec, toks) =
                            run_decode_once(&engine, &prompt_tokens, cli.decode_tokens, r);
                        records.push(rec);
                        if generated_tokens.is_none() {
                            generated_tokens = Some(vec![toks]);
                        }
                    }
                    "prefill" => {
                        let (rec, toks) = run_decode_once(&engine, &prompt_tokens, 1, r);
                        records.push(rec);
                        if generated_tokens.is_none() {
                            generated_tokens = Some(vec![toks]);
                        }
                    }
                    "multi-slot" => {
                        let (rec, toks) =
                            run_multislot_once(&engine, &prompts, cli.decode_tokens, r);
                        records.push(rec);
                        if generated_tokens.is_none() {
                            generated_tokens = Some(toks);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let med_decode_ms_tok = median(records.iter().map(|r| r.decode_ms_per_tok).collect());
            let med_decode_tps = median(records.iter().map(|r| r.decode_tok_per_s).collect());
            let med_e2e_tps = median(records.iter().map(|r| r.e2e_tok_per_s).collect());
            let med_prompt_ms = median(records.iter().map(|r| r.prompt_ms).collect());
            let med_prompt_tps = if med_prompt_ms > 0.0 {
                records[0].prompt_tokens as f64 * 1000.0 / med_prompt_ms
            } else {
                0.0
            };
            let med_wall_ms = median(records.iter().map(|r| r.wall_ms).collect());
            let med_misses_tok = median(records.iter().map(|r| r.misses_per_token).collect());
            let med_kib_tok = median(records.iter().map(|r| r.uploaded_kib_per_token).collect());
            let med_pack_ms = median(
                records
                    .iter()
                    .map(|r| ms(r.perf.host_pack_copy_ns))
                    .collect(),
            );
            let med_upload_ms = median(
                records
                    .iter()
                    .map(|r| ms(r.perf.host_upload_submit_ns))
                    .collect(),
            );
            let med_ffn_ms = median(
                records
                    .iter()
                    .map(|r| ms(r.perf.host_ffn_encode_submit_ns))
                    .collect(),
            );
            let med_router_ms = median(
                records
                    .iter()
                    .map(|r| ms(r.perf.host_router_sync_ns))
                    .collect(),
            );
            let med_plan_ms = median(records.iter().map(|r| ms(r.perf.host_plan_ns)).collect());
            // Verify per-run batch_* counter agreement: report the median plus
            // the min/max range (normally identical across measured runs).
            let batch_groups = counter_summary(
                &records
                    .iter()
                    .map(|r| r.perf.batch_pair_groups)
                    .collect::<Vec<_>>(),
            );
            let batch_pairs = counter_summary(
                &records
                    .iter()
                    .map(|r| r.perf.batch_pairs)
                    .collect::<Vec<_>>(),
            );
            let batch_passes = counter_summary(
                &records
                    .iter()
                    .map(|r| r.perf.batch_weight_passes)
                    .collect::<Vec<_>>(),
            );
            let batch_varied = batch_groups.1 != batch_groups.2
                || batch_pairs.1 != batch_pairs.2
                || batch_passes.1 != batch_passes.2;
            if batch_varied {
                eprintln!(
                    "[synthetic] warning: batch_* counters varied across measured runs: groups {}..{}, pairs {}..{}, passes {}..{}; reporting medians + min/max",
                    batch_groups.1,
                    batch_groups.2,
                    batch_pairs.1,
                    batch_pairs.2,
                    batch_passes.1,
                    batch_passes.2
                );
            }
            let batch_range_label = if batch_varied {
                format!(
                    " batch_ranges=groups:{}..{} pairs:{}..{} passes:{}..{}",
                    batch_groups.1,
                    batch_groups.2,
                    batch_pairs.1,
                    batch_pairs.2,
                    batch_passes.1,
                    batch_passes.2
                )
            } else {
                String::new()
            };
            let first = &records[0].cache;
            let pinned_layers = initial_cache.pinned_layers.unwrap_or(0);
            let pinned_slots = initial_cache.pinned_slots.unwrap_or(0);
            let label = format!(
                "SYNTHETIC preset={} mode={} format={} fast_path={} slots={} cache_frac={}% pool_mib={} requested_pool_slots={} effective_pool_slots={}/{} pinned_layers={} pinned_slots={} preload={}slots/{}KiB/{:.2}ms upload_ring={}slots/{}KiB total_cache_mib={:.2} key_bytes={} batch_pair_groups={} batch_pairs={} batch_weight_passes={}{}",
                spec.name,
                mode,
                cli.format,
                cli.fast_path,
                slots,
                frac,
                cache_mib,
                target_slots,
                initial_cache.slots,
                initial_cache.keys,
                pinned_layers,
                pinned_slots,
                initial_perf.preload_slots,
                initial_perf.preload_bytes / 1024,
                ms(initial_perf.preload_ns),
                ring_slots,
                ring_bytes / 1024,
                total_cache_mib,
                slot_bytes,
                batch_groups.0,
                batch_pairs.0,
                batch_passes.0,
                batch_range_label
            );
            if cli.json {
                let runs_json: Vec<_> = records
                    .iter()
                    .map(|r| {
                        json!({
                            "run": r.run,
                            "wall_ms": r.wall_ms,
                            "prompt_ms": r.prompt_ms,
                            "decode_ms": r.decode_ms,
                            "decode_ms_per_tok": r.decode_ms_per_tok,
                            "decode_tok_per_s": r.decode_tok_per_s,
                            "e2e_tok_per_s": r.e2e_tok_per_s,
                            "prompt_tokens": r.prompt_tokens,
                            "completion_tokens": r.completion_tokens,
                            "misses_per_token": r.misses_per_token,
                            "uploaded_kib_per_token": r.uploaded_kib_per_token,
                            "cache": r.cache,
                            "perf": r.perf,
                        })
                    })
                    .collect();
                let summary_json = json!({
                    "median_decode_ms_per_tok": med_decode_ms_tok,
                    "median_decode_tok_per_s": med_decode_tps,
                    "median_e2e_tok_per_s": med_e2e_tps,
                    "median_prompt_ms": med_prompt_ms,
                    "median_prompt_tok_per_s": med_prompt_tps,
                    "median_wall_ms": med_wall_ms,
                    "median_misses_per_token": med_misses_tok,
                    "median_uploaded_kib_per_token": med_kib_tok,
                    "median_host_router_sync_ms": med_router_ms,
                    "median_host_plan_ms": med_plan_ms,
                    "median_host_pack_copy_ms": med_pack_ms,
                    "median_host_upload_submit_ms": med_upload_ms,
                    "median_host_ffn_encode_submit_ms": med_ffn_ms,
                    "batch_pair_groups": batch_groups.0,
                    "batch_pairs": batch_pairs.0,
                    "batch_weight_passes": batch_passes.0,
                    "batch_pair_groups_min": batch_groups.1,
                    "batch_pair_groups_max": batch_groups.2,
                    "batch_pairs_min": batch_pairs.1,
                    "batch_pairs_max": batch_pairs.2,
                    "batch_weight_passes_min": batch_passes.1,
                    "batch_weight_passes_max": batch_passes.2,
                    "batch_counters_varied": batch_varied,
                    "generated_tokens": generated_tokens,
                    "cache_after": engine.moe_cache_stats(),
                    "perf_after": engine.moe_perf_stats(),
                    "storage": first.storage,
                    "expert_format": first.expert_format,
                });
                json_results.push(json!({
                    "synthetic": true,
                    "label": label,
                    "preset": spec.name,
                    "mode": mode,
                    "format": cli.format,
                    "fast_path": cli.fast_path,
                    "slots": slots,
                    "cache_frac_pct": frac,
                    "pool_cache_mib": cache_mib,
                    "cache_mib": cache_mib,
                    "requested_pool_slots": target_slots,
                    "requested_slots": target_slots,
                    "effective_pool_slots": initial_cache.slots,
                    "effective_slots": initial_cache.slots,
                    "upload_ring_slots": ring_slots,
                    "upload_ring_bytes": ring_bytes,
                    "total_cache_mib": total_cache_mib,
                    "keys": initial_cache.keys,
                    "pinned_layers": pinned_layers,
                    "pinned_slots": pinned_slots,
                    "preload_ns": initial_perf.preload_ns,
                    "preload_slots": initial_perf.preload_slots,
                    "preload_bytes": initial_perf.preload_bytes,
                    "slot_bytes": slot_bytes,
                    "prompt_tokens": records[0].prompt_tokens,
                    "prompt_tokens_per_slot": prompt_tokens.len(),
                    "decode_tokens_per_slot": if mode == "prefill" { 1 } else { cli.decode_tokens },
                    "decode_tokens": records[0].completion_tokens,
                    "runs": runs_json,
                    "summary": summary_json,
                }));
            } else {
                println!("{label}");
                if mode == "multi-slot" {
                    println!(
                        "  runs median: pure decode {:.3} ms/tok ({:.1} tok/s = completion/sum(slot decode_ms); excludes prefill) prompt {:.3} ms ({:.1} tok/s aggregate) wall/e2e {:.3} ms ({:.1} tok/s aggregate)",
                        med_decode_ms_tok, med_decode_tps, med_prompt_ms, med_prompt_tps, med_wall_ms, med_e2e_tps
                    );
                } else {
                    println!(
                        "  runs median: decode {:.3} ms/tok ({:.1} tok/s) prompt {:.3} ms ({:.1} tok/s) wall/e2e {:.3} ms ({:.1} tok/s)",
                        med_decode_ms_tok, med_decode_tps, med_prompt_ms, med_prompt_tps, med_wall_ms, med_e2e_tps
                    );
                }
                println!(
                    "  per-run: misses/tok {:.3} uploaded {:.1} KiB/tok | host ms: router_sync {:.3} plan {:.3} pack_copy {:.3} upload_submit {:.3} ffn_encode_submit {:.3}",
                    med_misses_tok, med_kib_tok, med_router_ms, med_plan_ms, med_pack_ms, med_upload_ms, med_ffn_ms
                );
                let ring: (u64, u64, u64) = records.iter().fold((0, 0, 0), |acc, r| {
                    (
                        acc.0 + r.perf.upload_ring_misses,
                        acc.1 + r.perf.upload_ring_fallbacks,
                        acc.2 + r.perf.upload_ring_stalls,
                    )
                });
                println!(
                    "  cumulative stats: slots {}/{} shards {} hits {} misses {} uploads {} uploaded_bytes {} evictions {} waves {} | perf ring_misses {} ring_fallbacks {} ring_stalls {} router_syncs {} ffn_submits {} wave_submits {}",
                    initial_cache.slots,
                    initial_cache.keys,
                    initial_cache.shards,
                    first.hits,
                    first.misses,
                    first.uploads,
                    first.uploaded_bytes,
                    first.evictions,
                    first.waves,
                    ring.0,
                    ring.1,
                    ring.2,
                    records.iter().map(|r| r.perf.router_syncs).sum::<u64>(),
                    records.iter().map(|r| r.perf.ffn_submits).sum::<u64>(),
                    records.iter().map(|r| r.perf.wave_submits).sum::<u64>(),
                );
            }
        }
    }
    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "tool": "moe_cache_bench",
                "synthetic": true,
                "phase": "2C-2",
                "results": json_results,
            }))
            .map_err(|e| e.to_string())?
        );
    }
    Ok(())
}
