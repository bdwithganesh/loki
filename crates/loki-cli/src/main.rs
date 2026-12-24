use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Args, FromArgMatches, Parser, Subcommand};
use loki::engine::{
    ChatMessage, ChatOptions, Device, Engine, EngineOptions, GenerateRequest, GenerationOutput,
    GenerationStats, GpuLayers, GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath,
    OffloadMode, SamplingParams, SpeculativeMode, StreamEvent, DEFAULT_DRAFT_MAX, SPEC_MAX_DRAFTS,
};
use loki::gguf::{quantize_gguf, GgmlType, QuantRecipe, QuantTarget, QuantizeOptions};
use loki::registry;
use loki::serve::{self, ServerConfig};

mod agent;
mod doctor;
mod download;
mod launch;
mod project;
mod quality;

#[derive(Parser, Debug)]
#[command(
    name = "loki",
    version,
    about = "Loki: a pure-Rust GGUF LLM inference engine, server and CLI"
)]
struct Cli {
    /// Directory holding downloaded GGUF models.
    #[arg(long, global = true, env = "LOKI_MODELS_DIR", default_value = "models")]
    models_dir: PathBuf,
    /// Compute device: auto (GPU/hybrid when available; CPU fallback only when no adapter is available), cpu, or gpu. `info`/`tokenize` always validate on CPU.
    #[arg(
        long,
        global = true,
        env = "LOKI_DEVICE",
        value_enum,
        default_value = "auto"
    )]
    device: CliDevice,
    /// Format of the weights on the GPU: `auto` keeps the one of the file, so a quantized
    /// model needs as much video memory as its file is large; f16, f32 and q8_0 convert.
    #[arg(
        long = "gpu-weights",
        global = true,
        env = "LOKI_GPU_WEIGHTS",
        value_enum,
        default_value = "auto"
    )]
    gpu_weights: CliGpuWeights,
    /// GPU layer offload: N layers on the GPU (standard dense models: last N + head; muse-glimmer: GPU prefix 0..N + CPU tail); 0 = CPU only. MiniMax-M3 keeps all dense weights on the GPU or, with 0, none. Omit for all layers on standard models; on muse-glimmer omitted/'all'/'auto' all run the VRAM planner (full GPU when it fits, else the largest prefix fitting --vram-budget-mib). 'auto' picks the most layers fitting --vram-budget-mib.
    #[arg(
        long = "gpu-layers",
        global = true,
        env = "LOKI_GPU_LAYERS",
        value_parser = parse_gpu_layers,
        value_name = "N|auto|all"
    )]
    gpu_layers: Option<GpuLayers>,
    /// KV cache element format: f16 (default) or int8 (roughly half the KV memory; symmetric per-head scales).
    #[arg(
        long = "kv-type",
        global = true,
        env = "LOKI_KV_TYPE",
        value_enum,
        default_value = "f16"
    )]
    kv_type: CliKvType,
    /// VRAM in MiB that a model may use. The default follows the video memory that is free for this process (12 to 15 GiB of a 16 GB card, depending on the model); the low-memory profile caps it at 8192.
    #[arg(
        long = "vram-budget-mib",
        global = true,
        env = "LOKI_VRAM_BUDGET_MIB",
        value_parser = parse_vram_budget_mib,
        value_name = "MIB"
    )]
    vram_budget_mib: Option<u64>,
    /// Unified offload tiering mode: auto, cpu, gpu, gpu+ram, cpu+gpu, gpu+disk, or cpu+disk.
    #[arg(
        long = "offload-mode",
        global = true,
        env = "LOKI_OFFLOAD_MODE",
        value_enum,
        default_value = "auto"
    )]
    offload_mode: CliOffloadMode,
    /// General host RAM tier budget in MiB (used by the offload planner and as the standard-MoE expert cache budget when --moe-host-cache-mib is unset).
    #[arg(
        long = "ram-budget-mib",
        global = true,
        env = "LOKI_RAM_BUDGET_MIB",
        value_parser = parse_ram_budget_mib,
        value_name = "MIB"
    )]
    ram_budget_mib: Option<u64>,
    /// Host-RAM LRU cache budget in MiB for standard llama-family MoE routed experts (0 disables the cache; overrides --ram-budget-mib for the expert tier). MiMo2 and DeepSeek-V4.1 GPU use --host-expert-cache-mib; glm5-next accepts either flag as its GPU host-RAM expert cache budget.
    #[arg(
        long = "moe-host-cache-mib",
        global = true,
        env = "LOKI_MOE_HOST_CACHE_MIB",
        value_parser = parse_moe_host_cache_mib,
        value_name = "MIB"
    )]
    moe_host_cache_mib: Option<u64>,
    /// Directory for the on-disk MoE expert record pack (loki-experts.lokipack) used by the NVMe expert tier.
    #[arg(
        long = "moe-expert-dir",
        global = true,
        env = "LOKI_MOE_EXPERT_DIR",
        value_name = "DIR"
    )]
    moe_expert_dir: Option<PathBuf>,
    /// Disk prefetch ring depth for expert streaming (2..=4; default 2 = double-buffered, 3 = triple-buffered).
    #[arg(
        long = "prefetch-slots",
        global = true,
        env = "LOKI_PREFETCH_SLOTS",
        value_parser = parse_prefetch_slots,
        value_name = "N"
    )]
    prefetch_slots: Option<u32>,
    /// Enable paged / streamed GPU KV cache with a disk tier in this directory.
    #[arg(long = "kv-page-dir", global = true, env = "LOKI_KV_PAGE_DIR")]
    kv_page_dir: Option<PathBuf>,
    /// GPU KV page-pool cap in MiB for paged KV (requires --kv-page-dir).
    #[arg(
        long = "kv-pool-mib",
        global = true,
        env = "LOKI_KV_POOL_MIB",
        value_parser = parse_kv_pool_mib,
        value_name = "MIB"
    )]
    kv_pool_mib: Option<u64>,
    /// KV page target size in KiB for paged KV (default 64, min 4; requires --kv-page-dir).
    #[arg(
        long = "kv-page-kib",
        global = true,
        env = "LOKI_KV_PAGE_KIB",
        value_parser = parse_kv_page_kib,
        value_name = "KIB"
    )]
    kv_page_kib: Option<u32>,
    /// MoE expert-cache budget in MiB: GPU MoE pool-only budget (0 disables GPU MoE; default uses remaining VRAM budget after weights/KV/scratch; the mapped upload ring of min(pool slots,8) slots is budgeted additionally within --vram-budget-mib), glm5-next GPU routed-expert VRAM LRU budget (0 streams every expert; omitted fills leftover VRAM up to 8 GiB), or the RAM budget of the MiniMax-M3 routed experts (0 reads them from the mapped file; omitted uses the memory that is available minus a reserve).
    #[arg(
        long = "moe-expert-cache-mib",
        global = true,
        env = "LOKI_MOE_EXPERT_CACHE_MIB",
        value_parser = parse_moe_expert_cache_mib,
        value_name = "MIB"
    )]
    moe_expert_cache_mib: Option<u64>,
    /// Host-RAM budget in MiB for the routed experts of the `mimo2`, `deepseek_v41` and
    /// `glm5-next` GPU backends. Experts outside VRAM are evaluated on the CPU from this tier.
    /// Omitted uses the memory that is available at load time minus a reserve of 1/6 of RAM (at
    /// least 8 GiB); the low-memory profile caps the default at 1 GiB; 0 disables the tier and streams every expert to the GPU; positive values (up
    /// to 1 TiB) must fit at least one expert.
    #[arg(
        long = "host-expert-cache-mib",
        global = true,
        env = "LOKI_HOST_EXPERT_CACHE_MIB",
        value_parser = parse_moe_expert_cache_mib,
        value_name = "MIB"
    )]
    host_expert_cache_mib: Option<u64>,
    /// MiMo-V2.6-Flash (`mimo2`) GPU batched-prefill chunk size in tokens (1..=32; default 16; 1 forces sequential prefill).
    #[arg(
        long = "mimo2-prefill-chunk",
        global = true,
        env = "LOKI_MIMO2_PREFILL_CHUNK",
        value_parser = parse_mimo2_prefill_chunk,
        value_name = "N"
    )]
    mimo2_prefill_chunk: Option<usize>,
    /// GPU MoE expert storage format: auto (raw GGML blocks when supported/block-aligned, else packed), raw (require raw), or f16/f32/q8_0 (force packed).
    #[arg(
        long = "moe-expert-format",
        global = true,
        env = "LOKI_MOE_EXPERT_FORMAT",
        value_enum,
        default_value = "auto"
    )]
    moe_expert_format: CliMoeExpertFormat,
    /// GPU MoE fast path: auto (device-side routing + resident fast path when eligible, including a layer-pinned partial prefix when the complete cache does not fit or cannot be layer-aligned; default) or off (host-routed legacy path only; disables partial pinning/preload).
    #[arg(
        long = "moe-fast-path",
        global = true,
        env = "LOKI_MOE_FAST_PATH",
        value_enum,
        default_value = "auto"
    )]
    moe_fast_path: CliMoeFastPath,
    /// Speculative decoding, which never changes the output. default: mtp if the model supports it, else off; mtp: the model's own next-token prediction (Qwen4 on the GPU, all requests). For greedy requests: prompt (prompt-lookup n-gram drafter), draft (draft GGUF model, requires --draft-model), auto (mtp, the draft model when --draft-model is set, or prompt).
    #[arg(
        long,
        global = true,
        env = "LOKI_SPECULATIVE",
        value_enum,
        default_value_t = CliSpeculative::default()
    )]
    speculative: CliSpeculative,
    /// Maximum number of bytes materialized when loading SafeTensors or PyTorch .bin checkpoints (MiB; default RAM-aware min(16 GiB, RAM/4); low-memory min(1 GiB, RAM/8); 1 GiB fallback when RAM is unknown), and when converting PyTorch deflated storage / non-contiguous views. Zero-copy checkpoints ignore this budget. Explicit values (including the historical 16384 = 16 GiB) remain allowed.
    #[arg(
        long = "max-materialize-mib",
        global = true,
        env = "LOKI_MAX_MATERIALIZE_MIB",
        value_parser = parse_max_materialize_mib,
        value_name = "MIB"
    )]
    max_materialize_mib: Option<u64>,
    /// Low-memory profile for 8-12 GB systems also running a desktop: caps RAM-aware host defaults (expert/Engram caches <= 1 GiB, materialization <= 1 GiB), lowers default VRAM budgets to <= 8 GiB and uses smaller prefill chunks. Auto-recommended/enabled on <= 12 GiB RAM; explicit --*-mib flags remain allowed.
    #[arg(
        long = "low-memory",
        global = true,
        env = "LOKI_LOW_MEMORY",
        value_parser = parse_boolish,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        default_value_t = false,
        value_name = "BOOL"
    )]
    low_memory: bool,
    /// Draft GGUF model for speculative decoding: path, catalog id, or file name inside --models-dir (used by --speculative auto|draft).
    #[arg(long = "draft-model", global = true, env = "LOKI_DRAFT_MODEL")]
    draft_model: Option<String>,
    /// Maximum draft tokens proposed per speculative round (1-8).
    #[arg(
        long = "draft-max",
        global = true,
        env = "LOKI_DRAFT_MAX",
        default_value_t = DEFAULT_DRAFT_MAX
    )]
    draft_max: usize,
    /// DeepSeek-V4.1 Engram companion table container path (auto-discovered sibling when omitted; env LOKI_ENGRAM_TABLE and LOKI_DEEPSEEK_V41_ENGRAM are honored only when loading DeepSeek-V4.1).
    #[arg(
        long = "engram-table",
        alias = "engram",
        global = true,
        value_name = "PATH"
    )]
    engram_table: Option<PathBuf>,
    /// Disable DeepSeek-V4.1 Engram contributions (degraded zero-contribution text path).
    #[arg(long = "no-engram", global = true)]
    no_engram: bool,
    /// DeepSeek-V4.1 Engram hot-row cache budget in MiB (0 disables the hot-row cache; omitted uses the RAM-aware default min(2048, RAM/16), low-memory cap 256 MiB).
    #[arg(
        long = "engram-cache-mib",
        global = true,
        env = "LOKI_ENGRAM_CACHE_MIB",
        value_parser = parse_moe_expert_cache_mib,
        value_name = "MIB"
    )]
    engram_cache_mib: Option<u64>,
    /// DeepSeek-V4.1 routed-expert cache budget in MiB. CPU backend: recorded/reported (omitted uses the RAM-aware default min(57344 MiB, RAM/8); experts are read via direct mmap demand paging). wgpu hybrid backend: optional override for the host-RAM expert LRU budget (same as --host-expert-cache-mib, which takes precedence; 0 disables it; omitted uses the RAM-aware default).
    #[arg(
        long = "expert-cache-mib",
        global = true,
        env = "LOKI_EXPERT_CACHE_MIB",
        value_parser = parse_moe_expert_cache_mib,
        value_name = "MIB"
    )]
    expert_cache_mib: Option<u64>,
    /// DeepSeek-V4.1 prefill chunk size in tokens (omitted uses 512, or 128 in low-memory mode).
    #[arg(
        long = "prefill-chunk",
        global = true,
        env = "LOKI_PREFILL_CHUNK",
        value_parser = parse_positive_usize,
        value_name = "N"
    )]
    prefill_chunk: Option<usize>,
    /// DeepSeek-V4.1 expert I/O worker count (v1 mmap path; recorded/reported).
    #[arg(
        long = "expert-io-threads",
        global = true,
        env = "LOKI_EXPERT_IO_THREADS",
        default_value_t = loki::engine::DEFAULT_DEEPSEEK_V41_EXPERT_IO_THREADS,
        value_name = "N"
    )]
    expert_io_threads: usize,
    /// Multimodal vision projector (`mmproj`) GGUF of the model; enables images
    /// for Qwen4, GLM-5.3, MiniMax-M3.1, MiMo-V2.6 and Muse-Glimmer. The
    /// DeepSeek-V4.1 container brings its own.
    #[arg(
        long = "mmproj",
        global = true,
        env = "LOKI_MMPROJ",
        value_name = "PATH"
    )]
    mmproj: Option<PathBuf>,
    /// Scale input images down to this many pixels. More pixels show finer
    /// detail and take longer [default: 1003520 for Qwen4, 602112 for DeepSeek,
    /// else 200704].
    #[arg(long, global = true, env = "LOKI_IMAGE_MAX_PIXELS", value_name = "N")]
    image_max_pixels: Option<u64>,
    #[command(subcommand)]
    command: Commands,
}

fn parse_gpu_layers(s: &str) -> Result<GpuLayers, String> {
    s.parse()
}

fn parse_kv_pool_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid KV pool size '{s}' (expected a positive integer in MiB)"))?;
    if v == 0 {
        return Err("KV pool size must be positive (>= 1 MiB)".to_string());
    }
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("KV pool size {v} MiB is too large"))?;
    Ok(v)
}

fn parse_kv_page_kib(s: &str) -> Result<u32, String> {
    let v: u32 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid KV page size '{s}' (expected an integer in KiB)"))?;
    if !(4..=16384).contains(&v) {
        return Err(format!(
            "KV page size must be between 4 and 16384 KiB, got {v}"
        ));
    }
    Ok(v)
}

fn parse_moe_expert_cache_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s.trim().parse().map_err(|_| {
        format!("invalid MoE expert cache size '{s}' (expected a non-negative integer in MiB)")
    })?;
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("MoE expert cache size {v} MiB is too large"))?;
    Ok(v)
}

fn parse_boolish(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "invalid boolean '{other}' (expected 1/true/yes/on or 0/false/no/off)"
        )),
    }
}

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid positive integer '{s}'"))?;
    if v == 0 {
        return Err("value must be positive (>= 1)".to_string());
    }
    Ok(v)
}

fn parse_mimo2_prefill_chunk(s: &str) -> Result<usize, String> {
    let v: usize = s.trim().parse().map_err(|_| {
        format!("invalid mimo2 prefill chunk size '{s}' (expected an integer in 1..=32)")
    })?;
    let max = loki::engine::mimo2::MAX_MIMO2_PREFILL_CHUNK;
    if v == 0 || v > max {
        return Err(format!(
            "mimo2 prefill chunk size must be in 1..={max}, got {v}"
        ));
    }
    Ok(v)
}

fn parse_max_materialize_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s.trim().parse().map_err(|_| {
        format!("invalid materialization budget '{s}' (expected a non-negative integer in MiB)")
    })?;
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("materialization budget {v} MiB is too large"))
}

fn parse_vram_budget_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid VRAM budget '{s}' (expected a positive integer in MiB)"))?;
    if v == 0 {
        return Err("VRAM budget must be positive (>= 1 MiB)".to_string());
    }
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("VRAM budget {v} MiB is too large"))?;
    Ok(v)
}

fn parse_ram_budget_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid RAM budget '{s}' (expected a positive integer in MiB)"))?;
    if v == 0 {
        return Err(
            "RAM budget must be positive (>= 1 MiB); omit the flag to disable it".to_string(),
        );
    }
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("RAM budget {v} MiB is too large"))?;
    Ok(v)
}

fn parse_moe_host_cache_mib(s: &str) -> Result<u64, String> {
    let v: u64 = s.trim().parse().map_err(|_| {
        format!("invalid MoE host cache size '{s}' (expected a non-negative integer in MiB)")
    })?;
    v.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("MoE host cache size {v} MiB is too large"))?;
    Ok(v)
}

fn parse_prefetch_slots(s: &str) -> Result<u32, String> {
    let v: u32 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid prefetch slots '{s}' (expected 2..=4)"))?;
    if !(2..=4).contains(&v) {
        return Err(format!("prefetch slots must be between 2 and 4, got {v}"));
    }
    Ok(v)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum CliOffloadMode {
    #[default]
    Auto,
    Cpu,
    Gpu,
    #[value(name = "gpu+ram", alias = "gpu-ram")]
    GpuRam,
    #[value(name = "cpu+gpu", alias = "cpu-gpu", alias = "gpu+cpu")]
    CpuGpu,
    #[value(name = "gpu+disk", alias = "gpu-disk")]
    GpuDisk,
    #[value(name = "cpu+disk", alias = "cpu-disk")]
    CpuDisk,
}

impl From<CliOffloadMode> for OffloadMode {
    fn from(value: CliOffloadMode) -> Self {
        match value {
            CliOffloadMode::Auto => OffloadMode::Auto,
            CliOffloadMode::Cpu => OffloadMode::Cpu,
            CliOffloadMode::Gpu => OffloadMode::Gpu,
            CliOffloadMode::GpuRam => OffloadMode::GpuRam,
            CliOffloadMode::CpuGpu => OffloadMode::CpuGpu,
            CliOffloadMode::GpuDisk => OffloadMode::GpuDisk,
            CliOffloadMode::CpuDisk => OffloadMode::CpuDisk,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum CliKvType {
    #[default]
    #[value(name = "f16")]
    F16,
    #[value(name = "int8", alias = "i8", alias = "q8_0")]
    Int8,
}

impl From<CliKvType> for KvCacheType {
    fn from(value: CliKvType) -> Self {
        match value {
            CliKvType::F16 => KvCacheType::F16,
            CliKvType::Int8 => KvCacheType::Int8,
        }
    }
}

#[derive(Clone, Debug)]
struct RuntimeFlags {
    /// Only for commands that go on with what they have read before.
    disk_cache: Option<loki::engine::DiskCache>,
    device: Device,
    gpu_weights: GpuWeightFormat,
    gpu_layers: GpuLayers,
    kv_type: KvCacheType,
    vram_budget_mib: Option<u64>,
    kv_page_dir: Option<PathBuf>,
    kv_pool_mib: Option<u64>,
    kv_page_kib: Option<u32>,
    moe_expert_cache_mib: Option<u64>,
    host_expert_cache_mib: Option<u64>,
    mimo2_prefill_chunk: Option<usize>,
    moe_expert_format: MoeExpertFormat,
    moe_fast_path: MoeFastPath,
    max_materialize_bytes: Option<u64>,
    offload_mode: OffloadMode,
    ram_budget_mib: Option<u64>,
    moe_host_cache_mib: Option<u64>,
    moe_expert_dir: Option<PathBuf>,
    prefetch_slots: u32,
    low_memory: bool,
    spec: SpecArgs,
    /// Optional multimodal `mmproj` vision projector path.
    mmproj: Option<PathBuf>,
    /// Pixels an input image is scaled down to.
    image_max_pixels: Option<u64>,
    /// DeepSeek-V4.1 Engram companion path (explicit or env).
    deepseek_engram_table: Option<PathBuf>,
    deepseek_no_engram: bool,
    deepseek_engram_cache_mib: Option<u64>,
    deepseek_expert_cache_mib: Option<u64>,
    deepseek_prefill_chunk: Option<usize>,
    deepseek_expert_io_threads: usize,
}

fn nonempty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn truthy_env(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

impl RuntimeFlags {
    /// DeepSeek-V4.1 load extras for `path`.
    ///
    /// Ambient Engram environment variables (`LOKI_ENGRAM_TABLE`,
    /// `LOKI_DEEPSEEK_V41_ENGRAM`, `LOKI_NO_ENGRAM`) are honored only for a
    /// DeepSeek-V4.1 main container; for every other architecture they are
    /// ignored silently so e.g. `LOKI_ENGRAM_TABLE` in the environment cannot
    /// break GGUF/HF/Qwen4 loads. An explicit `--engram-table` flag is still
    /// forwarded to the engine for other architectures so the loader rejects
    /// that explicit misuse with a clear error.
    fn deepseek_extras_for(&self, path: &Path) -> loki::engine::DeepSeekLoadExtras {
        let is_deepseek = loki::formats::architecture_of(path).as_deref() == Some("deepseek_v41");
        self.deepseek_extras(is_deepseek)
    }

    fn deepseek_extras(&self, is_deepseek: bool) -> loki::engine::DeepSeekLoadExtras {
        let (engram_table, no_engram) = if is_deepseek {
            let table = self
                .deepseek_engram_table
                .clone()
                .or_else(|| nonempty_env_path("LOKI_ENGRAM_TABLE"))
                .or_else(|| nonempty_env_path("LOKI_DEEPSEEK_V41_ENGRAM"));
            let no_engram = self.deepseek_no_engram || truthy_env("LOKI_NO_ENGRAM");
            (table, no_engram)
        } else {
            (self.deepseek_engram_table.clone(), false)
        };
        loki::engine::DeepSeekLoadExtras {
            engram_table,
            engram_cache_mib: self.deepseek_engram_cache_mib,
            expert_cache_mib: self.deepseek_expert_cache_mib,
            no_engram,
            prefill_chunk: self.deepseek_prefill_chunk,
            expert_io_threads: Some(self.deepseek_expert_io_threads),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum CliMoeExpertFormat {
    #[default]
    Auto,
    Raw,
    F16,
    F32,
    #[value(name = "q8_0")]
    Q8_0,
}

impl From<CliMoeExpertFormat> for MoeExpertFormat {
    fn from(value: CliMoeExpertFormat) -> Self {
        match value {
            CliMoeExpertFormat::Auto => MoeExpertFormat::Auto,
            CliMoeExpertFormat::Raw => MoeExpertFormat::Raw,
            CliMoeExpertFormat::F16 => MoeExpertFormat::F16,
            CliMoeExpertFormat::F32 => MoeExpertFormat::F32,
            CliMoeExpertFormat::Q8_0 => MoeExpertFormat::Q8_0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum CliMoeFastPath {
    #[default]
    Auto,
    Off,
}

impl From<CliMoeFastPath> for MoeFastPath {
    fn from(value: CliMoeFastPath) -> Self {
        match value {
            CliMoeFastPath::Auto => MoeFastPath::Auto,
            CliMoeFastPath::Off => MoeFastPath::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum CliDevice {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum CliSpeculative {
    #[default]
    Default,
    Off,
    Auto,
    Prompt,
    Draft,
    Mtp,
}

impl From<CliSpeculative> for SpeculativeMode {
    fn from(value: CliSpeculative) -> Self {
        match value {
            CliSpeculative::Default => SpeculativeMode::Default,
            CliSpeculative::Off => SpeculativeMode::Off,
            CliSpeculative::Auto => SpeculativeMode::Auto,
            CliSpeculative::Prompt => SpeculativeMode::Prompt,
            CliSpeculative::Draft => SpeculativeMode::Draft,
            CliSpeculative::Mtp => SpeculativeMode::Mtp,
        }
    }
}

/// Resolved speculative-decoding configuration shared by run/serve/chat/bench.
#[derive(Clone, Debug)]
struct SpecArgs {
    mode: SpeculativeMode,
    draft_model: Option<PathBuf>,
    draft_max: usize,
}

impl SpecArgs {
    fn off() -> Self {
        Self {
            mode: SpeculativeMode::Off,
            draft_model: None,
            draft_max: DEFAULT_DRAFT_MAX,
        }
    }
}

/// Validate the global speculative flags and resolve `--draft-model` (path or
/// catalog id) against `models_dir`.
fn resolve_spec(
    mode: CliSpeculative,
    draft_model: Option<&str>,
    draft_max: usize,
    models_dir: &Path,
) -> Result<SpecArgs> {
    if draft_max == 0 || draft_max > SPEC_MAX_DRAFTS {
        bail!("--draft-max must be between 1 and {SPEC_MAX_DRAFTS} (got {draft_max})");
    }
    let mode: SpeculativeMode = mode.into();
    let draft_model = match (mode, draft_model) {
        (SpeculativeMode::Default | SpeculativeMode::Off | SpeculativeMode::Mtp, _) => None,
        (SpeculativeMode::Prompt, Some(_)) => bail!(
            "--draft-model cannot be combined with --speculative prompt; use --speculative auto or draft"
        ),
        (SpeculativeMode::Draft, None) => {
            bail!("--speculative draft requires --draft-model <path|id>")
        }
        (SpeculativeMode::Auto | SpeculativeMode::Draft, Some(arg)) => {
            Some(resolve_model(arg, models_dir)?)
        }
        (SpeculativeMode::Auto | SpeculativeMode::Prompt, None) => None,
    };
    Ok(SpecArgs {
        mode,
        draft_model,
        draft_max,
    })
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum CliGpuWeights {
    #[default]
    Auto,
    F16,
    F32,
    #[value(name = "q8_0")]
    Q8_0,
}

impl From<CliGpuWeights> for GpuWeightFormat {
    fn from(value: CliGpuWeights) -> Self {
        match value {
            CliGpuWeights::Auto => GpuWeightFormat::Auto,
            CliGpuWeights::F16 => GpuWeightFormat::F16,
            CliGpuWeights::F32 => GpuWeightFormat::F32,
            CliGpuWeights::Q8_0 => GpuWeightFormat::Q8_0,
        }
    }
}

impl From<CliDevice> for Device {
    fn from(value: CliDevice) -> Self {
        match value {
            CliDevice::Auto => Device::Auto,
            CliDevice::Cpu => Device::Cpu,
            CliDevice::Gpu => Device::Gpu,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a single completion or chat request.
    Run(RunArgs),
    /// List GPU adapters visible to the wgpu backend.
    Devices(DevicesArgs),
    /// Start the OpenAI/Anthropic/llama.cpp-compatible HTTP server.
    Serve(ServeArgs),
    /// Download a model from Hugging Face: `loki download owner/name:Q4_K_M`.
    Download(download::DownloadArgs),
    /// Show what this computer has to offer and which of your models run on it.
    Doctor(doctor::DoctorArgs),
    /// List the built-in model catalog.
    Models(ModelsArgs),
    /// Print model metadata as JSON after loading/validating the model.
    Info(InfoArgs),
    /// Inspect any supported model file or Hugging Face directory without loading weights.
    Inspect(InspectArgs),
    /// Tokenize text with the model's tokenizer.
    Tokenize(TokenizeArgs),
    /// Start an interactive multi-turn chat session.
    Chat(ChatArgs),
    /// Let the model work in a folder: read, search, change files, calculate, run commands.
    Agent(agent::AgentArgs),
    /// Start Claude Code, Codex, OpenCode or another program with a model of this computer.
    Launch(launch::LaunchArgs),
    /// What Loki knows about the project you are in: its map, definitions, notes and changes.
    /// Needs no model.
    Project(project::ProjectArgs),
    /// Give this knowledge to other programs, as a server for the Model Context Protocol on
    /// the standard streams.
    Mcp(project::Place),
    /// Benchmark prompt prefill and token decode throughput.
    Bench(BenchArgs),
    /// Measure what tools, skills and checks change for a model.
    Quality(quality::QualityArgs),
    /// Re-quantize a GGUF model to another quantization type.
    Quantize(QuantizeArgs),
    /// Convert a SafeTensors or PyTorch .bin checkpoint, split GGUF shard set, canonical Qwen4 legacy v3 .ninfer container (or Hugging Face directory) to a single GGUF file.
    Convert(ConvertArgs),
}

#[derive(Args, Debug, Clone, Default)]
struct SamplingArgs {
    /// Maximum number of tokens to generate.
    #[arg(long = "max-tokens", alias = "max-new", default_value_t = 512)]
    max_tokens: usize,
    /// Sampling temperature (0 = greedy).
    #[arg(long)]
    temperature: Option<f32>,
    /// Nucleus sampling threshold.
    #[arg(long)]
    top_p: Option<f32>,
    /// Top-k sampling (0 disables).
    #[arg(long)]
    top_k: Option<usize>,
    /// Min-p sampling threshold.
    #[arg(long)]
    min_p: Option<f32>,
    /// Repetition penalty (1.0 disables).
    #[arg(long)]
    repetition_penalty: Option<f32>,
    /// OpenAI-style frequency penalty.
    #[arg(long)]
    frequency_penalty: Option<f32>,
    /// OpenAI-style presence penalty.
    #[arg(long)]
    presence_penalty: Option<f32>,
    /// RNG seed for reproducible sampling.
    #[arg(long)]
    seed: Option<u64>,
    /// Stop string (repeatable).
    #[arg(long = "stop")]
    stop: Vec<String>,
    /// Equivalent to --temperature 0.
    #[arg(long)]
    greedy: bool,
    /// Ignore the model's own EOS token.
    #[arg(long)]
    ignore_eos: bool,
}

impl SamplingArgs {
    fn to_params(&self) -> Result<SamplingParams> {
        let mut p = SamplingParams::default();
        p.max_tokens = self.max_tokens;
        if let Some(v) = self.temperature {
            p.temperature = v;
        }
        if let Some(v) = self.top_p {
            p.top_p = v;
        }
        if let Some(v) = self.top_k {
            p.top_k = v;
        }
        if let Some(v) = self.min_p {
            p.min_p = v;
        }
        if let Some(v) = self.repetition_penalty {
            p.repetition_penalty = v;
        }
        if let Some(v) = self.frequency_penalty {
            p.frequency_penalty = v;
        }
        if let Some(v) = self.presence_penalty {
            p.presence_penalty = v;
        }
        if self.greedy {
            p.temperature = 0.0;
        }
        p.seed = self.seed;
        p.stop = self.stop.clone();
        p.ignore_eos = self.ignore_eos;
        p.validate()?;
        Ok(p)
    }
}

#[derive(Args, Debug)]
struct RunArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin), Hugging Face model directory, or file name inside the models directory. A repository on Hugging Face (owner/name:Q4_K_M) or a catalog id (see `loki models`) is downloaded first if it is not there.
    model: String,
    /// What to ask the model. It gets the question as a chat message.
    #[arg(conflicts_with_all = ["prompt", "messages"])]
    question: Option<String>,
    /// Text that the model continues as it is, without its chat template (or the
    /// user message when --system or --chat-template is used).
    #[arg(long)]
    prompt: Option<String>,
    /// JSON array of chat messages: [{"role":"user","content":"..."}].
    #[arg(long)]
    messages: Option<String>,
    /// Optional system prompt; makes the request a chat request.
    #[arg(long)]
    system: Option<String>,
    /// Override the embedded chat template with a Jinja file.
    #[arg(long = "chat-template", alias = "template")]
    chat_template: Option<PathBuf>,
    /// Longest context in tokens. Default: all that the model was trained for (up to
    /// 1M) where the memory for it can grow with the conversation, else as much as
    /// fits into spare memory, at least 8192. See docs/LONG_CONTEXT.md.
    #[arg(long = "ctx-size", alias = "max-context")]
    ctx_size: Option<usize>,
    /// Disable thinking mode for chat templates that support it.
    #[arg(long)]
    no_thinking: bool,
    /// Enable thinking mode explicitly (default follows the chat template).
    #[arg(long, conflicts_with = "no_thinking")]
    thinking: bool,
    /// Do not split  reasoning from content (raw output).
    #[arg(long)]
    raw: bool,
    /// Image files (PNG/JPEG) for a multimodal prompt; one per U+FFFC
    /// placeholder (placeholders are prepended when the prompt has none).
    #[arg(long = "image", value_name = "PATH")]
    image: Vec<PathBuf>,
    #[command(flatten)]
    sampling: SamplingArgs,
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin), Hugging Face model directory, or file name inside the models directory. A repository on Hugging Face (owner/name:Q4_K_M) or a catalog id (see `loki models`) is downloaded first if it is not there.
    /// Without it, the model that was used last; if there is none, choose one on the page.
    model: Option<String>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Longest context in tokens. Default: all that the model was trained for (up to
    /// 1M) where the memory for it can grow with the conversation, else as much as
    /// fits into spare memory, at least 8192. See docs/LONG_CONTEXT.md.
    #[arg(long = "ctx-size", alias = "max-context")]
    ctx_size: Option<usize>,
    /// Require this API key (Authorization: Bearer / x-api-key).
    #[arg(long, env = "LOKI_API_KEY")]
    api_key: Option<String>,
    /// Public model id (defaults to general.name in the GGUF).
    #[arg(long = "model-id", alias = "alias")]
    model_alias: Option<String>,
    /// Concurrent request slots; each keeps a conversation in a KV cache of its own.
    /// Without it, as many as leave every layer on the GPU, up to 6; 2 for models with
    /// experts, whose cache would shrink.
    #[arg(long, alias = "slots")]
    max_concurrency: Option<usize>,
    /// Directory for automatic persistent per-slot prompt KV caches across server restarts.
    #[arg(long = "prompt-cache-dir", env = "LOKI_PROMPT_CACHE_DIR")]
    prompt_cache_dir: Option<PathBuf>,
    /// Main memory in MiB for conversations that had to leave their slot, so that many agents can take turns without reading their prompts again. 0 keeps none. Default: a quarter of the memory that is free, at most 16 GiB.
    #[arg(long, value_name = "MIB", env = "LOKI_PARKING_MIB")]
    parking_mib: Option<u64>,
    /// Directory for manual slot snapshots saved/restored via POST /slots/{id}?action=save|restore.
    #[arg(long = "slot-save-path", env = "LOKI_SLOT_SAVE_PATH")]
    slot_save_path: Option<PathBuf>,
    /// Open the chat page in the default browser.
    #[arg(long)]
    open: bool,
    /// Requests that may wait for a slot; further ones are told to retry later.
    #[arg(long, value_name = "N", default_value_t = serve::DEFAULT_MAX_QUEUE)]
    max_queue: usize,
    /// Largest accepted request body in MiB, images included.
    #[arg(long, value_name = "MIB", default_value_t = serve::DEFAULT_MAX_BODY_MIB)]
    max_body_mib: usize,
    /// Host names that browsers may use to reach the server without an API key, separated by commas. Addresses and local names always work; `*` allows any.
    #[arg(long, value_name = "NAMES", value_delimiter = ',')]
    allowed_hosts: Vec<String>,
    /// Let the model work on the files of this folder, from the chat page and /v1/agent. It asks before changes and commands. Without it every chat has files of its own.
    #[arg(long, value_name = "DIR")]
    workspace: Option<PathBuf>,
    #[command(flatten)]
    tools: agent::ToolArgs,
}

#[derive(Args, Debug)]
struct ModelsArgs {
    /// Print machine-readable JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct DevicesArgs {
    /// Print machine-readable JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct InfoArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin) or Hugging Face model directory, catalog id, or file name inside the models directory.
    model: String,
}

#[derive(Args, Debug)]
struct InspectArgs {
    /// Model file (GGUF, split GGUF shard, SafeTensors, PyTorch .bin, legacy v3 .ninfer, legacy GGML, ONNX) or Hugging Face / split-GGUF model directory.
    model: String,
    /// Print the inspection report as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct ConvertArgs {
    /// Source model: SafeTensors or PyTorch .bin file, split GGUF shard/directory, Qwen4 legacy v3 .ninfer container, or a Hugging Face model directory.
    model: String,
    /// Output GGUF path.
    #[arg(long, short = 'o', value_name = "PATH")]
    output: PathBuf,
    /// Output container format (only `gguf` is supported).
    #[arg(long, default_value = "gguf", value_name = "FORMAT")]
    to: String,
    /// Tensor encoding: copy (default, byte-identical), f32, f16, bf16, q8_0, q4_0, q4_k, ... or a mixed recipe (q4_k_m, q5_k_m, ...). Tensors whose row length is not divisible by the target block size fall back to f32.
    #[arg(long, default_value = "copy", value_name = "QUANT")]
    quant: String,
    /// Overwrite an existing output file (the old file is removed only after the temporary output is complete).
    #[arg(long)]
    force: bool,
}

#[derive(Args, Debug)]
struct TokenizeArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin) or Hugging Face model directory, catalog id, or file name inside the models directory.
    model: String,
    /// Text to tokenize (reads stdin when omitted).
    text: Option<String>,
    /// Do not recognize special tokens in the text.
    #[arg(long)]
    no_parse_special: bool,
    /// Prepend the BOS token.
    #[arg(long)]
    add_bos: bool,
    /// Print token ids and their text pieces.
    #[arg(long)]
    pieces: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct ChatArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin), Hugging Face model directory, or file name inside the models directory. A repository on Hugging Face (owner/name:Q4_K_M) or a catalog id (see `loki models`) is downloaded first if it is not there.
    model: String,
    #[arg(long)]
    system: Option<String>,
    #[arg(long = "ctx-size", alias = "max-context")]
    ctx_size: Option<usize>,
    #[arg(long)]
    no_thinking: bool,
    /// Enable thinking mode explicitly (default follows the chat template).
    #[arg(long, conflicts_with = "no_thinking")]
    thinking: bool,
    #[command(flatten)]
    sampling: SamplingArgs,
}

#[derive(Args, Debug)]
struct BenchArgs {
    /// Model file (GGUF, SafeTensors, PyTorch .bin), Hugging Face model directory, or file name inside the models directory. A repository on Hugging Face (owner/name:Q4_K_M) or a catalog id (see `loki models`) is downloaded first if it is not there.
    model: String,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Use N tokens of built-in text (prose, code, tables) as the prompt; every run begins at
    /// another place of it, and more than about 1700 tokens repeat it.
    #[arg(long, value_name = "N", conflicts_with_all = ["prompt", "messages", "system"])]
    prompt_tokens: Option<usize>,
    /// JSON array of chat messages: [{"role":"user","content":"..."}]; makes the benchmark a chat request.
    #[arg(long)]
    messages: Option<String>,
    /// Optional system prompt; makes the request a chat request.
    #[arg(long)]
    system: Option<String>,
    /// Disable thinking mode for chat templates that support it.
    #[arg(long)]
    no_thinking: bool,
    /// Enable thinking mode explicitly (default follows the chat template).
    #[arg(long, conflicts_with = "no_thinking")]
    thinking: bool,
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    #[arg(long, alias = "max-context")]
    ctx_size: Option<usize>,
    #[arg(long, default_value_t = 1)]
    runs: usize,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct QuantizeArgs {
    /// Model file path, catalog id, or file name inside the models directory.
    model: String,
    /// Target GGML type or mixed recipe. Types: q8_0, q4_k, q4_0, iq4_xs, mxfp4, nvfp4, tq2_0, q1_0, f16, f32, etc. Recipes: q4_k_m, q4_k_s, q5_k_m, q5_k_s, q3_k_m, q3_k_s.
    #[arg(long = "to", alias = "type", value_name = "TYPE_OR_RECIPE")]
    to: String,
    /// Optional fallback GGML type for matrices whose rows are incompatible with the selected target/recipe type (live type name, not a recipe; e.g. q5_0 or q8_0).
    #[arg(long, value_name = "TYPE")]
    fallback: Option<String>,
    /// Output GGUF path (default: <input stem>-<target>.gguf beside the input).
    #[arg(long, short = 'o', value_name = "PATH")]
    output: Option<PathBuf>,
    /// Overwrite an existing output file.
    #[arg(long)]
    force: bool,
}

fn all_ggml_types() -> Vec<GgmlType> {
    let mut types = Vec::new();
    for id in 0u32..=42 {
        if let Ok(ty) = GgmlType::from_u32(id) {
            types.push(ty);
        }
    }
    if let Ok(ty) = GgmlType::from_u32(143) {
        types.push(ty);
    }
    types
}

fn parse_quant_type(spec: &str) -> Result<GgmlType> {
    let normalized = spec.trim().to_ascii_lowercase().replace('-', "_");
    let all = all_ggml_types();
    for &ty in &all {
        if ty.name().to_ascii_lowercase() == normalized {
            if !ty.is_supported() {
                bail!(
                    "quantization target '{}' ({}) is a removed legacy GGML type and cannot be produced",
                    spec,
                    ty.name()
                );
            }
            return Ok(ty);
        }
    }
    let mut valid = Vec::new();
    for &ty in &all {
        if ty.is_supported() {
            valid.push(ty.name().to_ascii_lowercase());
        }
    }
    let valid_recipes: Vec<&str> = QuantRecipe::ALL.iter().map(|r| r.name()).collect();
    bail!(
        "unknown quantization target '{}'. Valid targets: {}; recipes: {} (case-insensitive; hyphens accepted in place of underscores)",
        spec,
        valid.join(", "),
        valid_recipes.join(", ")
    )
}

fn parse_quant_target(spec: &str) -> Result<QuantTarget> {
    if let Some(recipe) = QuantRecipe::parse(spec) {
        return Ok(QuantTarget::Recipe(recipe));
    }
    parse_quant_type(spec).map(QuantTarget::Single)
}

fn parse_fallback_type(spec: &str) -> Result<GgmlType> {
    if QuantRecipe::parse(spec).is_some() {
        bail!(
            "invalid --fallback '{}': expected a single live GGML type, not a recipe (e.g. q5_0, q4_0, q8_0)",
            spec
        );
    }
    parse_quant_type(spec).map_err(|e| anyhow::anyhow!("invalid --fallback '{}': {e}", spec))
}

fn validate_quantize_selection(target: QuantTarget, fallback: Option<GgmlType>) -> Result<()> {
    if let (QuantTarget::Single(ty), Some(fb)) = (target, fallback) {
        if ty == fb {
            bail!(
                "invalid --fallback: {} is the same as the single target type; omit --fallback",
                fb.name()
            );
        }
    }
    Ok(())
}

fn default_quant_output(input: &Path, target: QuantTarget) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let filename = format!("{}-{}.gguf", stem, target.name().to_ascii_lowercase());
    match input.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
        _ => PathBuf::from(filename),
    }
}

fn is_slow_bruteforce_target(target: GgmlType) -> bool {
    matches!(
        target,
        GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ3_XXS
            | GgmlType::IQ1_S
            | GgmlType::IQ3_S
            | GgmlType::IQ2_S
            | GgmlType::IQ1_M
            | GgmlType::TQ1_0
            | GgmlType::TQ2_0
            | GgmlType::PTQ1_0
    )
}

fn resolve_model(arg: &str, models_dir: &Path) -> Result<PathBuf> {
    let direct = PathBuf::from(arg);
    if direct.is_file() || direct.is_dir() {
        return Ok(direct);
    }
    if let Some(entry) = registry::find(arg) {
        let p = registry::model_path(models_dir, entry);
        if p.is_file() || p.is_dir() {
            return Ok(p);
        }
        bail!(
            "catalog model '{}' is not downloaded yet; run `loki download {}` (expected {})",
            entry.id,
            entry.id,
            p.display()
        );
    }
    let in_dir = models_dir.join(arg);
    if in_dir.is_file() || in_dir.is_dir() {
        return Ok(in_dir);
    }
    if let Some(spec) = registry::hub::RepoSpec::parse(arg) {
        if let Some(path) = registry::hub::find_local(&spec, models_dir) {
            return Ok(path);
        }
        bail!("{spec} is not downloaded yet; run `loki download {spec}`");
    }
    bail!(
        "model '{arg}' not found: it is neither a file or folder, nor a repository like owner/name, nor an id from `loki models`"
    )
}

fn load_model(path: &Path, ctx: Option<usize>, rt: RuntimeFlags, announce: bool) -> Result<Engine> {
    if announce {
        eprintln!("Loading {} ...", path.display());
    }
    let t = Instant::now();
    let extras = rt.deepseek_extras_for(path);
    let engine = Engine::load_with_engram(
        path,
        EngineOptions {
            context_size: ctx,
            device: rt.device,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: rt.gpu_weights,
            gpu_layers: rt.gpu_layers,
            kv_type: rt.kv_type,
            vram_budget_mib: rt.vram_budget_mib,
            speculative: rt.spec.mode,
            draft_model: rt.spec.draft_model.clone(),
            mmproj: rt.mmproj.clone(),
            image_max_pixels: rt.image_max_pixels,
            draft_max: rt.spec.draft_max,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: rt.disk_cache.clone(),
            kv_page_dir: rt.kv_page_dir.clone(),
            kv_pool_mib: rt.kv_pool_mib,
            kv_page_kib: rt.kv_page_kib,
            moe_expert_cache_mib: rt.moe_expert_cache_mib,
            host_expert_cache_mib: rt.host_expert_cache_mib,
            mimo2_prefill_chunk: rt.mimo2_prefill_chunk,
            moe_expert_format: rt.moe_expert_format,
            moe_fast_path: rt.moe_fast_path,
            max_materialize_bytes: rt.max_materialize_bytes,
            offload_mode: rt.offload_mode,
            ram_budget_mib: rt.ram_budget_mib,
            moe_host_cache_mib: rt.moe_host_cache_mib,
            moe_expert_dir: rt.moe_expert_dir.clone(),
            prefetch_slots: rt.prefetch_slots,
            low_memory: rt.low_memory,
        },
        &extras,
    )
    .with_context(|| format!("failed to load {}", path.display()))?;
    for warning in &engine.info().warnings {
        eprintln!("warning: {warning}");
    }
    if announce {
        let info = engine.info();
        let mut extra = format!(", speculative {}", info.speculative);
        if let Some(draft) = &info.draft_model {
            extra.push_str(&format!(" (draft {draft}, max {} drafts)", info.draft_max));
        }
        eprintln!(
            "Loaded {} ({}) in {:.2}s: {} params, {} layers, vocab {}, context capacity {}, kv cache {}, backend {}{}",
            info.name,
            info.architecture,
            t.elapsed().as_secs_f64(),
            format_params(info.n_params),
            info.n_layer,
            info.n_vocab,
            info.context_capacity,
            registry::format_bytes(info.kv_cache_bytes as u64),
            info.backend,
            extra
        );
    }
    Ok(engine)
}

fn format_params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

fn print_stats(stats: &GenerationStats) {
    let prompt_tps = if stats.prompt_ms > 0.0 {
        stats.prompt_tokens as f64 * 1000.0 / stats.prompt_ms
    } else {
        0.0
    };
    let mut line = format!(
        "[prompt {} tok ({} cached), {:.1} tok/s, {:.1} ms | decode {} tok, {:.2} tok/s, {:.1} ms | finish: {}, seed: {}",
        stats.prompt_tokens,
        stats.cached_prompt_tokens,
        prompt_tps,
        stats.prompt_ms,
        stats.completion_tokens,
        stats.tokens_per_second,
        stats.decode_ms,
        stats.finish_reason,
        stats.seed
    );
    if stats.speculative_rounds > 0 {
        let ratio = if stats.draft_tokens_offered > 0 {
            100.0 * stats.draft_tokens_accepted as f64 / stats.draft_tokens_offered as f64
        } else {
            0.0
        };
        line.push_str(&format!(
            " | spec: {} rounds, {}/{} drafts accepted ({:.1}%)",
            stats.speculative_rounds,
            stats.draft_tokens_accepted,
            stats.draft_tokens_offered,
            ratio
        ));
    }
    line.push(']');
    eprintln!("{line}");
}

/// Print the thoughts to stderr and the answer to stdout. `chat` if the prompt ends with
/// the head of an answer.
fn generate_streaming(
    engine: &Engine,
    req: &GenerateRequest,
    images: &[Vec<u8>],
    chat: bool,
) -> Result<GenerationOutput> {
    let architecture = &engine.info().architecture;
    let mut splitter = (chat && req.parse_reasoning)
        .then(|| serve::AnswerSplitter::new(architecture))
        .flatten();
    let split = splitter.is_some();
    let (mut thoughts, mut answer) = (String::new(), String::new());
    let mut show = |text: &str, reasoning: bool| {
        if text.is_empty() {
            return;
        }
        if reasoning {
            eprint!("{text}");
            let _ = io::stderr().flush();
            thoughts.push_str(text);
        } else {
            if answer.is_empty() && !thoughts.is_empty() && !thoughts.ends_with('\n') {
                eprintln!();
            }
            print!("{text}");
            let _ = io::stdout().flush();
            answer.push_str(text);
        }
    };
    let mut on_event = |ev: StreamEvent| match (ev, &mut splitter) {
        (StreamEvent::Delta { text, .. }, Some(splitter)) => {
            for (text, reasoning) in splitter.feed(&text) {
                show(&text, reasoning);
            }
        }
        (StreamEvent::Delta { text, reasoning }, None) => show(&text, reasoning),
        (StreamEvent::TokenLogprob(_) | StreamEvent::Done(_), _) => {}
    };
    let mut output = if images.is_empty() {
        engine.generate(req, None, &mut on_event)
    } else {
        engine.generate_with_images(req, images, None, &mut on_event)
    }
    .context("generation failed")?;
    for (text, reasoning) in splitter
        .map(serve::AnswerSplitter::finish)
        .into_iter()
        .flatten()
    {
        show(&text, reasoning);
    }
    if !answer.is_empty() && !answer.ends_with('\n') {
        println!();
    }
    if answer.is_empty() && !thoughts.is_empty() && !thoughts.ends_with('\n') {
        eprintln!();
    }
    if split {
        (output.reasoning, output.content) = (thoughts, answer);
    }
    Ok(output)
}

fn cmd_run(args: RunArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    if args.question.is_none() && args.prompt.is_none() && args.messages.is_none() {
        bail!("what should the model answer? For example: loki run MODEL \"Why is the sky blue?\"");
    }
    let path = resolve_model(&args.model, models_dir)?;
    let engine = load_model(&path, args.ctx_size, rt, true)?;
    let params = args.sampling.to_params()?;
    let images: Vec<Vec<u8>> = args
        .image
        .iter()
        .map(|p| std::fs::read(p).with_context(|| format!("failed to read image {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    if !images.is_empty() && !engine.has_vision() {
        bail!("--image requires a vision tower: pass --mmproj PATH (or set LOKI_MMPROJ) for a supported vision model");
    }
    let sentinels = || loki::engine::IMAGE_PLACEHOLDER.repeat(images.len());

    let template = match &args.chat_template {
        Some(p) => Some(
            std::fs::read_to_string(p)
                .with_context(|| format!("failed to read chat template {}", p.display()))?,
        ),
        None => None,
    };
    let chat_opts = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: if args.no_thinking {
            Some(false)
        } else if args.thinking {
            Some(true)
        } else {
            None
        },
        template,
        tools: None,
        extra: None,
    };

    let chat = args.messages.is_some()
        || args.question.is_some()
        || args.system.is_some()
        || args.chat_template.is_some();
    let (prompt, starts_in_reasoning) = if let Some(messages_json) = &args.messages {
        let mut msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
            .context("--messages must be a JSON array of {role, content} objects")?;
        if let Some(system) = &args.system {
            if !system.is_empty() {
                msgs.insert(0, ChatMessage::new("system", system.clone()));
            }
        }
        if !images.is_empty() {
            if let Some(user) = msgs.iter_mut().rev().find(|m| m.role == "user") {
                if loki::engine::VisionRuntime::placeholder_count(&user.content) == 0 {
                    user.content = format!("{}{}", sentinels(), user.content);
                }
            }
        }
        let rendered = engine.render_chat_for_generation(&msgs, &chat_opts)?;
        (rendered.prompt, rendered.starts_in_reasoning)
    } else if let Some(prompt) = args.question.as_ref().or(args.prompt.as_ref()) {
        if chat {
            let mut msgs = Vec::new();
            if let Some(system) = &args.system {
                if !system.is_empty() {
                    msgs.push(ChatMessage::new("system", system.clone()));
                }
            }
            let content = if !images.is_empty()
                && loki::engine::VisionRuntime::placeholder_count(prompt) == 0
            {
                format!("{}{}", sentinels(), prompt)
            } else {
                prompt.clone()
            };
            msgs.push(ChatMessage::new("user", content));
            let rendered = engine.render_chat_for_generation(&msgs, &chat_opts)?;
            (rendered.prompt, rendered.starts_in_reasoning)
        } else {
            // A raw completion prompt is not a chat header, even if it ends
            // with a literal `<think>` string.
            let prompt = if !images.is_empty()
                && loki::engine::VisionRuntime::placeholder_count(prompt) == 0
            {
                format!("{}{}", sentinels(), prompt)
            } else {
                prompt.clone()
            };
            (prompt, false)
        }
    } else {
        unreachable!("checked above");
    };

    let req = GenerateRequest {
        beginnings: Vec::new(),
        prompt,
        prompt_tokens: None,
        params,
        parse_reasoning: !args.raw,
        starts_in_reasoning: starts_in_reasoning && !args.raw,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    };
    let output = generate_streaming(&engine, &req, &images, chat)?;
    print_stats(&output.stats);
    Ok(())
}

async fn cmd_serve(args: ServeArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    serve::serve(server_config(args, models_dir, rt)?).await
}

/// The options of `loki serve` as they are without any argument.
fn serve_args(args: &[String]) -> Result<ServeArgs> {
    let command = ServeArgs::augment_args(clap::Command::new("serve").no_binary_name(true));
    let matches = command.try_get_matches_from(args)?;
    Ok(ServeArgs::from_arg_matches(&matches)?)
}

fn server_config(args: ServeArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<ServerConfig> {
    // Without a model the server takes the last one, or lets the user choose on its page.
    let path = match &args.model {
        Some(model) => resolve_model(model, models_dir)?,
        None => PathBuf::new(),
    };
    let deepseek = rt.deepseek_extras_for(&path);
    let settings_file = args.tools.settings_file();
    let agent = args.tools.config(args.workspace)?;
    Ok(ServerConfig {
        agent,
        deepseek_if_chosen: rt.deepseek_extras(true),
        models_dir: Some(models_dir.to_owned()),
        settings_file,
        host: args.host,
        port: args.port,
        model_path: path,
        model_alias: args.model_alias,
        context_size: args.ctx_size,
        api_key: args.api_key,
        max_concurrency: args.max_concurrency.map_or(0, |slots| slots.max(1)),
        device: rt.device,
        gpu_weights: rt.gpu_weights,
        gpu_layers: rt.gpu_layers,
        kv_type: rt.kv_type,
        vram_budget_mib: rt.vram_budget_mib,
        speculative: rt.spec.mode,
        draft_model: rt.spec.draft_model.clone(),
        mmproj: rt.mmproj.clone(),
        image_max_pixels: rt.image_max_pixels,
        draft_max: rt.spec.draft_max,
        prompt_cache_dir: args.prompt_cache_dir,
        parking_mib: args.parking_mib,
        disk_cache: args.tools.disk_cache(),
        slot_save_path: args.slot_save_path,
        kv_page_dir: rt.kv_page_dir,
        kv_pool_mib: rt.kv_pool_mib,
        kv_page_kib: rt.kv_page_kib,
        moe_expert_cache_mib: rt.moe_expert_cache_mib,
        host_expert_cache_mib: rt.host_expert_cache_mib,
        mimo2_prefill_chunk: rt.mimo2_prefill_chunk,
        moe_expert_format: rt.moe_expert_format,
        moe_fast_path: rt.moe_fast_path,
        max_materialize_bytes: rt.max_materialize_bytes,
        offload_mode: rt.offload_mode,
        ram_budget_mib: rt.ram_budget_mib,
        moe_host_cache_mib: rt.moe_host_cache_mib,
        moe_expert_dir: rt.moe_expert_dir.clone(),
        prefetch_slots: rt.prefetch_slots,
        low_memory: rt.low_memory,
        deepseek,
        max_queue: args.max_queue,
        max_body_mib: args.max_body_mib.max(1),
        allowed_hosts: args.allowed_hosts,
        open_browser: args.open,
    })
}

fn cmd_models(args: ModelsArgs, models_dir: &Path) -> Result<()> {
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&registry::catalog_json())?
        );
        return Ok(());
    }
    println!(
        "{:<28} {:<8} {:<7} {:>10} {:>7}  {:<9} {}",
        "ID", "ARCH", "QUANT", "SIZE", "CTX", "INSTALLED", "DESCRIPTION"
    );
    for entry in registry::catalog() {
        let installed = registry::model_path(models_dir, entry).is_file();
        println!(
            "{:<28} {:<8} {:<7} {:>10} {:>7}  {:<9} {}",
            entry.id,
            entry.architecture,
            entry.quantization,
            registry::format_bytes(entry.size_bytes),
            entry.context_length,
            if installed { "yes" } else { "no" },
            entry.description
        );
    }
    Ok(())
}

fn cmd_devices(args: DevicesArgs) -> Result<()> {
    let adapters = loki::engine::gpu::list_adapters();
    if args.json {
        println!("{}", serde_json::to_string_pretty(&adapters)?);
    } else if adapters.is_empty() {
        println!("No GPU adapters detected; Loki will use the CPU backend.");
    } else {
        for a in adapters {
            println!(
                "{} | {} | {} | vendor {:#06x} device {:#06x} | {} {}",
                a.name, a.backend, a.device_type, a.vendor, a.device, a.driver, a.driver_info
            );
        }
    }
    Ok(())
}

fn cmd_inspect(args: InspectArgs, models_dir: &Path) -> Result<()> {
    let path = resolve_model(&args.model, models_dir)?;
    let report = loki::formats::inspect(&path)
        .with_context(|| format!("failed to inspect {}", path.display()))?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    let container = if report.container != report.format {
        format!(" ({})", report.container)
    } else {
        String::new()
    };
    println!("Format: {}{container}", report.format);
    println!("Path: {}", report.path);
    if let Some(arch) = &report.architecture {
        println!("Architecture: {arch}");
    }
    if let Some(name) = &report.name {
        println!("Name: {name}");
    }
    println!(
        "Tensors: {} ({} params, {} bytes)",
        report.tensor_count,
        format_params(report.total_params),
        report.total_tensor_bytes
    );
    if !report.dtypes.is_empty() {
        let dtypes: Vec<String> = report
            .dtypes
            .iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        println!("Dtypes: {}", dtypes.join(", "));
    }
    if !report.shards.is_empty() {
        let shards: Vec<String> = report
            .shards
            .iter()
            .map(|s| format!("{} ({} bytes, {} tensors)", s.file, s.bytes, s.tensors))
            .collect();
        println!("Shards: {}", shards.join("; "));
    }
    if !report.resources.is_empty() {
        println!("Resources: {}", report.resources.join(", "));
    }
    if let Some(v) = &report.vision {
        println!(
            "Vision: projector={} supported={} hidden={} layers={} heads={}x{} patch={}x{} image={} merge={} text_hidden={} projector_hidden={} tensors={} bytes={}",
            v.projector_type,
            if v.supported { "yes" } else { "no" },
            v.hidden_size,
            v.num_hidden_layers,
            v.num_attention_heads,
            v.head_dim,
            v.patch_size,
            v.temporal_patch_size,
            v.image_size,
            v.spatial_merge_size,
            v.text_hidden_size,
            v.projector_hidden_size,
            v.tensor_count,
            v.tensor_bytes
        );
    }
    println!("Loadable: {}", if report.loadable { "yes" } else { "no" });
    if let Some(hint) = &report.hint {
        println!("Hint: {hint}");
    }
    for warning in &report.warnings {
        println!("Warning: {warning}");
    }
    Ok(())
}

fn cmd_convert(args: ConvertArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    let started = Instant::now();
    if !args.to.eq_ignore_ascii_case("gguf") {
        bail!(
            "unsupported --to '{}': only 'gguf' output is supported",
            args.to
        );
    }
    let quant = loki::formats::ConvertQuant::parse(&args.quant)
        .with_context(|| format!("invalid --quant '{}'", args.quant))?;
    let input = resolve_model(&args.model, models_dir)?;
    let output = args.output.clone();
    eprintln!(
        "Converting {} -> {} (quant: {})",
        input.display(),
        output.display(),
        quant.name()
    );
    let opts = loki::formats::ConvertOptions {
        quant,
        force: args.force,
        max_materialize_bytes: rt
            .max_materialize_bytes
            .unwrap_or_else(|| loki::formats::memory::default_materialize_bytes(rt.low_memory)),
    };
    let report = loki::formats::convert_to_gguf(&input, &output, &opts)
        .with_context(|| format!("failed to convert {}", input.display()))?;
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    for f in &report.fallback {
        eprintln!(
            "fallback: {} requested {} -> {} ({})",
            f.name, f.requested, f.actual, f.reason
        );
    }
    let elapsed = started.elapsed();
    eprintln!(
        "Done in {:.2}s: {} tensors ({} copied, {} converted, {} fallback), input {} ({}) -> GGUF {:.1}% of source size, {} tensor bytes",
        elapsed.as_secs_f64(),
        report.tensor_count,
        report.copied_tensors,
        report.converted_tensors,
        report.fallback.len(),
        registry::format_bytes(report.source_bytes),
        report.input_format.as_str(),
        if report.source_bytes > 0 {
            report.output_bytes as f64 / report.source_bytes as f64 * 100.0
        } else {
            0.0
        },
        registry::format_bytes(report.tensor_bytes)
    );
    eprintln!("Wrote {}", report.output.display());
    Ok(())
}

/// CPU-only runtime used by `info`/`tokenize` validation loads. GPU-only
/// budget/cache/format flags are cleared so `loki --vram-budget-mib ... info
/// model` (or `--moe-expert-cache-mib`) does not fail the CPU-only engine
/// option validation; the wgpu layout is reported by `run`/`serve` (and the
/// `ModelInfo` returned by `Engine::load`), not by this header/metadata probe.
fn cpu_validation_runtime(mut rt: RuntimeFlags) -> RuntimeFlags {
    rt.device = Device::Cpu;
    rt.gpu_layers = GpuLayers::Fixed(0);
    rt.gpu_weights = GpuWeightFormat::F16;
    rt.vram_budget_mib = None;
    rt.moe_expert_cache_mib = None;
    rt.host_expert_cache_mib = None;
    rt.mimo2_prefill_chunk = None;
    // standard MoE host tier flags are cleared below
    rt.moe_expert_format = MoeExpertFormat::Auto;
    rt.moe_fast_path = MoeFastPath::Auto;
    rt.kv_page_dir = None;
    rt.kv_pool_mib = None;
    rt.kv_page_kib = None;
    rt.offload_mode = OffloadMode::Auto;
    rt.ram_budget_mib = None;
    rt.moe_host_cache_mib = None;
    rt.moe_expert_dir = None;
    rt.prefetch_slots = 0;
    // Keep `low_memory`: it is a CLI-level budget profile, not a GPU-only flag.
    rt.spec = SpecArgs::off();
    rt
}

fn cmd_info(args: InfoArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    let path = resolve_model(&args.model, models_dir)?;
    // Load with a 1-token cache just to validate weights; report the context
    // that `run`/`serve` use by default.
    let kv_type = rt.kv_type;
    let cpu_rt = cpu_validation_runtime(rt);
    let engine = load_model(&path, Some(1), cpu_rt, false)?;
    let mut info = engine.info().clone();
    (info.context_capacity, info.context_reserved) = engine.default_context();
    info.kv_cache_bytes = engine
        .kv_cache_bytes_at(info.context_reserved, kv_type)
        .context("KV cache size overflow")?;
    println!("{}", serde_json::to_string_pretty(&info)?);
    Ok(())
}

fn cmd_tokenize(args: TokenizeArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    let path = resolve_model(&args.model, models_dir)?;
    let cpu_rt = cpu_validation_runtime(rt);
    let engine = load_model(&path, Some(1), cpu_rt, false)?;
    let text = match args.text {
        Some(t) => t,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };
    let tok = engine.tokenizer();
    let ids = tok.encode_with_flags(&text, !args.no_parse_special, args.add_bos, false);
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({"tokens": ids}))?
        );
    } else if args.pieces {
        for id in ids {
            println!("{}\t{}", id, tok.token(id).unwrap_or(""));
        }
    } else {
        let s: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        println!("{}", s.join(" "));
    }
    Ok(())
}

fn cmd_chat(args: ChatArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    let path = resolve_model(&args.model, models_dir)?;
    let engine = load_model(&path, args.ctx_size, rt, true)?;
    let params = args.sampling.to_params()?;
    let opts = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: if args.no_thinking {
            Some(false)
        } else if args.thinking {
            Some(true)
        } else {
            None
        },
        ..ChatOptions::default()
    };
    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(system) = &args.system {
        if !system.is_empty() {
            messages.push(ChatMessage::new("system", system.clone()));
        }
    }
    eprintln!("Enter a message (/clear to reset, /exit to quit).");
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        eprint!("You> ");
        let _ = io::stderr().flush();
        let Some(line) = lines.next() else {
            break;
        };
        let line = line?;
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/exit" | "/quit" | "/bye" => break,
            "/clear" => {
                messages.retain(|m| m.role == "system");
                eprintln!("(history cleared)");
                continue;
            }
            _ => {}
        }
        messages.push(ChatMessage::new("user", input.to_string()));
        let rendered = match engine.render_chat_for_generation(&messages, &opts) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("chat template error: {e}");
                messages.pop();
                continue;
            }
        };
        let prompt_ids = engine.tokenizer().encode_raw(&rendered.prompt);
        if prompt_ids.len() > engine.info().context_capacity {
            eprintln!(
                "context limit reached ({} prompt tokens > capacity {})",
                prompt_ids.len(),
                engine.info().context_capacity
            );
            messages.pop();
            continue;
        }
        let req = GenerateRequest {
            beginnings: rendered.beginnings,
            prompt: rendered.prompt,
            prompt_tokens: Some(prompt_ids),
            params: params.clone(),
            parse_reasoning: true,
            starts_in_reasoning: rendered.starts_in_reasoning,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };
        eprint!("Assistant> ");
        let _ = io::stderr().flush();
        match generate_streaming(&engine, &req, &[], true) {
            Ok(output) => {
                print_stats(&output.stats);
                messages.push(ChatMessage::new("assistant", output.content));
            }
            Err(e) => {
                eprintln!("generation failed: {e}");
                messages.pop();
            }
        }
    }
    Ok(())
}

/// Prose, code and tables on many subjects: a model with experts is only as fast as
/// the experts that a text needs allow.
const BENCH_TEXT: &str = include_str!("bench_text.txt");

/// `paragraphs` paragraphs of [`BENCH_TEXT`]. Every run begins with another one, and
/// longer texts repeat them.
fn bench_text(run: usize, paragraphs: usize) -> String {
    let text = BENCH_TEXT.replace('\r', "");
    let all: Vec<&str> = text.trim_end().split("\n\n").collect();
    let from = |i: usize| all[(run * 5 + i) % all.len()];
    (0..paragraphs)
        .map(|i| from(i).to_owned() + "\n\n")
        .collect()
}

/// The first `count` tokens of the text for this run.
fn bench_tokens(run: usize, count: usize, tokenize: impl Fn(&str) -> Vec<u32>) -> Vec<u32> {
    let mut paragraphs = 16;
    loop {
        let mut tokens = tokenize(&bench_text(run, paragraphs));
        if tokens.len() >= count {
            tokens.truncate(count);
            return tokens;
        }
        paragraphs *= 2;
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

fn cmd_bench(args: BenchArgs, models_dir: &Path, rt: RuntimeFlags) -> Result<()> {
    if args.runs == 0 {
        bail!("--runs must be at least 1");
    }
    if args.prompt_tokens == Some(0) {
        bail!("--prompt-tokens must be at least 1");
    }
    let path = resolve_model(&args.model, models_dir)?;
    let engine = load_model(&path, args.ctx_size, rt, true)?;
    let params = SamplingParams {
        max_tokens: args.max_tokens,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    params.validate()?;
    let chat_opts = ChatOptions {
        add_generation_prompt: true,
        enable_thinking: if args.no_thinking {
            Some(false)
        } else if args.thinking {
            Some(true)
        } else {
            None
        },
        template: None,
        tools: None,
        extra: None,
    };
    let prompt = if let Some(messages_json) = &args.messages {
        let mut msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
            .context("--messages must be a JSON array of {role, content} objects")?;
        if let Some(system) = &args.system {
            if !system.is_empty() {
                msgs.insert(0, ChatMessage::new("system", system.clone()));
            }
        }
        engine.render_chat(&msgs, &chat_opts)?
    } else if let Some(system) = &args.system {
        let mut msgs = Vec::new();
        if !system.is_empty() {
            msgs.push(ChatMessage::new("system", system.clone()));
        }
        msgs.push(ChatMessage::new("user", args.prompt.clone()));
        engine.render_chat(&msgs, &chat_opts)?
    } else {
        args.prompt.clone()
    };
    let mut results = Vec::new();
    let mut speeds = Vec::new();
    for run in 0..args.runs {
        // Benchmarks must always evaluate the full prompt.
        engine.clear_prompt_cache();
        let req = GenerateRequest {
            beginnings: Vec::new(),
            prompt: prompt.clone(),
            prompt_tokens: args
                .prompt_tokens
                .map(|count| bench_tokens(run, count, |text| engine.tokenize(text, true))),
            params: params.clone(),
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };
        let t0 = Instant::now();
        let out = engine.generate_text(&req)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prompt_speed = if out.stats.prompt_ms > 0.0 {
            out.stats.prompt_tokens as f64 * 1000.0 / out.stats.prompt_ms
        } else {
            0.0
        };
        speeds.push((prompt_speed, out.stats.tokens_per_second));
        if args.json {
            results.push(serde_json::json!({
                "run": run,
                "prompt_tokens": out.stats.prompt_tokens,
                "completion_tokens": out.stats.completion_tokens,
                "prompt_ms": out.stats.prompt_ms,
                "decode_ms": out.stats.decode_ms,
                "tokens_per_second": out.stats.tokens_per_second,
                "wall_ms": wall_ms,
                "finish_reason": out.stats.finish_reason,
                "speculative_rounds": out.stats.speculative_rounds,
                "draft_tokens_offered": out.stats.draft_tokens_offered,
                "draft_tokens_accepted": out.stats.draft_tokens_accepted,
            }));
        } else {
            let spec_info = if out.stats.speculative_rounds > 0 {
                let avg =
                    out.stats.draft_tokens_accepted as f64 / out.stats.speculative_rounds as f64;
                format!(
                    ", spec {} rounds {}/{} drafts accepted ({:.2} per round)",
                    out.stats.speculative_rounds,
                    out.stats.draft_tokens_accepted,
                    out.stats.draft_tokens_offered,
                    avg
                )
            } else {
                String::new()
            };
            println!(
                "run {}: prompt {} tok in {:.1} ms ({:.1} tok/s), decode {} tok in {:.1} ms ({:.2} tok/s), wall {:.1} ms, finish {}{}",
                run + 1,
                out.stats.prompt_tokens,
                out.stats.prompt_ms,
                prompt_speed,
                out.stats.completion_tokens,
                out.stats.decode_ms,
                out.stats.tokens_per_second,
                wall_ms,
                out.stats.finish_reason,
                spec_info
            );
        }
    }
    if !args.json && args.runs > 1 {
        let (prompts, decodes) = speeds.into_iter().unzip();
        println!(
            "median of {} runs: prompt {:.1} tok/s, decode {:.1} tok/s",
            args.runs,
            median(prompts),
            median(decodes)
        );
    }
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "model": engine.info().name,
                "architecture": engine.info().architecture,
                "runs": results,
            }))?
        );
    }
    Ok(())
}

fn cmd_quantize(args: QuantizeArgs, models_dir: &Path) -> Result<()> {
    let started = Instant::now();
    let target = parse_quant_target(&args.to)?;
    let fallback = args
        .fallback
        .as_deref()
        .map(parse_fallback_type)
        .transpose()?;
    validate_quantize_selection(target, fallback)?;
    let input = resolve_model(&args.model, models_dir)?;
    let output = args
        .output
        .clone()
        .unwrap_or_else(|| default_quant_output(&input, target));

    let target_desc = if target.is_recipe() {
        format!("{} (recipe)", target.name())
    } else {
        target.name().to_string()
    };
    let fallback_desc = match fallback {
        Some(fb) => format!(", fallback: {}", fb.name()),
        None => String::new(),
    };
    eprintln!(
        "Quantizing {} -> {} (target: {}{})",
        input.display(),
        output.display(),
        target_desc,
        fallback_desc
    );
    if let QuantTarget::Single(ty) = target {
        if is_slow_bruteforce_target(ty) {
            eprintln!(
                "Note: {} uses a brute-force grid encoder and may be slow for large tensors.",
                ty.name()
            );
        }
    }
    if args.force && output.exists() {
        eprintln!("Overwriting existing {}", output.display());
    }

    let options = QuantizeOptions {
        target,
        fallback,
        keep_incompatible: true,
        overwrite: args.force,
    };
    let report = quantize_gguf(&input, &output, &options)?;
    let elapsed = started.elapsed();
    let pct = if report.source_tensor_bytes > 0 {
        report.target_tensor_bytes as f64 / report.source_tensor_bytes as f64 * 100.0
    } else {
        0.0
    };
    let kept = report.kept_incompatible_count();
    let fb_summary = match report.fallback_type {
        Some(fb) => format!("{} fallback to {}", report.fallback, fb.name()),
        None => format!("{} fallback", report.fallback),
    };
    eprintln!(
        "Done in {:.2}s: {} tensors: {} quantized to {}, {}, {} copied unchanged ({} already target, {} non-matrix), {} kept incompatible",
        elapsed.as_secs_f64(),
        report.tensor_count,
        report.quantized,
        target_desc,
        fb_summary,
        report.copied,
        report.already_target_count(),
        report.non_matrix_count(),
        kept
    );
    eprintln!(
        "Tensor data: {} -> {} ({:.1}% of input) | file: {} -> {}",
        registry::format_bytes(report.source_tensor_bytes),
        registry::format_bytes(report.target_tensor_bytes),
        pct,
        registry::format_bytes(report.source_file_bytes),
        registry::format_bytes(report.target_file_bytes)
    );
    if !report.kept_incompatible.is_empty() {
        const MAX_LIST: usize = 24;
        eprintln!(
            "Kept {} tensor(s) in their original type because their rows do not fit the selected target ({}):",
            report.kept_incompatible.len(),
            target_desc
        );
        for k in report.kept_incompatible.iter().take(MAX_LIST) {
            eprintln!("  - {} [{}]: {}", k.name, k.source_type.name(), k.reason);
        }
        if report.kept_incompatible.len() > MAX_LIST {
            eprintln!(
                "  ... and {} more",
                report.kept_incompatible.len() - MAX_LIST
            );
        }
    }
    if report.quantized == 0 && report.fallback == 0 && report.tensor_count > 0 {
        eprintln!(
            "Warning: no tensors were quantized to {}; the output contains only copied/kept tensors.",
            target_desc
        );
    }
    eprintln!("Wrote {}", output.display());
    Ok(())
}

fn main() -> Result<()> {
    // A copy of this program that runs the code of a model, see `loki_agent`.
    let first = std::env::args_os().nth(1);
    if first.is_some_and(|argument| argument == loki::agent::SANDBOX_ARGUMENT) {
        loki::agent::serve_sandbox();
        return Ok(());
    }
    start()
}

#[tokio::main]
async fn start() -> Result<()> {
    let cli = Cli::parse();
    let log: tracing_subscriber::fmt::writer::BoxMakeWriter = match &cli.command {
        // The screen belongs to the other program.
        Commands::Launch(_) => match agent::log_file("launch.log") {
            Some(file) => tracing_subscriber::fmt::writer::BoxMakeWriter::new(file),
            None => tracing_subscriber::fmt::writer::BoxMakeWriter::new(io::sink),
        },
        _ => tracing_subscriber::fmt::writer::BoxMakeWriter::new(io::stderr),
    };
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("loki_serve=info,loki_engine=info,loki_cli=info")
            }),
        )
        .with_writer(log)
        .with_ansi(false)
        .try_init();

    let models_dir = cli.models_dir.clone();
    let rt = RuntimeFlags {
        disk_cache: None,
        device: cli.device.into(),
        gpu_weights: cli.gpu_weights.into(),
        gpu_layers: cli.gpu_layers.unwrap_or(GpuLayers::All),
        kv_type: cli.kv_type.into(),
        vram_budget_mib: cli.vram_budget_mib,
        kv_page_dir: cli.kv_page_dir,
        kv_pool_mib: cli.kv_pool_mib,
        kv_page_kib: cli.kv_page_kib,
        moe_expert_cache_mib: cli.moe_expert_cache_mib,
        host_expert_cache_mib: cli.host_expert_cache_mib,
        mimo2_prefill_chunk: cli.mimo2_prefill_chunk,
        moe_expert_format: cli.moe_expert_format.into(),
        moe_fast_path: cli.moe_fast_path.into(),
        max_materialize_bytes: cli.max_materialize_mib,
        offload_mode: cli.offload_mode.into(),
        ram_budget_mib: cli.ram_budget_mib,
        moe_host_cache_mib: cli.moe_host_cache_mib,
        moe_expert_dir: cli.moe_expert_dir,
        prefetch_slots: cli.prefetch_slots.unwrap_or(0),
        low_memory: cli.low_memory || truthy_env("LOKI_LOW_MEMORY"),
        spec: SpecArgs::off(),
        mmproj: cli.mmproj,
        image_max_pixels: cli.image_max_pixels,
        deepseek_engram_table: cli.engram_table,
        deepseek_no_engram: cli.no_engram,
        deepseek_engram_cache_mib: cli.engram_cache_mib,
        deepseek_expert_cache_mib: cli.expert_cache_mib,
        deepseek_prefill_chunk: cli.prefill_chunk,
        deepseek_expert_io_threads: cli.expert_io_threads,
    };
    // Speculative flags are only validated/resolved for commands that load a
    // model for generation, so e.g. `loki --speculative draft models` still
    // works without --draft-model.
    let spec_mode = cli.speculative;
    let draft_model_arg = cli.draft_model.clone();
    let draft_max = cli.draft_max;
    let resolve = |base: &RuntimeFlags| -> Result<RuntimeFlags> {
        let mut rt = base.clone();
        rt.spec = resolve_spec(
            spec_mode,
            draft_model_arg.as_deref(),
            draft_max,
            &models_dir,
        )?;
        Ok(rt)
    };
    match cli.command {
        Commands::Run(args) => {
            download::ensure(&args.model, &models_dir).await?;
            cmd_run(args, &models_dir, resolve(&rt)?)
        }
        Commands::Serve(args) => {
            if let Some(model) = &args.model {
                download::ensure(model, &models_dir).await?;
            }
            cmd_serve(args, &models_dir, resolve(&rt)?).await
        }
        Commands::Project(args) => project::run(&args),
        Commands::Mcp(place) => project::serve(&place),
        Commands::Launch(args) => {
            let folder = agent::data_dir();
            let config = async |model: Option<&str>, port: u16| {
                // A conversation and its helpers: more slots would leave less context for each.
                let mut serve = vec![format!("--port={port}"), "--slots=2".to_owned()];
                if let Some(model) = model {
                    download::ensure(model, &models_dir).await?;
                    serve.push(model.to_owned());
                }
                server_config(serve_args(&serve)?, &models_dir, resolve(&rt)?)
            };
            let code = launch::run(args, folder, config).await?;
            std::process::exit(code);
        }
        Commands::Download(args) => download::run(args, &models_dir).await,
        Commands::Doctor(args) => doctor::run(args, &models_dir),
        Commands::Models(args) => cmd_models(args, &models_dir),
        Commands::Devices(args) => cmd_devices(args),
        Commands::Info(args) => cmd_info(args, &models_dir, rt),
        Commands::Inspect(args) => cmd_inspect(args, &models_dir),
        Commands::Tokenize(args) => cmd_tokenize(args, &models_dir, rt),
        Commands::Chat(args) => {
            download::ensure(&args.model, &models_dir).await?;
            cmd_chat(args, &models_dir, resolve(&rt)?)
        }
        Commands::Bench(args) => {
            download::ensure(&args.model, &models_dir).await?;
            cmd_bench(args, &models_dir, resolve(&rt)?)
        }
        Commands::Agent(args) => {
            download::ensure(&args.model, &models_dir).await?;
            let path = resolve_model(&args.model, &models_dir)?;
            let mut rt = resolve(&rt)?;
            rt.disk_cache = args.tools.disk_cache();
            let engine = load_model(&path, args.ctx_size, rt, true)?;
            tokio::task::spawn_blocking(move || agent::run(&args, engine)).await?
        }
        Commands::Quality(args) => {
            download::ensure(&args.model, &models_dir).await?;
            let path = resolve_model(&args.model, &models_dir)?;
            let engine = load_model(&path, args.ctx_size, resolve(&rt)?, true)?;
            quality::run(&args, engine)
        }
        Commands::Quantize(args) => cmd_quantize(args, &models_dir),
        Commands::Convert(args) => cmd_convert(args, &models_dir, rt),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_prompts_have_the_wanted_length_and_differ() {
        let words = |text: &str| text.split_whitespace().map(|w| w.len() as u32).collect();
        for count in [1, 100, 1000, 5000] {
            let first = bench_tokens(0, count, words);
            assert_eq!(first.len(), count);
            assert!(count == 1 || first != bench_tokens(1, count, words));
        }
        assert!(!bench_text(0, 40).contains('\r'));
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
    }

    #[test]
    fn quant_type_parsing_accepts_case_and_hyphens() {
        assert_eq!(parse_quant_type("q8_0").unwrap(), GgmlType::Q8_0);
        assert_eq!(parse_quant_type("Q8_0").unwrap(), GgmlType::Q8_0);
        assert_eq!(parse_quant_type("q4-k").unwrap(), GgmlType::Q4_K);
        assert_eq!(parse_quant_type("Q4_K").unwrap(), GgmlType::Q4_K);
        assert_eq!(parse_quant_type("IQ4-XS").unwrap(), GgmlType::IQ4_XS);
        assert_eq!(parse_quant_type("mxfp4").unwrap(), GgmlType::MXFP4);
        assert_eq!(parse_quant_type("nvfp4").unwrap(), GgmlType::NVFP4);
        assert_eq!(parse_quant_type("tq2_0").unwrap(), GgmlType::TQ2_0);
        assert_eq!(parse_quant_type("PTQ1_0").unwrap(), GgmlType::PTQ1_0);
        assert_eq!(parse_quant_type("f16").unwrap(), GgmlType::F16);
        assert_eq!(parse_quant_type("BF16").unwrap(), GgmlType::BF16);
        assert_eq!(parse_quant_type("f32").unwrap(), GgmlType::F32);
    }

    #[test]
    fn quant_type_parsing_rejects_legacy_and_unknown() {
        for legacy in [
            "q4_0_4_4",
            "q4-0-4-8",
            "Q4_0_8_8",
            "iq4_nl_4_4",
            "IQ4_NL-4_8",
            "iq4_nl_8_8",
        ] {
            let err = parse_quant_type(legacy).unwrap_err().to_string();
            assert!(
                err.contains("legacy"),
                "legacy target '{legacy}' error was: {err}"
            );
        }
        let err = parse_quant_type("bogus").unwrap_err().to_string();
        assert!(err.contains("unknown quantization target"));
        assert!(err.contains("q8_0"));
        assert!(err.contains("q4_k"));
        assert!(err.contains("mxfp4"));
    }

    #[test]
    fn default_output_names() {
        assert_eq!(
            default_quant_output(
                Path::new("models/model.gguf"),
                QuantTarget::Single(GgmlType::Q8_0)
            ),
            PathBuf::from("models/model-q8_0.gguf")
        );
        assert_eq!(
            default_quant_output(Path::new("model.gguf"), QuantTarget::Single(GgmlType::Q4_K)),
            PathBuf::from("model-q4_k.gguf")
        );
        assert_eq!(
            default_quant_output(
                Path::new("model.gguf"),
                QuantTarget::Recipe(QuantRecipe::Q4KM)
            ),
            PathBuf::from("model-q4_k_m.gguf")
        );
    }

    #[test]
    fn recipe_parsing_accepts_case_hyphens_and_compact() {
        let recipes = [
            ("q4_k_m", QuantRecipe::Q4KM),
            ("Q4-K-M", QuantRecipe::Q4KM),
            ("Q4KM", QuantRecipe::Q4KM),
            (" q4_k_m ", QuantRecipe::Q4KM),
            ("q4_k_s", QuantRecipe::Q4KS),
            ("q5_k_m", QuantRecipe::Q5KM),
            ("Q5-K-S", QuantRecipe::Q5KS),
            ("q5km", QuantRecipe::Q5KM),
            ("q3_k_m", QuantRecipe::Q3KM),
            ("q3_k_s", QuantRecipe::Q3KS),
            ("Q3KS", QuantRecipe::Q3KS),
        ];
        for (spec, expected) in recipes {
            assert_eq!(
                parse_quant_target(spec).unwrap(),
                QuantTarget::Recipe(expected),
                "{spec}"
            );
        }
        assert_eq!(
            parse_quant_target("q5_0").unwrap(),
            QuantTarget::Single(GgmlType::Q5_0)
        );
        assert_eq!(
            parse_quant_target("IQ4-XS").unwrap(),
            QuantTarget::Single(GgmlType::IQ4_XS)
        );
        let err = parse_quant_target("q4_k_x").unwrap_err().to_string();
        assert!(err.contains("unknown quantization target"));
        assert!(err.contains("recipes"));
        assert!(err.contains("q4_k_m"));
        assert!(err.contains("q3_k_s"));
    }

    #[test]
    fn fallback_parsing_rejects_recipes_and_invalid_types() {
        assert_eq!(parse_fallback_type("q5_0").unwrap(), GgmlType::Q5_0);
        assert_eq!(parse_fallback_type("Q8-0").unwrap(), GgmlType::Q8_0);
        assert_eq!(parse_fallback_type("IQ4-XS").unwrap(), GgmlType::IQ4_XS);

        let err = parse_fallback_type("q4_k_m").unwrap_err().to_string();
        assert!(err.contains("--fallback"));
        assert!(err.contains("not a recipe"));
        let err = parse_fallback_type("Q4KM").unwrap_err().to_string();
        assert!(err.contains("not a recipe"));
        let err = parse_fallback_type("q4_0_4_4").unwrap_err().to_string();
        assert!(err.contains("legacy"));
        let err = parse_fallback_type("bogus").unwrap_err().to_string();
        assert!(err.contains("--fallback"));
        assert!(err.contains("q8_0"));

        assert!(validate_quantize_selection(
            QuantTarget::Single(GgmlType::Q8_0),
            Some(GgmlType::Q8_0)
        )
        .is_err());
        assert!(validate_quantize_selection(
            QuantTarget::Single(GgmlType::Q8_0),
            Some(GgmlType::Q5_0)
        )
        .is_ok());
        assert!(validate_quantize_selection(
            QuantTarget::Recipe(QuantRecipe::Q4KM),
            Some(GgmlType::Q4_K)
        )
        .is_ok());

        let cli = Cli::try_parse_from([
            "loki",
            "quantize",
            "model",
            "--to",
            "Q4-K-M",
            "--fallback",
            "q5_0",
            "--output",
            "out.gguf",
            "--force",
        ])
        .unwrap();
        match cli.command {
            Commands::Quantize(args) => {
                assert_eq!(args.to, "Q4-K-M");
                assert_eq!(args.fallback.as_deref(), Some("q5_0"));
                assert_eq!(args.output, Some(PathBuf::from("out.gguf")));
                assert!(args.force);
            }
            _ => panic!("expected quantize command"),
        }
    }

    #[test]
    fn speculative_flags_parse_and_resolve() {
        let cli = Cli::try_parse_from([
            "loki",
            "--speculative",
            "prompt",
            "--draft-max",
            "6",
            "run",
            "qwen2.5-0.5b-instruct",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(cli.speculative, CliSpeculative::Prompt);
        assert_eq!(cli.draft_max, 6);
        assert!(cli.draft_model.is_none());
        let spec = resolve_spec(
            cli.speculative,
            cli.draft_model.as_deref(),
            cli.draft_max,
            Path::new("unused"),
        )
        .unwrap();
        assert_eq!(spec.mode, SpeculativeMode::Prompt);
        assert!(spec.draft_model.is_none());

        let cli = Cli::try_parse_from([
            "loki",
            "--speculative",
            "draft",
            "--draft-model",
            "smollm2-135m-instruct",
            "run",
            "m",
        ])
        .unwrap();
        assert_eq!(cli.speculative, CliSpeculative::Draft);
        assert_eq!(cli.draft_model.as_deref(), Some("smollm2-135m-instruct"));
        assert_eq!(cli.draft_max, DEFAULT_DRAFT_MAX);

        for (flag, mode) in [("off", SpeculativeMode::Off), ("mtp", SpeculativeMode::Mtp)] {
            let cli = Cli::try_parse_from(["loki", "--speculative", flag, "run", "m"]).unwrap();
            assert_eq!(SpeculativeMode::from(cli.speculative), mode);
        }

        let cli = Cli::try_parse_from(["loki", "run", "m"]).unwrap();
        assert_eq!(cli.speculative, CliSpeculative::Default);
        assert_eq!(cli.draft_max, DEFAULT_DRAFT_MAX);
        assert!(cli.draft_model.is_none());

        assert!(Cli::try_parse_from(["loki", "--speculative", "bogus", "run", "m"]).is_err());
    }

    #[test]
    fn resolve_spec_validates_flag_combinations() {
        let dir = Path::new("nonexistent-models-dir-xyz");
        // Draft mode requires a draft model.
        assert!(resolve_spec(CliSpeculative::Draft, None, 5, dir).is_err());
        // Prompt mode rejects a draft model instead of silently ignoring it.
        assert!(resolve_spec(CliSpeculative::Prompt, Some("x.gguf"), 5, dir).is_err());
        // Draft max must be in 1..=SPEC_MAX_DRAFTS.
        assert!(resolve_spec(CliSpeculative::Off, None, 0, dir).is_err());
        assert!(resolve_spec(CliSpeculative::Off, None, SPEC_MAX_DRAFTS + 1, dir).is_err());
        // The modes without a draft model ignore one (no resolution attempted).
        for (flag, mode) in [
            (CliSpeculative::Default, SpeculativeMode::Default),
            (CliSpeculative::Mtp, SpeculativeMode::Mtp),
        ] {
            let spec = resolve_spec(flag, Some("missing.gguf"), 5, dir).unwrap();
            assert_eq!(spec.mode, mode);
            assert!(spec.draft_model.is_none());
        }
        // Off ignores a draft model path (no resolution attempted).
        let spec = resolve_spec(CliSpeculative::Off, Some("missing.gguf"), 5, dir).unwrap();
        assert_eq!(spec.mode, SpeculativeMode::Off);
        assert!(spec.draft_model.is_none());
        // Auto resolves the draft model path and fails clearly when missing.
        let err = resolve_spec(CliSpeculative::Auto, Some("missing.gguf"), 5, dir).unwrap_err();
        assert!(err.to_string().contains("not found"));
        // Auto without a draft model is prompt-lookup.
        let spec = resolve_spec(CliSpeculative::Auto, None, 4, dir).unwrap();
        assert_eq!(spec.mode, SpeculativeMode::Auto);
        assert!(spec.draft_model.is_none());
        assert_eq!(spec.draft_max, 4);
    }

    #[test]
    fn brute_force_targets_are_flagged() {
        assert!(is_slow_bruteforce_target(GgmlType::IQ2_XXS));
        assert!(is_slow_bruteforce_target(GgmlType::TQ2_0));
        assert!(!is_slow_bruteforce_target(GgmlType::Q8_0));
        assert!(!is_slow_bruteforce_target(GgmlType::IQ4_XS));
    }

    #[test]
    fn global_kv_and_offload_flags_parse() {
        let cli = Cli::try_parse_from([
            "loki",
            "--gpu-layers",
            "auto",
            "--kv-type",
            "int8",
            "--vram-budget-mib",
            "900",
            "--device",
            "gpu",
            "--gpu-weights",
            "q8_0",
            "run",
            "model",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(cli.gpu_layers, Some(GpuLayers::Auto));
        assert_eq!(KvCacheType::from(cli.kv_type), KvCacheType::Int8);
        assert_eq!(cli.vram_budget_mib, Some(900));
        assert!(matches!(cli.command, Commands::Run(_)));

        let cli = Cli::try_parse_from(["loki", "--gpu-layers", "8", "serve", "m"]).unwrap();
        assert_eq!(cli.gpu_layers, Some(GpuLayers::Fixed(8)));
        assert_eq!(KvCacheType::from(cli.kv_type), KvCacheType::F16);
        assert_eq!(cli.vram_budget_mib, None);

        let cli = Cli::try_parse_from(["loki", "run", "m", "--prompt", "x"]).unwrap();
        assert_eq!(cli.gpu_layers, None);
        assert_eq!(KvCacheType::from(cli.kv_type), KvCacheType::F16);

        let cli = Cli::try_parse_from(["loki", "--kv-type", "i8", "info", "m"]).unwrap();
        assert_eq!(KvCacheType::from(cli.kv_type), KvCacheType::Int8);
        let cli = Cli::try_parse_from(["loki", "--gpu-layers", "0", "info", "m"]).unwrap();
        assert_eq!(cli.gpu_layers, Some(GpuLayers::Fixed(0)));

        assert!(Cli::try_parse_from(["loki", "--vram-budget-mib", "0", "run", "m"]).is_err());
        assert!(Cli::try_parse_from(["loki", "--vram-budget-mib", "lots", "run", "m"]).is_err());
        assert!(Cli::try_parse_from(["loki", "--gpu-layers", "bogus", "run", "m"]).is_err());
        assert!(Cli::try_parse_from(["loki", "--kv-type", "int4", "run", "m"]).is_err());
    }

    #[test]
    fn run_takes_a_question_or_a_prompt() {
        let run = |args: &[&str]| {
            let args = ["loki", "run", "m"].iter().chain(args);
            match Cli::try_parse_from(args).map(|cli| cli.command) {
                Ok(Commands::Run(run)) => Some((run.question, run.prompt)),
                _ => None,
            }
        };
        let text = |text: &str| Some(text.to_string());
        assert_eq!(run(&["Why?"]), Some((text("Why?"), None)));
        assert_eq!(run(&["--prompt", "Once"]), Some((None, text("Once"))));
        assert_eq!(run(&["Why?", "--prompt", "Once"]), None);
        assert_eq!(run(&["Why?", "--messages", "[]"]), None);
    }

    #[test]
    fn moe_expert_cache_flag_parses_and_rejects_invalid() {
        let cli =
            Cli::try_parse_from(["loki", "--moe-expert-cache-mib", "512", "run", "m"]).unwrap();
        assert_eq!(cli.moe_expert_cache_mib, Some(512));
        assert!(matches!(cli.command, Commands::Run(_)));

        // Global flag also works after the serve subcommand; 0 = disable GPU MoE.
        let cli =
            Cli::try_parse_from(["loki", "serve", "m", "--moe-expert-cache-mib", "0"]).unwrap();
        assert_eq!(cli.moe_expert_cache_mib, Some(0));
        assert!(matches!(cli.command, Commands::Serve(_)));

        let cli = Cli::try_parse_from(["loki", "run", "m"]).unwrap();
        assert_eq!(cli.moe_expert_cache_mib, None);
        let cli =
            Cli::try_parse_from(["loki", "--host-expert-cache-mib", "4096", "run", "m"]).unwrap();
        assert_eq!(cli.host_expert_cache_mib, Some(4096));
        let cli =
            Cli::try_parse_from(["loki", "serve", "m", "--host-expert-cache-mib", "0"]).unwrap();
        assert_eq!(cli.host_expert_cache_mib, Some(0));
        for bad in ["lots", "-1", "18446744073709551615"] {
            assert!(
                Cli::try_parse_from(["loki", "--host-expert-cache-mib", bad, "run", "m"]).is_err(),
                "host expert cache value '{bad}' should be rejected"
            );
        }
        let cli = Cli::try_parse_from(["loki", "--mimo2-prefill-chunk", "32", "run", "m"]).unwrap();
        assert_eq!(cli.mimo2_prefill_chunk, Some(32));
        for bad in ["0", "129", "lots", "-1"] {
            assert!(
                Cli::try_parse_from(["loki", "--mimo2-prefill-chunk", bad, "run", "m"]).is_err(),
                "mimo2 prefill chunk value '{bad}' should be rejected"
            );
        }

        for bad in ["lots", "1.5", "18446744073709551615"] {
            assert!(
                Cli::try_parse_from(["loki", "--moe-expert-cache-mib", bad, "run", "m"]).is_err(),
                "value '{bad}' should be rejected"
            );
        }

        // Help text documents the pool-only reserve and separately budgeted ring.
        use clap::CommandFactory;
        let help = Cli::command().render_help().to_string();
        assert!(help.contains("pool-only"), "{help}");
        assert!(help.contains("upload ring"), "{help}");
        assert!(help.contains("min(pool slots,8)"), "{help}");
        assert!(help.contains("0 disables GPU MoE"), "{help}");
    }

    #[test]
    fn moe_fast_path_flag_parses_defaults_and_rejects_invalid() {
        let cli = Cli::try_parse_from(["loki", "run", "m"]).unwrap();
        assert_eq!(MoeFastPath::from(cli.moe_fast_path), MoeFastPath::Auto);
        for (value, expected) in [("auto", MoeFastPath::Auto), ("off", MoeFastPath::Off)] {
            let cli = Cli::try_parse_from(["loki", "--moe-fast-path", value, "run", "m"]).unwrap();
            assert_eq!(MoeFastPath::from(cli.moe_fast_path), expected);
            let cli =
                Cli::try_parse_from(["loki", "serve", "m", "--moe-fast-path", value]).unwrap();
            assert_eq!(MoeFastPath::from(cli.moe_fast_path), expected);
        }
        for bad in ["on", "legacy", "bogus", ""] {
            assert!(
                Cli::try_parse_from(["loki", "--moe-fast-path", bad, "run", "m"]).is_err(),
                "value '{bad}' should be rejected"
            );
        }
        let help = {
            use clap::CommandFactory;
            Cli::command().render_help().to_string()
        };
        assert!(help.contains("--moe-fast-path"), "{help}");
        assert!(help.contains("--host-expert-cache-mib"), "{help}");
        assert!(help.contains("--moe-host-cache-mib"), "{help}");
        assert!(help.contains("--low-memory"), "{help}");
        assert!(help.contains("--mimo2-prefill-chunk"), "{help}");
        assert!(help.contains("device-side routing"), "{help}");
    }

    #[test]
    fn moe_expert_format_flag_parses_defaults_and_rejects_invalid() {
        let cli = Cli::try_parse_from(["loki", "run", "m"]).unwrap();
        assert_eq!(cli.moe_expert_format, CliMoeExpertFormat::Auto);
        assert_eq!(
            MoeExpertFormat::from(cli.moe_expert_format),
            MoeExpertFormat::Auto
        );

        for (value, expected) in [
            ("auto", MoeExpertFormat::Auto),
            ("raw", MoeExpertFormat::Raw),
            ("f16", MoeExpertFormat::F16),
            ("f32", MoeExpertFormat::F32),
            ("q8_0", MoeExpertFormat::Q8_0),
        ] {
            let cli =
                Cli::try_parse_from(["loki", "--moe-expert-format", value, "run", "m"]).unwrap();
            assert_eq!(MoeExpertFormat::from(cli.moe_expert_format), expected);
            let cli =
                Cli::try_parse_from(["loki", "serve", "m", "--moe-expert-format", value]).unwrap();
            assert_eq!(MoeExpertFormat::from(cli.moe_expert_format), expected);
        }
        for bad in ["packed", "q4_K", "bogus", ""] {
            assert!(
                Cli::try_parse_from(["loki", "--moe-expert-format", bad, "run", "m"]).is_err(),
                "value '{bad}' should be rejected"
            );
        }
        // Config-level FromStr mirrors the flag values (aliases included).
        for (value, expected) in [
            ("auto", MoeExpertFormat::Auto),
            ("raw", MoeExpertFormat::Raw),
            ("fp16", MoeExpertFormat::F16),
            ("q8", MoeExpertFormat::Q8_0),
        ] {
            assert_eq!(value.parse::<MoeExpertFormat>().unwrap(), expected);
        }
        assert!("bogus".parse::<MoeExpertFormat>().is_err());
    }

    #[test]
    fn paged_kv_flags_parse_and_validate() {
        let cli = Cli::try_parse_from([
            "loki",
            "--kv-page-dir",
            "D:/kv-pages",
            "--kv-pool-mib",
            "64",
            "--kv-page-kib",
            "128",
            "run",
            "model",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(cli.kv_page_dir.as_deref(), Some(Path::new("D:/kv-pages")));
        assert_eq!(cli.kv_pool_mib, Some(64));
        assert_eq!(cli.kv_page_kib, Some(128));

        // Global flags must also work after the serve subcommand.
        let cli = Cli::try_parse_from([
            "loki",
            "serve",
            "model",
            "--kv-page-dir",
            "pages",
            "--kv-pool-mib",
            "16",
            "--kv-page-kib",
            "4",
        ])
        .unwrap();
        assert_eq!(cli.kv_page_dir.as_deref(), Some(Path::new("pages")));
        assert_eq!(cli.kv_pool_mib, Some(16));
        assert_eq!(cli.kv_page_kib, Some(4));
        assert!(matches!(cli.command, Commands::Serve(_)));

        let cli = Cli::try_parse_from(["loki", "run", "m", "--prompt", "x"]).unwrap();
        assert_eq!(cli.kv_page_dir, None);
        assert_eq!(cli.kv_pool_mib, None);
        assert_eq!(cli.kv_page_kib, None);

        assert!(Cli::try_parse_from([
            "loki",
            "--kv-page-dir",
            "d",
            "--kv-page-kib",
            "3",
            "run",
            "m"
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "loki",
            "--kv-page-dir",
            "d",
            "--kv-page-kib",
            "16385",
            "run",
            "m"
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "loki",
            "--kv-page-dir",
            "d",
            "--kv-pool-mib",
            "0",
            "run",
            "m"
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "loki",
            "--kv-page-dir",
            "d",
            "--kv-pool-mib",
            "abc",
            "run",
            "m"
        ])
        .is_err());
        assert!(Cli::try_parse_from(["loki", "--kv-page-kib", "64", "run", "m"]).is_ok());
        assert!(Cli::try_parse_from(["loki", "--kv-pool-mib", "8", "run", "m"]).is_ok());
        // `--gpu-layers auto` parses, but the engine rejects it at load when paging is enabled
        // (planner sizes logical full-capacity KV; use `all` or a fixed layer count).
        let cli = Cli::try_parse_from([
            "loki",
            "--gpu-layers",
            "auto",
            "--kv-page-dir",
            "d",
            "run",
            "m",
        ])
        .unwrap();
        assert_eq!(cli.gpu_layers, Some(GpuLayers::Auto));
        assert_eq!(cli.kv_page_dir.as_deref(), Some(Path::new("d")));
    }

    #[test]
    fn cpu_validation_runtime_clears_gpu_only_flags() {
        let mut rt = test_runtime_flags();
        rt.device = Device::Gpu;
        rt.gpu_layers = GpuLayers::All;
        rt.vram_budget_mib = Some(8000);
        rt.moe_expert_cache_mib = Some(4096);
        rt.moe_expert_format = MoeExpertFormat::Raw;
        rt.moe_fast_path = MoeFastPath::Off;
        rt.kv_page_dir = Some(PathBuf::from("pages"));
        rt.kv_pool_mib = Some(16);
        rt.kv_page_kib = Some(64);
        let cpu = cpu_validation_runtime(rt);
        assert_eq!(cpu.device, Device::Cpu);
        assert_eq!(cpu.gpu_layers, GpuLayers::Fixed(0));
        assert_eq!(cpu.vram_budget_mib, None);
        assert_eq!(cpu.moe_expert_cache_mib, None);
        assert_eq!(cpu.host_expert_cache_mib, None);
        assert_eq!(cpu.moe_host_cache_mib, None);
        assert_eq!(cpu.mimo2_prefill_chunk, None);
        assert_eq!(cpu.moe_expert_format, MoeExpertFormat::Auto);
        assert_eq!(cpu.moe_fast_path, MoeFastPath::Auto);
        assert_eq!(cpu.kv_page_dir, None);
        assert_eq!(cpu.kv_pool_mib, None);
        assert_eq!(cpu.kv_page_kib, None);
    }

    fn test_runtime_flags() -> RuntimeFlags {
        RuntimeFlags {
            disk_cache: None,
            device: Device::Cpu,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
            spec: SpecArgs::off(),
            mmproj: None,
            image_max_pixels: None,
            deepseek_engram_table: None,
            deepseek_no_engram: false,
            deepseek_engram_cache_mib: Some(64),
            deepseek_expert_cache_mib: Some(1024),
            deepseek_prefill_chunk: Some(128),
            deepseek_expert_io_threads: 4,
        }
    }

    fn tiny_legacy_header(text_config: serde_json::Value) -> Vec<u8> {
        let payload = [0u8; 16];
        let meta = serde_json::json!({
            "components": {"text": {"config": text_config, "resources": {}}},
            "objects": [], "bindings": {},
            "files": [{"path": null, "payload_bytes": payload.len()}]
        });
        let json = meta.to_string();
        let payload_start = (32 + json.len() + 4095) & !4095;
        let mut out = Vec::with_capacity(payload_start + payload.len());
        out.extend_from_slice(b"NINFER\0\x03");
        out.extend_from_slice(&(json.len() as u64).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(json.as_bytes());
        out.resize(payload_start, 0);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn deepseek_env_vars_only_apply_to_deepseek_v41_models() {
        let dir = std::env::temp_dir().join(format!(
            "loki-cli-ds-env-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let llama = dir.join("llama.gguf");
        let mut b = loki::gguf::GgufBuilder::new();
        b.add_metadata(
            "general.architecture",
            loki::gguf::Value::String("llama".into()),
        );
        std::fs::write(&llama, b.build().unwrap()).unwrap();
        assert_eq!(
            loki::formats::architecture_of(&llama).as_deref(),
            Some("llama")
        );
        let deepseek = dir.join("deepseek.ninfer");
        std::fs::write(
            &deepseek,
            tiny_legacy_header(serde_json::json!({
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41"
            })),
        )
        .unwrap();
        assert_eq!(
            loki::formats::architecture_of(&deepseek).as_deref(),
            Some("deepseek_v41")
        );
        let dummy_table = dir.join("engram.ninfer");
        std::fs::write(&dummy_table, b"not opened").unwrap();

        let keys = [
            "LOKI_ENGRAM_TABLE",
            "LOKI_DEEPSEEK_V41_ENGRAM",
            "LOKI_NO_ENGRAM",
        ];
        let saved: Vec<Option<std::ffi::OsString>> =
            keys.iter().map(|k| std::env::var_os(k)).collect();
        let restore = || {
            for (k, v) in keys.iter().zip(saved.iter()) {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        };
        std::env::set_var("LOKI_ENGRAM_TABLE", &dummy_table);
        std::env::set_var("LOKI_DEEPSEEK_V41_ENGRAM", &dummy_table);
        std::env::set_var("LOKI_NO_ENGRAM", "1");

        // Ambient env is ignored for non-DeepSeek architectures: no explicit
        // table reaches the loader and no_engram is not forwarded.
        let rt = test_runtime_flags();
        let extras = rt.deepseek_extras_for(&llama);
        assert!(extras.engram_table.is_none());
        assert!(!extras.no_engram);
        // Opening the GGUF without an explicit table succeeds: the ambient env
        // did not break a non-DeepSeek load.
        let opened = loki::formats::open_model_with_engram_opt(
            &llama,
            &loki::formats::OpenOptions::default(),
            extras.engram_table.as_deref(),
            !extras.no_engram,
        )
        .unwrap();
        assert!(opened.engram_companion.is_none());

        // An explicit CLI flag is still forwarded to the loader so it is
        // rejected for GGUF/HF/Qwen models.
        let mut explicit = rt.clone();
        explicit.deepseek_engram_table = Some(dummy_table.clone());
        let extras = explicit.deepseek_extras_for(&llama);
        assert_eq!(extras.engram_table.as_deref(), Some(dummy_table.as_path()));
        let err = loki::formats::open_model_with_engram_opt(
            &llama,
            &loki::formats::OpenOptions::default(),
            extras.engram_table.as_deref(),
            !extras.no_engram,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--engram-table") && err.contains("GGUF"),
            "{err}"
        );

        // For a DeepSeek-V4.1 main container the ambient env is honored.
        let extras = rt.deepseek_extras_for(&deepseek);
        assert_eq!(extras.engram_table.as_deref(), Some(dummy_table.as_path()));
        assert!(extras.no_engram);
        assert_eq!(extras.engram_cache_mib, Some(64));
        assert_eq!(extras.expert_cache_mib, Some(1024));
        assert_eq!(extras.prefill_chunk, Some(128));
        assert_eq!(extras.expert_io_threads, Some(4));
        // The explicit CLI flag takes precedence over the env.
        let other = dir.join("other-engram.ninfer");
        explicit.deepseek_engram_table = Some(other.clone());
        let extras = explicit.deepseek_extras_for(&deepseek);
        assert_eq!(extras.engram_table.as_deref(), Some(other.as_path()));
        // LOKI_ENGRAM_TABLE is preferred over LOKI_DEEPSEEK_V41_ENGRAM.
        std::env::set_var("LOKI_ENGRAM_TABLE", &other);
        let rt_no_flag = test_runtime_flags();
        let extras = rt_no_flag.deepseek_extras_for(&deepseek);
        assert_eq!(extras.engram_table.as_deref(), Some(other.as_path()));

        restore();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v41_cli_flags_parse_and_resolve_extras() {
        let cli = Cli::try_parse_from([
            "loki",
            "--engram-table",
            "engram.ninfer",
            "--no-engram",
            "--engram-cache-mib",
            "64",
            "--expert-cache-mib",
            "1024",
            "--prefill-chunk",
            "128",
            "--expert-io-threads",
            "4",
            "run",
            "model.ninfer",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(
            cli.engram_table.as_deref(),
            Some(Path::new("engram.ninfer"))
        );
        assert!(cli.no_engram);
        assert_eq!(cli.engram_cache_mib, Some(64));
        assert_eq!(cli.expert_cache_mib, Some(1024));
        assert_eq!(cli.prefill_chunk, Some(128));
        assert_eq!(cli.expert_io_threads, 4);

        let defaults =
            Cli::try_parse_from(["loki", "run", "model.ninfer", "--prompt", "hi"]).unwrap();
        assert_eq!(defaults.engram_table, None);
        assert!(!defaults.no_engram);
        // Omitted caches/chunks use the RAM-aware/low-memory engine defaults.
        assert_eq!(defaults.engram_cache_mib, None);
        assert_eq!(defaults.expert_cache_mib, None);
        assert_eq!(defaults.prefill_chunk, None);
        assert_eq!(defaults.expert_io_threads, 8);
    }

    #[test]
    fn low_memory_flag_parses_with_boolish_values_and_env() {
        let on = Cli::try_parse_from(["loki", "--low-memory", "models"]).unwrap();
        assert!(on.low_memory);
        let eq = Cli::try_parse_from(["loki", "--low-memory=0", "models"]).unwrap();
        assert!(!eq.low_memory);
        let off = Cli::try_parse_from(["loki", "models"]).unwrap();
        assert!(!off.low_memory);
        assert_eq!(parse_boolish("yes"), Ok(true));
        assert_eq!(parse_boolish("off"), Ok(false));
        assert!(parse_boolish("maybe").is_err());
    }

    #[test]
    fn offload_flags_parse_and_validate() {
        let cli = Cli::try_parse_from([
            "loki",
            "--offload-mode",
            "cpu+disk",
            "--ram-budget-mib",
            "4096",
            "--moe-host-cache-mib",
            "1024",
            "--moe-expert-dir",
            "experts",
            "--prefetch-slots",
            "3",
            "--low-memory",
            "run",
            "model.gguf",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(cli.offload_mode, CliOffloadMode::CpuDisk);
        assert_eq!(OffloadMode::from(cli.offload_mode), OffloadMode::CpuDisk);
        assert_eq!(cli.ram_budget_mib, Some(4096));
        assert_eq!(cli.moe_host_cache_mib, Some(1024));
        assert_eq!(cli.moe_expert_dir.as_deref(), Some(Path::new("experts")));
        assert_eq!(cli.prefetch_slots, Some(3));
        assert!(cli.low_memory);

        let defaults =
            Cli::try_parse_from(["loki", "run", "model.gguf", "--prompt", "hi"]).unwrap();
        assert_eq!(defaults.offload_mode, CliOffloadMode::Auto);
        assert_eq!(defaults.ram_budget_mib, None);
        assert_eq!(defaults.moe_host_cache_mib, None);
        assert_eq!(defaults.moe_expert_dir, None);
        assert_eq!(defaults.prefetch_slots, None);
        assert!(!defaults.low_memory);

        for (mode, expected) in [
            ("auto", CliOffloadMode::Auto),
            ("cpu", CliOffloadMode::Cpu),
            ("gpu", CliOffloadMode::Gpu),
            ("gpu+ram", CliOffloadMode::GpuRam),
            ("gpu-ram", CliOffloadMode::GpuRam),
            ("cpu+gpu", CliOffloadMode::CpuGpu),
            ("gpu+disk", CliOffloadMode::GpuDisk),
            ("cpu-disk", CliOffloadMode::CpuDisk),
        ] {
            let cli = Cli::try_parse_from([
                "loki",
                "--offload-mode",
                mode,
                "run",
                "model.gguf",
                "--prompt",
                "hi",
            ])
            .unwrap();
            assert_eq!(cli.offload_mode, expected, "{mode}");
        }
        // MoE host cache explicitly accepts 0 (disable the cache).
        let cli = Cli::try_parse_from([
            "loki",
            "--moe-host-cache-mib",
            "0",
            "run",
            "model.gguf",
            "--prompt",
            "hi",
        ])
        .unwrap();
        assert_eq!(cli.moe_host_cache_mib, Some(0));

        for bad in [
            vec!["--ram-budget-mib", "0"],
            vec!["--ram-budget-mib", "lots"],
            vec!["--moe-host-cache-mib", "-1"],
            vec!["--prefetch-slots", "1"],
            vec!["--prefetch-slots", "5"],
            vec!["--offload-mode", "bogus"],
        ] {
            let mut args = vec!["loki"];
            args.extend(bad.iter().copied());
            args.extend(["run", "model.gguf", "--prompt", "hi"]);
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "expected parse failure for {bad:?}"
            );
        }
    }
}
