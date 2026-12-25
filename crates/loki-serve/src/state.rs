//! Shared server state, readiness/auth middleware and error responses.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use loki_engine::{
    Device, Engine, EngineOptions, GenerationStats, GpuLayers, GpuWeightFormat, KvCacheType,
    ModelInfo, MoeExpertFormat, MoeFastPath, OffloadMode, SpeculativeMode, DEFAULT_DRAFT_MAX,
};
use serde_json::json;

use crate::guard::{self, RequestScope};

/// Largest accepted request body unless configured: room for the images one
/// request may carry (64 MiB, a third more as base64) and a long conversation.
pub const DEFAULT_MAX_BODY_MIB: usize = 96;
/// Requests that may wait for a slot unless configured.
pub const DEFAULT_MAX_QUEUE: usize = 128;
/// Consecutive internal errors after which `/health` reports a failing server.
const FAILING_AFTER: u64 = 3;

pub const SERVER_VERSION: &str = concat!("loki ", env!("CARGO_PKG_VERSION"));

/// Runtime configuration for a `loki serve` instance.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: PathBuf,
    /// Public model id; defaults to the GGUF `general.name` (or architecture).
    pub model_alias: Option<String>,
    pub context_size: Option<usize>,
    pub api_key: Option<String>,
    /// Slots, or 0 for as many as the model leaves room for.
    pub max_concurrency: usize,
    pub device: Device,
    pub gpu_weights: GpuWeightFormat,
    /// GPU layer offload: `All` (default), `Fixed(0)` = CPU only, `Fixed(n)` =
    /// last `n` layers + head on GPU, or `Auto` = fit the VRAM budget.
    pub gpu_layers: GpuLayers,
    /// KV cache element format (`f16` default or `int8`).
    pub kv_type: KvCacheType,
    /// VRAM budget in MiB for `gpu_layers == GpuLayers::Auto`.
    pub vram_budget_mib: Option<u64>,
    /// Speculative decoding mode for greedy requests (`off`, `auto`, `prompt`, `draft`).
    pub speculative: SpeculativeMode,
    /// Resolved path to the draft GGUF model (used by `auto`/`draft` modes).
    pub draft_model: Option<PathBuf>,
    /// Maximum draft tokens proposed per speculative round.
    pub draft_max: usize,
    /// Directory for automatic per-slot prompt KV cache persistence across
    /// restarts (`--prompt-cache-dir`). `None` keeps the cache in memory only.
    pub prompt_cache_dir: Option<PathBuf>,
    /// Main memory for conversations that wait for a slot (`--parking-mib`).
    pub parking_mib: Option<u64>,
    /// Folder for what was read of conversations, and MiB for it (`--disk-cache-mib`).
    pub disk_cache: Option<loki_engine::DiskCache>,
    /// Directory for manual `POST /slots/{id}?action=save|restore` snapshots
    /// (`--slot-save-path`). Required for manual slot save/restore endpoints.
    pub slot_save_path: Option<PathBuf>,
    /// Directory enabling paged / streamed GPU KV cache with a disk tier
    /// (`--kv-page-dir`). `None` keeps the in-memory KV cache.
    pub kv_page_dir: Option<PathBuf>,
    /// GPU KV page-pool cap in MiB for paged KV (`--kv-pool-mib`).
    pub kv_pool_mib: Option<u64>,
    /// KV page target size in KiB for paged KV (`--kv-page-kib`).
    pub kv_page_kib: Option<u32>,
    /// GPU MoE expert-cache budget in MiB (`--moe-expert-cache-mib`).
    /// `None` uses remaining VRAM budget; `Some(0)` disables GPU MoE.
    pub moe_expert_cache_mib: Option<u64>,
    /// Host-RAM routed-expert LRU cache budget in MiB
    /// (`--host-expert-cache-mib`) for the `mimo2`/`deepseek_v41`/`glm5-next`
    /// GPU backends (`None` uses the unified RAM-aware default
    /// `min(cap, physical RAM / 8)`, 1 GiB fallback / low-memory cap;
    /// `Some(0)` disables the explicit host heap tier).
    pub host_expert_cache_mib: Option<u64>,
    /// MiMo-V2.6-Flash (`mimo2`) GPU batched-prefill chunk size in tokens
    /// (`--mimo2-prefill-chunk`, `1..=32`; `None` uses 16, or 4 in the
    /// low-memory profile).
    pub mimo2_prefill_chunk: Option<usize>,
    /// GPU MoE expert storage format (`--moe-expert-format`): `Auto` uses raw
    /// GGML blocks when supported, else packed `gpu_weights`.
    pub moe_expert_format: MoeExpertFormat,
    /// GPU MoE fast path (`--moe-fast-path`): `Auto` (default) uses
    /// device-side routing + resident fast path when eligible (including a
    /// layer-pinned partial prefix for partial caches or a complete cache that
    /// cannot be layer-aligned); `Off` forces the host-routed legacy path and
    /// disables partial pinning/preload.
    pub moe_fast_path: MoeFastPath,
    /// Materialization budget for Hugging Face SafeTensors synthesis
    /// (`--max-materialize-mib`); `None` uses the RAM-aware default
    /// `min(2 GiB, RAM/4)` (1 GiB in the low-memory profile).
    pub max_materialize_bytes: Option<u64>,
    /// Unified offload tiering mode (`--offload-mode`).
    pub offload_mode: OffloadMode,
    /// General host RAM tier budget in MiB (`--ram-budget-mib`).
    pub ram_budget_mib: Option<u64>,
    /// Host RAM LRU routed-expert cache budget in MiB for standard MoE
    /// (`--moe-host-cache-mib`).
    pub moe_host_cache_mib: Option<u64>,
    /// On-disk MoE expert record pack directory (`--moe-expert-dir`).
    pub moe_expert_dir: Option<PathBuf>,
    /// Disk prefetch ring depth (`--prefetch-slots`; 0 = default 2).
    pub prefetch_slots: u32,
    /// Explicit low-memory budget profile (`--low-memory` / `LOKI_LOW_MEMORY`).
    pub low_memory: bool,
    /// DeepSeek-V4.1 load extras (Engram companion path, cache budgets,
    /// prefill chunk, degraded mode); defaults auto-discover the sibling table.
    pub deepseek: loki_engine::DeepSeekLoadExtras,
    /// The same for a DeepSeek model that is chosen on the page.
    pub deepseek_if_chosen: loki_engine::DeepSeekLoadExtras,
    /// Optional multimodal-projection (`mmproj`) GGUF sidecar.
    pub mmproj: Option<PathBuf>,
    /// Pixels an input image is scaled down to; `None` chooses by model.
    pub image_max_pixels: Option<u64>,
    /// Requests that may wait for a slot (`--max-queue`); more get a 503.
    pub max_queue: usize,
    /// Largest accepted request body in MiB (`--max-body-mib`).
    pub max_body_mib: usize,
    /// Host names that browsers may use without an API key
    /// (`--allowed-hosts`), besides addresses and local names.
    pub allowed_hosts: Vec<String>,
    /// Open the chat page in the default browser (`--open`).
    pub open_browser: bool,
    /// Tools, files and skills for `/v1/agent`.
    pub agent: crate::agent::AgentConfig,
    /// Where models are looked for and downloaded to, for the settings of the page.
    pub models_dir: Option<PathBuf>,
    /// Keeps what was set on the page.
    pub settings_file: Option<PathBuf>,
}

impl ServerConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_path: model_path.into(),
            model_alias: None,
            context_size: None,
            api_key: None,
            max_concurrency: 1,
            device: Device::Auto,
            gpu_weights: GpuWeightFormat::Auto,
            gpu_layers: GpuLayers::All,
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::default(),
            draft_model: None,
            draft_max: DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            parking_mib: None,
            disk_cache: None,
            slot_save_path: None,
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
            deepseek: loki_engine::DeepSeekLoadExtras::default(),
            deepseek_if_chosen: loki_engine::DeepSeekLoadExtras::default(),
            mmproj: None,
            image_max_pixels: None,
            max_queue: DEFAULT_MAX_QUEUE,
            max_body_mib: DEFAULT_MAX_BODY_MIB,
            allowed_hosts: Vec::new(),
            open_browser: false,
            agent: crate::agent::AgentConfig::default(),
            models_dir: None,
            settings_file: None,
        }
    }
}

/// Every slot is taken and the queue is full.
#[derive(Debug)]
pub struct ServerBusy;

/// Counts a request as waiting until it is dropped, also when the client leaves.
struct Waiting<'a>(&'a AtomicUsize);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub struct RequestId(pub String);

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

impl RequestId {
    pub fn new() -> Self {
        let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mixed = t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self(format!("req_{:016x}{:04x}", mixed, n & 0xffff))
    }
}

impl Default for RequestId {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
pub struct Counters {
    pub requests_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub requests_processing: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub predicted_tokens_total: AtomicU64,
    pub prompt_nanos_total: AtomicU64,
    pub predicted_nanos_total: AtomicU64,
    pub decode_rounds_total: AtomicU64,
    pub prefix_cache_hit_tokens_total: AtomicU64,
    pub speculative_rounds_total: AtomicU64,
    pub draft_tokens_offered_total: AtomicU64,
    pub draft_tokens_accepted_total: AtomicU64,
}

impl Counters {
    pub fn record_success(&self, stats: &GenerationStats) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
        self.predicted_tokens_total
            .fetch_add(stats.completion_tokens as u64, Ordering::Relaxed);
        self.prompt_nanos_total.fetch_add(
            (stats.prompt_ms.max(0.0) * 1_000_000.0) as u64,
            Ordering::Relaxed,
        );
        self.predicted_nanos_total.fetch_add(
            (stats.decode_ms.max(0.0) * 1_000_000.0) as u64,
            Ordering::Relaxed,
        );
        self.decode_rounds_total.fetch_add(1, Ordering::Relaxed);
        self.prefix_cache_hit_tokens_total
            .fetch_add(stats.cached_prompt_tokens as u64, Ordering::Relaxed);
        self.speculative_rounds_total
            .fetch_add(stats.speculative_rounds as u64, Ordering::Relaxed);
        self.draft_tokens_offered_total
            .fetch_add(stats.draft_tokens_offered as u64, Ordering::Relaxed);
        self.draft_tokens_accepted_total
            .fetch_add(stats.draft_tokens_accepted as u64, Ordering::Relaxed);
    }

    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed_total.fetch_add(1, Ordering::Relaxed);
    }
}

pub struct SlotState {
    pub active_request: Option<String>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub model_alias: String,
}

struct InnerState {
    config: RwLock<Arc<ServerConfig>>,
    /// The configuration that the server was started with.
    started_with: Arc<ServerConfig>,
    pub(crate) control: crate::control::Control,
    engine: RwLock<Option<Engine>>,
    load_error: Mutex<Option<String>>,
    ready: AtomicBool,
    model_alias: RwLock<String>,
    loading_started: Mutex<Instant>,
    ready_at: Mutex<Option<Instant>>,
    pub counters: Counters,
    pub active: AtomicUsize,
    pub slot: Mutex<SlotState>,
    pub last_stats: Mutex<Option<GenerationStats>>,
    /// Admission lane serializing `/v1/cache/clear` against new request admission.
    /// Requests acquire it briefly to increment active counters via `begin_request`;
    /// clear holds it from the active check through the blocking clear.
    admission: tokio::sync::Mutex<()>,
    /// Bounds in-flight generations to the configured slot count so waiting
    /// requests do not pile up blocking-pool threads / prompt buffers.
    slot_semaphore: RwLock<Arc<tokio::sync::Semaphore>>,
    /// Requests waiting for a slot.
    waiting: AtomicUsize,
    /// Runs of agents, and who gets their events.
    listeners: crate::agent::Listeners,
    /// What is read before anybody asks: for work with helpers or without.
    ahead: Mutex<Option<(bool, crate::agent::Stop)>>,
    /// Programs that said that they use this server.
    guests: AtomicUsize,
    /// Conversations that `/v1/responses` can go on with.
    kept: crate::responses::Kept,
    /// Internal errors since the last request that succeeded.
    failures_in_a_row: AtomicU64,
}

#[derive(Clone)]
pub struct AppState {
    inner: Arc<InnerState>,
}

impl AppState {
    pub fn new(config: ServerConfig) -> Self {
        let started_with = config.clone();
        Self::started(config, started_with)
    }

    /// `started_with` is what the command line said, without the settings of the page.
    pub(crate) fn started(config: ServerConfig, started_with: ServerConfig) -> Self {
        let config_slots = config.max_concurrency;
        let config = Arc::new(config);
        let alias = config
            .model_alias
            .clone()
            .unwrap_or_else(|| "loki-model".to_string());
        Self {
            inner: Arc::new(InnerState {
                config: RwLock::new(Arc::clone(&config)),
                started_with: Arc::new(started_with),
                control: crate::control::Control::default(),
                engine: RwLock::new(None),
                load_error: Mutex::new(None),
                ready: AtomicBool::new(false),
                model_alias: RwLock::new(alias.clone()),
                loading_started: Mutex::new(Instant::now()),
                ready_at: Mutex::new(None),
                counters: Counters::default(),
                active: AtomicUsize::new(0),
                slot: Mutex::new(SlotState {
                    active_request: None,
                    prompt_tokens: 0,
                    generated_tokens: 0,
                    model_alias: alias,
                }),
                last_stats: Mutex::new(None),
                admission: tokio::sync::Mutex::new(()),
                slot_semaphore: RwLock::new(slots(config_slots)),
                waiting: AtomicUsize::new(0),
                listeners: crate::agent::Listeners::default(),
                ahead: Mutex::default(),
                guests: AtomicUsize::new(0),
                kept: crate::responses::Kept::default(),
                failures_in_a_row: AtomicU64::new(0),
            }),
        }
    }

    pub(crate) fn guests(&self) -> &AtomicUsize {
        &self.inner.guests
    }

    pub(crate) fn listeners(&self) -> &crate::agent::Listeners {
        &self.inner.listeners
    }

    /// Note what is read before anybody asks, or that this is over.
    pub(crate) fn note_ahead(&self, ahead: Option<(bool, crate::agent::Stop)>) {
        let mut now = self.inner.ahead.lock();
        **now.as_mut().unwrap_or_else(|error| error.get_mut()) = ahead;
    }

    /// Somebody asks: end what is read before that, unless it is for the same kind of work.
    pub(crate) fn make_way(&self, helpers: Option<bool>) {
        let ahead = self.inner.ahead.lock();
        let ahead = ahead.unwrap_or_else(|error| error.into_inner());
        if let Some((_, stop)) = ahead
            .as_ref()
            .filter(|(for_them, _)| helpers != Some(*for_them))
        {
            stop.stop();
        }
    }

    /// Nothing is asked, and nothing waits.
    pub(crate) fn is_idle(&self) -> bool {
        self.counters_snapshot().2 == 0
            && self.waiting_requests() == 0
            && self.listeners().runs() == 0
    }

    /// The configuration of now: the page can change it.
    pub fn config(&self) -> Arc<ServerConfig> {
        let config = self.inner.config.read();
        Arc::clone(&config.unwrap_or_else(|error| error.into_inner()))
    }

    pub(crate) fn started_with(&self) -> Arc<ServerConfig> {
        Arc::clone(&self.inner.started_with)
    }

    pub(crate) fn control(&self) -> &crate::control::Control {
        &self.inner.control
    }

    pub(crate) fn set_config(&self, config: ServerConfig) {
        if let Ok(mut current) = self.inner.config.write() {
            *current = Arc::new(config);
        }
    }

    /// Take the engine away, so that another one can be loaded: from now on the server
    /// answers that the model is loading.
    pub(crate) fn take_engine(&self) -> Option<Engine> {
        self.inner.ready.store(false, Ordering::Release);
        if let Ok(mut error) = self.inner.load_error.lock() {
            *error = None;
        }
        if let Ok(mut started) = self.inner.loading_started.lock() {
            *started = Instant::now();
        }
        if let Ok(mut ready) = self.inner.ready_at.lock() {
            *ready = None;
        }
        self.inner.engine.write().ok()?.take()
    }

    pub fn model_alias(&self) -> String {
        self.inner
            .model_alias
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// The model in use has the name `loki` as well, so that the settings of other programs
    /// stay right when another model is loaded.
    pub fn answers_to(&self, name: &str) -> bool {
        name.eq_ignore_ascii_case("loki") || name == self.model_alias()
    }

    pub(crate) fn kept(&self) -> &crate::responses::Kept {
        &self.inner.kept
    }

    pub fn set_engine(&self, engine: Engine) {
        let config = self.config();
        let alias = config
            .model_alias
            .clone()
            .filter(|a| !a.is_empty())
            .unwrap_or_else(|| {
                let info = engine.info();
                if !info.name.is_empty() {
                    info.name.clone()
                } else if !info.architecture.is_empty() {
                    info.architecture.clone()
                } else {
                    "loki-model".to_string()
                }
            });
        if let Ok(mut g) = self.inner.model_alias.write() {
            *g = alias.clone();
        }
        if let Ok(mut s) = self.inner.slot.lock() {
            s.model_alias = alias;
        }
        if let Ok(mut semaphore) = self.inner.slot_semaphore.write() {
            // Requests that wait already are let in by the first one.
            let count = config.max_concurrency;
            let count = if count == 0 {
                engine.max_slots()
            } else {
                count
            };
            if semaphore.available_permits() == 0 {
                semaphore.add_permits(count);
            } else {
                *semaphore = slots(count);
            }
        }
        self.inner.failures_in_a_row.store(0, Ordering::Relaxed);
        if let Ok(mut g) = self.inner.engine.write() {
            *g = Some(engine);
        }
        if let Ok(mut r) = self.inner.ready_at.lock() {
            *r = Some(Instant::now());
        }
        self.inner.ready.store(true, Ordering::Release);
    }

    pub fn set_error(&self, message: String) {
        if let Ok(mut g) = self.inner.load_error.lock() {
            *g = Some(message);
        }
    }

    /// No model has been chosen yet.
    pub fn is_empty(&self) -> bool {
        !self.inner.control.changing() && self.config().model_path.as_os_str().is_empty()
    }

    pub fn is_ready(&self) -> bool {
        self.inner.ready.load(Ordering::Acquire)
    }

    pub fn load_error(&self) -> Option<String> {
        self.inner.load_error.lock().ok().and_then(|g| g.clone())
    }

    pub fn engine(&self) -> Option<Engine> {
        self.inner.engine.read().ok().and_then(|g| g.clone())
    }

    /// Engine info once loaded, without cloning the model handle.
    pub fn with_engine<R>(&self, f: impl FnOnce(&Engine) -> R) -> Option<R> {
        let guard = self.inner.engine.read().ok()?;
        guard.as_ref().map(f)
    }

    pub fn require_engine(&self) -> Result<Engine, String> {
        self.engine()
            .ok_or_else(|| "model is not ready".to_string())
    }

    pub fn model_info(&self) -> Option<ModelInfo> {
        self.engine().map(|e| e.info().clone())
    }

    pub fn uptime_seconds(&self) -> f64 {
        match self.inner.ready_at.lock().ok().and_then(|g| *g) {
            Some(t) => t.elapsed().as_secs_f64(),
            None => 0.0,
        }
    }

    pub fn loading_seconds(&self) -> f64 {
        let started = self.inner.loading_started.lock();
        let started = *started.unwrap_or_else(|error| error.into_inner());
        match self.inner.ready_at.lock().ok().and_then(|g| *g) {
            Some(t) => t.saturating_duration_since(started).as_secs_f64(),
            None => started.elapsed().as_secs_f64(),
        }
    }

    /// Slots of the engine or, before it is there, the configured ones.
    pub fn max_concurrency(&self) -> usize {
        self.with_engine(Engine::max_slots)
            .unwrap_or(self.config().max_concurrency)
            .max(1)
    }

    pub fn api_key(&self) -> Option<&str> {
        let key = self.inner.started_with.api_key.as_deref();
        key.filter(|key| !key.is_empty())
    }

    pub fn is_authorized(&self, req: &Request) -> bool {
        let Some(expected) = self.api_key() else {
            return true;
        };
        guard::keys(req.headers()).any(|key| {
            guard::same_key(key, expected) || guard::same_key(crate::work::split(key).0, expected)
        })
    }

    pub fn tokenize_prompt(&self, prompt: &str) -> Option<Vec<u32>> {
        self.with_engine(|e| e.tokenizer().encode_raw(prompt))
    }

    /// Wait for one of the configured generation slots before spawning a
    /// blocking worker. The returned permit is held by the generation guard (or
    /// request scope) and released when the stream completes or is dropped.
    /// Fails at once when `max_queue` requests are waiting already.
    pub async fn acquire_slot_permit(
        &self,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, ServerBusy> {
        let slots = self.inner.slot_semaphore.read();
        let slots = Arc::clone(&slots.unwrap_or_else(|error| error.into_inner()));
        if let Ok(permit) = slots.clone().try_acquire_owned() {
            return Ok(permit);
        }
        let ahead = self.inner.waiting.fetch_add(1, Ordering::Relaxed);
        let _waiting = Waiting(&self.inner.waiting);
        if ahead >= self.max_queue() {
            return Err(ServerBusy);
        }
        Ok(slots
            .acquire_owned()
            .await
            .expect("slot semaphore is never closed"))
    }

    /// Requests waiting for a slot.
    pub fn waiting_requests(&self) -> usize {
        self.inner.waiting.load(Ordering::Relaxed)
    }

    /// Requests that may wait before further ones are turned away.
    pub fn max_queue(&self) -> usize {
        self.inner.started_with.max_queue
    }

    /// Note whether the engine served a request or broke down on it. Requests
    /// that were at fault themselves count as served.
    pub fn note_engine_outcome(&self, served: bool) {
        if served {
            self.inner.failures_in_a_row.store(0, Ordering::Relaxed);
        } else {
            self.inner.failures_in_a_row.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Why the server cannot be expected to serve the next request, if so.
    pub fn failing(&self) -> Option<&'static str> {
        if loki_engine::gpu_device_lost() {
            Some("the GPU device was lost; restart the server")
        } else if self.inner.failures_in_a_row.load(Ordering::Relaxed) >= FAILING_AFTER {
            Some("the last requests all failed with internal errors; see the server log")
        } else {
            None
        }
    }

    /// Mark a request as running on the single execution lane. Serialized against
    /// `/v1/cache/clear` via the admission mutex: a clear either sees this request in
    /// `requests_processing` and returns 409, or holds admission until it finishes so
    /// no request can start between the active check and cache/file removal.
    pub async fn begin_request(&self, rid: &str, prompt_tokens: usize) {
        let _admission = self.inner.admission.lock().await;
        self.inner
            .counters
            .requests_processing
            .fetch_add(1, Ordering::Relaxed);
        self.inner.active.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut slot) = self.inner.slot.lock() {
            slot.active_request = Some(rid.to_string());
            slot.prompt_tokens = prompt_tokens;
            slot.generated_tokens = 0;
        }
    }

    /// Hold the request-admission lane exclusively (used by `/v1/cache/clear`).
    pub async fn lock_admission(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.inner.admission.lock().await
    }

    /// Publish completion counters and release the lane.
    pub fn finish_request(&self, result: &Result<loki_engine::GenerationOutput, String>) {
        match result {
            Ok(out) => {
                self.inner.counters.record_success(&out.stats);
                if let Ok(mut slot) = self.inner.slot.lock() {
                    slot.generated_tokens = out.stats.completion_tokens;
                }
                if let Ok(mut last) = self.inner.last_stats.lock() {
                    *last = Some(out.stats.clone());
                }
            }
            Err(_) => self.inner.counters.record_failure(),
        }
        if let Ok(mut slot) = self.inner.slot.lock() {
            slot.active_request = None;
        }
        self.inner.active.fetch_sub(1, Ordering::Relaxed);
        self.inner
            .counters
            .requests_processing
            .fetch_sub(1, Ordering::Relaxed);
    }

    pub fn last_stats(&self) -> Option<GenerationStats> {
        self.inner.last_stats.lock().ok().and_then(|g| g.clone())
    }

    pub fn record_success(&self, stats: &GenerationStats) {
        self.inner.counters.record_success(stats);
    }

    pub fn prefix_cache_hit_tokens_total(&self) -> u64 {
        self.inner
            .counters
            .prefix_cache_hit_tokens_total
            .load(Ordering::Relaxed)
    }

    pub fn speculative_rounds_total(&self) -> u64 {
        self.inner
            .counters
            .speculative_rounds_total
            .load(Ordering::Relaxed)
    }

    pub fn draft_tokens_offered_total(&self) -> u64 {
        self.inner
            .counters
            .draft_tokens_offered_total
            .load(Ordering::Relaxed)
    }

    pub fn draft_tokens_accepted_total(&self) -> u64 {
        self.inner
            .counters
            .draft_tokens_accepted_total
            .load(Ordering::Relaxed)
    }

    /// `(is_processing, prompt_tokens, generated_tokens)` for slot 0.
    pub fn slot_snapshot(&self) -> (bool, usize, usize) {
        match self.inner.slot.lock() {
            Ok(s) => (
                s.active_request.is_some(),
                s.prompt_tokens,
                s.generated_tokens,
            ),
            Err(_) => (false, 0, 0),
        }
    }

    pub fn counters_snapshot(&self) -> (u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) {
        let c = &self.inner.counters;
        (
            c.requests_total.load(Ordering::Relaxed),
            c.requests_failed_total.load(Ordering::Relaxed),
            c.requests_processing.load(Ordering::Relaxed),
            c.prompt_tokens_total.load(Ordering::Relaxed),
            c.predicted_tokens_total.load(Ordering::Relaxed),
            c.prompt_nanos_total.load(Ordering::Relaxed),
            c.predicted_nanos_total.load(Ordering::Relaxed),
            c.decode_rounds_total.load(Ordering::Relaxed),
            self.inner.active.load(Ordering::Relaxed) as u64,
            self.max_concurrency() as u64,
        )
    }
}

/// Wait (polling) until the background model load completes.
pub async fn wait_ready(state: &AppState) -> Result<Engine, String> {
    loop {
        if state.is_ready() {
            if let Some(e) = state.engine() {
                return Ok(e);
            }
        }
        if let Some(err) = state.load_error() {
            return Err(err);
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Spawn the blocking model load on the Tokio blocking pool.
pub fn spawn_model_load(
    state: AppState,
    model_path: PathBuf,
    context_size: Option<usize>,
    device: Device,
) -> tokio::sync::oneshot::Receiver<String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::task::spawn_blocking(move || {
        match without_panic(|| load_engine(&state.config(), model_path, context_size, device)) {
            Ok(engine) => {
                state.set_engine(engine);
                // Dropping `tx` without sending signals success to the server loop.
            }
            Err(message) => {
                state.set_error(message.clone());
                let _ = tx.send(message);
            }
        }
    });
    rx
}

/// Load the model of a configuration.
pub(crate) fn load_engine(
    config: &ServerConfig,
    model_path: PathBuf,
    context_size: Option<usize>,
    device: Device,
) -> Result<Engine, loki_engine::EngineError> {
    let options = EngineOptions {
        context_size,
        device,
        max_slots: config.max_concurrency,
        prompt_cache: true,
        gpu_weights: config.gpu_weights,
        gpu_layers: config.gpu_layers,
        kv_type: config.kv_type,
        vram_budget_mib: config.vram_budget_mib,
        speculative: config.speculative,
        draft_model: config.draft_model.clone(),
        mmproj: config.mmproj.clone(),
        image_max_pixels: config.image_max_pixels,
        draft_max: config.draft_max,
        prompt_cache_dir: config.prompt_cache_dir.clone(),
        parking_mib: config.parking_mib,
        disk_cache: config.disk_cache.clone(),
        kv_page_dir: config.kv_page_dir.clone(),
        kv_pool_mib: config.kv_pool_mib,
        kv_page_kib: config.kv_page_kib,
        moe_expert_cache_mib: config.moe_expert_cache_mib,
        host_expert_cache_mib: config.host_expert_cache_mib,
        mimo2_prefill_chunk: config.mimo2_prefill_chunk,
        moe_expert_format: config.moe_expert_format,
        moe_fast_path: config.moe_fast_path,
        max_materialize_bytes: config.max_materialize_bytes,
        offload_mode: config.offload_mode,
        ram_budget_mib: config.ram_budget_mib,
        moe_host_cache_mib: config.moe_host_cache_mib,
        moe_expert_dir: config.moe_expert_dir.clone(),
        prefetch_slots: config.prefetch_slots,
        low_memory: config.low_memory,
    };
    Engine::load_with_engram(&model_path, options, &config.deepseek)
}

fn slots(count: usize) -> Arc<tokio::sync::Semaphore> {
    Arc::new(tokio::sync::Semaphore::new(count))
}

/// The result of `load`, whose panics are errors like all others: without one the
/// server would answer for ever that the model is still loading.
pub(crate) fn without_panic<T, E: std::fmt::Display>(
    load: impl FnOnce() -> Result<T, E>,
) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(load)) {
        Ok(result) => result.map_err(|err| err.to_string()),
        Err(payload) => {
            let reason = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unknown reason");
            Err(format!("internal error: {reason}"))
        }
    }
}

pub fn json_response(status: StatusCode, value: serde_json::Value) -> Response {
    let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = (status, [(header::CONTENT_TYPE, "application/json")], body).into_response();
    if let Ok(v) = HeaderValue::from_str(SERVER_VERSION) {
        resp.headers_mut().insert("x-loki-version", v);
    }
    resp
}

pub fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
    rid: &RequestId,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": null,
            "code": code,
        }
    });
    let mut resp = json_response(status, body);
    if let Ok(v) = HeaderValue::from_str(&rid.0) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

pub fn anthropic_error(
    status: StatusCode,
    err_type: &str,
    message: impl Into<String>,
    rid: &RequestId,
) -> Response {
    let body = json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message.into(),
        },
        "request_id": rid.0,
    });
    let mut resp = json_response(status, body);
    if let Ok(v) = HeaderValue::from_str(&rid.0) {
        resp.headers_mut().insert("request-id", v.clone());
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

fn is_anthropic_path(path: &str) -> bool {
    path.contains("/v1/messages")
}

/// The answer to a request that finds every slot taken and the queue full.
pub fn busy_response(anthropic: bool, rid: &RequestId) -> Response {
    let msg = "The server is busy: all slots are taken and the queue is full. Retry shortly.";
    let mut resp = if anthropic {
        let overloaded = StatusCode::from_u16(529).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
        anthropic_error(overloaded, "overloaded_error", msg, rid)
    } else {
        openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "server_busy",
            msg,
            rid,
        )
    };
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("2"));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_while_loading_is_an_error() {
        let failed = without_panic(|| -> Result<(), String> { panic!("no {}", "memory") });
        assert_eq!(failed.unwrap_err(), "internal error: no memory");
        let refused = without_panic(|| Err::<(), _>("not a model"));
        assert_eq!(refused.unwrap_err(), "not a model");
        assert_eq!(without_panic(|| Ok::<_, String>(1)), Ok(1));
    }

    #[test]
    fn server_config_low_memory_defaults_and_roundtrip() {
        let mut config = ServerConfig::new("model.gguf");
        assert!(!config.low_memory);
        config.low_memory = true;
        assert!(config.low_memory);
        assert_eq!(config.max_concurrency, 1);
    }
}

/// Global middleware: request id, readiness gate, API-key auth and version headers.
pub async fn guard_middleware(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Response {
    let rid = RequestId::new();
    let path = req.uri().path().to_string();
    let anthropic = is_anthropic_path(&path);
    req.extensions_mut().insert(rid.clone());
    let config = state.config();
    let scope = RequestScope::of(&req, config.max_body_mib);
    let page = crate::page::file(&req);
    // Another model can be chosen while there is none.
    let settings = path == "/v1/skills" || path.starts_with("/v1/server");
    let foreign = match state.api_key() {
        None if path != "/health" => {
            guard::check_browser_origin(req.headers(), &config.host, &config.allowed_hosts).err()
        }
        _ => None,
    };

    let mut resp = if let Some(msg) = foreign {
        if anthropic {
            anthropic_error(StatusCode::FORBIDDEN, "permission_error", msg, &rid)
        } else {
            openai_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "host_not_allowed",
                msg,
                &rid,
            )
        }
    } else if let Some(page) = page {
        page
    } else if !state.is_ready() && !(settings && state.is_authorized(&req)) {
        if state.is_empty() {
            let msg = "No model is loaded. Choose one on the page of this server.";
            if anthropic {
                anthropic_error(StatusCode::SERVICE_UNAVAILABLE, "api_error", msg, &rid)
            } else {
                openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
                    "no_model",
                    msg,
                    &rid,
                )
            }
        } else if let Some(err) = state.load_error() {
            let msg = format!("The model failed to load: {err}");
            if anthropic {
                anthropic_error(StatusCode::SERVICE_UNAVAILABLE, "api_error", msg, &rid)
            } else {
                openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
                    "model_load_failed",
                    msg,
                    &rid,
                )
            }
        } else {
            let msg = "The model is still loading. Retry shortly.";
            let mut resp = if anthropic {
                anthropic_error(StatusCode::SERVICE_UNAVAILABLE, "api_error", msg, &rid)
            } else {
                openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
                    "model_loading",
                    msg,
                    &rid,
                )
            };
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("2"));
            resp
        }
    } else if path != "/health" && !state.is_authorized(&req) {
        if anthropic {
            anthropic_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
                &rid,
            )
        } else {
            openai_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid_api_key",
                "Invalid or missing API key",
                &rid,
            )
        }
    } else if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        resp.headers_mut().insert(
            header::ALLOW,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        resp
    } else {
        scope.run(next.run(req)).await
    };

    if let Ok(v) = HeaderValue::from_str(&rid.0) {
        resp.headers_mut().insert("x-request-id", v.clone());
        if anthropic {
            resp.headers_mut().insert("request-id", v);
        }
    }
    if let Ok(v) = HeaderValue::from_str(SERVER_VERSION) {
        resp.headers_mut().insert("x-loki-version", v);
    }
    resp
}
