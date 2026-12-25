//! Loki HTTP server: OpenAI, Anthropic and llama.cpp-compatible endpoints.

#![recursion_limit = "512"]

pub mod agent;
pub mod common;
pub mod compat;
mod control;
mod gemini;
mod guard;
mod memory;
pub mod messages;
pub mod multimodal;
pub mod openai;
mod output;
mod page;
pub mod responses;
pub mod state;
pub mod stream;
mod tools;
pub mod work;

use std::future::IntoFuture;
use std::path::PathBuf;

use anyhow::Context;
use axum::extract::DefaultBodyLimit;
use axum::routing::{delete, get, post, put};
use axum::{middleware, Router};
use loki_engine::{GpuLayers, KvCacheType, DEFAULT_VRAM_BUDGET_MIB};

pub use output::AnswerSplitter;
pub use state::{
    spawn_model_load, wait_ready, AppState, ServerConfig, DEFAULT_MAX_BODY_MIB, DEFAULT_MAX_QUEUE,
    SERVER_VERSION,
};

/// Build the full Axum router around a (possibly still loading) state.
pub fn router(state: AppState) -> Router {
    let layer_state = state.clone();
    Router::new()
        .route("/health", get(compat::health))
        .route("/props", get(compat::props))
        .route("/metrics", get(compat::metrics))
        .route("/slots", get(compat::slots))
        .route("/slots/{id}", post(compat::slot_action))
        .route("/stats", get(compat::stats))
        .route("/v1/load", get(compat::load_snapshot))
        .route("/v1/cache/clear", post(compat::clear_cache))
        .route("/v1/models", get(compat::list_models))
        .route("/v1/models/{id}", get(compat::get_model))
        .route("/v1/models/{id}/residency", get(compat::model_residency))
        .route("/tokenize", post(compat::tokenize))
        .route("/v1/tokenize", post(compat::tokenize))
        .route("/detokenize", post(compat::detokenize))
        .route("/v1/detokenize", post(compat::detokenize))
        .route("/apply-template", post(compat::apply_template))
        .route("/v1/apply-template", post(compat::apply_template))
        .route("/completion", post(compat::completion))
        .route("/completions", post(compat::completion))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/messages", post(messages::messages))
        .route(
            "/v1/agent",
            get(agent::routes::about).post(agent::routes::agent),
        )
        .route("/v1/agent/events", get(agent::routes::listen))
        .route("/v1/guest", get(compat::guest))
        .route("/v1/agent/stop", post(agent::routes::stop))
        .route(
            "/v1/agent/files/{chat}",
            get(agent::routes::list_files).delete(agent::routes::delete_files),
        )
        .route(
            "/v1/agent/files/{chat}/{*path}",
            get(agent::routes::get_file).put(agent::routes::put_file),
        )
        .route("/v1/server", get(control::about).post(control::change))
        .route(
            "/v1/server/download",
            post(control::download).delete(control::end_download),
        )
        .route("/v1/skills", get(control::skills))
        .route(
            "/v1/skills/{name}",
            put(control::put_skill).delete(control::delete_skill),
        )
        .route("/v1/memory", get(control::memories))
        .route(
            "/v1/memory/{name}",
            post(control::remember).delete(control::forget_all),
        )
        .route("/v1/memory/{name}/{id}", delete(control::forget_one))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1beta/models", get(gemini::models))
        .route(
            "/v1beta/models/{model}",
            get(gemini::model).post(gemini::call),
        )
        // Doubled `/v1/v1/...` aliases for clients that append `/v1` to an
        // OpenAI-style base URL.
        .route("/v1/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/v1/completions", post(openai::completions))
        .route("/v1/v1/responses", post(responses::responses))
        .route("/v1/v1/models", get(compat::list_models))
        .route("/v1/v1/models/{id}", get(compat::get_model))
        .route("/v1/v1/load", get(compat::load_snapshot))
        .route("/v1/v1/cache/clear", post(compat::clear_cache))
        .route("/v1/v1/messages", post(messages::messages))
        .route("/v1/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1/v1/apply-template", post(compat::apply_template))
        .fallback(compat::fallback)
        .layer(DefaultBodyLimit::max(
            state.config().max_body_mib.saturating_mul(1 << 20),
        ))
        .layer(middleware::from_fn_with_state(
            layer_state,
            state::guard_middleware,
        ))
        .with_state(state)
}

/// Resolves when the user, the console or the service manager asks to stop.
async fn stop_requested() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => tokio::select! {
                _ = ctrl_c => {}
                _ = terminate.recv() => {}
            },
            Err(_) => drop(ctrl_c.await),
        }
    }
    #[cfg(windows)]
    {
        use tokio::signal::windows;
        match (
            windows::ctrl_break(),
            windows::ctrl_close(),
            windows::ctrl_shutdown(),
        ) {
            (Ok(mut brk), Ok(mut close), Ok(mut shutdown)) => tokio::select! {
                _ = ctrl_c => {}
                _ = brk.recv() => {}
                _ = close.recv() => {}
                _ = shutdown.recv() => {}
            },
            _ => drop(ctrl_c.await),
        }
    }
    #[cfg(not(any(unix, windows)))]
    drop(ctrl_c.await);
}

/// Wait for a stop request. Requests in progress finish after it; a second
/// request ends the process at once, and so does the first while the model is
/// loading, which cannot be interrupted.
async fn shutdown_signal(state: AppState) {
    stop_requested().await;
    if !state.is_ready() {
        tracing::info!("stopped while the model was loading");
        std::process::exit(0);
    }
    let unfinished = state.counters_snapshot().2 as usize + state.waiting_requests();
    if unfinished > 0 {
        tracing::info!(
            "stopping after {unfinished} unfinished request(s); press Ctrl+C again to stop now"
        );
    }
    tokio::spawn(async {
        stop_requested().await;
        std::process::exit(130);
    });
}

/// Resolves once the GPU driver has dropped the device the model runs on.
async fn gpu_lost() {
    while !loki_engine::gpu_device_lost() {
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
}

/// Bind the listener, start loading the model in the background, then serve.
///
/// The port is bound before weights load so address conflicts fail fast. If
/// loading fails the server exits with an error; while loading every request
/// receives HTTP 503 (`model_loading`) with `Retry-After: 2`. The function ends
/// the process itself in the cases named in `shutdown_signal`, and returns an
/// error when the GPU is lost, so that a service manager can start it again.
///
/// Without a model it waits until one is chosen on the page.
pub async fn serve(config: ServerConfig) -> anyhow::Result<()> {
    let server = Server::bind(config).await?;
    let stop = shutdown_signal(server.state.clone());
    server.run(stop).await
}

/// A server that has its address and loads its model.
pub struct Server {
    listener: tokio::net::TcpListener,
    address: std::net::SocketAddr,
    state: AppState,
    config: ServerConfig,
    failed: Option<tokio::sync::oneshot::Receiver<String>>,
}

impl Server {
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// Where its model is; empty if there is none yet.
    pub fn model(&self) -> &std::path::Path {
        &self.config.model_path
    }

    pub async fn bind(config: ServerConfig) -> anyhow::Result<Self> {
        bind(config).await
    }

    /// Answer requests until `stop` resolves, and what is in progress then.
    pub async fn run(
        self,
        stop: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> anyhow::Result<()> {
        run(self, stop).await
    }
}

async fn bind(config: ServerConfig) -> anyhow::Result<Server> {
    let started_with = config.clone();
    let config = control::with_kept(config);
    if config.agent.workspace.is_some()
        && config.api_key.as_deref().unwrap_or("").is_empty()
        && !guard::is_loopback_bind(&config.host)
    {
        anyhow::bail!(
            "--workspace together with --host {} needs an --api-key: without it anyone on the \
             network could read and change the files of the folder.",
            config.host
        );
    }
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let local_addr = listener.local_addr().unwrap_or_else(|_| {
        addr.parse()
            .unwrap_or_else(|_| std::net::SocketAddr::from(([127, 0, 0, 1], 8080)))
    });
    let preflight_warnings = match memory::preflight_server_config(&config) {
        Ok(warnings) => warnings,
        Err(msg) => anyhow::bail!(msg),
    };
    for warning in &preflight_warnings {
        tracing::warn!("{warning}");
    }
    let state = AppState::started(config.clone(), started_with);
    let no_model = config.model_path.as_os_str().is_empty();
    let fail_rx = (!no_model).then(|| {
        spawn_model_load(
            state.clone(),
            config.model_path.clone(),
            config.context_size,
            config.device,
        )
    });
    let gpu_layers = match config.gpu_layers {
        GpuLayers::Fixed(n) => format!(", gpu layers {n}"),
        GpuLayers::Auto => format!(
            ", gpu layers auto (budget {} MiB)",
            config.vram_budget_mib.unwrap_or(DEFAULT_VRAM_BUDGET_MIB)
        ),
        GpuLayers::All => String::new(),
    };
    let kv_type = if config.kv_type == KvCacheType::Int8 {
        ", kv int8"
    } else {
        ""
    };
    let draft = match (&config.draft_model, config.speculative) {
        (Some(p), loki_engine::SpeculativeMode::Auto)
        | (Some(p), loki_engine::SpeculativeMode::Draft) => {
            format!(", draft model {}", p.display())
        }
        _ => String::new(),
    };
    let low_memory =
        if config.low_memory || loki_engine::memory::HostMemory::cached().low_memory_by_default() {
            ", low-memory profile"
        } else {
            ""
        };
    let paging = match &config.kv_page_dir {
        Some(dir) => {
            let mut s = format!(", kv paging dir {}", dir.display());
            if let Some(mib) = config.kv_pool_mib {
                s.push_str(&format!(", pool {mib} MiB"));
            }
            if let Some(kib) = config.kv_page_kib {
                s.push_str(&format!(", page {kib} KiB"));
            }
            s
        }
        None => String::new(),
    };
    let slot_caches = match (&config.prompt_cache_dir, &config.slot_save_path) {
        (Some(pcache), Some(save)) => {
            format!(
                ", prompt cache dir {}, slot save path {}",
                pcache.display(),
                save.display()
            )
        }
        (Some(pcache), None) => format!(", prompt cache dir {}", pcache.display()),
        (None, Some(save)) => format!(", slot save path {}", save.display()),
        (None, None) => String::new(),
    };
    tracing::info!(
        "loki serve listening on http://{local_addr} ({}, device {}, slots {}{}{}{}{}, speculative {}{}{})",
        if no_model {
            "no model yet: choose one on the page".to_owned()
        } else {
            format!("loading {}", config.model_path.display())
        },
        config.device,
        match config.max_concurrency {
            0 => "auto".to_string(),
            slots => slots.to_string(),
        },
        gpu_layers,
        kv_type,
        low_memory,
        paging,
        config.speculative,
        draft,
        slot_caches
    );
    if config.api_key.as_deref().unwrap_or("").is_empty() && !guard::is_loopback_bind(&config.host)
    {
        tracing::warn!(
            "{} can be reached from other computers and no --api-key is set: anyone on the network can use the model",
            config.host
        );
    }
    let page = page::url(local_addr);
    tracing::info!("chat page: {page}");
    Ok(Server {
        listener,
        address: local_addr,
        state,
        config,
        failed: fail_rx,
    })
}

async fn run(
    server: Server,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let Server {
        listener,
        address,
        state,
        config,
        failed,
    } = server;
    if config.open_browser {
        let page = page::url(address);
        if let Err(err) = page::open_in_browser(&page) {
            tracing::warn!("could not open the browser: {err}");
        }
    }
    let app = router(state.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(stop)
        .into_future();
    tokio::pin!(server);

    let load_failure = async move {
        match failed {
            Some(failed) => match failed.await {
                Ok(err) => Some(err),
                // Dropping the sender means the model loaded successfully.
                Err(_) => std::future::pending::<Option<String>>().await,
            },
            None => std::future::pending::<Option<String>>().await,
        }
    };
    tokio::pin!(load_failure);

    tokio::select! {
        res = &mut server => {
            res.context("HTTP server error")?;
        }
        err = &mut load_failure => {
            if let Some(msg) = err {
                anyhow::bail!("failed to load model '{}': {msg}", config.model_path.display());
            }
        }
        () = gpu_lost() => {
            anyhow::bail!("the GPU driver dropped the device; start the server again");
        }
    }
    if let Some(engine) = state.engine() {
        let _ = tokio::task::spawn_blocking(move || engine.keep_now()).await;
    }
    Ok(())
}

/// Convenience helper used by tests: bind an ephemeral port and return the
/// address plus a shutdown handle.
pub async fn start_server(
    config: ServerConfig,
) -> anyhow::Result<(
    std::net::SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
)> {
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let local_addr = listener.local_addr()?;
    let preflight_warnings = match memory::preflight_server_config(&config) {
        Ok(warnings) => warnings,
        Err(msg) => anyhow::bail!(msg),
    };
    for warning in &preflight_warnings {
        tracing::warn!("{warning}");
    }
    let state = AppState::new(config.clone());
    let fail_rx = spawn_model_load(
        state.clone(),
        config.model_path.clone(),
        config.context_size,
        config.device,
    );
    let app = router(state).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let server = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .into_future();
        tokio::pin!(server);
        let load_failure = async move {
            match fail_rx.await {
                Ok(err) => Some(err),
                Err(_) => std::future::pending::<Option<String>>().await,
            }
        };
        tokio::pin!(load_failure);
        tokio::select! {
            res = &mut server => res.context("HTTP server error")?,
            err = &mut load_failure => {
                if let Some(msg) = err {
                    anyhow::bail!("failed to load model: {msg}");
                }
            }
        }
        Ok(())
    });
    Ok((local_addr, tx, handle))
}

/// Load a model synchronously (for one-shot CLI commands) with the default
/// capacity rule: the context the model was trained for where its memory can grow,
/// else what fits into spare memory, unless `context_size` is set.
pub fn load_engine(
    path: PathBuf,
    context_size: Option<usize>,
    device: loki_engine::Device,
) -> Result<loki_engine::Engine, loki_engine::EngineError> {
    loki_engine::Engine::load(
        path,
        loki_engine::EngineOptions {
            context_size,
            device,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: loki_engine::GpuWeightFormat::F16,
            gpu_layers: loki_engine::GpuLayers::All,
            kv_type: loki_engine::KvCacheType::F16,
            vram_budget_mib: None,
            speculative: loki_engine::SpeculativeMode::default(),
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
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use serde_json::Value;
    use tower::ServiceExt;

    fn loading_state() -> AppState {
        AppState::new(ServerConfig {
            deepseek: Default::default(),
            host: "127.0.0.1".to_string(),
            port: 0,
            model_path: PathBuf::from("nonexistent.gguf"),
            model_alias: Some("test-model".to_string()),
            context_size: Some(128),
            api_key: Some("secret".to_string()),
            max_concurrency: 1,
            device: loki_engine::Device::Auto,
            gpu_weights: loki_engine::GpuWeightFormat::F16,
            gpu_layers: loki_engine::GpuLayers::All,
            kv_type: loki_engine::KvCacheType::F16,
            vram_budget_mib: None,
            speculative: loki_engine::SpeculativeMode::default(),
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: loki_engine::DEFAULT_DRAFT_MAX,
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
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
            ..ServerConfig::new("nonexistent.gguf")
        })
    }

    async fn call(
        app: &Router,
        req: Request<Body>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        (status, headers, bytes.to_vec())
    }

    #[tokio::test]
    async fn loading_returns_503_for_every_route() {
        let app = router(loading_state());

        let (status, headers, body) = call(
            &app,
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(headers.get("retry-after").unwrap(), "2");
        assert!(headers.contains_key("x-request-id"));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_loading");

        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let (status, headers, body) = call(&app, req).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(headers.contains_key("request-id"));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "api_error");
        assert!(v["request_id"].as_str().unwrap().starts_with("req_"));

        // Unknown routes and OPTIONS are gated too.
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/does-not-exist")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_loading");

        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_loading");
    }

    #[tokio::test]
    async fn the_chat_page_is_served_while_loading_and_without_a_key() {
        let state = AppState::new(ServerConfig {
            api_key: Some("secret".to_string()),
            ..ServerConfig::new("nonexistent.gguf")
        });
        let app = router(state);
        let get = |method: &str, uri: &str, host: &str| {
            Request::builder()
                .method(method)
                .uri(uri)
                .header("host", host)
                .body(Body::empty())
                .unwrap()
        };
        for (uri, kind) in [
            ("/", "text/html"),
            ("/chat.css", "text/css"),
            ("/chat.js", "text/javascript"),
            ("/favicon.svg", "image/svg+xml"),
        ] {
            let (status, headers, body) = call(&app, get("GET", uri, "127.0.0.1")).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert!(headers["content-type"].to_str().unwrap().starts_with(kind));
            assert!(headers.contains_key("content-security-policy"));
            assert!(!body.is_empty());
        }
        let (status, _, _) = call(&app, get("POST", "/", "127.0.0.1")).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        let app = router(AppState::new(ServerConfig::new("nonexistent.gguf")));
        let (status, _, body) = call(&app, get("GET", "/", "evil.example")).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "host_not_allowed");
    }

    #[tokio::test]
    async fn load_failure_returns_503_model_load_failed() {
        let state = loading_state();
        state.set_error("bad architecture".to_string());
        let app = router(state);
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_load_failed");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("bad architecture"));
    }

    #[tokio::test]
    async fn speculative_counters_accumulate_from_generation_stats() {
        let state = loading_state();
        assert_eq!(state.speculative_rounds_total(), 0);
        assert_eq!(state.draft_tokens_offered_total(), 0);
        assert_eq!(state.draft_tokens_accepted_total(), 0);
        let stats = loki_engine::GenerationStats {
            prompt_tokens: 4,
            completion_tokens: 8,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            tokens_per_second: 4.0,
            finish_reason: loki_engine::FinishReason::Length,
            seed: 1,
            stop_sequence: None,
            cached_prompt_tokens: 0,
            speculative_rounds: 3,
            draft_tokens_offered: 15,
            draft_tokens_accepted: 11,
        };
        state.record_success(&stats);
        state.record_success(&stats);
        assert_eq!(state.speculative_rounds_total(), 6);
        assert_eq!(state.draft_tokens_offered_total(), 30);
        assert_eq!(state.draft_tokens_accepted_total(), 22);
    }

    #[test]
    fn api_key_authorization_accepts_bearer_and_x_api_key() {
        let state = loading_state();
        let make = |headers: &[(&str, &str)]| {
            let mut b = Request::builder().uri("/v1/models");
            for (k, v) in headers {
                b = b.header(*k, *v);
            }
            b.body(Body::empty()).unwrap()
        };
        assert!(state.is_authorized(&make(&[("authorization", "Bearer secret")])));
        assert!(state.is_authorized(&make(&[("x-api-key", "secret")])));
        assert!(state.is_authorized(&make(&[("x-goog-api-key", "secret")])));
        assert!(!state.is_authorized(&make(&[("authorization", "Bearer wrong")])));
        assert!(!state.is_authorized(&make(&[])));
    }

    fn write_tiny_serve_model(path: &std::path::Path) {
        use loki_gguf::{GgmlType, GgufBuilder, Value};
        const N_VOCAB: usize = 32;
        const E: usize = 16;
        const N_LAYER: usize = 2;
        const N_HEAD: usize = 2;
        const N_HEAD_KV: usize = 1;
        const KEY_LEN: usize = 8;
        const VALUE_LEN: usize = 8;
        const N_FF: usize = 16;
        let add = |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| {
            b.add_f32_tensor(name, dims, GgmlType::F32, &values)
                .unwrap();
        };
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.name", Value::String("tiny-serve-test".into()));
        b.add_metadata("llama.embedding_length", Value::U32(E as u32));
        b.add_metadata("llama.block_count", Value::U32(N_LAYER as u32));
        b.add_metadata("llama.attention.head_count", Value::U32(N_HEAD as u32));
        b.add_metadata(
            "llama.attention.head_count_kv",
            Value::U32(N_HEAD_KV as u32),
        );
        b.add_metadata("llama.attention.key_length", Value::U32(KEY_LEN as u32));
        b.add_metadata("llama.attention.value_length", Value::U32(VALUE_LEN as u32));
        b.add_metadata("llama.feed_forward_length", Value::U32(N_FF as u32));
        b.add_metadata("llama.context_length", Value::U32(64));
        b.add_metadata("llama.rope.dimension_count", Value::U32(KEY_LEN as u32));
        b.add_metadata("tokenizer.ggml.model", Value::String("llama".into()));
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: (0..N_VOCAB)
                    .map(|i| Value::String(format!("t{i}")))
                    .collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: (0..N_VOCAB).map(|_| Value::F32(0.0)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: (0..N_VOCAB).map(|_| Value::I32(1)).collect(),
            },
        );
        b.add_metadata("tokenizer.ggml.bos_token_id", Value::U32(1));
        let vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                    v * 0.01
                })
                .collect()
        };
        let q_dim = N_HEAD * KEY_LEN;
        let kv_dim = N_HEAD_KV * KEY_LEN;
        let v_dim = N_HEAD_KV * VALUE_LEN;
        let o_dim = N_HEAD * VALUE_LEN;
        add(
            &mut b,
            "token_embd.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 1),
        );
        add(&mut b, "output_norm.weight", &[E as u64], vec![1.0; E]);
        add(
            &mut b,
            "output.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 2),
        );
        for l in 0..N_LAYER {
            let p = |s: &str| format!("blk.{l}.{s}");
            let lv = |n: usize, seed: usize| vals(n, seed + l * 37);
            add(&mut b, &p("attn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(&mut b, &p("ffn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(
                &mut b,
                &p("attn_q.weight"),
                &[E as u64, q_dim as u64],
                lv(E * q_dim, 3),
            );
            add(
                &mut b,
                &p("attn_k.weight"),
                &[E as u64, kv_dim as u64],
                lv(E * kv_dim, 4),
            );
            add(
                &mut b,
                &p("attn_v.weight"),
                &[E as u64, v_dim as u64],
                lv(E * v_dim, 5),
            );
            add(
                &mut b,
                &p("attn_output.weight"),
                &[o_dim as u64, E as u64],
                lv(o_dim * E, 6),
            );
            add(
                &mut b,
                &p("ffn_gate.weight"),
                &[E as u64, N_FF as u64],
                lv(E * N_FF, 7),
            );
            add(
                &mut b,
                &p("ffn_up.weight"),
                &[E as u64, N_FF as u64],
                lv(E * N_FF, 8),
            );
            add(
                &mut b,
                &p("ffn_down.weight"),
                &[N_FF as u64, E as u64],
                lv(N_FF * E, 9),
            );
        }
        let bytes = b.build().unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn config_for_test(model: &std::path::Path, device: loki_engine::Device) -> ServerConfig {
        ServerConfig {
            deepseek: Default::default(),
            host: "127.0.0.1".to_string(),
            port: 0,
            model_path: model.to_path_buf(),
            model_alias: Some("test-model".to_string()),
            context_size: Some(32),
            api_key: None,
            max_concurrency: 1,
            device,
            gpu_weights: loki_engine::GpuWeightFormat::F16,
            gpu_layers: loki_engine::GpuLayers::All,
            kv_type: loki_engine::KvCacheType::F16,
            vram_budget_mib: None,
            speculative: loki_engine::SpeculativeMode::Off,
            draft_model: None,
            mmproj: None,
            image_max_pixels: None,
            draft_max: loki_engine::DEFAULT_DRAFT_MAX,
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
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
            ..ServerConfig::new(model)
        }
    }

    #[tokio::test]
    async fn clear_cache_serializes_with_request_admission_and_returns_409_when_busy() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("loki-serve-clear-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        let options = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            ..EngineOptions::default()
        };
        let engine = Engine::load(&model, options).unwrap();
        let cfg = ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(&model, Device::Cpu)
        };
        let state = AppState::new(cfg);
        state.set_engine(engine);
        let app = router(state.clone());

        // An active request makes clear return 409 cache_busy.
        state.begin_request("req-active", 4).await;
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/cache/clear")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "cache_busy");
        state.finish_request(&Err("done".to_string()));

        // Holding the admission lane blocks new request admission until released; signal
        // immediately before awaiting admission and assert the task stays pending.
        use std::time::Duration;
        let admission = state.lock_admission().await;
        let (before_tx, before_rx) = tokio::sync::oneshot::channel();
        let state_wait = state.clone();
        let mut begin_task = tokio::spawn(async move {
            let _ = before_tx.send(());
            state_wait.begin_request("req-waiting", 1).await;
        });
        before_rx.await.expect("begin_request task started");
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut begin_task)
                .await
                .is_err(),
            "begin_request must stay blocked while admission lane is held"
        );
        assert_eq!(state.counters_snapshot().2, 0);
        drop(admission);
        begin_task.await.unwrap();
        assert_eq!(state.counters_snapshot().2, 1);
        state.finish_request(&Err("done".to_string()));
        assert_eq!(state.counters_snapshot().2, 0);

        // Holding the admission lane also blocks a clear request until released; clear then
        // runs on the blocking pool and succeeds.
        let admission = state.lock_admission().await;
        let (clear_started_tx, clear_started_rx) = tokio::sync::oneshot::channel();
        let app_clear = app.clone();
        let mut clear_task = tokio::spawn(async move {
            let _ = clear_started_tx.send(());
            call(
                &app_clear,
                Request::builder()
                    .method("POST")
                    .uri("/v1/cache/clear")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
        });
        clear_started_rx.await.expect("clear task started");
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut clear_task)
                .await
                .is_err(),
            "clear must stay blocked while admission lane is held"
        );
        drop(admission);
        let (status, _, body) = clear_task.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["cleared"], true);
        assert_eq!(state.counters_snapshot().2, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn agents_answer_with_events_and_keep_files() {
        use loki_engine::{Device, Engine, EngineOptions, GpuLayers};
        let root = std::env::temp_dir().join(format!("loki-serve-agent-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        let options = EngineOptions {
            context_size: Some(16_384),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        };
        let state = AppState::new(ServerConfig {
            agent: agent::AgentConfig {
                chats: Some(root.join("chats")),
                data: Some(root.join("data")),
                ..agent::AgentConfig::default()
            },
            ..config_for_test(&model, Device::Cpu)
        });
        state.set_engine(Engine::load(&model, options).unwrap());
        let app = router(state.clone());
        let request = |method: &str, path: &str, body: &str| {
            Request::builder()
                .method(method)
                .uri(path.to_owned())
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap()
        };
        let ask = |method: &str, path: &str, body: &str| {
            let request = request(method, path, body);
            let app = &app;
            async move {
                let (status, headers, body) = call(app, request).await;
                let json = serde_json::from_slice::<Value>(&body).unwrap_or_default();
                (status, headers, body, json)
            }
        };

        let (status, .., about) = ask("GET", "/v1/agent", "").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(about["files"], true);
        assert!(about["skills"].as_array().unwrap().len() > 5);

        let files = "/v1/agent/files/one";
        let page = format!("{files}/site/page.html");
        for name in ["site/page.html", "site/page-2.html"] {
            let (status, .., saved) = ask("PUT", &page, "<b>").await;
            assert_eq!(
                (status, &saved["path"]),
                (StatusCode::OK, &Value::from(name))
            );
        }
        let (_, .., saved) = ask("PUT", &format!("{page}?replace=true"), "<i>").await;
        assert_eq!(saved["path"], "site/page.html");
        let (status, headers, body, _) = ask("GET", &page, "").await;
        assert_eq!((status, &body[..]), (StatusCode::OK, &b"<i>"[..]));
        assert!(headers["content-security-policy"]
            .to_str()
            .unwrap()
            .starts_with("sandbox"));
        let (.., list) = ask("GET", files, "").await;
        assert_eq!(list["files"].as_array().unwrap().len(), 2);
        for path in [
            "/v1/agent/files/one/..%2F..%2Ftiny.gguf",
            "/v1/agent/files/%2E%2E/tiny.gguf",
        ] {
            let (status, ..) = ask("GET", path, "").await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        }

        let body = r#"{"chat": "one", "max_tokens": 4, "check": false,
            "messages": [{"role": "user", "content": "hello"}]}"#;
        let (status, _, body, _) = ask("POST", "/v1/agent", body).await;
        assert_eq!(status, StatusCode::OK);
        let events: Vec<Value> = String::from_utf8_lossy(&body)
            .lines()
            .filter_map(|line| serde_json::from_str(line.strip_prefix("data: ")?).ok())
            .collect();
        // The tiny model knows no word of the prompt, and that is what the client is told.
        assert_eq!(events.last().unwrap()["type"], "error", "{events:?}");
        assert_eq!(state.counters_snapshot().2, 0, "no request is left over");
        let (status, ..) = ask("POST", "/v1/agent", r#"{"messages": []}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // What a new chat begins with is read before it, but only if nothing else is done.
        let ahead = r#"{"messages": [], "ahead": true, "chat": "two"}"#;
        let busy = state.listeners().start_alone(&agent::Stop::new());
        let (status, ..) = ask("POST", "/v1/agent", ahead).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        state.listeners().end(&busy, "");
        let (status, ..) = ask("POST", "/v1/agent", ahead).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        for _ in 0..200 {
            if state.is_idle() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(state.is_idle() && !root.join("chats").join("two").exists());
        let (one, other) = (agent::Stop::new(), agent::Stop::new());
        state.note_ahead(Some((false, one.clone())));
        state.make_way(Some(false));
        assert!(!one.stopped());
        state.make_way(Some(true));
        assert!(one.stopped());
        state.note_ahead(Some((false, other.clone())));
        state.make_way(None);
        assert!(other.stopped());
        state.note_ahead(None);

        let note = r#"{"text": "The user likes tea."}"#;
        for is_new in [true, false] {
            let (status, .., kept) = ask("POST", "/v1/memory/chats", note).await;
            assert_eq!((status, &kept["is_new"]), (StatusCode::OK, &is_new.into()));
        }
        let (status, ..) = ask("POST", "/v1/memory/project", note).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "there is no workspace");
        let (.., known) = ask("GET", "/v1/memory", "").await;
        let known = &known["memories"][0];
        assert_eq!(
            (&known["name"], &known["count"]),
            (&"chats".into(), &1.into())
        );
        assert_eq!(known["entries"][0]["text"], "The user likes tea.");
        let entry = known["entries"][0]["id"].as_str().unwrap();
        for forgotten in [true, false] {
            let (.., gone) = ask("DELETE", &format!("/v1/memory/chats/{entry}"), "").await;
            assert_eq!(gone["forgotten"], forgotten);
        }

        let (.., gone) = ask("DELETE", files, "").await;
        assert_eq!(gone["deleted"], true);
        assert!(!root.join("chats/one").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_model_and_the_skills_can_be_changed_while_the_server_runs() {
        use loki_engine::{Device, Engine, EngineOptions, GpuLayers};
        let root = std::env::temp_dir().join(format!("loki-serve-change-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        // The same without the end of its weights.
        let whole = std::fs::read(&model).unwrap();
        std::fs::write(root.join("broken.gguf"), &whole[..whole.len() - 64]).unwrap();
        let options = EngineOptions {
            context_size: Some(64),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            ..EngineOptions::default()
        };
        let state = AppState::new(ServerConfig {
            models_dir: Some(root.clone()),
            settings_file: Some(root.join("server.json")),
            context_size: Some(64),
            gpu_layers: GpuLayers::Fixed(0),
            agent: agent::AgentConfig {
                skills: vec![root.join("skills")],
                ..agent::AgentConfig::default()
            },
            ..config_for_test(&model, Device::Cpu)
        });
        state.set_engine(Engine::load(&model, options).unwrap());
        let app = router(state.clone());
        let ask = |method: &str, path: &str, body: Value| {
            let request = Request::builder()
                .method(method)
                .uri(path.to_owned())
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let app = &app;
            async move {
                let (status, _, body) = call(app, request).await;
                (
                    status,
                    serde_json::from_slice::<Value>(&body).unwrap_or_default(),
                )
            }
        };
        let settled = || async {
            for _ in 0..600 {
                let (_, about) = ask("GET", "/v1/server", Value::Null).await;
                if about["changing"] == false {
                    return about;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            panic!("the model is not there after 12 seconds");
        };

        let (status, answer) = ask(
            "POST",
            "/v1/server",
            serde_json::json!({"choices": {"context": 512, "device": "cpu"}}),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{answer}");
        let about = settled().await;
        assert_eq!(about["now"]["context"], 512, "{about}");
        let kept = std::fs::read_to_string(root.join("server.json")).unwrap();
        assert!(kept.contains("512"), "{kept}");

        // One that cannot be loaded leaves the other in its place.
        let ids: Vec<&str> = about["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|model| model["id"].as_str())
            .collect();
        let broken = ids.iter().find(|id| id.contains("broken")).expect("listed");

        let body = serde_json::json!({"model": broken});
        ask("POST", "/v1/server", body).await;
        let about = settled().await;
        assert_eq!(about["ready"], true);
        assert!(about["problem"].is_string(), "{about}");
        assert_eq!(about["now"]["context"], 512, "{about}");

        for body in [
            serde_json::json!({"model": "no such model"}),
            serde_json::json!({"choices": {"device": "abacus"}}),
        ] {
            let (status, answer) = ask("POST", "/v1/server", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
        }

        let skill = serde_json::json!({"description": "Writes a haiku", "body": "Three lines."});
        for (name, expected) in [
            ("haiku", StatusCode::OK),
            ("Hai Ku", StatusCode::BAD_REQUEST),
            ("..", StatusCode::BAD_REQUEST),
        ] {
            let path = format!(
                "/v1/skills/{}",
                name.replace(' ', "%20").replace('.', "%2E")
            );
            let (status, answer) = ask("PUT", &path, skill.clone()).await;
            assert_eq!(status, expected, "{name}: {answer}");
        }
        let (_, all) = ask("GET", "/v1/skills", Value::Null).await;
        assert!(all.to_string().contains("Writes a haiku"), "{all}");
        for expected in [StatusCode::OK, StatusCode::BAD_REQUEST] {
            let (status, _) = ask("DELETE", "/v1/skills/haiku", Value::Null).await;
            assert_eq!(status, expected);
        }

        let stop = serde_json::json!({"listener": "nobody", "run": "1"});
        let (_, stopped) = ask("POST", "/v1/agent/stop", stop).await;
        assert_eq!(stopped["stopped"], false);
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn concurrent_begin_request_admission_is_not_serialized() {
        use loki_engine::{Device, GpuLayers};
        let cfg = ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(std::path::Path::new("unused.gguf"), Device::Cpu)
        };
        let state = AppState::new(cfg);
        let n = 8usize;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut handles = Vec::new();
        for i in 0..n {
            let st = state.clone();
            let tx = tx.clone();
            handles.push(tokio::spawn(async move {
                st.begin_request(&format!("req-{i}"), 1).await;
                tx.send(()).unwrap();
            }));
        }
        drop(tx);
        for _ in 0..n {
            rx.recv().await.expect("all begin_request tasks admitted");
        }
        // All N tasks completed begin_request and released the admission lock; the counter
        // proves N requests are admitted simultaneously (begin_request is not serialized).
        assert_eq!(state.counters_snapshot().2, n as u64);
        for handle in handles {
            handle.await.unwrap();
        }
        assert_eq!(state.counters_snapshot().2, n as u64);
        for _ in 0..n {
            state.finish_request(&Err("done".to_string()));
        }
        assert_eq!(state.counters_snapshot().2, 0);
    }

    #[tokio::test]
    async fn props_reports_dense_host_tier_when_active() {
        use loki_engine::{Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType};
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "loki-serve-props-dense-tier-{}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        let options = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
            kv_type: KvCacheType::F16,
            offload_mode: loki_engine::OffloadMode::CpuDisk,
            ram_budget_mib: Some(4),
            low_memory: true,
            ..EngineOptions::default()
        };
        let engine = Engine::load(&model, options).unwrap();
        let config = ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            ram_budget_mib: Some(4),
            offload_mode: loki_engine::OffloadMode::CpuDisk,
            low_memory: true,
            ..config_for_test(&model, Device::Cpu)
        };
        let state = AppState::new(config);
        state.set_engine(engine);
        let app = router(state);
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["dense_tier"]["enabled"], true);
        assert_eq!(v["dense_tier"]["budget_bytes"], 4 * 1024 * 1024);
        assert!(v.get("offload_runtime").is_none());
        assert_eq!(v["offload"]["resolved_mode"], "cpu+disk");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn props_reports_kv_paging_only_for_paged_engine() {
        use loki_engine::{
            Device, Engine, EngineError, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType,
            SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("loki-serve-props-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);

        // Non-paged CPU engine: /props has existing fields but no kv_paging.
        let cpu_options = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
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
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        let cpu_engine = Engine::load(&model, cpu_options).unwrap();
        let cpu_cfg = ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(&model, Device::Cpu)
        };
        let cpu_state = AppState::new(cpu_cfg);
        cpu_state.set_engine(cpu_engine);
        let app = router(cpu_state.clone());
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v.get("kv_paging").is_none(),
            "/props must omit kv_paging when unpaged"
        );
        assert!(
            v.get("moe_cache").is_none(),
            "/props must omit moe_cache for a dense CPU engine"
        );
        assert!(
            v.get("moe_perf").is_none(),
            "/props must omit moe_perf for a dense CPU engine"
        );
        assert!(v.get("default_generation_settings").is_some());
        assert_eq!(v["total_slots"], 1);
        assert_eq!(v["kv_type"], "f16");
        assert_eq!(v["moe_fast_path"], "auto");
        assert_eq!(v["format"], "gguf");
        assert_eq!(v["warnings"], serde_json::json!([]));
        assert_eq!(
            v["offload"]["resolved_mode"], "cpu",
            "/props must expose the unified offload plan"
        );
        assert!(v["offload"]["estimate"]["tokens_per_sec_upper"].is_number());
        assert!(v["offload"]["active_bytes_per_token"].is_number());
        assert!(
            v.get("offload_runtime").is_none(),
            "/props must omit offload_runtime when no host/disk expert tier is active"
        );

        // Paged GPU engine: /props includes kv_paging counters. Skips cleanly
        // when no GPU adapter is available.
        let pages = root.join("pages");
        let gpu_options = EngineOptions {
            context_size: Some(32),
            device: Device::Gpu,
            max_slots: 1,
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
            kv_page_dir: Some(pages.clone()),
            kv_pool_mib: Some(1),
            kv_page_kib: Some(4),
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        match Engine::load(&model, gpu_options) {
            Ok(gpu_engine) => {
                let gpu_cfg = ServerConfig {
                    deepseek: Default::default(),
                    kv_page_dir: Some(pages),
                    kv_pool_mib: Some(1),
                    kv_page_kib: Some(4),
                    ..config_for_test(&model, Device::Gpu)
                };
                let gpu_state = AppState::new(gpu_cfg);
                gpu_state.set_engine(gpu_engine);
                let app = router(gpu_state.clone());
                let (status, _, body) = call(
                    &app,
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let v: Value = serde_json::from_slice(&body).unwrap();
                let kp = v
                    .get("kv_paging")
                    .expect("/props must include kv_paging when paged");
                assert_eq!(kp["pool_pages"], 2);
                assert_eq!(kp["logical_pages"], 2);
                assert_eq!(kp["poisoned"], false);
                assert!(kp["last_error"].is_null());
                assert!(v.get("default_generation_settings").is_some());
                assert_eq!(v["total_slots"], 1);
                drop(app);
                drop(gpu_state);
            }
            Err(EngineError::KvPaging(msg)) => {
                eprintln!("skipping paged /props check (no usable GPU): {msg}");
            }
            Err(e) => panic!("unexpected paged engine load error: {e}"),
        }
        drop(app);
        drop(cpu_state);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_tiny_muse_serve_model(path: &std::path::Path) {
        use loki_gguf::{GgmlType, GgufBuilder, Value};
        const N_VOCAB: usize = 32;
        const E: usize = 32;
        const FF: usize = 48;
        const N_LAYER: usize = 2;
        const N_HEAD: usize = 4;
        const N_HEAD_KV: usize = 2;
        const HEAD_DIM: usize = 8;
        let q_dim = N_HEAD * HEAD_DIM;
        let kv_dim = N_HEAD_KV * HEAD_DIM;
        let vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                    v * 0.005
                })
                .collect()
        };
        let add = |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| {
            b.add_f32_tensor(name, dims, GgmlType::F32, &values)
                .unwrap();
        };
        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("muse-glimmer".into()));
        b.add_metadata("general.type", Value::String("model".into()));
        b.add_metadata("general.name", Value::String("tiny-muse-serve".into()));
        b.add_metadata("general.file_type", Value::U32(0));
        b.add_metadata("general.quantization_version", Value::U32(2));
        b.add_metadata("muse-glimmer.block_count", Value::U32(N_LAYER as u32));
        b.add_metadata("muse-glimmer.context_length", Value::U32(64));
        b.add_metadata("muse-glimmer.embedding_length", Value::U32(E as u32));
        b.add_metadata("muse-glimmer.feed_forward_length", Value::U32(FF as u32));
        b.add_metadata(
            "muse-glimmer.attention.head_count",
            Value::U32(N_HEAD as u32),
        );
        b.add_metadata(
            "muse-glimmer.attention.head_count_kv",
            Value::U32(N_HEAD_KV as u32),
        );
        b.add_metadata(
            "muse-glimmer.attention.key_length",
            Value::U32(HEAD_DIM as u32),
        );
        b.add_metadata(
            "muse-glimmer.attention.value_length",
            Value::U32(HEAD_DIM as u32),
        );
        b.add_metadata(
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            Value::F32(1e-5),
        );
        b.add_metadata("muse-glimmer.attention.sliding_window", Value::U32(4));
        b.add_metadata(
            "muse-glimmer.attention.sliding_window_pattern",
            Value::Array {
                ty: 7,
                values: vec![Value::Bool(true), Value::Bool(false)],
            },
        );
        b.add_metadata("muse-glimmer.rope.freq_base", Value::F32(500_000.0));
        b.add_metadata("muse-glimmer.final_logit_softcapping", Value::F32(20.0));
        b.add_metadata("muse-glimmer.logit_scale", Value::F32(0.196_116_13));
        b.add_metadata("tokenizer.ggml.model", Value::String("gpt2".into()));
        b.add_metadata("tokenizer.ggml.pre", Value::String("llama4".into()));
        let tokens: Vec<Value> = (0..N_VOCAB)
            .map(|i| Value::String(format!("tok{i}")))
            .collect();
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
                values: (0..N_VOCAB).map(|_| Value::I32(1)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.merges",
            Value::Array {
                ty: 8,
                values: Vec::new(),
            },
        );
        add(
            &mut b,
            "token_embd.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 1),
        );
        add(&mut b, "output_norm.weight", &[E as u64], vec![1.0; E]);
        add(
            &mut b,
            "output.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 2),
        );
        for l in 0..N_LAYER {
            let p = |s: &str| format!("blk.{l}.{s}");
            let lv = |n: usize, seed: usize| vals(n, seed + l * 37);
            add(&mut b, &p("attn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(
                &mut b,
                &p("post_attention_norm.weight"),
                &[E as u64],
                vec![1.0; E],
            );
            add(&mut b, &p("ffn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(
                &mut b,
                &p("post_ffw_norm.weight"),
                &[E as u64],
                vec![1.0; E],
            );
            add(
                &mut b,
                &p("attn_q_norm.weight"),
                &[HEAD_DIM as u64],
                vec![3.87; HEAD_DIM],
            );
            add(
                &mut b,
                &p("attn_k_norm.weight"),
                &[HEAD_DIM as u64],
                vec![1.0; HEAD_DIM],
            );
            add(
                &mut b,
                &p("attn_q.weight"),
                &[E as u64, q_dim as u64],
                lv(E * q_dim, 3),
            );
            add(
                &mut b,
                &p("attn_k.weight"),
                &[E as u64, kv_dim as u64],
                lv(E * kv_dim, 4),
            );
            add(
                &mut b,
                &p("attn_v.weight"),
                &[E as u64, kv_dim as u64],
                lv(E * kv_dim, 5),
            );
            add(
                &mut b,
                &p("attn_output.weight"),
                &[q_dim as u64, E as u64],
                lv(q_dim * E, 6),
            );
            add(
                &mut b,
                &p("attn_gate.weight"),
                &[E as u64, q_dim as u64],
                lv(E * q_dim, 10),
            );
            add(
                &mut b,
                &p("ffn_gate.weight"),
                &[E as u64, FF as u64],
                lv(E * FF, 7),
            );
            add(
                &mut b,
                &p("ffn_up.weight"),
                &[E as u64, FF as u64],
                lv(E * FF, 8),
            );
            add(
                &mut b,
                &p("ffn_down.weight"),
                &[FF as u64, E as u64],
                lv(FF * E, 9),
            );
        }
        let bytes = b.build().unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[tokio::test]
    async fn props_reports_muse_glimmer_summary_and_gpu_layout() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "loki-serve-muse-props-{}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny-muse.gguf");
        write_tiny_muse_serve_model(&model);
        let cpu_options = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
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
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            ..EngineOptions::default()
        };
        let cpu_engine = Engine::load(&model, cpu_options).unwrap();
        let cpu_state = AppState::new(ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(&model, Device::Cpu)
        });
        cpu_state.set_engine(cpu_engine);
        let app = router(cpu_state.clone());
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["muse_glimmer"]["hidden_size"], 32);
        assert_eq!(v["muse_glimmer"]["layers"], 2);
        assert_eq!(v["muse_glimmer"]["sliding_layers"], 1);
        assert_eq!(v["muse_glimmer"]["full_attention_layers"], 1);
        assert!(v["muse_glimmer"].get("gpu").is_none());
        assert_eq!(v["kv_type"], "f32");
        drop(app);
        drop(cpu_state);

        let child_options = EngineOptions {
            context_size: Some(32),
            device: Device::Gpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(1),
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
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            ..EngineOptions::default()
        };
        match Engine::load(&model, child_options) {
            Ok(engine) => {
                let state = AppState::new(ServerConfig {
                    deepseek: Default::default(),
                    gpu_layers: GpuLayers::Fixed(1),
                    ..config_for_test(&model, Device::Gpu)
                });
                state.set_engine(engine);
                let app = router(state.clone());
                let (status, _, body) = call(
                    &app,
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["muse_glimmer"]["gpu"]["backend"], "hybrid");
                assert_eq!(v["muse_glimmer"]["gpu"]["gpu_layers"], 1);
                assert_eq!(v["muse_glimmer"]["gpu"]["cpu_layers"], 1);
                assert_eq!(v["muse_glimmer"]["gpu"]["slots"], 1);
                assert_eq!(v["kv_type"], "f16 on the GPU, f32 on the CPU");
                assert!(v["backend"]
                    .as_str()
                    .unwrap()
                    .starts_with("hybrid (muse-glimmer,"));
                drop(app);
                drop(state);
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("no suitable GPU adapter") || msg.contains("request_device failed")
                {
                    eprintln!("skipping Muse /props GPU layout check: {msg}");
                } else {
                    panic!("unexpected Muse GPU load error: {msg}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn props_reports_adapter_speculative_mode() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "loki-serve-adapter-spec-{}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny-muse.gguf");
        write_tiny_muse_serve_model(&model);
        let opts = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: false,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
            kv_type: KvCacheType::F16,
            speculative: SpeculativeMode::Prompt,
            draft_max: 4,
            ..EngineOptions::default()
        };
        let engine = Engine::load(&model, opts).expect("load speculative muse adapter");
        assert_eq!(engine.info().speculative, "prompt");
        assert_eq!(engine.draft_max(), 4);
        let state = AppState::new(ServerConfig {
            deepseek: Default::default(),
            gpu_layers: GpuLayers::Fixed(0),
            speculative: SpeculativeMode::Prompt,
            draft_max: 4,
            ..config_for_test(&model, Device::Cpu)
        });
        state.set_engine(engine);
        let app = router(state.clone());
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["default_generation_settings"]["speculative"], true);
        assert_eq!(
            v["default_generation_settings"]["speculative_mode"],
            "prompt"
        );
        assert_eq!(v["default_generation_settings"]["draft_max"], 4);
        drop(app);
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_tiny_moe_serve_model(path: &std::path::Path) {
        write_tiny_moe_serve_model_with_expert_ty(path, loki_gguf::GgmlType::F32);
    }

    fn write_tiny_moe_serve_model_with_expert_ty(
        path: &std::path::Path,
        expert_ty: loki_gguf::GgmlType,
    ) {
        use loki_gguf::{GgmlType, GgufBuilder, Value};
        const N_VOCAB: usize = 64;
        const E: usize = 64;
        const N_LAYER: usize = 2;
        const N_HEAD: usize = 2;
        const N_HEAD_KV: usize = 2;
        const KEY_LEN: usize = 32;
        const VALUE_LEN: usize = 32;
        const N_EXPERT: usize = 8;
        const N_EXPERT_USED: usize = 2;
        const N_FF_EXPERT: usize = 128;
        const ROPE_DIM: usize = 32;

        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("qwen3moe".into()));
        b.add_metadata("general.name", Value::String("tiny-moe-serve".into()));
        b.add_metadata("qwen3moe.embedding_length", Value::U32(E as u32));
        b.add_metadata("qwen3moe.block_count", Value::U32(N_LAYER as u32));
        b.add_metadata("qwen3moe.attention.head_count", Value::U32(N_HEAD as u32));
        b.add_metadata(
            "qwen3moe.attention.head_count_kv",
            Value::U32(N_HEAD_KV as u32),
        );
        b.add_metadata("qwen3moe.attention.key_length", Value::U32(KEY_LEN as u32));
        b.add_metadata(
            "qwen3moe.attention.value_length",
            Value::U32(VALUE_LEN as u32),
        );
        b.add_metadata(
            "qwen3moe.feed_forward_length",
            Value::U32(N_FF_EXPERT as u32),
        );
        b.add_metadata("qwen3moe.context_length", Value::U32(64));
        b.add_metadata("qwen3moe.rope.dimension_count", Value::U32(ROPE_DIM as u32));
        b.add_metadata("qwen3moe.expert_count", Value::U32(N_EXPERT as u32));
        b.add_metadata(
            "qwen3moe.expert_used_count",
            Value::U32(N_EXPERT_USED as u32),
        );
        b.add_metadata(
            "qwen3moe.expert_feed_forward_length",
            Value::U32(N_FF_EXPERT as u32),
        );
        b.add_metadata(
            "tokenizer.ggml.tokens",
            Value::Array {
                ty: 8,
                values: (0..N_VOCAB)
                    .map(|i| Value::String(format!("t{i}")))
                    .collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.scores",
            Value::Array {
                ty: 6,
                values: (0..N_VOCAB).map(|_| Value::F32(0.0)).collect(),
            },
        );
        b.add_metadata(
            "tokenizer.ggml.token_type",
            Value::Array {
                ty: 5,
                values: (0..N_VOCAB).map(|_| Value::I32(1)).collect(),
            },
        );
        let vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0;
                    v * 0.06
                })
                .collect()
        };
        let add = |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| {
            b.add_f32_tensor(name, dims, GgmlType::F32, &values)
                .unwrap();
        };
        let add_expert = |b: &mut GgufBuilder, name: &str, dims: &[u64], values: Vec<f32>| {
            b.add_f32_tensor(name, dims, expert_ty, &values).unwrap();
        };
        let q_dim = N_HEAD * KEY_LEN;
        let kv_dim = N_HEAD_KV * KEY_LEN;
        let v_dim = N_HEAD_KV * VALUE_LEN;
        let o_dim = N_HEAD * VALUE_LEN;
        add(
            &mut b,
            "token_embd.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 1),
        );
        add(&mut b, "output_norm.weight", &[E as u64], vec![1.0; E]);
        add(
            &mut b,
            "output.weight",
            &[E as u64, N_VOCAB as u64],
            vals(E * N_VOCAB, 2),
        );
        for l in 0..N_LAYER {
            let p = |s: &str| format!("blk.{l}.{s}");
            let lv = |n: usize, seed: usize| vals(n, seed + l * 37);
            add(&mut b, &p("attn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(&mut b, &p("ffn_norm.weight"), &[E as u64], vec![1.0; E]);
            add(
                &mut b,
                &p("attn_q.weight"),
                &[E as u64, q_dim as u64],
                lv(E * q_dim, 3),
            );
            add(
                &mut b,
                &p("attn_k.weight"),
                &[E as u64, kv_dim as u64],
                lv(E * kv_dim, 4),
            );
            add(
                &mut b,
                &p("attn_v.weight"),
                &[E as u64, v_dim as u64],
                lv(E * v_dim, 5),
            );
            add(
                &mut b,
                &p("attn_output.weight"),
                &[o_dim as u64, E as u64],
                lv(o_dim * E, 6),
            );
            add(
                &mut b,
                &p("ffn_gate_inp.weight"),
                &[E as u64, N_EXPERT as u64],
                lv(E * N_EXPERT, 10),
            );
            let experts = E * N_FF_EXPERT * N_EXPERT;
            add_expert(
                &mut b,
                &p("ffn_gate_exps.weight"),
                &[E as u64, N_FF_EXPERT as u64, N_EXPERT as u64],
                lv(experts, 7),
            );
            add_expert(
                &mut b,
                &p("ffn_up_exps.weight"),
                &[E as u64, N_FF_EXPERT as u64, N_EXPERT as u64],
                lv(experts, 8),
            );
            add_expert(
                &mut b,
                &p("ffn_down_exps.weight"),
                &[N_FF_EXPERT as u64, E as u64, N_EXPERT as u64],
                lv(experts, 9),
            );
        }
        std::fs::write(path, b.build().unwrap()).unwrap();
    }

    #[tokio::test]
    async fn props_reports_moe_cache_only_for_gpu_moe_engine() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("loki-serve-moe-props-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny-moe.gguf");
        write_tiny_moe_serve_model(&model);

        let base_options = |device: Device| EngineOptions {
            context_size: Some(64),
            device,
            max_slots: 1,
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
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };

        // CPU MoE engine: /props has no moe_cache (and no kv_paging).
        let mut cpu_options = base_options(Device::Cpu);
        cpu_options.gpu_layers = GpuLayers::Fixed(0);
        cpu_options.moe_expert_cache_mib = None;
        let cpu_engine = Engine::load(&model, cpu_options).unwrap();
        let cpu_cfg = ServerConfig {
            deepseek: Default::default(),
            context_size: Some(64),
            gpu_layers: GpuLayers::Fixed(0),
            moe_expert_cache_mib: None,
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: loki_engine::MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
            ..config_for_test(&model, Device::Cpu)
        };
        let cpu_state = AppState::new(cpu_cfg);
        cpu_state.set_engine(cpu_engine);
        let app = router(cpu_state.clone());
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v.get("moe_cache").is_none(),
            "CPU MoE /props must omit moe_cache: {v}"
        );
        assert!(
            v.get("moe_perf").is_none(),
            "CPU MoE /props must omit moe_perf: {v}"
        );
        assert!(v.get("kv_paging").is_none());

        // GPU MoE engine: /props includes moe_cache stats. Skip cleanly when
        // no usable GPU adapter is available.
        if loki_engine::gpu_headless::open().is_none() {
            eprintln!("skipping GPU MoE /props check: no usable wgpu adapter");
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        let gpu_options = base_options(Device::Gpu);
        match Engine::load(&model, gpu_options) {
            Ok(gpu_engine) => {
                let stats = gpu_engine
                    .moe_cache_stats()
                    .expect("GPU MoE engine must expose moe_cache_stats");
                assert_eq!(stats.slots, 16);
                assert_eq!(stats.keys, 16);
                assert_eq!(stats.shards, 1);
                assert!(stats.poisoned.is_none());
                let perf = gpu_engine
                    .moe_perf_stats()
                    .expect("GPU MoE engine must expose moe_perf_stats");
                assert_eq!(perf.router_syncs, 0);
                let gpu_cfg = ServerConfig {
                    deepseek: Default::default(),
                    context_size: Some(64),
                    moe_expert_cache_mib: Some(1),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    moe_expert_format: loki_engine::MoeExpertFormat::Auto,
                    moe_fast_path: loki_engine::MoeFastPath::Auto,
                    max_materialize_bytes: None,
                    offload_mode: loki_engine::OffloadMode::Auto,
                    ram_budget_mib: None,
                    moe_host_cache_mib: None,
                    moe_expert_dir: None,
                    prefetch_slots: 0,
                    low_memory: false,
                    ..config_for_test(&model, Device::Gpu)
                };
                let gpu_state = AppState::new(gpu_cfg);
                gpu_state.set_engine(gpu_engine);
                let app = router(gpu_state.clone());
                let (status, _, body) = call(
                    &app,
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let v: Value = serde_json::from_slice(&body).unwrap();
                let mc = v
                    .get("moe_cache")
                    .expect("/props must include moe_cache for GPU MoE");
                assert_eq!(mc["slots"], 16);
                assert_eq!(mc["shards"], 1);
                assert_eq!(mc["keys"], 16);
                assert_eq!(mc["pinned_layers"], 2);
                assert_eq!(mc["pinned_slots"], 16);
                assert_eq!(mc["storage"], "packed");
                assert_eq!(mc["expert_format"], "f16");
                assert_eq!(mc["slot_bytes"], stats.slot_bytes.unwrap());
                assert_eq!(mc["upload_ring_slots"], stats.upload_ring_slots.unwrap());
                assert_eq!(mc["upload_ring_bytes"], stats.upload_ring_bytes.unwrap());
                assert!(mc.get("gate_type").is_none());
                assert!(mc.get("down_type").is_none());
                assert_eq!(mc["uploads"], 0);
                assert!(mc["poisoned"].is_null());
                assert_eq!(v["moe_fast_path"], "auto");
                let mp = v
                    .get("moe_perf")
                    .expect("/props must include moe_perf for GPU MoE");
                assert_eq!(mp["router_syncs"], 0);
                assert_eq!(mp["ffn_submits"], 0);
                assert_eq!(mp["wave_submits"], 0);
                assert_eq!(mp["host_router_sync_ns"], 0);
                assert_eq!(mp["upload_ring_misses"], 0);
                assert_eq!(mp["upload_ring_fallbacks"], 0);
                assert_eq!(mp["upload_ring_stalls"], 0);
                assert_eq!(mp["upload_ring_inflight_reuses"], 0);
                assert_eq!(mp["upload_ring_stall_ns"], 0);
                assert_eq!(mp["upload_submits"], 0);
                assert_eq!(mp["fast_calls"], 0);
                assert_eq!(mp["preload_ns"], 0);
                assert_eq!(mp["preload_slots"], 0);
                assert_eq!(mp["preload_bytes"], 0);
                assert!(v.get("kv_paging").is_none());
                assert_eq!(v["total_slots"], 1);
                drop(app);
                drop(gpu_state);

                // Partial pinned GPU MoE engine (F32 slots = 98304 B -> 10/16
                // slots resident, P=1 pinned layer, D=2 dynamic): /props
                // reports pinned_layers/pinned_slots and eager-preload stats.
                let mut partial_options = base_options(Device::Gpu);
                partial_options.gpu_weights = GpuWeightFormat::F32;
                let partial_engine = Engine::load(&model, partial_options)
                    .expect("partial pinned GPU MoE engine load");
                let pstats = partial_engine
                    .moe_cache_stats()
                    .expect("partial GPU MoE engine must expose moe_cache_stats");
                assert_eq!(pstats.slots, 10, "{pstats:?}");
                assert_eq!(pstats.keys, 16, "{pstats:?}");
                assert_eq!(pstats.pinned_layers, Some(1), "{pstats:?}");
                assert_eq!(pstats.pinned_slots, Some(8), "{pstats:?}");
                assert_eq!(pstats.resident, 8, "{pstats:?}");
                assert_eq!(pstats.misses, 8, "{pstats:?}");
                assert_eq!(pstats.uploads, 8, "{pstats:?}");
                assert_eq!(pstats.waves, 0, "{pstats:?}");
                assert_eq!(pstats.evictions, 0, "{pstats:?}");
                assert!(pstats.poisoned.is_none(), "{pstats:?}");
                let partial_cfg = ServerConfig {
                    deepseek: Default::default(),
                    context_size: Some(64),
                    gpu_weights: GpuWeightFormat::F32,
                    moe_expert_cache_mib: Some(1),
                    host_expert_cache_mib: None,
                    mimo2_prefill_chunk: None,
                    moe_expert_format: loki_engine::MoeExpertFormat::Auto,
                    moe_fast_path: loki_engine::MoeFastPath::Auto,
                    max_materialize_bytes: None,
                    offload_mode: loki_engine::OffloadMode::Auto,
                    ram_budget_mib: None,
                    moe_host_cache_mib: None,
                    moe_expert_dir: None,
                    prefetch_slots: 0,
                    low_memory: false,
                    ..config_for_test(&model, Device::Gpu)
                };
                let partial_state = AppState::new(partial_cfg);
                partial_state.set_engine(partial_engine);
                let partial_app = router(partial_state.clone());
                let (status, _, body) = call(
                    &partial_app,
                    Request::builder()
                        .uri("/props")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let pv: Value = serde_json::from_slice(&body).unwrap();
                let pmc = pv
                    .get("moe_cache")
                    .expect("/props must include moe_cache for partial pinned GPU MoE");
                assert_eq!(pmc["slots"], 10, "{pmc}");
                assert_eq!(pmc["keys"], 16, "{pmc}");
                assert_eq!(pmc["pinned_layers"], 1, "{pmc}");
                assert_eq!(pmc["pinned_slots"], 8, "{pmc}");
                assert_eq!(pmc["resident"], 8, "{pmc}");
                assert_eq!(pmc["misses"], 8, "{pmc}");
                assert_eq!(pmc["uploads"], 8, "{pmc}");
                assert_eq!(pmc["waves"], 0, "{pmc}");
                assert!(pmc["poisoned"].is_null(), "{pmc}");
                assert_eq!(pv["moe_fast_path"], "auto", "{pv}");
                let slot_bytes = pstats.slot_bytes.expect("partial slot_bytes");
                let ppm = pv
                    .get("moe_perf")
                    .expect("/props must include moe_perf for partial pinned GPU MoE");
                assert_eq!(ppm["preload_slots"], 8, "{ppm}");
                assert_eq!(ppm["preload_bytes"], 8 * slot_bytes, "{ppm}");
                assert!(
                    ppm["preload_ns"].as_u64().unwrap() > 0,
                    "preload time missing: {ppm}"
                );
                assert_eq!(ppm["fast_calls"], 0, "{ppm}");
                assert_eq!(ppm["router_syncs"], 0, "{ppm}");
                drop(partial_app);
                drop(partial_state);
            }
            Err(e) => {
                panic!("GPU MoE engine load failed despite usable adapter: {e}");
            }
        }
        drop(app);
        drop(cpu_state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn props_reports_raw_moe_cache_for_raw_experts() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType,
            MoeExpertFormat, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "loki-serve-moe-raw-props-{}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny-moe-raw.gguf");
        write_tiny_moe_serve_model_with_expert_ty(&model, loki_gguf::GgmlType::Q8_0);
        if loki_engine::gpu_headless::open().is_none() {
            eprintln!("skipping GPU raw MoE /props check: no usable wgpu adapter");
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        let options = EngineOptions {
            context_size: Some(64),
            device: Device::Gpu,
            max_slots: 1,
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
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
        };
        let engine = Engine::load(&model, options).expect("raw MoE engine load");
        let stats = engine
            .moe_cache_stats()
            .expect("raw GPU MoE engine must expose stats");
        assert_eq!(stats.storage.as_deref(), Some("raw"));
        assert_eq!(stats.expert_format.as_deref(), Some("Q8_0/Q8_0"));
        assert_eq!(stats.gate_type.as_deref(), Some("Q8_0"));
        assert_eq!(stats.down_type.as_deref(), Some("Q8_0"));
        let slot_bytes = stats.slot_bytes.expect("raw slot_bytes");
        assert_eq!(slot_bytes, 26_112);
        assert_eq!(stats.slots, 16);
        let cfg = ServerConfig {
            deepseek: Default::default(),
            context_size: Some(64),
            moe_expert_cache_mib: Some(1),
            host_expert_cache_mib: None,
            mimo2_prefill_chunk: None,
            moe_expert_format: MoeExpertFormat::Auto,
            moe_fast_path: loki_engine::MoeFastPath::Auto,
            max_materialize_bytes: None,
            offload_mode: loki_engine::OffloadMode::Auto,
            ram_budget_mib: None,
            moe_host_cache_mib: None,
            moe_expert_dir: None,
            prefetch_slots: 0,
            low_memory: false,
            ..config_for_test(&model, Device::Gpu)
        };
        let state = AppState::new(cfg);
        state.set_engine(engine);
        let app = router(state.clone());
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        let mc = v
            .get("moe_cache")
            .expect("/props must include moe_cache for raw GPU MoE");
        assert_eq!(mc["storage"], "raw");
        assert_eq!(mc["expert_format"], "Q8_0/Q8_0");
        assert_eq!(mc["gate_type"], "Q8_0");
        assert_eq!(mc["down_type"], "Q8_0");
        assert_eq!(mc["slot_bytes"], slot_bytes);
        assert_eq!(mc["slots"], 16);
        assert_eq!(mc["pinned_layers"], 2);
        assert_eq!(mc["pinned_slots"], 16);
        assert_eq!(mc["upload_ring_slots"], stats.upload_ring_slots.unwrap());
        assert_eq!(mc["upload_ring_bytes"], stats.upload_ring_bytes.unwrap());
        assert!(mc["poisoned"].is_null());
        let mp = v
            .get("moe_perf")
            .expect("/props must include moe_perf for raw GPU MoE");
        assert_eq!(mp["router_syncs"], 0);
        assert_eq!(mp["ffn_submits"], 0);
        assert_eq!(mp["upload_ring_misses"], 0);
        assert_eq!(mp["upload_ring_fallbacks"], 0);
        assert_eq!(mp["upload_ring_stalls"], 0);
        assert_eq!(mp["upload_ring_inflight_reuses"], 0);
        assert_eq!(mp["upload_ring_stall_ns"], 0);
        assert_eq!(mp["upload_submits"], 0);
        assert_eq!(mp["preload_ns"], 0);
        assert_eq!(mp["preload_slots"], 0);
        assert_eq!(mp["preload_bytes"], 0);
        drop(app);
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn slot_semaphore_bounds_concurrent_generation_admission() {
        let cfg = ServerConfig {
            deepseek: Default::default(),
            max_concurrency: 2,
            max_queue: 1,
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(
                std::path::Path::new("unused.gguf"),
                loki_engine::Device::Cpu,
            )
        };
        let state = AppState::new(cfg);
        let p1 = state.acquire_slot_permit().await.unwrap();
        let p2 = state.acquire_slot_permit().await.unwrap();
        let st = state.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let mut third = tokio::spawn(async move {
            let _permit = st.acquire_slot_permit().await.unwrap();
            let _ = tx.send(());
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(80), &mut third)
                .await
                .is_err(),
            "third permit must wait while both slots are held"
        );
        assert_eq!(state.waiting_requests(), 1);
        assert!(
            state.acquire_slot_permit().await.is_err(),
            "the queue has room for one request"
        );
        assert_eq!(state.waiting_requests(), 1);
        drop(p1);
        tokio::time::timeout(std::time::Duration::from_secs(2), rx)
            .await
            .expect("third permit admitted after release")
            .unwrap();
        third.await.unwrap();
        assert_eq!(state.waiting_requests(), 0);
        drop(p2);
    }

    /// Without a number of slots, the ones of the engine count.
    #[tokio::test]
    async fn automatic_slots_come_from_the_engine() {
        let root = std::env::temp_dir().join(format!("loki-serve-slots-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        let state = AppState::new(ServerConfig {
            max_concurrency: 0,
            gpu_layers: loki_engine::GpuLayers::Fixed(0),
            ..config_for_test(&model, loki_engine::Device::Cpu)
        });
        assert_eq!(state.max_concurrency(), 1);
        let options = loki_engine::EngineOptions {
            context_size: Some(32),
            device: loki_engine::Device::Cpu,
            max_slots: 3,
            gpu_layers: loki_engine::GpuLayers::Fixed(0),
            ..Default::default()
        };
        state.set_engine(loki_engine::Engine::load(&model, options).unwrap());
        assert_eq!(state.max_concurrency(), 3);
        let mut permits = Vec::new();
        for _ in 0..3 {
            permits.push(state.acquire_slot_permit().await.unwrap());
        }
        let fourth = state.acquire_slot_permit();
        let wait = std::time::Duration::from_millis(50);
        assert!(tokio::time::timeout(wait, fourth).await.is_err());
        drop(permits);
        drop(state);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn ready_router_validates_requests_and_reports_admin_fields() {
        use loki_engine::{
            Device, Engine, EngineOptions, GpuLayers, GpuWeightFormat, KvCacheType, SpeculativeMode,
        };
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("loki-serve-api-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("tiny.gguf");
        write_tiny_serve_model(&model);
        let options = EngineOptions {
            context_size: Some(32),
            device: Device::Cpu,
            max_slots: 1,
            prompt_cache: true,
            gpu_weights: GpuWeightFormat::F16,
            gpu_layers: GpuLayers::Fixed(0),
            kv_type: KvCacheType::F16,
            vram_budget_mib: None,
            speculative: SpeculativeMode::Off,
            ..EngineOptions::default()
        };
        let engine = Engine::load(&model, options).unwrap();
        let cfg = ServerConfig {
            deepseek: Default::default(),
            max_body_mib: 3,
            gpu_layers: GpuLayers::Fixed(0),
            ..config_for_test(&model, Device::Cpu)
        };
        let state = AppState::new(cfg);
        state.set_engine(engine.clone());
        let app = router(state.clone());

        // Malformed JSON and missing Content-Type keep clean statuses/shapes.
        let (status, headers, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from("{bad"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(headers.get("x-request-id").is_some());
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_json");

        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "text/plain")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "unsupported_media_type");

        // Oversized bodies are rejected with 413; one with images may pass 2 MiB.
        let mut big = b"{\"messages\":[]}".to_vec();
        big.resize((3 << 20) - 64, b' ');
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(big.clone()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(!String::from_utf8_lossy(&body).contains("too large"));
        big.resize((3 << 20) + 64, b' ');
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(big))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "unexpected oversized response: {}",
            String::from_utf8_lossy(&body)
        );
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "request_too_large");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("maximum 3 MiB"));

        // Anthropic malformed JSON uses its error envelope.
        let (status, headers, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from("{"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(headers.get("request-id").is_some());
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");

        // Model mismatch -> 404; /v1/models lists the single alias.
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_not_found");

        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["data"][0]["id"], "test-model");
        assert_eq!(v["data"][0]["max_model_len"], 32);

        let (status, _, _) = call(
            &app,
            Request::builder()
                .uri("/v1/models/other")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Invalid sampling/temperature returns a structured 400.
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"temperature":-1}"#,
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_request_error");

        // Zero-token completion and /tokenize validation.
        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"test-model","messages":[{"role":"user","content":"t0"}],"max_tokens":0}"#,
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "zero-token response: {}",
            String::from_utf8_lossy(&body)
        );
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(v["usage"]["completion_tokens"], 0);

        let (status, _, body) = call(
            &app,
            Request::builder()
                .method("POST")
                .uri("/tokenize")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_request_error");

        // Admin endpoints report honest health/props/metrics fields.
        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["context_capacity"], 32);
        assert_eq!(v["max_slots"], 1);

        let (status, _, body) = call(
            &app,
            Request::builder()
                .uri("/props")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["total_slots"], 1);
        assert_eq!(v["context_capacity"], 32);
        let memory = v
            .get("memory")
            .expect("/props must include memory estimate");
        assert!(memory["kv_bytes_per_slot"].as_u64().unwrap() > 0);
        assert_eq!(memory["total_slots"], 1);
        assert!(memory["warnings"].is_array());

        let (status, headers, body) = call(
            &app,
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/plain"));
        let text = String::from_utf8(body).unwrap();
        assert!(text.contains("loki:model_loaded 1"));
        assert!(text.contains("loki:slots_total 1"));
        assert!(text.contains("llamacpp:kv_cache_usage_ratio"));

        // Dropping a streaming generation cancels it and releases request state.
        state.begin_request("req-cancel", 1).await;
        let params = loki_engine::SamplingParams {
            max_tokens: 64,
            temperature: 0.0,
            ..loki_engine::SamplingParams::default()
        };
        let gen_req = loki_engine::GenerateRequest {
            beginnings: Vec::new(),
            prompt: "t0".to_string(),
            prompt_tokens: Some(vec![2, 3]),
            params,
            parse_reasoning: false,
            starts_in_reasoning: false,
            json_constraint: None,
            logit_bias: Vec::new(),
            logprobs: None,
        };
        let (rx, guard) =
            crate::stream::spawn_generation(state.clone(), engine, gen_req, Vec::new(), None, None);
        drop(rx);
        drop(guard);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while state.counters_snapshot().2 != 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            state.counters_snapshot().2,
            0,
            "dropped stream must release active request counters"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
