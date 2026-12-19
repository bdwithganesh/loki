//! Loki HTTP server: OpenAI, Anthropic and llama.cpp-compatible endpoints.

pub mod common;
pub mod compat;
pub mod messages;
pub mod openai;
pub mod state;
pub mod stream;
mod tools;

use std::future::IntoFuture;
use std::path::PathBuf;

use anyhow::Context;
use axum::routing::{get, post};
use axum::{middleware, Router};
use loki_engine::{GpuLayers, KvCacheType, DEFAULT_VRAM_BUDGET_MIB};

pub use state::{spawn_model_load, wait_ready, AppState, ServerConfig, SERVER_VERSION};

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
        .route("/v1/messages", post(messages::messages))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        // Doubled `/v1/v1/...` aliases for clients that append `/v1` to an
        // OpenAI-style base URL.
        .route("/v1/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/v1/completions", post(openai::completions))
        .route("/v1/v1/models", get(compat::list_models))
        .route("/v1/v1/models/{id}", get(compat::get_model))
        .route("/v1/v1/load", get(compat::load_snapshot))
        .route("/v1/v1/cache/clear", post(compat::clear_cache))
        .route("/v1/v1/messages", post(messages::messages))
        .route("/v1/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1/v1/apply-template", post(compat::apply_template))
        .fallback(compat::fallback)
        .layer(middleware::from_fn_with_state(
            layer_state,
            state::guard_middleware,
        ))
        .with_state(state)
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

/// Bind the listener, start loading the model in the background, then serve.
///
/// The port is bound before weights load so address conflicts fail fast. If
/// loading fails the server exits with an error; while loading every request
/// receives HTTP 503 (`model_loading`) with `Retry-After: 2`.
pub async fn serve(config: ServerConfig) -> anyhow::Result<()> {
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let local_addr = listener.local_addr().unwrap_or_else(|_| {
        addr.parse()
            .unwrap_or_else(|_| std::net::SocketAddr::from(([127, 0, 0, 1], 8080)))
    });
    let state = AppState::new(config.clone());
    let fail_rx = spawn_model_load(
        state.clone(),
        config.model_path.clone(),
        config.context_size,
        config.device,
    );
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
        "loki serve listening on http://{local_addr} (loading {}, device {}, slots {}{}{}{}, speculative {}{}{})",
        config.model_path.display(),
        config.device,
        config.max_concurrency.max(1),
        gpu_layers,
        kv_type,
        paging,
        config.speculative,
        draft,
        slot_caches
    );
    let app = router(state);
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .into_future();
    tokio::pin!(server);

    let load_failure = async move {
        match fail_rx.await {
            Ok(err) => Some(err),
            // Dropping the sender means the model loaded successfully.
            Err(_) => std::future::pending::<Option<String>>().await,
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
    let state = AppState::new(config.clone());
    let fail_rx = spawn_model_load(
        state.clone(),
        config.model_path.clone(),
        config.context_size,
        config.device,
    );
    let app = router(state);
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
/// capacity rule (`min(context_length, 8192)` unless `context_size` is set).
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
            draft_max: loki_engine::DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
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
            draft_max: loki_engine::DEFAULT_DRAFT_MAX,
            prompt_cache_dir: None,
            slot_save_path: None,
            kv_page_dir: None,
            kv_pool_mib: None,
            kv_page_kib: None,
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
        assert!(!state.is_authorized(&make(&[("authorization", "Bearer wrong")])));
        assert!(!state.is_authorized(&make(&[])));
    }
}
