//! Serve compatibility matrix (`/health`, `/props`, `/v1/models`,
//! `/apply-template`, `/v1/chat/completions`) across every engine-loadable
//! tiny architecture fixture.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::{to_bytes, Body};
use axum::http::{Method, Request, StatusCode};
use axum::Router;
use loki_engine::fixtures::{self, ENGINE_TINY_ARCHITECTURES};
use loki_engine::{DeepSeekLoadExtras, Device, Engine, EngineOptions, GpuLayers};
use loki_serve::{router, AppState, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "loki-compat-serve-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_config(model: PathBuf, api_key: Option<&str>) -> ServerConfig {
    ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_path: model,
        model_alias: None,
        context_size: Some(4096),
        api_key: api_key.map(str::to_string),
        max_concurrency: 1,
        device: Device::Cpu,
        gpu_layers: GpuLayers::Fixed(0),
        ..ServerConfig::new("unused.gguf")
    }
}

fn load_tiny(arch: &str, model: &PathBuf) -> Engine {
    let bytes = fixtures::engine_tiny_gguf_bytes(arch)
        .unwrap_or_else(|| panic!("missing tiny fixture for {arch}"));
    fs::write(model, bytes).unwrap();
    let options = EngineOptions {
        context_size: Some(4096),
        device: Device::Cpu,
        max_slots: 1,
        prompt_cache: false,
        gpu_layers: GpuLayers::Fixed(0),
        ..EngineOptions::default()
    };
    if arch == "deepseek_v41" {
        Engine::load_with_engram(
            model,
            options,
            &DeepSeekLoadExtras {
                no_engram: true,
                engram_cache_mib: Some(0),
                ..DeepSeekLoadExtras::default()
            },
        )
        .expect("load deepseek tiny fixture")
    } else {
        Engine::load(model, options).expect("load tiny fixture")
    }
}

async fn call(app: &Router, req: Request<Body>, limit: usize) -> (StatusCode, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), limit).await.unwrap();
    (status, bytes.to_vec())
}

fn get(uri: &str) -> Request<Body> {
    Request::builder().uri(uri).body(Body::empty()).unwrap()
}

async fn post_json(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let (status, bytes) = call(app, req, 4 << 20).await;
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

#[tokio::test]
async fn serve_endpoints_are_consistent_for_every_tiny_architecture() {
    let dir = temp_dir("matrix");
    for arch in ENGINE_TINY_ARCHITECTURES {
        let model = dir.join(format!("tiny-{arch}.gguf"));
        let engine = load_tiny(arch, &model);
        let state = AppState::new(test_config(model.clone(), None));
        state.set_engine(engine);
        let alias = state.model_alias();
        assert!(!alias.is_empty(), "{arch}: empty model alias");
        let app = router(state.clone());

        // /health
        let (status, bytes) = call(&app, get("/health"), 1 << 20).await;
        assert_eq!(status, StatusCode::OK, "{arch}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["status"], "ok", "{arch}");
        assert_eq!(v["model"], alias, "{arch}");

        // /v1/models and /v1/models/{alias}
        let (status, bytes) = call(&app, get("/v1/models"), 1 << 20).await;
        assert_eq!(status, StatusCode::OK, "{arch}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 1, "{arch}");
        let m = &data[0];
        assert_eq!(m["id"], alias, "{arch}");
        assert_eq!(m["architecture_name"], *arch, "{arch}");
        assert_eq!(m["format"], "gguf", "{arch}");
        assert!(m["backend"].as_str().unwrap().starts_with("cpu"), "{arch}");
        assert!(m["warnings"].is_array(), "{arch}");
        let expected_kv = match *arch {
            "minimaxm31_sakura" => "f16",
            "muse-glimmer" | "deepseek_v41" => "f32",
            _ => "f16",
        };
        assert_eq!(m["kv_type"], expected_kv, "{arch}");
        assert_eq!(m["max_model_len"], 4096, "{arch}");
        assert_eq!(m["context_window"], 4096, "{arch}");
        let expected_ctx_train = match *arch {
            "minimaxm31_sakura" => 256,
            "muse-glimmer" => 128,
            _ => 64,
        };
        assert_eq!(m["meta"]["n_ctx_train"], expected_ctx_train, "{arch}");

        let (status, _) = call(&app, get(&format!("/v1/models/{alias}")), 1 << 20).await;
        assert_eq!(status, StatusCode::OK, "{arch}");
        let (status, _) = call(&app, get("/v1/models/wrong-model"), 1 << 20).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{arch}");

        // /props
        let (status, bytes) = call(&app, get("/props"), 1 << 20).await;
        assert_eq!(status, StatusCode::OK, "{arch}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["architecture"], *arch, "{arch}");
        assert_eq!(v["format"], "gguf", "{arch}");
        assert_eq!(v["kv_type"], expected_kv, "{arch}");
        assert_eq!(v["model_alias"], alias, "{arch}");
        assert_eq!(v["total_slots"], 1, "{arch}");
        assert!(v["warnings"].is_array(), "{arch}");
        assert!(v["backend"].as_str().unwrap().starts_with("cpu"), "{arch}");
        assert_eq!(v["default_generation_settings"]["n_ctx"], 4096, "{arch}");
        match *arch {
            "minimaxm31_sakura" => {
                assert!(v["minimaxm3"].is_object(), "{arch}");
                assert!(
                    v.get("offload").is_none(),
                    "{arch}: dedicated backend must omit offload"
                );
            }
            "muse-glimmer" => {
                assert!(v["muse_glimmer"].is_object(), "{arch}");
                assert!(v.get("offload").is_none(), "{arch}");
            }
            "deepseek_v41" => {
                assert!(v["deepseek_v41"].is_object(), "{arch}");
                assert!(v.get("offload").is_none(), "{arch}");
                assert!(
                    v["warnings"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|w| w.as_str().unwrap_or("").contains("Engram")),
                    "{arch}: {}",
                    v["warnings"]
                );
            }
            _ => {
                assert!(v["offload"].is_object(), "{arch}: standard backend plan");
            }
        }

        // /apply-template exercises chat rendering over HTTP.
        let (status, v) = post_json(
            &app,
            "/apply-template",
            json!({
                "model": alias,
                "messages": [{"role": "user", "content": "Hello"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{arch}: apply-template {v}");
        assert!(
            v["prompt"].as_str().is_some_and(|p| !p.is_empty()),
            "{arch}: {v}"
        );

        // /v1/chat/completions (non-streaming, one greedy token).
        let (status, v) = post_json(
            &app,
            "/v1/chat/completions",
            json!({
                "model": alias,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
                "temperature": 0,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{arch}: chat {v}");
        assert_eq!(v["object"], "chat.completion", "{arch}");
        assert_eq!(v["model"], alias, "{arch}");
        assert!(
            v["choices"].as_array().is_some_and(|c| !c.is_empty()),
            "{arch}: {v}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn serve_auth_and_loading_state_remain_consistent() {
    let dir = temp_dir("auth");
    let model = dir.join("tiny.gguf");
    fs::write(&model, fixtures::dense_tiny_gguf_bytes("qwen2").unwrap()).unwrap();
    let engine = Engine::load(
        &model,
        EngineOptions {
            context_size: Some(4096),
            device: Device::Cpu,
            gpu_layers: GpuLayers::Fixed(0),
            prompt_cache: false,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let state = AppState::new(test_config(model, Some("secret")));
    state.set_engine(engine);
    let app = router(state);

    // Unauthorized requests are rejected before reaching /props or /v1/models.
    let (status, _) = call(&app, get("/props"), 1 << 20).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let req = Request::builder()
        .uri("/v1/models")
        .header("authorization", "Bearer secret")
        .body(Body::empty())
        .unwrap();
    let (status, bytes) = call(&app, req, 1 << 20).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["data"][0]["architecture_name"], "qwen2");
    assert_eq!(v["data"][0]["kv_type"], "f16");
    assert!(v["data"][0]["format"] == "gguf");

    let _ = fs::remove_dir_all(&dir);
}
