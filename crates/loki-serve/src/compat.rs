//! llama.cpp-compatible and admin endpoints: `/health`, `/props`, `/metrics`,
//! `/slots`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`,
//! `/v1/load`, `/stats` and native `/completion`.

use std::convert::Infallible;
use std::path::PathBuf;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, Json, Path, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::stream::{self, StreamExt};
use loki_engine::{
    EngineError, FinishReason, GenerationOutput, GenerationStats, SamplingParams, StreamEvent,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::common::{bad_request, classify_engine_error, engine_error, unix_now, StopSeq};
use crate::openai::{
    build_chat_messages, build_chat_options, completion_sampling_params, encode_prompt_value,
    ensure_model, ChatCompletionRequest,
};
use crate::state::{openai_error, AppState, RequestId, SERVER_VERSION};
use crate::stream::{collect_generation, guarded_stream, spawn_generation, GenMessage};

fn context_capacity(state: &AppState) -> usize {
    state
        .model_info()
        .map(|i| i.context_capacity)
        .or(state.config().context_size)
        .unwrap_or(0)
}

fn model_object(state: &AppState) -> Option<Value> {
    let info = state.model_info()?;
    let alias = state.model_alias();
    let n_ctx = context_capacity(state);
    let created = unix_now() - state.uptime_seconds() as i64;
    let ftype = info.quantization.join("+");
    Some(json!({
        "id": alias,
        "object": "model",
        "created": created,
        "owned_by": "loki",
        "max_model_len": n_ctx,
        "context_window": n_ctx,
        "context_length": n_ctx,
        "modalities": {"vision": info.vision.is_some()},
        "architecture": {
            "input_modalities": if info.vision.is_some() { vec!["text", "image"] } else { vec!["text"] },
            "output_modalities": ["text"],
        },
        "meta": {
            "n_vocab": info.n_vocab,
            "n_ctx": n_ctx,
            "n_ctx_train": info.context_length,
            "n_embd": info.n_embd,
            "n_params": info.n_params,
            "size": info.tensor_bytes,
            "ftype": ftype,
        },
        "quantization": info.quantization,
        "backend": info.backend,
        "architecture_name": info.architecture,
        "format": info.format,
        "kv_type": info.kv_type,
        "warnings": info.warnings,
        "n_layer": info.n_layer,
        "n_head": info.n_head,
        "n_head_kv": info.n_head_kv,
        "key_length": info.key_length,
        "value_length": info.value_length,
        "n_expert": info.n_expert,
        "is_moe": info.is_moe,
        "chat_template": info.chat_template,
    }))
}

pub async fn health(State(state): State<AppState>) -> Response {
    let info = state.model_info();
    let (_, _, _, _, _, _, _, _, active, max_slots) = state.counters_snapshot();
    let failing = state.failing();
    let status = match failing {
        Some(_) => StatusCode::SERVICE_UNAVAILABLE,
        None => StatusCode::OK,
    };
    let body = json!({
        "status": if failing.is_some() { "failing" } else { "ok" },
        "reason": failing,
        "version": SERVER_VERSION,
        "model": state.model_alias(),
        "architecture": info.as_ref().map(|i| i.architecture.clone()),
        "vision": info.as_ref().is_some_and(|i| i.vision.is_some()),
        "context_capacity": context_capacity(&state),
        "max_slots": max_slots,
        "slots_busy": active.min(max_slots),
        "slots_total": max_slots,
        "requests_waiting": state.waiting_requests(),
        "uptime_seconds": state.uptime_seconds(),
        "guests": state.guests().load(std::sync::atomic::Ordering::Relaxed),
    });
    (status, Json(body)).into_response()
}

/// `GET /v1/guest`: a program that uses this server says so for as long as the connection is
/// open. `loki launch` waits for them before it ends the server that it started.
pub async fn guest(State(state): State<AppState>) -> Response {
    use std::sync::atomic::Ordering::Relaxed;
    struct Guest(AppState);
    impl Drop for Guest {
        fn drop(&mut self) {
            self.0.guests().fetch_sub(1, Relaxed);
        }
    }
    state.guests().fetch_add(1, Relaxed);
    let guest = Guest(state);
    let nothing = stream::pending::<Result<Event, Infallible>>().map(move |event| {
        let _here = &guest;
        event
    });
    let alive = KeepAlive::new().interval(std::time::Duration::from_secs(5));
    Sse::new(nothing).keep_alive(alive).into_response()
}

pub async fn props(State(state): State<AppState>) -> Response {
    let n_ctx = context_capacity(&state);
    let defaults = SamplingParams::default();
    let mode = state
        .model_info()
        .map(|i| i.speculative.clone())
        .unwrap_or_else(|| state.config().speculative.as_str().to_string());
    let spec_enabled = !matches!(mode.as_str(), "off" | "default");
    let draft_model = state
        .model_info()
        .and_then(|i| i.draft_model.clone())
        .or_else(|| {
            state
                .config()
                .draft_model
                .as_ref()
                .map(|p| p.display().to_string())
        });
    let draft_max = state
        .model_info()
        .map(|i| i.draft_max)
        .filter(|&n| n > 0)
        .unwrap_or(state.config().draft_max);
    let mut body = json!({
        "default_generation_settings": {
            "n_ctx": n_ctx,
            "speculative": spec_enabled,
            "speculative_mode": mode,
            "draft_model": draft_model,
            "draft_max": draft_max,
            "params": {
                "n_predict": defaults.max_tokens,
                "max_tokens": defaults.max_tokens,
                "temperature": defaults.temperature,
                "top_k": defaults.top_k,
                "top_p": defaults.top_p,
                "min_p": defaults.min_p,
                "presence_penalty": defaults.presence_penalty,
                "frequency_penalty": defaults.frequency_penalty,
                "seed": -1,
            },
        },
        "total_slots": state.max_concurrency(),
        "max_slots": state.max_concurrency(),
        "context_capacity": n_ctx,
        "model_alias": state.model_alias(),
        "model_path": state.config().model_path.display().to_string(),
        "format": state.model_info().map(|i| i.format.clone()).unwrap_or_else(|| "loading".to_string()),
        "warnings": state.model_info().map(|i| i.warnings.clone()).unwrap_or_default(),
        "modalities": {"vision": state.model_info().map(|i| i.vision.is_some()).unwrap_or(false), "audio": false},
        "build_info": SERVER_VERSION,
        "backend": state.model_info().map(|i| i.backend).unwrap_or_else(|| "loading".to_string()),
        "architecture": state.model_info().map(|i| i.architecture).unwrap_or_else(|| "loading".to_string()),
        "kv_type": state
            .model_info()
            .map(|i| i.kv_type)
            .unwrap_or_else(|| state.config().kv_type.as_str().to_string()),
        "moe_fast_path": state.config().moe_fast_path.as_str(),
        "endpoint_slots": true,
        "endpoint_props": true,
        "endpoint_metrics": true,
        "cors_proxy_enabled": false,
    });
    if let Some(info) = state.model_info() {
        attach_architecture_sections(&mut body, &info);
        let estimate = crate::memory::estimate_from_info(&info, &state.config());
        if let Some(warnings) = body.get_mut("warnings").and_then(Value::as_array_mut) {
            for warning in &estimate.warnings {
                warnings.push(Value::String(warning.clone()));
            }
        }
        body["memory"] = estimate.to_json();
    }
    if let Ok(engine) = state.require_engine() {
        if let Some(stats) = engine.kv_paging_stats() {
            if let Ok(value) = serde_json::to_value(stats) {
                body["kv_paging"] = value;
            }
        }
        if let Some(stats) = engine.moe_cache_stats() {
            if let Ok(value) = serde_json::to_value(stats) {
                body["moe_cache"] = value;
            }
        }
        if let Some(stats) = engine.moe_perf_stats() {
            if let Ok(value) = serde_json::to_value(stats) {
                body["moe_perf"] = value;
            }
        }
        if let Some(stats) = engine.expert_tier_stats() {
            if let Ok(value) = serde_json::to_value(stats) {
                body["offload_runtime"] = value;
            }
        }
        if let Some(stats) = engine.dense_tier_stats() {
            if let Ok(value) = serde_json::to_value(stats) {
                body["dense_tier"] = value;
            }
        }
    }
    Json(body).into_response()
}

/// Attach architecture-specific summaries and the optional offload plan to a
/// `/props` JSON body (shared by the endpoint and its unit tests).
pub(crate) fn attach_architecture_sections(
    body: &mut serde_json::Value,
    info: &loki_engine::ModelInfo,
) {
    if let Some(qwen4exp) = &info.qwen4exp {
        body["qwen4exp"] = serde_json::to_value(qwen4exp).unwrap_or(serde_json::Value::Null);
    }
    if let Some(vision) = &info.vision {
        body["vision"] = serde_json::to_value(vision).unwrap_or(serde_json::Value::Null);
    }
    if let Some(minimax) = &info.minimaxm3 {
        body["minimaxm3"] = serde_json::to_value(minimax).unwrap_or(serde_json::Value::Null);
    }
    if let Some(muse) = &info.muse_glimmer {
        body["muse_glimmer"] = serde_json::to_value(muse).unwrap_or(serde_json::Value::Null);
    }
    if let Some(mimo2) = &info.mimo2 {
        body["mimo2"] = serde_json::to_value(mimo2).unwrap_or(serde_json::Value::Null);
    }
    if let Some(mimo2_gpu) = &info.mimo2_gpu {
        body["mimo2_gpu"] = serde_json::to_value(mimo2_gpu).unwrap_or(serde_json::Value::Null);
    }
    if let Some(glm5) = &info.glm5_next {
        body["glm5_next"] = serde_json::to_value(glm5).unwrap_or(serde_json::Value::Null);
    }
    if let Some(deepseek) = &info.deepseek_v41 {
        body["deepseek_v41"] = serde_json::to_value(deepseek).unwrap_or(serde_json::Value::Null);
    }
    if let Some(deepseek_gpu) = &info.deepseek_v41_gpu {
        body["deepseek_v41_gpu"] =
            serde_json::to_value(deepseek_gpu).unwrap_or(serde_json::Value::Null);
    }
    if let Some(plan) = &info.offload {
        if let Ok(value) = serde_json::to_value(plan) {
            body["offload"] = value;
        }
    }
    if let Some(memory) = &info.memory {
        if let Ok(value) = serde_json::to_value(memory) {
            body["memory"] = value;
        }
    }
}

pub async fn metrics(State(state): State<AppState>) -> Response {
    let (
        requests_total,
        requests_failed,
        requests_processing,
        prompt_tokens,
        predicted_tokens,
        prompt_nanos,
        predicted_nanos,
        decode_rounds,
        active,
        max_concurrency,
    ) = state.counters_snapshot();
    let prompt_seconds = prompt_nanos as f64 / 1e9;
    let predicted_seconds = predicted_nanos as f64 / 1e9;
    let prompt_tps = if prompt_seconds > 0.0 {
        prompt_tokens as f64 / prompt_seconds
    } else {
        0.0
    };
    let pred_tps = if predicted_seconds > 0.0 {
        predicted_tokens as f64 / predicted_seconds
    } else {
        0.0
    };
    let busy_slots = active.min(max_concurrency) as f64;
    let (kv_tokens, slots_busy) = state
        .with_engine(|engine| {
            let statuses = engine.slot_statuses();
            let busy = statuses.iter().filter(|s| s.busy).count() as u64;
            let tokens: u64 = statuses.iter().map(|s| s.cached_tokens as u64).sum();
            (tokens, busy)
        })
        .unwrap_or((0, 0));
    let n_ctx = context_capacity(&state) as f64;
    let kv_capacity = (n_ctx * max_concurrency as f64).max(1.0);
    let kv_usage_ratio = if kv_tokens > 0 {
        (kv_tokens as f64 / kv_capacity).min(1.0)
    } else {
        0.0
    };
    let uptime = state.uptime_seconds();
    let mut s = String::new();
    s.push_str("# HELP llamacpp:prompt_tokens_total Prompt tokens processed by prefill\n");
    s.push_str("# TYPE llamacpp:prompt_tokens_total counter\n");
    s.push_str(&format!("llamacpp:prompt_tokens_total {prompt_tokens}\n"));
    s.push_str("# HELP llamacpp:prompt_seconds_total Prefill time in seconds\n");
    s.push_str("# TYPE llamacpp:prompt_seconds_total counter\n");
    s.push_str(&format!(
        "llamacpp:prompt_seconds_total {:.6}\n",
        prompt_seconds
    ));
    s.push_str("# HELP llamacpp:tokens_predicted_total Tokens generated by decode\n");
    s.push_str("# TYPE llamacpp:tokens_predicted_total counter\n");
    s.push_str(&format!(
        "llamacpp:tokens_predicted_total {predicted_tokens}\n"
    ));
    s.push_str("# HELP llamacpp:tokens_predicted_seconds_total Decode time in seconds\n");
    s.push_str("# TYPE llamacpp:tokens_predicted_seconds_total counter\n");
    s.push_str(&format!(
        "llamacpp:tokens_predicted_seconds_total {:.6}\n",
        predicted_seconds
    ));
    s.push_str("# HELP llamacpp:prompt_tokens_seconds Prompt processing tokens per second\n");
    s.push_str("# TYPE llamacpp:prompt_tokens_seconds gauge\n");
    s.push_str(&format!(
        "llamacpp:prompt_tokens_seconds {:.4}\n",
        prompt_tps
    ));
    s.push_str("# HELP llamacpp:predicted_tokens_seconds Token generation tokens per second\n");
    s.push_str("# TYPE llamacpp:predicted_tokens_seconds gauge\n");
    s.push_str(&format!(
        "llamacpp:predicted_tokens_seconds {:.4}\n",
        pred_tps
    ));
    s.push_str("# HELP llamacpp:n_decode_total Decode rounds executed\n");
    s.push_str("# TYPE llamacpp:n_decode_total counter\n");
    s.push_str(&format!("llamacpp:n_decode_total {decode_rounds}\n"));
    s.push_str("# HELP llamacpp:n_busy_slots_per_decode Average active slots per decode\n");
    s.push_str("# TYPE llamacpp:n_busy_slots_per_decode gauge\n");
    s.push_str(&format!(
        "llamacpp:n_busy_slots_per_decode {:.4}\n",
        busy_slots
    ));
    s.push_str("# HELP llamacpp:kv_cache_usage_ratio Retained KV-cache share\n");
    s.push_str("# TYPE llamacpp:kv_cache_usage_ratio gauge\n");
    s.push_str(&format!(
        "llamacpp:kv_cache_usage_ratio {:.6}\n",
        kv_usage_ratio
    ));
    s.push_str("# HELP llamacpp:kv_cache_tokens Tokens held in the KV cache\n");
    s.push_str("# TYPE llamacpp:kv_cache_tokens gauge\n");
    s.push_str(&format!("llamacpp:kv_cache_tokens {kv_tokens}\n"));
    s.push_str("# HELP llamacpp:requests_processing Requests occupying an execution lane\n");
    s.push_str("# TYPE llamacpp:requests_processing gauge\n");
    s.push_str(&format!("llamacpp:requests_processing {active}\n"));
    s.push_str("# HELP llamacpp:requests_deferred Requests waiting for admission\n");
    s.push_str("# TYPE llamacpp:requests_deferred gauge\n");
    s.push_str(&format!(
        "llamacpp:requests_deferred {}\n",
        state.waiting_requests()
    ));
    s.push_str("# HELP loki:requests_total Completed requests\n");
    s.push_str("# TYPE loki:requests_total counter\n");
    s.push_str(&format!("loki:requests_total {requests_total}\n"));
    s.push_str("# HELP loki:requests_failed_total Failed requests\n");
    s.push_str("# TYPE loki:requests_failed_total counter\n");
    s.push_str(&format!("loki:requests_failed_total {requests_failed}\n"));
    s.push_str("# HELP loki:requests_processing In-flight requests\n");
    s.push_str("# TYPE loki:requests_processing gauge\n");
    s.push_str(&format!("loki:requests_processing {requests_processing}\n"));
    s.push_str("# HELP loki:max_concurrency Configured execution lanes\n");
    s.push_str("# TYPE loki:max_concurrency gauge\n");
    s.push_str(&format!("loki:max_concurrency {max_concurrency}\n"));
    s.push_str(
        "# HELP loki:prefix_cache_hit_tokens_total Prompt tokens reused from slot prefix caches\n",
    );
    s.push_str("# TYPE loki:prefix_cache_hit_tokens_total counter\n");
    s.push_str(&format!(
        "loki:prefix_cache_hit_tokens_total {}\n",
        state.prefix_cache_hit_tokens_total()
    ));
    s.push_str("# HELP loki:speculative_rounds_total Speculative verification rounds executed\n");
    s.push_str("# TYPE loki:speculative_rounds_total counter\n");
    s.push_str(&format!(
        "loki:speculative_rounds_total {}\n",
        state.speculative_rounds_total()
    ));
    s.push_str("# HELP loki:draft_tokens_offered_total Draft tokens proposed and verified\n");
    s.push_str("# TYPE loki:draft_tokens_offered_total counter\n");
    s.push_str(&format!(
        "loki:draft_tokens_offered_total {}\n",
        state.draft_tokens_offered_total()
    ));
    s.push_str("# HELP loki:draft_tokens_accepted_total Draft tokens accepted by the target\n");
    s.push_str("# TYPE loki:draft_tokens_accepted_total counter\n");
    s.push_str(&format!(
        "loki:draft_tokens_accepted_total {}\n",
        state.draft_tokens_accepted_total()
    ));
    s.push_str("# HELP loki:uptime_seconds Seconds since the model became ready\n");
    s.push_str("# TYPE loki:uptime_seconds gauge\n");
    s.push_str(&format!("loki:uptime_seconds {:.3}\n", uptime));
    s.push_str("# HELP loki:model_loaded Whether the model is ready\n");
    s.push_str("# TYPE loki:model_loaded gauge\n");
    s.push_str("loki:model_loaded 1\n");
    s.push_str("# HELP loki:slots_busy Slots currently executing a request\n");
    s.push_str("# TYPE loki:slots_busy gauge\n");
    s.push_str(&format!("loki:slots_busy {slots_busy}\n"));
    s.push_str("# HELP loki:slots_total Configured execution slots\n");
    s.push_str("# TYPE loki:slots_total gauge\n");
    s.push_str(&format!("loki:slots_total {max_concurrency}\n"));

    let mut resp = (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        s,
    )
        .into_response();
    resp.headers_mut()
        .insert("x-loki-version", HeaderValue::from_static(SERVER_VERSION));
    resp
}

pub async fn slots(State(state): State<AppState>) -> Response {
    let n_ctx = context_capacity(&state);
    if let Ok(engine) = state.require_engine() {
        let (_, _, generated) = state.slot_snapshot();
        let arr: Vec<Value> = engine
            .slot_statuses()
            .into_iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "is_processing": s.busy,
                    "n_ctx": n_ctx,
                    "n_prompt_tokens": s.cached_tokens,
                    "n_prompt_tokens_cache": s.cached_tokens,
                    "n_predicted": if s.busy && s.id == 0 { generated } else { 0 },
                    "speculative": state.model_info().map(|i| i.speculative != "off").unwrap_or(false),
                    "retained": s.cached_tokens > 0,
                })
            })
            .collect();
        return Json(Value::Array(arr)).into_response();
    }
    let max = state.max_concurrency();
    let arr: Vec<Value> = (0..max)
        .map(|id| {
            json!({
                "id": id,
                "is_processing": false,
                "n_ctx": n_ctx,
                "n_prompt_tokens": 0,
                "n_prompt_tokens_cache": 0,
                "n_predicted": 0,
                "speculative": state.config().speculative.is_requested(),
                "retained": false,
            })
        })
        .collect();
    Json(Value::Array(arr)).into_response()
}

pub async fn list_models(State(state): State<AppState>) -> Response {
    match model_object(&state) {
        Some(obj) => Json(json!({"object": "list", "data": [obj]})).into_response(),
        None => Json(json!({"object": "list", "data": []})).into_response(),
    }
}

pub async fn get_model(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path(id): Path<String>,
) -> Response {
    let alias = state.model_alias();
    if !state.answers_to(&id) {
        return openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            format!("The model '{id}' does not exist (serving '{alias}')."),
            &rid,
        );
    }
    match model_object(&state) {
        Some(obj) => Json(obj).into_response(),
        None => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "model_not_ready",
            "The model is not ready.",
            &rid,
        ),
    }
}

pub async fn model_residency(State(state): State<AppState>) -> Response {
    Json(json!({
        "state": "resident",
        "auto_resume": false,
        "model": state.model_alias(),
        "suspend_supported": false,
    }))
    .into_response()
}

pub async fn load_snapshot(State(state): State<AppState>) -> Response {
    let (
        _requests_total,
        _requests_failed,
        _processing,
        prompt_tokens,
        predicted_tokens,
        _prompt_nanos,
        _predicted_nanos,
        decode_rounds,
        active,
        max_concurrency,
    ) = state.counters_snapshot();
    let n_ctx = context_capacity(&state);
    Json(json!({
        "object": "loki.load",
        "model": state.model_alias(),
        "uptime_seconds": state.uptime_seconds(),
        "capacity": {
            "max_concurrency": max_concurrency,
            "max_pending_requests": state.max_queue(),
            "max_admitted_requests": max_concurrency,
            "max_context": n_ctx,
            "kv_capacity_tokens": n_ctx,
            "kv_capacity_pages": 0,
            "kv_page_tokens": 0,
        },
        "requests": {
            "admitted": active,
            "running": active,
            "prefilling": 0,
            "decode_ready": active,
            "waiting": state.waiting_requests(),
            "materializing": 0,
        },
        "counters": {
            "computed_prefill_tokens": prompt_tokens,
            "committed_decode_tokens": predicted_tokens,
            "reused_prompt_tokens": state.prefix_cache_hit_tokens_total(),
            "decode_rounds": decode_rounds,
            "speculative_rounds": state.speculative_rounds_total(),
            "draft_tokens_offered": state.draft_tokens_offered_total(),
            "draft_tokens_accepted": state.draft_tokens_accepted_total(),
        },
    }))
    .into_response()
}

pub async fn stats(State(state): State<AppState>) -> Response {
    let last = state.last_stats();
    Json(json!({
        "object": "loki.stats",
        "model": state.model_alias(),
        "uptime_seconds": state.uptime_seconds(),
        "last_generation": last,
        "requests_processing": state.counters_snapshot().2,
    }))
    .into_response()
}

pub async fn clear_cache(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
) -> Response {
    // Serialize clear against request admission: holding this lane across the active
    // check and blocking clear ensures no new request can start while files are being
    // removed (requests arriving meanwhile wait for admission, then run post-clear).
    let admission = state.lock_admission().await;
    if state.counters_snapshot().2 > 0 {
        drop(admission);
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": {"message": "A request is currently running.", "type": "cache_busy", "code": "cache_busy"}})),
        )
            .into_response();
    }
    state.kept().clear();
    if let Ok(engine) = state.require_engine() {
        let result = tokio::task::spawn_blocking(move || engine.clear_prompt_cache()).await;
        if let Err(e) = result {
            drop(admission);
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                format!("cache clear task failed: {e}"),
                &rid,
            );
        }
    }
    drop(admission);
    Json(json!({"model": state.model_alias(), "cleared": true})).into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct SlotActionQuery {
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct SlotActionBody {
    #[serde(default)]
    filename: Option<String>,
}

/// Validate a manual slot snapshot filename: a single relative file name made
/// of ASCII letters, digits, `.`, `_` and `-`, without path separators or
/// parent-directory segments. Keeps manual save/restore inside
/// `--slot-save-path`.
pub(crate) fn sanitize_slot_filename(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err("filename must not be empty".to_string());
    }
    if raw.len() > 128 {
        return Err("filename is too long (max 128 bytes)".to_string());
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        return Err("filename must not contain '..'".to_string());
    }
    if raw.starts_with('.') {
        return Err("filename must not start with '.'".to_string());
    }
    if raw.ends_with('.') {
        return Err("filename must not end with '.'".to_string());
    }
    if raw
        .chars()
        .any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
    {
        return Err(
            "filename may only contain ASCII letters, digits, '.', '_' and '-' (no path separators)"
                .to_string(),
        );
    }
    let stem = raw
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.len() == 4
            && stem.as_bytes()[3].is_ascii_digit());
    if reserved {
        return Err(format!("filename '{raw}' uses a reserved device name"));
    }
    Ok(raw.to_string())
}

fn resolve_slot_save_path(
    state: &AppState,
    slot: usize,
    filename: Option<String>,
    rid: &RequestId,
) -> Result<(String, PathBuf), Response> {
    let Some(dir) = state.config().slot_save_path.clone() else {
        return Err(bad_request(
            "slot_save_not_configured",
            "slot save path not configured (--slot-save-path)",
            rid,
        ));
    };
    let raw = filename.unwrap_or_else(|| format!("slot-{slot}.lokikv"));
    let safe =
        sanitize_slot_filename(&raw).map_err(|msg| bad_request("invalid_filename", msg, rid))?;
    Ok((safe.clone(), dir.join(safe)))
}

fn slot_error_response(err: &EngineError, rid: &RequestId) -> Response {
    match err {
        EngineError::SlotOutOfRange { .. } => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "slot_not_found",
            err.to_string(),
            rid,
        ),
        EngineError::SlotBusy { .. } => openai_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "slot_busy",
            err.to_string(),
            rid,
        ),
        EngineError::SlotCacheEmpty { .. } => openai_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "slot_cache_empty",
            err.to_string(),
            rid,
        ),
        EngineError::SnapshotNotFound(_) => openai_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "snapshot_not_found",
            err.to_string(),
            rid,
        ),
        EngineError::InvalidSnapshot(_) => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_snapshot",
            err.to_string(),
            rid,
        ),
        EngineError::SnapshotIo(_) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "snapshot_io_error",
            err.to_string(),
            rid,
        ),
        other => engine_error(other, rid),
    }
}

/// Slot management actions (llama.cpp-style): `POST /slots/{id}?action=save`,
/// `?action=restore` or `?action=erase`. Save/restore accept an optional
/// `filename` query parameter or JSON body `{"filename": "name.lokikv"}`;
/// the default name is `slot-<id>.lokikv`.
pub async fn slot_action(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    Path(id): Path<String>,
    Query(query): Query<SlotActionQuery>,
    body: Bytes,
) -> Response {
    let Ok(slot) = id.parse::<usize>() else {
        return bad_request(
            "invalid_slot_id",
            format!("slot id '{id}' must be a non-negative integer"),
            &rid,
        );
    };
    let action = match query.action.as_deref() {
        Some(a) if matches!(a, "save" | "restore" | "erase") => a.to_string(),
        Some(other) => {
            return bad_request(
                "invalid_action",
                format!("unknown slot action '{other}' (expected save, restore or erase)"),
                &rid,
            )
        }
        None => {
            return bad_request(
                "invalid_action",
                "missing 'action' query parameter (expected save, restore or erase)",
                &rid,
            )
        }
    };
    let body_parsed: SlotActionBody = if body.is_empty() {
        SlotActionBody::default()
    } else {
        match serde_json::from_slice::<SlotActionBody>(&body) {
            Ok(v) => v,
            Err(e) => {
                return bad_request("invalid_json", format!("invalid JSON body: {e}"), &rid);
            }
        }
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model_not_ready",
                "The model is not ready.",
                &rid,
            )
        }
    };
    let filename_arg = body_parsed.filename.or(query.filename);
    match action.as_str() {
        "save" => {
            let (filename, path) = match resolve_slot_save_path(&state, slot, filename_arg, &rid) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let engine_op = engine.clone();
            let path_op = path.clone();
            let result =
                tokio::task::spawn_blocking(move || engine_op.save_slot_to(slot, &path_op)).await;
            match result {
                Ok(Ok(info)) => Json(json!({
                    "slot": slot,
                    "action": "save",
                    "filename": filename,
                    "saved": true,
                    "tokens": info.tokens,
                    "capacity": info.capacity,
                    "layers": info.layers,
                    "kv_type": info.kv_type,
                    "backend": info.backend,
                    "bytes": info.bytes,
                    "payload_bytes": info.payload_bytes,
                }))
                .into_response(),
                Ok(Err(e)) => slot_error_response(&e, &rid),
                Err(e) => openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    format!("slot save task failed: {e}"),
                    &rid,
                ),
            }
        }
        "restore" => {
            let (filename, path) = match resolve_slot_save_path(&state, slot, filename_arg, &rid) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let engine_op = engine.clone();
            let path_op = path.clone();
            let result =
                tokio::task::spawn_blocking(move || engine_op.restore_slot_from(slot, &path_op))
                    .await;
            match result {
                Ok(Ok(info)) => Json(json!({
                    "slot": slot,
                    "action": "restore",
                    "filename": filename,
                    "restored": true,
                    "tokens": info.tokens,
                    "capacity": info.capacity,
                    "layers": info.layers,
                    "kv_type": info.kv_type,
                    "backend": info.backend,
                    "bytes": info.bytes,
                    "payload_bytes": info.payload_bytes,
                }))
                .into_response(),
                Ok(Err(e)) => slot_error_response(&e, &rid),
                Err(e) => openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    format!("slot restore task failed: {e}"),
                    &rid,
                ),
            }
        }
        "erase" => {
            let engine_op = engine.clone();
            let result =
                tokio::task::spawn_blocking(move || engine_op.erase_slot_cache(slot)).await;
            match result {
                Ok(Ok(())) => Json(json!({
                    "slot": slot,
                    "action": "erase",
                    "erased": true,
                }))
                .into_response(),
                Ok(Err(e)) => slot_error_response(&e, &rid),
                Err(e) => openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    format!("slot erase task failed: {e}"),
                    &rid,
                ),
            }
        }
        _ => unreachable!("action validated above"),
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub parse_special: Option<bool>,
    #[serde(default)]
    pub with_pieces: Option<bool>,
    #[serde(default)]
    pub add_special: Option<bool>,
}

pub async fn tokenize(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<TokenizeRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
    };
    let Some(text) = req.content.or(req.prompt) else {
        return bad_request("invalid_request_error", "'content' is required", &rid);
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model_not_ready",
                "The model is not ready.",
                &rid,
            )
        }
    };
    let tok = engine.tokenizer();
    let parse_special = req.parse_special.unwrap_or(true);
    let add_special = req.add_special.unwrap_or(true);
    let add_bos = add_special && tok.add_bos();
    let ids = tok.encode_with_flags(&text, parse_special, add_bos, false);
    if req.with_pieces.unwrap_or(false) {
        let pieces: Vec<Value> = ids
            .iter()
            .map(|&id| json!({"id": id, "piece": tok.token(id).unwrap_or("")}))
            .collect();
        Json(json!({"tokens": pieces})).into_response()
    } else {
        Json(json!({"tokens": ids})).into_response()
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct DetokenizeRequest {
    #[serde(default)]
    pub tokens: Vec<u32>,
}

pub async fn detokenize(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<DetokenizeRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
    };
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model_not_ready",
                "The model is not ready.",
                &rid,
            )
        }
    };
    match engine.detokenize(&req.tokens, false) {
        Ok(content) => Json(json!({"content": content})).into_response(),
        Err(e) => engine_error(&e, &rid),
    }
}

pub async fn apply_template(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
    };
    if let Err(resp) = ensure_model(&state, req.model.as_deref(), &rid) {
        return resp;
    }
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model_not_ready",
                "The model is not ready.",
                &rid,
            )
        }
    };
    let messages = match build_chat_messages(&req) {
        Ok(m) => m,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
    let opts = build_chat_options(&req);
    match crate::common::render_chat_compat_for_generation(&engine, &messages, &opts) {
        Ok(rendered) => Json(json!({"prompt": rendered.prompt})).into_response(),
        Err(e) => engine_error(&e, &rid),
    }
}

// ---------------------------------------------------------------------------
// llama.cpp native completion (`/completion`, `/completions`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LlamaCompletionRequest {
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub n_predict: Option<i64>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<StopSeq>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub return_tokens: Option<bool>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub json_schema: Option<Value>,
    #[serde(default)]
    pub grammar: Option<String>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
}

fn timings_json(stats: &GenerationStats) -> Value {
    let prompt_ms = stats.prompt_ms;
    let predicted_ms = stats.decode_ms;
    let prompt_n = stats.prompt_tokens;
    let predicted_n = stats.completion_tokens;
    json!({
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": if prompt_n > 0 { prompt_ms / prompt_n as f64 } else { 0.0 },
        "prompt_per_second": if prompt_ms > 0.0 { prompt_n as f64 * 1000.0 / prompt_ms } else { 0.0 },
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": if predicted_n > 0 { predicted_ms / predicted_n as f64 } else { 0.0 },
        "predicted_per_second": if predicted_ms > 0.0 { predicted_n as f64 * 1000.0 / predicted_ms } else { 0.0 },
    })
}

fn generation_settings_json(params: &SamplingParams) -> Value {
    json!({
        "n_predict": if params.max_tokens == 0 { -1 } else { params.max_tokens as i64 },
        "temperature": params.temperature,
        "top_k": params.top_k,
        "top_p": params.top_p,
        "min_p": params.min_p,
        "presence_penalty": params.presence_penalty,
        "frequency_penalty": params.frequency_penalty,
        "repetition_penalty": params.repetition_penalty,
        "seed": params.seed.map(|s| s as i64).unwrap_or(-1),
    })
}

fn stop_fields(output: &GenerationOutput) -> (&'static str, bool, String) {
    match output.finish_reason {
        FinishReason::Stop => {
            if let Some(word) = &output.stats.stop_sequence {
                ("word", true, word.clone())
            } else {
                ("eos", true, String::new())
            }
        }
        FinishReason::Length => ("limit", false, String::new()),
        FinishReason::Cancelled => ("none", false, String::new()),
    }
}

#[allow(clippy::too_many_arguments)]
fn llama_completion_json(
    output: &GenerationOutput,
    content: &str,
    prompt_text: &str,
    model: &str,
    settings: &Value,
    include_tokens: bool,
) -> Value {
    let (stop_type, stop, stopping_word) = stop_fields(output);
    let mut obj = json!({
        "content": content,
        "stop": stop,
        "stop_type": stop_type,
        "stopping_word": stopping_word,
        "tokens_predicted": output.stats.completion_tokens,
        "tokens_evaluated": output.stats.prompt_tokens,
        "tokens_cached": output.stats.cached_prompt_tokens,
        "prompt": prompt_text,
        "generation_settings": settings,
        "has_new_line": content.contains('\n'),
        "truncated": false,
        "id_slot": 0,
        "model": model,
        "timings": timings_json(&output.stats),
    });
    if let Some(map) = obj.as_object_mut() {
        if include_tokens {
            map.insert("tokens".into(), json!(output.tokens));
        }
    }
    obj
}

#[derive(Clone)]
struct LlamaStreamMeta {
    prompt_text: String,
    model: String,
    settings: Value,
}

fn llama_stream(response_events: Vec<Result<Event, Infallible>>) -> Response {
    let sse = Sse::new(stream::iter(response_events)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .text("keep-alive"),
    );
    let mut resp = sse.into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

fn llama_completion_sse(
    rx: tokio::sync::mpsc::Receiver<GenMessage>,
    guard: crate::stream::CancelGuard,
    meta: LlamaStreamMeta,
) -> Response {
    let inner = Box::pin(guarded_stream(rx, guard));
    let rest = stream::unfold((inner, meta, 0u64), |(mut inner, meta, count)| async move {
        loop {
            match inner.next().await {
                None => return None,
                Some(GenMessage::Event(StreamEvent::Delta { text, .. })) => {
                    if text.is_empty() {
                        continue;
                    }
                    let new_count = count + 1;
                    let chunk = json!({
                        "content": text,
                        "tokens_predicted": new_count,
                        "stop": false,
                    });
                    let ev = Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                    return Some((stream::iter(vec![ev]), (inner, meta, new_count)));
                }
                Some(GenMessage::Event(StreamEvent::Done(_))) => continue,
                Some(GenMessage::Event(StreamEvent::TokenLogprob(_))) => continue,
                Some(GenMessage::Finished(Ok(output))) => {
                    let full = llama_completion_json(
                        &output,
                        "",
                        &meta.prompt_text,
                        &meta.model,
                        &meta.settings,
                        true,
                    );
                    let ev = Ok(Event::default().data(full.to_string()));
                    return Some((stream::iter(vec![ev]), (inner, meta, count)));
                }
                Some(GenMessage::Finished(Err(err))) => {
                    let (_, code, msg) = classify_engine_error(&err);
                    let chunk =
                        json!({"error": {"message": msg, "type": "server_error", "code": code}});
                    let ev = Ok(Event::default().data(chunk.to_string()));
                    return Some((stream::iter(vec![ev]), (inner, meta, count)));
                }
            }
        }
    })
    .flatten();
    let sse = Sse::new(rest).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(5))
            .text("keep-alive"),
    );
    let mut resp = sse.into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

pub async fn completion(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    payload: Result<Json<LlamaCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match payload {
        Ok(Json(r)) => r,
        Err(rej) => return crate::common::json_rejection_response(rej, false, &rid),
    };
    if req
        .json_schema
        .as_ref()
        .map(|v| !v.is_null())
        .unwrap_or(false)
        || req
            .grammar
            .as_deref()
            .map(|g| !g.is_empty())
            .unwrap_or(false)
        || req
            .response_format
            .as_ref()
            .map(|v| !v.is_null())
            .unwrap_or(false)
    {
        return bad_request(
            "unsupported_parameter",
            "structured output (grammar/json_schema/response_format) is not supported by this build",
            &rid,
        );
    }
    if let Some(bias) = &req.logit_bias {
        let non_zero = bias
            .as_object()
            .map(|m| {
                m.values()
                    .any(|v| v.as_f64().map(|x| x != 0.0).unwrap_or(true))
            })
            .unwrap_or(false);
        if non_zero {
            return bad_request(
                "logit_bias_not_supported",
                "non-zero logit_bias is not supported by this build",
                &rid,
            );
        }
    }
    let Some(prompt_value) = req.prompt.as_ref() else {
        return bad_request("invalid_request_error", "'prompt' is required", &rid);
    };
    if let Value::Array(items) = prompt_value {
        // A prompt array of strings/ids is a single mixed prompt, not several prompts.
        let _ = items;
    }
    let engine = match state.require_engine() {
        Ok(e) => e,
        Err(_) => {
            return openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "model_not_ready",
                "The model is not ready.",
                &rid,
            )
        }
    };
    let prompt_ids = match encode_prompt_value(&engine, prompt_value) {
        Ok(ids) => ids,
        Err(msg) => return bad_request("invalid_request_error", msg, &rid),
    };
    if prompt_ids.is_empty() {
        return engine_error(&EngineError::EmptyPrompt, &rid);
    }
    let capacity = engine.info().context_capacity;
    if prompt_ids.len() > capacity {
        return engine_error(
            &EngineError::ContextLengthExceeded {
                needed: prompt_ids.len(),
                capacity,
            },
            &rid,
        );
    }
    let limit_opt = req.n_predict.or(req.max_tokens);
    let (params, zero) = match completion_sampling_params(
        limit_opt,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        req.stop.clone(),
        req.ignore_eos,
    ) {
        Ok(v) => v,
        Err(e) => return engine_error(&e, &rid),
    };
    let prompt_text = match prompt_value {
        Value::String(s) => s.clone(),
        _ => engine.tokenizer().decode(&prompt_ids, false),
    };
    let alias = state.model_alias();
    let settings = generation_settings_json(&params);
    let return_tokens = req.return_tokens.unwrap_or(false);
    let streaming = req.stream.unwrap_or(false);

    if zero {
        let stats = GenerationStats {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            tokens_per_second: 0.0,
            finish_reason: FinishReason::Length,
            seed: params.seed.unwrap_or(0),
            stop_sequence: None,
            cached_prompt_tokens: 0,
            speculative_rounds: 0,
            draft_tokens_offered: 0,
            draft_tokens_accepted: 0,
        };
        let out = GenerationOutput {
            content: String::new(),
            reasoning: String::new(),
            finish_reason: FinishReason::Length,
            stats,
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
        };
        state.record_success(&out.stats);
        let full = llama_completion_json(&out, "", &prompt_text, &alias, &settings, true);
        if streaming {
            return llama_stream(vec![Ok(Event::default().data(full.to_string()))]);
        }
        let obj = llama_completion_json(&out, "", &prompt_text, &alias, &settings, return_tokens);
        return Json(obj).into_response();
    }

    let gen_req = loki_engine::GenerateRequest {
        beginnings: Vec::new(),
        prompt: String::new(),
        prompt_tokens: Some(prompt_ids.clone()),
        params: params.clone(),
        parse_reasoning: false,
        starts_in_reasoning: false,
        json_constraint: None,
        logit_bias: Vec::new(),
        logprobs: None,
    };
    state.make_way(None);
    let Ok(permit) = state.acquire_slot_permit().await else {
        return crate::state::busy_response(false, &rid);
    };
    state.begin_request(&rid.0, prompt_ids.len()).await;
    let (rx, guard) = spawn_generation(
        state.clone(),
        engine,
        gen_req,
        Vec::new(),
        Some(permit),
        None,
    );
    if streaming {
        let meta = LlamaStreamMeta {
            prompt_text,
            model: alias,
            settings,
        };
        llama_completion_sse(rx, guard, meta)
    } else {
        match collect_generation(rx, guard).await {
            Ok(out) => {
                let obj = llama_completion_json(
                    &out,
                    &out.content,
                    &prompt_text,
                    &alias,
                    &settings,
                    return_tokens,
                );
                Json(obj).into_response()
            }
            Err(e) => engine_error(&e, &rid),
        }
    }
}

pub async fn fallback(Extension(rid): Extension<RequestId>) -> Response {
    openai_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "not_found",
        "Unknown endpoint.",
        &rid,
    )
}

#[cfg(test)]
mod slot_tests {
    use super::{attach_architecture_sections, sanitize_slot_filename};

    #[test]
    fn slot_filename_sanitizer_accepts_safe_names() {
        for name in ["slot-0.lokikv", "my_snapshot.kv", "A.b-c_1.lokikv", "slot0"] {
            assert_eq!(sanitize_slot_filename(name).unwrap(), name);
        }
    }

    #[test]
    fn slot_filename_sanitizer_rejects_traversal_and_bad_names() {
        for bad in [
            "",
            ".",
            "..",
            "../x",
            "sub/x",
            "sub\\x",
            "..\\x",
            "a..b",
            ".hidden",
            "trailing.",
            "space name.lokikv",
            "colon:name",
            "con.lokikv",
            "NUL",
            "com1.lokikv",
            "lpt9",
            "semi;rm",
            "unicode-é.lokikv",
        ] {
            assert!(
                sanitize_slot_filename(bad).is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        let long = format!("{}.lokikv", "a".repeat(140));
        assert!(sanitize_slot_filename(&long).is_err());
    }

    #[test]
    fn props_attach_includes_glm5_next_summary_and_gpu_layout_synthetic() {
        let info: loki_engine::ModelInfo = serde_json::from_str(
            r#"{
            "name": "synthetic-glm5",
            "architecture": "glm5-next",
            "path": "synthetic.gguf",
            "n_params": 1,
            "n_vocab": 154880,
            "n_embd": 4096,
            "n_layer": 46,
            "n_head": 64,
            "n_head_kv": 32,
            "key_length": 512,
            "value_length": 512,
            "n_ff": 12288,
            "n_expert": 288,
            "n_expert_used": 8,
            "is_moe": true,
            "context_length": 1048576,
            "context_capacity": 64,
            "rope_freq_base": 10000.0,
            "rope_dim": 0,
            "rope_scaling": "none",
            "rms_eps": 0.00001,
            "quantization": ["Q8_0"],
            "tensor_bytes": 1,
            "kv_cache_bytes": 123,
            "tokenizer_kind": "gpt2",
            "tokenizer_pre": "glm4",
            "chat_template": true,
            "backend": "hybrid (glm5-next ...)",
            "kv_type": "f32",
            "format": "gguf",
            "glm5_next": {
                "hidden_size": 4096,
                "vocab_size": 154880,
                "text_layers": 45,
                "kda_layers": 34,
                "mla_layers": 11,
                "dense_layers": 3,
                "moe_layers": 42,
                "nextn_blocks": 0,
                "experts": 288,
                "experts_per_token": 8,
                "shared_expert": true,
                "kda_heads": 64,
                "kda_head_dim": 128,
                "mla_heads": 32,
                "mla_q_lora": 1536,
                "mla_kv_lora": 512,
                "mla_head_dim": 256,
                "indexer_heads": 32,
                "indexer_top_k": 2048,
                "indexer_kpool": 4,
                "hyper_connection_streams": 4,
                "context_length": 1048576,
                "gpu": {
                    "backend": "hybrid",
                    "adapter": "Synthetic Adapter",
                    "device_type": "DiscreteGpu",
                    "api": "Vulkan",
                    "gpu_layers": 2,
                    "cpu_layers": 43,
                    "slots": 1,
                    "dense_vram_bytes": 1,
                    "aux_vram_bytes": 2,
                    "state_vram_bytes_per_slot": 3,
                    "cpu_state_bytes_per_slot": 4,
                    "scratch_vram_bytes_per_slot": 5,
                    "active_expert_bytes_per_slot": 6,
                    "expert_cache_slots": 0,
                    "expert_cache_slot_bytes": 0,
                    "expert_cache_bytes": 0,
                    "expert_cache_shards": 0,
                    "routed_expert_bytes_total": 0,
                    "host_expert_cache_slot_bytes": 0,
                    "vram_budget_mib": 12288,
                    "configured_capacity": 64,
                    "prefetch": true,
                    "gpu_ops": ["ops"],
                    "cpu_ops": ["tail"]
                }
            }
        }"#,
        )
        .unwrap();
        let mut body = serde_json::json!({"backend": "hybrid (glm5-next ...)"});
        attach_architecture_sections(&mut body, &info);
        assert_eq!(body["glm5_next"]["hidden_size"], 4096);
        assert_eq!(body["glm5_next"]["text_layers"], 45);
        assert_eq!(body["glm5_next"]["gpu"]["backend"], "hybrid");
        assert_eq!(body["glm5_next"]["gpu"]["gpu_layers"], 2);
        assert_eq!(body["glm5_next"]["gpu"]["cpu_layers"], 43);
        assert_eq!(body["glm5_next"]["gpu"]["configured_capacity"], 64);
        assert!(body.get("minimaxm3").is_none());
    }

    #[test]
    fn props_attach_includes_all_adapter_summaries_gpu_layouts_and_offload() {
        let info: loki_engine::ModelInfo = serde_json::from_value(serde_json::json!({
            "name": "synthetic-all",
            "architecture": "llama",
            "path": "synthetic.gguf",
            "n_params": 1,
            "n_vocab": 1024,
            "n_embd": 32,
            "n_layer": 2,
            "n_head": 2,
            "n_head_kv": 1,
            "key_length": 8,
            "value_length": 8,
            "n_ff": 64,
            "n_expert": 0,
            "n_expert_used": 0,
            "is_moe": false,
            "context_length": 512,
            "context_capacity": 64,
            "rope_freq_base": 10000.0,
            "rope_dim": 8,
            "rope_scaling": "none",
            "rms_eps": 0.00001,
            "quantization": ["Q8_0"],
            "tensor_bytes": 1,
            "kv_cache_bytes": 123,
            "tokenizer_kind": "gpt2",
            "tokenizer_pre": "qwen2",
            "chat_template": true,
            "qwen4exp": {
                "hidden_size": 4096,
                "vocab_size": 151000,
                "text_layers": 40,
                "gated_delta_layers": 30,
                "sparse_attention_layers": 10,
                "nextn_blocks": 1,
                "experts": 256,
                "experts_per_token": 8,
                "shared_expert": true,
                "gdn_state_heads": 16,
                "hyper_connection_streams": 4,
                "hyper_connection_lowrank": 128,
                "ple_layers": [0],
                "ple_ngram_heads": 1,
                "ple_table_rows": 10,
                "indexer_heads": 1,
                "indexer_budget": 2048,
                "context_length": 32768,
                "gpu": {
                    "backend": "wgpu hybrid",
                    "adapter": "Synthetic Adapter",
                    "device_type": "DiscreteGpu",
                    "api": "Vulkan",
                    "full_gpu": false,
                    "hybrid": true,
                    "dense_vram_bytes": 100,
                    "expert_cache_bytes": 200,
                    "expert_cache_slots": 8,
                    "expert_slot_bytes": 25,
                    "gpu_managed_experts": true,
                    "host_expert_bytes": 0,
                    "routed_expert_bytes_total": 1000,
                    "state_vram_bytes_per_slot": 10,
                    "scratch_vram_bytes_per_slot": 11,
                    "active_expert_bytes": 12,
                    "batch_active_expert_bytes": 13,
                    "prompt_vram_bytes": 18,
                    "configured_capacity": 64,
                    "gpu_ops": ["gemv"],
                    "cpu_ops": ["ple"]
                }
            },
            "mimo2": {
                "hidden_size": 4096,
                "vocab_size": 152576,
                "text_layers": 48,
                "nextn_blocks": 3,
                "dense_layers": 0,
                "moe_layers": 48,
                "full_attention_layers": 9,
                "sliding_attention_layers": 39,
                "kv_heads_full": 4,
                "kv_heads_swa": 8,
                "head_dim": 192,
                "v_head_dim": 128,
                "rotary_dim": 64,
                "experts": 256,
                "experts_per_token": 8,
                "expert_ff": 2048,
                "dense_ff": 16384,
                "shared_expert": false,
                "sliding_window_prev": 128,
                "gating": "sigmoid",
                "value_scale": 0.707,
                "context_length": 131072,
                "rope_theta_full": 10000000.0,
                "rope_theta_swa": 10000.0
            },
            "mimo2_gpu": {
                "backend": "hybrid",
                "adapter": "Synthetic Adapter",
                "gpu_layers": 47,
                "cpu_layers": 1,
                "slots": 1,
                "kv_bytes_gpu": 100,
                "kv_bytes_gpu_total": 100,
                "kv_bytes_cpu": 10,
                "dense_weight_bytes": 200,
                "expert_format": "raw",
                "expert_cache_slots": 8,
                "expert_cache_slot_bytes": 25,
                "expert_cache_bytes": 200,
                "expert_cache_shards": 1,
                "host_expert_cache_slots": 4,
                "host_expert_cache_bytes": 100,
                "host_expert_cache_slot_bytes": 25,
                "prefill_chunk": 16,
                "vram_budget_mib": 12288,
                "prefetch": true
            },
            "minimaxm3": {
                "dense_layers": 3,
                "sparse_layers": 57,
                "hidden": 4096,
                "vocab": 200064,
                "experts": 128,
                "experts_per_token": 4,
                "shared_expert": true,
                "indexer_heads": 4,
                "indexer_block_size": 128,
                "indexer_topk_blocks": 16,
                "indexer_local_blocks": 1,
                "rope_dim": 64,
                "context_length": 1048576,
                "kv_state_bytes_per_token": 384,
                "expert_cache_mib": 32768,
                "sharded": true
            },
            "muse_glimmer": {
                "hidden_size": 4096,
                "vocab_size": 202048,
                "layers": 52,
                "sliding_layers": 39,
                "full_attention_layers": 13,
                "heads": 32,
                "kv_heads": 2,
                "head_dim": 128,
                "intermediate_size": 19968,
                "sliding_window": 2048,
                "context_length": 1048576,
                "gpu": {
                    "backend": "hybrid",
                    "adapter": "Synthetic Adapter",
                    "api": "Vulkan",
                    "gpu_layers": 50,
                    "cpu_layers": 2,
                    "slots": 1,
                    "dense_weight_bytes": 100,
                    "kv_bytes_gpu": 10,
                    "kv_bytes_gpu_total": 10,
                    "kv_bytes_cpu": 1,
                    "kv_bytes_total_per_slot": 11,
                    "scratch_vram_bytes_per_slot": 2,
                    "aux_bytes": 3,
                    "configured_capacity": 64,
                    "vram_budget_mib": 14336,
                    "embedding_on_gpu": true,
                    "output_head_on_gpu": false,
                    "gpu_ops": ["gemv"],
                    "cpu_ops": ["head"]
                }
            },
            "glm5_next": {
                "hidden_size": 4096,
                "vocab_size": 154880,
                "text_layers": 45,
                "kda_layers": 34,
                "mla_layers": 11,
                "dense_layers": 3,
                "moe_layers": 42,
                "nextn_blocks": 0,
                "experts": 288,
                "experts_per_token": 8,
                "shared_expert": true,
                "kda_heads": 64,
                "kda_head_dim": 128,
                "mla_heads": 32,
                "mla_q_lora": 1536,
                "mla_kv_lora": 512,
                "mla_head_dim": 256,
                "indexer_heads": 32,
                "indexer_top_k": 2048,
                "indexer_kpool": 4,
                "hyper_connection_streams": 4,
                "context_length": 1048576
            },
            "deepseek_v41": {
                "hidden_size": 5120,
                "vocab_size": 129280,
                "text_layers": 40,
                "context_length": 163840,
                "heads": 64,
                "head_dim": 512,
                "rope_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "sliding_window": 128,
                "moe_intermediate_size": 1024,
                "experts": 384,
                "experts_per_token": 6,
                "shared_experts": 1,
                "routed_scale": 1.5,
                "swiglu_limit": 10.0,
                "hc_streams": 4,
                "hc_sinkhorn_iters": 20,
                "compress_ratios": [0, 0, 2, 1],
                "kv_source_layers": [2, 8],
                "index_source_layers": [2, 8],
                "candidate_source_layer": 20,
                "index_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "candidate_block_size": 8,
                "candidate_topk_blocks": 2048,
                "engram_layers": [1, 14],
                "engram_num_embeddings": [1, 2],
                "engram_table_rows": 10,
                "engram_max_ngram_size": 3,
                "engram_n_heads": 1,
                "engram_head_dim": 256,
                "engram_compressed_vocab_size": 16,
                "engram_table_attached": true,
                "engram_hot_profile": true,
                "engram_cache_mib": 2048,
                "engram_cache_rows": 10,
                "engram_disabled": false,
                "expert_cache_mib": 57344,
                "expert_execution": "host-mmap",
                "prefill_chunk": 512,
                "expert_io_threads": 8,
                "dspark": null,
                "dspark_tensors_mapped": 75,
                "dspark_inert": true
            },
            "deepseek_v41_gpu": {
                "backend": "gpu (deepseek_v41 hybrid)",
                "adapter": "Synthetic Adapter",
                "device_type": "DiscreteGpu",
                "api": "Vulkan",
                "gpu_layers": 40,
                "cpu_layers": 0,
                "slots": 1,
                "dense_weight_bytes": 100,
                "dense_tensors": 1,
                "expert_format": "raw",
                "expert_slot_words": 16,
                "expert_slot_bytes": 64,
                "vram_expert_cache_slots": 4,
                "vram_expert_cache_bytes": 256,
                "active_expert_bytes": 128,
                "host_expert_cache_slots": 1,
                "host_expert_cache_bytes": 64,
                "host_expert_cache_slot_bytes": 64,
                "host_expert_cache_enabled": true,
                "configured_capacity": 64,
                "state_vram_bytes_per_slot": 10,
                "scratch_vram_bytes_per_slot": 11,
                "vram_budget_mib": 12288,
                "vram_fixed_bytes": 1000,
                "vram_headroom_bytes": 100,
                "prefill_chunk": 512,
                "engram_gather_placement": "host",
                "gpu_ops": ["gemv"],
                "cpu_ops": ["engram"]
            },
            "offload": {
                "requested_mode": "auto",
                "resolved_mode": "cpu+gpu",
                "architecture": "llama",
                "is_moe": false,
                "n_layer": 2,
                "n_gpu_layers": 1,
                "active_bytes_per_token": 10,
                "total_weight_bytes": 100,
                "vram_budget_bytes": 1000,
                "ram_budget_bytes": 2000,
                "vram_active_bytes": 5,
                "ram_active_bytes": 3,
                "stream_active_bytes": 2,
                "pcie_transfer_bytes": 0,
                "vram_resident_bytes": 50,
                "ram_resident_bytes": 20,
                "disk_pack_bytes": 0,
                "staging_bytes": 0,
                "prefetch_slots": 2,
                "estimate": {
                    "vram_bw_gbps": 600.0,
                    "ram_bw_gbps": 55.0,
                    "pcie_bw_gbps": 32.0,
                    "disk_bw_gbps": 14.7,
                    "tokens_per_sec_upper": 10.0,
                    "tokens_per_sec_disk_bound": 1.0,
                    "bound": "ram"
                },
                "notes": []
            }
        }))
        .unwrap();
        let mut body = serde_json::json!({"warnings": []});
        attach_architecture_sections(&mut body, &info);
        assert_eq!(body["qwen4exp"]["hidden_size"], 4096);
        assert_eq!(body["qwen4exp"]["gpu"]["backend"], "wgpu hybrid");
        assert_eq!(body["qwen4exp"]["gpu"]["configured_capacity"], 64);
        assert_eq!(body["mimo2"]["hidden_size"], 4096);
        assert_eq!(body["mimo2_gpu"]["backend"], "hybrid");
        assert_eq!(body["mimo2_gpu"]["gpu_layers"], 47);
        assert_eq!(body["minimaxm3"]["hidden"], 4096);
        assert_eq!(body["muse_glimmer"]["layers"], 52);
        assert_eq!(body["muse_glimmer"]["gpu"]["backend"], "hybrid");
        assert_eq!(body["glm5_next"]["hidden_size"], 4096);
        assert_eq!(body["deepseek_v41"]["hidden_size"], 5120);
        assert_eq!(
            body["deepseek_v41_gpu"]["backend"],
            "gpu (deepseek_v41 hybrid)"
        );
        assert_eq!(body["offload"]["architecture"], "llama");
        assert_eq!(body["offload"]["resolved_mode"], "cpu+gpu");
        assert_eq!(body["offload"]["estimate"]["bound"], "ram");
    }
}
