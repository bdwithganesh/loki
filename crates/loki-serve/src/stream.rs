//! Bridge between the blocking engine generation loop and async SSE streams.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::Stream;
use loki_engine::{Engine, GenerateRequest, StreamEvent};
use tokio::sync::mpsc;

use crate::common::classify_engine_error;
use crate::state::AppState;
use crate::work::Work;

/// Messages produced by a background generation task.
pub enum GenMessage {
    Event(StreamEvent),
    Finished(Result<loki_engine::GenerationOutput, loki_engine::EngineError>),
}

/// Dropping the guard (e.g. client disconnect) cancels the generation loop.
pub struct CancelGuard {
    cancel: Arc<AtomicBool>,
    /// Admission permit held until the stream/generation guard is dropped.
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl CancelGuard {
    #[cfg(test)]
    pub(crate) fn for_test() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            _permit: None,
        }
    }
}

/// Run [`Engine::generate`] on the blocking pool, publish counters and forward
/// streaming events. `state.begin_request` must have been called by the handler.
pub(crate) fn spawn_generation(
    state: AppState,
    engine: Engine,
    request: GenerateRequest,
    images: Vec<Vec<u8>>,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
    work: Option<Work>,
) -> (mpsc::Receiver<GenMessage>, CancelGuard) {
    if let Some(work) = &work {
        work.begin();
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_task = Arc::clone(&cancel);
    let (tx, rx) = mpsc::channel::<GenMessage>(64);
    let tx_cb = tx.clone();

    tokio::task::spawn_blocking(move || {
        let cancel_cb = Arc::clone(&cancel_task);
        let mut on_event = |ev: StreamEvent| match ev {
            StreamEvent::Delta { .. } | StreamEvent::TokenLogprob(_) => {
                if tx_cb.blocking_send(GenMessage::Event(ev)).is_err() {
                    cancel_cb.store(true, Ordering::Relaxed);
                }
            }
            StreamEvent::Done(_) => {}
        };
        let result = catch_generation_panic(|| {
            if images.is_empty() {
                engine.generate(&request, Some(&cancel_task), &mut on_event)
            } else {
                engine.generate_with_images(&request, &images, Some(&cancel_task), &mut on_event)
            }
        });
        let summary = match &result {
            Ok(out) => Ok(out.clone()),
            Err(err) => Err(err.to_string()),
        };
        state.finish_request(&summary);
        let failure = result.as_ref().err();
        let failure = failure.filter(|error| classify_engine_error(error).0.is_server_error());
        if let Some(error) = failure {
            // Clients only learn that there was one.
            tracing::error!(%error, "an answer could not be generated");
        }
        state.note_engine_outcome(failure.is_none());
        let answer = result.as_ref().ok().filter(|_| work.is_some());
        let answer = answer.map(|answer| answer.content.clone());
        let _ = tx.blocking_send(GenMessage::Finished(result));
        if let (Some(work), Some(answer)) = (work, answer) {
            work.end(&answer);
        }
    });

    (
        rx,
        CancelGuard {
            cancel,
            _permit: permit,
        },
    )
}

/// Convert a panic escaping the generation worker into an `EngineError` so the
/// request counters are released and streaming clients receive an error instead
/// of a silently dropped stream.
pub(crate) fn catch_generation_panic<F>(
    f: F,
) -> Result<loki_engine::GenerationOutput, loki_engine::EngineError>
where
    F: FnOnce() -> Result<loki_engine::GenerationOutput, loki_engine::EngineError>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            Err(loki_engine::EngineError::Inference(format!(
                "generation worker panicked: {detail}"
            )))
        }
    }
}

/// Turn a receiver + cancel guard into a cancellable stream.
pub fn guarded_stream(
    rx: mpsc::Receiver<GenMessage>,
    guard: CancelGuard,
) -> impl Stream<Item = GenMessage> + Send + 'static {
    futures_util::stream::unfold((rx, guard), |(mut rx, guard)| async move {
        rx.recv().await.map(|msg| (msg, (rx, guard)))
    })
}

/// Collect a non-streaming generation, ignoring event deltas.
pub async fn collect_generation(
    mut rx: mpsc::Receiver<GenMessage>,
    guard: CancelGuard,
) -> Result<loki_engine::GenerationOutput, loki_engine::EngineError> {
    let _guard = guard;
    while let Some(msg) = rx.recv().await {
        if let GenMessage::Finished(result) = msg {
            return result;
        }
    }
    Err(loki_engine::EngineError::Inference(
        "generation worker stopped unexpectedly".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panic_in_generation_worker_is_converted_to_engine_error() {
        let result = catch_generation_panic(|| panic!("synthetic worker panic"));
        match result {
            Err(loki_engine::EngineError::Inference(msg)) => {
                assert!(msg.contains("generation worker panicked"), "{msg}");
                assert!(msg.contains("synthetic worker panic"), "{msg}");
            }
            other => panic!("expected Inference error, got {other:?}"),
        }
        // Non-panicking results pass through unchanged.
        let ok = catch_generation_panic(|| {
            Err::<loki_engine::GenerationOutput, _>(loki_engine::EngineError::EmptyPrompt)
        });
        assert!(matches!(ok, Err(loki_engine::EngineError::EmptyPrompt)));
    }
}
