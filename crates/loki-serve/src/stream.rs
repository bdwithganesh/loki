//! Bridge between the blocking engine generation loop and async SSE streams.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::Stream;
use loki_engine::{Engine, GenerateRequest, StreamEvent};
use tokio::sync::mpsc;

use crate::state::AppState;

/// Messages produced by a background generation task.
pub enum GenMessage {
    Event(StreamEvent),
    Finished(Result<loki_engine::GenerationOutput, loki_engine::EngineError>),
}

/// Dropping the guard (e.g. client disconnect) cancels the generation loop.
pub struct CancelGuard {
    cancel: Arc<AtomicBool>,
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
        }
    }
}

/// Run [`Engine::generate`] on the blocking pool, publish counters and forward
/// streaming events. `state.begin_request` must have been called by the handler.
pub fn spawn_generation(
    state: AppState,
    engine: Engine,
    request: GenerateRequest,
    images: Vec<Vec<u8>>,
) -> (mpsc::Receiver<GenMessage>, CancelGuard) {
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
        let result = if images.is_empty() {
            engine.generate(&request, Some(&cancel_task), &mut on_event)
        } else {
            engine.generate_with_images(&request, &images, Some(&cancel_task), &mut on_event)
        };
        let summary = match &result {
            Ok(out) => Ok(out.clone()),
            Err(err) => Err(err.to_string()),
        };
        state.finish_request(&summary);
        let _ = tx.blocking_send(GenMessage::Finished(result));
    });

    (rx, CancelGuard { cancel })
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
