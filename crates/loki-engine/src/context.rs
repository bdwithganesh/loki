//! Main memory for contexts that grow with the conversation.

use crate::memory::HostMemory;
use crate::EngineError;

/// Physical memory that a growing context leaves to everything else.
const HOST_RESERVE_BYTES: u64 = 4 << 30;

/// Fail with a message for the user unless `bytes` more fit into main memory.
pub(crate) fn require_host_memory(bytes: u64) -> Result<(), EngineError> {
    match HostMemory::query().available_bytes() {
        Some(available) if available < bytes.saturating_add(HOST_RESERVE_BYTES) => {
            Err(EngineError::ContextMemory(format!(
                "it needs {} more main memory, but only {} are free, of which {} stay reserved for other programs",
                gib(bytes),
                gib(available),
                gib(HOST_RESERVE_BYTES),
            )))
        }
        _ => Ok(()),
    }
}

pub(crate) fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}
