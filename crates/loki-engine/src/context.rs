//! Main memory for contexts that grow with the conversation.

use crate::memory::HostMemory;
use crate::EngineError;

/// Memory that a growing context leaves to everything else, on a large computer.
const HOST_RESERVE_BYTES: u64 = 4 << 30;

/// How much of the main memory a growing context may still take. `None` if unknown.
fn spare_bytes(memory: &HostMemory) -> Option<u64> {
    let available = memory.available_bytes()?;
    let total = memory.total_bytes().unwrap_or(u64::MAX);
    let reserve = HOST_RESERVE_BYTES.min(total / 8);
    // A small step is fine even if other programs have filled the memory.
    Some(available.saturating_sub(reserve).max(available / 4))
}

/// Fail with a message for the user unless `bytes` more fit into main memory.
pub(crate) fn require_host_memory(bytes: u64) -> Result<(), EngineError> {
    let memory = HostMemory::query();
    let (Some(available), Some(spare)) = (memory.available_bytes(), spare_bytes(&memory)) else {
        return Ok(());
    };
    if bytes <= spare {
        return Ok(());
    }
    Err(EngineError::ContextMemory(format!(
        "it needs {} more main memory, but only {} are free, of which {} stay reserved for other programs",
        gib(bytes),
        gib(available),
        gib(available - spare),
    )))
}

pub(crate) fn gib(bytes: u64) -> String {
    const GIB: u64 = 1 << 30;
    if bytes < GIB {
        return format!("{} MiB", bytes.div_ceil(1 << 20));
    }
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn spare(total: u64, available: u64) -> u64 {
        spare_bytes(&HostMemory::from_bytes(Some(total), Some(available))).unwrap()
    }

    #[test]
    fn small_computers_have_room_for_a_growing_context() {
        assert_eq!(spare(96 * GIB, 60 * GIB), 56 * GIB);
        assert_eq!(spare(16 * GIB, 6 * GIB), 4 * GIB);
        // A Mac with 7 GiB, of which 3.4 are free, could not grow at all.
        assert_eq!(spare(7 * GIB, 3482 * MIB), 3482 * MIB - 896 * MIB);
        assert_eq!(spare(8 * GIB, GIB), 256 * MIB);
        assert_eq!(spare(96 * GIB, 2 * GIB), 512 * MIB);
        assert_eq!(spare_bytes(&HostMemory::from_bytes(None, None)), None);
    }

    #[test]
    fn sizes_are_readable() {
        assert_eq!(gib(300 * 1024), "1 MiB");
        assert_eq!(gib(GIB - 1), "1024 MiB");
        assert_eq!(gib(3 * GIB / 2), "1.5 GiB");
    }
}
