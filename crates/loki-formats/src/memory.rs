//! RAM-aware defaults for anonymous host allocations (expert caches, Engram
//! hot-row caches, conversion/materialization budgets, multi-slot state).
//!
//! Loki targets consumer hardware, including 12 GB RAM systems that also run
//! a desktop. Anonymous host allocations are kept conservative by default and
//! scale with physical RAM; `--low-memory` / `LOKI_LOW_MEMORY` (or a total RAM
//! of at most [`LOW_MEMORY_RAM_THRESHOLD_BYTES`]) selects the explicit
//! low-memory profile with smaller caps and prefill chunks. Explicit
//! `--*-mib` flags remain opt-in overrides.
//!
//! All formulas live in pure functions taking [`HostMemory`] so tests can
//! simulate 12 GB, 8 GB, 96 GB and unknown-RAM machines without allocating.

use std::sync::OnceLock;

pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * KIB;
pub const GIB: u64 = 1024 * MIB;

/// Total physical RAM at or below which the low-memory profile is selected
/// automatically (12 GB systems report slightly less than 12 GiB usable).
pub const LOW_MEMORY_RAM_THRESHOLD_BYTES: u64 = 12 * GIB;
/// Automatic host expert cache default: `min(cap, physical RAM / 8)`.
pub const HOST_CACHE_RAM_DIVISOR: u64 = 8;
/// Low-memory profile cap for automatic host expert caches (1 GiB).
pub const LOW_MEMORY_HOST_CACHE_CAP_MIB: u64 = 1024;
/// Automatic host expert cache default when physical RAM is unknown (1 GiB).
pub const FALLBACK_HOST_CACHE_MIB: u64 = 1024;
/// Low-memory host expert cache fallback when physical RAM is unknown.
pub const LOW_MEMORY_FALLBACK_HOST_CACHE_MIB: u64 = 512;
/// Normal materialization cap: `min(2 GiB, physical RAM / 4)`.
pub const DEFAULT_MATERIALIZE_CAP_BYTES: u64 = 2 * GIB;
/// Low-memory materialization cap: `min(1 GiB, physical RAM / 8)`.
pub const LOW_MEMORY_MATERIALIZE_CAP_BYTES: u64 = GIB;
/// Fallback materialization budget when physical RAM is unknown.
pub const FALLBACK_MATERIALIZE_BYTES: u64 = GIB;
/// Low-memory fallback materialization budget when RAM is unknown.
pub const LOW_MEMORY_FALLBACK_MATERIALIZE_BYTES: u64 = 512 * MIB;
/// Low-memory profile cap for default VRAM budgets (tighter than the legacy
/// 12-14 GiB 16 GB-card defaults).
pub const LOW_MEMORY_VRAM_BUDGET_CAP_MIB: u64 = 8192;
/// Cap for the DeepSeek-V4.1 Engram hot-row cache (MiB).
pub const ENGRAM_CACHE_CAP_MIB: u64 = 2048;
/// Low-memory profile cap for the Engram hot-row cache (MiB).
pub const LOW_MEMORY_ENGRAM_CACHE_CAP_MIB: u64 = 256;
/// Fallback Engram cache budget when RAM is unknown (MiB).
pub const FALLBACK_ENGRAM_CACHE_MIB: u64 = 512;
/// Low-memory fallback Engram cache budget when RAM is unknown (MiB).
pub const LOW_MEMORY_FALLBACK_ENGRAM_CACHE_MIB: u64 = 256;

/// Physical/available host RAM snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostMemory {
    total_bytes: Option<u64>,
    available_bytes: Option<u64>,
}

impl HostMemory {
    /// Query the host's total and available physical RAM once per call. Returns
    /// `None` fields on unsupported systems or query failure.
    pub fn query() -> Self {
        query_host_memory()
    }

    /// Process-cached host RAM snapshot (queried once via [`OnceLock`]).
    pub fn cached() -> Self {
        static CACHED: OnceLock<HostMemory> = OnceLock::new();
        *CACHED.get_or_init(HostMemory::query)
    }

    /// Test/injection helper with only a total RAM value.
    pub fn from_total_bytes(total_bytes: Option<u64>) -> Self {
        Self {
            total_bytes,
            available_bytes: None,
        }
    }

    /// Test/injection helper with total and available RAM values.
    pub fn from_bytes(total_bytes: Option<u64>, available_bytes: Option<u64>) -> Self {
        Self {
            total_bytes,
            available_bytes,
        }
    }

    pub fn total_bytes(&self) -> Option<u64> {
        self.total_bytes
    }

    pub fn available_bytes(&self) -> Option<u64> {
        self.available_bytes
    }

    pub fn total_mib(&self) -> Option<u64> {
        self.total_bytes.map(|b| b / MIB)
    }

    pub fn available_mib(&self) -> Option<u64> {
        self.available_bytes.map(|b| b / MIB)
    }

    /// True when physical RAM is known and at or below the 12 GB baseline.
    pub fn low_memory_by_default(&self) -> bool {
        matches!(self.total_bytes, Some(bytes) if bytes > 0 && bytes <= LOW_MEMORY_RAM_THRESHOLD_BYTES)
    }

    /// Effective low-memory profile selection (`--low-memory` or automatic on
    /// <= 12 GB systems). Zero/unknown RAM never auto-enables the profile.
    pub fn effective_low_memory(&self, requested: bool) -> bool {
        effective_low_memory(self, requested)
    }
}

/// Effective low-memory profile selection.
pub fn effective_low_memory(memory: &HostMemory, requested: bool) -> bool {
    requested || memory.low_memory_by_default()
}

/// Automatic host expert cache budget in MiB.
///
/// * normal: `min(cap_mib, physical RAM / 8)` (1 MiB floor, one-slot floor);
/// * low-memory: additionally capped at [`LOW_MEMORY_HOST_CACHE_CAP_MIB`];
/// * unknown/zero RAM: [`FALLBACK_HOST_CACHE_MIB`] (or the low-memory
///   fallback), still respecting the one-slot floor and `cap_mib`.
pub fn default_host_expert_cache_mib_for(
    memory: &HostMemory,
    cap_mib: u64,
    low_memory: bool,
    min_slot_mib: u64,
) -> u64 {
    let low = effective_low_memory(memory, low_memory);
    let one_slot = min_slot_mib.max(1);
    let cap = if low {
        cap_mib.min(LOW_MEMORY_HOST_CACHE_CAP_MIB)
    } else {
        cap_mib
    }
    .max(one_slot);
    match memory.total_bytes {
        Some(bytes) if bytes > 0 => {
            let from_ram = (bytes / HOST_CACHE_RAM_DIVISOR) / MIB;
            from_ram.clamp(one_slot.min(cap), cap)
        }
        _ => {
            let fallback = if low {
                LOW_MEMORY_FALLBACK_HOST_CACHE_MIB
            } else {
                FALLBACK_HOST_CACHE_MIB
            };
            fallback.max(one_slot).min(cap)
        }
    }
}

/// Cached-memory convenience wrapper for [`default_host_expert_cache_mib_for`].
pub fn default_host_expert_cache_mib(cap_mib: u64, low_memory: bool) -> u64 {
    default_host_expert_cache_mib_for(&HostMemory::cached(), cap_mib, low_memory, 1)
}

/// Conversion/materialization budget in bytes.
///
/// * normal: `min(2 GiB, physical RAM / 4)`;
/// * low-memory: `min(1 GiB, physical RAM / 8)`;
/// * unknown/zero RAM: 1 GiB (512 MiB in low-memory mode).
pub fn default_materialize_bytes_for(memory: &HostMemory, low_memory: bool) -> u64 {
    let low = effective_low_memory(memory, low_memory);
    match memory.total_bytes {
        Some(bytes) if bytes > 0 => if low {
            (bytes / 8).min(LOW_MEMORY_MATERIALIZE_CAP_BYTES)
        } else {
            (bytes / 4).min(DEFAULT_MATERIALIZE_CAP_BYTES)
        }
        .max(MIB),
        _ => {
            if low {
                LOW_MEMORY_FALLBACK_MATERIALIZE_BYTES
            } else {
                FALLBACK_MATERIALIZE_BYTES
            }
        }
    }
}

/// Cached-memory convenience wrapper for [`default_materialize_bytes_for`].
pub fn default_materialize_bytes(low_memory: bool) -> u64 {
    default_materialize_bytes_for(&HostMemory::cached(), low_memory)
}

/// DeepSeek-V4.1 Engram hot-row cache default in MiB: `min(2048, RAM/16)`
/// (low-memory caps it at 256 MiB and scales by RAM/32).
pub fn default_engram_cache_mib_for(memory: &HostMemory, low_memory: bool) -> u64 {
    let low = effective_low_memory(memory, low_memory);
    match memory.total_bytes {
        Some(bytes) if bytes > 0 => if low {
            (bytes / 32).min(LOW_MEMORY_ENGRAM_CACHE_CAP_MIB * MIB) / MIB
        } else {
            (bytes / 16).min(ENGRAM_CACHE_CAP_MIB * MIB) / MIB
        }
        .max(1),
        _ => {
            if low {
                LOW_MEMORY_FALLBACK_ENGRAM_CACHE_MIB
            } else {
                FALLBACK_ENGRAM_CACHE_MIB
            }
        }
    }
}

/// Effective default VRAM budget: the legacy per-backend default outside
/// low-memory mode, capped at [`LOW_MEMORY_VRAM_BUDGET_CAP_MIB`] in low-memory
/// mode. Explicit `--vram-budget-mib` values bypass this helper.
pub fn default_vram_budget_mib_for(base_mib: u64, low_memory: bool) -> u64 {
    if low_memory {
        base_mib.min(LOW_MEMORY_VRAM_BUDGET_CAP_MIB)
    } else {
        base_mib
    }
}

/// Safe anonymous host-state budget for model slot state (KV/recurrent state).
/// Rejects oversized state before eagerly allocating multi-GiB buffers.
pub fn safe_host_state_budget_bytes(memory: &HostMemory, low_memory: bool) -> Option<u64> {
    let low = effective_low_memory(memory, low_memory);
    let by_total =
        memory
            .total_bytes
            .filter(|&b| b > 0)
            .map(|total| if low { total / 4 } else { total / 3 });
    let by_available = memory.available_bytes.filter(|&b| b > 0).map(|avail| {
        // Leave headroom for the OS/desktop/other processes.
        avail.saturating_mul(3) / 4
    });
    match (by_total, by_available) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Validate an estimated host-state allocation against physical RAM. Returns
/// an actionable error message when the state clearly cannot fit; `Ok(())`
/// when RAM is unknown.
pub fn check_host_state_budget(
    memory: &HostMemory,
    low_memory: bool,
    needed_bytes: u64,
    what: &str,
) -> Result<(), String> {
    let Some(limit) = safe_host_state_budget_bytes(memory, low_memory) else {
        return Ok(());
    };
    if needed_bytes <= limit {
        return Ok(());
    }
    let total = memory
        .total_bytes
        .map(|b| format!("{} MiB", b / MIB))
        .unwrap_or_else(|| "unknown".to_string());
    let low_hint = if effective_low_memory(memory, low_memory) {
        "low-memory profile"
    } else {
        "default profile"
    };
    Err(format!(
        "{what} needs {} MiB of anonymous host state, above the safe {low_hint} budget of {} MiB (physical RAM {total}); lower --ctx-size / --max-concurrency, use --kv-type int8 where supported, or use a smaller model/quantization",
        needed_bytes.div_ceil(MIB),
        limit / MIB
    ))
}

/// Warning for an explicit host-budget override that is large relative to
/// physical RAM (never an error: explicit overrides remain allowed).
pub fn explicit_budget_warning(
    memory: &HostMemory,
    low_memory: bool,
    budget_bytes: u64,
    name: &str,
) -> Option<String> {
    let total = memory.total_bytes.filter(|&b| b > 0)?;
    let low = effective_low_memory(memory, low_memory);
    let half = total / 2;
    let over_default = low && budget_bytes > LOW_MEMORY_HOST_CACHE_CAP_MIB * MIB;
    if budget_bytes > half || over_default {
        let pct = if total > 0 {
            (budget_bytes as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        Some(format!(
            "explicit {name} {} MiB overrides the RAM-aware host budget ({:.0}% of physical RAM {} MiB, low-memory profile {}); this may cause OOM or swap on a busy system",
            budget_bytes.div_ceil(MIB),
            pct,
            total / MIB,
            if low { "on" } else { "off" }
        ))
    } else {
        None
    }
}

#[cfg(windows)]
fn query_host_memory() -> HostMemory {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a properly initialized, correctly sized
    // MEMORYSTATUSEX buffer owned for the duration of the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        HostMemory {
            total_bytes: (status.ull_total_phys > 0).then_some(status.ull_total_phys),
            available_bytes: (status.ull_avail_phys > 0).then_some(status.ull_avail_phys),
        }
    } else {
        HostMemory::default()
    }
}

#[cfg(target_os = "linux")]
fn query_host_memory() -> HostMemory {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return HostMemory::default();
    };
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        let parse = |prefix: &str| -> Option<u64> {
            let rest = line.strip_prefix(prefix)?;
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            kb.checked_mul(1024)
        };
        if let Some(v) = parse("MemTotal:") {
            total = (v > 0).then_some(v);
        }
        if let Some(v) = parse("MemAvailable:") {
            available = (v > 0).then_some(v);
        }
    }
    HostMemory {
        total_bytes: total,
        available_bytes: available,
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn query_host_memory() -> HostMemory {
    HostMemory::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB8: u64 = 8 * GIB;
    const GIB12: u64 = 12 * GIB;
    const GIB96: u64 = 96 * GIB;

    #[test]
    fn host_memory_detection_and_low_memory_threshold() {
        assert!(HostMemory::from_total_bytes(Some(GIB12)).low_memory_by_default());
        assert!(HostMemory::from_total_bytes(Some(11 * GIB)).low_memory_by_default());
        assert!(!HostMemory::from_total_bytes(Some(16 * GIB)).low_memory_by_default());
        assert!(!HostMemory::from_total_bytes(None).low_memory_by_default());
        assert!(!HostMemory::from_total_bytes(Some(0)).low_memory_by_default());
        let m = HostMemory::from_bytes(Some(16 * GIB), Some(4 * GIB));
        assert_eq!(m.total_bytes(), Some(16 * GIB));
        assert_eq!(m.available_bytes(), Some(4 * GIB));
        assert_eq!(m.total_mib(), Some(16 * 1024));
        assert_eq!(m.available_mib(), Some(4 * 1024));
    }

    #[test]
    fn host_expert_cache_defaults_scale_with_ram_and_low_memory() {
        let m12 = HostMemory::from_total_bytes(Some(GIB12));
        let m8 = HostMemory::from_total_bytes(Some(GIB8));
        let m96 = HostMemory::from_total_bytes(Some(GIB96));
        let unknown = HostMemory::from_total_bytes(None);
        let zero = HostMemory::from_total_bytes(Some(0));
        // Automatic low-memory on 12 GB / 8 GB caps defaults at 1024 MiB;
        // larger systems scale as min(cap, RAM/8) (96 GB -> 12288 MiB).
        assert_eq!(
            default_host_expert_cache_mib_for(&m12, 32_768, false, 1),
            1024
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&m8, 32_768, false, 1),
            1024
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&m96, 32_768, false, 1),
            12_288
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&unknown, 32_768, false, 1),
            1024
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&zero, 32_768, false, 1),
            1024
        );
        // 16 GB (above the automatic threshold): RAM/8 = 2048 MiB.
        let m16 = HostMemory::from_total_bytes(Some(16 * GIB));
        assert_eq!(
            default_host_expert_cache_mib_for(&m16, 32_768, false, 1),
            2048
        );
        // Explicit low-memory profile caps at 1 GiB even on 96 GB.
        assert_eq!(
            default_host_expert_cache_mib_for(&m96, 32_768, true, 1),
            1024
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&unknown, 32_768, true, 1),
            LOW_MEMORY_FALLBACK_HOST_CACHE_MIB
        );
        // One-slot floor overrides the cap and fallback.
        assert_eq!(
            default_host_expert_cache_mib_for(&m12, 32_768, true, 2048),
            2048
        );
        assert_eq!(
            default_host_expert_cache_mib_for(&unknown, 32_768, true, 4096),
            4096
        );
        // DeepSeek cap is preserved.
        assert_eq!(
            default_host_expert_cache_mib_for(&m96, 57_344, false, 1),
            12_288
        );
        // Cached wrapper agrees with the pure helper.
        assert_eq!(
            default_host_expert_cache_mib(32_768, false),
            default_host_expert_cache_mib_for(&HostMemory::cached(), 32_768, false, 1)
        );
    }

    #[test]
    fn materialization_defaults_are_ram_aware() {
        let m12 = HostMemory::from_total_bytes(Some(GIB12));
        let m8 = HostMemory::from_total_bytes(Some(GIB8));
        let m96 = HostMemory::from_total_bytes(Some(GIB96));
        let unknown = HostMemory::from_total_bytes(None);
        let zero = HostMemory::from_total_bytes(Some(0));
        // 12 GB / 8 GB auto-select the low-memory cap (1 GiB).
        assert_eq!(default_materialize_bytes_for(&m12, false), GIB);
        assert_eq!(default_materialize_bytes_for(&m8, false), GIB);
        let m16 = HostMemory::from_total_bytes(Some(16 * GIB));
        assert_eq!(default_materialize_bytes_for(&m16, false), 2 * GIB);
        assert_eq!(
            default_materialize_bytes_for(&m96, false),
            DEFAULT_MATERIALIZE_CAP_BYTES
        );
        assert_eq!(
            default_materialize_bytes_for(&unknown, false),
            FALLBACK_MATERIALIZE_BYTES
        );
        assert_eq!(
            default_materialize_bytes_for(&zero, false),
            FALLBACK_MATERIALIZE_BYTES
        );
        // Low-memory: min(1 GiB, RAM/8).
        assert_eq!(default_materialize_bytes_for(&m12, true), GIB);
        assert_eq!(default_materialize_bytes_for(&m8, true), GIB);
        assert_eq!(
            default_materialize_bytes_for(&m96, true),
            LOW_MEMORY_MATERIALIZE_CAP_BYTES
        );
        assert_eq!(
            default_materialize_bytes_for(&unknown, true),
            LOW_MEMORY_FALLBACK_MATERIALIZE_BYTES
        );
        // Small 4 GB machine scales below the cap.
        let m4 = HostMemory::from_total_bytes(Some(4 * GIB));
        assert_eq!(default_materialize_bytes_for(&m4, false), 512 * MIB);
        assert_eq!(default_materialize_bytes_for(&m4, true), 512 * MIB);
    }

    #[test]
    fn engram_vram_and_state_budget_helpers() {
        let m12 = HostMemory::from_bytes(Some(GIB12), Some(8 * GIB));
        let m96 = HostMemory::from_total_bytes(Some(GIB96));
        let unknown = HostMemory::from_total_bytes(None);
        // 12 GB auto low-memory caps Engram at 256 MiB; 96 GB normal at 2048.
        assert_eq!(default_engram_cache_mib_for(&m12, false), 256);
        assert_eq!(default_engram_cache_mib_for(&m12, true), 256);
        assert_eq!(default_engram_cache_mib_for(&m96, false), 2048);
        assert_eq!(default_engram_cache_mib_for(&m96, true), 256);
        assert_eq!(default_engram_cache_mib_for(&unknown, false), 512);
        assert_eq!(
            default_engram_cache_mib_for(&unknown, true),
            LOW_MEMORY_FALLBACK_ENGRAM_CACHE_MIB
        );
        assert_eq!(default_vram_budget_mib_for(12_288, false), 12_288);
        assert_eq!(default_vram_budget_mib_for(14_336, false), 14_336);
        assert_eq!(default_vram_budget_mib_for(14_336, true), 8192);
        // 12 GB auto low-memory safe state budget is 3 GiB (96 GB normal: 32 GiB).
        assert_eq!(safe_host_state_budget_bytes(&m12, false), Some(3 * GIB));
        assert_eq!(safe_host_state_budget_bytes(&m12, true), Some(3 * GIB));
        assert_eq!(safe_host_state_budget_bytes(&m96, false), Some(32 * GIB));
        let m16 = HostMemory::from_total_bytes(Some(16 * GIB));
        assert_eq!(
            safe_host_state_budget_bytes(&m16, false),
            Some(16 * GIB / 3)
        );
        assert_eq!(safe_host_state_budget_bytes(&unknown, false), None);
        assert!(check_host_state_budget(&m12, true, 3 * GIB, "state").is_ok());
        let err = check_host_state_budget(&m12, true, 4 * GIB, "state").unwrap_err();
        assert!(err.contains("state"), "{err}");
        assert!(err.contains("--max-concurrency"), "{err}");
        // Available RAM also bounds the safe budget.
        let tight = HostMemory::from_bytes(Some(GIB12), Some(1 * GIB));
        assert_eq!(safe_host_state_budget_bytes(&tight, true), Some(768 * MIB));
        assert!(check_host_state_budget(&tight, true, GIB, "state").is_err());
    }

    #[test]
    fn explicit_overrides_emit_warnings_only_when_large() {
        let m12 = HostMemory::from_total_bytes(Some(GIB12));
        assert!(explicit_budget_warning(&m12, false, 1024 * MIB, "host cache").is_none());
        let warn = explicit_budget_warning(&m12, false, 8 * GIB, "host cache").unwrap();
        assert!(warn.contains("host cache"), "{warn}");
        assert!(warn.contains("OOM"), "{warn}");
        let low_warn = explicit_budget_warning(&m12, true, 2 * GIB, "host cache").unwrap();
        assert!(low_warn.contains("low-memory profile on"), "{low_warn}");
        let unknown = HostMemory::from_total_bytes(None);
        assert!(explicit_budget_warning(&unknown, false, 64 * GIB, "host cache").is_none());
    }
}
