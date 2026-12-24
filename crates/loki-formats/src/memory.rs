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
/// Normal materialization cap: `min(16 GiB, physical RAM / 4)` (restores the
/// historical 16 GiB default on 64 GiB+ hosts while scaling down on smaller
/// machines).
pub const DEFAULT_MATERIALIZE_CAP_BYTES: u64 = 16 * GIB;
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

    /// Process-cached host RAM snapshot. Total RAM is queried once via
    /// [`OnceLock`]; available RAM is re-sampled on each call so transient
    /// memory pressure does not become a permanent limit.
    pub fn cached() -> Self {
        static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
        let fresh = query_host_memory();
        let total_bytes = *TOTAL.get_or_init(|| fresh.total_bytes);
        HostMemory {
            total_bytes,
            available_bytes: fresh.available_bytes.filter(|&b| b > 0),
        }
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

/// Conversion/materialization budget in bytes (single API shared by direct
/// loaders, `loki inspect` and `loki convert`).
///
/// * normal: `min(16 GiB, physical RAM / 4)` (96 GiB -> 16 GiB, 32 GiB -> 8 GiB);
/// * low-memory: `min(1 GiB, physical RAM / 8)`;
/// * unknown/zero RAM: 1 GiB (512 MiB in low-memory mode).
pub fn materialize_budget(memory: &HostMemory, low_memory: bool) -> u64 {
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

/// Compatibility alias for [`materialize_budget`].
pub fn default_materialize_bytes_for(memory: &HostMemory, low_memory: bool) -> u64 {
    materialize_budget(memory, low_memory)
}

/// Cached-memory convenience wrapper for [`materialize_budget`].
pub fn default_materialize_bytes(low_memory: bool) -> u64 {
    materialize_budget(&HostMemory::cached(), low_memory)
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
/// mode (including automatic low-memory detection on <= 12 GiB hosts). Explicit
/// `--vram-budget-mib` values bypass this helper.
pub fn default_vram_budget_mib_for(memory: &HostMemory, base_mib: u64, low_memory: bool) -> u64 {
    if effective_low_memory(memory, low_memory) {
        base_mib.min(LOW_MEMORY_VRAM_BUDGET_CAP_MIB)
    } else {
        base_mib
    }
}

/// Cached-memory convenience wrapper for [`default_vram_budget_mib_for`].
pub fn default_vram_budget_mib(base_mib: u64, low_memory: bool) -> u64 {
    default_vram_budget_mib_for(&HostMemory::cached(), base_mib, low_memory)
}

/// Safe anonymous host-state budget for model slot state (KV/recurrent state).
/// Uses total physical RAM only (deterministic; available RAM is advisory via
/// [`available_memory_warning`], never a sticky hard reject).
pub fn safe_host_state_budget_bytes(memory: &HostMemory, low_memory: bool) -> Option<u64> {
    let low = effective_low_memory(memory, low_memory);
    memory
        .total_bytes
        .filter(|&b| b > 0)
        .map(|total| if low { total / 4 } else { total / 3 }.max(1))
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
        "{what} needs {} MiB of host-resident state, above the safe {low_hint} budget of {} MiB (physical RAM {total}); lower --ctx-size / --max-concurrency, use --kv-type int8 where supported, or use a smaller model/quantization",
        needed_bytes.div_ceil(MIB),
        limit / MIB
    ))
}

/// Soft advisory when currently available RAM is low relative to the planned
/// host state (does not reject: availability can fluctuate).
pub fn available_memory_warning(
    memory: &HostMemory,
    needed_bytes: u64,
    what: &str,
) -> Option<String> {
    let avail = memory.available_bytes.filter(|&b| b > 0)?;
    let safe_avail = avail.saturating_mul(3) / 4;
    if needed_bytes <= safe_avail {
        return None;
    }
    Some(format!(
        "{what} plans {} MiB of host-resident memory while only {} MiB is currently available (3/4 headroom {} MiB); close other applications or lower --ctx-size / --max-concurrency if the system starts swapping",
        needed_bytes.div_ceil(MIB),
        avail / MIB,
        safe_avail / MIB
    ))
}

/// Warning for an explicit host-budget override. `low_cap_bytes` is the
/// low-memory profile cap for this budget kind (if applicable). The OOM/swap
/// wording is used only when the override exceeds half of physical RAM; a
/// low-memory-cap-only override emits a neutral profile note (also when RAM
/// is unknown). Never an error: explicit overrides remain allowed.
pub fn explicit_budget_warning(
    memory: &HostMemory,
    low_memory: bool,
    budget_bytes: u64,
    name: &str,
    low_cap_bytes: Option<u64>,
) -> Option<String> {
    let low = effective_low_memory(memory, low_memory);
    let total = memory.total_bytes.filter(|&b| b > 0);
    let over_half = total.is_some_and(|t| budget_bytes > t / 2);
    let over_low_cap = low && low_cap_bytes.is_some_and(|cap| budget_bytes > cap);
    if !over_half && !over_low_cap {
        return None;
    }
    if over_half {
        let t = total.unwrap_or(0);
        let pct = if t > 0 {
            (budget_bytes as f64 / t as f64) * 100.0
        } else {
            0.0
        };
        return Some(format!(
            "explicit {name} {} MiB exceeds half of physical RAM ({} MiB, {:.0}%, low-memory profile {}); this may cause OOM or swap on a busy system",
            budget_bytes.div_ceil(MIB),
            t / MIB,
            pct,
            if low { "on" } else { "off" }
        ));
    }
    let cap = low_cap_bytes.unwrap_or(0);
    let ram = match total {
        Some(t) => format!("{} MiB physical RAM", t / MIB),
        None => "physical RAM unknown".to_string(),
    };
    Some(format!(
        "explicit {name} {} MiB exceeds the low-memory profile cap of {} MiB ({ram}); explicit overrides remain allowed",
        budget_bytes.div_ceil(MIB),
        cap / MIB
    ))
}

/// Checked byte length for host staging buffers: returns `None` on usize
/// overflow and for sizes no allocator can serve (above `isize::MAX`).
pub fn checked_allocation_bytes(count: usize, unit_bytes: u64) -> Option<usize> {
    usize::try_from(unit_bytes)
        .ok()?
        .checked_mul(count)
        .filter(|&bytes| bytes <= isize::MAX as usize)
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
fn cgroup_memory_limits() -> Option<(u64, Option<u64>)> {
    // cgroup v2: parse our cgroup path from /proc/self/cgroup then read
    // memory.max / memory.current. Fall back to the v1 memory controller.
    let mut limit = None;
    let mut usage = None;
    if let Ok(proc_cgroup) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in proc_cgroup.lines() {
            if let Some(path) = line.strip_prefix("0::") {
                let path = path.trim().trim_start_matches('/');
                let base = if path.is_empty() {
                    "/sys/fs/cgroup".to_string()
                } else {
                    format!("/sys/fs/cgroup/{path}")
                };
                if let Ok(text) = std::fs::read_to_string(format!("{base}/memory.max")) {
                    let value = text.trim();
                    if value != "max" {
                        limit = value.parse::<u64>().ok().filter(|&v| v > 0);
                    }
                }
                if let Ok(text) = std::fs::read_to_string(format!("{base}/memory.current")) {
                    usage = text.trim().parse::<u64>().ok();
                }
            }
        }
    }
    if limit.is_none() {
        if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
            // v1 reports a huge sentinel (~2^63) when unlimited.
            limit = text
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|&v| v > 0 && v < (1u64 << 60));
        }
        if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes") {
            usage = text.trim().parse::<u64>().ok();
        }
    }
    limit.map(|l| (l, usage))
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
    // Honor container cgroup memory limits when they are tighter than the
    // host's physical memory.
    if let Some((cgroup_limit, cgroup_usage)) = cgroup_memory_limits() {
        if let Some(t) = total.as_mut() {
            *t = (*t).min(cgroup_limit);
        } else {
            total = Some(cgroup_limit);
        }
        let cgroup_avail = match cgroup_usage {
            Some(used) => cgroup_limit.saturating_sub(used),
            None => cgroup_limit,
        };
        available = Some(match available {
            Some(a) => a.min(cgroup_avail),
            None => cgroup_avail,
        });
    }
    HostMemory {
        total_bytes: total,
        available_bytes: available.filter(|&b| b > 0),
    }
}

/// What the system can hand out is all but the memory of programs, of the kernel and of
/// the compressor: pages of files go when they are needed, like on Linux.
#[cfg(target_os = "macos")]
fn query_host_memory() -> HostMemory {
    use std::ffi::{c_char, c_int, c_void, CStr};

    /// `vm_statistics64` of the system headers.
    #[repr(C, align(8))]
    #[derive(Default)]
    struct VmStatistics {
        free: u32,
        active: u32,
        inactive: u32,
        wired: u32,
        events: [u64; 9],
        purgeable: u32,
        speculative: u32,
        compressor_events: [u64; 4],
        compressor: u32,
        throttled: u32,
        external: u32,
        internal: u32,
        uncompressed_in_compressor: u64,
    }
    const HOST_VM_INFO64: c_int = 4;
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, flavor: c_int, info: *mut i32, count: *mut u32) -> c_int;
    }
    let number = |name: &CStr| {
        let (mut value, mut len) = (0u64, size_of::<u64>());
        // SAFETY: the system writes at most `len` bytes to `value`. Shorter integers fill
        // the lower bytes, as all of these computers are little-endian.
        let failed = unsafe {
            sysctlbyname(
                name.as_ptr(),
                std::ptr::from_mut(&mut value).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (failed == 0 && value > 0).then_some(value)
    };
    let Some(total) = number(c"hw.memsize") else {
        return HostMemory::default();
    };
    let mut pages = VmStatistics::default();
    let mut count = (size_of::<VmStatistics>() / size_of::<i32>()) as u32;
    // SAFETY: the system writes at most `count` integers to `pages`.
    let failed = unsafe {
        let host = mach_host_self();
        let to = std::ptr::from_mut(&mut pages).cast();
        host_statistics64(host, HOST_VM_INFO64, to, &mut count)
    };
    let available = number(c"hw.pagesize").filter(|_| failed == 0).map(|page| {
        let programs = u64::from(pages.internal.saturating_sub(pages.purgeable));
        let used = programs + u64::from(pages.wired) + u64::from(pages.compressor);
        total.saturating_sub(used * page)
    });
    HostMemory {
        total_bytes: Some(total),
        available_bytes: available.filter(|&bytes| bytes > 0),
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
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
        // 16 GB normal: min(16 GiB, RAM/4) = 4 GiB.
        let m16 = HostMemory::from_total_bytes(Some(16 * GIB));
        assert_eq!(materialize_budget(&m16, false), 4 * GIB);
        // 96 GB normal restores the historical 16 GiB materialize budget.
        assert_eq!(materialize_budget(&m96, false), 16 * GIB);
        assert_eq!(
            materialize_budget(&m96, false),
            DEFAULT_MATERIALIZE_CAP_BYTES
        );
        // 32 GB scales to RAM/4 = 8 GiB.
        let m32 = HostMemory::from_total_bytes(Some(32 * GIB));
        assert_eq!(materialize_budget(&m32, false), 8 * GIB);
        assert_eq!(
            materialize_budget(&unknown, false),
            FALLBACK_MATERIALIZE_BYTES
        );
        assert_eq!(materialize_budget(&zero, false), FALLBACK_MATERIALIZE_BYTES);
        // Low-memory: min(1 GiB, RAM/8).
        assert_eq!(materialize_budget(&m12, true), GIB);
        assert_eq!(materialize_budget(&m8, true), GIB);
        assert_eq!(
            materialize_budget(&m96, true),
            LOW_MEMORY_MATERIALIZE_CAP_BYTES
        );
        assert_eq!(
            materialize_budget(&unknown, true),
            LOW_MEMORY_FALLBACK_MATERIALIZE_BYTES
        );
        // Small 4 GB machine scales below the cap.
        let m4 = HostMemory::from_total_bytes(Some(4 * GIB));
        assert_eq!(materialize_budget(&m4, false), 512 * MIB);
        assert_eq!(materialize_budget(&m4, true), 512 * MIB);
        assert_eq!(default_materialize_bytes_for(&m12, false), GIB);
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
        let m16 = HostMemory::from_total_bytes(Some(16 * GIB));
        assert_eq!(default_vram_budget_mib_for(&m96, 12_288, false), 12_288);
        assert_eq!(default_vram_budget_mib_for(&m96, 14_336, false), 14_336);
        assert_eq!(default_vram_budget_mib_for(&m16, 14_336, false), 14_336);
        // Automatic low-memory on 12 GB caps VRAM defaults even when the
        // explicit flag is false; explicit low-memory caps 96 GB too.
        assert_eq!(default_vram_budget_mib_for(&m12, 12_288, false), 8192);
        assert_eq!(default_vram_budget_mib_for(&m96, 14_336, true), 8192);
        assert_eq!(default_vram_budget_mib_for(&unknown, 14_336, false), 14_336);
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
        // Available RAM is advisory only: a transient 1 GiB sample does not
        // become a sticky hard reject; it emits a warning instead.
        let tight = HostMemory::from_bytes(Some(GIB12), Some(1 * GIB));
        assert_eq!(safe_host_state_budget_bytes(&tight, true), Some(3 * GIB));
        assert!(check_host_state_budget(&tight, true, GIB, "state").is_ok());
        let warn = available_memory_warning(&tight, GIB, "state").unwrap();
        assert!(warn.contains("available"), "{warn}");
        assert!(available_memory_warning(&m12, GIB, "state").is_none());
        // Zero/unknown available never creates a Some(0) budget.
        assert_eq!(safe_host_state_budget_bytes(&unknown, false), None);
        let zero_avail = HostMemory::from_bytes(Some(0), Some(0));
        assert_eq!(safe_host_state_budget_bytes(&zero_avail, false), None);
        assert!(available_memory_warning(&zero_avail, GIB, "state").is_none());
    }

    #[test]
    fn explicit_overrides_emit_warnings_only_when_large() {
        let m12 = HostMemory::from_total_bytes(Some(GIB12));
        let m96 = HostMemory::from_total_bytes(Some(GIB96));
        let cap = Some(LOW_MEMORY_HOST_CACHE_CAP_MIB * MIB);
        assert!(explicit_budget_warning(&m12, false, 512 * MIB, "host cache", cap).is_none());
        let warn = explicit_budget_warning(&m12, false, 8 * GIB, "host cache", cap).unwrap();
        assert!(warn.contains("host cache"), "{warn}");
        assert!(warn.contains("OOM"), "{warn}");
        // Low-memory cap-only override: neutral wording, never "OOM", and
        // still warns when RAM is unknown.
        let low_96 = explicit_budget_warning(&m96, true, 2 * GIB, "host cache", cap).unwrap();
        assert!(!low_96.contains("OOM"), "{low_96}");
        assert!(low_96.contains("low-memory profile cap"), "{low_96}");
        let unknown = HostMemory::from_total_bytes(None);
        let low_unknown =
            explicit_budget_warning(&unknown, true, 2 * GIB, "host cache", cap).unwrap();
        assert!(
            low_unknown.contains("physical RAM unknown"),
            "{low_unknown}"
        );
        assert!(explicit_budget_warning(&unknown, false, 64 * GIB, "host cache", cap).is_none());
        // Per-budget low caps: Engram 512 MiB warns over the 256 MiB cap.
        let engram_cap = Some(LOW_MEMORY_ENGRAM_CACHE_CAP_MIB * MIB);
        assert!(
            explicit_budget_warning(&m12, true, 256 * MIB, "Engram cache", engram_cap).is_none()
        );
        assert!(
            explicit_budget_warning(&m12, true, 512 * MIB, "Engram cache", engram_cap).is_some()
        );
        // Materialization cap 1 GiB in low-memory; 8 GiB on 12 GB warns.
        let mat_cap = Some(LOW_MEMORY_MATERIALIZE_CAP_BYTES);
        let mat = explicit_budget_warning(&m12, false, 8 * GIB, "materialization budget", mat_cap)
            .unwrap();
        assert!(mat.contains("materialization budget"), "{mat}");
    }

    #[test]
    fn checked_allocation_bytes_rejects_overflow() {
        assert_eq!(checked_allocation_bytes(4, 1024), Some(4096));
        assert_eq!(checked_allocation_bytes(usize::MAX, 2), None);
        assert_eq!(checked_allocation_bytes(1, u64::MAX), None);
    }
}
