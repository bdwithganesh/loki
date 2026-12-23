//! RAM-aware host-tier defaults, validation, and process-wide budget
//! coordination.
//!
//! The standard offload stack caps every host-RAM cache/tier budget against
//! the physical memory actually available, so a 12 GB machine gets a bounded
//! default (at most 1.5 GiB for the normal profile and 768 MiB for
//! `--low-memory`) instead of a workstation-sized fixed default. Explicit
//! budgets are rejected when they exceed a safe fraction of physical RAM, and
//! [`GlobalHostBudget`] coordinates host-tier claims across all loaded engines
//! in the process so multiple models cannot over-commit host RAM.
//!
//! All decision functions take an explicit [`HostBudgetProfile`] (total RAM
//! bytes + profile flag), so they are pure and unit-testable without touching
//! the machine's real memory.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use thiserror::Error;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;

/// Automatic host-cache budget divisor (`physical_RAM / 8`).
pub const AUTO_HOST_CACHE_DIVISOR: u64 = 8;
/// Low-memory automatic host-cache divisor (`physical_RAM / 16`).
pub const LOW_MEMORY_HOST_CACHE_DIVISOR: u64 = 16;
/// Hard cap for the automatic host-cache default (bytes).
pub const MAX_AUTO_HOST_CACHE_MIB: u64 = 16 * 1024;
/// Hard cap for the automatic low-memory host-cache default (bytes).
pub const MAX_LOW_MEMORY_HOST_CACHE_MIB: u64 = 2 * 1024;
/// Minimum automatic/default host-cache budget so tiny-RAM detection still
/// yields a usable (if small) tier.
pub const MIN_AUTO_HOST_CACHE_MIB: u64 = 32;
/// Fallback total physical RAM used when the OS query is unavailable.
pub const FALLBACK_TOTAL_RAM_MIB: u64 = 8 * 1024;

/// Maximum explicit host-tier budget as a percentage of physical RAM.
pub const MAX_EXPLICIT_HOST_PERCENT: u64 = 50;
/// Maximum explicit host-tier budget under `--low-memory`.
pub const LOW_MEMORY_MAX_EXPLICIT_HOST_PERCENT: u64 = 25;

/// Process-wide host-tier cap as a percentage of physical RAM.
pub const GLOBAL_HOST_CAP_PERCENT: u64 = 50;
/// Process-wide host-tier cap under `--low-memory`.
pub const LOW_MEMORY_GLOBAL_HOST_CAP_PERCENT: u64 = 25;
/// Hard cap for the process-wide host-tier coordinator.
pub const MAX_GLOBAL_HOST_CAP_MIB: u64 = 32 * 1024;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RamBudgetError {
    #[error(
        "{what} budget {requested_mib} MiB exceeds the safe limit {limit_mib} MiB for {total_ram_mib} MiB physical RAM{}; lower the budget or use --low-memory",
        if *.low_memory { " (low-memory profile)" } else { "" }
    )]
    ExceedsSafeLimit {
        what: String,
        requested_mib: u64,
        limit_mib: u64,
        total_ram_mib: u64,
        low_memory: bool,
    },
    #[error("{what} budget {requested_mib} MiB overflows a 64-bit byte count")]
    Overflow { what: String, requested_mib: u64 },
    #[error(
        "global host-RAM budget exhausted: {what} requested {requested_mib} MiB but only {remaining_mib} MiB of the {cap_mib} MiB process cap remains across loaded engines; unload another model or lower the host budget"
    )]
    GlobalExhausted {
        what: String,
        requested_mib: u64,
        remaining_mib: u64,
        cap_mib: u64,
    },
}

/// Physical-RAM facts + profile flag used by every budget decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostBudgetProfile {
    /// Total physical RAM in bytes (`None` uses [`FALLBACK_TOTAL_RAM_MIB`]).
    pub total_ram_bytes: Option<u64>,
    /// `--low-memory`: tighten automatic defaults and explicit-budget caps.
    pub low_memory: bool,
}

impl HostBudgetProfile {
    /// Detect physical RAM from the OS and build a profile.
    pub fn detect(low_memory: bool) -> Self {
        Self {
            total_ram_bytes: detect_physical_ram_bytes(),
            low_memory,
        }
    }

    /// Build a profile with an explicit total RAM size (for tests/callers that
    /// already queried memory).
    pub fn with_total_ram_bytes(total_ram_bytes: Option<u64>, low_memory: bool) -> Self {
        Self {
            total_ram_bytes,
            low_memory,
        }
    }

    pub fn effective_total_ram_bytes(&self) -> u64 {
        self.total_ram_bytes
            .filter(|&b| b > 0)
            .unwrap_or(FALLBACK_TOTAL_RAM_MIB * MIB)
    }

    pub fn total_ram_mib(&self) -> u64 {
        self.effective_total_ram_bytes() / MIB
    }
}

/// Query total physical RAM in bytes (Windows `GlobalMemoryStatusEx`, Linux
/// `/proc/meminfo`, macOS `hw.memsize`); `None` when unavailable.
pub fn detect_physical_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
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
        unsafe extern "system" {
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
        // SAFETY: `status` is a valid, correctly sized, zero-initialized
        // MEMORYSTATUSEX-like struct and the call only writes into it.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ull_total_phys > 0 {
            Some(status.ull_total_phys)
        } else {
            None
        }
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some("MemTotal:") {
                let kib: u64 = parts.next()?.parse().ok()?;
                return kib.checked_mul(1024).filter(|&v| v > 0);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::os::raw::c_char,
                oldp: *mut std::os::raw::c_void,
                oldlenp: *mut usize,
                newp: *mut std::os::raw::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: name is NUL-terminated and the output pointer/len match.
        let rc = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr().cast(),
                (&mut value as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u64>() && value > 0 {
            Some(value)
        } else {
            None
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Default host expert-cache / RAM-tier budget in MiB for a profile.
///
/// Normal: `clamp(physical_RAM / 8, 32 MiB, 16 GiB)`; low-memory:
/// `clamp(physical_RAM / 16, 32 MiB, 2 GiB)`. On a 12 GB machine these are
/// 1536 MiB (normal) and 768 MiB (low-memory).
pub fn auto_host_cache_mib(profile: HostBudgetProfile) -> u64 {
    let total = profile.effective_total_ram_bytes();
    let divisor = if profile.low_memory {
        LOW_MEMORY_HOST_CACHE_DIVISOR
    } else {
        AUTO_HOST_CACHE_DIVISOR
    };
    let cap = if profile.low_memory {
        MAX_LOW_MEMORY_HOST_CACHE_MIB
    } else {
        MAX_AUTO_HOST_CACHE_MIB
    };
    (total / divisor / MIB).clamp(MIN_AUTO_HOST_CACHE_MIB, cap)
}

/// Maximum explicit host-tier budget in MiB for a profile (50% of physical
/// RAM normally, 25% under `--low-memory`; never below 32 MiB).
pub fn max_explicit_host_cache_mib(profile: HostBudgetProfile) -> u64 {
    let pct = if profile.low_memory {
        LOW_MEMORY_MAX_EXPLICIT_HOST_PERCENT
    } else {
        MAX_EXPLICIT_HOST_PERCENT
    };
    (profile.total_ram_mib().saturating_mul(pct) / 100).max(MIN_AUTO_HOST_CACHE_MIB)
}

/// Process-wide host-tier cap in MiB for a profile (50% of physical RAM
/// normally, 25% under `--low-memory`, capped at [`MAX_GLOBAL_HOST_CAP_MIB`]).
pub fn auto_global_host_cap_mib(profile: HostBudgetProfile) -> u64 {
    let pct = if profile.low_memory {
        LOW_MEMORY_GLOBAL_HOST_CAP_PERCENT
    } else {
        GLOBAL_HOST_CAP_PERCENT
    };
    (profile.total_ram_mib().saturating_mul(pct) / 100)
        .max(MIN_AUTO_HOST_CACHE_MIB)
        .min(MAX_GLOBAL_HOST_CAP_MIB)
}

/// Result of resolving a requested/automatic host-tier budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostBudgetResolution {
    pub budget_bytes: u64,
    pub requested_mib: Option<u64>,
    pub auto_default: bool,
    pub low_memory: bool,
    pub total_ram_bytes: Option<u64>,
    pub max_explicit_mib: u64,
}

impl HostBudgetResolution {
    pub fn budget_mib(&self) -> u64 {
        self.budget_bytes / MIB
    }
}

/// Validate an explicit host budget or apply the RAM-aware default.
///
/// * `Some(0)` disables the tier and is always accepted.
/// * `Some(m)` is checked against [`max_explicit_host_cache_mib`].
/// * `None` uses [`auto_host_cache_mib`] when `use_auto_default` is true,
///   otherwise `0` (tier disabled).
pub fn resolve_host_cache_budget(
    requested_mib: Option<u64>,
    profile: HostBudgetProfile,
    use_auto_default: bool,
    what: &str,
) -> Result<HostBudgetResolution, RamBudgetError> {
    let max_explicit_mib = max_explicit_host_cache_mib(profile);
    let (mib, auto_default) = match requested_mib {
        Some(0) => (0, false),
        Some(mib) => {
            if mib > max_explicit_mib {
                return Err(RamBudgetError::ExceedsSafeLimit {
                    what: what.to_string(),
                    requested_mib: mib,
                    limit_mib: max_explicit_mib,
                    total_ram_mib: profile.total_ram_mib(),
                    low_memory: profile.low_memory,
                });
            }
            (mib, false)
        }
        None if use_auto_default => (auto_host_cache_mib(profile), true),
        None => (0, false),
    };
    let budget_bytes = mib
        .checked_mul(MIB)
        .ok_or_else(|| RamBudgetError::Overflow {
            what: what.to_string(),
            requested_mib: mib,
        })?;
    Ok(HostBudgetResolution {
        budget_bytes,
        requested_mib,
        auto_default,
        low_memory: profile.low_memory,
        total_ram_bytes: profile.total_ram_bytes,
        max_explicit_mib,
    })
}

/// Process-wide (or explicitly constructed) host-RAM claim coordinator.
pub struct GlobalHostBudget {
    cap_bytes: AtomicU64,
    claimed: AtomicU64,
}

impl std::fmt::Debug for GlobalHostBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalHostBudget")
            .field("cap_bytes", &self.cap_bytes())
            .field("claimed_bytes", &self.claimed_bytes())
            .finish()
    }
}

impl GlobalHostBudget {
    pub fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes: AtomicU64::new(cap_bytes),
            claimed: AtomicU64::new(0),
        }
    }

    pub fn cap_bytes(&self) -> u64 {
        self.cap_bytes.load(Ordering::Acquire)
    }

    /// Lower the cap (never raise it); used when a `--low-memory` profile is
    /// requested after the process-wide coordinator was already initialized.
    pub fn tighten_cap(&self, cap_bytes: u64) {
        let mut current = self.cap_bytes.load(Ordering::Acquire);
        while cap_bytes < current {
            match self.cap_bytes.compare_exchange_weak(
                current,
                cap_bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }

    pub fn claimed_bytes(&self) -> u64 {
        self.claimed.load(Ordering::Acquire)
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.cap_bytes().saturating_sub(self.claimed_bytes())
    }

    /// Atomically claim `requested_bytes` from the process budget.
    pub fn claim(
        self: &Arc<Self>,
        requested_bytes: u64,
        what: &str,
    ) -> Result<HostBudgetGuard, RamBudgetError> {
        if requested_bytes == 0 {
            return Ok(HostBudgetGuard {
                coordinator: Arc::clone(self),
                bytes: 0,
            });
        }
        let mut current = self.claimed.load(Ordering::Acquire);
        loop {
            let cap = self.cap_bytes();
            let next = current.saturating_add(requested_bytes);
            if next > cap {
                return Err(RamBudgetError::GlobalExhausted {
                    what: what.to_string(),
                    requested_mib: requested_bytes / MIB,
                    remaining_mib: cap.saturating_sub(current) / MIB,
                    cap_mib: cap / MIB,
                });
            }
            match self.claimed.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(HostBudgetGuard {
                        coordinator: Arc::clone(self),
                        bytes: requested_bytes,
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

/// RAII claim on a [`GlobalHostBudget`]; releases its bytes on drop.
#[derive(Debug)]
pub struct HostBudgetGuard {
    coordinator: Arc<GlobalHostBudget>,
    bytes: u64,
}

impl HostBudgetGuard {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn coordinator(&self) -> &Arc<GlobalHostBudget> {
        &self.coordinator
    }
}

impl Drop for HostBudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.coordinator
                .claimed
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

static GLOBAL_HOST_BUDGET: OnceLock<Arc<GlobalHostBudget>> = OnceLock::new();

/// Process-wide host-tier coordinator, sized from detected physical RAM.
pub fn global_host_budget() -> &'static Arc<GlobalHostBudget> {
    GLOBAL_HOST_BUDGET.get_or_init(|| {
        let profile = HostBudgetProfile::detect(false);
        Arc::new(GlobalHostBudget::new(
            auto_global_host_cap_mib(profile).saturating_mul(MIB),
        ))
    })
}

/// Process-wide host-tier coordinator for `profile`; `--low-memory` tightens
/// the shared cap (25% of RAM) without ever raising an already-tightened cap.
pub fn global_host_budget_for(profile: HostBudgetProfile) -> &'static Arc<GlobalHostBudget> {
    let budget = global_host_budget();
    let cap_bytes = auto_global_host_cap_mib(profile).saturating_mul(MIB);
    if profile.low_memory {
        budget.tighten_cap(cap_bytes);
    }
    budget
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_BYTES: u64 = 1024 * 1024 * 1024;

    fn profile(gib: u64, low_memory: bool) -> HostBudgetProfile {
        HostBudgetProfile::with_total_ram_bytes(Some(gib * GIB_BYTES), low_memory)
    }

    #[test]
    fn twelve_gb_defaults_are_bounded_and_low_memory_is_tighter() {
        let normal = profile(12, false);
        let low = profile(12, true);
        assert_eq!(auto_host_cache_mib(normal), 1536);
        assert_eq!(auto_host_cache_mib(low), 768);
        assert!(auto_host_cache_mib(normal) <= 2048);
        assert!(auto_host_cache_mib(low) <= 2048);
        assert_eq!(max_explicit_host_cache_mib(normal), 6144);
        assert_eq!(max_explicit_host_cache_mib(low), 3072);
        assert_eq!(auto_global_host_cap_mib(normal), 6144);
        assert_eq!(auto_global_host_cap_mib(low), 3072);
    }

    #[test]
    fn large_ram_defaults_scale_and_are_capped() {
        let normal = profile(96, false);
        let low = profile(96, true);
        assert_eq!(auto_host_cache_mib(normal), 12 * 1024);
        assert_eq!(auto_host_cache_mib(low), MAX_LOW_MEMORY_HOST_CACHE_MIB);
        assert_eq!(auto_global_host_cap_mib(normal), MAX_GLOBAL_HOST_CAP_MIB);
        assert_eq!(auto_global_host_cap_mib(low), 24 * 1024);
        // Unknown physical RAM falls back to the safe 8 GiB assumption.
        let unknown = HostBudgetProfile::with_total_ram_bytes(None, false);
        assert_eq!(unknown.effective_total_ram_bytes(), 8 * GIB_BYTES);
        assert_eq!(auto_host_cache_mib(unknown), 1024);
        // Tiny RAM still yields a small usable floor (128 MiB / 8 = 16 -> 32).
        assert_eq!(
            auto_host_cache_mib(HostBudgetProfile::with_total_ram_bytes(
                Some(128 * MIB),
                false
            )),
            32
        );
    }

    #[test]
    fn resolve_budget_accepts_zero_disables_auto_and_rejects_oversize() {
        let p = profile(12, false);
        let off = resolve_host_cache_budget(Some(0), p, true, "host expert cache").unwrap();
        assert_eq!(off.budget_bytes, 0);
        assert!(!off.auto_default);

        let auto = resolve_host_cache_budget(None, p, true, "host expert cache").unwrap();
        assert_eq!(auto.budget_bytes, 1536 * MIB);
        assert!(auto.auto_default);

        let disabled = resolve_host_cache_budget(None, p, false, "host expert cache").unwrap();
        assert_eq!(disabled.budget_bytes, 0);
        assert!(!disabled.auto_default);

        let explicit = resolve_host_cache_budget(Some(2048), p, true, "host expert cache").unwrap();
        assert_eq!(explicit.budget_bytes, 2048 * MIB);
        assert!(!explicit.auto_default);

        let err = resolve_host_cache_budget(Some(8192), p, false, "host expert cache").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("safe limit 6144 MiB"), "{msg}");
        assert!(msg.contains("12288 MiB physical RAM"), "{msg}");
        let low = profile(12, true);
        let err =
            resolve_host_cache_budget(Some(4096), low, false, "host expert cache").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("safe limit 3072 MiB"), "{msg}");
        assert!(msg.contains("low-memory profile"), "{msg}");
    }

    #[test]
    fn global_budget_claims_are_atomic_and_released_on_drop() {
        let global = Arc::new(GlobalHostBudget::new(1024 * MIB));
        assert_eq!(global.cap_bytes(), 1024 * MIB);
        let a = global.claim(600 * MIB, "engine A").unwrap();
        assert_eq!(a.bytes(), 600 * MIB);
        assert_eq!(global.claimed_bytes(), 600 * MIB);
        assert_eq!(global.remaining_bytes(), 424 * MIB);
        let err = global.claim(512 * MIB, "engine B").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("global host-RAM budget exhausted"), "{msg}");
        assert!(msg.contains("only 424 MiB"), "{msg}");
        assert!(msg.contains("1024 MiB process cap"), "{msg}");
        // Zero-byte claims succeed and do not consume budget.
        let zero = global.claim(0, "disabled").unwrap();
        assert_eq!(zero.bytes(), 0);
        let b = global.claim(400 * MIB, "engine B").unwrap();
        assert_eq!(global.claimed_bytes(), 1000 * MIB);
        drop(a);
        assert_eq!(global.claimed_bytes(), 400 * MIB);
        let c = global.claim(624 * MIB, "engine C").unwrap();
        assert_eq!(global.claimed_bytes(), 1024 * MIB);
        drop((b, c, zero));
        assert_eq!(global.claimed_bytes(), 0);
        // Tightening never raises the cap and rejects later larger claims.
        global.tighten_cap(256 * MIB);
        assert_eq!(global.cap_bytes(), 256 * MIB);
        global.tighten_cap(1024 * MIB);
        assert_eq!(global.cap_bytes(), 256 * MIB);
        let err = global.claim(300 * MIB, "tightened").unwrap_err();
        assert!(err.to_string().contains("256 MiB process cap"), "{err}");
        let one = global.claim(256 * MIB, "exact").unwrap();
        drop(one);
        assert_eq!(global.claimed_bytes(), 0);
    }

    #[test]
    fn global_budget_concurrent_claims_never_exceed_cap() {
        let global = Arc::new(GlobalHostBudget::new(64 * MIB));
        let mut handles = Vec::new();
        for t in 0..8 {
            let g = Arc::clone(&global);
            handles.push(std::thread::spawn(move || {
                let mut held = Vec::new();
                for i in 0..32 {
                    match g.claim(4 * MIB, "concurrent") {
                        Ok(guard) => held.push(guard),
                        Err(_) => {}
                    }
                    if i % 4 == 0 {
                        held.clear();
                    }
                }
                let _ = t;
                held
            }));
        }
        let held: Vec<_> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        assert!(global.claimed_bytes() <= 64 * MIB);
        assert_eq!(
            global.claimed_bytes(),
            held.iter().map(|g| g.bytes()).sum::<u64>()
        );
        drop(held);
        assert_eq!(global.claimed_bytes(), 0);
    }

    #[test]
    fn detection_returns_plausible_total_when_available() {
        if let Some(bytes) = detect_physical_ram_bytes() {
            assert!(
                bytes >= 256 * MIB,
                "implausibly small detected RAM: {bytes}"
            );
        }
    }

    #[test]
    fn types_are_send_sync_and_guard_releases() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GlobalHostBudget>();
        assert_send_sync::<HostBudgetGuard>();
        assert_send_sync::<HostBudgetProfile>();
    }
}
