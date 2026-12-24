//! Low-memory guardrails for serving configurations.
//!
//! The server allocates per-slot KV/recurrent state for every configured slot
//! up front. On memory-constrained machines (for example 12 GiB RAM) a high
//! `--max-slots` or context size can exhaust host RAM during model load. These
//! helpers estimate that footprint, reject configurations that cannot fit, and
//! surface clear warnings in `/props` and the startup log.

use std::path::Path;

use loki_engine::{Device, GpuLayers, ModelConfig, ModelInfo};
use serde_json::{json, Value};

use crate::state::ServerConfig;

/// Context that every model gets at least when `--ctx-size` is omitted, if it was
/// trained for that much. Longer ones only take spare memory.
pub const DEFAULT_CONTEXT_CAP: usize = 8192;
/// Refuse per-slot KV footprints above this share of physical RAM.
pub const MEMORY_REJECT_PERCENT: u64 = 85;
/// Warn above this share of physical RAM.
pub const MEMORY_WARN_PERCENT: u64 = 60;
/// Hard cap on configured slots to avoid pathological thread/buffer counts.
pub const MAX_SLOTS: usize = 256;

const MIB: u64 = 1024 * 1024;

fn mib(bytes: u64) -> u64 {
    bytes / MIB
}

/// Total physical host RAM in bytes when it can be queried.
pub fn physical_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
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
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Result of evaluating a hosting configuration against physical RAM.
#[derive(Debug, Clone)]
pub struct MemoryEstimate {
    pub kv_bytes_per_slot: u64,
    pub total_slots: usize,
    pub context_capacity: usize,
    pub kv_bytes_total: u64,
    pub weights_bytes: u64,
    pub physical_ram_bytes: Option<u64>,
    pub gpu_backed: bool,
    pub within_budget: Option<bool>,
    pub warnings: Vec<String>,
}

impl MemoryEstimate {
    pub fn to_json(&self) -> Value {
        json!({
            "kv_bytes_per_slot": self.kv_bytes_per_slot,
            "total_slots": self.total_slots,
            "context_capacity": self.context_capacity,
            "kv_bytes_total": self.kv_bytes_total,
            "weights_bytes": self.weights_bytes,
            "physical_ram_bytes": self.physical_ram_bytes,
            "gpu_backed": self.gpu_backed,
            "within_budget": self.within_budget,
            "warnings": self.warnings,
        })
    }
}

/// Pure memory check for `slots` slots each needing `kv_bytes_per_slot` bytes of
/// host state. Returns warnings on success or a clear rejection message when
/// the configuration would exhaust physical memory.
pub fn evaluate_memory(
    kv_bytes_per_slot: u64,
    slots: usize,
    context_capacity: usize,
    available_bytes: Option<u64>,
) -> Result<Vec<String>, String> {
    let slots = slots.max(1);
    if slots > MAX_SLOTS {
        return Err(format!(
            "--max-slots {slots} exceeds the supported server limit of {MAX_SLOTS}; lower --max-slots"
        ));
    }
    let mut warnings = Vec::new();
    if context_capacity == 0 {
        warnings.push("context capacity is 0; generation requests will be rejected".to_string());
    }
    let total = kv_bytes_per_slot.saturating_mul(slots as u64);
    if let Some(avail) = available_bytes.filter(|&a| a > 0) {
        let reject_at = avail.saturating_mul(MEMORY_REJECT_PERCENT) / 100;
        let warn_at = avail.saturating_mul(MEMORY_WARN_PERCENT) / 100;
        if total > reject_at && total > 0 {
            return Err(format!(
                "configured {} slot(s) at context {} need about {} MiB of KV/state ({} MiB per slot), exceeding {}% of physical RAM ({} MiB); lower --max-slots or --ctx-size, use --kv-type int8 where supported, or enable --kv-page-dir on a GPU backend",
                slots,
                context_capacity,
                mib(total),
                mib(kv_bytes_per_slot),
                MEMORY_REJECT_PERCENT,
                mib(avail)
            ));
        }
        if total > warn_at && total > 0 {
            warnings.push(format!(
                "configured {} slot(s) at context {} need about {} MiB of KV/state ({} MiB per slot), above {}% of physical RAM ({} MiB); lower --max-slots/--ctx-size if memory is tight",
                slots,
                context_capacity,
                mib(total),
                mib(kv_bytes_per_slot),
                MEMORY_WARN_PERCENT,
                mib(avail)
            ));
        }
        if kv_bytes_per_slot > avail / 4 {
            warnings.push(format!(
                "each slot needs about {} MiB of KV/state at context {} ({} MiB physical RAM); consider a smaller context",
                mib(kv_bytes_per_slot),
                context_capacity,
                mib(avail)
            ));
        }
    } else {
        if slots > 64 {
            warnings.push(format!(
                "--max-slots {slots} is high for a memory-constrained host; each slot reserves about {} MiB of KV/state ({} slots = {} MiB)",
                mib(kv_bytes_per_slot),
                slots,
                mib(total)
            ));
        }
        if kv_bytes_per_slot > 1024 * MIB {
            warnings.push(format!(
                "each slot reserves about {} MiB of KV/state at context {}",
                mib(kv_bytes_per_slot),
                context_capacity
            ));
        }
    }
    Ok(warnings)
}

/// Build the `/props` memory section from loaded engine info.
pub fn estimate_from_info(info: &ModelInfo, config: &ServerConfig) -> MemoryEstimate {
    let slots = match config.max_concurrency {
        0 => info.max_slots.max(1),
        slots => slots,
    };
    let kv_bytes_per_slot = info.kv_cache_bytes as u64;
    let kv_bytes_total = kv_bytes_per_slot.saturating_mul(slots as u64);
    let available = physical_memory_bytes();
    let gpu_backed = info.backend.starts_with("gpu") || info.backend.starts_with("hybrid");
    let check_ram = if gpu_backed { None } else { available };
    let mut warnings = Vec::new();
    let within_budget =
        match evaluate_memory(kv_bytes_per_slot, slots, info.context_capacity, check_ram) {
            Ok(mut w) => {
                warnings.append(&mut w);
                check_ram.map(|a| {
                    kv_bytes_total <= a.saturating_mul(MEMORY_REJECT_PERCENT) / 100
                        || kv_bytes_total == 0
                })
            }
            Err(msg) => {
                warnings.push(msg);
                Some(false)
            }
        };
    MemoryEstimate {
        kv_bytes_per_slot,
        total_slots: slots,
        context_capacity: info.context_capacity,
        kv_bytes_total,
        weights_bytes: info.tensor_bytes,
        physical_ram_bytes: available,
        gpu_backed,
        within_budget,
        warnings,
    }
}

/// Best-effort preflight before model loading: for standard GGUF architectures
/// compute the exact base KV footprint from header metadata and reject configs
/// that cannot fit in host RAM. Non-GGUF and dedicated backend configs are left
/// to the engine's own load-time validation.
pub fn preflight_server_config(config: &ServerConfig) -> Result<Vec<String>, String> {
    let slots = config.max_concurrency.max(1);
    if slots > MAX_SLOTS {
        return Err(format!(
            "--max-slots {slots} exceeds the supported server limit of {MAX_SLOTS}; lower --max-slots"
        ));
    }
    if config.kv_page_dir.is_some() {
        return Ok(Vec::new());
    }
    let path: &Path = &config.model_path;
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let Ok(gguf) = loki_gguf::GgufFile::open_header_only(path) else {
        return Ok(Vec::new());
    };
    let Ok(model) = ModelConfig::from_gguf(&gguf) else {
        return Ok(Vec::new());
    };
    let capacity = config
        .context_size
        .unwrap_or_else(|| model.context_length.min(DEFAULT_CONTEXT_CAP));
    let Some(per_slot) = model.kv_cache_bytes(capacity, model.n_layer, config.kv_type) else {
        return Ok(Vec::new());
    };
    let available = physical_memory_bytes();
    let cpu_lane = config.device == Device::Cpu || config.gpu_layers == GpuLayers::Fixed(0);
    match evaluate_memory(per_slot as u64, slots, capacity, available) {
        Ok(warnings) => Ok(warnings),
        Err(msg) if cpu_lane => Err(msg),
        Err(msg) => Ok(vec![format!(
            "host KV estimate: {msg} (GPU backend may hold KV in VRAM; verify --vram-budget-mib)"
        )]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * MIB;

    #[test]
    fn memory_guardrails_warn_and_reject_on_12gb_hosts() {
        let host = 12 * GIB;
        // Small config: no warnings.
        let warnings = evaluate_memory(128 * MIB, 2, 4096, Some(host)).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");

        // Six large slots that still fit under 85% warn but are allowed.
        let warnings = evaluate_memory(1536 * MIB, 6, 8192, Some(host)).unwrap();
        assert!(!warnings.is_empty());
        assert!(warnings[0].contains("--max-slots"), "{warnings:?}");
        assert!(warnings[0].contains("MiB"), "{warnings:?}");

        // A configuration that cannot fit is rejected with actionable guidance.
        let err = evaluate_memory(2 * GIB, 6, 8192, Some(host)).unwrap_err();
        assert!(err.contains("--max-slots"), "{err}");
        assert!(err.contains("--ctx-size"), "{err}");
        assert!(err.contains("MiB"), "{err}");

        // Hard slot cap is independent of memory info.
        let err = evaluate_memory(1, MAX_SLOTS + 1, 128, Some(host)).unwrap_err();
        assert!(err.contains("--max-slots"), "{err}");
        assert!(err.contains(&MAX_SLOTS.to_string()), "{err}");
        // Without physical memory info, large per-slot state still warns.
        let warnings = evaluate_memory(2 * GIB, 1, 32768, None).unwrap();
        assert!(!warnings.is_empty());
    }
}
