//! GPU MoE performance counters and optional host-stage timing.
//!
//! Event counts are always collected with relaxed atomics. Host-side `Instant`
//! timing is opt-in via `LOKI_MOE_PROFILE` (read once per process) so normal
//! runs do not pay for timers; when enabled, stage timers accumulate
//! nanoseconds around router readback, route planning, expert pack/copy,
//! upload submission and FFN encoder submit.
//!
//! `fast_*` fields count the Phase 2B-2 complete and Phase 2C-1 layer-pinned
//! partial device-routed fast path; in mixed partial calls the legacy suffix
//! still counts `router_syncs`/`ffn_submits`/`wave_submits` alongside `fast_*`.
//! `batch_*` fields count legacy host-routed batch groups and the weight
//! passes dispatched for them by the Phase 2C-2 multi-row kernels. Solo decode,
//! `moe_batch_fast` (complete-cache fast batch) and the pinned fast prefix of
//! `moe_batch_mixed` contribute 0; a pinned-partial mixed call's legacy suffix
//! layers dispatch rows and count `batch_*`, while the CPU-hybrid GPU-suffix
//! runner (`forward_from_hidden`, no batch runner) contributes 0.
//! `preload_*` fields report the one-time eager Phase 2C-1 pinned-layer preload
//! at context creation (always collected, not gated by `LOKI_MOE_PROFILE`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// Snapshot of GPU MoE throughput counters (serializable for `/props.moe_perf`
/// and benchmark JSON). All `host_*_ns` fields stay 0 unless the process was
/// started with `LOKI_MOE_PROFILE` enabled.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MoePerfStats {
    /// Router readback syncs (one per MoE layer execution).
    pub router_syncs: u64,
    /// FFN calls that submitted at least one compute wave (`run_moe_ffn` calls
    /// with routed work); incremented once after the wave loop, including the
    /// error path when earlier waves had already submitted.
    pub ffn_submits: u64,
    /// Compute/FFN wave queue submissions inside `run_moe_ffn` (each submitted
    /// compute encoder). A failing wave before its compute submit is not counted.
    pub wave_submits: u64,
    /// Separate copy-only queue submissions for ring-staged expert uploads
    /// (queued before the wave's compute encoder; 0 for fallback waves). Counted
    /// once the copy submission commits, even if that wave later errors before
    /// its compute submit.
    pub upload_submits: u64,
    /// Host nanoseconds blocked in router map/poll/readback.
    pub host_router_sync_ns: u64,
    /// Host nanoseconds in `plan_layer_routes`.
    pub host_plan_ns: u64,
    /// Host nanoseconds packing/copying misses into scratch or upload ring.
    pub host_pack_copy_ns: u64,
    /// Host nanoseconds encoding/submitting uploads (ring copies or fallback
    /// `queue.write_buffer` calls).
    pub host_upload_submit_ns: u64,
    /// Host nanoseconds building params, encoding compute passes and submitting
    /// the FFN wave encoder.
    pub host_ffn_encode_submit_ns: u64,
    /// Expert miss uploads staged through the mapped upload ring.
    pub upload_ring_misses: u64,
    /// Expert miss uploads using the `pack_scratch` + `queue.write_buffer`
    /// fallback (ring disabled/unavailable, or wave larger than ring).
    pub upload_ring_fallbacks: u64,
    /// In-flight ring slot acquisitions that blocked for at least the stall
    /// threshold (~50 us) waiting for the tracked copy submission.
    pub upload_ring_stalls: u64,
    /// Ring acquisitions that reused a slot still marked InFlight (regardless
    /// of whether the prior copy had already completed).
    pub upload_ring_inflight_reuses: u64,
    /// Nanoseconds spent in `device.poll(Maintain::wait_for(copy_submission))`
    /// while remapping in-flight ring slots.
    pub upload_ring_stall_ns: u64,
    /// Device-routed fast-path MoE layers executed (each fast layer runs
    /// `moe_route` + `gate_up_dev`/`down_dev` + combine). Complete-layer-aligned
    /// calls add all GPU layers per call; layer-pinned partial (mixed) calls
    /// add `pinned_layers` per call (`fast_layers == pinned_layers * fast_calls`
    /// for pure mixed calls) while the remaining layers count below.
    pub fast_layers: u64,
    /// Device-routed fast-path calls (solo decode tokens or batch chunks;
    /// complete or mixed partial).
    pub fast_calls: u64,
    /// Device-routed fast-path queue submissions (one per call/encoder,
    /// including the pinned-prefix encoder of a mixed call).
    pub fast_submits: u64,
    /// Host nanoseconds spent in the one-time eager Phase 2C-1 pinned-layer
    /// preload at context creation (0 when no partial pinned preload ran).
    pub preload_ns: u64,
    /// Expert slots eagerly preloaded at context creation (`pinned_layers *
    /// n_expert` for a partial pinned plan; 0 otherwise).
    pub preload_slots: u64,
    /// Bytes written by eager pinned-layer preload (`preload_slots *
    /// slot_bytes`; 0 otherwise).
    pub preload_bytes: u64,
    /// Legacy host-routed batch expert groups dispatched via `run_moe_ffn`
    /// (`batch_mode = true`, Phase 2C-2). Solo decode, `moe_batch_fast` and the
    /// pinned fast prefix of `moe_batch_mixed` contribute 0; mixed-call legacy
    /// suffix layers count normally, and the CPU-hybrid GPU-suffix runner (no
    /// batch runner) contributes 0.
    pub batch_pair_groups: u64,
    /// Expert pairs covered by those legacy batch groups (`Σ pair_len`).
    pub batch_pairs: u64,
    /// Weight passes actually dispatched for those groups: one pass per tile
    /// of up to 4 pairs (`Σ ceil(pair_len / 4)` with multi-row dispatch, or
    /// `Σ pair_len` when multi-row dispatch is disabled). Always `<= batch_pairs`.
    pub batch_weight_passes: u64,
}

/// Whether an environment value enables profiling (`None`, empty, `0`,
/// `false`/`off` are disabled).
fn profile_env_value(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(raw) => {
            let v = raw.trim();
            !(v.is_empty()
                || v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off"))
        }
    }
}

/// Test-only override for profiling state: 0 = use env, 1 = force off,
/// 2 = force on.
#[cfg(test)]
pub(crate) static TEST_PROFILE_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `LOKI_MOE_PROFILE` gating (read once per process, or test override).
pub fn moe_profile_enabled() -> bool {
    #[cfg(test)]
    match TEST_PROFILE_OVERRIDE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| profile_env_value(std::env::var("LOKI_MOE_PROFILE").ok().as_deref()))
}

/// Lock-free accumulator stored on each `GpuMoe` context.
#[derive(Debug, Default)]
pub(crate) struct MoePerfAccum {
    router_syncs: AtomicU64,
    ffn_submits: AtomicU64,
    wave_submits: AtomicU64,
    upload_submits: AtomicU64,
    host_router_sync_ns: AtomicU64,
    host_plan_ns: AtomicU64,
    host_pack_copy_ns: AtomicU64,
    host_upload_submit_ns: AtomicU64,
    host_ffn_encode_submit_ns: AtomicU64,
    upload_ring_misses: AtomicU64,
    upload_ring_fallbacks: AtomicU64,
    upload_ring_stalls: AtomicU64,
    upload_ring_inflight_reuses: AtomicU64,
    upload_ring_stall_ns: AtomicU64,
    fast_layers: AtomicU64,
    fast_calls: AtomicU64,
    fast_submits: AtomicU64,
    preload_ns: AtomicU64,
    preload_slots: AtomicU64,
    preload_bytes: AtomicU64,
    batch_pair_groups: AtomicU64,
    batch_pairs: AtomicU64,
    batch_weight_passes: AtomicU64,
}

impl MoePerfAccum {
    #[inline]
    fn add(slot: &AtomicU64, n: u64) {
        if n != 0 {
            slot.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    fn add_ns(slot: &AtomicU64, ns: Option<u64>) {
        if let Some(ns) = ns {
            Self::add(slot, ns);
        }
    }

    pub(crate) fn add_router_sync(&self, ns: Option<u64>) {
        Self::add(&self.router_syncs, 1);
        Self::add_ns(&self.host_router_sync_ns, ns);
    }

    pub(crate) fn add_plan(&self, ns: Option<u64>) {
        Self::add_ns(&self.host_plan_ns, ns);
    }

    pub(crate) fn add_pack_copy(&self, ns: Option<u64>) {
        Self::add_ns(&self.host_pack_copy_ns, ns);
    }

    pub(crate) fn add_upload_submit(&self, ns: Option<u64>) {
        Self::add_ns(&self.host_upload_submit_ns, ns);
    }

    pub(crate) fn add_ffn_encode_submit(&self, ns: Option<u64>) {
        Self::add_ns(&self.host_ffn_encode_submit_ns, ns);
    }

    pub(crate) fn note_ffn_submit(&self) {
        Self::add(&self.ffn_submits, 1);
    }

    pub(crate) fn note_wave_submit(&self) {
        Self::add(&self.wave_submits, 1);
    }

    pub(crate) fn note_upload_submit(&self) {
        Self::add(&self.upload_submits, 1);
    }

    /// Fast-path call with `layers` MoE layers executed device-routed.
    pub(crate) fn note_fast_call(&self, layers: u64) {
        Self::add(&self.fast_calls, 1);
        Self::add(&self.fast_layers, layers);
    }

    /// One fast-path compute submission (single encoder across all layers).
    pub(crate) fn note_fast_submit(&self) {
        Self::add(&self.fast_submits, 1);
    }

    /// One-time eager preload accounting (Phase 2C-1 pinned layer prefix).
    pub(crate) fn note_preload(&self, ns: u64, slots: u64, bytes: u64) {
        Self::add(&self.preload_ns, ns);
        Self::add(&self.preload_slots, slots);
        Self::add(&self.preload_bytes, bytes);
    }

    /// Legacy host-routed batch wave accounting (Phase 2C-2): groups, pairs
    /// and weight passes dispatched by one submitted batch wave.
    pub(crate) fn add_batch_rows(&self, groups: u64, pairs: u64, weight_passes: u64) {
        Self::add(&self.batch_pair_groups, groups);
        Self::add(&self.batch_pairs, pairs);
        Self::add(&self.batch_weight_passes, weight_passes);
    }

    pub(crate) fn add_ring_misses(&self, n: u64) {
        Self::add(&self.upload_ring_misses, n);
    }

    pub(crate) fn add_ring_fallbacks(&self, n: u64) {
        Self::add(&self.upload_ring_fallbacks, n);
    }

    pub(crate) fn add_ring_stalls(&self, n: u64) {
        Self::add(&self.upload_ring_stalls, n);
    }

    pub(crate) fn add_ring_inflight_reuses(&self, n: u64) {
        Self::add(&self.upload_ring_inflight_reuses, n);
    }

    pub(crate) fn add_ring_stall_ns(&self, ns: u64) {
        Self::add(&self.upload_ring_stall_ns, ns);
    }

    pub(crate) fn snapshot(&self) -> MoePerfStats {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        MoePerfStats {
            router_syncs: load(&self.router_syncs),
            ffn_submits: load(&self.ffn_submits),
            wave_submits: load(&self.wave_submits),
            upload_submits: load(&self.upload_submits),
            host_router_sync_ns: load(&self.host_router_sync_ns),
            host_plan_ns: load(&self.host_plan_ns),
            host_pack_copy_ns: load(&self.host_pack_copy_ns),
            host_upload_submit_ns: load(&self.host_upload_submit_ns),
            host_ffn_encode_submit_ns: load(&self.host_ffn_encode_submit_ns),
            upload_ring_misses: load(&self.upload_ring_misses),
            upload_ring_fallbacks: load(&self.upload_ring_fallbacks),
            upload_ring_stalls: load(&self.upload_ring_stalls),
            upload_ring_inflight_reuses: load(&self.upload_ring_inflight_reuses),
            upload_ring_stall_ns: load(&self.upload_ring_stall_ns),
            fast_layers: load(&self.fast_layers),
            fast_calls: load(&self.fast_calls),
            fast_submits: load(&self.fast_submits),
            preload_ns: load(&self.preload_ns),
            preload_slots: load(&self.preload_slots),
            preload_bytes: load(&self.preload_bytes),
            batch_pair_groups: load(&self.batch_pair_groups),
            batch_pairs: load(&self.batch_pairs),
            batch_weight_passes: load(&self.batch_weight_passes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_env_values_gate_profiling() {
        assert!(!profile_env_value(None));
        assert!(!profile_env_value(Some("")));
        assert!(!profile_env_value(Some("0")));
        assert!(!profile_env_value(Some("false")));
        assert!(!profile_env_value(Some("OFF")));
        assert!(profile_env_value(Some("1")));
        assert!(profile_env_value(Some("true")));
        assert!(profile_env_value(Some("on")));
    }

    #[test]
    fn perf_accum_counts_ns_and_serde_roundtrip() {
        let acc = MoePerfAccum::default();
        let zero = acc.snapshot();
        assert_eq!(zero, MoePerfStats::default());
        acc.add_router_sync(Some(100));
        acc.add_router_sync(None);
        acc.add_plan(Some(20));
        acc.add_pack_copy(None);
        acc.add_pack_copy(Some(30));
        acc.add_upload_submit(Some(40));
        acc.add_ffn_encode_submit(Some(50));
        acc.note_ffn_submit();
        acc.note_wave_submit();
        acc.note_wave_submit();
        acc.note_upload_submit();
        acc.add_ring_misses(3);
        acc.add_ring_fallbacks(2);
        acc.add_ring_stalls(1);
        acc.add_ring_inflight_reuses(4);
        acc.add_ring_stall_ns(2500);
        acc.note_fast_call(3);
        acc.note_fast_call(2);
        acc.note_fast_submit();
        acc.note_preload(700, 16, 4096);
        acc.add_batch_rows(3, 10, 5);
        acc.add_batch_rows(2, 4, 3);
        acc.add_batch_rows(0, 0, 0);
        let st = acc.snapshot();
        assert_eq!(st.router_syncs, 2);
        assert_eq!(st.ffn_submits, 1);
        assert_eq!(st.wave_submits, 2);
        assert_eq!(st.upload_submits, 1);
        assert_eq!(st.host_router_sync_ns, 100);
        assert_eq!(st.host_plan_ns, 20);
        assert_eq!(st.host_pack_copy_ns, 30);
        assert_eq!(st.host_upload_submit_ns, 40);
        assert_eq!(st.host_ffn_encode_submit_ns, 50);
        assert_eq!(st.upload_ring_misses, 3);
        assert_eq!(st.upload_ring_fallbacks, 2);
        assert_eq!(st.upload_ring_stalls, 1);
        assert_eq!(st.upload_ring_inflight_reuses, 4);
        assert_eq!(st.upload_ring_stall_ns, 2500);
        assert_eq!(st.fast_layers, 5);
        assert_eq!(st.fast_calls, 2);
        assert_eq!(st.fast_submits, 1);
        assert_eq!(st.preload_ns, 700);
        assert_eq!(st.preload_slots, 16);
        assert_eq!(st.preload_bytes, 4096);
        assert_eq!(st.batch_pair_groups, 5);
        assert_eq!(st.batch_pairs, 14);
        assert_eq!(st.batch_weight_passes, 8);

        let json = serde_json::to_value(&st).unwrap();
        assert_eq!(json["router_syncs"], 2);
        assert_eq!(json["host_pack_copy_ns"], 30);
        assert_eq!(json["upload_submits"], 1);
        assert_eq!(json["upload_ring_misses"], 3);
        assert_eq!(json["upload_ring_fallbacks"], 2);
        assert_eq!(json["upload_ring_stalls"], 1);
        assert_eq!(json["upload_ring_inflight_reuses"], 4);
        assert_eq!(json["upload_ring_stall_ns"], 2500);
        assert_eq!(json["fast_layers"], 5);
        assert_eq!(json["fast_calls"], 2);
        assert_eq!(json["fast_submits"], 1);
        assert_eq!(json["preload_ns"], 700);
        assert_eq!(json["preload_slots"], 16);
        assert_eq!(json["preload_bytes"], 4096);
        assert_eq!(json["batch_pair_groups"], 5);
        assert_eq!(json["batch_pairs"], 14);
        assert_eq!(json["batch_weight_passes"], 8);
        let back: MoePerfStats = serde_json::from_value(json).unwrap();
        assert_eq!(back, st);
        // Legacy/partial JSON defaults missing fields (including preload_* and
        // the Phase 2C-2 batch_* counters).
        let partial: MoePerfStats = serde_json::from_str(r#"{"router_syncs":7}"#).unwrap();
        assert_eq!(partial.router_syncs, 7);
        assert_eq!(partial.wave_submits, 0);
        assert_eq!(partial.preload_ns, 0);
        assert_eq!(partial.preload_slots, 0);
        assert_eq!(partial.preload_bytes, 0);
        assert_eq!(partial.batch_pair_groups, 0);
        assert_eq!(partial.batch_pairs, 0);
        assert_eq!(partial.batch_weight_passes, 0);
        let legacy_value = serde_json::to_value(&partial).unwrap();
        assert_eq!(legacy_value["preload_ns"], 0);
        assert_eq!(legacy_value["preload_slots"], 0);
        assert_eq!(legacy_value["preload_bytes"], 0);
        assert_eq!(legacy_value["batch_pair_groups"], 0);
        assert_eq!(legacy_value["batch_pairs"], 0);
        assert_eq!(legacy_value["batch_weight_passes"], 0);
    }
}
