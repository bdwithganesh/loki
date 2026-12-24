//! GPU MoE execution: shared expert pool / LRU cache, MoE pipelines, and the
//! host-orchestrated routing + grouped expert FFN for solo decode, chunked
//! batch prefill and speculative verification.
//!
//! `GpuShared.moe` owns the sharded expert pool and one cache mutex shared by
//! every sequence slot. Each runner owns ping-pong routing/expert scratch
//! buffers and per-shard bind groups. Routing is host-authoritative: a router
//! matvec on the GPU is copied back to the host, routed with the shared Rust
//! `moe::plan_layer_routes`, and experts are packed from the retained GGUF mmap
//! on cache misses.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgufFile;
use wgpu::util::DeviceExt;

use crate::config::{GpuWeightFormat, ModelConfig, MoeFastPath};
use crate::moe::{plan_layer_routes, MoeLayerRoutes};
use crate::moe_cache::{
    copy_expert_raw, copy_expert_raw_slices, expert_tensors, pack_expert, pack_expert_slices,
    plan_expert_cache_storage_pinned, ExpertCache, ExpertSliceTensors, ExpertSlotLayout,
    ExpertStorageMode, MoeCachePlan, MoeCacheStats, MoePoolLimits, RawQuantType,
    MOE_RAW_TABLES_BYTES,
};
use crate::moe_perf::{moe_profile_enabled, MoePerfAccum, MoePerfStats};
use crate::moe_upload::{upload_ring_disabled, MoeUploadRing};
use crate::EngineError;

use super::{
    make_pipeline, make_pipeline_entry, BatchState, GpuRunner, GpuShared, ReadbackUnmap, BATCH_MAX,
    VERIFY_MAX,
};

/// Maximum expert groups dispatched in one uniform-arena wave, in addition to
/// the per-device uniform-buffer binding capacity limit.
pub(crate) const MOE_WAVE_GROUP_CAP: usize = crate::planner::MOE_WAVE_GROUP_CAP;

fn elapsed_ns(t: Option<std::time::Instant>) -> Option<u64> {
    t.map(|t| t.elapsed().as_nanos().min(u64::MAX as u128) as u64)
}

fn time_stage<T>(profile: bool, f: impl FnOnce() -> T) -> (T, Option<u64>) {
    if profile {
        let t = std::time::Instant::now();
        let out = f();
        (
            out,
            Some(t.elapsed().as_nanos().min(u64::MAX as u128) as u64),
        )
    } else {
        (f(), None)
    }
}
/// Uniform parameter block size for every MoE kernel (16 u32 words).
pub(crate) const MOE_PARAM_BYTES: usize = 64;
/// Maximum experts supported by `moe_route.wgsl` shared-memory routing.
pub(crate) const MOE_ROUTE_MAX_EXPERTS: usize = 512;
/// Maximum effective top-k supported by `moe_route.wgsl` (chosen arrays).
pub(crate) const MOE_ROUTE_MAX_TOPK: usize = 64;
/// Token rows processed per weight pass by the Phase 2C-2 multi-row
/// host-routed batch kernels (must match `ROW_TILE` in the MoE shaders).
pub(crate) const MOE_ROW_TILE: u32 = 4;

#[cfg(test)]
pub(crate) static TEST_WAVE_CAP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test-only override of the per-shard slot capacity used by
/// `plan_expert_cache` (0 = disabled); forces multi-shard pools for GPU tests.
#[cfg(test)]
pub(crate) static TEST_MOE_SHARD_CAP_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// RAII guard for [`TEST_WAVE_CAP_OVERRIDE`]: sets the override and resets it
/// to 0 on drop, including during panic unwinding, so a failed test cannot
/// leak the override into later tests that recover the poisoned test lock.
#[cfg(test)]
#[must_use = "the wave-cap override resets when the guard is dropped"]
pub(crate) struct TestWaveCapOverride;

#[cfg(test)]
impl TestWaveCapOverride {
    pub(crate) fn set(cap: usize) -> Self {
        TEST_WAVE_CAP_OVERRIDE.store(cap, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for TestWaveCapOverride {
    fn drop(&mut self) {
        TEST_WAVE_CAP_OVERRIDE.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// RAII guard for [`TEST_MOE_SHARD_CAP_OVERRIDE`]: sets the forced per-shard
/// slot cap and resets it to 0 on drop, including during panic unwinding.
#[cfg(test)]
#[must_use = "the shard-cap override resets when the guard is dropped"]
pub(crate) struct TestMoeShardCapOverride;

#[cfg(test)]
impl TestMoeShardCapOverride {
    pub(crate) fn set(cap: u64) -> Self {
        TEST_MOE_SHARD_CAP_OVERRIDE.store(cap, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for TestMoeShardCapOverride {
    fn drop(&mut self) {
        TEST_MOE_SHARD_CAP_OVERRIDE.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Test-only override disabling the Phase 2C-2 multi-row batch dispatch so
/// batch groups use the single-row entries (rows-off benchmark/oracle).
#[cfg(test)]
pub(crate) static TEST_MOE_MULTI_ROW_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// RAII guard for [`TEST_MOE_MULTI_ROW_OFF`]: sets the override and restores the
/// previous value on drop (nesting-safe), including during panic unwinding.
#[cfg(test)]
#[must_use = "the multi-row override resets when the guard is dropped"]
pub(crate) struct TestMoeMultiRowOff {
    previous: bool,
}

#[cfg(test)]
impl TestMoeMultiRowOff {
    pub(crate) fn set() -> Self {
        let previous = TEST_MOE_MULTI_ROW_OFF.swap(true, std::sync::atomic::Ordering::SeqCst);
        Self { previous }
    }
}

#[cfg(test)]
impl Drop for TestMoeMultiRowOff {
    fn drop(&mut self) {
        TEST_MOE_MULTI_ROW_OFF.store(self.previous, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Test-only override disabling the mapped MoE upload ring so the
/// `pack_scratch` + `queue.write_buffer` fallback path can be exercised in
/// parity tests. Reset by [`TestUploadRingDisabled`]'s drop guard.
#[cfg(test)]
pub(crate) static TEST_UPLOAD_RING_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// RAII guard for [`TEST_UPLOAD_RING_DISABLED`].
#[cfg(test)]
#[must_use = "the upload-ring override resets when the guard is dropped"]
pub(crate) struct TestUploadRingDisabled;

#[cfg(test)]
impl TestUploadRingDisabled {
    pub(crate) fn set() -> Self {
        TEST_UPLOAD_RING_DISABLED.store(true, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for TestUploadRingDisabled {
    fn drop(&mut self) {
        TEST_UPLOAD_RING_DISABLED.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Test-only override of the mapped ring depth (0 = use plan depth); used to
/// exercise waves with more misses than ring slots (mixed ring/fallback run).
#[cfg(test)]
pub(crate) static TEST_UPLOAD_RING_SLOTS_OVERRIDE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// RAII guard for [`TEST_UPLOAD_RING_SLOTS_OVERRIDE`].
#[cfg(test)]
#[must_use = "the upload-ring slot override resets when the guard is dropped"]
pub(crate) struct TestUploadRingSlots;

#[cfg(test)]
impl TestUploadRingSlots {
    pub(crate) fn set(slots: u32) -> Self {
        TEST_UPLOAD_RING_SLOTS_OVERRIDE.store(slots.max(1), std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for TestUploadRingSlots {
    fn drop(&mut self) {
        TEST_UPLOAD_RING_SLOTS_OVERRIDE.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

// Thread-local test-only failure injection for the eager Phase 2C-1 pinned
// preload loop in `GpuMoe::new` (the normal failure hooks live in the cache
// state created after preload). Fails after `skip_slots` successful pinned
// slots so a test can verify the error names the source layer/expert and
// aborts context creation. Thread-local so parallel tests are unaffected.
#[cfg(test)]
std::thread_local! {
    static TEST_MOE_PRELOAD_FAILURE: std::cell::RefCell<Option<(usize, String)>> =
        std::cell::RefCell::new(None);
}

/// RAII guard for [`TEST_MOE_PRELOAD_FAILURE`].
#[cfg(test)]
#[must_use = "the preload-failure override resets when the guard is dropped"]
pub(crate) struct TestMoePreloadFailure;

#[cfg(test)]
impl TestMoePreloadFailure {
    pub(crate) fn after_slots(skip_slots: usize, msg: &str) -> Self {
        TEST_MOE_PRELOAD_FAILURE.with(|cell| {
            *cell.borrow_mut() = Some((skip_slots, msg.to_string()));
        });
        Self
    }
}

#[cfg(test)]
impl Drop for TestMoePreloadFailure {
    fn drop(&mut self) {
        TEST_MOE_PRELOAD_FAILURE.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

#[cfg(test)]
fn take_test_preload_failure() -> Option<String> {
    TEST_MOE_PRELOAD_FAILURE.with(|cell| {
        let mut guard = cell.borrow_mut();
        match guard.as_mut() {
            Some((skip, _)) if *skip > 0 => {
                *skip -= 1;
                None
            }
            Some(_) => guard.take().map(|(_, msg)| msg),
            None => None,
        }
    })
}

/// Lock the shared MoE cache state. If a prior worker panicked while holding
/// the lock, recover the guard, mark the cache poisoned (fail-stop), and unmap
/// any ring slots left mapped before returning.
fn lock_moe_state(state: &Mutex<MoeCacheState>) -> std::sync::MutexGuard<'_, MoeCacheState> {
    match state.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            guard.poisoned.get_or_insert_with(|| {
                "MoE expert cache state mutex poisoned by worker panic".to_string()
            });
            if let Some(ring) = guard.upload_ring.as_mut() {
                ring.abort_all_mapped();
            }
            guard
        }
    }
}

/// Serializes GPU MoE tests within the engine test binary so synthetic tests
/// do not keep dozens of wgpu devices alive at once (drivers can reject new
/// device initialization when too many concurrent test threads hold devices).
#[cfg(test)]
pub(crate) static GPU_MOE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeGateUpParams {
    pub rows: u32,
    pub cols: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gate_off: u32,
    pub up_off: u32,
    pub pair_start: u32,
    pub pair_len: u32,
    pub token_ids_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
    pub _p6: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeDownParams {
    pub rows: u32,
    pub cols: u32,
    pub down_off: u32,
    pub pair_start: u32,
    pub pair_len: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
    pub _p6: u32,
    pub _p7: u32,
    pub _p8: u32,
    pub _p9: u32,
    pub _p10: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeCombineParams {
    pub n_embd: u32,
    pub out_off: u32,
    pub topk: u32,
    pub tokens: u32,
    pub map_off: u32,
    pub w_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
    pub _p6: u32,
    pub _p7: u32,
    pub _p8: u32,
    pub _p9: u32,
}

impl MoeGateUpParams {
    fn new(
        rows: u32,
        cols: u32,
        in_off: u32,
        gate_off: u32,
        up_off: u32,
        pair_start: u32,
        pair_len: u32,
    ) -> Self {
        Self {
            rows,
            cols,
            in_off,
            out_off: 0,
            gate_off,
            up_off,
            pair_start,
            pair_len,
            token_ids_off: 0,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
            _p6: 0,
        }
    }
}

impl MoeDownParams {
    fn new(rows: u32, cols: u32, down_off: u32, pair_start: u32, pair_len: u32) -> Self {
        Self {
            rows,
            cols,
            down_off,
            pair_start,
            pair_len,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
            _p6: 0,
            _p7: 0,
            _p8: 0,
            _p9: 0,
            _p10: 0,
        }
    }
}

impl MoeCombineParams {
    fn new(n_embd: u32, out_off: u32, topk: u32, tokens: u32, map_off: u32, w_off: u32) -> Self {
        Self {
            n_embd,
            out_off,
            topk,
            tokens,
            map_off,
            w_off,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
            _p6: 0,
            _p7: 0,
            _p8: 0,
            _p9: 0,
        }
    }
}

/// Uniform parameter block for the raw GGML expert kernels (16 u32 words).
/// `gate_off` holds the gate word offset for `gate_up` and the down word offset
/// for `down`; `row_words` is the padded word stride of each row.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeRawParams {
    pub rows: u32,
    pub cols: u32,
    pub gate_off: u32,
    pub up_off: u32,
    pub pair_start: u32,
    pub pair_len: u32,
    pub token_ids_off: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub row_words: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

impl MoeRawParams {
    #[allow(clippy::too_many_arguments)]
    fn gate_up(
        rows: u32,
        cols: u32,
        in_off: u32,
        gate_off: u32,
        up_off: u32,
        pair_start: u32,
        pair_len: u32,
        row_words: u32,
    ) -> Self {
        Self {
            rows,
            cols,
            gate_off,
            up_off,
            pair_start,
            pair_len,
            token_ids_off: 0,
            in_off,
            out_off: 0,
            row_words,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
        }
    }

    fn down(
        rows: u32,
        cols: u32,
        down_off: u32,
        pair_start: u32,
        pair_len: u32,
        row_words: u32,
    ) -> Self {
        Self {
            rows,
            cols,
            gate_off: down_off,
            up_off: 0,
            pair_start,
            pair_len,
            token_ids_off: 0,
            in_off: 0,
            out_off: 0,
            row_words,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
        }
    }
}

/// Uniform parameters for the device-side router (`moe_route.wgsl`, 64 B).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeRouteParams {
    pub n_expert: u32,
    pub topk: u32,
    pub tokens: u32,
    pub router_off: u32,
    pub cap: u32,
    pub experts_off: u32,
    pub pair_of_off: u32,
    pub weights_off: u32,
    pub token_ids_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
    pub _p6: u32,
}

/// Uniform parameters for device-addressed expert kernels (`gate_up_dev` /
/// `down_dev`, 64 B). `experts_off` is the word offset of the route buffer's
/// expert-id section; matrix addresses are
/// `layer_base_word + expert * slot_words + mat_off_words + row * row_words`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeDevParams {
    pub rows: u32,
    pub cols: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub experts_off: u32,
    pub slot_words: u32,
    pub layer_base_word: u32,
    pub mat_off_words: u32,
    pub row_words: u32,
    pub topk: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

impl MoeRouteParams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_expert: u32,
        topk: u32,
        tokens: u32,
        router_off: u32,
        cap: u32,
        experts_off: u32,
        pair_of_off: u32,
        weights_off: u32,
        token_ids_off: u32,
    ) -> Self {
        Self {
            n_expert,
            topk,
            tokens,
            router_off,
            cap,
            experts_off,
            pair_of_off,
            weights_off,
            token_ids_off,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
            _p6: 0,
        }
    }
}

impl MoeDevParams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rows: u32,
        cols: u32,
        in_off: u32,
        out_off: u32,
        experts_off: u32,
        slot_words: u32,
        layer_base_word: u32,
        mat_off_words: u32,
        row_words: u32,
        topk: u32,
    ) -> Self {
        Self {
            rows,
            cols,
            in_off,
            out_off,
            experts_off,
            slot_words,
            layer_base_word,
            mat_off_words,
            row_words,
            topk,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            _p3: 0,
            _p4: 0,
            _p5: 0,
        }
    }
}

pub(crate) struct MoePipelines {
    pub gate_up: wgpu::ComputePipeline,
    pub down: wgpu::ComputePipeline,
    pub combine: wgpu::ComputePipeline,
    /// Device-routed fast-path pipelines (Phase 2B-2).
    pub route: wgpu::ComputePipeline,
    pub gate_up_dev: wgpu::ComputePipeline,
    pub down_dev: wgpu::ComputePipeline,
    /// Multi-row host-routed batch pipelines (Phase 2C-2, `ROW_TILE = 4`).
    pub gate_up_rows: wgpu::ComputePipeline,
    pub down_rows: wgpu::ComputePipeline,
}

fn raw_shader_source(ty: RawQuantType) -> &'static str {
    match ty {
        RawQuantType::Q4_K => include_str!("shaders/moe_raw_q4k.wgsl"),
        RawQuantType::Q5_K => include_str!("shaders/moe_raw_q5k.wgsl"),
        RawQuantType::Q6_K => include_str!("shaders/moe_raw_q6k.wgsl"),
        RawQuantType::Q8_0 => include_str!("shaders/moe_raw_q8_0.wgsl"),
        RawQuantType::Q4_0 => include_str!("shaders/moe_raw_q4_0.wgsl"),
        RawQuantType::Q5_0 => include_str!("shaders/moe_raw_q5_0.wgsl"),
        RawQuantType::Q2_K => include_str!("shaders/moe_raw_q2k.wgsl"),
        RawQuantType::Q3_K => include_str!("shaders/moe_raw_q3k.wgsl"),
        RawQuantType::IQ2_XXS => include_str!("shaders/moe_raw_iq2_xxs.wgsl"),
        RawQuantType::IQ2_XS => include_str!("shaders/moe_raw_iq2_xs.wgsl"),
        RawQuantType::MXFP4 => include_str!("shaders/moe_raw_mxfp4.wgsl"),
        RawQuantType::IQ4_XS => include_str!("shaders/moe_raw_iq4_xs.wgsl"),
        RawQuantType::IQ2_S => include_str!("shaders/moe_raw_iq2_s.wgsl"),
        RawQuantType::IQ1_S => include_str!("shaders/moe_raw_iq1_s.wgsl"),
        RawQuantType::IQ1_M => include_str!("shaders/moe_raw_iq1_m.wgsl"),
        RawQuantType::Q4_1 => include_str!("shaders/moe_raw_q4_1.wgsl"),
        RawQuantType::Q5_1 => include_str!("shaders/moe_raw_q5_1.wgsl"),
        RawQuantType::Q8_1 => include_str!("shaders/moe_raw_q8_1.wgsl"),
        RawQuantType::Q8_K => include_str!("shaders/moe_raw_q8_k.wgsl"),
        RawQuantType::Q2_0 => include_str!("shaders/moe_raw_q2_0.wgsl"),
        RawQuantType::Q1_0 => include_str!("shaders/moe_raw_q1_0.wgsl"),
        RawQuantType::IQ4_NL => include_str!("shaders/moe_raw_iq4_nl.wgsl"),
        RawQuantType::IQ3_XXS => include_str!("shaders/moe_raw_iq3_xxs.wgsl"),
        RawQuantType::IQ3_S => include_str!("shaders/moe_raw_iq3_s.wgsl"),
        RawQuantType::TQ1_0 => include_str!("shaders/moe_raw_tq1_0.wgsl"),
        RawQuantType::TQ2_0 => include_str!("shaders/moe_raw_tq2_0.wgsl"),
        RawQuantType::NVFP4 => include_str!("shaders/moe_raw_nvfp4.wgsl"),
        RawQuantType::PTQ1_0 => include_str!("shaders/moe_raw_ptq1_0.wgsl"),
    }
}

pub(crate) struct MoeCacheState {
    pub experts: ExpertCache,
    pub pack_scratch: Vec<u8>,
    /// Persistent mapped upload ring (`None` when disabled or creation failed,
    /// in which case waves use `pack_scratch` + `queue.write_buffer`).
    pub upload_ring: Option<MoeUploadRing>,
    pub poisoned: Option<String>,
    #[cfg(test)]
    test_fail_pack: Option<String>,
    #[cfg(test)]
    test_fail_copy: Option<String>,
    /// Number of raw misses to allow before `test_fail_copy` fires.
    #[cfg(test)]
    test_fail_copy_skip: usize,
    /// Test hook: fail once after `acquire_wave` before any ring staging/copy.
    #[cfg(test)]
    test_fail_after_acquire: Option<String>,
    /// Test hook: fail after the ring copy submission/mark, before compute
    /// encoder submit (exercises post-copy-submit poisoning/ring tracking).
    #[cfg(test)]
    test_fail_before_compute_submit: Option<String>,
    /// Number of waves that may complete before `test_fail_before_compute_submit`
    /// fires (lets tests inject an error after an earlier wave submitted).
    #[cfg(test)]
    test_fail_before_compute_submit_skip: usize,
    /// Test hook: panic after `acquire_wave` (poisons the state mutex).
    #[cfg(test)]
    test_panic_after_acquire: bool,
    /// Test hook: panic while a ring slot is mapped in `with_mapped_mut`.
    #[cfg(test)]
    test_panic_during_ring_copy: bool,
}

/// Word layout of the read-only IQ2/IQ3 lookup table buffer bound at binding 6
/// for the raw IQ shaders (also declared as constants in those shaders):
/// 32 sign-table words, 256+256 IQ2_XXS grid lo/hi words, 512+512 IQ2_XS
/// grid lo/hi words, 1024+1024 IQ2_S grid lo/hi words, 2048+2048 IQ1_S grid
/// lo/hi words (all little-endian u32 pairs of the ggml u64 grids), then 256
/// IQ3_XXS u32 grid words and 512 IQ3_S u32 grid words.
pub(crate) const MOE_RAW_IQ2_SIGNS_OFF: usize = 0;
pub(crate) const MOE_RAW_IQ2_XXS_LO_OFF: usize = 32;
pub(crate) const MOE_RAW_IQ2_XXS_HI_OFF: usize = 288;
pub(crate) const MOE_RAW_IQ2_XS_LO_OFF: usize = 544;
pub(crate) const MOE_RAW_IQ2_XS_HI_OFF: usize = 1056;
pub(crate) const MOE_RAW_IQ2S_LO_OFF: usize = 1568;
pub(crate) const MOE_RAW_IQ2S_HI_OFF: usize = 2592;
pub(crate) const MOE_RAW_IQ1S_LO_OFF: usize = 3616;
pub(crate) const MOE_RAW_IQ1S_HI_OFF: usize = 5664;
pub(crate) const MOE_RAW_IQ3XXS_OFF: usize = 7712;
pub(crate) const MOE_RAW_IQ3S_OFF: usize = 7968;
pub(crate) const MOE_RAW_IQ2_TABLE_WORDS: usize = 8480;
const _: () = assert!(MOE_RAW_TABLES_BYTES == (MOE_RAW_IQ2_TABLE_WORDS as u64) * 4);

fn raw_iq2_table_words() -> Vec<u32> {
    use loki_gguf::quant_tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    };
    let mut words = vec![0u32; MOE_RAW_IQ2_TABLE_WORDS];
    for (i, chunk) in KSIGNS_IQ2XS.chunks(4).enumerate() {
        let mut w = 0u32;
        for (b, &v) in chunk.iter().enumerate() {
            w |= u32::from(v) << (8 * b);
        }
        words[MOE_RAW_IQ2_SIGNS_OFF + i] = w;
    }
    for (i, &v) in IQ2XXS_GRID.iter().enumerate() {
        words[MOE_RAW_IQ2_XXS_LO_OFF + i] = v as u32;
        words[MOE_RAW_IQ2_XXS_HI_OFF + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ2XS_GRID.iter().enumerate() {
        words[MOE_RAW_IQ2_XS_LO_OFF + i] = v as u32;
        words[MOE_RAW_IQ2_XS_HI_OFF + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ2S_GRID.iter().enumerate() {
        words[MOE_RAW_IQ2S_LO_OFF + i] = v as u32;
        words[MOE_RAW_IQ2S_HI_OFF + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ1S_GRID.iter().enumerate() {
        words[MOE_RAW_IQ1S_LO_OFF + i] = v as u32;
        words[MOE_RAW_IQ1S_HI_OFF + i] = (v >> 32) as u32;
    }
    for (i, &v) in IQ3XXS_GRID.iter().enumerate() {
        words[MOE_RAW_IQ3XXS_OFF + i] = v;
    }
    for (i, &v) in IQ3S_GRID.iter().enumerate() {
        words[MOE_RAW_IQ3S_OFF + i] = v;
    }
    words
}

/// Shared MoE state: sharded expert pool, LRU cache, pipelines and source mmap.
pub(crate) struct GpuMoe {
    pub bgl: wgpu::BindGroupLayout,
    pub _layout: wgpu::PipelineLayout,
    /// Separate layout for `moe_route.wgsl`: binding 0 act (read), binding 1
    /// route (read_write), binding 2 dynamic uniform route params.
    pub route_bgl: wgpu::BindGroupLayout,
    pub _route_layout: wgpu::PipelineLayout,
    pub pipelines: MoePipelines,
    pub shards: Vec<wgpu::Buffer>,
    /// Read-only IQ2 grid/sign lookup table words (binding 6 for raw IQ2
    /// shaders; allocated once per shared MoE context).
    pub raw_tables: wgpu::Buffer,
    pub plan: MoeCachePlan,
    pub source: Arc<GgufFile>,
    /// Optional shared host-RAM/disk routed-expert tier (`gpu+disk` MoE
    /// streaming and full-GPU host-RAM expert cache). When present, GPU cache
    /// misses/pinned preloads source exact expert slices through the tier
    /// (host LRU -> NVMe record pack/prefetch ring -> mmap fallback) instead
    /// of always re-slicing the GGUF mmap.
    pub offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    pub state: Mutex<MoeCacheState>,
    pub first_layer: usize,
    pub gpu_layers: usize,
    pub wave_cap: usize,
    #[allow(dead_code)]
    pub wave_cap_uniform: usize,
    pub param_stride: usize,
    pub max_wave_params: usize,
    /// Configured fast-path mode (`Auto` default, `Off` legacy-only).
    pub fast_path: MoeFastPath,
    /// Set once the complete layer-aligned cache is resident/uploaded (never
    /// cleared; poisoned caches fail at `ensure_healthy` first).
    fast_ready: AtomicBool,
    /// True once a layer-pinned partial plan has been eagerly preloaded
    /// (always false for non-partial plans; poisoned caches fail at
    /// `ensure_healthy` first).
    pinned_ready: AtomicBool,
    /// Routed expert-pair hits accounted by fast-path calls (added to
    /// `MoeCacheStats.hits` so `/props` hit counters stay meaningful).
    fast_hits: AtomicU64,
    /// Lock-free throughput counters/timers (host-routed path).
    pub perf: MoePerfAccum,
}

/// Routing-dimension predicate for the device-routed fast path: the WGSL
/// route kernel supports `1 <= n_expert <= 512` and an effective top-k
/// (`min(n_expert_used, n_expert)`) of `1..=64`. `n_expert_used > n_expert` is
/// clamped like host routing; `n_expert_used == 0` is rejected (legacy only).
pub(crate) fn moe_fast_dims_ok(cfg: &ModelConfig) -> bool {
    let n_expert = cfg.n_expert;
    let topk = cfg.n_expert_used.min(n_expert);
    n_expert >= 1
        && n_expert <= MOE_ROUTE_MAX_EXPERTS
        && topk >= 1
        && topk <= n_expert
        && topk <= MOE_ROUTE_MAX_TOPK
}

/// Fill one expert slot (`layout.slot_bytes`) from either the shared
/// host-RAM/disk `ExpertTier` (exact slices from host cache, NVMe pack, or
/// mmap fallback) or directly from the GGUF mmap tensors (legacy path).
#[allow(clippy::too_many_arguments)]
fn fill_expert_slot(
    cfg: &ModelConfig,
    layout: &ExpertSlotLayout,
    source: &GgufFile,
    source_layer: usize,
    expert: usize,
    tier: Option<&crate::expert_tier::ExpertTier>,
    dst: &mut [u8],
) -> Result<(), EngineError> {
    if let Some(tier) = tier {
        let record = tier.get(source_layer, expert)?;
        let slices = ExpertSliceTensors {
            gate: record.gate(),
            up: record.up(),
            down: record.down(),
            gate_ty: record.gate_ty,
            up_ty: record.up_ty,
            down_ty: record.down_ty,
        };
        match layout.storage {
            ExpertStorageMode::Packed(fmt) => {
                pack_expert_slices(cfg, fmt, layout, expert, &slices, dst)
            }
            ExpertStorageMode::Raw(_) => copy_expert_raw_slices(cfg, layout, expert, &slices, dst),
        }
    } else {
        let tensors = expert_tensors(source, source_layer)?;
        match layout.storage {
            ExpertStorageMode::Packed(fmt) => pack_expert(cfg, fmt, layout, expert, &tensors, dst),
            ExpertStorageMode::Raw(_) => copy_expert_raw(cfg, layout, expert, &tensors, dst),
        }
    }
}

impl GpuMoe {
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &ModelConfig,
        storage: ExpertStorageMode,
        gpu_layers: usize,
        cache_budget_bytes: u64,
        source: Arc<GgufFile>,
        fast_path: MoeFastPath,
    ) -> Result<Self, String> {
        Self::new_with_tier(
            device,
            queue,
            cfg,
            storage,
            gpu_layers,
            cache_budget_bytes,
            source,
            fast_path,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_tier(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &ModelConfig,
        storage: ExpertStorageMode,
        gpu_layers: usize,
        cache_budget_bytes: u64,
        source: Arc<GgufFile>,
        fast_path: MoeFastPath,
        offload_tier: Option<Arc<crate::expert_tier::ExpertTier>>,
    ) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 6 {
            return Err(format!(
                "GPU MoE kernels need 6 storage buffers per shader stage, device supports {}",
                limits.max_storage_buffers_per_shader_stage
            ));
        }
        let pool_limits_base = MoePoolLimits {
            max_buffer_size: limits.max_buffer_size,
            max_storage_binding_size: limits.max_storage_buffer_binding_size as u64,
        };
        #[cfg(test)]
        let pool_limits = {
            let mut limits = pool_limits_base;
            let forced_cap = TEST_MOE_SHARD_CAP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
            if forced_cap > 0 {
                let slot_bytes = ExpertSlotLayout::from_storage(cfg, storage)?.slot_bytes;
                let cap_bytes = forced_cap.saturating_mul(slot_bytes);
                limits.max_buffer_size = limits.max_buffer_size.min(cap_bytes);
                limits.max_storage_binding_size = limits.max_storage_binding_size.min(cap_bytes);
            }
            limits
        };
        #[cfg(not(test))]
        let pool_limits = pool_limits_base;
        // Auto mode with supported routing dims may pin a deterministic prefix
        // of GPU layers when the full key space does not fit; `Off` keeps the
        // legacy equal-split plan with no preload/fast prefix.
        let allow_partial_pin = fast_path == MoeFastPath::Auto && moe_fast_dims_ok(cfg);
        let plan = plan_expert_cache_storage_pinned(
            cfg,
            storage,
            gpu_layers,
            cache_budget_bytes,
            pool_limits,
            allow_partial_pin,
        )?;
        let first_layer = cfg.n_layer - gpu_layers;

        let align = limits.min_uniform_buffer_offset_alignment as usize;
        if align == 0 {
            return Err("GPU reports a zero min_uniform_buffer_offset_alignment".to_string());
        }
        if align > crate::planner::MAX_UNIFORM_ALIGNMENT_BYTES {
            return Err(format!(
                "GPU min_uniform_buffer_offset_alignment {align} bytes exceeds the planner's supported bound {} bytes for MoE uniform arenas; reduce alignment/model or use --device cpu",
                crate::planner::MAX_UNIFORM_ALIGNMENT_BYTES
            ));
        }
        let param_stride = align.max(MOE_PARAM_BYTES);
        if param_stride % align != 0 {
            return Err(format!(
                "GPU uniform offset alignment {align} is incompatible with MoE param stride {param_stride}"
            ));
        }
        let uniform_limit = limits.max_uniform_buffer_binding_size as usize;
        // Each binding uses a fixed 64-byte view at a dynamic offset; offset +
        // 64 must stay within max_uniform_buffer_binding_size.
        let (wave_cap_base, wave_cap_uniform) =
            moe_wave_cap_from_uniform(uniform_limit, param_stride, plan.total_slots as usize)?;
        #[cfg(test)]
        let wave_cap = {
            let mut w = wave_cap_base;
            let forced = TEST_WAVE_CAP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
            if forced > 0 {
                w = w.min(forced);
            }
            w.max(1)
        };
        #[cfg(not(test))]
        let wave_cap = wave_cap_base.max(1);
        let max_wave_params = 2 * wave_cap + 1;
        let params_bytes = (param_stride as u64)
            .checked_mul(max_wave_params as u64)
            .ok_or_else(|| "MoE parameter arena size overflow".to_string())?;
        if params_bytes > limits.max_buffer_size {
            return Err(format!(
                "MoE parameter arena needs {params_bytes} bytes, above max buffer size {}",
                limits.max_buffer_size
            ));
        }

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-moe-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(MOE_PARAM_BYTES as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let table_words = raw_iq2_table_words();
        let raw_tables = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-moe-raw-tables"),
            contents: bytemuck::cast_slice(&table_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-moe-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        // Build one shader module per unique source (raw gate/down reuse the
        // same module when both tensors have the same quant type) and derive
        // the single-row, device-routed and Phase 2C-2 multi-row entry
        // pipelines from it: 1..=2 module compilations per context instead of
        // recompiling the same source for every entry pipeline.
        let (gate_up_src, down_src, gate_up_entry, down_entry) = match storage {
            ExpertStorageMode::Packed(fmt) => {
                let (gate_up_src, down_src) = match fmt {
                    GpuWeightFormat::Auto | GpuWeightFormat::F16 => (
                        include_str!("shaders/moe_gate_up_f16.wgsl"),
                        include_str!("shaders/moe_down_f16.wgsl"),
                    ),
                    GpuWeightFormat::F32 => (
                        include_str!("shaders/moe_gate_up_f32.wgsl"),
                        include_str!("shaders/moe_down_f32.wgsl"),
                    ),
                    GpuWeightFormat::Q8_0 => (
                        include_str!("shaders/moe_gate_up_q8.wgsl"),
                        include_str!("shaders/moe_down_q8.wgsl"),
                    ),
                };
                (gate_up_src, down_src, "main", "main")
            }
            ExpertStorageMode::Raw(kind) => (
                raw_shader_source(kind.gate_ty),
                raw_shader_source(kind.down_ty),
                "gate_up",
                "down",
            ),
        };
        let gate_up_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-moe-gate-up"),
            source: wgpu::ShaderSource::Wgsl(gate_up_src.into()),
        });
        let separate_down_module = (down_src != gate_up_src).then(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("loki-moe-down"),
                source: wgpu::ShaderSource::Wgsl(down_src.into()),
            })
        });
        let down_module = separate_down_module.as_ref().unwrap_or(&gate_up_module);
        let make_entry = |module: &wgpu::ShaderModule, label: &'static str, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point,
                compilation_options: Default::default(),
            })
        };
        let gate_up_pipeline = make_entry(&gate_up_module, "loki-moe-gate-up", gate_up_entry);
        let gate_up_dev_pipeline =
            make_entry(&gate_up_module, "loki-moe-gate-up-dev", "gate_up_dev");
        let gate_up_rows_pipeline =
            make_entry(&gate_up_module, "loki-moe-gate-up-rows", "gate_up_rows");
        let down_pipeline = make_entry(down_module, "loki-moe-down", down_entry);
        let down_dev_pipeline = make_entry(down_module, "loki-moe-down-dev", "down_dev");
        let down_rows_pipeline = make_entry(down_module, "loki-moe-down-rows", "down_rows");
        // Route shader writes the route buffer, so it uses its own layout with
        // binding 1 read_write (existing host-path shaders keep read-only
        // binding 1 and their existing bind groups unchanged).
        let route_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-moe-route-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(MOE_PARAM_BYTES as u64),
                    },
                    count: None,
                },
            ],
        });
        let route_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-moe-route-layout"),
            bind_group_layouts: &[&route_bgl],
            push_constant_ranges: &[],
        });
        let pipelines = MoePipelines {
            gate_up: gate_up_pipeline,
            down: down_pipeline,
            gate_up_rows: gate_up_rows_pipeline,
            down_rows: down_rows_pipeline,
            combine: make_pipeline(
                device,
                &layout,
                "loki-moe-combine",
                include_str!("shaders/moe_combine.wgsl"),
            ),
            route: make_pipeline_entry(
                device,
                &route_layout,
                "loki-moe-route",
                include_str!("shaders/moe_route.wgsl"),
                "main",
            ),
            gate_up_dev: gate_up_dev_pipeline,
            down_dev: down_dev_pipeline,
        };

        let mut shards = Vec::with_capacity(plan.shards as usize);
        let slot_bytes = plan.layout.slot_bytes;
        for shard_idx in 0..plan.shards {
            let bytes = plan.shard_byte_size(shard_idx);
            shards.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-moe-expert-pool"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let mut cache = ExpertCache::new(plan.clone());
        let mut pack_scratch = vec![0u8; slot_bytes as usize];
        // Eagerly preload the pinned layer prefix into its dedicated static
        // slots so pinned layers are device-routed from token 0 (no lazy
        // per-layer readiness, no history-dependent dispatch transitions).
        // Reuses the pool buffers and pack scratch: no extra GPU allocations.
        // Startup cost is timed and reported via `MoePerfStats::preload_*`.
        let mut preload_ns = 0u64;
        let mut preload_slots = 0u64;
        let mut preload_bytes = 0u64;
        if plan.is_partial_pinned() {
            let t_preload = std::time::Instant::now();
            let misses = cache
                .preload_pinned()
                .map_err(|e| format!("MoE pinned expert preload failed: {e}"))?;
            let slot_count = misses.len() as u64;
            let mut idx = 0usize;
            while idx < misses.len() {
                let pinned_layer = misses[idx].key / plan.n_expert;
                let source_layer = first_layer + pinned_layer as usize;
                let mut end = idx + 1;
                while end < misses.len() && misses[end].key / plan.n_expert == pinned_layer {
                    end += 1;
                }
                if let Some(tier) = offload_tier.as_deref() {
                    let experts: Vec<u32> = misses[idx..end]
                        .iter()
                        .map(|m| m.key % plan.n_expert)
                        .collect();
                    tier.prefetch(source_layer, &experts).map_err(|e| {
                        format!("MoE pinned expert preload failed (layer {source_layer}): {e}")
                    })?;
                }
                for miss in &misses[idx..end] {
                    let expert = (miss.key % plan.n_expert) as usize;
                    fill_expert_slot(
                        cfg,
                        &plan.layout,
                        &source,
                        source_layer,
                        expert,
                        offload_tier.as_deref(),
                        &mut pack_scratch,
                    )
                    .map_err(|err| {
                        format!(
                            "MoE pinned expert preload failed (layer {source_layer} expert {expert}): {err}"
                        )
                    })?;
                    #[cfg(test)]
                    if let Some(msg) = take_test_preload_failure() {
                        return Err(format!(
                            "MoE pinned expert preload failed (layer {source_layer} expert {expert}): {msg}"
                        ));
                    }
                    let shard = shards.get(miss.shard as usize).ok_or_else(|| {
                        format!(
                            "MoE pinned expert preload failed (layer {source_layer} expert {expert}): shard {} missing",
                            miss.shard
                        )
                    })?;
                    queue.write_buffer(shard, u64::from(miss.local) * slot_bytes, &pack_scratch);
                    cache.note_upload(slot_bytes);
                }
                idx = end;
            }
            preload_ns = elapsed_ns(Some(t_preload)).unwrap_or(0);
            preload_slots = slot_count;
            preload_bytes = slot_count.saturating_mul(slot_bytes);
        }
        let pinned_ready = plan.is_partial_pinned();
        let ring_enabled = !upload_ring_disabled();
        #[cfg(test)]
        let ring_slots = {
            let forced = TEST_UPLOAD_RING_SLOTS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
            if forced > 0 {
                (plan.upload_ring_slots as usize)
                    .min(forced as usize)
                    .max(1)
            } else {
                plan.upload_ring_slots as usize
            }
        };
        #[cfg(not(test))]
        let ring_slots = plan.upload_ring_slots as usize;
        let upload_ring = if ring_enabled {
            match MoeUploadRing::new(device, slot_bytes as usize, ring_slots.max(1)) {
                Ok(ring) => Some(ring),
                Err(_) => None,
            }
        } else {
            None
        };
        let perf = MoePerfAccum::default();
        perf.note_preload(preload_ns, preload_slots, preload_bytes);
        Ok(Self {
            bgl,
            _layout: layout,
            route_bgl,
            _route_layout: route_layout,
            pipelines,
            shards,
            raw_tables,
            plan,
            source,
            offload_tier,
            state: Mutex::new(MoeCacheState {
                experts: cache,
                pack_scratch,
                upload_ring,
                poisoned: None,
                #[cfg(test)]
                test_fail_pack: None,
                #[cfg(test)]
                test_fail_copy: None,
                #[cfg(test)]
                test_fail_copy_skip: 0,
                #[cfg(test)]
                test_fail_after_acquire: None,
                #[cfg(test)]
                test_fail_before_compute_submit: None,
                #[cfg(test)]
                test_fail_before_compute_submit_skip: 0,
                #[cfg(test)]
                test_panic_after_acquire: false,
                #[cfg(test)]
                test_panic_during_ring_copy: false,
            }),
            first_layer,
            gpu_layers,
            wave_cap,
            wave_cap_uniform,
            param_stride,
            max_wave_params,
            fast_path,
            fast_ready: AtomicBool::new(false),
            pinned_ready: AtomicBool::new(pinned_ready),
            fast_hits: AtomicU64::new(0),
            perf,
        })
    }

    pub(crate) fn stats(&self) -> MoeCacheStats {
        let state = lock_moe_state(&self.state);
        let mut stats = state.experts.stats();
        // Report the actually allocated ring, not the planner's budgeted
        // reserve: disabled/failed ring creation allocates 0 slots/bytes.
        let (ring_slots, ring_bytes) = match state.upload_ring.as_ref() {
            Some(ring) => {
                let slots = u32::try_from(ring.slots()).unwrap_or(u32::MAX);
                let bytes = (ring.slots() as u64).saturating_mul(ring.slot_bytes() as u64);
                (slots, bytes)
            }
            None => (0, 0),
        };
        stats.upload_ring_slots = Some(ring_slots);
        stats.upload_ring_bytes = Some(ring_bytes);
        if let Some(err) = &state.poisoned {
            stats.poisoned = Some(err.clone());
        }
        // Routed expert-pair hits from device-routed fast calls are counted in
        // a lock-free atomic and folded into the cache hit counter.
        stats.hits = stats
            .hits
            .saturating_add(self.fast_hits.load(Ordering::Relaxed));
        stats
    }

    /// Whether this context may ever take a device-routed fast path for
    /// `cfg`: Auto mode, routing dimensions within the WGSL kernel limits
    /// (<=512 experts, <=64 effective top-k, at least one expert selected),
    /// and either a complete layer-aligned plan (one block per GPU layer) or a
    /// layer-pinned partial plan (one block per pinned prefix layer, including
    /// a complete keyspace that failed layer alignment but is partial-pinnable).
    /// Shared by `fast_enabled`, `fast_prefix_layers` and
    /// `mark_fast_ready_if_complete` so readiness is never published for an
    /// ineligible model.
    fn fast_plan_eligible(&self, cfg: &ModelConfig) -> bool {
        self.fast_path == MoeFastPath::Auto
            && moe_fast_dims_ok(cfg)
            && self.gpu_layers >= 1
            && self.plan.layer_blocks.len() == self.plan.pinned_layers as usize
            && ((self.plan.layer_aligned && self.plan.layer_blocks.len() == self.gpu_layers)
                || self.plan.is_partial_pinned())
    }

    /// Whether the complete device-routed fast path may run for all layers:
    /// shared `fast_plan_eligible` conditions, a complete layer-aligned plan,
    /// plus `fast_ready` (set under the cache lock once the layer-aligned
    /// cache is complete).
    pub(crate) fn fast_enabled(&self, cfg: &ModelConfig) -> bool {
        self.fast_plan_eligible(cfg)
            && self.plan.layer_aligned
            && self.fast_ready.load(Ordering::Acquire)
    }

    /// Number of leading GPU layers that may run on the device-routed fast
    /// path: `0` when ineligible; `gpu_layers` for a complete layer-aligned
    /// plan once `fast_ready`; `pinned_layers` for a partial pinned plan once
    /// its eager preload succeeded (`pinned_ready`).
    pub(crate) fn fast_prefix_layers(&self, cfg: &ModelConfig) -> usize {
        if !self.fast_plan_eligible(cfg) {
            return 0;
        }
        if self.plan.layer_aligned {
            if self.fast_ready.load(Ordering::Acquire) {
                self.gpu_layers
            } else {
                0
            }
        } else if self.plan.is_partial_pinned() && self.pinned_ready.load(Ordering::Acquire) {
            self.plan.pinned_layers as usize
        } else {
            0
        }
    }

    /// Wave cap for host-routed legacy FFN waves: complete layer-aligned plans
    /// may use every slot, while any other plan is capped to its dynamic slot
    /// count (partial pinned plans keep static slots out of legacy waves and
    /// must leave at least one evictable slot per wave).
    pub(crate) fn legacy_wave_cap(&self) -> usize {
        self.plan.legacy_wave_cap(self.wave_cap)
    }

    /// Publish fast readiness after a legacy wave has made a layer-aligned
    /// cache complete (called while holding the cache lock after the final
    /// uploads/submit for that wave). Uses the same eligibility predicate as
    /// `fast_enabled` plus `layer_aligned`, so partial pinned plans and
    /// unsupported routing dimensions never set `fast_ready`.
    pub(crate) fn mark_fast_ready_if_complete(&self, cache: &ExpertCache, cfg: &ModelConfig) {
        if self.fast_plan_eligible(cfg) && self.plan.layer_aligned && cache.is_complete() {
            self.fast_ready.store(true, Ordering::Release);
        }
    }

    /// Account routed expert-pair hits from a fast-path call.
    pub(crate) fn note_fast_hits(&self, n: u64) {
        if n != 0 {
            self.fast_hits.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn fast_ready(&self) -> bool {
        self.fast_ready.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn pinned_ready(&self) -> bool {
        self.pinned_ready.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_test_poisoned(&self, msg: &str) {
        let mut state = lock_moe_state(&self.state);
        state.poisoned = Some(msg.to_string());
    }

    /// Fail-stop barrier: a poisoned cache must reject MoE work before any GPU
    /// command encoding/queue submission or KV mutation.
    pub(crate) fn ensure_healthy(&self) -> Result<(), EngineError> {
        let state = lock_moe_state(&self.state);
        if let Some(err) = &state.poisoned {
            return Err(EngineError::Inference(format!(
                "MoE expert cache is poisoned (fail-stop): {err}"
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_test_pack_failure(&self, msg: Option<String>) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_pack = msg;
    }

    #[cfg(test)]
    pub(crate) fn clear_test_pack_failure(&self) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_pack = None;
    }

    #[cfg(test)]
    pub(crate) fn set_test_copy_failure(&self, msg: Option<String>) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_copy = msg;
        state.test_fail_copy_skip = 0;
    }

    #[cfg(test)]
    pub(crate) fn set_test_copy_failure_after(&self, skip: usize, msg: String) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_copy = Some(msg);
        state.test_fail_copy_skip = skip;
    }

    #[cfg(test)]
    pub(crate) fn clear_test_copy_failure(&self) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_copy = None;
        state.test_fail_copy_skip = 0;
    }

    #[cfg(test)]
    pub(crate) fn set_test_fail_after_acquire(&self, msg: Option<String>) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_after_acquire = msg;
    }

    #[cfg(test)]
    pub(crate) fn set_test_fail_before_compute_submit(&self, msg: Option<String>) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_before_compute_submit = msg;
        state.test_fail_before_compute_submit_skip = 0;
    }

    #[cfg(test)]
    pub(crate) fn set_test_fail_before_compute_submit_after(&self, skip: usize, msg: String) {
        let mut state = lock_moe_state(&self.state);
        state.test_fail_before_compute_submit = Some(msg);
        state.test_fail_before_compute_submit_skip = skip;
    }

    #[cfg(test)]
    pub(crate) fn set_test_panic_after_acquire(&self, yes: bool) {
        let mut state = lock_moe_state(&self.state);
        state.test_panic_after_acquire = yes;
    }

    #[cfg(test)]
    pub(crate) fn set_test_panic_during_ring_copy(&self, yes: bool) {
        let mut state = lock_moe_state(&self.state);
        state.test_panic_during_ring_copy = yes;
    }
}

/// Compute the per-wave expert-group cap from the device's uniform-buffer
/// binding limit and alignment-padded parameter stride.
///
/// Every group in a wave needs two 64-byte parameter blocks (gate_up + down)
/// and the last wave additionally needs one combine block, so with
/// `max_params = floor((uniform_limit - 64) / stride) + 1` dynamic-offset
/// blocks fitting the binding limit, `wave_cap_uniform = (max_params - 1) / 2`.
/// The returned cap is also limited by `total_slots` and
/// [`MOE_WAVE_GROUP_CAP`].
pub(crate) fn moe_wave_cap_from_uniform(
    uniform_limit: usize,
    param_stride: usize,
    total_slots: usize,
) -> Result<(usize, usize), String> {
    if uniform_limit < MOE_PARAM_BYTES {
        return Err(format!(
            "GPU max uniform buffer binding size {uniform_limit} is too small for MoE parameters ({MOE_PARAM_BYTES} bytes)"
        ));
    }
    let max_params = (uniform_limit - MOE_PARAM_BYTES) / param_stride + 1;
    if max_params < 3 {
        return Err(format!(
            "GPU uniform buffer binding limit {uniform_limit} fits only {max_params} MoE parameter blocks (need >= 3); reduce expert width or use --device cpu"
        ));
    }
    let wave_cap_uniform = ((max_params - 1) / 2).max(1);
    let wave_cap = wave_cap_uniform
        .min(total_slots.max(1))
        .min(MOE_WAVE_GROUP_CAP)
        .max(1);
    Ok((wave_cap, wave_cap_uniform))
}

/// Grid dimensions for a layer's expert kernels (raw: 8 rows/workgroup;
/// packed: one row/workgroup).
pub(crate) fn moe_expert_grids(
    layout: &crate::moe_cache::ExpertSlotLayout,
    cfg: &ModelConfig,
) -> (u32, u32, u32, u32) {
    let ffe = cfg.n_ff_expert;
    let e = cfg.n_embd;
    match layout.storage {
        ExpertStorageMode::Raw(_) => {
            let (gx, gy) = super::row_grid(ffe.div_ceil(8));
            let (dx, dy) = super::row_grid(e.div_ceil(8));
            (gx, gy, dx, dy)
        }
        ExpertStorageMode::Packed(_) => {
            let (gx, gy) = super::row_grid(ffe);
            let (dx, dy) = super::row_grid(e);
            (gx, gy, dx, dy)
        }
    }
}

/// Number of `MOE_ROW_TILE`-sized weight passes needed for a legacy batch
/// expert group of `pair_len` pairs (`ceil(pair_len / MOE_ROW_TILE)`, >= 1).
pub(crate) fn moe_row_tiles(pair_len: u32) -> u32 {
    pair_len.div_ceil(MOE_ROW_TILE).max(1)
}

/// Whether the test-only multi-row override forces the single-row batch
/// entries (always false outside `cfg(test)`).
fn multi_row_test_disabled() -> bool {
    #[cfg(test)]
    {
        TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Per-runner MoE scratch buffers and per-shard bind groups.
pub(crate) struct MoeRunnerState {
    pub route: wgpu::Buffer,
    /// Keepalive handles; bind groups reference these buffers.
    pub _moe_act: wgpu::Buffer,
    pub _moe_tmp: wgpu::Buffer,
    pub params: wgpu::Buffer,
    /// Phase 2B-2 fast-path uniform buffer: `[route, per-layer 5 blocks]`.
    pub fast_params: wgpu::Buffer,
    pub router_staging: wgpu::Buffer,
    pub pairs_cap: u32,
    pub decode_bgs: Vec<wgpu::BindGroup>,
    pub batch_bgs: Vec<wgpu::BindGroup>,
    /// Fast-path dev/combine bind groups pointing at `fast_params`.
    pub fast_decode_bgs: Vec<wgpu::BindGroup>,
    pub fast_batch_bgs: Vec<wgpu::BindGroup>,
    /// Route-kernel bind group for solo / batch activation buffers.
    pub route_decode_bg: wgpu::BindGroup,
    pub route_batch_bg: Option<wgpu::BindGroup>,
    pub route_scratch: Vec<u32>,
    pub params_scratch: Vec<u8>,
    /// Reused per-wave expert key buffer (length `wave_cap`).
    pub keys_scratch: Vec<u32>,
}

impl MoeRunnerState {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &ModelConfig,
        moe: &GpuMoe,
        act: &wgpu::Buffer,
        act_layout: &super::ActLayout,
        batch: Option<&super::BatchRunner>,
    ) -> Result<Self, String> {
        let topk = cfg.n_expert_used.min(cfg.n_expert).max(1);
        let pairs_cap_u64 = (BATCH_MAX as u64)
            .checked_mul(topk as u64)
            .ok_or_else(|| "MoE pairs capacity overflow".to_string())?;
        let pairs_cap = u32::try_from(pairs_cap_u64)
            .map_err(|_| "MoE pairs capacity exceeds 32-bit indexing".to_string())?;
        let limits = device.limits();
        let max_storage = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        // 4 route sections: experts (pair index), pair_of (identity), weights
        // bits, token_ids (Phase 2B-2 device routing; host path writes the
        // first 3 sections as before).
        let route_bytes = pairs_cap_u64 * 4 * 4;
        let moe_act_bytes = pairs_cap_u64 * cfg.n_ff_expert as u64 * 4;
        let moe_tmp_bytes = pairs_cap_u64 * cfg.n_embd as u64 * 4;
        let router_bytes = (BATCH_MAX as u64) * cfg.n_expert as u64 * 4;
        let params_bytes = (moe.param_stride as u64) * (moe.max_wave_params as u64);
        let fast_param_blocks = 1u64 + 5u64.saturating_mul(moe.gpu_layers as u64);
        let fast_params_bytes = fast_param_blocks
            .checked_mul(moe.param_stride as u64)
            .ok_or_else(|| "MoE fast-path parameter buffer size overflow".to_string())?;
        let check_storage = |bytes: u64, what: &str| -> Result<(), String> {
            if bytes > max_storage {
                return Err(format!(
                    "MoE runner {what} buffer needs {bytes} bytes, above GPU storage-buffer limit {max_storage}; use --device cpu or a smaller chunk/expert width"
                ));
            }
            Ok(())
        };
        check_storage(route_bytes, "route")?;
        check_storage(moe_act_bytes, "expert activation")?;
        check_storage(moe_tmp_bytes, "expert output")?;
        if router_bytes > limits.max_buffer_size {
            return Err(format!(
                "MoE router staging buffer needs {router_bytes} bytes, above GPU max buffer size {}",
                limits.max_buffer_size
            ));
        }
        if params_bytes > limits.max_buffer_size {
            return Err(format!(
                "MoE parameter arena needs {params_bytes} bytes, above GPU max buffer size {}",
                limits.max_buffer_size
            ));
        }
        if fast_params_bytes > limits.max_buffer_size {
            return Err(format!(
                "MoE fast-path parameter buffer needs {fast_params_bytes} bytes, above GPU max buffer size {}",
                limits.max_buffer_size
            ));
        }
        let storage = wgpu::BufferUsages::STORAGE;
        let route = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-route"),
            size: route_bytes,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let moe_act = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-act"),
            size: moe_act_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let moe_tmp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-tmp"),
            size: moe_tmp_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-params"),
            size: params_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fast_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-fast-params"),
            size: fast_params_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let router_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-router-staging"),
            size: router_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Static fast-path uniform blocks (route block 0 is rewritten per call).
        // Per layer: [gate_up solo, down shared, gate_up batch, combine solo,
        // combine batch]. Filled only for pinned layers (all GPU layers for a
        // complete layer-aligned plan, the pinned prefix 0..P for a partial
        // plan); legacy/ineligible plans leave the blocks zero and never enter
        // the fast path.
        let stride = moe.param_stride;
        let mut fast_bytes = vec![0u8; fast_params_bytes as usize];
        if moe.plan.pinned_layers > 0
            && moe.plan.layer_blocks.len() == moe.plan.pinned_layers as usize
            && moe.plan.pinned_layers as usize <= moe.gpu_layers
        {
            let layout = moe.plan.layout;
            let e = cfg.n_embd as u32;
            let ffe = cfg.n_ff_expert as u32;
            let fast_topk = cfg.n_expert_used.min(cfg.n_expert) as u32;
            let down_mat_off = layout
                .gate_words
                .checked_add(layout.up_words)
                .ok_or_else(|| "MoE down matrix offset overflow".to_string())?;
            let mut put = |block: usize, bytes: &[u8]| -> Result<(), String> {
                let off = block
                    .checked_mul(stride)
                    .ok_or_else(|| "MoE fast-path param offset overflow".to_string())?;
                let end = off
                    .checked_add(bytes.len())
                    .ok_or_else(|| "MoE fast-path param offset overflow".to_string())?;
                if end > fast_bytes.len() {
                    return Err("MoE fast-path param block out of range".to_string());
                }
                fast_bytes[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            };
            let batch_norm = batch.map(|b| b.layout.norm).unwrap_or(act_layout.norm);
            let batch_ffn_out = batch
                .map(|b| b.layout.ffn_out)
                .unwrap_or(act_layout.ffn_out);
            for l in 0..moe.plan.layer_blocks.len() {
                let block = moe.plan.layer_blocks[l];
                let layer_base_word = block
                    .local_base
                    .checked_mul(layout.slot_words)
                    .ok_or_else(|| "MoE layer block base offset overflow".to_string())?;
                let base = 1 + 5 * l;
                put(
                    base,
                    bytemuck::bytes_of(&MoeDevParams::new(
                        ffe,
                        e,
                        act_layout.norm,
                        0,
                        0,
                        layout.slot_words,
                        layer_base_word,
                        0,
                        layout.row_words_embd,
                        fast_topk,
                    )),
                )?;
                put(
                    base + 1,
                    bytemuck::bytes_of(&MoeDevParams::new(
                        e,
                        ffe,
                        0,
                        0,
                        0,
                        layout.slot_words,
                        layer_base_word,
                        down_mat_off,
                        layout.row_words_ff,
                        fast_topk,
                    )),
                )?;
                put(
                    base + 2,
                    bytemuck::bytes_of(&MoeDevParams::new(
                        ffe,
                        e,
                        batch_norm,
                        0,
                        0,
                        layout.slot_words,
                        layer_base_word,
                        0,
                        layout.row_words_embd,
                        fast_topk,
                    )),
                )?;
                put(
                    base + 3,
                    bytemuck::bytes_of(&MoeCombineParams::new(
                        e,
                        act_layout.ffn_out,
                        fast_topk,
                        BATCH_MAX as u32,
                        pairs_cap,
                        2 * pairs_cap,
                    )),
                )?;
                put(
                    base + 4,
                    bytemuck::bytes_of(&MoeCombineParams::new(
                        e,
                        batch_ffn_out,
                        fast_topk,
                        BATCH_MAX as u32,
                        pairs_cap,
                        2 * pairs_cap,
                    )),
                )?;
            }
        }
        queue.write_buffer(&fast_params, 0, &fast_bytes);

        let make_bgs = |act_buf: &wgpu::Buffer| -> Vec<wgpu::BindGroup> {
            moe.shards
                .iter()
                .map(|shard| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("loki-moe-op"),
                        layout: &moe.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: act_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: route.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &params,
                                    offset: 0,
                                    size: NonZeroU64::new(MOE_PARAM_BYTES as u64),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: shard.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: moe_act.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: moe_tmp.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: moe.raw_tables.as_entire_binding(),
                            },
                        ],
                    })
                })
                .collect()
        };
        let make_fast_bgs = |act_buf: &wgpu::Buffer| -> Vec<wgpu::BindGroup> {
            moe.shards
                .iter()
                .map(|shard| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("loki-moe-fast-op"),
                        layout: &moe.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: act_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: route.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &fast_params,
                                    offset: 0,
                                    size: NonZeroU64::new(MOE_PARAM_BYTES as u64),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: shard.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: moe_act.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: moe_tmp.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: moe.raw_tables.as_entire_binding(),
                            },
                        ],
                    })
                })
                .collect()
        };
        let make_route_bg = |act_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-moe-route-bg"),
                layout: &moe.route_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: act_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: route.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &fast_params,
                            offset: 0,
                            size: NonZeroU64::new(MOE_PARAM_BYTES as u64),
                        }),
                    },
                ],
            })
        };
        let decode_bgs = make_bgs(act);
        let fast_decode_bgs = make_fast_bgs(act);
        let route_decode_bg = make_route_bg(act);
        let (batch_bgs, fast_batch_bgs, route_batch_bg) = match batch {
            Some(b) => (
                make_bgs(&b.act),
                make_fast_bgs(&b.act),
                Some(make_route_bg(&b.act)),
            ),
            None => (Vec::new(), Vec::new(), None),
        };
        Ok(Self {
            route,
            _moe_act: moe_act,
            _moe_tmp: moe_tmp,
            params,
            fast_params,
            router_staging,
            pairs_cap,
            decode_bgs,
            batch_bgs,
            fast_decode_bgs,
            fast_batch_bgs,
            route_decode_bg,
            route_batch_bg,
            route_scratch: vec![0u32; 3 * pairs_cap as usize],
            params_scratch: vec![0u8; params_bytes as usize],
            keys_scratch: vec![0u32; moe.wave_cap.max(1)],
        })
    }
}

impl GpuShared {
    /// Snapshot of the GPU MoE expert-cache statistics, if this engine runs
    /// GPU MoE. Includes a `poisoned` error message after a pack failure.
    pub(crate) fn moe_cache_stats(&self) -> Option<MoeCacheStats> {
        self.moe.as_ref().map(|moe| moe.stats())
    }

    /// Snapshot of GPU MoE throughput counters and (when profiling is enabled)
    /// host-stage timers, if this engine runs GPU MoE.
    pub(crate) fn moe_perf_stats(&self) -> Option<MoePerfStats> {
        self.moe.as_ref().map(|moe| moe.perf.snapshot())
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_pack_failure(&self, msg: Option<String>) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_pack_failure(msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn clear_test_moe_pack_failure(&self) {
        if let Some(moe) = self.moe.as_ref() {
            moe.clear_test_pack_failure();
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_copy_failure(&self, msg: Option<String>) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_copy_failure(msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn clear_test_moe_copy_failure(&self) {
        if let Some(moe) = self.moe.as_ref() {
            moe.clear_test_copy_failure();
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_copy_failure_after(&self, skip: usize, msg: String) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_copy_failure_after(skip, msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_fail_after_acquire(&self, msg: Option<String>) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_fail_after_acquire(msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_fail_before_compute_submit(&self, msg: Option<String>) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_fail_before_compute_submit(msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_fail_before_compute_submit_after(
        &self,
        skip: usize,
        msg: String,
    ) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_fail_before_compute_submit_after(skip, msg);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_panic_after_acquire(&self, yes: bool) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_panic_after_acquire(yes);
                true
            }
            None => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_moe_panic_during_ring_copy(&self, yes: bool) -> bool {
        match self.moe.as_ref() {
            Some(moe) => {
                moe.set_test_panic_during_ring_copy(yes);
                true
            }
            None => false,
        }
    }
}

impl GpuRunner {
    /// Read `tokens * n_expert` router logits copied into this runner's router
    /// staging buffer.
    pub(crate) fn read_moe_router_logits(&self, tokens: usize) -> Result<Vec<f32>, EngineError> {
        let n_expert = self.shared.cfg.n_expert;
        let floats = tokens
            .checked_mul(n_expert)
            .ok_or_else(|| EngineError::Inference("MoE router readback size overflow".into()))?;
        let bytes = floats.checked_mul(4).ok_or_else(|| {
            EngineError::Inference("MoE router readback byte size overflow".into())
        })? as u64;
        let moe = self
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU runner has no MoE state".into()))?;
        if bytes > moe.router_staging.size() {
            return Err(EngineError::Inference(format!(
                "MoE router readback of {bytes} bytes exceeds staging buffer {}",
                moe.router_staging.size()
            )));
        }
        let (tx, rx) = mpsc::channel();
        moe.router_staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| EngineError::Inference("GPU MoE router map callback dropped".into()))?;
        res.map_err(|e| EngineError::Inference(format!("GPU MoE router map failed: {e}")))?;
        let mut out = vec![0f32; floats];
        {
            let _unmap = ReadbackUnmap {
                buffer: &moe.router_staging,
            };
            let slice = moe.router_staging.slice(..bytes);
            let data = slice.get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&data[..bytes as usize]));
        }
        Ok(out)
    }

    /// Device-routed fast solo decode: one encoder/submit for all layers
    /// (embed/pre -> attention+router -> route -> gate_up_dev -> down_dev ->
    /// combine per layer -> final post/head/logits copy). Requires a complete
    /// layer-aligned cache (`fast_enabled`) and no cache lock per layer.
    fn forward_moe_fast(
        &mut self,
        shared: &Arc<GpuShared>,
        token: u32,
        pos: usize,
        need_logits: bool,
        from_hidden: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let parts = self.attention_parts(pos);
        let cfg = &shared.cfg;
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let n_vocab = cfg.n_vocab;
        let topk = cfg.n_expert_used.min(n_expert);
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        let num_layers = shared.num_layers;
        if num_layers == 0
            || num_layers != shared_moe.gpu_layers
            || topk == 0
            || topk > 64
            || n_expert > 512
        {
            return Err(EngineError::Inference(
                "MoE fast path called with unsupported routing/layer dimensions".into(),
            ));
        }
        if let Some(hidden) = from_hidden {
            if hidden.len() != n_embd {
                return Err(EngineError::Inference(format!(
                    "hidden state length {} does not match embedding width {n_embd}",
                    hidden.len()
                )));
            }
            self.write_state(pos, 0);
            shared.queue.write_buffer(
                &self.act,
                shared.act_layout.x as u64 * 4,
                bytemuck::cast_slice(hidden),
            );
        } else {
            self.write_state(pos, token);
        }
        let stride = shared_moe.param_stride as u32;
        let (gu_gx, gu_gy, dn_gx, dn_gy) = moe_expert_grids(&shared_moe.plan.layout, cfg);
        let pairs = topk as u32;
        let (moe_runner, mut encoder) = {
            let moe_runner = self.moe.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no MoE expert state".into())
            })?;
            let route_params = MoeRouteParams::new(
                n_expert as u32,
                topk as u32,
                1,
                shared.act_layout.router,
                moe_runner.pairs_cap,
                0,
                moe_runner.pairs_cap,
                moe_runner.pairs_cap * 2,
                moe_runner.pairs_cap * 3,
            );
            shared.queue.write_buffer(
                &moe_runner.fast_params,
                0,
                bytemuck::bytes_of(&route_params),
            );
            let encoder = shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-moe-fast-decode"),
                });
            (moe_runner, encoder)
        };
        if from_hidden.is_none() {
            if let Some(embed) = &self.embed_step {
                Self::encode_step(&mut encoder, shared, embed, parts);
            }
        }
        // Initial norm (pre_steps) runs for both token and hidden-state input,
        // matching the legacy solo path.
        for step in &self.pre_steps {
            Self::encode_step(&mut encoder, shared, step, parts);
        }
        for idx in 0..num_layers {
            if idx > 0 {
                if let Some(post) = self.post_steps.get(idx - 1) {
                    Self::encode_step(&mut encoder, shared, post, parts);
                }
            }
            for step in &self.layer_steps[idx] {
                Self::encode_step(&mut encoder, shared, step, parts);
            }
            let shard = shared_moe
                .plan
                .layer_blocks
                .get(idx)
                .ok_or_else(|| {
                    EngineError::Inference(format!("MoE fast layer block {idx} missing"))
                })?
                .shard as usize;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-route"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.route);
                pass.set_bind_group(0, &moe_runner.route_decode_bg, &[0]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let dev_bg = moe_runner.fast_decode_bgs.get(shard).ok_or_else(|| {
                EngineError::Inference(format!("MoE fast bind group {shard} missing"))
            })?;
            let gate_off = (1 + 5 * idx) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-gate-up"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.gate_up_dev);
                pass.set_bind_group(0, dev_bg, &[gate_off]);
                pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), pairs.max(1));
            }
            let down_off = (1 + 5 * idx + 1) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-down"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.down_dev);
                pass.set_bind_group(0, dev_bg, &[down_off]);
                pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), pairs.max(1));
            }
            let combine_off = (1 + 5 * idx + 3) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-combine"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.combine);
                pass.set_bind_group(0, dev_bg, &[combine_off]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        if let Some(post) = self.post_steps.last() {
            Self::encode_step(&mut encoder, shared, post, parts);
        }
        if need_logits {
            for step in &self.out_steps {
                Self::encode_step(&mut encoder, shared, step, parts);
            }
            encoder.copy_buffer_to_buffer(
                &self.act,
                shared.act_layout.logits as u64 * 4,
                &self.staging,
                0,
                (n_vocab * 4) as u64,
            );
        }
        shared.queue.submit(Some(encoder.finish()));
        let perf = &shared_moe.perf;
        perf.note_fast_call(num_layers as u64);
        perf.note_fast_submit();
        shared_moe.note_fast_hits(num_layers as u64 * topk as u64);
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                self.pos = pos;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Layer-pinned partial fast solo decode: the pinned prefix layers
    /// `0..fast_layers` run device-routed (route + gate_up_dev/down_dev +
    /// combine, zero host syncs, no cache lock) in one encoder together with
    /// the attention/router passes of the first legacy layer; the remaining
    /// layers `fast_layers..num_layers` run the unchanged host-routed legacy
    /// loop. Works identically for full-GPU and hybrid (`from_hidden`) calls.
    #[allow(clippy::too_many_arguments)]
    fn forward_moe_mixed(
        &mut self,
        shared: &Arc<GpuShared>,
        fast_layers: usize,
        token: u32,
        pos: usize,
        need_logits: bool,
        from_hidden: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let parts = self.attention_parts(pos);
        let cfg = &shared.cfg;
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let n_vocab = cfg.n_vocab;
        let topk = cfg.n_expert_used.min(n_expert);
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        let num_layers = shared.num_layers;
        if num_layers == 0
            || num_layers != shared_moe.gpu_layers
            || fast_layers == 0
            || fast_layers >= num_layers
            || fast_layers != shared_moe.plan.pinned_layers as usize
            || topk == 0
            || topk > 64
            || n_expert > 512
        {
            return Err(EngineError::Inference(
                "MoE mixed fast path called with unsupported routing/layer dimensions".into(),
            ));
        }
        if let Some(hidden) = from_hidden {
            if hidden.len() != n_embd {
                return Err(EngineError::Inference(format!(
                    "hidden state length {} does not match embedding width {n_embd}",
                    hidden.len()
                )));
            }
            self.write_state(pos, 0);
            shared.queue.write_buffer(
                &self.act,
                shared.act_layout.x as u64 * 4,
                bytemuck::cast_slice(hidden),
            );
        } else {
            self.write_state(pos, token);
        }
        let stride = shared_moe.param_stride as u32;
        let (gu_gx, gu_gy, dn_gx, dn_gy) = moe_expert_grids(&shared_moe.plan.layout, cfg);
        let pairs = topk as u32;
        let profile = moe_profile_enabled();
        let perf = &shared_moe.perf;
        {
            let moe_runner = self.moe.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no MoE expert state".into())
            })?;
            let route_params = MoeRouteParams::new(
                n_expert as u32,
                topk as u32,
                1,
                shared.act_layout.router,
                moe_runner.pairs_cap,
                0,
                moe_runner.pairs_cap,
                moe_runner.pairs_cap * 2,
                moe_runner.pairs_cap * 3,
            );
            shared.queue.write_buffer(
                &moe_runner.fast_params,
                0,
                bytemuck::bytes_of(&route_params),
            );
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-mixed-decode"),
                    });
            if from_hidden.is_none() {
                if let Some(embed) = &self.embed_step {
                    Self::encode_step(&mut encoder, shared, embed, parts);
                }
            }
            for step in &self.pre_steps {
                Self::encode_step(&mut encoder, shared, step, parts);
            }
            for idx in 0..fast_layers {
                if idx > 0 {
                    if let Some(post) = self.post_steps.get(idx - 1) {
                        Self::encode_step(&mut encoder, shared, post, parts);
                    }
                }
                for step in &self.layer_steps[idx] {
                    Self::encode_step(&mut encoder, shared, step, parts);
                }
                let shard = shared_moe
                    .plan
                    .layer_blocks
                    .get(idx)
                    .ok_or_else(|| {
                        EngineError::Inference(format!("MoE fast layer block {idx} missing"))
                    })?
                    .shard as usize;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-route"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.route);
                    pass.set_bind_group(0, &moe_runner.route_decode_bg, &[0]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let dev_bg = moe_runner.fast_decode_bgs.get(shard).ok_or_else(|| {
                    EngineError::Inference(format!("MoE fast bind group {shard} missing"))
                })?;
                let gate_off = (1 + 5 * idx) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-gate-up"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.gate_up_dev);
                    pass.set_bind_group(0, dev_bg, &[gate_off]);
                    pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), pairs.max(1));
                }
                let down_off = (1 + 5 * idx + 1) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-down"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.down_dev);
                    pass.set_bind_group(0, dev_bg, &[down_off]);
                    pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), pairs.max(1));
                }
                let combine_off = (1 + 5 * idx + 3) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-combine"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.combine);
                    pass.set_bind_group(0, dev_bg, &[combine_off]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            // First legacy layer's attention/router pass joins the same
            // encoder; its expert FFN then runs through the host loop below.
            if let Some(post) = self.post_steps.get(fast_layers - 1) {
                Self::encode_step(&mut encoder, shared, post, parts);
            }
            for step in &self.layer_steps[fast_layers] {
                Self::encode_step(&mut encoder, shared, step, parts);
            }
            encoder.copy_buffer_to_buffer(
                &self.act,
                shared.act_layout.router as u64 * 4,
                &moe_runner.router_staging,
                0,
                (n_expert * 4) as u64,
            );
            shared.queue.submit(Some(encoder.finish()));
        }
        perf.note_fast_call(fast_layers as u64);
        perf.note_fast_submit();
        shared_moe.note_fast_hits(fast_layers as u64 * topk as u64);
        for idx in fast_layers..num_layers {
            if idx > fast_layers {
                let router_staging = &self
                    .moe
                    .as_ref()
                    .expect("checked MoE state above")
                    .router_staging;
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-moe-mixed-layer-attn-router"),
                        });
                if let Some(post) = self.post_steps.get(idx - 1) {
                    Self::encode_step(&mut encoder, shared, post, parts);
                }
                for step in &self.layer_steps[idx] {
                    Self::encode_step(&mut encoder, shared, step, parts);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.router as u64 * 4,
                    router_staging,
                    0,
                    (n_expert * 4) as u64,
                );
                shared.queue.submit(Some(encoder.finish()));
            }
            let (logits_res, sync_ns) = time_stage(profile, || self.read_moe_router_logits(1));
            perf.add_router_sync(sync_ns);
            let logits = logits_res?;
            let (routes, plan_ns) = time_stage(profile, || {
                plan_layer_routes(&logits, 1, n_expert, cfg.n_expert_used)
            });
            perf.add_plan(plan_ns);
            self.run_moe_ffn(
                idx,
                1,
                &routes,
                false,
                shared.act_layout.norm,
                shared.act_layout.ffn_out,
            )?;
        }
        {
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-mixed-final"),
                    });
            if let Some(post) = self.post_steps.last() {
                Self::encode_step(&mut encoder, shared, post, parts);
            }
            if need_logits {
                for step in &self.out_steps {
                    Self::encode_step(&mut encoder, shared, step, parts);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.logits as u64 * 4,
                    &self.staging,
                    0,
                    (n_vocab * 4) as u64,
                );
            }
            shared.queue.submit(Some(encoder.finish()));
        }
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                self.pos = pos;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Device-routed fast batched prefill/verify layers: one encoder/submit
    /// across all GPT layers; batch state/tokens were already written by
    /// `moe_batch_layers`.
    fn moe_batch_fast(&mut self, shared: &Arc<GpuShared>, b: usize) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let n_expert = cfg.n_expert;
        let topk = cfg.n_expert_used.min(n_expert);
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        let num_layers = shared.num_layers;
        if b == 0
            || b > BATCH_MAX
            || num_layers == 0
            || num_layers != shared_moe.gpu_layers
            || topk == 0
            || topk > 64
            || n_expert > 512
        {
            return Err(EngineError::Inference(
                "MoE batch fast path called with unsupported dimensions".into(),
            ));
        }
        let pairs_u64 = (b as u64)
            .checked_mul(topk as u64)
            .ok_or_else(|| EngineError::Inference("MoE batch pairs overflow".into()))?;
        let pairs = u32::try_from(pairs_u64)
            .map_err(|_| EngineError::Inference("MoE batch pairs overflow".into()))?;
        let batch = self
            .batch
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU runner has no batched state".into()))?;
        let stride = shared_moe.param_stride as u32;
        let (gu_gx, gu_gy, dn_gx, dn_gy) = moe_expert_grids(&shared_moe.plan.layout, cfg);
        let (moe_runner, mut encoder) = {
            let moe_runner = self.moe.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no MoE expert state".into())
            })?;
            if moe_runner.fast_batch_bgs.is_empty() || moe_runner.route_batch_bg.is_none() {
                return Err(EngineError::Inference(
                    "MoE fast batch bind groups missing".into(),
                ));
            }
            if pairs > moe_runner.pairs_cap {
                return Err(EngineError::Inference(format!(
                    "MoE batch pairs {pairs} exceed capacity {}",
                    moe_runner.pairs_cap
                )));
            }
            let route_params = MoeRouteParams::new(
                n_expert as u32,
                topk as u32,
                b as u32,
                batch.layout.router,
                moe_runner.pairs_cap,
                0,
                moe_runner.pairs_cap,
                moe_runner.pairs_cap * 2,
                moe_runner.pairs_cap * 3,
            );
            shared.queue.write_buffer(
                &moe_runner.fast_params,
                0,
                bytemuck::bytes_of(&route_params),
            );
            let encoder = shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-moe-fast-batch"),
                });
            (moe_runner, encoder)
        };
        for idx in 0..num_layers {
            if idx == 0 {
                if let Some(op) = &batch.ops_embed {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                for op in &batch.ops_pre {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
            } else {
                for op in &batch.post_ops[idx - 1] {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
            }
            for op in &batch.layer_ops[idx] {
                Self::encode_batch_op(&mut encoder, shared, op, batch, b);
            }
            if let Some(op) = batch.router_ops.get(idx) {
                Self::encode_batch_op(&mut encoder, shared, op, batch, b);
            }
            let shard = shared_moe
                .plan
                .layer_blocks
                .get(idx)
                .ok_or_else(|| {
                    EngineError::Inference(format!("MoE fast layer block {idx} missing"))
                })?
                .shard as usize;
            {
                let route_bg = moe_runner
                    .route_batch_bg
                    .as_ref()
                    .ok_or_else(|| EngineError::Inference("MoE route batch bg missing".into()))?;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-route-batch"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.route);
                pass.set_bind_group(0, route_bg, &[0]);
                pass.dispatch_workgroups(b as u32, 1, 1);
            }
            let dev_bg = moe_runner.fast_batch_bgs.get(shard).ok_or_else(|| {
                EngineError::Inference(format!("MoE fast batch bind group {shard} missing"))
            })?;
            let gate_off = (1 + 5 * idx + 2) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-batch-gate-up"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.gate_up_dev);
                pass.set_bind_group(0, dev_bg, &[gate_off]);
                pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), pairs.max(1));
            }
            let down_off = (1 + 5 * idx + 1) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-batch-down"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.down_dev);
                pass.set_bind_group(0, dev_bg, &[down_off]);
                pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), pairs.max(1));
            }
            let combine_off = (1 + 5 * idx + 4) as u32 * stride;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-moe-fast-batch-combine"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&shared_moe.pipelines.combine);
                pass.set_bind_group(0, dev_bg, &[combine_off]);
                pass.dispatch_workgroups(b as u32, 1, 1);
            }
        }
        shared.queue.submit(Some(encoder.finish()));
        let perf = &shared_moe.perf;
        perf.note_fast_call(num_layers as u64);
        perf.note_fast_submit();
        shared_moe.note_fast_hits(num_layers as u64 * pairs_u64);
        Ok(())
    }

    /// Layer-pinned partial fast batched prefill/verify: pinned prefix layers
    /// `0..fast_layers` run device-routed in one encoder together with the
    /// attention/router ops of the first legacy layer `fast_layers`, which is
    /// submitted once; layers `fast_layers..num_layers` then run the unchanged
    /// host-routed legacy batch loop. Batch state/tokens were already written
    /// by `moe_batch_layers`; caller tails (post_ops/head/verify rows) are
    /// unchanged.
    fn moe_batch_mixed(
        &mut self,
        shared: &Arc<GpuShared>,
        fast_layers: usize,
        b: usize,
    ) -> Result<(), EngineError> {
        let cfg = &shared.cfg;
        let n_expert = cfg.n_expert;
        let topk = cfg.n_expert_used.min(n_expert);
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        let num_layers = shared.num_layers;
        if b == 0
            || b > BATCH_MAX
            || num_layers == 0
            || num_layers != shared_moe.gpu_layers
            || fast_layers == 0
            || fast_layers >= num_layers
            || fast_layers != shared_moe.plan.pinned_layers as usize
            || topk == 0
            || topk > 64
            || n_expert > 512
        {
            return Err(EngineError::Inference(
                "MoE batch mixed path called with unsupported dimensions".into(),
            ));
        }
        let pairs_u64 = (b as u64)
            .checked_mul(topk as u64)
            .ok_or_else(|| EngineError::Inference("MoE batch pairs overflow".into()))?;
        let pairs = u32::try_from(pairs_u64)
            .map_err(|_| EngineError::Inference("MoE batch pairs overflow".into()))?;
        let batch = self
            .batch
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU runner has no batched state".into()))?;
        let stride = shared_moe.param_stride as u32;
        let (gu_gx, gu_gy, dn_gx, dn_gy) = moe_expert_grids(&shared_moe.plan.layout, cfg);
        let profile = moe_profile_enabled();
        let perf = &shared_moe.perf;
        {
            let moe_runner = self.moe.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no MoE expert state".into())
            })?;
            if moe_runner.fast_batch_bgs.is_empty() || moe_runner.route_batch_bg.is_none() {
                return Err(EngineError::Inference(
                    "MoE fast batch bind groups missing".into(),
                ));
            }
            if pairs > moe_runner.pairs_cap {
                return Err(EngineError::Inference(format!(
                    "MoE batch pairs {pairs} exceed capacity {}",
                    moe_runner.pairs_cap
                )));
            }
            let route_params = MoeRouteParams::new(
                n_expert as u32,
                topk as u32,
                b as u32,
                batch.layout.router,
                moe_runner.pairs_cap,
                0,
                moe_runner.pairs_cap,
                moe_runner.pairs_cap * 2,
                moe_runner.pairs_cap * 3,
            );
            shared.queue.write_buffer(
                &moe_runner.fast_params,
                0,
                bytemuck::bytes_of(&route_params),
            );
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-mixed-batch"),
                    });
            for idx in 0..fast_layers {
                if idx == 0 {
                    if let Some(op) = &batch.ops_embed {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                    for op in &batch.ops_pre {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                } else {
                    for op in &batch.post_ops[idx - 1] {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                }
                for op in &batch.layer_ops[idx] {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                if let Some(op) = batch.router_ops.get(idx) {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                let shard = shared_moe
                    .plan
                    .layer_blocks
                    .get(idx)
                    .ok_or_else(|| {
                        EngineError::Inference(format!("MoE fast layer block {idx} missing"))
                    })?
                    .shard as usize;
                {
                    let route_bg = moe_runner.route_batch_bg.as_ref().ok_or_else(|| {
                        EngineError::Inference("MoE route batch bg missing".into())
                    })?;
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-route-batch"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.route);
                    pass.set_bind_group(0, route_bg, &[0]);
                    pass.dispatch_workgroups(b as u32, 1, 1);
                }
                let dev_bg = moe_runner.fast_batch_bgs.get(shard).ok_or_else(|| {
                    EngineError::Inference(format!("MoE fast batch bind group {shard} missing"))
                })?;
                let gate_off = (1 + 5 * idx + 2) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-batch-gate-up"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.gate_up_dev);
                    pass.set_bind_group(0, dev_bg, &[gate_off]);
                    pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), pairs.max(1));
                }
                let down_off = (1 + 5 * idx + 1) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-batch-down"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.down_dev);
                    pass.set_bind_group(0, dev_bg, &[down_off]);
                    pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), pairs.max(1));
                }
                let combine_off = (1 + 5 * idx + 4) as u32 * stride;
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-mixed-batch-combine"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.combine);
                    pass.set_bind_group(0, dev_bg, &[combine_off]);
                    pass.dispatch_workgroups(b as u32, 1, 1);
                }
            }
            // First legacy layer ops/router in the same encoder.
            for op in &batch.post_ops[fast_layers - 1] {
                Self::encode_batch_op(&mut encoder, shared, op, batch, b);
            }
            for op in &batch.layer_ops[fast_layers] {
                Self::encode_batch_op(&mut encoder, shared, op, batch, b);
            }
            if let Some(op) = batch.router_ops.get(fast_layers) {
                Self::encode_batch_op(&mut encoder, shared, op, batch, b);
            }
            encoder.copy_buffer_to_buffer(
                &batch.act,
                batch.layout.router as u64 * 4,
                &moe_runner.router_staging,
                0,
                (b * n_expert * 4) as u64,
            );
            shared.queue.submit(Some(encoder.finish()));
        }
        perf.note_fast_call(fast_layers as u64);
        perf.note_fast_submit();
        shared_moe.note_fast_hits(fast_layers as u64 * pairs_u64);
        for idx in fast_layers..num_layers {
            if idx > fast_layers {
                let batch = self.batch.as_ref().unwrap();
                let staging = &self.moe.as_ref().unwrap().router_staging;
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-moe-mixed-batch-layer"),
                        });
                for op in &batch.post_ops[idx - 1] {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                for op in &batch.layer_ops[idx] {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                if let Some(op) = batch.router_ops.get(idx) {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                encoder.copy_buffer_to_buffer(
                    &batch.act,
                    batch.layout.router as u64 * 4,
                    staging,
                    0,
                    (b * n_expert * 4) as u64,
                );
                shared.queue.submit(Some(encoder.finish()));
            }
            let (logits_res, sync_ns) = time_stage(profile, || self.read_moe_router_logits(b));
            perf.add_router_sync(sync_ns);
            let logits = logits_res?;
            let (routes, plan_ns) = time_stage(profile, || {
                plan_layer_routes(&logits, b, n_expert, cfg.n_expert_used)
            });
            perf.add_plan(plan_ns);
            let layout = self.batch.as_ref().unwrap().layout;
            self.run_moe_ffn(idx, b, &routes, true, layout.norm, layout.ffn_out)?;
        }
        Ok(())
    }

    /// Run one MoE layer's expert FFN using host-planned routes.
    ///
    /// `batch_mode` selects the batched-prefill activation buffer/bind groups
    /// (input at `in_off`, output at `out_off` in that layout); solo decode uses
    /// this runner's activation buffer. The cache mutex is held across slot
    /// acquisition, miss packing/upload, parameter upload, encoding and submit
    /// for each wave.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_ffn(
        &mut self,
        layer_idx: usize,
        tokens: usize,
        routes: &MoeLayerRoutes,
        batch_mode: bool,
        in_off: u32,
        out_off: u32,
    ) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let n_expert = cfg.n_expert;
        let e = cfg.n_embd;
        let ffe = cfg.n_ff_expert;
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        // Fail-stop barrier: reject a poisoned cache before touching the route
        // buffer or encoding any expert kernels (inner per-wave check remains a
        // second barrier).
        shared_moe.ensure_healthy()?;
        if layer_idx >= shared_moe.gpu_layers {
            return Err(EngineError::Inference(format!(
                "MoE GPU layer index {layer_idx} out of range ({} GPU layers)",
                shared_moe.gpu_layers
            )));
        }
        let pairs = routes.pairs as usize;
        let profile = moe_profile_enabled();
        let perf = &shared_moe.perf;
        let moe_runner = self
            .moe
            .as_mut()
            .ok_or_else(|| EngineError::Inference("GPU runner has no MoE expert state".into()))?;
        if pairs > moe_runner.pairs_cap as usize {
            return Err(EngineError::Inference(format!(
                "MoE routing pairs {pairs} exceed runner capacity {}",
                moe_runner.pairs_cap
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let cap = moe_runner.pairs_cap as usize;
        {
            let route_buf = &mut moe_runner.route_scratch;
            route_buf[..pairs].copy_from_slice(&routes.token_ids);
            route_buf[cap..cap + pairs].copy_from_slice(&routes.pair_of);
            for (i, &w) in routes.weights.iter().enumerate() {
                route_buf[2 * cap + i] = w.to_bits();
            }
            shared
                .queue
                .write_buffer(&moe_runner.route, 0, bytemuck::cast_slice(&route_buf[..]));
        }
        if batch_mode && moe_runner.batch_bgs.is_empty() {
            return Err(EngineError::Inference(
                "GPU MoE batched execution requires a batched prefill activation buffer"
                    .to_string(),
            ));
        }
        let wave_cap = shared_moe.legacy_wave_cap();
        let layout = shared_moe.plan.layout;
        let stride = shared_moe.param_stride;
        let source_layer = shared_moe.first_layer + layer_idx;
        let slot_bytes = layout.slot_bytes;
        // When a host/disk expert tier is attached (`gpu+disk` MoE streaming
        // or full-GPU host-RAM tier), prefetch every non-resident expert this
        // layer routes to once, in ascending expert order (matching route group
        // order and the prefetch ring's FIFO delivery), so overlapped NVMe
        // reads run ahead of the wave staging/GPU compute.
        if let Some(tier) = shared_moe.offload_tier.as_deref() {
            let base_key = (layer_idx as u32)
                .checked_mul(n_expert as u32)
                .ok_or_else(|| EngineError::Inference("MoE expert key overflow".into()))?;
            let mut prefetch_experts: Vec<u32> = Vec::new();
            {
                let cache_state = lock_moe_state(&shared_moe.state);
                if let Some(err) = &cache_state.poisoned {
                    return Err(EngineError::Inference(format!(
                        "MoE expert cache is poisoned (fail-stop): {err}"
                    )));
                }
                for group in &routes.groups {
                    let key = base_key
                        .checked_add(group.expert)
                        .ok_or_else(|| EngineError::Inference("MoE expert key overflow".into()))?;
                    if !cache_state.experts.contains_resident_key(key) {
                        prefetch_experts.push(group.expert);
                    }
                }
            }
            if !prefetch_experts.is_empty() {
                tier.prefetch(source_layer, &prefetch_experts)?;
            }
        }
        let mut waves_submitted = 0usize;
        let mut g0 = 0usize;
        let mut ring_staged: Vec<(usize, usize)> = Vec::new();
        while g0 < routes.groups.len() {
            let g1 = (g0 + wave_cap).min(routes.groups.len());
            let wave = &routes.groups[g0..g1];
            let is_last = g1 == routes.groups.len();
            let gcount = wave.len();
            let base_key = (layer_idx as u32)
                .checked_mul(n_expert as u32)
                .ok_or_else(|| EngineError::Inference("MoE expert key overflow".into()))?;
            let mut cache_state = lock_moe_state(&shared_moe.state);
            if let Some(err) = &cache_state.poisoned {
                return Err(EngineError::Inference(format!(
                    "MoE expert cache is poisoned (fail-stop): {err}"
                )));
            }
            #[cfg(test)]
            if let Some(err) = cache_state.test_fail_pack.take() {
                cache_state.poisoned = Some(err.clone());
                return Err(EngineError::Inference(format!(
                    "MoE expert cache pack failed: {err}"
                )));
            }
            if moe_runner.keys_scratch.len() < gcount {
                moe_runner.keys_scratch.resize(gcount, 0);
            }
            {
                let keys = &mut moe_runner.keys_scratch[..gcount];
                for (k, g) in wave.iter().enumerate() {
                    keys[k] = base_key.checked_add(g.expert).unwrap_or(u32::MAX);
                }
            }
            let (slots, misses) = match cache_state
                .experts
                .acquire_wave(&moe_runner.keys_scratch[..gcount])
            {
                Ok(v) => v,
                Err(err) => {
                    cache_state.poisoned = Some(err.clone());
                    return Err(EngineError::Inference(format!(
                        "MoE expert cache error: {err}"
                    )));
                }
            };
            // Everything after acquire_wave runs inside a single Result body
            // so any error (or panic -> mutex poison handled by
            // `lock_moe_state`) poisons the cache fail-stop and leaves ring
            // slots unmapped/clean.
            let wave_result = (|| -> Result<(), EngineError> {
                #[cfg(test)]
                if let Some(err) = cache_state.test_fail_after_acquire.take() {
                    return Err(EngineError::Inference(err));
                }
                #[cfg(test)]
                if cache_state.test_panic_after_acquire {
                    cache_state.test_panic_after_acquire = false;
                    panic!("injected MoE wave panic after acquire");
                }
                let ring_capacity = cache_state
                    .upload_ring
                    .as_ref()
                    .map(|ring| ring.slots())
                    .unwrap_or(0);
                // Use the mapped ring for waves whose misses all fit in
                // distinct ring slots; oversized waves fall back to
                // scratch + write_buffer.
                let use_ring = !misses.is_empty() && misses.len() <= ring_capacity;
                ring_staged.clear();
                if use_ring {
                    let (reuse_before, stall_cnt_before, stall_ns_before) = cache_state
                        .upload_ring
                        .as_ref()
                        .map(|ring| (ring.inflight_reuses(), ring.stalls(), ring.stall_ns()))
                        .unwrap_or((0, 0, 0));
                    let t_pack = profile.then(std::time::Instant::now);
                    for (mi, miss) in misses.iter().enumerate() {
                        let expert = (miss.key % n_expert as u32) as usize;
                        let stage_result = (|| -> Result<(), EngineError> {
                            // Test-only copy-failure hook: consumed only on a
                            // raw miss after cache acquire, before ring acquire.
                            // `test_fail_copy_skip` lets earlier misses stage
                            // successfully (mid-wave staging cleanup test).
                            #[cfg(test)]
                            if matches!(layout.storage, ExpertStorageMode::Raw(_))
                                && cache_state.test_fail_copy.is_some()
                            {
                                if cache_state.test_fail_copy_skip == 0 {
                                    let err = cache_state.test_fail_copy.take().unwrap();
                                    cache_state.test_fail_copy_skip = 0;
                                    return Err(EngineError::Inference(err));
                                }
                                cache_state.test_fail_copy_skip -= 1;
                            }
                            #[cfg(test)]
                            let panic_during_copy =
                                std::mem::take(&mut cache_state.test_panic_during_ring_copy);
                            let ring = cache_state.upload_ring.as_mut().ok_or_else(|| {
                                EngineError::Inference("MoE upload ring missing".into())
                            })?;
                            let ridx = ring
                                .acquire(&shared.device)
                                .map_err(EngineError::Inference)?;
                            let write_res =
                                ring.with_mapped_mut(ridx, |dst| -> Result<(), EngineError> {
                                    #[cfg(test)]
                                    if panic_during_copy {
                                        panic!("injected MoE ring copy panic");
                                    }
                                    fill_expert_slot(
                                        cfg,
                                        &layout,
                                        &shared_moe.source,
                                        source_layer,
                                        expert,
                                        shared_moe.offload_tier.as_deref(),
                                        dst,
                                    )
                                });
                            match write_res {
                                Ok(Ok(())) => match ring.finish(ridx) {
                                    Ok(()) => {
                                        ring_staged.push((mi, ridx));
                                        Ok(())
                                    }
                                    Err(e) => {
                                        ring.abort(&shared.device, ridx);
                                        Err(EngineError::Inference(e))
                                    }
                                },
                                Ok(Err(err)) => {
                                    ring.abort(&shared.device, ridx);
                                    Err(err)
                                }
                                Err(e) => {
                                    ring.abort(&shared.device, ridx);
                                    Err(EngineError::Inference(e))
                                }
                            }
                        })();
                        if let Err(err) = stage_result {
                            // Clean any ring slots staged earlier in this wave;
                            // nothing has been submitted or counted.
                            if let Some(ring) = cache_state.upload_ring.as_mut() {
                                for &(_, ridx) in &ring_staged {
                                    ring.abort(&shared.device, ridx);
                                }
                                ring.abort_all_mapped();
                            }
                            ring_staged.clear();
                            perf.add_pack_copy(elapsed_ns(t_pack));
                            let msg = err.to_string();
                            return Err(EngineError::Inference(format!(
                                "MoE expert pack failed (layer {source_layer} expert {expert}): {msg}"
                            )));
                        }
                    }
                    perf.add_pack_copy(elapsed_ns(t_pack));
                    if let Some(ring) = cache_state.upload_ring.as_ref() {
                        perf.add_ring_inflight_reuses(
                            ring.inflight_reuses().saturating_sub(reuse_before),
                        );
                        perf.add_ring_stalls(ring.stalls().saturating_sub(stall_cnt_before));
                        perf.add_ring_stall_ns(ring.stall_ns().saturating_sub(stall_ns_before));
                    }
                } else {
                    for miss in &misses {
                        let expert = (miss.key % n_expert as u32) as usize;
                        let t_pack = profile.then(std::time::Instant::now);
                        let pack_result = (|| -> Result<(), EngineError> {
                            #[cfg(test)]
                            if matches!(layout.storage, ExpertStorageMode::Raw(_))
                                && cache_state.test_fail_copy.is_some()
                            {
                                if cache_state.test_fail_copy_skip == 0 {
                                    let err = cache_state.test_fail_copy.take().unwrap();
                                    cache_state.test_fail_copy_skip = 0;
                                    return Err(EngineError::Inference(err));
                                }
                                cache_state.test_fail_copy_skip -= 1;
                            }
                            fill_expert_slot(
                                cfg,
                                &layout,
                                &shared_moe.source,
                                source_layer,
                                expert,
                                shared_moe.offload_tier.as_deref(),
                                &mut cache_state.pack_scratch,
                            )
                        })();
                        perf.add_pack_copy(elapsed_ns(t_pack));
                        if let Err(err) = pack_result {
                            let msg = err.to_string();
                            return Err(EngineError::Inference(format!(
                                "MoE expert pack failed (layer {source_layer} expert {expert}): {msg}"
                            )));
                        }
                        let shard =
                            shared_moe.shards.get(miss.shard as usize).ok_or_else(|| {
                                EngineError::Inference(format!("MoE shard {} missing", miss.shard))
                            })?;
                        let t_upload = profile.then(std::time::Instant::now);
                        shared.queue.write_buffer(
                            shard,
                            u64::from(miss.local) * slot_bytes,
                            &cache_state.pack_scratch,
                        );
                        perf.add_upload_submit(elapsed_ns(t_upload));
                        cache_state.experts.note_upload(slot_bytes);
                    }
                    if !misses.is_empty() {
                        // Ring absent/disabled or wave larger than ring
                        // capacity: count per-miss fallback uploads.
                        perf.add_ring_fallbacks(misses.len() as u64);
                    }
                }
                // Ring uploads use a copy-only submission queued before the
                // compute encoder; ring slots track the copy SubmissionIndex so
                // later acquires wait only for the copy (queue FIFO preserves
                // copy-before-compute visibility).
                if use_ring {
                    let t_upload = profile.then(std::time::Instant::now);
                    let copy_submission = {
                        let ring = cache_state.upload_ring.as_ref().ok_or_else(|| {
                            EngineError::Inference("MoE upload ring missing".into())
                        })?;
                        let mut copy_encoder =
                            shared
                                .device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("loki-moe-ffn-upload"),
                                });
                        for &(mi, ridx) in &ring_staged {
                            let miss = &misses[mi];
                            let shard =
                                shared_moe.shards.get(miss.shard as usize).ok_or_else(|| {
                                    EngineError::Inference(format!(
                                        "MoE shard {} missing",
                                        miss.shard
                                    ))
                                })?;
                            let dst_off = u64::from(miss.local)
                                .checked_mul(slot_bytes)
                                .ok_or_else(|| {
                                    EngineError::Inference("MoE slot upload offset overflow".into())
                                })?;
                            ring.encode_copy(&mut copy_encoder, ridx, shard, dst_off, slot_bytes)
                                .map_err(EngineError::Inference)?;
                        }
                        let submission = shared.queue.submit(Some(copy_encoder.finish()));
                        perf.add_upload_submit(elapsed_ns(t_upload));
                        perf.note_upload_submit();
                        submission
                    };
                    {
                        let ring = cache_state.upload_ring.as_mut().ok_or_else(|| {
                            EngineError::Inference("MoE upload ring missing".into())
                        })?;
                        for &(_, ridx) in &ring_staged {
                            ring.mark_submitted(ridx, copy_submission.clone());
                        }
                    }
                    for _ in 0..ring_staged.len() {
                        cache_state.experts.note_upload(slot_bytes);
                    }
                    perf.add_ring_misses(ring_staged.len() as u64);
                    ring_staged.clear();
                }
                #[cfg(test)]
                if cache_state.test_fail_before_compute_submit.is_some() {
                    if cache_state.test_fail_before_compute_submit_skip == 0 {
                        let err = cache_state
                            .test_fail_before_compute_submit
                            .take()
                            .expect("checked Some");
                        return Err(EngineError::Inference(err));
                    }
                    cache_state.test_fail_before_compute_submit_skip -= 1;
                }
                let t_ffn = profile.then(std::time::Instant::now);
                // Build this wave's uniform parameter blocks.
                let arena = &mut moe_runner.params_scratch;
                for (j, (group, slot)) in wave.iter().zip(slots.iter()).enumerate() {
                    let base_word = slot.local.checked_mul(layout.slot_words).ok_or_else(|| {
                        EngineError::Inference("MoE slot word offset overflow".into())
                    })?;
                    let gate_off = base_word;
                    let up_off = gate_off.checked_add(layout.gate_words).ok_or_else(|| {
                        EngineError::Inference("MoE slot word offset overflow".into())
                    })?;
                    let down_off = up_off.checked_add(layout.up_words).ok_or_else(|| {
                        EngineError::Inference("MoE slot word offset overflow".into())
                    })?;
                    let gu_off = 2 * j * stride;
                    let dn_off = (2 * j + 1) * stride;
                    match layout.storage {
                        ExpertStorageMode::Packed(_) => {
                            let gu = MoeGateUpParams::new(
                                ffe as u32,
                                e as u32,
                                in_off,
                                gate_off,
                                up_off,
                                group.pair_start,
                                group.pair_len,
                            );
                            arena[gu_off..gu_off + MOE_PARAM_BYTES]
                                .copy_from_slice(bytemuck::bytes_of(&gu));
                            let dn = MoeDownParams::new(
                                e as u32,
                                ffe as u32,
                                down_off,
                                group.pair_start,
                                group.pair_len,
                            );
                            arena[dn_off..dn_off + MOE_PARAM_BYTES]
                                .copy_from_slice(bytemuck::bytes_of(&dn));
                        }
                        ExpertStorageMode::Raw(_) => {
                            let gu = MoeRawParams::gate_up(
                                ffe as u32,
                                e as u32,
                                in_off,
                                gate_off,
                                up_off,
                                group.pair_start,
                                group.pair_len,
                                layout.row_words_embd,
                            );
                            arena[gu_off..gu_off + MOE_PARAM_BYTES]
                                .copy_from_slice(bytemuck::bytes_of(&gu));
                            let dn = MoeRawParams::down(
                                e as u32,
                                ffe as u32,
                                down_off,
                                group.pair_start,
                                group.pair_len,
                                layout.row_words_ff,
                            );
                            arena[dn_off..dn_off + MOE_PARAM_BYTES]
                                .copy_from_slice(bytemuck::bytes_of(&dn));
                        }
                    }
                }
                let nparams = 2 * gcount + usize::from(is_last);
                if is_last {
                    let cb = MoeCombineParams::new(
                        e as u32,
                        out_off,
                        routes.topk,
                        tokens as u32,
                        cap as u32,
                        (2 * cap) as u32,
                    );
                    let cb_off = 2 * gcount * stride;
                    arena[cb_off..cb_off + MOE_PARAM_BYTES]
                        .copy_from_slice(bytemuck::bytes_of(&cb));
                }
                shared
                    .queue
                    .write_buffer(&moe_runner.params, 0, &arena[..nparams * stride]);
                let bgs: &[wgpu::BindGroup] = if batch_mode {
                    &moe_runner.batch_bgs
                } else {
                    &moe_runner.decode_bgs
                };
                if bgs.len() != shared_moe.shards.len() {
                    return Err(EngineError::Inference(
                        "MoE bind groups do not match expert pool shards".to_string(),
                    ));
                }
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-moe-ffn-wave"),
                        });
                // Raw kernels map 8 rows per workgroup (8 x 32 lanes, 8 values
                // per lane per 256-value chunk); packed kernels keep 1 row.
                let (gu_gx, gu_gy, dn_gx, dn_gy) = match layout.storage {
                    ExpertStorageMode::Raw(_) => {
                        let (gx, gy) = super::row_grid(ffe.div_ceil(8));
                        let (dx, dy) = super::row_grid(e.div_ceil(8));
                        (gx, gy, dx, dy)
                    }
                    ExpertStorageMode::Packed(_) => {
                        let (gx, gy) = super::row_grid(ffe);
                        let (dx, dy) = super::row_grid(e);
                        (gx, gy, dx, dy)
                    }
                };
                let multi_row_disabled = multi_row_test_disabled();
                let mut wave_pairs = 0u64;
                let mut wave_weight_passes = 0u64;
                for (j, group) in wave.iter().enumerate() {
                    let shard = slots[j].shard as usize;
                    let bg = &bgs[shard];
                    // Phase 2C-2: legacy host-routed batch groups with more
                    // than one pair dispatch the multi-row entries with one z
                    // slice per tile of up to MOE_ROW_TILE pairs. Solo decode,
                    // single-pair groups and the test override keep the
                    // single-row entries: per-pair outputs are bit-identical as
                    // verified on the tested RTX 4080 Vulkan adapter, with these
                    // rows-on/off tests acting as the per-platform oracle (other
                    // WGSL backends/drivers may contract or reassociate
                    // differently by a few ULP).
                    let rows = batch_mode && group.pair_len > 1 && !multi_row_disabled;
                    let z = if rows {
                        moe_row_tiles(group.pair_len)
                    } else {
                        group.pair_len.max(1)
                    };
                    if batch_mode {
                        wave_pairs += u64::from(group.pair_len);
                        wave_weight_passes += u64::from(z);
                    }
                    let (gu_pipeline, dn_pipeline) = if rows {
                        (
                            &shared_moe.pipelines.gate_up_rows,
                            &shared_moe.pipelines.down_rows,
                        )
                    } else {
                        (&shared_moe.pipelines.gate_up, &shared_moe.pipelines.down)
                    };
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("loki-moe-gate-up"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(gu_pipeline);
                        pass.set_bind_group(0, bg, &[(2 * j * stride) as u32]);
                        pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), z);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("loki-moe-down"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(dn_pipeline);
                        pass.set_bind_group(0, bg, &[((2 * j + 1) * stride) as u32]);
                        pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), z);
                    }
                }
                if is_last {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-combine"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.combine);
                    pass.set_bind_group(0, &bgs[0], &[(2 * gcount * stride) as u32]);
                    pass.dispatch_workgroups((tokens as u32).max(1), 1, 1);
                }
                shared.queue.submit(Some(encoder.finish()));
                if batch_mode {
                    perf.add_batch_rows(wave.len() as u64, wave_pairs, wave_weight_passes);
                }
                perf.add_ffn_encode_submit(elapsed_ns(t_ffn));
                perf.note_wave_submit();
                waves_submitted += 1;
                Ok(())
            })();
            if let Err(err) = wave_result {
                ring_staged.clear();
                if let Some(ring) = cache_state.upload_ring.as_mut() {
                    ring.abort_all_mapped();
                }
                if cache_state.poisoned.is_none() {
                    cache_state.poisoned = Some(err.to_string());
                }
                // A call that submitted at least one compute wave before a
                // later wave failed still counts as one FFN submit call.
                if waves_submitted > 0 {
                    perf.note_ffn_submit();
                }
                return Err(err);
            }
            // A layer-aligned cache becomes fast-path eligible only after a
            // successful wave has submitted all uploads and compute for the
            // final missing key (set under the cache lock, never cleared).
            if cache_state.experts.is_complete() {
                shared_moe.mark_fast_ready_if_complete(&cache_state.experts, cfg);
            }
            g0 = g1;
        }
        if waves_submitted > 0 {
            perf.note_ffn_submit();
        }
        Ok(())
    }

    /// Full-GPU MoE solo decode / hybrid suffix step from a token or hidden state.
    pub(crate) fn forward_moe_core(
        &mut self,
        token: u32,
        pos: usize,
        need_logits: bool,
        from_hidden: Option<&[f32]>,
    ) -> Result<(), EngineError> {
        let parts = self.attention_parts(pos);
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let topk = cfg.n_expert_used;
        let num_layers = shared.num_layers;
        if self.moe.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no MoE expert state".to_string(),
            ));
        }
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        // Device-routed fast path: complete layer-aligned cache (all layers)
        // or a layer-pinned partial cache (pinned prefix layers, mixed).
        let fast_prefix = shared_moe.fast_prefix_layers(cfg);
        if fast_prefix == num_layers
            && shared_moe.fast_enabled(cfg)
            && self
                .moe
                .as_ref()
                .is_some_and(|m| !m.fast_decode_bgs.is_empty())
        {
            return self.forward_moe_fast(&shared, token, pos, need_logits, from_hidden);
        }
        if fast_prefix > 0
            && fast_prefix < num_layers
            && self
                .moe
                .as_ref()
                .is_some_and(|m| !m.fast_decode_bgs.is_empty())
        {
            return self.forward_moe_mixed(
                &shared,
                fast_prefix,
                token,
                pos,
                need_logits,
                from_hidden,
            );
        }
        let profile = moe_profile_enabled();
        let perf = &shared_moe.perf;
        if let Some(hidden) = from_hidden {
            if hidden.len() != n_embd {
                return Err(EngineError::Inference(format!(
                    "hidden state length {} does not match embedding width {n_embd}",
                    hidden.len()
                )));
            }
            self.write_state(pos, 0);
            shared.queue.write_buffer(
                &self.act,
                shared.act_layout.x as u64 * 4,
                bytemuck::cast_slice(hidden),
            );
        } else {
            self.write_state(pos, token);
        }
        for idx in 0..num_layers {
            {
                let router_staging = &self
                    .moe
                    .as_ref()
                    .expect("checked MoE state above")
                    .router_staging;
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-moe-layer-attn-router"),
                        });
                if idx == 0 {
                    if from_hidden.is_none() {
                        if let Some(embed) = &self.embed_step {
                            Self::encode_step(&mut encoder, &shared, embed, parts);
                        }
                    }
                    for step in &self.pre_steps {
                        Self::encode_step(&mut encoder, &shared, step, parts);
                    }
                } else if let Some(post) = self.post_steps.get(idx - 1) {
                    Self::encode_step(&mut encoder, &shared, post, parts);
                }
                for step in &self.layer_steps[idx] {
                    Self::encode_step(&mut encoder, &shared, step, parts);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.router as u64 * 4,
                    router_staging,
                    0,
                    (n_expert * 4) as u64,
                );
                shared.queue.submit(Some(encoder.finish()));
            }
            let (logits_res, sync_ns) = time_stage(profile, || self.read_moe_router_logits(1));
            perf.add_router_sync(sync_ns);
            let logits = logits_res?;
            let (routes, plan_ns) =
                time_stage(profile, || plan_layer_routes(&logits, 1, n_expert, topk));
            perf.add_plan(plan_ns);
            self.run_moe_ffn(
                idx,
                1,
                &routes,
                false,
                shared.act_layout.norm,
                shared.act_layout.ffn_out,
            )?;
        }
        {
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-final"),
                    });
            if let Some(post) = self.post_steps.last() {
                Self::encode_step(&mut encoder, &shared, post, parts);
            }
            if need_logits {
                for step in &self.out_steps {
                    Self::encode_step(&mut encoder, &shared, step, parts);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.logits as u64 * 4,
                    &self.staging,
                    0,
                    (cfg.n_vocab * 4) as u64,
                );
            }
            shared.queue.submit(Some(encoder.finish()));
        }
        self.pos = pos + 1;
        if need_logits {
            if let Err(e) = self.read_logits() {
                self.pos = pos;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Shared per-layer MoE batch loop for prefill chunks and verification
    /// rows: attention prefix -> router matvec -> readback -> host routing ->
    /// grouped expert FFN. Expects the caller to have validated positions.
    fn moe_batch_layers(
        &mut self,
        shared: &Arc<GpuShared>,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), EngineError> {
        let b = tokens.len();
        let cfg = &shared.cfg;
        let n_expert = cfg.n_expert;
        let topk = cfg.n_expert_used;
        let num_layers = shared.num_layers;
        if self.moe.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no MoE expert state".to_string(),
            ));
        }
        let shared_moe = shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?;
        shared_moe.ensure_healthy()?;
        let profile = moe_profile_enabled();
        let perf = &shared_moe.perf;
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            let has_moe_plan = batch.is_moe
                && batch.layer_ops.len() == num_layers
                && batch.router_ops.len() == num_layers
                && batch.post_ops.len() == num_layers;
            if !has_moe_plan {
                return Err(EngineError::Inference(
                    "GPU runner batched prefill plan is not a MoE plan".to_string(),
                ));
            }
            let state = BatchState {
                start_pos: start_pos as u32,
                tokens: b as u32,
                kv_off: self.kv_slot_off,
                _p1: 0,
            };
            shared
                .queue
                .write_buffer(&batch.state, 0, bytemuck::bytes_of(&state));
            let mut token_ids = [0u32; BATCH_MAX];
            token_ids[..b].copy_from_slice(tokens);
            shared
                .queue
                .write_buffer(&batch.tokens_buf, 0, bytemuck::cast_slice(&token_ids));
        }
        // Device-routed fast batch path: full-GPU complete cache (all layers)
        // or layer-pinned partial cache (pinned prefix, mixed).
        let fast_prefix = shared_moe.fast_prefix_layers(cfg);
        let has_fast_batch = self
            .moe
            .as_ref()
            .is_some_and(|m| !m.fast_batch_bgs.is_empty() && m.route_batch_bg.is_some());
        if fast_prefix == num_layers && shared_moe.fast_enabled(cfg) && has_fast_batch {
            self.moe_batch_fast(shared, b)?;
            return Ok(());
        }
        if fast_prefix > 0 && fast_prefix < num_layers && has_fast_batch {
            self.moe_batch_mixed(shared, fast_prefix, b)?;
            return Ok(());
        }
        for idx in 0..num_layers {
            {
                let batch = self.batch.as_ref().unwrap();
                let staging = &self.moe.as_ref().unwrap().router_staging;
                let mut encoder =
                    shared
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("loki-moe-batch-layer"),
                        });
                if idx == 0 {
                    if let Some(op) = &batch.ops_embed {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                    for op in &batch.ops_pre {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                } else {
                    for op in &batch.post_ops[idx - 1] {
                        Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                    }
                }
                for op in &batch.layer_ops[idx] {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                if let Some(op) = batch.router_ops.get(idx) {
                    Self::encode_batch_op(&mut encoder, shared, op, batch, b);
                }
                encoder.copy_buffer_to_buffer(
                    &batch.act,
                    batch.layout.router as u64 * 4,
                    staging,
                    0,
                    (b * n_expert * 4) as u64,
                );
                shared.queue.submit(Some(encoder.finish()));
            }
            let (logits_res, sync_ns) = time_stage(profile, || self.read_moe_router_logits(b));
            perf.add_router_sync(sync_ns);
            let logits = logits_res?;
            let (routes, plan_ns) =
                time_stage(profile, || plan_layer_routes(&logits, b, n_expert, topk));
            perf.add_plan(plan_ns);
            let layout = self.batch.as_ref().unwrap().layout;
            self.run_moe_ffn(idx, b, &routes, true, layout.norm, layout.ffn_out)?;
        }
        Ok(())
    }

    /// Batched MoE prompt prefill chunk (all GPU layers).
    pub(crate) fn prefill_chunk_moe(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(), EngineError> {
        let b = tokens.len();
        if b == 0 || b > BATCH_MAX {
            return Err(EngineError::Inference(format!(
                "invalid MoE prefill chunk length {b}"
            )));
        }
        let shared = Arc::clone(&self.shared);
        self.moe_batch_layers(&shared, tokens, start_pos)?;
        let n_vocab = shared.cfg.n_vocab;
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-prefill-tail"),
                    });
            if need_logits {
                if let Some(post) = batch.post_ops.last() {
                    for op in post {
                        Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                    }
                }
                for op in &batch.ops_copy {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
                for step in &self.out_steps {
                    Self::encode_step(&mut encoder, &shared, step, 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.act,
                    shared.act_layout.logits as u64 * 4,
                    &self.staging,
                    0,
                    (n_vocab * 4) as u64,
                );
            }
            shared.queue.submit(Some(encoder.finish()));
        }
        self.pos = start_pos + b;
        if need_logits {
            self.read_logits()?;
        }
        Ok(())
    }

    /// Batched MoE speculative verification (`1..=VERIFY_MAX` rows).
    pub(crate) fn verify_tokens_moe(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        if start_pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {start_pos}",
                self.pos
            )));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > VERIFY_MAX {
            return Err(EngineError::Inference(format!(
                "GPU verification batch supports at most {VERIFY_MAX} tokens, got {}",
                tokens.len()
            )));
        }
        let b = tokens.len();
        let end = start_pos
            .checked_add(b)
            .ok_or_else(|| EngineError::Inference("KV cache position overflow".to_string()))?;
        if end > shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: end,
                capacity: shared.capacity,
            });
        }
        let n_vocab = cfg.n_vocab;
        for &token in tokens {
            if token as usize >= n_vocab {
                return Err(EngineError::InvalidToken(token));
            }
        }
        self.moe_batch_layers(&shared, tokens, start_pos)?;
        {
            let batch = self.batch.as_ref().ok_or_else(|| {
                EngineError::Inference("GPU runner has no batched prefill state".to_string())
            })?;
            if batch.ops_head.is_empty() {
                return Err(EngineError::Inference(
                    "GPU runner has no batched output head".to_string(),
                ));
            }
            let mut encoder =
                shared
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("loki-moe-verify-tail"),
                    });
            if let Some(post) = batch.post_ops.last() {
                for op in post {
                    Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
                }
            }
            for op in &batch.ops_head {
                Self::encode_batch_op(&mut encoder, &shared, op, batch, b);
            }
            encoder.copy_buffer_to_buffer(
                &batch.act,
                batch.logits_off as u64 * 4,
                &self.staging,
                0,
                (b * n_vocab * 4) as u64,
            );
            shared.queue.submit(Some(encoder.finish()));
        }
        let logits = self.read_logits_rows(b)?;
        self.pos = start_pos + b;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::KvCacheType;
    use crate::forward::Runner;
    use crate::gpu::GpuShared;
    use crate::moe_cache::ExpertSlotLayout;
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    pub(super) fn skip(name: &str) -> bool {
        if !crate::gpu::gpu_test_available() {
            eprintln!("skipping {name}: no usable wgpu adapter");
            true
        } else {
            false
        }
    }

    pub(super) fn full_budget() -> u64 {
        1u64 << 40
    }

    #[test]
    fn moe_test_override_guards_reset_on_drop_and_panic() {
        use std::sync::atomic::Ordering;
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        {
            let _wave = TestWaveCapOverride::set(3);
            let _shard = TestMoeShardCapOverride::set(2);
            let _ring = TestUploadRingDisabled::set();
            let _rows = TestMoeMultiRowOff::set();
            assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 3);
            assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 2);
            assert!(TEST_UPLOAD_RING_DISABLED.load(Ordering::Relaxed));
            assert!(TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
        }
        assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert!(!TEST_UPLOAD_RING_DISABLED.load(Ordering::Relaxed));
        assert!(!TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
        // Nested guards restore the previous value rather than clearing the
        // outer override.
        {
            let outer = TestMoeMultiRowOff::set();
            assert!(TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
            {
                let inner = TestMoeMultiRowOff::set();
                assert!(TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
                drop(inner);
                assert!(TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
            }
            assert!(TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
            drop(outer);
        }
        assert!(!TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _wave = TestWaveCapOverride::set(2);
            let _shard = TestMoeShardCapOverride::set(5);
            let _ring = TestUploadRingDisabled::set();
            let _rows = TestMoeMultiRowOff::set();
            panic!("injected override-scope panic");
        }));
        assert!(panicked.is_err());
        assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert!(!TEST_UPLOAD_RING_DISABLED.load(Ordering::Relaxed));
        assert!(!TEST_MOE_MULTI_ROW_OFF.load(Ordering::Relaxed));
    }

    pub(super) fn moe_shared(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        fmt: GpuWeightFormat,
        kv_type: KvCacheType,
        slots: usize,
        gpu_layers: usize,
        cache_bytes: u64,
    ) -> Arc<GpuShared> {
        moe_shared_storage(
            gguf,
            cfg,
            fmt,
            ExpertStorageMode::Packed(fmt),
            kv_type,
            slots,
            gpu_layers,
            cache_bytes,
        )
    }

    /// Build a GPU MoE context with an explicit packed/raw expert storage mode
    /// (dense attention/head weights still use `fmt`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_shared_storage(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        fmt: GpuWeightFormat,
        storage: ExpertStorageMode,
        kv_type: KvCacheType,
        slots: usize,
        gpu_layers: usize,
        cache_bytes: u64,
    ) -> Arc<GpuShared> {
        Arc::new(
            GpuShared::new(
                gguf,
                cfg.clone(),
                64,
                fmt,
                gpu_layers,
                kv_type,
                slots,
                None,
                0x1234_5678_9abc_def0,
                cache_bytes,
                Some(storage),
                MoeFastPath::Off,
            )
            .unwrap(),
        )
    }

    pub(super) fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        // Every kernel is compiled on its own, and the compiler of Metal decides in each
        // one anew which products and sums become a single operation.
        let same = |x: f32, y: f32| {
            x.to_bits() == y.to_bits() || (cfg!(target_os = "macos") && (x - y).abs() < 1e-5)
        };
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if !same(*x, *y) {
                panic!(
                    "{what}: logit {i} differs: {x:?} ({:#010x}) vs {y:?} ({:#010x})",
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
    }

    /// Max absolute elementwise difference between two logit slices.
    /// Panics on length mismatch, non-finite inputs, or non-finite diffs so
    /// NaN can never be silently dropped (unlike `f32::max`, which ignores NaN).
    pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "max_abs_diff: logits length mismatch");
        a.iter().zip(b.iter()).fold(0f32, |acc, (&x, &y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "max_abs_diff: non-finite logits {x} vs {y}"
            );
            let d = (x - y).abs();
            assert!(
                d.is_finite(),
                "max_abs_diff: non-finite diff for {x} vs {y}"
            );
            if d > acc {
                d
            } else {
                acc
            }
        })
    }

    pub(super) fn greedy_argmax(v: &[f32]) -> u32 {
        let mut best = 0usize;
        for i in 1..v.len() {
            if v[i] > v[best] {
                best = i;
            }
        }
        best as u32
    }

    pub(super) fn prompt_tokens(n: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 7 + 3) % 60) as u32).collect()
    }

    pub(super) fn decode_tokens(n: usize) -> Vec<u32> {
        (0..n).map(|i| ((17 + i * 7) % 61) as u32).collect()
    }

    pub(super) fn run_solo(
        shared: &Arc<GpuShared>,
        prompt: &[u32],
        decode: &[u32],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut runner = shared.create_runner(0).unwrap();
        let pre = runner
            .prefill_tokens(prompt, 0, true)
            .unwrap()
            .expect("prefill logits");
        let mut dec = Vec::with_capacity(decode.len());
        for (i, &tok) in decode.iter().enumerate() {
            dec.push(
                runner
                    .forward_token(tok, prompt.len() + i)
                    .unwrap()
                    .to_vec(),
            );
        }
        (pre, dec)
    }

    pub(super) fn run_hybrid_suffix(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        fmt: GpuWeightFormat,
        kv_type: KvCacheType,
        gpu_layers: usize,
        cache_bytes: u64,
        prompt: &[u32],
        decode: &[u32],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let shared = Arc::new(
            GpuShared::new(
                gguf,
                cfg.clone(),
                64,
                fmt,
                gpu_layers,
                kv_type,
                1,
                None,
                0x2222_3333_4444_5555,
                cache_bytes,
                Some(ExpertStorageMode::Packed(fmt)),
                MoeFastPath::Off,
            )
            .unwrap(),
        );
        let mut cpu = Runner::new(Arc::clone(gguf), cfg.clone(), 64, kv_type).unwrap();
        let mut gpu = shared.create_runner(0).unwrap();
        let prefix_layers = gpu.first_layer();
        let mut pre = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            let hidden = cpu.forward_prefix_hidden(tok, i, prefix_layers).unwrap();
            let want = i + 1 == prompt.len();
            let out = gpu.forward_from_hidden(&hidden, i, want).unwrap();
            if want {
                pre = out.expect("hybrid prefill logits").to_vec();
            }
        }
        let mut dec = Vec::with_capacity(decode.len());
        for (i, &tok) in decode.iter().enumerate() {
            let pos = prompt.len() + i;
            let hidden = cpu.forward_prefix_hidden(tok, pos, prefix_layers).unwrap();
            let out = gpu.forward_from_hidden(&hidden, pos, true).unwrap();
            dec.push(out.expect("hybrid decode logits").to_vec());
        }
        (pre, dec)
    }

    #[test]
    fn moe_gpu_solo_cache_invariance_formats_kv_archs() {
        if skip("moe_gpu_solo_cache_invariance_formats_kv_archs") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(10);
        let mut cases = 0usize;
        for arch in ["qwen3moe", "mixtral"] {
            for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
                for (tag, src_ty, fmt) in [
                    ("f32-f16", GgmlType::F32, GpuWeightFormat::F16),
                    ("f32-f32", GgmlType::F32, GpuWeightFormat::F32),
                    ("q8-q8", GgmlType::Q8_0, GpuWeightFormat::Q8_0),
                ] {
                    let spec = TinyMoeSpec::small(arch, src_ty);
                    let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
                    let gguf = Arc::new(gguf);
                    let full = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, full_budget());
                    assert!(
                        full.md.is_none() && full.coord.is_none(),
                        "MD must be disabled for MoE"
                    );
                    let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
                    assert_eq!(pre_ref.len(), cfg.n_vocab);
                    assert!(pre_ref.iter().all(|v| v.is_finite()));
                    let st_full = full.moe_cache_stats().unwrap();
                    assert_eq!(st_full.evictions, 0, "{tag} full cache evicted");
                    assert_eq!(st_full.uploads, st_full.misses);
                    assert_eq!(
                        st_full.uploaded_bytes,
                        st_full.misses * ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes
                    );
                    let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
                    let keys = (cfg.n_layer * cfg.n_expert) as u32;
                    assert_eq!(st_full.slots, keys);

                    let slot_counts: Vec<u32> = if tag == "f32-f16" && kv_type == KvCacheType::F16 {
                        vec![
                            1,
                            cfg.n_expert_used as u32,
                            (keys / 2).max(1),
                            (keys - 1).max(1),
                        ]
                    } else {
                        vec![1, cfg.n_expert_used as u32]
                    };
                    for slots in slot_counts {
                        let budget = layout.slot_bytes * u64::from(slots);
                        let tiny = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, budget);
                        assert_eq!(
                            tiny.moe.as_ref().unwrap().plan.total_slots,
                            slots,
                            "{tag} {kv_type:?} budget must plan exactly {slots} slots"
                        );
                        let (pre, dec) = run_solo(&tiny, &prompt, &decode);
                        assert_bits_eq(
                            &pre,
                            &pre_ref,
                            &format!("{arch} {tag} {kv_type:?} prefill slots={slots}"),
                        );
                        for i in 0..dec.len() {
                            assert_bits_eq(
                                &dec[i],
                                &dec_ref[i],
                                &format!("{arch} {tag} {kv_type:?} decode {i} slots={slots}"),
                            );
                        }
                        let st = tiny.moe_cache_stats().unwrap();
                        assert!(st.misses > 0, "{tag} {kv_type:?} slots={slots}: {st:?}");
                        assert_eq!(st.uploads, st.misses, "{st:?}");
                        assert_eq!(st.uploaded_bytes, st.misses * layout.slot_bytes, "{st:?}");
                        if slots < st_full.resident.min(st_full.slots) || slots == 1 {
                            assert!(
                                st.evictions > 0,
                                "{tag} {kv_type:?} slots={slots} should evict: {st:?}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 12);

        // Q4_K source experts (256-wide fixture) cached into f16 / q8_0 pools.
        for fmt in [GpuWeightFormat::F16, GpuWeightFormat::Q8_0] {
            let spec = TinyMoeSpec::q4k("qwen3moe");
            let (gguf, cfg) = write_tiny_moe_model_in_memory("q4k", &spec);
            let gguf = Arc::new(gguf);
            let prompt = prompt_tokens(6);
            let decode = decode_tokens(6);
            let full = moe_shared(
                &gguf,
                &cfg,
                fmt,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
            );
            let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
            let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            let one = moe_shared(
                &gguf,
                &cfg,
                fmt,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                layout.slot_bytes,
            );
            let (pre, dec) = run_solo(&one, &prompt, &decode);
            assert_bits_eq(&pre, &pre_ref, &format!("q4k {fmt:?} prefill"));
            for i in 0..dec.len() {
                assert_bits_eq(&dec[i], &dec_ref[i], &format!("q4k {fmt:?} decode {i}"));
            }
            let st = one.moe_cache_stats().unwrap();
            assert!(st.misses > 0 && st.evictions > 0, "{st:?}");
            assert_eq!(st.uploads, st.misses);
            assert_eq!(st.uploaded_bytes, st.misses * layout.slot_bytes);
        }
    }

    #[test]
    fn moe_gpu_batch_prefill_and_verify_cache_invariance() {
        if skip("moe_gpu_batch_prefill_and_verify_cache_invariance") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("batch", &spec);
        let gguf = Arc::new(gguf);
        let layout = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16).unwrap();
        // 40 tokens crosses BATCH_MAX = 32 (two chunks) and keeps the final
        // 4 decode tokens within capacity 64.
        let prompt = prompt_tokens(40);
        let decode = decode_tokens(4);
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let full = moe_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                full_budget(),
            );
            let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
            let topk = cfg.n_expert_used as u64;
            for slots in [1u64, topk] {
                let tiny = moe_shared(
                    &gguf,
                    &cfg,
                    GpuWeightFormat::F16,
                    kv_type,
                    1,
                    cfg.n_layer,
                    layout.slot_bytes * slots,
                );
                let (pre, dec) = run_solo(&tiny, &prompt, &decode);
                assert_bits_eq(
                    &pre,
                    &pre_ref,
                    &format!("batch {kv_type:?} slots={slots} prefill"),
                );
                for i in 0..dec.len() {
                    assert_bits_eq(
                        &dec[i],
                        &dec_ref[i],
                        &format!("batch {kv_type:?} slots={slots} decode {i}"),
                    );
                }
                let st = tiny.moe_cache_stats().unwrap();
                assert!(st.misses > 0 && st.evictions > 0, "{st:?}");
                assert_eq!(st.uploads, st.misses);
            }

            // Speculative verify rows 1..=8: bit-identical rows full vs 1-slot.
            let prefix = prompt_tokens(6);
            let drafts = decode_tokens(8);
            let full_verify = moe_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                full_budget(),
            );
            let mut rf = full_verify.create_runner(0).unwrap();
            let rf_pre = rf.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
            let tiny_verify = moe_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                kv_type,
                1,
                cfg.n_layer,
                layout.slot_bytes,
            );
            let mut rt = tiny_verify.create_runner(0).unwrap();
            let rt_pre = rt.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
            assert_bits_eq(&rf_pre, &rt_pre, &format!("verify prefill {kv_type:?}"));
            for b in 1..=8usize {
                let rows_f = rf.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                let rows_t = rt.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                assert_eq!(rows_f.len(), b * cfg.n_vocab);
                assert_eq!(rows_t.len(), b * cfg.n_vocab);
                assert_bits_eq(
                    &rows_f,
                    &rows_t,
                    &format!("verify {kv_type:?} rows={b} full vs 1-slot"),
                );
                // Reset both runners to the end of the prompt prefix; the next
                // verify pass overwrites KV rows at prefix.len().. and attends
                // only up to the rows it just wrote.
                rf.rewind(prefix.len());
                rt.rewind(prefix.len());
            }
            let st = tiny_verify.moe_cache_stats().unwrap();
            assert!(st.misses > 0 && st.evictions > 0, "{st:?}");
            assert_eq!(st.uploads, st.misses);
            assert!(rf.position() == prefix.len() && rt.position() == prefix.len());
        }
    }
}

#[cfg(test)]
mod tests_more {
    use super::tests::*;
    use super::*;
    use crate::config::{GpuWeightFormat, KvCacheType};
    use crate::forward::Runner;
    use crate::gpu::GpuShared;
    use crate::kv_page::KvPagingRequest;
    use crate::moe_cache::ExpertSlotLayout;
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    #[test]
    fn moe_gpu_wave_cap_from_uniform_limits() {
        // 64 KiB binding, 256 B stride: (65536-64)/256+1 = 256 slots -> 127 groups.
        assert_eq!(
            moe_wave_cap_from_uniform(65536, 256, 16).unwrap(),
            (16, 127)
        );
        assert_eq!(
            moe_wave_cap_from_uniform(65536, 256, 256).unwrap(),
            (64, 127)
        );
        // 64 B stride, 64 KiB: 1024 slots -> 511 groups, capped by MOE_WAVE_GROUP_CAP.
        assert_eq!(
            moe_wave_cap_from_uniform(65536, 64, 1000).unwrap(),
            (64, 511)
        );
        // Small forced uniform limits: 1024/768 fit 4/3 parameter blocks -> 1 group/wave.
        assert_eq!(moe_wave_cap_from_uniform(1024, 256, 16).unwrap(), (1, 1));
        assert_eq!(moe_wave_cap_from_uniform(768, 256, 16).unwrap(), (1, 1));
        // Arena layout for wave_cap=1 must fit the binding limit at the last block.
        let limit = 768usize;
        let stride = 256usize;
        let (wave_cap, _) = moe_wave_cap_from_uniform(limit, stride, 16).unwrap();
        let max_wave_params = 2 * wave_cap + 1;
        assert!(max_wave_params * stride <= limit);
        assert!(((max_wave_params - 1) * stride) + MOE_PARAM_BYTES <= limit);
        // Too small for the 3 dynamic parameter blocks (gate_up + down + combine).
        assert!(moe_wave_cap_from_uniform(512, 256, 16).is_err());
        assert!(moe_wave_cap_from_uniform(32, 64, 16).is_err());
        // Total slots still bound the wave size below the uniform cap.
        assert_eq!(moe_wave_cap_from_uniform(65536, 256, 3).unwrap(), (3, 127));
    }

    #[test]
    fn moe_gpu_hybrid_suffix_cache_invariance_and_all_gpu_tokens() {
        if skip("moe_gpu_hybrid_suffix_cache_invariance_and_all_gpu_tokens") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // (arch, n_layer, gpu_layers, kv_type)
        for (arch, n_layer, gpu_layers, kv_type) in [
            ("qwen3moe", 2usize, 1usize, KvCacheType::F16),
            ("mixtral", 3, 2, KvCacheType::Int8),
        ] {
            let mut spec = TinyMoeSpec::small(arch, GgmlType::F32);
            spec.n_layer = n_layer;
            let (gguf, cfg) = write_tiny_moe_model_in_memory("hybrid", &spec);
            let gguf = Arc::new(gguf);
            let fmt = GpuWeightFormat::F16;
            let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            let prompt = prompt_tokens(6);
            let decode = decode_tokens(10);
            let full = run_hybrid_suffix(
                &gguf,
                &cfg,
                fmt,
                kv_type,
                gpu_layers,
                full_budget(),
                &prompt,
                &decode,
            );
            let tiny = run_hybrid_suffix(
                &gguf,
                &cfg,
                fmt,
                kv_type,
                gpu_layers,
                layout.slot_bytes,
                &prompt,
                &decode,
            );
            assert_bits_eq(
                &full.0,
                &tiny.0,
                &format!("hybrid {arch} {gpu_layers}/{n_layer} {kv_type:?} prefill"),
            );
            for i in 0..decode.len() {
                assert_bits_eq(
                    &full.1[i],
                    &tiny.1[i],
                    &format!("hybrid {arch} {gpu_layers}/{n_layer} {kv_type:?} decode {i}"),
                );
            }
        }

        // Hybrid greedy tokens equal all-GPU tokens on a conditioned fixture:
        // full hybrid vs full all-GPU share the suffix logic; the CPU prefix is
        // f32 while the all-GPU prefix uses f16 weights, so compare argmax
        // trajectories and keep a generous logit tolerance.
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("hybrid-tokens", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let kv_type = KvCacheType::F16;
        let prompt = prompt_tokens(6);
        let hybrid_shared = Arc::new(
            GpuShared::new(
                &gguf,
                cfg.clone(),
                64,
                fmt,
                1,
                kv_type,
                1,
                None,
                0x3333_4444_5555_6666,
                full_budget(),
                Some(ExpertStorageMode::Packed(fmt)),
                MoeFastPath::Off,
            )
            .unwrap(),
        );
        let mut hcpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv_type).unwrap();
        let mut hgpu = hybrid_shared.create_runner(0).unwrap();
        let prefix_layers = hgpu.first_layer();
        assert_eq!(prefix_layers, 1);
        let all_shared = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, full_budget());
        let mut agpu = all_shared.create_runner(0).unwrap();
        let mut h_logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            let hidden = hcpu.forward_prefix_hidden(tok, i, prefix_layers).unwrap();
            let want = i + 1 == prompt.len();
            if let Some(l) = hgpu.forward_from_hidden(&hidden, i, want).unwrap() {
                h_logits = l.to_vec();
            }
        }
        let a_logits = agpu.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        let max0 = max_abs_diff(&h_logits, &a_logits);
        assert!(
            max0 <= 2e-2,
            "hybrid vs all-GPU prefill max diff {max0} exceeds tolerance"
        );
        let mut tok = greedy_argmax(&h_logits);
        assert_eq!(tok, greedy_argmax(&a_logits), "prefill argmax mismatch");
        for step in 0..8 {
            let pos = prompt.len() + step;
            let hidden = hcpu.forward_prefix_hidden(tok, pos, prefix_layers).unwrap();
            let hl = hgpu
                .forward_from_hidden(&hidden, pos, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let al = agpu.forward_token(tok, pos).unwrap().to_vec();
            let md = max_abs_diff(&hl, &al);
            assert!(md <= 2e-2, "hybrid vs all-GPU step {step} max diff {md}");
            let ht = greedy_argmax(&hl);
            let at = greedy_argmax(&al);
            assert_eq!(
                ht, at,
                "hybrid vs all-GPU greedy token mismatch at step {step}"
            );
            tok = ht;
        }
    }

    #[test]
    fn moe_gpu_forced_multiwave_matches_aux() {
        if skip("moe_gpu_forced_multiwave_matches_aux") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        static WAVE_LOCK: Mutex<()> = Mutex::new(());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("wavecap", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let kv_type = KvCacheType::F16;
        let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
        let (full, tiny) = {
            let _wave_lock = WAVE_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let _override = TestWaveCapOverride::set(2);
            let full = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, full_budget());
            let tiny = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, layout.slot_bytes);
            (full, tiny)
        };
        assert_eq!(full.moe.as_ref().unwrap().wave_cap, 2);
        // A 1-slot cache also caps each wave at one key so pinned slots stay safe.
        assert_eq!(tiny.moe.as_ref().unwrap().wave_cap, 1);
        let prompt = prompt_tokens(40);
        let decode = decode_tokens(4);
        let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
        let (pre, dec) = run_solo(&tiny, &prompt, &decode);
        assert_bits_eq(&pre, &pre_ref, "forced wave cap 2 prefill full vs 1-slot");
        for i in 0..dec.len() {
            assert_bits_eq(&dec[i], &dec_ref[i], &format!("forced wave cap decode {i}"));
        }
        let st_full = full.moe_cache_stats().unwrap();
        let st_tiny = tiny.moe_cache_stats().unwrap();
        // 40-token prompt = 2 chunks x 2 layers; with <=2 groups per wave each
        // layer-chunk touches many groups, so multi-wave layers occur even for
        // the 16-slot full cache.
        assert!(
            st_full.waves >= (cfg.n_layer * 2 * 2) as u64,
            "expected multi-wave layers: {st_full:?}"
        );
        assert!(st_tiny.waves > st_full.waves, "{st_tiny:?} vs {st_full:?}");
        assert!(st_tiny.evictions > 0 && st_tiny.uploads == st_tiny.misses);
        // L4: `ffn_submits` counts MoE FFN calls once each (after all waves),
        // while every wave still submits its own compute command buffer.
        let perf_full = full.moe_perf_stats().unwrap();
        let perf_tiny = tiny.moe_perf_stats().unwrap();
        assert!(
            perf_full.ffn_submits > 0 && perf_full.wave_submits > perf_full.ffn_submits,
            "expected multi-wave FFN calls: {perf_full:?}"
        );
        assert!(
            perf_tiny.ffn_submits > 0 && perf_tiny.wave_submits > perf_tiny.ffn_submits,
            "expected multi-wave FFN calls: {perf_tiny:?}"
        );
        assert!(perf_full.upload_submits <= perf_full.wave_submits);
        assert!(perf_tiny.upload_submits <= perf_tiny.wave_submits);
    }

    #[test]
    fn moe_gpu_cpu_parity_greedy_tokens_and_tolerance() {
        if skip("moe_gpu_cpu_parity_greedy_tokens_and_tolerance") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (arch, fmt, tol) in [
            ("qwen3moe", GpuWeightFormat::F16, 2e-2),
            ("qwen3moe", GpuWeightFormat::F32, 1e-3),
            ("mixtral", GpuWeightFormat::F16, 2e-2),
        ] {
            let spec = TinyMoeSpec::small(arch, GgmlType::F32);
            let (gguf, cfg) = write_tiny_moe_model_in_memory("parity", &spec);
            let gguf = Arc::new(gguf);
            let kv_type = KvCacheType::F16;
            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv_type).unwrap();
            let shared = moe_shared(&gguf, &cfg, fmt, kv_type, 1, cfg.n_layer, full_budget());
            let mut gpu = shared.create_runner(0).unwrap();
            let prompt = prompt_tokens(6);
            let cpu_pre = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            let gpu_pre = gpu.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            let md = max_abs_diff(&cpu_pre, &gpu_pre);
            assert!(
                md <= tol,
                "{arch} {fmt:?} prefill max diff {md} > tolerance {tol}"
            );
            let mut tok = greedy_argmax(&cpu_pre);
            assert_eq!(
                tok,
                greedy_argmax(&gpu_pre),
                "{arch} {fmt:?} prefill argmax"
            );
            for step in 0..8 {
                let pos = prompt.len() + step;
                let cl = cpu.forward_token(tok, pos).unwrap().to_vec();
                let gl = gpu.forward_token(tok, pos).unwrap().to_vec();
                let md = max_abs_diff(&cl, &gl);
                assert!(
                    md <= tol,
                    "{arch} {fmt:?} step {step} max diff {md} > tolerance {tol}"
                );
                let ct = greedy_argmax(&cl);
                let gt = greedy_argmax(&gl);
                assert_eq!(
                    ct, gt,
                    "{arch} {fmt:?} greedy token mismatch at step {step}"
                );
                tok = ct;
            }
            eprintln!("CPU/GPU parity {arch} {fmt:?}: max diff {md} <= {tol}, tokens matched");
        }
    }

    #[test]
    fn moe_gpu_cache_poison_on_pack_failure() {
        if skip("moe_gpu_cache_poison_on_pack_failure") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("poison", &spec);
        let gguf = Arc::new(gguf);
        let shared = moe_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let mut r0 = shared.create_runner(0).unwrap();
        assert!(shared.set_test_moe_pack_failure(Some("injected pack failure".into())));
        let err = r0.prefill_tokens(&[1, 2], 0, false).unwrap_err();
        assert!(
            err.to_string().contains("injected pack failure"),
            "unexpected error: {err}"
        );
        shared.clear_test_moe_pack_failure();
        let st = shared.moe_cache_stats().unwrap();
        assert!(
            st.poisoned
                .as_deref()
                .is_some_and(|m| m.contains("injected pack failure")),
            "{st:?}"
        );
        // Later calls fail cleanly (fail-stop) on the same runner and on
        // another slot sharing the poisoned cache.
        for msg in [
            r0.forward_token(1, 0).unwrap_err().to_string(),
            r0.prefill_tokens(&[1, 2], 0, false)
                .unwrap_err()
                .to_string(),
        ] {
            assert!(msg.contains("poisoned"), "{msg}");
        }
        let mut r1 = shared.create_runner(0).unwrap();
        let err_other = r1.forward_token(1, 0).unwrap_err().to_string();
        assert!(err_other.contains("poisoned"), "{err_other}");
        assert_eq!(shared.moe_cache_stats().unwrap().poisoned, st.poisoned);
    }

    #[test]
    fn moe_gpu_rejects_bad_widths_budget_paging_and_shared_experts() {
        if skip("moe_gpu_rejects_bad_widths_budget_paging_and_shared_experts") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let cache_full = 1u64 << 40;
        // f16 requires even expert matrix widths (odd n_ff_expert).
        let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec.n_ff_expert = 127;
        let (gguf, cfg) = write_tiny_moe_model_in_memory("bad-f16", &spec);
        let gguf = Arc::new(gguf);
        let err = GpuShared::new(
            &gguf,
            cfg.clone(),
            64,
            GpuWeightFormat::F16,
            cfg.n_layer,
            KvCacheType::F16,
            1,
            None,
            1,
            cache_full,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16)),
            MoeFastPath::Off,
        )
        .err()
        .expect("expected rejection");
        assert!(
            err.contains("even matrix widths") && err.contains("MoE expert"),
            "{err}"
        );

        // q8_0 requires expert widths divisible by 32.
        let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec.n_ff_expert = 100;
        let (gguf, cfg) = write_tiny_moe_model_in_memory("bad-q8", &spec);
        let gguf = Arc::new(gguf);
        let err = GpuShared::new(
            &gguf,
            cfg.clone(),
            64,
            GpuWeightFormat::Q8_0,
            cfg.n_layer,
            KvCacheType::F16,
            1,
            None,
            1,
            cache_full,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::Q8_0)),
            MoeFastPath::Off,
        )
        .err()
        .expect("expected rejection");
        assert!(
            err.contains("divisible by 32") && err.contains("MoE expert"),
            "{err}"
        );

        // Cache budget below one slot (and zero) is rejected clearly.
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("bad-budget", &spec);
        let gguf = Arc::new(gguf);
        let slot = ExpertSlotLayout::new(&cfg, GpuWeightFormat::F16)
            .unwrap()
            .slot_bytes;
        for budget in [0u64, slot - 1] {
            let err = GpuShared::new(
                &gguf,
                cfg.clone(),
                64,
                GpuWeightFormat::F16,
                cfg.n_layer,
                KvCacheType::F16,
                1,
                None,
                1,
                budget,
                Some(ExpertStorageMode::Packed(GpuWeightFormat::F16)),
                MoeFastPath::Off,
            )
            .err()
            .expect("expected rejection");
            assert!(
                err.contains("smaller than one expert slot")
                    && err.contains("--moe-expert-cache-mib"),
                "budget {budget}: {err}"
            );
        }

        // MoE + paged KV is rejected with a clear Phase 1 error and creates no
        // page directory.
        let page_dir = std::env::temp_dir().join(format!(
            "loki-moe-paged-reject-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let req = KvPagingRequest {
            dir: page_dir.clone(),
            pool_mib: None,
            page_kib: Some(4),
            pool_pages: None,
        };
        let err = GpuShared::new(
            &gguf,
            cfg.clone(),
            64,
            GpuWeightFormat::F16,
            cfg.n_layer,
            KvCacheType::F16,
            1,
            Some(&req),
            1,
            cache_full,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16)),
            MoeFastPath::Off,
        )
        .err()
        .expect("expected rejection");
        assert!(err.contains("paged KV") && err.contains("Phase 1"), "{err}");
        assert!(
            !page_dir.exists(),
            "rejected paging must not create its dir"
        );

        // Shared-expert fixtures are still rejected by model validation.
        let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec.shared_expert = true;
        let (gguf, cfg) = write_tiny_moe_model_in_memory("shared-exp", &spec);
        let gguf = Arc::new(gguf);
        let err = GpuShared::new(
            &gguf,
            cfg.clone(),
            64,
            GpuWeightFormat::F16,
            cfg.n_layer,
            KvCacheType::F16,
            1,
            None,
            1,
            cache_full,
            Some(ExpertStorageMode::Packed(GpuWeightFormat::F16)),
            MoeFastPath::Off,
        )
        .err()
        .expect("expected rejection");
        assert!(err.contains("shared-expert"), "{err}");
    }
}

#[cfg(test)]
mod tests_audit {
    use super::tests::*;
    use super::*;
    use crate::config::KvCacheType;
    use crate::forward::Runner;
    use crate::moe_cache::MoeCacheStats;
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;
    use std::mem::{offset_of, size_of};

    #[test]
    fn moe_param_structs_are_64_bytes_and_match_wgsl_layout() {
        assert_eq!(size_of::<MoeGateUpParams>(), 64);
        assert_eq!(size_of::<MoeDownParams>(), 64);
        assert_eq!(size_of::<MoeCombineParams>(), 64);
        // WGSL field order: gate_up rows,cols,in_off,out_off,gate_off,up_off,
        // pair_start,pair_len,token_ids_off,_p0.._p6 (16 u32 words).
        assert_eq!(offset_of!(MoeGateUpParams, rows), 0);
        assert_eq!(offset_of!(MoeGateUpParams, cols), 4);
        assert_eq!(offset_of!(MoeGateUpParams, in_off), 8);
        assert_eq!(offset_of!(MoeGateUpParams, out_off), 12);
        assert_eq!(offset_of!(MoeGateUpParams, gate_off), 16);
        assert_eq!(offset_of!(MoeGateUpParams, up_off), 20);
        assert_eq!(offset_of!(MoeGateUpParams, pair_start), 24);
        assert_eq!(offset_of!(MoeGateUpParams, pair_len), 28);
        assert_eq!(offset_of!(MoeGateUpParams, token_ids_off), 32);
        assert_eq!(offset_of!(MoeGateUpParams, _p6), 60);
        // down: rows,cols,down_off,pair_start,pair_len,_p0.._p10.
        assert_eq!(offset_of!(MoeDownParams, rows), 0);
        assert_eq!(offset_of!(MoeDownParams, cols), 4);
        assert_eq!(offset_of!(MoeDownParams, down_off), 8);
        assert_eq!(offset_of!(MoeDownParams, pair_start), 12);
        assert_eq!(offset_of!(MoeDownParams, pair_len), 16);
        assert_eq!(offset_of!(MoeDownParams, _p10), 60);
        // combine: n_embd,out_off,topk,tokens,map_off,w_off,_p0.._p9.
        assert_eq!(offset_of!(MoeCombineParams, n_embd), 0);
        assert_eq!(offset_of!(MoeCombineParams, out_off), 4);
        assert_eq!(offset_of!(MoeCombineParams, topk), 8);
        assert_eq!(offset_of!(MoeCombineParams, tokens), 12);
        assert_eq!(offset_of!(MoeCombineParams, map_off), 16);
        assert_eq!(offset_of!(MoeCombineParams, w_off), 20);
        assert_eq!(offset_of!(MoeCombineParams, _p9), 60);
        // Phase 2B-2 device-routed params (both 64 B / 16 u32 words).
        assert_eq!(size_of::<MoeRouteParams>(), 64);
        assert_eq!(offset_of!(MoeRouteParams, n_expert), 0);
        assert_eq!(offset_of!(MoeRouteParams, topk), 4);
        assert_eq!(offset_of!(MoeRouteParams, tokens), 8);
        assert_eq!(offset_of!(MoeRouteParams, router_off), 12);
        assert_eq!(offset_of!(MoeRouteParams, cap), 16);
        assert_eq!(offset_of!(MoeRouteParams, experts_off), 20);
        assert_eq!(offset_of!(MoeRouteParams, pair_of_off), 24);
        assert_eq!(offset_of!(MoeRouteParams, weights_off), 28);
        assert_eq!(offset_of!(MoeRouteParams, token_ids_off), 32);
        assert_eq!(offset_of!(MoeRouteParams, _p6), 60);
        assert_eq!(size_of::<MoeDevParams>(), 64);
        assert_eq!(offset_of!(MoeDevParams, rows), 0);
        assert_eq!(offset_of!(MoeDevParams, cols), 4);
        assert_eq!(offset_of!(MoeDevParams, in_off), 8);
        assert_eq!(offset_of!(MoeDevParams, out_off), 12);
        assert_eq!(offset_of!(MoeDevParams, experts_off), 16);
        assert_eq!(offset_of!(MoeDevParams, slot_words), 20);
        assert_eq!(offset_of!(MoeDevParams, layer_base_word), 24);
        assert_eq!(offset_of!(MoeDevParams, mat_off_words), 28);
        assert_eq!(offset_of!(MoeDevParams, row_words), 32);
        assert_eq!(offset_of!(MoeDevParams, topk), 36);
        assert_eq!(offset_of!(MoeDevParams, _p5), 60);
        // Host-side assumptions in `moe_wave_cap_from_uniform`.
        assert_eq!(MOE_PARAM_BYTES, 64);
        assert_eq!(MOE_WAVE_GROUP_CAP, crate::planner::MOE_WAVE_GROUP_CAP);
    }

    #[test]
    fn moe_cache_stats_serde_includes_poisoned_only_when_set() {
        let stats = MoeCacheStats {
            slots: 3,
            shards: 2,
            keys: 16,
            resident: 2,
            hits: 7,
            misses: 4,
            evictions: 2,
            uploads: 4,
            uploaded_bytes: 1234,
            waves: 5,
            storage: Some("raw".into()),
            expert_format: Some("Q4_K/Q6_K".into()),
            gate_type: Some("Q4_K".into()),
            down_type: Some("Q6_K".into()),
            slot_bytes: Some(4096),
            pinned_layers: None,
            pinned_slots: None,
            upload_ring_slots: Some(8),
            upload_ring_bytes: Some(32768),
            poisoned: None,
        };
        let healthy = serde_json::to_value(&stats).unwrap();
        assert_eq!(healthy["slots"], 3);
        assert_eq!(healthy["shards"], 2);
        assert_eq!(healthy["uploads"], 4);
        assert_eq!(healthy["storage"], "raw");
        assert_eq!(healthy["expert_format"], "Q4_K/Q6_K");
        assert_eq!(healthy["gate_type"], "Q4_K");
        assert_eq!(healthy["down_type"], "Q6_K");
        assert_eq!(healthy["slot_bytes"], 4096);
        assert_eq!(healthy["upload_ring_slots"], 8);
        assert_eq!(healthy["upload_ring_bytes"], 32768);
        assert!(healthy.get("poisoned").is_none());
        let mut bad = stats.clone();
        bad.poisoned = Some("pack failed: boom".into());
        let value = serde_json::to_value(&bad).unwrap();
        assert_eq!(value["poisoned"], "pack failed: boom");
        let round: MoeCacheStats = serde_json::from_value(value).unwrap();
        assert_eq!(round, bad);
        // Omitted `poisoned` and new storage fields deserialize as None
        // (legacy Phase-1 shape).
        let mut legacy = healthy.clone();
        for key in [
            "storage",
            "expert_format",
            "gate_type",
            "down_type",
            "slot_bytes",
        ] {
            legacy.as_object_mut().unwrap().remove(key);
        }
        let parsed: MoeCacheStats = serde_json::from_value(legacy).unwrap();
        assert_eq!(parsed.poisoned, None);
        assert_eq!(parsed.storage, None);
        assert_eq!(parsed.expert_format, None);
        assert_eq!(parsed.gate_type, None);
        assert_eq!(parsed.down_type, None);
        assert_eq!(parsed.slot_bytes, None);
        // Current healthy shape round-trips including optional storage fields.
        let parsed: MoeCacheStats = serde_json::from_value(healthy).unwrap();
        assert_eq!(parsed, stats);
    }

    #[test]
    fn moe_raw_params_are_64_bytes_and_match_wgsl_layout() {
        assert_eq!(size_of::<MoeRawParams>(), 64);
        assert_eq!(offset_of!(MoeRawParams, rows), 0);
        assert_eq!(offset_of!(MoeRawParams, cols), 4);
        assert_eq!(offset_of!(MoeRawParams, gate_off), 8);
        assert_eq!(offset_of!(MoeRawParams, up_off), 12);
        assert_eq!(offset_of!(MoeRawParams, pair_start), 16);
        assert_eq!(offset_of!(MoeRawParams, pair_len), 20);
        assert_eq!(offset_of!(MoeRawParams, token_ids_off), 24);
        assert_eq!(offset_of!(MoeRawParams, in_off), 28);
        assert_eq!(offset_of!(MoeRawParams, out_off), 32);
        assert_eq!(offset_of!(MoeRawParams, row_words), 36);
        assert_eq!(offset_of!(MoeRawParams, _p5), 60);
    }

    #[test]
    fn moe_raw_iq_table_layout_matches_sources_and_wgsl_constants() {
        use loki_gguf::quant_tables::{
            IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
        };
        // Source table lengths: sign table is 128 bytes -> 32 little-endian
        // u32 words; each u64 grid entry is stored as a lo word then a hi word;
        // IQ3 grids are already u32 words (one per grid entry).
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(IQ2XXS_GRID.len(), 256);
        assert_eq!(IQ2XS_GRID.len(), 512);
        assert_eq!(IQ2S_GRID.len(), 1024);
        assert_eq!(IQ1S_GRID.len(), 2048);
        assert_eq!(IQ3XXS_GRID.len(), 256);
        assert_eq!(IQ3S_GRID.len(), 512);

        // Interval layout: contiguous, non-overlapping, exact lengths.
        let intervals: [(&str, usize, usize); 11] = [
            ("signs", MOE_RAW_IQ2_SIGNS_OFF, KSIGNS_IQ2XS.len() / 4),
            ("iq2_xxs_lo", MOE_RAW_IQ2_XXS_LO_OFF, IQ2XXS_GRID.len()),
            ("iq2_xxs_hi", MOE_RAW_IQ2_XXS_HI_OFF, IQ2XXS_GRID.len()),
            ("iq2_xs_lo", MOE_RAW_IQ2_XS_LO_OFF, IQ2XS_GRID.len()),
            ("iq2_xs_hi", MOE_RAW_IQ2_XS_HI_OFF, IQ2XS_GRID.len()),
            ("iq2_s_lo", MOE_RAW_IQ2S_LO_OFF, IQ2S_GRID.len()),
            ("iq2_s_hi", MOE_RAW_IQ2S_HI_OFF, IQ2S_GRID.len()),
            ("iq1_s_lo", MOE_RAW_IQ1S_LO_OFF, IQ1S_GRID.len()),
            ("iq1_s_hi", MOE_RAW_IQ1S_HI_OFF, IQ1S_GRID.len()),
            ("iq3_xxs", MOE_RAW_IQ3XXS_OFF, IQ3XXS_GRID.len()),
            ("iq3_s", MOE_RAW_IQ3S_OFF, IQ3S_GRID.len()),
        ];
        let mut sorted = intervals.to_vec();
        sorted.sort_by_key(|&(_, start, _)| start);
        let mut next = 0usize;
        for (name, start, words) in sorted {
            assert_eq!(start, next, "{name}: offset {start} != contiguous {next}");
            assert!(words > 0, "{name}: empty interval");
            next = next
                .checked_add(words)
                .unwrap_or_else(|| panic!("{name}: interval overflow"));
        }
        assert_eq!(next, MOE_RAW_IQ2_TABLE_WORDS);
        assert_eq!(MOE_RAW_IQ2_TABLE_WORDS, 8_480);
        assert_eq!(MOE_RAW_TABLES_BYTES, 33_920);
        assert_eq!(MOE_RAW_TABLES_BYTES as usize, MOE_RAW_IQ2_TABLE_WORDS * 4);
        assert_eq!(MOE_RAW_IQ2_SIGNS_OFF, 0);
        assert_eq!(MOE_RAW_IQ2_XXS_LO_OFF, 32);
        assert_eq!(MOE_RAW_IQ2_XXS_HI_OFF, 288);
        assert_eq!(MOE_RAW_IQ2_XS_LO_OFF, 544);
        assert_eq!(MOE_RAW_IQ2_XS_HI_OFF, 1056);
        assert_eq!(MOE_RAW_IQ2S_LO_OFF, 1568);
        assert_eq!(MOE_RAW_IQ2S_HI_OFF, 2592);
        assert_eq!(MOE_RAW_IQ1S_LO_OFF, 3616);
        assert_eq!(MOE_RAW_IQ1S_HI_OFF, 5664);
        assert_eq!(MOE_RAW_IQ3XXS_OFF, 7712);
        assert_eq!(MOE_RAW_IQ3S_OFF, 7968);

        // Packed table words: signs bytes little-endian; grid bytes (via the
        // same lo/hi word + shift layout as WGSL grid_byte and quant.rs
        // grid_byte_u64) spot-checked at index 0 and the last index.
        let words = raw_iq2_table_words();
        assert_eq!(words.len(), MOE_RAW_IQ2_TABLE_WORDS);
        for (i, chunk) in KSIGNS_IQ2XS.chunks(4).enumerate() {
            let mut want = 0u32;
            for (b, &v) in chunk.iter().enumerate() {
                want |= u32::from(v) << (8 * b);
            }
            assert_eq!(words[MOE_RAW_IQ2_SIGNS_OFF + i], want, "sign word {i}");
        }
        for (label, lo_off, hi_off, grid) in [
            (
                "IQ2_XXS",
                MOE_RAW_IQ2_XXS_LO_OFF,
                MOE_RAW_IQ2_XXS_HI_OFF,
                &IQ2XXS_GRID[..],
            ),
            (
                "IQ2_XS",
                MOE_RAW_IQ2_XS_LO_OFF,
                MOE_RAW_IQ2_XS_HI_OFF,
                &IQ2XS_GRID[..],
            ),
            (
                "IQ2_S",
                MOE_RAW_IQ2S_LO_OFF,
                MOE_RAW_IQ2S_HI_OFF,
                &IQ2S_GRID[..],
            ),
            (
                "IQ1_S",
                MOE_RAW_IQ1S_LO_OFF,
                MOE_RAW_IQ1S_HI_OFF,
                &IQ1S_GRID[..],
            ),
        ] {
            for &idx in &[0usize, grid.len() - 1] {
                let entry = grid[idx];
                for j in 0..8usize {
                    // quant.rs grid_byte_u64(entry, j)
                    let want = ((entry >> (8 * j)) & 0xff) as u8;
                    let word = if j >= 4 {
                        words[hi_off + idx]
                    } else {
                        words[lo_off + idx]
                    };
                    let got = ((word >> ((j & 3) * 8)) & 0xff) as u8;
                    assert_eq!(got, want, "{label} idx {idx} byte {j}");
                }
                // Lo word byte 0 is the low byte of the u64 and hi word byte 0
                // is the high byte of byte 4..7 (same value as quant.rs).
                assert_eq!(words[lo_off + idx] as u8, (entry & 0xff) as u8);
                assert_eq!(
                    (words[hi_off + idx] & 0xff) as u8,
                    ((entry >> 32) & 0xff) as u8
                );
            }
        }
        // IQ3 grids: each u32 grid entry is copied verbatim into one table
        // word; spot-check every byte of index 0 and the last entry against
        // quant.rs grid_byte_u32.
        for (label, off, grid) in [
            ("IQ3_XXS", MOE_RAW_IQ3XXS_OFF, &IQ3XXS_GRID[..]),
            ("IQ3_S", MOE_RAW_IQ3S_OFF, &IQ3S_GRID[..]),
        ] {
            for &idx in &[0usize, 1, grid.len() - 1] {
                assert_eq!(words[off + idx], grid[idx], "{label} idx {idx}");
                for j in 0..4usize {
                    let want = ((grid[idx] >> (8 * j)) & 0xff) as u8;
                    let got = ((words[off + idx] >> ((j & 3) * 8)) & 0xff) as u8;
                    assert_eq!(got, want, "{label} idx {idx} byte {j}");
                }
            }
        }

        // WGSL constants in every IQ shader must literally match the Rust
        // offsets (parsed from `const NAME: u32 = VALUEu;`).
        let signs = MOE_RAW_IQ2_SIGNS_OFF;
        let xxs_lo = MOE_RAW_IQ2_XXS_LO_OFF;
        let xxs_hi = MOE_RAW_IQ2_XXS_HI_OFF;
        let xs_lo = MOE_RAW_IQ2_XS_LO_OFF;
        let xs_hi = MOE_RAW_IQ2_XS_HI_OFF;
        let iq2s_lo = MOE_RAW_IQ2S_LO_OFF;
        let iq2s_hi = MOE_RAW_IQ2S_HI_OFF;
        let iq1s_lo = MOE_RAW_IQ1S_LO_OFF;
        let iq1s_hi = MOE_RAW_IQ1S_HI_OFF;
        let iq3xxs = MOE_RAW_IQ3XXS_OFF;
        let iq3s = MOE_RAW_IQ3S_OFF;
        let shaders: [(&str, &str, &[(&str, usize)]); 7] = [
            (
                "moe_raw_iq2_xxs.wgsl",
                include_str!("shaders/moe_raw_iq2_xxs.wgsl"),
                &[
                    ("IQ_SIGNS_OFF", signs),
                    ("IQ2XXS_LO_OFF", xxs_lo),
                    ("IQ2XXS_HI_OFF", xxs_hi),
                    ("IQ2XS_LO_OFF", xs_lo),
                    ("IQ2XS_HI_OFF", xs_hi),
                ],
            ),
            (
                "moe_raw_iq2_xs.wgsl",
                include_str!("shaders/moe_raw_iq2_xs.wgsl"),
                &[
                    ("IQ_SIGNS_OFF", signs),
                    ("IQ2XXS_LO_OFF", xxs_lo),
                    ("IQ2XXS_HI_OFF", xxs_hi),
                    ("IQ2XS_LO_OFF", xs_lo),
                    ("IQ2XS_HI_OFF", xs_hi),
                ],
            ),
            (
                "moe_raw_iq2_s.wgsl",
                include_str!("shaders/moe_raw_iq2_s.wgsl"),
                &[
                    ("IQ_SIGNS_OFF", signs),
                    ("IQ2XXS_LO_OFF", xxs_lo),
                    ("IQ2XXS_HI_OFF", xxs_hi),
                    ("IQ2S_LO_OFF", iq2s_lo),
                    ("IQ2S_HI_OFF", iq2s_hi),
                ],
            ),
            (
                "moe_raw_iq1_s.wgsl",
                include_str!("shaders/moe_raw_iq1_s.wgsl"),
                &[
                    ("IQ_SIGNS_OFF", signs),
                    ("IQ1S_LO_OFF", iq1s_lo),
                    ("IQ1S_HI_OFF", iq1s_hi),
                ],
            ),
            (
                "moe_raw_iq1_m.wgsl",
                include_str!("shaders/moe_raw_iq1_m.wgsl"),
                &[
                    ("IQ_SIGNS_OFF", signs),
                    ("IQ1S_LO_OFF", iq1s_lo),
                    ("IQ1S_HI_OFF", iq1s_hi),
                ],
            ),
            (
                "moe_raw_iq3_xxs.wgsl",
                include_str!("shaders/moe_raw_iq3_xxs.wgsl"),
                &[("IQ_SIGNS_OFF", signs), ("IQ3XXS_OFF", iq3xxs)],
            ),
            (
                "moe_raw_iq3_s.wgsl",
                include_str!("shaders/moe_raw_iq3_s.wgsl"),
                &[("IQ3S_OFF", iq3s)],
            ),
        ];
        for (name, src, expected) in shaders {
            assert!(
                src.contains("@group(0) @binding(6) var<storage, read> iq_tables: array<u32>;"),
                "{name}: binding-6 table declaration missing"
            );
            let mut expected_sorted = expected.to_vec();
            expected_sorted.sort_unstable();
            let mut found: Vec<(&str, usize)> = Vec::new();
            for line in src.lines() {
                let line = line.trim();
                let Some(rest) = line.strip_prefix("const ") else {
                    continue;
                };
                let Some((decl, value)) = rest.split_once(": u32 = ") else {
                    continue;
                };
                if !decl.ends_with("_OFF") {
                    continue;
                }
                let number = value
                    .strip_suffix(';')
                    .and_then(|v| v.strip_suffix('u'))
                    .unwrap_or_else(|| panic!("{name}: malformed OFF constant `{line}`"))
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("{name}: non-numeric OFF constant `{line}`"));
                found.push((decl, number));
            }
            found.sort_unstable();
            assert_eq!(
                found, expected_sorted,
                "{name}: WGSL *_OFF constants must match Rust table offsets"
            );
        }
    }

    #[test]
    fn moe_raw_batch3_shader_sources_and_constants_are_wired() {
        use crate::moe_cache::RawQuantType;
        // Batch-3 raw types need no binding-6 lookup tables: ternary trits are
        // computed arithmetically (quant.rs::trit_value / pow3) and NVFP4 uses
        // the embedded 16-entry E2M1 table plus the quant.rs UE4M3 scale math.
        // Each shader must expose the four single-row/device entries plus the
        // two Phase 2C-2 multi-row entries, keep the 256-thread 8-row layout,
        // carry the u16_at sh==8 fast case and declare no *_OFF table
        // constants; the shared table buffer size is unchanged.
        assert_eq!(MOE_RAW_IQ2_TABLE_WORDS, 8_480);
        assert_eq!(MOE_RAW_TABLES_BYTES, 33_920);
        for (ty, needle) in [
            (RawQuantType::TQ1_0, "fn trit_value("),
            (RawQuantType::TQ2_0, "fn dot8_pair("),
            (RawQuantType::NVFP4, "fn ue4m3_scale("),
            (RawQuantType::PTQ1_0, "fn trit_value("),
        ] {
            let src = raw_shader_source(ty);
            for entry in [
                "fn gate_up(",
                "fn down(",
                "fn gate_up_dev(",
                "fn down_dev(",
                "fn gate_up_rows(",
                "fn down_rows(",
            ] {
                assert!(src.contains(entry), "{ty:?}: missing `{entry}`");
            }
            assert_eq!(
                src.matches("@compute @workgroup_size(256)").count(),
                6,
                "{ty:?}: entry point workgroup sizes"
            );
            assert!(src.contains("sh == 8u"), "{ty:?}: u16_at sh==8 case");
            assert!(src.contains("unpack2x16float"), "{ty:?}: f16 decode");
            assert!(src.contains(needle), "{ty:?}: missing `{needle}`");
            assert!(
                !src.contains("_OFF"),
                "{ty:?}: batch-3 shader must not carry table offsets"
            );
            assert!(
                !src.contains("@group(0) @binding(6)"),
                "{ty:?}: batch-3 shader must not bind the IQ table"
            );
        }
        // Exact block strides embedded in each shader's byte addressing match
        // RawQuantType block sizes/bytes (quant.rs layout constants).
        for (ty, block_bytes, needle) in [
            (RawQuantType::TQ1_0, 54usize, "bo = b * 54u"),
            (RawQuantType::TQ2_0, 66, "bo = b * 66u"),
            (RawQuantType::NVFP4, 36, "bo = b * 36u"),
            (RawQuantType::PTQ1_0, 28, "bo = b * 28u"),
        ] {
            assert_eq!(ty.block_bytes(), block_bytes, "{ty:?} block bytes");
            let src = raw_shader_source(ty);
            // Each dot helper computes the block byte offset from the block
            // index with the exact raw block size (pair/down single-row plus
            // the two Phase 2C-2 multi-row helpers).
            assert!(
                src.matches(needle).count() == 4,
                "{ty:?}: expected four `{needle}` sites"
            );
        }
        // Every supported raw type has a wired shader source with both host
        // entry points (28 total after batch-3).
        assert_eq!(RawQuantType::ALL.len(), 28);
        for ty in RawQuantType::ALL {
            let src = raw_shader_source(ty);
            assert!(src.contains("fn gate_up("), "{ty:?}: gate_up missing");
            assert!(src.contains("fn down("), "{ty:?}: down missing");
        }
    }

    #[test]
    fn gpu_production_device_create_and_release_smoke() {
        if skip("gpu_production_device_create_and_release_smoke") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        crate::gpu::test_fresh_device_roundtrip()
            .expect("fresh production device create/submit/release failed");
    }

    #[test]
    fn moe_gpu_multishard_pool_bit_exact_cache_invariance() {
        if skip("moe_gpu_multishard_pool_bit_exact_cache_invariance") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("multishard", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
        let slot = layout.slot_bytes;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(8);

        // Baseline single-shard full cache (guards reset overrides on drop).
        assert_eq!(
            TEST_MOE_SHARD_CAP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let baseline = moe_shared(&gguf, &cfg, fmt, kv, 1, cfg.n_layer, full_budget());
        assert_eq!(baseline.moe.as_ref().unwrap().plan.shards, 1);
        let (pre_ref, dec_ref) = run_solo(&baseline, &prompt, &decode);

        // Force at most 2 slots per shard: full 16-slot cache -> 8 shards of
        // 2; 5-slot cache -> exact [2,2,1] across 3 shards; 1-slot -> 1 shard.
        let (multi_full, multi_mid, multi_one) = {
            let _override = TestMoeShardCapOverride::set(2);
            let full = moe_shared(&gguf, &cfg, fmt, kv, 1, cfg.n_layer, full_budget());
            let mid = moe_shared(&gguf, &cfg, fmt, kv, 1, cfg.n_layer, 5 * slot);
            let one = moe_shared(&gguf, &cfg, fmt, kv, 1, cfg.n_layer, slot);
            (full, mid, one)
        };
        let full_plan = &multi_full.moe.as_ref().unwrap().plan;
        assert_eq!(full_plan.total_slots, 16);
        assert_eq!(full_plan.shards, 8);
        assert_eq!(full_plan.shard_slots, vec![2; 8]);
        assert_eq!(full_plan.total_bytes, 16 * slot);
        assert_eq!(multi_full.moe.as_ref().unwrap().shards.len(), 8);

        let mid_plan = &multi_mid.moe.as_ref().unwrap().plan;
        assert_eq!(mid_plan.total_slots, 5);
        assert_eq!(mid_plan.shards, 3);
        assert_eq!(mid_plan.shard_slots, vec![2, 2, 1]);
        assert_eq!(mid_plan.total_bytes, 5 * slot);
        assert!(mid_plan.total_bytes <= 5 * slot);
        assert_eq!(multi_mid.moe.as_ref().unwrap().shards.len(), 3);
        let sizes: Vec<u64> = multi_mid
            .moe
            .as_ref()
            .unwrap()
            .shards
            .iter()
            .map(|b| b.size())
            .collect();
        assert_eq!(sizes, vec![2 * slot, 2 * slot, slot]);

        let one_plan = &multi_one.moe.as_ref().unwrap().plan;
        assert_eq!(one_plan.total_slots, 1);
        assert_eq!(one_plan.shards, 1);
        assert_eq!(multi_one.moe_cache_stats().unwrap().shards, 1);

        for (name, shared) in [
            ("full", &multi_full),
            ("mid", &multi_mid),
            ("one", &multi_one),
        ] {
            let (pre, dec) = run_solo(shared, &prompt, &decode);
            assert_bits_eq(&pre, &pre_ref, &format!("multishard {name} prefill"));
            for i in 0..dec.len() {
                assert_bits_eq(
                    &dec[i],
                    &dec_ref[i],
                    &format!("multishard {name} decode {i}"),
                );
            }
            let st = shared.moe_cache_stats().unwrap();
            assert_eq!(st.uploads, st.misses, "{name}: {st:?}");
            if name != "full" {
                assert!(st.misses > 0, "{name}: {st:?}");
            }
            if name != "full" {
                assert!(st.evictions > 0, "{name}: {st:?}");
            }
        }
        let st_mid = multi_mid.moe_cache_stats().unwrap();
        assert_eq!(st_mid.shards, 3);
        assert_eq!(st_mid.slots, 5);
        assert_eq!(st_mid.uploaded_bytes, st_mid.misses * slot);
    }

    #[test]
    fn moe_gpu_quantized_source_parity_and_cache_invariance() {
        if skip("moe_gpu_quantized_source_parity_and_cache_invariance") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);

        // Q4_K source vs exact F32 source with identical seeded geometry.
        let mut f32_spec = TinyMoeSpec::q4k("qwen3moe");
        f32_spec.source_ty = GgmlType::F32;
        let q4k_spec = TinyMoeSpec::q4k("qwen3moe");
        let (f32_gguf, f32_cfg) = write_tiny_moe_model_in_memory("q4k-f32", &f32_spec);
        let (q4_gguf, q4_cfg) = write_tiny_moe_model_in_memory("q4k-src", &q4k_spec);
        let f32_gguf = Arc::new(f32_gguf);
        let q4_gguf = Arc::new(q4_gguf);
        let f32_shared = moe_shared(
            &f32_gguf,
            &f32_cfg,
            fmt,
            kv,
            1,
            f32_cfg.n_layer,
            full_budget(),
        );
        let q4_full = moe_shared(&q4_gguf, &q4_cfg, fmt, kv, 1, q4_cfg.n_layer, full_budget());
        let (f_pre, f_dec) = run_solo(&f32_shared, &prompt, &decode);
        let (q_pre, q_dec) = run_solo(&q4_full, &prompt, &decode);
        // Calibrate against the CPU reference's own F32 vs Q4_K difference:
        // the GPU comparison must stay in the same quantization-error range.
        let mut cpu_f32 =
            Runner::new(Arc::clone(&f32_gguf), f32_cfg.clone(), 64, KvCacheType::F16).unwrap();
        let mut cpu_q4 =
            Runner::new(Arc::clone(&q4_gguf), q4_cfg.clone(), 64, KvCacheType::F16).unwrap();
        let cpu_f_pre = cpu_f32.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let cpu_q_pre = cpu_q4.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let cpu_max_pre = max_abs_diff(&cpu_f_pre, &cpu_q_pre);
        let max_pre = max_abs_diff(&f_pre, &q_pre);
        let mut max_dec = 0f32;
        let mut greedy_eq = usize::from(greedy_argmax(&f_pre) == greedy_argmax(&q_pre));
        for i in 0..decode.len() {
            max_dec = max_dec.max(max_abs_diff(&f_dec[i], &q_dec[i]));
            greedy_eq += usize::from(greedy_argmax(&f_dec[i]) == greedy_argmax(&q_dec[i]));
        }
        eprintln!(
            "Q4_K source vs F32 source (F16 GPU weights): max prefill diff {max_pre} (CPU ref {cpu_max_pre}), max decode diff {max_dec}, greedy matches {greedy_eq}/{}",
            decode.len() + 1
        );
        assert!(max_pre.is_finite() && max_dec.is_finite());
        assert!(
            max_pre <= cpu_max_pre.max(0.02) * 2.0 + 0.02,
            "Q4_K prefill diff {max_pre} vs CPU ref {cpu_max_pre}"
        );
        assert!(
            max_dec <= cpu_max_pre.max(0.02) * 4.0 + 0.05,
            "Q4_K decode diff {max_dec} vs CPU ref {cpu_max_pre}"
        );
        assert!(
            greedy_eq >= decode.len() / 2,
            "too few greedy matches: {greedy_eq}"
        );

        // Cache invariance for the Q4_K-source fixture (bit-exact full vs
        // 1-slot and 5-slot caches).
        let layout = ExpertSlotLayout::new(&q4_cfg, fmt).unwrap();
        for slots in [1u64, 5] {
            let tiny = moe_shared(
                &q4_gguf,
                &q4_cfg,
                fmt,
                kv,
                1,
                q4_cfg.n_layer,
                layout.slot_bytes * slots,
            );
            let (pre, dec) = run_solo(&tiny, &prompt, &decode);
            assert_bits_eq(&pre, &q_pre, &format!("Q4_K source slots={slots} prefill"));
            for i in 0..decode.len() {
                assert_bits_eq(
                    &dec[i],
                    &q_dec[i],
                    &format!("Q4_K source slots={slots} decode {i}"),
                );
            }
            let st = tiny.moe_cache_stats().unwrap();
            assert!(st.misses > 0 && st.evictions > 0, "{st:?}");
        }

        // Q8_0 source vs F32 source (same small fixture geometry), with cache
        // invariance for the Q8_0-source fixture using Q8_0 GPU weights.
        let f32_small_spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let q8_small_spec = TinyMoeSpec::small("qwen3moe", GgmlType::Q8_0);
        let (sf32_gguf, sf32_cfg) = write_tiny_moe_model_in_memory("q8-f32", &f32_small_spec);
        let (sq8_gguf, sq8_cfg) = write_tiny_moe_model_in_memory("q8-src", &q8_small_spec);
        let sf32_gguf = Arc::new(sf32_gguf);
        let sq8_gguf = Arc::new(sq8_gguf);
        let s_f32 = moe_shared(
            &sf32_gguf,
            &sf32_cfg,
            fmt,
            kv,
            1,
            sf32_cfg.n_layer,
            full_budget(),
        );
        let s_q8 = moe_shared(
            &sq8_gguf,
            &sq8_cfg,
            fmt,
            kv,
            1,
            sq8_cfg.n_layer,
            full_budget(),
        );
        let (sf_pre, sf_dec) = run_solo(&s_f32, &prompt, &decode);
        let (sq_pre, sq_dec) = run_solo(&s_q8, &prompt, &decode);
        let mut cpu_sf = Runner::new(Arc::clone(&sf32_gguf), sf32_cfg.clone(), 64, kv).unwrap();
        let mut cpu_sq = Runner::new(Arc::clone(&sq8_gguf), sq8_cfg.clone(), 64, kv).unwrap();
        let cpu_sf_pre = cpu_sf.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let cpu_sq_pre = cpu_sq.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        let cpu_q8_max = max_abs_diff(&cpu_sf_pre, &cpu_sq_pre);
        let mut max_q8 = s_q8_max_diff(&sf_pre, &sq_pre, &sf_dec, &sq_dec);
        eprintln!(
            "Q8_0 source vs F32 source (F16 GPU weights): max diff {max_q8} (CPU ref {cpu_q8_max})"
        );
        // Calibrated to the CPU F32-vs-Q8_0 reference with headroom for
        // backend/driver reduction-order differences, plus a hard 0.1 cap.
        // Greedy tokens are asserted equal below.
        let calibrated_q8_bound = (cpu_q8_max.max(0.02) * 3.0 + 0.02).min(0.1);
        assert!(
            max_q8 <= calibrated_q8_bound,
            "Q8_0 source diff {max_q8} exceeds calibrated bound {calibrated_q8_bound} (CPU ref {cpu_q8_max})"
        );
        // Greedy tokens match on the conditioned fixture.
        assert_eq!(greedy_argmax(&sf_pre), greedy_argmax(&sq_pre));
        for i in 0..decode.len() {
            assert_eq!(
                greedy_argmax(&sf_dec[i]),
                greedy_argmax(&sq_dec[i]),
                "Q8_0 source decode {i}"
            );
        }
        let q8_layout = ExpertSlotLayout::new(&sq8_cfg, GpuWeightFormat::Q8_0).unwrap();
        let s_q8_full = moe_shared(
            &sq8_gguf,
            &sq8_cfg,
            GpuWeightFormat::Q8_0,
            kv,
            1,
            sq8_cfg.n_layer,
            full_budget(),
        );
        let s_q8_one = moe_shared(
            &sq8_gguf,
            &sq8_cfg,
            GpuWeightFormat::Q8_0,
            kv,
            1,
            sq8_cfg.n_layer,
            q8_layout.slot_bytes,
        );
        let (q8_pre, q8_dec) = run_solo(&s_q8_full, &prompt, &decode);
        let (q8p, q8d) = run_solo(&s_q8_one, &prompt, &decode);
        max_q8 = s_q8_max_diff(&q8_pre, &q8p, &q8_dec, &q8d);
        assert_eq!(
            max_q8, 0.0,
            "Q8_0 source/Q8_0 weights cache invariance diff {max_q8}"
        );
    }

    fn s_q8_max_diff(a_pre: &[f32], b_pre: &[f32], a_dec: &[Vec<f32>], b_dec: &[Vec<f32>]) -> f32 {
        let mut md = max_abs_diff(a_pre, b_pre);
        for (a, b) in a_dec.iter().zip(b_dec.iter()) {
            md = md.max(max_abs_diff(a, b));
        }
        md
    }

    #[test]
    fn moe_gpu_q4k_source_int8_kv_snapshot_roundtrip() {
        if skip("moe_gpu_q4k_source_int8_kv_snapshot_roundtrip") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::q4k("qwen3moe");
        let (gguf, cfg) = write_tiny_moe_model_in_memory("q4k-snap", &spec);
        let gguf = Arc::new(gguf);
        let shared = moe_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::Int8,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let prompt = prompt_tokens(6);
        let mut r0 = shared.create_runner(0).unwrap();
        let _pre = r0.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        let snap = r0.snapshot_kv_prefix(prompt.len()).unwrap();
        assert!(!snap.is_empty());
        let mut r1 = shared.create_runner(0).unwrap();
        r1.restore_kv_prefix(prompt.len(), &snap).unwrap();
        assert_eq!(r1.position(), prompt.len());
        let next = 37u32;
        let l0 = r0.forward_token(next, prompt.len()).unwrap().to_vec();
        let l1 = r1.forward_token(next, prompt.len()).unwrap().to_vec();
        assert_bits_eq(&l0, &l1, "Q4_K source + int8 KV restored runner");
        assert_eq!(l0.len(), cfg.n_vocab);
    }

    #[test]
    fn moe_gpu_topk_above_n_expert_clamps() {
        if skip("moe_gpu_topk_above_n_expert_clamps") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("topk-clamp", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(4);
        // Effective top_k is clamped to n_expert by routing/runner setup, so
        // an over-large config selects all experts and matches top_k=n_expert.
        let mut cfg_hi = cfg.clone();
        cfg_hi.n_expert_used = cfg.n_expert + 3;
        let mut cfg_all = cfg.clone();
        cfg_all.n_expert_used = cfg.n_expert;
        let hi = moe_shared(&gguf, &cfg_hi, fmt, kv, 1, cfg_hi.n_layer, full_budget());
        let all = moe_shared(&gguf, &cfg_all, fmt, kv, 1, cfg_all.n_layer, full_budget());
        let (hi_pre, hi_dec) = run_solo(&hi, &prompt, &decode);
        let (all_pre, all_dec) = run_solo(&all, &prompt, &decode);
        assert_bits_eq(&hi_pre, &all_pre, "topk>n_expert prefill");
        for i in 0..decode.len() {
            assert_bits_eq(
                &hi_dec[i],
                &all_dec[i],
                &format!("topk>n_expert decode {i}"),
            );
        }
        // 1-slot cache invariance for the clamped top-k config as well.
        let hi_one = moe_shared(
            &gguf,
            &cfg_hi,
            fmt,
            kv,
            1,
            cfg_hi.n_layer,
            ExpertSlotLayout::new(&cfg_hi, fmt).unwrap().slot_bytes,
        );
        let (one_pre, one_dec) = run_solo(&hi_one, &prompt, &decode);
        assert_bits_eq(&one_pre, &hi_pre, "topk>n_expert 1-slot prefill");
        for i in 0..decode.len() {
            assert_bits_eq(
                &one_dec[i],
                &hi_dec[i],
                &format!("topk>n_expert 1-slot {i}"),
            );
        }
        assert_eq!(
            hi.moe_cache_stats().unwrap().slots,
            (cfg_hi.n_layer * cfg_hi.n_expert) as u32
        );
    }

    #[test]
    fn moe_gpu_poison_blocks_before_kv_mutation_across_slots() {
        if skip("moe_gpu_poison_blocks_before_kv_mutation_across_slots") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("poison-entry", &spec);
        let gguf = Arc::new(gguf);
        let shared = moe_shared(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            KvCacheType::F16,
            2,
            cfg.n_layer,
            full_budget(),
        );
        let mut r_poisoned = shared.create_runner(0).unwrap();
        let mut r_slot1 = shared.create_runner(1).unwrap();
        let slot1_before = r_slot1.snapshot_kv_prefix(1).unwrap();
        assert!(shared.set_test_moe_pack_failure(Some("injected poison".into())));
        let err = r_poisoned.prefill_tokens(&[1, 2], 0, false).unwrap_err();
        assert!(err.to_string().contains("injected poison"), "{err}");
        shared.clear_test_moe_pack_failure();
        // Capture KV after the poisoning call; every later call must leave it
        // untouched (the entry barrier rejects before encoding attention/KV).
        let poisoned_before = r_poisoned.snapshot_kv_prefix(1).unwrap();
        assert_eq!(r_poisoned.position(), 0);

        let hidden = vec![0f32; cfg.n_embd];
        for (name, r) in [
            ("poisoned-slot", &mut r_poisoned),
            ("other-slot", &mut r_slot1),
        ] {
            let before = if name == "poisoned-slot" {
                poisoned_before.clone()
            } else {
                slot1_before.clone()
            };
            for err in [
                r.forward_token(3, 0).unwrap_err().to_string(),
                r.prefill_tokens(&[3, 4], 0, false).unwrap_err().to_string(),
                r.verify_tokens(&[5, 6], 0).unwrap_err().to_string(),
                r.forward_from_hidden(&hidden, 0, true)
                    .unwrap_err()
                    .to_string(),
            ] {
                assert!(err.contains("poisoned"), "{name}: {err}");
                assert_eq!(r.position(), 0, "{name}: position advanced");
                let after = r.snapshot_kv_prefix(1).unwrap();
                assert_eq!(after, before, "{name}: KV mutated by rejected call");
            }
        }
        let st = shared.moe_cache_stats().unwrap();
        assert!(st.poisoned.is_some());
        assert_eq!(st.uploads, st.misses);
    }
}

#[cfg(test)]
mod tests_raw {
    use super::tests::*;
    use super::*;
    use crate::config::{KvCacheType, MoeExpertFormat};
    use crate::forward::Runner;
    use crate::moe_cache::{
        resolve_expert_storage, ExpertSlotLayout, ExpertStorageMode, RawExpertKind, RawQuantType,
    };
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    // Dimension coverage: K-quant cases use e=512 / ffe=768 (gate/up 2 blocks,
    // down 3 blocks; Q6_K rows 420 B / 630 B with odd-block unaligned byte
    // offsets and row-end padding); 32-value-block cases use e=ffe=96
    // (Q8_0/Q4_0/Q5_0 rows 102/54/66 B padded to 26/14/17 words). Batch-2
    // also includes odd-block padded rows for Q2_0/Q1_0: 3-block rows
    // (e=192/ffe=384: 54 B -> 14 words = 56 B with 2 B zero padding) and
    // 1-block rows (e=64/ffe=128: 18 B -> 5 words = 20 B with 2 B padding).
    // Batch-3 adds TQ1_0/TQ2_0/NVFP4/PTQ1_0 multi-block and odd-block rows
    // (TQ1_0 54 B -> 14 words/block 1, 162 B -> 41 words/3 blocks; TQ2_0
    // 66 B -> 17 words/1 block, 198 B -> 50 words/3 blocks; NVFP4 36 B exact
    // (9 words/block); PTQ1_0 28 B exact (7 words/block)).
    pub(super) const RAW_CASES: [(&str, GgmlType, GgmlType, usize, usize); 52] = [
        ("raw-q4k", GgmlType::Q4_K, GgmlType::Q4_K, 512, 768),
        ("raw-q5k", GgmlType::Q5_K, GgmlType::Q5_K, 512, 768),
        ("raw-q6k", GgmlType::Q6_K, GgmlType::Q6_K, 512, 768),
        (
            "raw-mixed-q4k-q6k",
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            512,
            768,
        ),
        ("raw-q8_0", GgmlType::Q8_0, GgmlType::Q8_0, 96, 96),
        ("raw-q4_0", GgmlType::Q4_0, GgmlType::Q4_0, 96, 96),
        ("raw-q5_0", GgmlType::Q5_0, GgmlType::Q5_0, 96, 96),
        ("raw-q2k", GgmlType::Q2_K, GgmlType::Q2_K, 512, 768),
        ("raw-q3k", GgmlType::Q3_K, GgmlType::Q3_K, 512, 768),
        (
            "raw-mixed-q2k-q6k",
            GgmlType::Q2_K,
            GgmlType::Q6_K,
            512,
            768,
        ),
        ("raw-mxfp4", GgmlType::MXFP4, GgmlType::MXFP4, 96, 96),
        (
            "raw-mixed-q8_0-mxfp4",
            GgmlType::Q8_0,
            GgmlType::MXFP4,
            96,
            96,
        ),
        (
            "raw-iq2_xxs",
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XXS,
            512,
            768,
        ),
        ("raw-iq2_xs", GgmlType::IQ2_XS, GgmlType::IQ2_XS, 512, 768),
        (
            "raw-mixed-iq2_xxs-iq2_xs",
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            512,
            768,
        ),
        ("raw-iq4_xs", GgmlType::IQ4_XS, GgmlType::IQ4_XS, 512, 768),
        ("raw-iq2_s", GgmlType::IQ2_S, GgmlType::IQ2_S, 512, 768),
        (
            "raw-mixed-q4k-iq4_xs",
            GgmlType::Q4_K,
            GgmlType::IQ4_XS,
            512,
            768,
        ),
        (
            "raw-mixed-iq2_xxs-iq2_s",
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_S,
            512,
            768,
        ),
        ("raw-iq1_s", GgmlType::IQ1_S, GgmlType::IQ1_S, 512, 768),
        ("raw-iq1_m", GgmlType::IQ1_M, GgmlType::IQ1_M, 512, 768),
        (
            "raw-mixed-iq1_s-iq1_m",
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            512,
            768,
        ),
        // Batch-2 types: 32-value blocks use e=ffe=96 (3 blocks/row; 18 B
        // IQ4_NL rows pad 54 B -> 14 words); 64/128/256-value blocks use
        // e=512/ffe=768 for multi-block rows (Q8_K 2/3 blocks = 584/876 B;
        // Q2_0 8/12 blocks; Q1_0 4/6 blocks; IQ3_XXS 98 B -> 25 words/block
        // with alternating word offsets; IQ3_S 110 B -> 28 words/block).
        ("raw-q4_1", GgmlType::Q4_1, GgmlType::Q4_1, 96, 96),
        ("raw-q5_1", GgmlType::Q5_1, GgmlType::Q5_1, 96, 96),
        ("raw-q8_1", GgmlType::Q8_1, GgmlType::Q8_1, 96, 96),
        ("raw-iq4_nl", GgmlType::IQ4_NL, GgmlType::IQ4_NL, 96, 96),
        (
            "raw-mixed-q4_1-q5_1",
            GgmlType::Q4_1,
            GgmlType::Q5_1,
            96,
            96,
        ),
        ("raw-q8_k", GgmlType::Q8_K, GgmlType::Q8_K, 512, 768),
        ("raw-q2_0", GgmlType::Q2_0, GgmlType::Q2_0, 512, 768),
        ("raw-q1_0", GgmlType::Q1_0, GgmlType::Q1_0, 512, 768),
        (
            "raw-mixed-q2_0-q1_0",
            GgmlType::Q2_0,
            GgmlType::Q1_0,
            512,
            768,
        ),
        (
            "raw-iq3_xxs",
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_XXS,
            512,
            768,
        ),
        ("raw-iq3_s", GgmlType::IQ3_S, GgmlType::IQ3_S, 512, 768),
        (
            "raw-mixed-iq3_xxs-iq3_s",
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            512,
            768,
        ),
        (
            "raw-mixed-q8_k-iq4_nl",
            GgmlType::Q8_K,
            GgmlType::IQ4_NL,
            512,
            768,
        ),
        // Odd-block padded rows: Q2_0 block 64 (3 blocks = 192, 1 block = 64),
        // Q1_0 block 128 (3 blocks = 384, 1 block = 128). 18 B rows pad to
        // 5 words (1 block) or 14 words (3 blocks) with zeroed tail bytes.
        (
            "raw-q2_0-3blk-odd",
            GgmlType::Q2_0,
            GgmlType::Q2_0,
            192,
            192,
        ),
        (
            "raw-q1_0-3blk-odd",
            GgmlType::Q1_0,
            GgmlType::Q1_0,
            384,
            384,
        ),
        (
            "raw-mixed-q2_0-q1_0-3blk-odd",
            GgmlType::Q2_0,
            GgmlType::Q1_0,
            192,
            384,
        ),
        (
            "raw-mixed-q2_0-q1_0-1blk-odd",
            GgmlType::Q2_0,
            GgmlType::Q1_0,
            64,
            128,
        ),
        // Batch-3 types: TQ1_0 (256-value, 54 B), TQ2_0 (256-value, 66 B),
        // NVFP4 (64-value, 36 B), PTQ1_0 (128-value, 28 B). Multi-block rows
        // at e=512/ffe=768: TQ1_0 2/3 blocks = 108 B=27 w / 162 B -> 41 w;
        // TQ2_0 132 B=33 w / 198 B -> 50 w; NVFP4 8/12 blocks = 288 B=72 w /
        // 432 B=108 w; PTQ1_0 4/6 blocks = 112 B=28 w / 168 B=42 w.
        ("raw-tq1_0", GgmlType::TQ1_0, GgmlType::TQ1_0, 512, 768),
        ("raw-tq2_0", GgmlType::TQ2_0, GgmlType::TQ2_0, 512, 768),
        ("raw-nvfp4", GgmlType::NVFP4, GgmlType::NVFP4, 512, 768),
        ("raw-ptq1_0", GgmlType::PTQ1_0, GgmlType::PTQ1_0, 512, 768),
        (
            "raw-mixed-tq1_0-ptq1_0",
            GgmlType::TQ1_0,
            GgmlType::PTQ1_0,
            512,
            768,
        ),
        (
            "raw-mixed-nvfp4-tq2_0",
            GgmlType::NVFP4,
            GgmlType::TQ2_0,
            512,
            768,
        ),
        (
            "raw-mixed-ptq1_0-nvfp4",
            GgmlType::PTQ1_0,
            GgmlType::NVFP4,
            512,
            768,
        ),
        // Odd-block rows: TQ1_0 3 blocks 162->164 B (41 w) / 1 block 54->56 B
        // (14 w); TQ2_0 3 blocks 198->200 B (50 w) / 1 block 66->68 B (17 w);
        // NVFP4 3 blocks 108 B (27 w); PTQ1_0 1 block 28 B (7 w).
        (
            "raw-tq1_0-3blk-odd",
            GgmlType::TQ1_0,
            GgmlType::TQ1_0,
            768,
            768,
        ),
        (
            "raw-tq2_0-3blk-odd",
            GgmlType::TQ2_0,
            GgmlType::TQ2_0,
            768,
            768,
        ),
        (
            "raw-mixed-tq1_0-tq2_0-1blk-odd",
            GgmlType::TQ1_0,
            GgmlType::TQ2_0,
            256,
            256,
        ),
        (
            "raw-ptq1_0-1blk",
            GgmlType::PTQ1_0,
            GgmlType::PTQ1_0,
            128,
            128,
        ),
        ("raw-nvfp4-3blk", GgmlType::NVFP4, GgmlType::NVFP4, 192, 192),
        (
            "raw-mixed-nvfp4-ptq1_0-odd",
            GgmlType::NVFP4,
            GgmlType::PTQ1_0,
            192,
            128,
        ),
    ];

    fn expected_kind(gate: GgmlType, down: GgmlType) -> RawExpertKind {
        RawExpertKind {
            gate_ty: RawQuantType::from_ggml(gate).unwrap(),
            down_ty: RawQuantType::from_ggml(down).unwrap(),
        }
    }

    pub(super) fn top2_margin(v: &[f32]) -> f32 {
        assert!(v.len() >= 2, "top2_margin requires at least two logits");
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for &x in v {
            assert!(x.is_finite(), "top2_margin: non-finite logit {x}");
            if x > best {
                second = best;
                best = x;
            } else if x > second {
                second = x;
            }
        }
        let margin = best - second;
        assert!(
            margin.is_finite(),
            "top2_margin: non-finite margin {margin} (best {best}, second {second})"
        );
        margin
    }

    /// Argmax/greedy parity: a mismatch is allowed only for a near tie where
    /// both CPU and GPU top-2 margins are <= min(5e-3, 2 * max_abs_diff).
    pub(super) fn assert_argmax_close(
        what: &str,
        cpu: &[f32],
        gpu: &[f32],
        max_abs_diff: f32,
    ) -> bool {
        assert_eq!(cpu.len(), gpu.len(), "{what}: logits length mismatch");
        assert!(
            cpu.iter().all(|v| v.is_finite()),
            "{what}: non-finite CPU logits"
        );
        assert!(
            gpu.iter().all(|v| v.is_finite()),
            "{what}: non-finite GPU logits"
        );
        assert!(
            max_abs_diff.is_finite() && max_abs_diff >= 0.0,
            "{what}: invalid max abs diff {max_abs_diff}"
        );
        let ct = greedy_argmax(cpu);
        let gt = greedy_argmax(gpu);
        if ct == gt {
            return true;
        }
        let limit = 5e-3f32.min(2.0 * max_abs_diff);
        let cm = top2_margin(cpu);
        let gm = top2_margin(gpu);
        assert!(
            cm <= limit && gm <= limit,
            "{what}: argmax mismatch cpu={ct} gpu={gt} (cpu margin {cm}, gpu margin {gm}, limit {limit}, max diff {max_abs_diff})"
        );
        false
    }

    #[test]
    fn moe_gpu_raw_all_types_solo_cache_invariance_and_cpu_parity() {
        if skip("moe_gpu_raw_all_types_solo_cache_invariance_and_cpu_parity") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        let kv = KvCacheType::F16;
        let fmt = GpuWeightFormat::F16;
        for (tag, gate_ty, down_ty, e, ffe) in RAW_CASES {
            let spec =
                TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate_ty, gate_ty, down_ty, e, ffe);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let gguf = Arc::new(gguf);
            let storage = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, fmt).unwrap();
            let kind = expected_kind(gate_ty, down_ty);
            assert_eq!(
                storage,
                ExpertStorageMode::Raw(kind),
                "{tag}: resolved storage"
            );
            let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            let packed_layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            assert!(layout.slot_bytes < packed_layout.slot_bytes, "{tag}");

            let full =
                moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
            let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
            assert_eq!(pre_ref.len(), cfg.n_vocab, "{tag}");
            assert!(
                pre_ref.iter().all(|v| v.is_finite()),
                "{tag} prefill non-finite"
            );
            for (i, row) in dec_ref.iter().enumerate() {
                assert_eq!(row.len(), cfg.n_vocab);
                assert!(
                    row.iter().all(|v| v.is_finite()),
                    "{tag} decode {i} non-finite"
                );
            }
            let st_full = full.moe_cache_stats().unwrap();
            assert_eq!(
                st_full.storage.as_deref(),
                Some("raw"),
                "{tag}: {st_full:?}"
            );
            assert_eq!(st_full.gate_type.as_deref(), Some(kind.gate_ty.name()));
            assert_eq!(st_full.down_type.as_deref(), Some(kind.down_ty.name()));
            assert_eq!(
                st_full.expert_format.as_deref(),
                Some(format!("{}/{}", kind.gate_ty.name(), kind.down_ty.name()).as_str())
            );
            assert_eq!(st_full.slot_bytes, Some(layout.slot_bytes));
            assert_eq!(st_full.evictions, 0, "{tag}");
            assert_eq!(st_full.uploads, st_full.misses);
            assert_eq!(st_full.uploaded_bytes, st_full.misses * layout.slot_bytes);
            let keys = (cfg.n_layer * cfg.n_expert) as u32;
            assert_eq!(st_full.slots, keys);

            // Bit-exact cache invariance: full vs 1 slot and top-k slots.
            for slots in [1u64, cfg.n_expert_used as u64] {
                let tiny = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    layout.slot_bytes * slots,
                );
                let (pre, dec) = run_solo(&tiny, &prompt, &decode);
                assert_bits_eq(&pre, &pre_ref, &format!("{tag} slots={slots} prefill"));
                for i in 0..dec.len() {
                    assert_bits_eq(
                        &dec[i],
                        &dec_ref[i],
                        &format!("{tag} slots={slots} decode {i}"),
                    );
                }
                let st = tiny.moe_cache_stats().unwrap();
                assert_eq!(st.slots as u64, slots, "{tag}");
                assert!(st.misses > 0 && st.uploads == st.misses, "{tag}: {st:?}");
                assert!(st.evictions > 0 || slots >= keys as u64, "{tag}: {st:?}");
                assert_eq!(st.uploaded_bytes, st.misses * layout.slot_bytes);
            }

            // CPU reference parity on the conditioned tiny fixture.
            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let cpu_pre = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            let pre_diff = max_abs_diff(&cpu_pre, &pre_ref);
            assert!(
                pre_diff <= 1e-2,
                "{tag}: raw GPU vs CPU prefill max diff {pre_diff} > 1e-2"
            );
            assert_argmax_close(&format!("{tag}: prefill"), &cpu_pre, &pre_ref, pre_diff);
            let mut max_dec_diff = 0f32;
            for (step, &dtok) in decode.iter().enumerate() {
                let pos = prompt.len() + step;
                let cl = cpu.forward_token(dtok, pos).unwrap().to_vec();
                let gl = &dec_ref[step];
                let d = max_abs_diff(&cl, gl);
                max_dec_diff = max_dec_diff.max(d);
                assert!(
                    d <= 1.5e-2,
                    "{tag}: raw GPU vs CPU decode {step} max diff {d} > 1.5e-2"
                );
                assert_argmax_close(&format!("{tag}: decode {step}"), &cl, gl, d);
            }
            // Greedy-token generation parity: feed the same greedily chosen
            // tokens to fresh CPU/GPU runners step by step.
            let mut cpu_g = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let mut gpu_g = full.create_runner(0).unwrap();
            let cpu_pre_g = cpu_g.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            let gpu_pre_g = gpu_g.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            let pre_g_diff = max_abs_diff(&cpu_pre_g, &gpu_pre_g);
            assert_argmax_close(
                &format!("{tag}: greedy prefill"),
                &cpu_pre_g,
                &gpu_pre_g,
                pre_g_diff,
            );
            let mut tok = greedy_argmax(&cpu_pre_g);
            let mut greedy_eq = 0usize;
            for step in 0..6usize {
                let pos = prompt.len() + step;
                let cl = cpu_g.forward_token(tok, pos).unwrap().to_vec();
                let gl = gpu_g.forward_token(tok, pos).unwrap().to_vec();
                let d = max_abs_diff(&cl, &gl);
                assert!(
                    d <= 1.5e-2,
                    "{tag}: greedy parity step {step} max diff {d} > 1.5e-2"
                );
                if assert_argmax_close(&format!("{tag}: greedy step {step}"), &cl, &gl, d) {
                    greedy_eq += 1;
                } else {
                    eprintln!(
                        "{tag}: near-tie greedy mismatch step {step} (max diff {d}, limit {})",
                        5e-3f32.min(2.0 * d)
                    );
                }
                tok = greedy_argmax(&cl);
            }
            assert!(
                greedy_eq >= 5,
                "{tag}: only {greedy_eq}/6 greedy tokens matched"
            );
            eprintln!(
                "{tag}: raw slot {} B vs packed f16 {} B ({:.2}x smaller); CPU parity prefill diff {pre_diff}, decode max {max_dec_diff}, greedy {greedy_eq}/6",
                layout.slot_bytes,
                packed_layout.slot_bytes,
                packed_layout.slot_bytes as f64 / layout.slot_bytes as f64
            );
        }
    }
}

#[cfg(test)]
mod tests_raw_more {
    use super::tests::*;
    use super::tests_raw::{assert_argmax_close, RAW_CASES};
    use super::*;
    use crate::config::{KvCacheType, MoeExpertFormat};
    use crate::forward::Runner;
    use crate::moe_cache::{
        resolve_expert_storage, ExpertSlotLayout, ExpertStorageMode, RawExpertKind, RawQuantType,
    };
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    fn raw_kind(gate: GgmlType, down: GgmlType) -> RawExpertKind {
        RawExpertKind {
            gate_ty: RawQuantType::from_ggml(gate).unwrap(),
            down_ty: RawQuantType::from_ggml(down).unwrap(),
        }
    }

    fn fixture(
        tag: &str,
        gate: GgmlType,
        down: GgmlType,
        e: usize,
        ffe: usize,
    ) -> (Arc<GgufFile>, ModelConfig, ExpertStorageMode) {
        let spec = TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate, gate, down, e, ffe);
        let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
        let gguf = Arc::new(gguf);
        let storage =
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, GpuWeightFormat::F16)
                .unwrap();
        assert_eq!(storage, ExpertStorageMode::Raw(raw_kind(gate, down)));
        (gguf, cfg, storage)
    }

    #[test]
    fn moe_gpu_raw_batch_prefill_verify_all_types_and_int8_kv() {
        if skip("moe_gpu_raw_batch_prefill_verify_all_types_and_int8_kv") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let prompt = prompt_tokens(40);
        let decode = decode_tokens(4);
        let prefix = prompt_tokens(6);
        let drafts = decode_tokens(8);
        for (tag, gate_ty, down_ty, e, ffe) in RAW_CASES {
            let (gguf, cfg, storage) = fixture(tag, gate_ty, down_ty, e, ffe);
            let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            for kv in [KvCacheType::F16, KvCacheType::Int8] {
                let full = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                );
                let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
                assert!(
                    pre_ref.iter().all(|v| v.is_finite()),
                    "{tag} {kv:?} batch prefill non-finite"
                );
                for (i, row) in dec_ref.iter().enumerate() {
                    assert!(
                        row.iter().all(|v| v.is_finite()),
                        "{tag} {kv:?} batch decode {i} non-finite"
                    );
                }
                let tiny = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    layout.slot_bytes,
                );
                let (pre, dec) = run_solo(&tiny, &prompt, &decode);
                assert_bits_eq(&pre, &pre_ref, &format!("{tag} {kv:?} batch prefill"));
                for i in 0..dec.len() {
                    assert_bits_eq(&dec[i], &dec_ref[i], &format!("{tag} {kv:?} decode {i}"));
                }
                let st = tiny.moe_cache_stats().unwrap();
                assert_eq!(st.storage.as_deref(), Some("raw"));
                assert_eq!(st.slot_bytes, Some(layout.slot_bytes));
                assert!(st.misses > 0 && st.evictions > 0, "{tag} {kv:?}: {st:?}");
                assert_eq!(st.uploads, st.misses);
                assert_eq!(st.uploaded_bytes, st.misses * layout.slot_bytes);

                // Speculative verify rows 1..=8: bit-identical full vs 1 slot.
                let full_v = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                );
                let mut rf = full_v.create_runner(0).unwrap();
                let rf_pre = rf.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
                let tiny_v = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    layout.slot_bytes,
                );
                let mut rt = tiny_v.create_runner(0).unwrap();
                let rt_pre = rt.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
                assert_bits_eq(&rf_pre, &rt_pre, &format!("{tag} {kv:?} verify prefill"));
                assert!(
                    rf_pre.iter().all(|v| v.is_finite()),
                    "{tag} {kv:?} verify prefill non-finite"
                );
                let mut cpu_verify_rows: Option<Vec<f32>> = None;
                if kv == KvCacheType::F16 {
                    // CPU parity on batch prefill + verify rows (a few rows),
                    // not just GPU cache invariance.
                    let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
                    let cpu_pre = cpu.prefill_batch(&prefix, 0, true).unwrap().unwrap();
                    let d = max_abs_diff(&cpu_pre, &rf_pre);
                    assert!(d <= 1e-2, "{tag} batch verify prefill CPU diff {d}");
                    let _ =
                        assert_argmax_close(&format!("{tag} verify prefill"), &cpu_pre, &rf_pre, d);
                    cpu_verify_rows = Some(cpu.verify_batch(&drafts[..4], prefix.len()).unwrap());
                    if tag == "raw-mixed-q4k-q6k" {
                        let mut cpu_b =
                            Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
                        let cpu_batch = cpu_b.prefill_batch(&prompt, 0, true).unwrap().unwrap();
                        let bd = max_abs_diff(&cpu_batch, &pre_ref);
                        assert!(bd <= 2e-2, "{tag} chunked CPU batch prefill diff {bd}");
                        let _ = assert_argmax_close(
                            &format!("{tag} chunked batch prefill"),
                            &cpu_batch,
                            &pre_ref,
                            bd,
                        );
                    }
                }
                let mut rows_f4: Option<Vec<f32>> = None;
                for b in 1..=8usize {
                    let rows_f = rf.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                    let rows_t = rt.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                    assert_eq!(rows_f.len(), b * cfg.n_vocab);
                    assert_eq!(rows_t.len(), b * cfg.n_vocab);
                    assert_bits_eq(&rows_f, &rows_t, &format!("{tag} {kv:?} verify rows={b}"));
                    assert!(
                        rows_f.iter().all(|v| v.is_finite()),
                        "{tag} {kv:?} verify rows={b} non-finite"
                    );
                    if b == 4 {
                        rows_f4 = Some(rows_f.clone());
                    }
                    rf.rewind(prefix.len());
                    rt.rewind(prefix.len());
                }
                if let Some(cpu_rows) = cpu_verify_rows {
                    let gpu_rows = rows_f4.expect("b=4 verify rows");
                    assert_eq!(cpu_rows.len(), 4 * cfg.n_vocab);
                    for row in 0..4 {
                        let c = &cpu_rows[row * cfg.n_vocab..(row + 1) * cfg.n_vocab];
                        let g = &gpu_rows[row * cfg.n_vocab..(row + 1) * cfg.n_vocab];
                        let d = max_abs_diff(c, g);
                        assert!(
                            d <= 1.5e-2,
                            "{tag} verify row {row} CPU vs GPU diff {d} > 1.5e-2"
                        );
                        let _ = assert_argmax_close(&format!("{tag} verify row {row}"), c, g, d);
                    }
                }
                let st_v = tiny_v.moe_cache_stats().unwrap();
                assert!(
                    st_v.misses > 0 && st_v.evictions > 0,
                    "{tag} {kv:?}: {st_v:?}"
                );
                assert_eq!(st_v.uploads, st_v.misses);
            }
        }
    }

    #[test]
    fn moe_gpu_raw_forced_multiwave_and_multishard_all_types() {
        if skip("moe_gpu_raw_forced_multiwave_and_multishard_all_types") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let prompt = prompt_tokens(14);
        let decode = decode_tokens(4);
        for (tag, gate_ty, down_ty, e, ffe) in RAW_CASES {
            let (gguf, cfg, storage) = fixture(tag, gate_ty, down_ty, e, ffe);
            let slot = ExpertSlotLayout::from_storage(&cfg, storage)
                .unwrap()
                .slot_bytes;
            let baseline =
                moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
            let (pre_ref, dec_ref) = run_solo(&baseline, &prompt, &decode);
            let keys = (cfg.n_layer * cfg.n_expert) as u32;
            assert_eq!(baseline.moe_cache_stats().unwrap().slots, keys);

            // Forced wave cap 2: full cache and 1-slot cache both bit-exact.
            let (wave_full, wave_one) = {
                let _override = TestWaveCapOverride::set(2);
                let full = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                );
                let one = moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, slot);
                (full, one)
            };
            assert_eq!(wave_full.moe.as_ref().unwrap().wave_cap, 2, "{tag}");
            assert_eq!(wave_one.moe.as_ref().unwrap().wave_cap, 1, "{tag}");
            for (name, shared) in [("wave-full", &wave_full), ("wave-one", &wave_one)] {
                let (pre, dec) = run_solo(shared, &prompt, &decode);
                assert_bits_eq(&pre, &pre_ref, &format!("{tag} {name} prefill"));
                for i in 0..dec.len() {
                    assert_bits_eq(&dec[i], &dec_ref[i], &format!("{tag} {name} decode {i}"));
                }
            }
            let st_wave = wave_full.moe_cache_stats().unwrap();
            assert_eq!(st_wave.storage.as_deref(), Some("raw"));
            assert!(st_wave.uploads == st_wave.misses, "{tag}: {st_wave:?}");

            // Forced 2-slot shards: 5-slot cache -> exact [2,2,1] shards.
            let (shard_full, shard_mid, shard_one) = {
                let _override = TestMoeShardCapOverride::set(2);
                let full = moe_shared_storage(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                );
                let mid =
                    moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, 5 * slot);
                let one = moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, slot);
                (full, mid, one)
            };
            let full_plan = &shard_full.moe.as_ref().unwrap().plan;
            assert_eq!(full_plan.shards, (keys / 2).max(1), "{tag}");
            assert_eq!(full_plan.shard_slots, vec![2; (keys / 2) as usize], "{tag}");
            assert_eq!(full_plan.total_bytes, u64::from(keys) * slot, "{tag}");
            let mid_plan = &shard_mid.moe.as_ref().unwrap().plan;
            assert_eq!(mid_plan.shards, 3, "{tag}");
            assert_eq!(mid_plan.shard_slots, vec![2, 2, 1], "{tag}");
            assert_eq!(mid_plan.total_bytes, 5 * slot, "{tag}");
            let sizes: Vec<u64> = shard_mid
                .moe
                .as_ref()
                .unwrap()
                .shards
                .iter()
                .map(|b| b.size())
                .collect();
            assert_eq!(sizes, vec![2 * slot, 2 * slot, slot], "{tag}");
            assert_eq!(shard_one.moe.as_ref().unwrap().plan.shards, 1);
            for (name, shared) in [
                ("shard-full", &shard_full),
                ("shard-mid", &shard_mid),
                ("shard-one", &shard_one),
            ] {
                let (pre, dec) = run_solo(shared, &prompt, &decode);
                assert_bits_eq(&pre, &pre_ref, &format!("{tag} {name} prefill"));
                for i in 0..dec.len() {
                    assert_bits_eq(&dec[i], &dec_ref[i], &format!("{tag} {name} decode {i}"));
                }
                let st = shared.moe_cache_stats().unwrap();
                assert_eq!(st.storage.as_deref(), Some("raw"));
                assert_eq!(st.uploads, st.misses, "{tag} {name}");
                assert_eq!(st.uploaded_bytes, st.misses * slot);
            }
            assert!(shard_mid.moe_cache_stats().unwrap().evictions > 0, "{tag}");
        }
    }

    #[test]
    fn moe_gpu_raw_hybrid_suffix_and_int8_kv_snapshot_roundtrip() {
        if skip("moe_gpu_raw_hybrid_suffix_and_int8_kv_snapshot_roundtrip") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Mixed Q4_K gate/up + Q6_K down (target Q4_K_M-style layout) with
        // multi-block rows: e=512 (2 blocks) and down cols ffe=768 (3 blocks).
        let (gguf, cfg, storage) =
            fixture("raw-hybrid-snap", GgmlType::Q4_K, GgmlType::Q6_K, 512, 768);
        let fmt = GpuWeightFormat::F16;
        let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        let kv = KvCacheType::F16;
        let all = moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
        let (pre_ref, _) = run_solo(&all, &prompt, &decode);
        assert!(
            pre_ref.iter().all(|v| v.is_finite()),
            "raw hybrid prefill reference non-finite"
        );

        // Hybrid raw suffix: 1 GPU layer (last) + 1 CPU prefix layer.
        let hybrid = Arc::new(
            GpuShared::new(
                &gguf,
                cfg.clone(),
                64,
                fmt,
                1,
                kv,
                1,
                None,
                0x7777_8888_9999_aaaa,
                full_budget(),
                Some(storage),
                MoeFastPath::Off,
            )
            .unwrap(),
        );
        assert_eq!(hybrid.moe.as_ref().unwrap().plan.layout.storage, storage);
        let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
        let mut gpu = hybrid.create_runner(0).unwrap();
        let prefix_layers = gpu.first_layer();
        assert_eq!(prefix_layers, 1);
        let mut h_logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            let hidden = cpu.forward_prefix_hidden(tok, i, prefix_layers).unwrap();
            let want = i + 1 == prompt.len();
            if let Some(l) = gpu.forward_from_hidden(&hidden, i, want).unwrap() {
                h_logits = l.to_vec();
            }
        }
        assert_eq!(h_logits.len(), cfg.n_vocab);
        assert!(
            h_logits.iter().all(|v| v.is_finite()),
            "raw hybrid prefill non-finite"
        );
        let max_pre = max_abs_diff(&h_logits, &pre_ref);
        assert!(max_pre <= 1e-2, "raw hybrid prefill diff {max_pre}");
        let _ = assert_argmax_close("raw hybrid prefill", &h_logits, &pre_ref, max_pre);
        // Greedy-token parity: feed the same greedily chosen tokens to the
        // hybrid raw suffix runner and an all-GPU raw runner.
        let mut all_g = all.create_runner(0).unwrap();
        let all_pre = all_g.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        assert!(
            all_pre.iter().all(|v| v.is_finite()),
            "raw hybrid all-GPU prefill non-finite"
        );
        let d_all_pre = max_abs_diff(&h_logits, &all_pre);
        let _ = assert_argmax_close(
            "raw hybrid vs all-GPU prefill",
            &h_logits,
            &all_pre,
            d_all_pre,
        );
        let mut tok = greedy_argmax(&h_logits);
        let mut max_dec = 0f32;
        let mut greedy_eq = 0usize;
        for step in 0..6usize {
            let pos = prompt.len() + step;
            let hidden = cpu.forward_prefix_hidden(tok, pos, prefix_layers).unwrap();
            let hl = gpu
                .forward_from_hidden(&hidden, pos, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let al = all_g.forward_token(tok, pos).unwrap().to_vec();
            assert!(
                hl.iter().all(|v| v.is_finite()) && al.iter().all(|v| v.is_finite()),
                "raw hybrid step {step} non-finite logits"
            );
            let d = max_abs_diff(&hl, &al);
            max_dec = max_dec.max(d);
            assert!(d <= 2e-2, "raw hybrid vs all-GPU step {step} diff {d}");
            if assert_argmax_close(&format!("raw hybrid greedy step {step}"), &hl, &al, d) {
                greedy_eq += 1;
            }
            tok = greedy_argmax(&hl);
        }
        assert!(
            greedy_eq >= 5,
            "raw hybrid greedy tokens {greedy_eq}/6 matched"
        );
        eprintln!(
            "raw mixed hybrid: prefill diff {max_pre}, greedy decode max diff {max_dec}, greedy {greedy_eq}/6"
        );

        // Raw + int8 KV snapshot restore is bit-exact across shared contexts.
        let kv_i8 = KvCacheType::Int8;
        let s0 = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            kv_i8,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let mut r0 = s0.create_runner(0).unwrap();
        let pre0 = r0.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
        let snap = r0.snapshot_kv_prefix(prompt.len()).unwrap();
        assert!(!snap.is_empty());
        let s1 = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            kv_i8,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let mut r1 = s1.create_runner(0).unwrap();
        r1.restore_kv_prefix(prompt.len(), &snap).unwrap();
        assert_eq!(r1.position(), prompt.len());
        let next = 37u32;
        let l0 = r0.forward_token(next, prompt.len()).unwrap().to_vec();
        let l1 = r1.forward_token(next, prompt.len()).unwrap().to_vec();
        assert_bits_eq(&l0, &l1, "raw mixed + int8 KV restored runner");
        assert_eq!(pre0.len(), cfg.n_vocab);
        assert!(pre0.iter().all(|v| v.is_finite()));
        assert!(
            l0.iter().all(|v| v.is_finite()) && l1.iter().all(|v| v.is_finite()),
            "raw mixed + int8 KV restored logits non-finite"
        );
        let st = s1.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert_eq!(st.gate_type.as_deref(), Some("Q4_K"));
        assert_eq!(st.down_type.as_deref(), Some("Q6_K"));
        assert_eq!(st.slot_bytes, Some(layout.slot_bytes));
        // Hybrid raw context also uses raw storage and reports the raw type.
        let hst = hybrid.moe_cache_stats().unwrap();
        assert_eq!(hst.storage.as_deref(), Some("raw"));
        assert_eq!(hst.gate_type.as_deref(), Some("Q4_K"));
        assert_eq!(hst.down_type.as_deref(), Some("Q6_K"));
    }

    #[test]
    fn moe_gpu_raw_poison_failstop() {
        if skip("moe_gpu_raw_poison_failstop") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage) = fixture("raw-poison", GgmlType::Q4_K, GgmlType::Q6_K, 512, 768);
        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let mut runner = shared.create_runner(0).unwrap();
        assert!(shared.set_test_moe_pack_failure(Some("injected raw copy failure".into())));
        let err = runner.prefill_tokens(&[1, 2], 0, false).unwrap_err();
        assert!(
            err.to_string().contains("injected raw copy failure"),
            "{err}"
        );
        let st = shared.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert!(st
            .poisoned
            .as_deref()
            .is_some_and(|m| m.contains("injected raw copy failure")));
        shared.clear_test_moe_pack_failure();
        // Poison is fail-stop: later calls reject before encoding/KV mutation.
        let err = runner.forward_token(3, 0).unwrap_err();
        assert!(err.to_string().contains("poisoned"), "{err}");
        assert_eq!(runner.position(), 0);
    }

    #[test]
    fn moe_gpu_raw_copy_failure_after_acquire_poisons_and_blocks_sibling() {
        if skip("moe_gpu_raw_copy_failure_after_acquire_poisons_and_blocks_sibling") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage) =
            fixture("raw-copy-poison", GgmlType::Q4_K, GgmlType::Q6_K, 512, 768);

        // Hit-only waves must not consume the copy-failure hook: warm a full
        // cache until every key is resident, arm the hook, then run a step
        // that only hits cached experts.
        let warm = moe_shared_storage(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let mut warm_runner = warm.create_runner(0).unwrap();
        warm_runner
            .prefill_tokens(&[1, 2, 3, 4, 5, 6], 0, false)
            .unwrap();
        let all_keys = warm.moe_cache_stats().unwrap().slots as u64;
        let mut pos = 6usize;
        while warm.moe_cache_stats().unwrap().misses < all_keys {
            assert!(pos < 48, "fixture never routed all expert keys");
            let logits = warm_runner
                .forward_token(((pos * 7 + 3) % 61) as u32 + 1, pos)
                .unwrap();
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "warm decode logits non-finite"
            );
            pos += 1;
        }
        let before = warm.moe_cache_stats().unwrap();
        assert!(warm.set_test_moe_copy_failure(Some(
            "hit-only wave must not consume copy-failure hook".into()
        )));
        let hit_logits = warm_runner.forward_token(5, pos).unwrap();
        assert!(
            hit_logits.iter().all(|v| v.is_finite()),
            "hit-only decode logits non-finite"
        );
        let after = warm.moe_cache_stats().unwrap();
        assert_eq!(after.misses, before.misses, "{after:?}");
        assert_eq!(after.uploads, before.uploads, "{after:?}");
        assert!(after.poisoned.is_none(), "{after:?}");
        {
            let state = warm.moe.as_ref().unwrap().state.lock().unwrap();
            assert!(
                state.test_fail_copy.is_some(),
                "hit-only wave consumed the copy-failure hook"
            );
        }
        warm.clear_test_moe_copy_failure();

        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            GpuWeightFormat::F16,
            storage,
            KvCacheType::F16,
            2,
            cfg.n_layer,
            full_budget(),
        );
        let mut r0 = shared.create_runner(0).unwrap();
        let mut r1 = shared.create_runner(1).unwrap();
        assert!(shared
            .set_test_moe_copy_failure(Some("injected raw copy failure after acquire".into())));
        let err = r0.prefill_tokens(&[1, 2], 0, false).unwrap_err();
        assert!(
            err.to_string()
                .contains("injected raw copy failure after acquire"),
            "{err}"
        );
        shared.clear_test_moe_copy_failure();
        let st = shared.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert!(st.misses > 0, "{st:?}");
        assert_eq!(st.uploads, 0, "{st:?}");
        assert_eq!(st.uploaded_bytes, 0, "{st:?}");
        assert!(st
            .poisoned
            .as_deref()
            .is_some_and(|m| m.contains("injected raw copy failure after acquire")));
        {
            let state = shared.moe.as_ref().unwrap().state.lock().unwrap();
            if let Some(ring) = &state.upload_ring {
                assert!(
                    !ring.has_in_flight(),
                    "failed raw copy must not leave ring slots in flight"
                );
            }
        }
        // Sibling slot sharing the cache rejects before encoding/KV mutation.
        let err = r1.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");
        assert_eq!(r1.position(), 0);
    }
}

#[cfg(test)]
mod tests_raw_edge {
    use super::tests::*;
    use super::tests_raw::{assert_argmax_close, RAW_CASES};
    use super::*;
    use crate::config::{KvCacheType, MoeExpertFormat};
    use crate::forward::Runner;
    use crate::moe_cache::{
        resolve_expert_storage, ExpertSlotLayout, ExpertStorageMode, RawExpertKind, RawQuantType,
    };
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    fn raw_kind(gate: GgmlType, down: GgmlType) -> RawExpertKind {
        RawExpertKind {
            gate_ty: RawQuantType::from_ggml(gate).unwrap(),
            down_ty: RawQuantType::from_ggml(down).unwrap(),
        }
    }

    #[test]
    fn moe_gpu_raw_q6k_negative_scales_and_multiblock_parity() {
        if skip("moe_gpu_raw_q6k_negative_scales_and_multiblock_parity") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // e=512 / ffe=768: gate/up rows have 2 Q6_K blocks (420 B -> 105
        // words), down rows have 3 blocks (630 B -> 158 words); encoder-output
        // Q6_K sub-block scales are patched to include negative i8 values
        // (raw bytes >= 128).
        let spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q6_K,
            GgmlType::Q6_K,
            GgmlType::Q6_K,
            512,
            768,
        )
        .with_q6k_negative_scales();
        let (gguf, cfg) = write_tiny_moe_model_in_memory("raw-q6k-negsc", &spec);
        let gguf = Arc::new(gguf);
        let storage =
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, GpuWeightFormat::F16)
                .unwrap();
        assert_eq!(
            storage,
            ExpertStorageMode::Raw(raw_kind(GgmlType::Q6_K, GgmlType::Q6_K))
        );
        // Verify the fixture really contains negative (>= 128) scale bytes.
        let tensors = expert_tensors(&gguf, 0).unwrap();
        assert!(
            tensors
                .gate
                .1
                .chunks_exact(210)
                .any(|b| b[192..208].iter().any(|&x| x >= 128)),
            "fixture must contain negative Q6_K scale bytes"
        );
        let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        assert_eq!(layout.row_words_embd, 105);
        assert_eq!(layout.row_words_ff, 158);
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        let full = moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
        let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
        assert!(
            pre_ref.iter().all(|v| v.is_finite()),
            "Q6_K neg-sc prefill non-finite"
        );
        for (i, row) in dec_ref.iter().enumerate() {
            assert!(
                row.iter().all(|v| v.is_finite()),
                "Q6_K neg-sc decode {i} non-finite"
            );
        }
        for (slots, cache) in [
            (1u32, layout.slot_bytes),
            (
                cfg.n_expert_used as u32,
                layout.slot_bytes * cfg.n_expert_used as u64,
            ),
        ] {
            let tiny = moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, cache);
            let (pre, dec) = run_solo(&tiny, &prompt, &decode);
            assert_bits_eq(
                &pre,
                &pre_ref,
                &format!("Q6_K neg-sc slots={slots} prefill"),
            );
            for i in 0..dec.len() {
                assert_bits_eq(
                    &dec[i],
                    &dec_ref[i],
                    &format!("Q6_K neg-sc slots={slots} decode {i}"),
                );
            }
        }
        // CPU parity against quant.rs signed-scale dequantization.
        let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
        let cpu_pre = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
        assert!(
            cpu_pre.iter().all(|v| v.is_finite()),
            "Q6_K neg-sc CPU prefill non-finite"
        );
        let pre_diff = max_abs_diff(&cpu_pre, &pre_ref);
        assert!(
            pre_diff <= 1e-2,
            "Q6_K neg-sc prefill diff {pre_diff} > 1e-2"
        );
        let _ = assert_argmax_close("Q6_K neg-sc prefill", &cpu_pre, &pre_ref, pre_diff);
        let mut max_dec = 0f32;
        for (step, &dtok) in decode.iter().enumerate() {
            let cl = cpu
                .forward_token(dtok, prompt.len() + step)
                .unwrap()
                .to_vec();
            assert!(
                cl.iter().all(|v| v.is_finite()),
                "Q6_K neg-sc CPU decode {step} non-finite"
            );
            let d = max_abs_diff(&cl, &dec_ref[step]);
            max_dec = max_dec.max(d);
            assert!(d <= 1.5e-2, "Q6_K neg-sc decode {step} diff {d} > 1.5e-2");
            let _ = assert_argmax_close(
                &format!("Q6_K neg-sc decode {step}"),
                &cl,
                &dec_ref[step],
                d,
            );
        }
        let st = full.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert_eq!(st.slot_bytes, Some(layout.slot_bytes));
        eprintln!("Q6_K negative-scale multiblock: prefill diff {pre_diff}, decode max {max_dec}");
    }

    #[test]
    fn moe_gpu_raw_handcrafted_edge_blocks_vs_quant_dequant_all_types() {
        if skip("moe_gpu_raw_handcrafted_edge_blocks_vs_quant_dequant_all_types") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let kv = KvCacheType::F16;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        for (tag, gate_ty, down_ty, e, ffe) in RAW_CASES {
            let spec =
                TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate_ty, gate_ty, down_ty, e, ffe)
                    .with_handcrafted_raw_blocks();
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let gguf = Arc::new(gguf);
            let storage = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, fmt).unwrap();
            assert_eq!(storage, ExpertStorageMode::Raw(raw_kind(gate_ty, down_ty)));
            let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            let full =
                moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
            let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
            assert!(
                pre_ref.iter().all(|v| v.is_finite()),
                "{tag}: non-finite handcrafted prefill"
            );
            for row in &dec_ref {
                assert!(
                    row.iter().all(|v| v.is_finite()),
                    "{tag}: non-finite decode"
                );
            }
            let tiny = moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                layout.slot_bytes,
            );
            let (pre, dec) = run_solo(&tiny, &prompt, &decode);
            assert_bits_eq(&pre, &pre_ref, &format!("{tag} handcrafted 1-slot prefill"));
            for i in 0..dec.len() {
                assert_bits_eq(
                    &dec[i],
                    &dec_ref[i],
                    &format!("{tag} handcrafted 1-slot decode {i}"),
                );
            }
            // CPU runner dequantizes the same handcrafted raw blocks through
            // `loki_gguf::quant::dequantize_block`; GPU raw kernels must match.
            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let cpu_pre = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            assert!(
                cpu_pre.iter().all(|v| v.is_finite()),
                "{tag}: non-finite handcrafted CPU prefill"
            );
            let pre_diff = max_abs_diff(&cpu_pre, &pre_ref);
            assert!(
                pre_diff <= 8e-3,
                "{tag} handcrafted CPU prefill diff {pre_diff} > 8e-3"
            );
            let mut greedy_eq = usize::from(assert_argmax_close(
                &format!("{tag} handcrafted prefill"),
                &cpu_pre,
                &pre_ref,
                pre_diff,
            ));
            let mut max_dec = 0f32;
            for (step, &dtok) in decode.iter().enumerate() {
                let cl = cpu
                    .forward_token(dtok, prompt.len() + step)
                    .unwrap()
                    .to_vec();
                assert!(
                    cl.iter().all(|v| v.is_finite()),
                    "{tag}: non-finite handcrafted CPU decode {step}"
                );
                let d = max_abs_diff(&cl, &dec_ref[step]);
                max_dec = max_dec.max(d);
                assert!(
                    d <= 1.5e-2,
                    "{tag} handcrafted decode {step} diff {d} > 1.5e-2"
                );
                if assert_argmax_close(
                    &format!("{tag} handcrafted decode {step}"),
                    &cl,
                    &dec_ref[step],
                    d,
                ) {
                    greedy_eq += 1;
                } else {
                    eprintln!(
                        "{tag}: near-tie handcrafted decode {step} argmax mismatch (max diff {d}, limit {})",
                        5e-3f32.min(2.0 * d)
                    );
                }
            }
            assert!(
                greedy_eq >= 6,
                "{tag}: handcrafted argmax parity only {greedy_eq}/{} (need >= 6)",
                decode.len() + 1
            );
            eprintln!(
                "{tag} handcrafted edge blocks: prefill diff {pre_diff}, decode max {max_dec}, argmax {greedy_eq}/{}",
                decode.len() + 1
            );
        }
    }

    #[test]
    fn moe_gpu_raw_multislot_interleaved_decode_and_sibling_poison() {
        if skip("moe_gpu_raw_multislot_interleaved_decode_and_sibling_poison") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            512,
            768,
        );
        let (gguf, cfg) = write_tiny_moe_model_in_memory("raw-multislot", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let storage = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, fmt).unwrap();
        assert!(matches!(storage, ExpertStorageMode::Raw(_)));
        let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        let slot = layout.slot_bytes;
        let prompt_a = vec![3u32, 7, 11, 2, 5, 9];
        let decode_a = vec![17u32, 24, 31, 38];
        let prompt_b = vec![1u32, 4, 8, 12, 6, 10];
        let decode_b = vec![21u32, 28, 35, 42];
        let full = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let (pre_a_ref, dec_a_ref) = run_solo(&full, &prompt_a, &decode_a);
        let (pre_b_ref, dec_b_ref) = run_solo(&full, &prompt_b, &decode_b);

        // Two slots sharing one raw expert cache sized for 3 of 8 keys.
        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            2,
            cfg.n_layer,
            3 * slot,
        );
        let mut r0 = shared.create_runner(0).unwrap();
        let mut r1 = shared.create_runner(1).unwrap();
        let pre_a = r0.prefill_tokens(&prompt_a, 0, true).unwrap().unwrap();
        let pre_b = r1.prefill_tokens(&prompt_b, 0, true).unwrap().unwrap();
        assert_bits_eq(&pre_a, &pre_a_ref, "raw multislot slot0 prefill");
        assert_bits_eq(&pre_b, &pre_b_ref, "raw multislot slot1 prefill");
        for step in 0..decode_a.len() {
            let a = r0
                .forward_token(decode_a[step], prompt_a.len() + step)
                .unwrap()
                .to_vec();
            assert_bits_eq(
                &a,
                &dec_a_ref[step],
                &format!("raw multislot slot0 decode {step}"),
            );
            let b = r1
                .forward_token(decode_b[step], prompt_b.len() + step)
                .unwrap()
                .to_vec();
            assert_bits_eq(
                &b,
                &dec_b_ref[step],
                &format!("raw multislot slot1 decode {step}"),
            );
        }
        let st = shared.moe_cache_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("raw"));
        assert_eq!(st.slots, 3);
        assert_eq!(st.slot_bytes, Some(slot));
        assert!(st.misses > 0 && st.evictions > 0, "{st:?}");
        assert_eq!(st.uploads, st.misses);
        assert_eq!(st.uploaded_bytes, st.misses * slot);

        // Poisoning through slot 0 is visible to sibling slot 1 before any
        // encoding/KV mutation.
        assert!(shared.set_test_moe_pack_failure(Some("multislot raw poison".into())));
        let err = r0
            .forward_token(5, prompt_a.len() + decode_a.len())
            .unwrap_err();
        assert!(err.to_string().contains("multislot raw poison"), "{err}");
        shared.clear_test_moe_pack_failure();
        let pos_b = r1.position();
        let err = r1.forward_token(6, pos_b).unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");
        assert_eq!(r1.position(), pos_b);
        let st = shared.moe_cache_stats().unwrap();
        assert_eq!(
            st.poisoned.as_deref(),
            Some("multislot raw poison"),
            "{st:?}"
        );
    }

    /// Full-scale (`expert_value_scale = 1.0`) solo parity for the four
    /// batch-3 types. The shared RAW_CASES fixtures condition batch-3 seeds at
    /// scale 0.5 to keep f32 accumulation-order diffs tight; this check
    /// exercises the same solo fixtures at the unscaled 1.0 fixture weights.
    /// The fixed token sequence avoids the routing near-tie that the default
    /// `prompt_tokens(6)`/`decode_tokens(6)` hits on PTQ1_0 at full scale
    /// (decode step 0 showed a ~0.155 logit jump from a CPU/GPU top-k routing
    /// flip while argmax matched); with these tokens all four types stay
    /// well inside the unchanged 1e-2 prefill / 1.5e-2 decode bounds with
    /// greedy argmax 7/7.
    #[test]
    fn moe_gpu_raw_batch3_full_scale_solo_parity() {
        if skip("moe_gpu_raw_batch3_full_scale_solo_parity") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = [6u32, 12, 18, 24, 30, 36];
        let decode = [42u32, 48, 54, 0, 6, 12];
        let kv = KvCacheType::F16;
        let fmt = GpuWeightFormat::F16;
        for (tag, ty) in [
            ("raw-tq1_0", GgmlType::TQ1_0),
            ("raw-tq2_0", GgmlType::TQ2_0),
            ("raw-nvfp4", GgmlType::NVFP4),
            ("raw-ptq1_0", GgmlType::PTQ1_0),
        ] {
            let mut spec = TinyMoeSpec::raw_moe_with_dims("qwen3moe", ty, ty, ty, 512, 768);
            assert_eq!(spec.expert_value_scale, 0.5, "{tag}: conditioned default");
            spec.expert_value_scale = 1.0;
            let (gguf, cfg) = write_tiny_moe_model_in_memory(&format!("{tag}-s1"), &spec);
            let gguf = Arc::new(gguf);
            let storage = resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, fmt).unwrap();
            assert_eq!(
                storage,
                ExpertStorageMode::Raw(raw_kind(ty, ty)),
                "{tag}: resolved storage"
            );
            let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
            let packed_layout = ExpertSlotLayout::new(&cfg, fmt).unwrap();
            assert!(layout.slot_bytes < packed_layout.slot_bytes, "{tag}");

            let full =
                moe_shared_storage(&gguf, &cfg, fmt, storage, kv, 1, cfg.n_layer, full_budget());
            let (pre_ref, dec_ref) = run_solo(&full, &prompt, &decode);
            assert!(
                pre_ref.iter().all(|v| v.is_finite()),
                "{tag} full-scale prefill non-finite"
            );
            for (i, row) in dec_ref.iter().enumerate() {
                assert!(
                    row.iter().all(|v| v.is_finite()),
                    "{tag} full-scale decode {i} non-finite"
                );
            }
            let st = full.moe_cache_stats().unwrap();
            assert_eq!(st.storage.as_deref(), Some("raw"), "{tag}: {st:?}");
            assert_eq!(st.slot_bytes, Some(layout.slot_bytes), "{tag}");
            assert_eq!(st.evictions, 0, "{tag}");

            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let cpu_pre = cpu.prefill_batch(&prompt, 0, true).unwrap().unwrap();
            assert!(
                cpu_pre.iter().all(|v| v.is_finite()),
                "{tag} full-scale CPU prefill non-finite"
            );
            let pre_diff = max_abs_diff(&cpu_pre, &pre_ref);
            assert!(
                pre_diff <= 1e-2,
                "{tag} full-scale CPU prefill diff {pre_diff} > 1e-2"
            );
            let mut greedy_eq = usize::from(assert_argmax_close(
                &format!("{tag} full-scale prefill"),
                &cpu_pre,
                &pre_ref,
                pre_diff,
            ));
            let mut max_dec = 0f32;
            for (step, &dtok) in decode.iter().enumerate() {
                let cl = cpu
                    .forward_token(dtok, prompt.len() + step)
                    .unwrap()
                    .to_vec();
                assert!(
                    cl.iter().all(|v| v.is_finite()),
                    "{tag} full-scale CPU decode {step} non-finite"
                );
                let d = max_abs_diff(&cl, &dec_ref[step]);
                max_dec = max_dec.max(d);
                assert!(
                    d <= 1.5e-2,
                    "{tag} full-scale CPU decode {step} diff {d} > 1.5e-2"
                );
                if assert_argmax_close(
                    &format!("{tag} full-scale decode {step}"),
                    &cl,
                    &dec_ref[step],
                    d,
                ) {
                    greedy_eq += 1;
                } else {
                    eprintln!(
                        "{tag} full-scale near-tie decode {step} argmax mismatch (max diff {d})"
                    );
                }
            }
            assert!(
                greedy_eq >= 6,
                "{tag} full-scale argmax parity only {greedy_eq}/{} (need >= 6)",
                decode.len() + 1
            );
            eprintln!(
                "{tag} scale=1.0 solo parity: prefill diff {pre_diff}, decode max {max_dec}, argmax {greedy_eq}/{}",
                decode.len() + 1
            );
        }
    }
}

#[cfg(test)]
mod tests_ring {
    use super::tests::*;
    use super::*;
    use crate::config::{KvCacheType, MoeExpertFormat};
    use crate::moe_cache::{resolve_expert_storage, ExpertSlotLayout};
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;

    fn raw_mixed_fixture(
        tag: &str,
        e: usize,
        ffe: usize,
        topk: Option<usize>,
    ) -> (
        Arc<GgufFile>,
        crate::config::ModelConfig,
        ExpertStorageMode,
        u64,
    ) {
        let mut spec = TinyMoeSpec::raw_moe_with_dims(
            "qwen3moe",
            GgmlType::Q4_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            e,
            ffe,
        );
        if let Some(k) = topk {
            spec.n_expert_used = k;
        }
        let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
        let gguf = Arc::new(gguf);
        let storage =
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, GpuWeightFormat::F16)
                .unwrap();
        let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        (gguf, cfg, storage, layout.slot_bytes)
    }

    fn lock_raw<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    struct ProfileOverrideGuard;

    impl Drop for ProfileOverrideGuard {
        fn drop(&mut self) {
            crate::moe_perf::TEST_PROFILE_OVERRIDE.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn moe_upload_ring_lifecycle_wrap_abort_and_copy() {
        if skip("moe_upload_ring_lifecycle_wrap_abort_and_copy") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (_info, device, queue) = crate::gpu::test_shared_device().unwrap();
        let slot_bytes = 64usize;
        let mut ring = MoeUploadRing::new(&device, slot_bytes, 2).unwrap();
        assert_eq!(ring.slots(), 2);
        assert_eq!(ring.slot_bytes(), slot_bytes);
        assert!(!ring.has_in_flight());
        assert_eq!(ring.mapped_count(), 2);

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-upload-ring-test-dst"),
            size: (3 * slot_bytes) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pat = |seed: u8| -> Vec<u8> {
            (0..slot_bytes)
                .map(|i| seed.wrapping_add((i * 13) as u8))
                .collect()
        };
        let p0 = pat(1);
        let p1 = pat(7);
        let p2 = pat(19);

        // Slot 0 (initial mapped-at-creation state) -> copy -> tracked in flight.
        let i0 = ring.acquire(&device).unwrap();
        assert_eq!(i0, 0);
        ring.with_mapped_mut(i0, |dst| dst.copy_from_slice(&p0))
            .unwrap();
        ring.finish(i0).unwrap();
        // Mapped-slot misuse is rejected.
        assert!(ring.with_mapped_mut(i0, |_| ()).is_err());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-upload-ring-test-copy0"),
        });
        ring.encode_copy(&mut enc, i0, &readback, 0, slot_bytes as u64)
            .unwrap();
        let sub0 = queue.submit(Some(enc.finish()));
        ring.mark_submitted(i0, sub0);
        assert!(ring.has_in_flight());

        // Slot 1 (Idle path after finish).
        let i1 = ring.acquire(&device).unwrap();
        assert_eq!(i1, 1);
        ring.with_mapped_mut(i1, |dst| dst.copy_from_slice(&p1))
            .unwrap();
        ring.finish(i1).unwrap();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-upload-ring-test-copy1"),
        });
        ring.encode_copy(
            &mut enc,
            i1,
            &readback,
            slot_bytes as u64,
            slot_bytes as u64,
        )
        .unwrap();
        let sub1 = queue.submit(Some(enc.finish()));
        ring.mark_submitted(i1, sub1);
        assert_eq!(ring.inflight_reuses(), 0);
        assert_eq!(ring.stalls(), 0);

        // Wrap to slot 0: reuses an InFlight slot; only a slow wait counts as a
        // stall (a tiny copy may already be complete -> inflight_reuses still
        // increments, stalls <= inflight_reuses).
        let i2 = ring.acquire(&device).unwrap();
        assert_eq!(i2, 0);
        assert_eq!(ring.inflight_reuses(), 1);
        assert!(ring.stalls() <= ring.inflight_reuses());
        ring.with_mapped_mut(i2, |dst| dst.copy_from_slice(&p2))
            .unwrap();
        ring.finish(i2).unwrap();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-upload-ring-test-copy2"),
        });
        ring.encode_copy(
            &mut enc,
            i2,
            &readback,
            2 * slot_bytes as u64,
            slot_bytes as u64,
        )
        .unwrap();
        let sub2 = queue.submit(Some(enc.finish()));
        ring.mark_submitted(i2, sub2);

        // Wrap to slot 1 (reuse sub1) and abort a mapped slot: it unmaps
        // cleanly. Then use a fresh ring to exercise the Idle remap path.
        let i3 = ring.acquire(&device).unwrap();
        assert_eq!(i3, 1);
        assert_eq!(ring.inflight_reuses(), 2);
        ring.with_mapped_mut(i3, |dst| dst[0] = 0xEE).unwrap();
        ring.abort(&device, i3);
        let _ = device.poll(wgpu::Maintain::Wait);
        ring.wait_all(&device);
        assert!(!ring.has_in_flight());
        assert_eq!(ring.mapped_count(), 0);

        let mut ring2 = MoeUploadRing::new(&device, slot_bytes, 2).unwrap();
        let a0 = ring2.acquire(&device).unwrap();
        assert_eq!(a0, 0);
        ring2
            .with_mapped_mut(a0, |dst| dst.copy_from_slice(&p0))
            .unwrap();
        ring2.abort(&device, a0);
        assert_eq!(ring2.mapped_count(), 1, "other slot remains initial-mapped");
        let a1 = ring2.acquire(&device).unwrap();
        assert_eq!(a1, 1);
        ring2.abort(&device, a1);
        let a2 = ring2.acquire(&device).unwrap();
        assert_eq!(a2, 0, "round-robin returns to the aborted idle slot");
        assert_eq!(ring2.stalls(), 0, "idle slot remap is not a stall");
        assert_eq!(ring2.inflight_reuses(), 0);
        ring2.finish(a2).unwrap();
        assert_eq!(ring2.mapped_count(), 0);
        drop(ring2);

        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        {
            let data = readback.slice(..).get_mapped_range();
            assert_eq!(&data[..slot_bytes], &p0[..]);
            assert_eq!(&data[slot_bytes..2 * slot_bytes], &p1[..]);
            assert_eq!(&data[2 * slot_bytes..3 * slot_bytes], &p2[..]);
        }
        readback.unmap();

        // Invalid ring construction arguments are rejected (fallback path).
        assert!(MoeUploadRing::new(&device, slot_bytes, 0).is_err());
        assert!(MoeUploadRing::new(&device, 0, 2).is_err());
        assert!(MoeUploadRing::new(&device, slot_bytes + 1, 2).is_err());
        drop(ring);
        drop(readback);
    }

    #[test]
    fn moe_raw_upload_ring_multimiss_wrap_and_fallback_parity() {
        if skip("moe_raw_upload_ring_multimiss_wrap_and_fallback_parity") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-parity", 512, 768, None);
        let fmt = GpuWeightFormat::F16;
        // Tiny 2-slot cache => wave_cap=2, ring depth=min(2,8)=2: every layer
        // wave has up to 2 misses (multi-miss wave) and wraps the ring.
        let cache_bytes = 2 * slot;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);

        let fallback = {
            let _ring_off = TestUploadRingDisabled::set();
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                cache_bytes,
            )
        };
        let (fb_pre, fb_dec) = run_solo(&fallback, &prompt, &decode);
        assert!(fb_pre.iter().all(|v| v.is_finite()));
        let fb_st = fallback.moe_cache_stats().unwrap();
        let fb_perf = fallback.moe_perf_stats().unwrap();
        assert_eq!(fb_st.slots, 2);
        // Disabled ring: stats report actual allocation 0, not the planned reserve.
        assert_eq!(fb_st.upload_ring_slots, Some(0));
        assert_eq!(fb_st.upload_ring_bytes, Some(0));
        assert!(fb_st.uploads > 0 && fb_st.evictions > 0, "{fb_st:?}");
        assert_eq!(fb_st.uploads, fb_st.misses);
        assert_eq!(fb_st.uploaded_bytes, fb_st.misses * slot);
        assert_eq!(fb_perf.upload_ring_misses, 0);
        assert_eq!(fb_perf.upload_ring_fallbacks, fb_st.uploads);
        assert_eq!(fb_perf.upload_ring_stalls, 0);
        assert_eq!(fb_perf.upload_ring_inflight_reuses, 0);
        assert_eq!(fb_perf.upload_submits, 0);
        assert!(fb_perf.router_syncs > 0 && fb_perf.ffn_submits > 0);
        assert!(fb_perf.wave_submits >= fb_perf.ffn_submits);
        assert_eq!(fb_perf.fast_calls, 0);
        {
            let state = lock_raw(&fallback.moe.as_ref().unwrap().state);
            assert!(state.upload_ring.is_none());
        }

        let ring_shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            cache_bytes,
        );
        let (pre, dec) = run_solo(&ring_shared, &prompt, &decode);
        assert_bits_eq(&pre, &fb_pre, "ring vs fallback prefill");
        for (i, (a, b)) in dec.iter().zip(fb_dec.iter()).enumerate() {
            assert_bits_eq(a, b, &format!("ring vs fallback decode {i}"));
        }
        let st = ring_shared.moe_cache_stats().unwrap();
        let perf = ring_shared.moe_perf_stats().unwrap();
        assert_eq!(st.slots, 2);
        assert_eq!(st.upload_ring_slots, Some(2));
        assert!(st.uploads > 0 && st.evictions > 0, "{st:?}");
        assert_eq!(st.uploads, st.misses);
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        assert_eq!(perf.upload_ring_fallbacks, 0);
        assert_eq!(perf.upload_ring_misses, st.uploads);
        assert!(perf.upload_submits > 0, "{perf:?}");
        assert!(perf.upload_submits <= perf.wave_submits, "{perf:?}");
        assert!(
            perf.upload_ring_inflight_reuses > 0,
            "tiny ring wrapping should reuse InFlight slots: {perf:?}"
        );
        assert!(perf.upload_ring_stalls <= perf.upload_ring_inflight_reuses);
        assert_eq!(perf.fast_layers, 0);
        assert_eq!(perf.fast_calls, 0);
        assert_eq!(perf.fast_submits, 0);
        assert!(perf.router_syncs > 0 && perf.ffn_submits > 0);
        assert!(perf.wave_submits >= perf.ffn_submits);
        let (_info2, device, _queue) = crate::gpu::test_shared_device().unwrap();
        {
            let mut state = lock_raw(&ring_shared.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_mut().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            ring.wait_all(&device);
            assert!(!ring.has_in_flight());
        }
    }

    #[test]
    fn moe_raw_upload_ring_mixed_ring_and_fallback_waves() {
        if skip("moe_raw_upload_ring_mixed_ring_and_fallback_waves") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // top-1 routing with 4 experts per layer and a 4-slot cache (wave cap
        // 4, forced ring depth 2): the 6-token batch prefill wave groups >=3
        // distinct experts per layer (> ring depth -> fallback), and because
        // the pool is smaller than the 8-key space, single-token decode waves
        // miss and fit the ring (ring upload).
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-mixed", 256, 256, Some(1));
        let fmt = GpuWeightFormat::F16;
        let cache_bytes = 4 * slot;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(4);

        let fallback = {
            let _ring_off = TestUploadRingDisabled::set();
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                cache_bytes,
            )
        };
        let (fb_pre, fb_dec) = run_solo(&fallback, &prompt, &decode);

        let ring_shared = {
            let _ring_slots = TestUploadRingSlots::set(2);
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                cache_bytes,
            )
        };
        let (pre, dec) = run_solo(&ring_shared, &prompt, &decode);
        assert_bits_eq(&pre, &fb_pre, "mixed ring/fallback prefill");
        for (i, (a, b)) in dec.iter().zip(fb_dec.iter()).enumerate() {
            assert_bits_eq(a, b, &format!("mixed ring/fallback decode {i}"));
        }
        let st = ring_shared.moe_cache_stats().unwrap();
        let perf = ring_shared.moe_perf_stats().unwrap();
        // Plan budgets 4 ring slots (4-slot pool) but the forced ring has 2:
        // stats report the actual allocation, plan/label keep the reserve.
        assert_eq!(ring_shared.moe.as_ref().unwrap().plan.upload_ring_slots, 4);
        assert_eq!(st.upload_ring_slots, Some(2), "{st:?}");
        assert_eq!(st.upload_ring_bytes, Some(2 * slot), "{st:?}");
        assert!(st.misses >= 4, "{st:?}");
        assert_eq!(st.uploads, st.misses);
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        assert!(perf.upload_ring_misses > 0, "{perf:?}");
        assert!(perf.upload_ring_fallbacks > 0, "{perf:?}");
        assert_eq!(
            perf.upload_ring_misses + perf.upload_ring_fallbacks,
            st.misses,
            "{perf:?} {st:?}"
        );
        assert!(perf.upload_submits > 0 && perf.upload_submits <= perf.wave_submits);
        assert!(perf.wave_submits >= perf.ffn_submits);
        assert_eq!(perf.fast_calls, 0);
        let fb_st = fallback.moe_cache_stats().unwrap();
        let fb_perf = fallback.moe_perf_stats().unwrap();
        assert_eq!(fb_st.upload_ring_slots, Some(0));
        assert_eq!(fb_st.upload_ring_bytes, Some(0));
        assert_eq!(fb_perf.upload_ring_misses, 0);
        assert_eq!(fb_perf.upload_ring_fallbacks, fb_st.uploads);
        assert_eq!(fb_perf.upload_submits, 0);
        let state = lock_raw(&ring_shared.moe.as_ref().unwrap().state);
        assert_eq!(state.upload_ring.as_ref().unwrap().mapped_count(), 0);
        assert!(st.poisoned.is_none());
    }

    #[test]
    fn moe_gpu_upload_ring_error_paths_poison_cleanly() {
        if skip("moe_gpu_upload_ring_error_paths_poison_cleanly") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-errors", 256, 256, None);
        let fmt = GpuWeightFormat::F16;

        // 1) Fail after acquire_wave before any ring/copy work: poison, 0
        // uploads, ring clean, next call poisoned.
        let after_acquire = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        assert!(after_acquire
            .set_test_moe_fail_after_acquire(Some("injected after-acquire error".into())));
        let mut r = after_acquire.create_runner(0).unwrap();
        let err = r.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("injected after-acquire error"), "{err}");
        let st = after_acquire.moe_cache_stats().unwrap();
        assert!(st
            .poisoned
            .as_deref()
            .is_some_and(|m| m.contains("injected after-acquire error")));
        assert_eq!(st.uploads, 0);
        assert_eq!(st.uploaded_bytes, 0);
        let perf = after_acquire.moe_perf_stats().unwrap();
        assert_eq!(perf.upload_ring_misses, 0);
        assert_eq!(perf.upload_ring_fallbacks, 0);
        assert_eq!(perf.upload_submits, 0);
        {
            let state = lock_raw(&after_acquire.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_ref().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            assert!(!ring.has_in_flight());
        }
        let err = r.forward_token(4, 0).unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");

        // 2) Mid-wave staging failure: miss 0 stages/finalizes in ring slot 0,
        // miss 1 fails via the copy hook -> all staged ring slots cleaned, no
        // submit/uploads, cache poisoned.
        let mid_stage = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        assert!(mid_stage.set_test_moe_copy_failure_after(1, "injected second-miss failure".into()));
        let mut r = mid_stage.create_runner(0).unwrap();
        let err = r.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("injected second-miss failure"), "{err}");
        let st = mid_stage.moe_cache_stats().unwrap();
        assert!(st
            .poisoned
            .as_deref()
            .is_some_and(|m| m.contains("injected second-miss failure")));
        assert_eq!(st.uploads, 0, "{st:?}");
        assert_eq!(st.uploaded_bytes, 0, "{st:?}");
        let perf = mid_stage.moe_perf_stats().unwrap();
        assert_eq!(perf.upload_ring_misses, 0);
        assert_eq!(perf.upload_ring_fallbacks, 0);
        assert_eq!(perf.upload_submits, 0);
        {
            let state = lock_raw(&mid_stage.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_ref().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            assert!(!ring.has_in_flight());
        }
        assert!(r
            .forward_token(4, 0)
            .unwrap_err()
            .to_string()
            .contains("poisoned"));

        // 3) Failure after the copy-only submission/mark, before compute:
        // uploads committed/counted, poisoned fail-stop, ring has no mapped
        // slot and the tracked copy submission completes cleanly.
        let before_compute = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        assert!(before_compute
            .set_test_moe_fail_before_compute_submit(Some("injected pre-compute error".into())));
        let mut r = before_compute.create_runner(0).unwrap();
        let err = r.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("injected pre-compute error"), "{err}");
        let st = before_compute.moe_cache_stats().unwrap();
        assert!(st
            .poisoned
            .as_deref()
            .is_some_and(|m| m.contains("injected pre-compute error")));
        assert_eq!(st.uploads, st.misses, "{st:?}");
        assert!(st.uploads >= 1);
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        let perf = before_compute.moe_perf_stats().unwrap();
        assert_eq!(perf.upload_submits, 1, "{perf:?}");
        assert_eq!(perf.upload_ring_misses, st.uploads, "{perf:?}");
        let (_info, device, _queue) = crate::gpu::test_shared_device().unwrap();
        {
            let mut state = lock_raw(&before_compute.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_mut().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            // The committed copy submission keeps the staged slot(s) tracked
            // InFlight until the copy completes.
            assert!(ring.has_in_flight());
            assert_eq!(ring.in_flight_count() as u64, st.uploads, "{st:?}");
            ring.wait_all(&device);
            assert!(!ring.has_in_flight());
            assert_eq!(ring.in_flight_count(), 0);
        }
        assert!(r
            .forward_token(4, 0)
            .unwrap_err()
            .to_string()
            .contains("poisoned"));

        // 4) Error in a second wave after the first wave submitted compute:
        // the partial call still counts one ffn_submit (and its wave/upload
        // submits that actually happened).
        let later = {
            let _wave = TestWaveCapOverride::set(1);
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
            )
        };
        assert!(
            later.set_test_moe_fail_before_compute_submit_after(
                1,
                "injected second-wave error".into(),
            )
        );
        let mut r = later.create_runner(0).unwrap();
        let err = r.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("injected second-wave error"), "{err}");
        let perf = later.moe_perf_stats().unwrap();
        assert_eq!(perf.wave_submits, 1, "{perf:?}");
        assert_eq!(perf.ffn_submits, 1, "{perf:?}");
        assert_eq!(perf.upload_submits, 2, "{perf:?}");
        assert_eq!(perf.upload_ring_misses, 2, "{perf:?}");
        let st = later.moe_cache_stats().unwrap();
        assert!(
            st.poisoned
                .as_deref()
                .is_some_and(|m| m.contains("injected second-wave error")),
            "{st:?}"
        );
        assert_eq!(st.uploads, 2, "{st:?}");
        let (_info2, device2, _queue2) = crate::gpu::test_shared_device().unwrap();
        {
            let mut state = lock_raw(&later.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_mut().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            assert_eq!(ring.in_flight_count(), 2);
            ring.wait_all(&device2);
            assert!(!ring.has_in_flight());
        }
        assert!(r
            .forward_token(4, 0)
            .unwrap_err()
            .to_string()
            .contains("poisoned"));
    }

    #[test]
    fn moe_gpu_ring_panic_poisons_cache_and_unmaps_slots() {
        if skip("moe_gpu_ring_panic_poisons_cache_and_unmaps_slots") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage, _slot) = raw_mixed_fixture("raw-ring-panic", 256, 256, None);
        let fmt = GpuWeightFormat::F16;

        // Panic after acquire_wave: mutex poison must fail-stop subsequent
        // calls instead of silently recovering stale cache membership.
        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        assert!(shared.set_test_moe_panic_after_acquire(true));
        let mut runner = shared.create_runner(0).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = runner.forward_token(3, 0);
        }));
        assert!(panicked.is_err());
        let err = runner.forward_token(3, 0).unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");
        let st = shared.moe_cache_stats().unwrap();
        assert!(
            st.poisoned
                .as_deref()
                .is_some_and(|m| m.contains("mutex poisoned") || m.contains("panic")),
            "{st:?}"
        );
        {
            let state = lock_raw(&shared.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_ref().unwrap();
            assert_eq!(ring.mapped_count(), 0);
            assert!(!ring.has_in_flight());
        }

        // Panic while a ring slot is mapped (inside with_mapped_mut): the next
        // lock recovery must mark poisoned and unmap the mapped ring slot.
        let shared2 = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        assert!(shared2.set_test_moe_panic_during_ring_copy(true));
        let mut runner2 = shared2.create_runner(0).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = runner2.forward_token(3, 0);
        }));
        assert!(panicked.is_err());
        // First post-panic lock marks poisoned and aborts mapped ring slots.
        let st = shared2.moe_cache_stats().unwrap();
        assert!(
            st.poisoned
                .as_deref()
                .is_some_and(|m| m.contains("mutex poisoned") || m.contains("panic")),
            "{st:?}"
        );
        {
            let mut state = lock_raw(&shared2.moe.as_ref().unwrap().state);
            let ring = state.upload_ring.as_mut().unwrap();
            assert_eq!(ring.mapped_count(), 0, "mapped ring slot must be unmapped");
            assert!(!ring.has_in_flight());
        }
        let err = runner2.forward_token(4, 0).unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");
    }

    #[test]
    fn moe_gpu_upload_ring_concurrent_runners_match_serial() {
        if skip("moe_gpu_upload_ring_concurrent_runners_match_serial") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-threads", 256, 256, None);
        let fmt = GpuWeightFormat::F16;
        let prompt_a = vec![3u32, 7, 11, 2, 5, 9];
        let decode_a = vec![17u32, 24, 31, 38];
        let prompt_b = vec![1u32, 4, 8, 12, 6, 10];
        let decode_b = vec![21u32, 28, 35, 42];
        let reference = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            full_budget(),
        );
        let (pre_a_ref, dec_a_ref) = run_solo(&reference, &prompt_a, &decode_a);
        let (pre_b_ref, dec_b_ref) = run_solo(&reference, &prompt_b, &decode_b);

        // Two runners share one 4-slot cache + ring; both threads force misses
        // and evictions concurrently while the cache mutex/ring serialize waves.
        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            2,
            cfg.n_layer,
            4 * slot,
        );
        let spawn_run = |slot_id: usize, prompt: Vec<u32>, decode: Vec<u32>| {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                let mut r = shared.create_runner(slot_id).unwrap();
                let pre = r.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
                let mut dec = Vec::new();
                for (i, &tok) in decode.iter().enumerate() {
                    dec.push(r.forward_token(tok, prompt.len() + i).unwrap().to_vec());
                }
                (pre, dec)
            })
        };
        let ha = spawn_run(0, prompt_a.clone(), decode_a.clone());
        let hb = spawn_run(1, prompt_b.clone(), decode_b.clone());
        let (pre_a, dec_a) = ha.join().expect("runner A panicked");
        let (pre_b, dec_b) = hb.join().expect("runner B panicked");
        assert_bits_eq(&pre_a, &pre_a_ref, "concurrent ring slot0 prefill");
        assert_bits_eq(&pre_b, &pre_b_ref, "concurrent ring slot1 prefill");
        for i in 0..decode_a.len() {
            assert_bits_eq(
                &dec_a[i],
                &dec_a_ref[i],
                &format!("concurrent ring slot0 decode {i}"),
            );
            assert_bits_eq(
                &dec_b[i],
                &dec_b_ref[i],
                &format!("concurrent ring slot1 decode {i}"),
            );
        }
        let st = shared.moe_cache_stats().unwrap();
        let perf = shared.moe_perf_stats().unwrap();
        assert!(st.poisoned.is_none(), "{st:?}");
        assert!(st.uploads > 0 && st.evictions > 0, "{st:?}");
        assert_eq!(st.uploads, st.misses);
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        assert_eq!(perf.upload_ring_misses, st.uploads);
        assert_eq!(perf.upload_ring_fallbacks, 0);
        assert!(perf.upload_submits > 0 && perf.upload_submits <= perf.wave_submits);
        let (_info, device, _queue) = crate::gpu::test_shared_device().unwrap();
        let mut state = lock_raw(&shared.moe.as_ref().unwrap().state);
        let ring = state.upload_ring.as_mut().unwrap();
        assert_eq!(ring.mapped_count(), 0);
        ring.wait_all(&device);
        assert!(!ring.has_in_flight());
    }

    #[test]
    fn moe_gpu_packed_upload_ring_vs_fallback_parity() {
        if skip("moe_gpu_packed_upload_ring_vs_fallback_parity") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("packed-ring-parity", &spec);
        let gguf = Arc::new(gguf);
        let fmt = GpuWeightFormat::F16;
        let storage = ExpertStorageMode::Packed(fmt);
        let layout = ExpertSlotLayout::from_storage(&cfg, storage).unwrap();
        let slot = layout.slot_bytes;
        let cache_bytes = 2 * slot;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        let fallback = {
            let _ring_off = TestUploadRingDisabled::set();
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                cache_bytes,
            )
        };
        let (fb_pre, fb_dec) = run_solo(&fallback, &prompt, &decode);
        let ring_shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            cache_bytes,
        );
        let (pre, dec) = run_solo(&ring_shared, &prompt, &decode);
        assert_bits_eq(&pre, &fb_pre, "packed ring vs fallback prefill");
        for (i, (a, b)) in dec.iter().zip(fb_dec.iter()).enumerate() {
            assert_bits_eq(a, b, &format!("packed ring vs fallback decode {i}"));
        }
        let st = ring_shared.moe_cache_stats().unwrap();
        let perf = ring_shared.moe_perf_stats().unwrap();
        assert_eq!(st.storage.as_deref(), Some("packed"));
        assert!(st.misses > 0 && st.uploads == st.misses, "{st:?}");
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        assert_eq!(perf.upload_ring_fallbacks, 0);
        assert_eq!(perf.upload_ring_misses, st.uploads);
        assert!(perf.upload_submits > 0 && perf.upload_submits <= perf.wave_submits);
        let fb_st = fallback.moe_cache_stats().unwrap();
        let fb_perf = fallback.moe_perf_stats().unwrap();
        assert_eq!(fb_perf.upload_ring_misses, 0);
        assert_eq!(fb_perf.upload_ring_fallbacks, fb_st.uploads);
        assert_eq!(fb_perf.upload_submits, 0);
    }

    #[test]
    fn moe_gpu_upload_ring_disabled_override_end_to_end() {
        if skip("moe_gpu_upload_ring_disabled_override_end_to_end") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-env", 256, 256, None);
        let fmt = GpuWeightFormat::F16;
        let cache_bytes = 2 * slot;
        let prompt = prompt_tokens(6);
        let decode = decode_tokens(6);
        let ring_shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            cache_bytes,
        );
        let (pre_ref, dec_ref) = run_solo(&ring_shared, &prompt, &decode);
        // Runtime disable path (the same context-creation path taken when
        // `LOKI_MOE_UPLOAD_RING=0` parses to disabled) via the atomic test
        // override: no process env mutation. The env string parser itself is
        // pure-tested in `moe_upload::tests`.
        let disabled_fallback = {
            let _ring_off = TestUploadRingDisabled::set();
            moe_shared_storage(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                cache_bytes,
            )
        };
        {
            let state = lock_raw(&disabled_fallback.moe.as_ref().unwrap().state);
            assert!(
                state.upload_ring.is_none(),
                "disabled override must skip ring creation"
            );
        }
        let (pre, dec) = run_solo(&disabled_fallback, &prompt, &decode);
        assert_bits_eq(&pre, &pre_ref, "disabled ring vs ring prefill");
        for (i, (a, b)) in dec.iter().zip(dec_ref.iter()).enumerate() {
            assert_bits_eq(a, b, &format!("disabled ring vs ring decode {i}"));
        }
        let st = disabled_fallback.moe_cache_stats().unwrap();
        let perf = disabled_fallback.moe_perf_stats().unwrap();
        assert_eq!(st.upload_ring_slots, Some(0), "{st:?}");
        assert_eq!(st.upload_ring_bytes, Some(0), "{st:?}");
        assert!(st.uploads > 0 && st.uploads == st.misses, "{st:?}");
        assert_eq!(st.uploaded_bytes, st.misses * slot);
        assert_eq!(perf.upload_ring_misses, 0);
        assert_eq!(perf.upload_ring_fallbacks, st.uploads);
        assert_eq!(perf.upload_submits, 0);
        let ring_st = ring_shared.moe_cache_stats().unwrap();
        assert_eq!(ring_st.upload_ring_slots, Some(2), "{ring_st:?}");
        assert_eq!(ring_st.upload_ring_bytes, Some(2 * slot), "{ring_st:?}");
        let ring_perf = ring_shared.moe_perf_stats().unwrap();
        assert!(ring_perf.upload_ring_misses > 0);
        assert_eq!(ring_perf.upload_ring_fallbacks, 0);
    }

    #[test]
    fn moe_gpu_profile_env_off_zero_on_nonzero() {
        if skip("moe_gpu_profile_env_off_zero_on_nonzero") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _profile_guard = ProfileOverrideGuard;
        let (gguf, cfg, storage, slot) = raw_mixed_fixture("raw-ring-profile", 256, 256, None);
        let fmt = GpuWeightFormat::F16;
        // Small cache forces misses/pack/ring upload stages every wave.
        let shared = moe_shared_storage(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            1,
            cfg.n_layer,
            slot,
        );
        let prompt = prompt_tokens(4);
        let decode = decode_tokens(2);

        // Profile forced off: event counts on, all host ns timers zero.
        crate::moe_perf::TEST_PROFILE_OVERRIDE.store(1, std::sync::atomic::Ordering::SeqCst);
        let _ = run_solo(&shared, &prompt, &decode);
        let off = shared.moe_perf_stats().unwrap();
        assert!(off.router_syncs > 0 && off.ffn_submits > 0 && off.wave_submits >= off.ffn_submits);
        assert!(off.upload_submits > 0 && off.upload_ring_misses > 0);
        assert_eq!(off.host_router_sync_ns, 0, "{off:?}");
        assert_eq!(off.host_plan_ns, 0, "{off:?}");
        assert_eq!(off.host_pack_copy_ns, 0, "{off:?}");
        assert_eq!(off.host_upload_submit_ns, 0, "{off:?}");
        assert_eq!(off.host_ffn_encode_submit_ns, 0, "{off:?}");

        // Profile forced on: real forward populates all host-stage timers.
        let base = shared.moe_perf_stats().unwrap();
        crate::moe_perf::TEST_PROFILE_OVERRIDE.store(2, std::sync::atomic::Ordering::SeqCst);
        let mut runner = shared.create_runner(0).unwrap();
        let _ = runner.forward_token(3, 0).unwrap();
        let now = shared.moe_perf_stats().unwrap();
        assert!(now.router_syncs > base.router_syncs);
        assert!(now.host_router_sync_ns > base.host_router_sync_ns);
        assert!(now.host_plan_ns > base.host_plan_ns);
        assert!(now.host_pack_copy_ns > base.host_pack_copy_ns);
        assert!(now.host_upload_submit_ns > base.host_upload_submit_ns);
        assert!(now.host_ffn_encode_submit_ns > base.host_ffn_encode_submit_ns);
    }

    #[cfg(test)]
    mod tests_fast {
        use super::*;
        use crate::config::{KvCacheType, MoeExpertFormat, MoeFastPath};
        use crate::forward::Runner;
        use crate::moe::route_logits;
        use crate::moe_cache::{
            resolve_expert_storage, ExpertCache, ExpertSlotLayout, RawExpertKind, RawQuantType,
        };
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        use loki_gguf::GgmlType;

        #[allow(clippy::too_many_arguments)]
        fn build_shared(
            gguf: &Arc<GgufFile>,
            cfg: &ModelConfig,
            cfg_fmt: GpuWeightFormat,
            storage: ExpertStorageMode,
            kv_type: KvCacheType,
            slots: usize,
            gpu_layers: usize,
            cache_bytes: u64,
            fast_path: MoeFastPath,
        ) -> Arc<GpuShared> {
            Arc::new(
                GpuShared::new(
                    gguf,
                    cfg.clone(),
                    64,
                    cfg_fmt,
                    gpu_layers,
                    kv_type,
                    slots,
                    None,
                    0x5151_6262_7373_8484,
                    cache_bytes,
                    Some(storage),
                    fast_path,
                )
                .unwrap(),
            )
        }

        fn packed_spec(tag: &str, fmt: GpuWeightFormat) -> (Arc<GgufFile>, ModelConfig) {
            let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let _ = fmt;
            (Arc::new(gguf), cfg)
        }

        #[test]
        fn moe_fast_route_kernel_matches_host_semantics() {
            if skip("moe_fast_route_kernel_matches_host_semantics") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (_info, device, queue) = crate::gpu::test_shared_device().unwrap();
            let (gguf, cfg) = packed_spec("fast-route", GpuWeightFormat::F16);
            let shared = build_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                ExpertStorageMode::Packed(GpuWeightFormat::F16),
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let moe = shared.moe.as_ref().unwrap();
            let n_expert = 32usize;
            let topk = 4usize;
            let tokens = 10usize;
            let cap = (tokens * topk) as u32;
            let mut logits = vec![0f32; tokens * n_expert];
            let mut set_row = |row: usize, vals: &[f32]| {
                logits[row * n_expert..(row + 1) * n_expert].copy_from_slice(vals);
            };
            // Row 0: distinct pseudo-random logits (well-separated, no ties).
            let row0: Vec<f32> = (0..n_expert)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 10.0 + i as f32 * 0.001)
                .collect();
            set_row(0, &row0);
            // Row 1: mixed NaN + finite.
            let mut row1 = row0.clone();
            row1[5] = f32::NAN;
            set_row(1, &row1);
            // Row 2: +inf plus finite/-inf mix.
            let mut row2 = row0.clone();
            row2[2] = f32::INFINITY;
            row2[17] = f32::INFINITY;
            row2[9] = f32::NEG_INFINITY;
            row2[3] = f32::NEG_INFINITY;
            set_row(2, &row2);
            // Row 3: all -inf (zero probabilities).
            set_row(3, &vec![f32::NEG_INFINITY; n_expert]);
            // Row 4: all equal (lower-index tie-break).
            set_row(4, &vec![2.5f32; n_expert]);
            // Row 5: all NaN (uniform after zeroing -> lowest indices equal weights).
            set_row(5, &vec![f32::NAN; n_expert]);
            // Row 6: more +inf entries than top-k (lower indices, renormalized).
            let mut row6 = vec![-3.0f32; n_expert];
            for &i in &[4usize, 11, 0, 25, 30, 7] {
                row6[i] = f32::INFINITY;
            }
            set_row(6, &row6);
            // Row 7: large magnitudes (max-subtraction stability).
            let row7: Vec<f32> = (0..n_expert)
                .map(|i| {
                    if i % 2 == 0 {
                        80.0 - i as f32 * 0.01
                    } else {
                        -80.0 + i as f32 * 0.02
                    }
                })
                .collect();
            set_row(7, &row7);
            // Row 8: near-ties at the top (1e-4 spacing).
            let mut row8 = vec![-5.0f32; n_expert];
            row8[13] = 2.0003;
            row8[2] = 2.0001;
            row8[29] = 2.0;
            row8[7] = 2.0002;
            row8[18] = 1.99;
            set_row(8, &row8);
            // Row 9: zeros / negative values mixed.
            let row9: Vec<f32> = (0..n_expert)
                .map(|i| if i % 3 == 0 { 0.0 } else { -(i as f32) * 0.25 })
                .collect();
            set_row(9, &row9);

            let act = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-test-act"),
                size: (logits.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&act, 0, bytemuck::cast_slice(&logits));
            let route_bytes = 4u64 * cap as u64 * 4;
            let route = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-test-route"),
                size: route_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-test-params"),
                size: MOE_PARAM_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rp = MoeRouteParams::new(
                n_expert as u32,
                topk as u32,
                tokens as u32,
                0,
                cap,
                0,
                cap,
                cap * 2,
                cap * 3,
            );
            queue.write_buffer(&params, 0, bytemuck::bytes_of(&rp));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-fast-route-test-bg"),
                layout: &moe.route_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: route.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: std::num::NonZeroU64::new(MOE_PARAM_BYTES as u64),
                        }),
                    },
                ],
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-test-readback"),
                size: route_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-fast-route-test"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-fast-route-test-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&moe.pipelines.route);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(tokens as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&route, 0, &readback, 0, route_bytes);
            queue.submit(Some(encoder.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let _ = device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let data: Vec<u32> = {
                let slice = readback.slice(..);
                let view = slice.get_mapped_range();
                bytemuck::cast_slice(&view).to_vec()
            };
            readback.unmap();
            let cap = cap as usize;
            let mut max_wdiff = 0f32;
            for tok in 0..tokens {
                let mut host_logits = logits[tok * n_expert..(tok + 1) * n_expert].to_vec();
                let mut host = Vec::new();
                route_logits(&mut host_logits, topk, &mut host);
                assert_eq!(host.len(), topk, "token {tok}");
                for (rank, &(he, hw)) in host.iter().enumerate() {
                    let pair = tok * topk + rank;
                    let ge = data[pair];
                    let gp = data[cap + pair];
                    let gw = f32::from_bits(data[2 * cap + pair]);
                    let gt = data[3 * cap + pair];
                    assert_eq!(ge, he, "token {tok} rank {rank} expert mismatch");
                    assert_eq!(gp, pair as u32, "token {tok} pair_of identity");
                    assert_eq!(gt, tok as u32, "token {tok} token_ids section");
                    let wdiff = (gw - hw).abs();
                    max_wdiff = max_wdiff.max(wdiff);
                    assert!(
                        wdiff <= 2e-4,
                        "token {tok} rank {rank} weight {gw} vs host {hw} (diff {wdiff})"
                    );
                }
            }
            eprintln!("route kernel max weight diff vs host: {max_wdiff:e}");
            assert!(max_wdiff <= 2e-4);
        }

        #[test]
        fn moe_gpu_fast_solo_matches_legacy_and_counts() {
            if skip("moe_gpu_fast_solo_matches_legacy_and_counts") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-solo", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let legacy = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            // 40-token prompt fills every expert key in both layers (chunked
            // 32+8 prefill), so the following decode calls take the fast path.
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let (pre_off, dec_off) = run_solo(&legacy, &prompt, &decode);
            let off_perf = legacy.moe_perf_stats().unwrap();
            assert_eq!(off_perf.fast_layers, 0);
            assert_eq!(off_perf.fast_calls, 0);
            assert_eq!(off_perf.fast_submits, 0);

            let fast = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            assert!(fast.moe.as_ref().unwrap().plan.layer_aligned);
            let (pre_fast, dec_fast) = run_solo(&fast, &prompt, &decode);
            let perf = fast.moe_perf_stats().unwrap();
            assert!(fast.moe.as_ref().unwrap().fast_ready());
            assert!(perf.fast_calls >= decode.len() as u64, "{perf:?}");
            assert!(perf.fast_layers >= decode.len() as u64 * cfg.n_layer as u64);
            assert_eq!(perf.fast_submits, perf.fast_calls);
            // Prefill ran legacy before the cache completed; decode output should
            // match within the documented GPU-routing numeric tolerance.
            let pre_diff = max_abs_diff(&pre_fast, &pre_off);
            let mut max_dec_diff = 0f32;
            for (a, b) in dec_fast.iter().zip(dec_off.iter()) {
                max_dec_diff = max_dec_diff.max(max_abs_diff(a, b));
                assert_eq!(greedy_argmax(a), greedy_argmax(b));
            }
            eprintln!("fast solo prefill diff {pre_diff:e}, decode max diff {max_dec_diff:e}");
            assert!(pre_diff <= 2e-2, "prefill diff {pre_diff}");
            assert!(max_dec_diff <= 2e-2, "decode diff {max_dec_diff}");
            let st = fast.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert!(st.hits >= (decode.len() * cfg.n_layer) as u64, "{st:?}");
        }
        fn run_shared_solo(
            shared: &Arc<GpuShared>,
            prompt: &[u32],
            decode: &[u32],
        ) -> (Vec<f32>, Vec<Vec<f32>>) {
            let mut runner = shared.create_runner(0).unwrap();
            let pre = runner
                .prefill_tokens(prompt, 0, true)
                .unwrap()
                .expect("prefill logits");
            let mut dec = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                dec.push(
                    runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec(),
                );
            }
            (pre, dec)
        }

        fn raw_spec(
            tag: &str,
            gate: GgmlType,
            up: GgmlType,
            down: GgmlType,
            e: usize,
            ffe: usize,
        ) -> (Arc<GgufFile>, ModelConfig) {
            let spec = TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate, up, down, e, ffe);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            (Arc::new(gguf), cfg)
        }

        #[test]
        fn moe_gpu_fast_all_storage_families_and_kv_types_match_legacy() {
            if skip("moe_gpu_fast_all_storage_families_and_kv_types_match_legacy") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            // (name, gguf, cfg, dense format, storage)
            let mut cases: Vec<(
                String,
                Arc<GgufFile>,
                ModelConfig,
                GpuWeightFormat,
                ExpertStorageMode,
            )> = Vec::new();
            for (ty_name, ty) in [
                ("q4k", GgmlType::Q4_K),
                ("q5k", GgmlType::Q5_K),
                ("q6k", GgmlType::Q6_K),
                ("q8_0", GgmlType::Q8_0),
                ("q4_0", GgmlType::Q4_0),
                ("q5_0", GgmlType::Q5_0),
                ("q2k", GgmlType::Q2_K),
                ("q3k", GgmlType::Q3_K),
                ("iq2_xxs", GgmlType::IQ2_XXS),
                ("iq2_xs", GgmlType::IQ2_XS),
                ("mxfp4", GgmlType::MXFP4),
                ("iq4_xs", GgmlType::IQ4_XS),
                ("iq2_s", GgmlType::IQ2_S),
                ("iq1_s", GgmlType::IQ1_S),
                ("iq1_m", GgmlType::IQ1_M),
                ("q4_1", GgmlType::Q4_1),
                ("q5_1", GgmlType::Q5_1),
                ("q8_1", GgmlType::Q8_1),
                ("q8_k", GgmlType::Q8_K),
                ("q2_0", GgmlType::Q2_0),
                ("q1_0", GgmlType::Q1_0),
                ("iq4_nl", GgmlType::IQ4_NL),
                ("iq3_xxs", GgmlType::IQ3_XXS),
                ("iq3_s", GgmlType::IQ3_S),
                ("tq1_0", GgmlType::TQ1_0),
                ("tq2_0", GgmlType::TQ2_0),
                ("nvfp4", GgmlType::NVFP4),
                ("ptq1_0", GgmlType::PTQ1_0),
            ] {
                let spec = TinyMoeSpec::raw_moe("qwen3moe", ty, ty, ty);
                let (gguf, cfg) =
                    write_tiny_moe_model_in_memory(&format!("fast-raw-{ty_name}"), &spec);
                let gguf = Arc::new(gguf);
                let storage =
                    resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, GpuWeightFormat::F16)
                        .unwrap();
                match &storage {
                    ExpertStorageMode::Raw(kind) => {
                        assert!(kind.gate_ty.name().eq_ignore_ascii_case(ty.name()));
                        assert!(kind.down_ty.name().eq_ignore_ascii_case(ty.name()));
                    }
                    _ => panic!("expected raw storage for {ty_name}"),
                }
                cases.push((
                    format!("raw-{ty_name}"),
                    gguf,
                    cfg,
                    GpuWeightFormat::F16,
                    storage,
                ));
            }
            // Mixed new + existing types with multi-block rows (e=512/ffe=768
            // for 256-value blocks; e=96/ffe=128 for 32-value blocks).
            for (name, gate_ty, down_ty, e, ffe) in [
                (
                    "raw-mixed-q2k-q6k",
                    GgmlType::Q2_K,
                    GgmlType::Q6_K,
                    512usize,
                    768usize,
                ),
                (
                    "raw-mixed-q8_0-mxfp4",
                    GgmlType::Q8_0,
                    GgmlType::MXFP4,
                    96,
                    128,
                ),
                (
                    "raw-mixed-iq2_xxs-iq2_xs",
                    GgmlType::IQ2_XXS,
                    GgmlType::IQ2_XS,
                    512,
                    768,
                ),
                (
                    "raw-mixed-q4k-iq4_xs",
                    GgmlType::Q4_K,
                    GgmlType::IQ4_XS,
                    512,
                    768,
                ),
                (
                    "raw-mixed-iq2_xxs-iq2_s",
                    GgmlType::IQ2_XXS,
                    GgmlType::IQ2_S,
                    512,
                    768,
                ),
                (
                    "raw-mixed-iq1_s-iq1_m",
                    GgmlType::IQ1_S,
                    GgmlType::IQ1_M,
                    512,
                    768,
                ),
                (
                    "raw-mixed-q4_1-q5_1",
                    GgmlType::Q4_1,
                    GgmlType::Q5_1,
                    96,
                    128,
                ),
                (
                    "raw-mixed-q8_k-iq4_nl",
                    GgmlType::Q8_K,
                    GgmlType::IQ4_NL,
                    512,
                    768,
                ),
                (
                    "raw-mixed-q2_0-q1_0",
                    GgmlType::Q2_0,
                    GgmlType::Q1_0,
                    512,
                    768,
                ),
                (
                    "raw-mixed-iq3_xxs-iq3_s",
                    GgmlType::IQ3_XXS,
                    GgmlType::IQ3_S,
                    512,
                    768,
                ),
                (
                    "raw-q2_0-3blk-odd",
                    GgmlType::Q2_0,
                    GgmlType::Q2_0,
                    192,
                    192,
                ),
                (
                    "raw-q1_0-3blk-odd",
                    GgmlType::Q1_0,
                    GgmlType::Q1_0,
                    384,
                    384,
                ),
                (
                    "raw-mixed-q2_0-q1_0-3blk-odd",
                    GgmlType::Q2_0,
                    GgmlType::Q1_0,
                    192,
                    384,
                ),
                (
                    "raw-mixed-q2_0-q1_0-1blk-odd",
                    GgmlType::Q2_0,
                    GgmlType::Q1_0,
                    64,
                    128,
                ),
                ("raw-tq1_0", GgmlType::TQ1_0, GgmlType::TQ1_0, 512, 768),
                ("raw-tq2_0", GgmlType::TQ2_0, GgmlType::TQ2_0, 512, 768),
                ("raw-nvfp4", GgmlType::NVFP4, GgmlType::NVFP4, 512, 768),
                ("raw-ptq1_0", GgmlType::PTQ1_0, GgmlType::PTQ1_0, 512, 768),
                (
                    "raw-mixed-tq1_0-ptq1_0",
                    GgmlType::TQ1_0,
                    GgmlType::PTQ1_0,
                    512,
                    768,
                ),
                (
                    "raw-mixed-nvfp4-tq2_0",
                    GgmlType::NVFP4,
                    GgmlType::TQ2_0,
                    512,
                    768,
                ),
                (
                    "raw-mixed-ptq1_0-nvfp4",
                    GgmlType::PTQ1_0,
                    GgmlType::NVFP4,
                    512,
                    768,
                ),
                (
                    "raw-tq1_0-3blk-odd",
                    GgmlType::TQ1_0,
                    GgmlType::TQ1_0,
                    768,
                    768,
                ),
                (
                    "raw-tq2_0-3blk-odd",
                    GgmlType::TQ2_0,
                    GgmlType::TQ2_0,
                    768,
                    768,
                ),
                (
                    "raw-mixed-tq1_0-tq2_0-1blk-odd",
                    GgmlType::TQ1_0,
                    GgmlType::TQ2_0,
                    256,
                    256,
                ),
                (
                    "raw-ptq1_0-1blk",
                    GgmlType::PTQ1_0,
                    GgmlType::PTQ1_0,
                    128,
                    128,
                ),
                ("raw-nvfp4-3blk", GgmlType::NVFP4, GgmlType::NVFP4, 192, 192),
                (
                    "raw-mixed-nvfp4-ptq1_0-odd",
                    GgmlType::NVFP4,
                    GgmlType::PTQ1_0,
                    192,
                    128,
                ),
            ] {
                let spec =
                    TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate_ty, gate_ty, down_ty, e, ffe);
                let (gguf, cfg) = write_tiny_moe_model_in_memory(name, &spec);
                let gguf = Arc::new(gguf);
                let storage =
                    resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, GpuWeightFormat::F16)
                        .unwrap();
                assert_eq!(
                    storage,
                    ExpertStorageMode::Raw(RawExpertKind {
                        gate_ty: RawQuantType::from_ggml(gate_ty).unwrap(),
                        down_ty: RawQuantType::from_ggml(down_ty).unwrap(),
                    }),
                    "{name}"
                );
                cases.push((name.to_string(), gguf, cfg, GpuWeightFormat::F16, storage));
            }
            for (fmt, name) in [
                (GpuWeightFormat::F16, "f16"),
                (GpuWeightFormat::F32, "f32"),
                (GpuWeightFormat::Q8_0, "q8_0"),
            ] {
                let (gguf, cfg) = packed_spec(&format!("fast-packed-{name}"), fmt);
                cases.push((
                    format!("packed-{name}"),
                    gguf,
                    cfg,
                    fmt,
                    ExpertStorageMode::Packed(fmt),
                ));
            }
            let mut worst = 0f32;
            for (name, gguf, cfg, fmt, storage) in &cases {
                for kv in [KvCacheType::F16, KvCacheType::Int8] {
                    let legacy = build_shared(
                        gguf,
                        cfg,
                        *fmt,
                        *storage,
                        kv,
                        1,
                        cfg.n_layer,
                        full_budget(),
                        MoeFastPath::Off,
                    );
                    let fast = build_shared(
                        gguf,
                        cfg,
                        *fmt,
                        *storage,
                        kv,
                        1,
                        cfg.n_layer,
                        full_budget(),
                        MoeFastPath::Auto,
                    );
                    assert!(
                        fast.moe.as_ref().unwrap().plan.layer_aligned,
                        "{name} layer-aligned"
                    );
                    let (pre_off, dec_off) = run_shared_solo(&legacy, &prompt, &decode);
                    // Warm the complete cache with non-logits prefills so the
                    // measured fresh runner's 40-token prefill (32+8 chunked)
                    // and decode both take the fast batch/solo paths. Low-bit
                    // fixtures can route very sharply on the first token set,
                    // so try a few distinct prompts until every key is touched.
                    for attempt in 0..4u32 {
                        let warm_tokens: Vec<u32> = match attempt {
                            0 => prompt.clone(),
                            1 => (0..40).map(|i| (i * 11 + 5) % 60).collect(),
                            2 => (0..40).map(|i| (i * 13 + 7) % 60).collect(),
                            _ => (0..40).map(|i| (i * 17 + 1) % 60).collect(),
                        };
                        let mut warm = fast.create_runner(0).unwrap();
                        warm.prefill_tokens(&warm_tokens, 0, false).unwrap();
                        if fast.moe.as_ref().unwrap().fast_ready() {
                            break;
                        }
                    }
                    assert!(
                        fast.moe.as_ref().unwrap().fast_ready(),
                        "{name} {kv:?} fast_ready after complete prefill: {:?}",
                        fast.moe_cache_stats().unwrap()
                    );
                    let perf_before_prefill = fast.moe_perf_stats().unwrap();
                    let mut fast_runner = fast.create_runner(0).unwrap();
                    let pre_fast = fast_runner
                        .prefill_tokens(&prompt, 0, true)
                        .unwrap()
                        .unwrap()
                        .to_vec();
                    let perf_after_prefill = fast.moe_perf_stats().unwrap();
                    assert_eq!(
                        perf_after_prefill.fast_calls,
                        perf_before_prefill.fast_calls + 2,
                        "{name} {kv:?} prefill fast_calls (2 chunks): {perf_after_prefill:?}"
                    );
                    assert_eq!(
                        perf_after_prefill.fast_layers,
                        perf_before_prefill.fast_layers + 2 * cfg.n_layer as u64,
                        "{name} {kv:?} prefill fast_layers: {perf_after_prefill:?}"
                    );
                    assert_eq!(
                        perf_after_prefill.fast_submits,
                        perf_before_prefill.fast_submits + 2,
                        "{name} {kv:?} prefill fast_submits: {perf_after_prefill:?}"
                    );
                    let mut dec_fast = Vec::with_capacity(decode.len());
                    for (i, &tok) in decode.iter().enumerate() {
                        let before_tok = fast.moe_perf_stats().unwrap();
                        let out = fast_runner
                            .forward_token(tok, prompt.len() + i)
                            .unwrap()
                            .to_vec();
                        let after_tok = fast.moe_perf_stats().unwrap();
                        assert_eq!(
                            after_tok.fast_calls,
                            before_tok.fast_calls + 1,
                            "{name} {kv:?} decode {i} fast_calls: {after_tok:?}"
                        );
                        assert_eq!(
                            after_tok.fast_layers,
                            before_tok.fast_layers + cfg.n_layer as u64,
                            "{name} {kv:?} decode {i} fast_layers: {after_tok:?}"
                        );
                        assert_eq!(
                            after_tok.fast_submits,
                            before_tok.fast_submits + 1,
                            "{name} {kv:?} decode {i} fast_submits: {after_tok:?}"
                        );
                        dec_fast.push(out);
                    }
                    let perf = fast.moe_perf_stats().unwrap();
                    assert_eq!(
                        perf.fast_calls,
                        perf_before_prefill.fast_calls + 2 + decode.len() as u64,
                        "{name} {kv:?}: {perf:?}"
                    );
                    assert_eq!(
                        perf.fast_layers,
                        perf_before_prefill.fast_layers
                            + (2 + decode.len() as u64) * cfg.n_layer as u64,
                        "{name} {kv:?}: {perf:?}"
                    );
                    assert_eq!(perf.fast_submits, perf.fast_calls);
                    let pd = max_abs_diff(&pre_fast, &pre_off);
                    worst = worst.max(pd);
                    assert!(pd <= 2e-3, "{name} {kv:?} prefill diff {pd}");
                    for (i, (a, b)) in dec_fast.iter().zip(dec_off.iter()).enumerate() {
                        let d = max_abs_diff(a, b);
                        worst = worst.max(d);
                        assert!(d <= 2e-3, "{name} {kv:?} decode {i} diff {d}");
                        assert_eq!(
                            greedy_argmax(a),
                            greedy_argmax(b),
                            "{name} {kv:?} decode {i} argmax"
                        );
                    }
                    let st = fast.moe_cache_stats().unwrap();
                    assert!(st.poisoned.is_none(), "{name} {kv:?}: {st:?}");
                    assert!(st.evictions == 0, "{name} {kv:?} complete cache: {st:?}");
                    assert!(st.hits > 0, "{name} {kv:?}: {st:?}");
                }
            }
            eprintln!(
                "fast vs legacy all {} storage cases x f16/int8 worst logit diff: {worst:e}",
                cases.len()
            );
            assert!(worst <= 2e-3, "worst diff {worst}");
        }

        #[test]
        fn moe_gpu_fast_raw_multiblock_mixed_matches_legacy() {
            if skip("moe_gpu_fast_raw_multiblock_mixed_matches_legacy") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = raw_spec(
                "fast-raw-mixed",
                GgmlType::Q4_K,
                GgmlType::Q4_K,
                GgmlType::Q6_K,
                512,
                768,
            );
            let storage =
                resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, GpuWeightFormat::F16)
                    .unwrap();
            assert!(matches!(storage, ExpertStorageMode::Raw(_)));
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(3);
            let legacy = build_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let fast = build_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            assert!(fast.moe.as_ref().unwrap().plan.layer_aligned);
            let (pre_off, dec_off) = run_shared_solo(&legacy, &prompt, &decode);
            let mut warm = fast.create_runner(0).unwrap();
            warm.prefill_tokens(&prompt, 0, false).unwrap();
            assert!(fast.moe.as_ref().unwrap().fast_ready());
            let perf_before_prefill = fast.moe_perf_stats().unwrap();
            let mut fast_runner = fast.create_runner(0).unwrap();
            let pre_fast = fast_runner
                .prefill_tokens(&prompt, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let perf_after_prefill = fast.moe_perf_stats().unwrap();
            assert_eq!(
                perf_after_prefill.fast_calls,
                perf_before_prefill.fast_calls + 2,
                "multiblock prefill fast_calls: {perf_after_prefill:?}"
            );
            assert_eq!(
                perf_after_prefill.fast_layers,
                perf_before_prefill.fast_layers + 2 * cfg.n_layer as u64,
                "multiblock prefill fast_layers: {perf_after_prefill:?}"
            );
            assert_eq!(
                perf_after_prefill.fast_submits,
                perf_before_prefill.fast_submits + 2,
                "multiblock prefill fast_submits: {perf_after_prefill:?}"
            );
            let mut dec_fast = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                let before_tok = fast.moe_perf_stats().unwrap();
                let out = fast_runner
                    .forward_token(tok, prompt.len() + i)
                    .unwrap()
                    .to_vec();
                let after_tok = fast.moe_perf_stats().unwrap();
                assert_eq!(
                    after_tok.fast_calls,
                    before_tok.fast_calls + 1,
                    "multiblock decode {i} fast_calls: {after_tok:?}"
                );
                assert_eq!(
                    after_tok.fast_layers,
                    before_tok.fast_layers + cfg.n_layer as u64,
                    "multiblock decode {i} fast_layers: {after_tok:?}"
                );
                assert_eq!(
                    after_tok.fast_submits,
                    before_tok.fast_submits + 1,
                    "multiblock decode {i} fast_submits: {after_tok:?}"
                );
                dec_fast.push(out);
            }
            let pd = max_abs_diff(&pre_fast, &pre_off);
            assert!(pd <= 1e-4, "multiblock prefill diff {pd}");
            for (i, (a, b)) in dec_fast.iter().zip(dec_off.iter()).enumerate() {
                let d = max_abs_diff(a, b);
                assert!(d <= 1e-4, "multiblock decode {i} diff {d}");
                assert_eq!(greedy_argmax(a), greedy_argmax(b));
            }
            let perf = fast.moe_perf_stats().unwrap();
            assert_eq!(
                perf.fast_calls,
                perf_before_prefill.fast_calls + 2 + decode.len() as u64,
                "{perf:?}"
            );
            assert_eq!(perf.fast_submits, perf.fast_calls);
        }

        #[test]
        fn moe_gpu_fast_batch_chunked_prefill_and_verify_rows_match_legacy() {
            if skip("moe_gpu_fast_batch_chunked_prefill_and_verify_rows_match_legacy") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-batch", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            for kv in [KvCacheType::F16, KvCacheType::Int8] {
                let legacy = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                    MoeFastPath::Off,
                );
                let (pre_ref, dec_ref) = run_shared_solo(&legacy, &prompt, &decode);
                let fast = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                    MoeFastPath::Auto,
                );
                // Warm up the complete cache without needing logits so the
                // fresh measured runner takes the fast batch path from chunk 1.
                let mut warm = fast.create_runner(0).unwrap();
                warm.prefill_tokens(&prompt, 0, false).unwrap();
                assert!(fast.moe.as_ref().unwrap().fast_ready());
                let perf_before = fast.moe_perf_stats().unwrap();
                let mut runner = fast.create_runner(0).unwrap();
                let pre = runner.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
                let pre_diff = max_abs_diff(&pre, &pre_ref);
                assert!(
                    pre_diff <= 1e-4,
                    "{kv:?} fast batch prefill diff {pre_diff}"
                );
                let perf_prefill = fast.moe_perf_stats().unwrap();
                assert_eq!(
                    perf_prefill.fast_calls,
                    perf_before.fast_calls + 2,
                    "{kv:?} prefill fast_calls (32+8 chunks): {perf_prefill:?}"
                );
                assert_eq!(
                    perf_prefill.fast_layers,
                    perf_before.fast_layers + 2 * cfg.n_layer as u64,
                    "{kv:?} prefill fast_layers: {perf_prefill:?}"
                );
                assert_eq!(
                    perf_prefill.fast_submits,
                    perf_before.fast_submits + 2,
                    "{kv:?} prefill fast_submits: {perf_prefill:?}"
                );
                for (i, (&tok, b)) in decode.iter().zip(dec_ref.iter()).enumerate() {
                    let before_tok = fast.moe_perf_stats().unwrap();
                    let out = runner.forward_token(tok, prompt.len() + i).unwrap();
                    let after_tok = fast.moe_perf_stats().unwrap();
                    assert_eq!(
                        after_tok.fast_calls,
                        before_tok.fast_calls + 1,
                        "{kv:?} decode {i} fast_calls: {after_tok:?}"
                    );
                    assert_eq!(
                        after_tok.fast_layers,
                        before_tok.fast_layers + cfg.n_layer as u64,
                        "{kv:?} decode {i} fast_layers: {after_tok:?}"
                    );
                    assert_eq!(
                        after_tok.fast_submits,
                        before_tok.fast_submits + 1,
                        "{kv:?} decode {i} fast_submits: {after_tok:?}"
                    );
                    let d = max_abs_diff(out, b);
                    assert!(d <= 1e-4, "{kv:?} decode {i} diff {d}");
                    assert_eq!(greedy_argmax(out), greedy_argmax(b));
                }
                // Verify rows 1..=8 use the same fast batch path on a fresh
                // runner with the complete cache already resident: each
                // iteration's 6-token prefix prefill is one fast batch call and
                // each verify_tokens call is exactly one fast batch submit.
                let prefix = prompt_tokens(6);
                let drafts = decode_tokens(8);
                let before = fast.moe_perf_stats().unwrap();
                for b in 1..=8usize {
                    // Each verify call appends KV rows at its own fresh prefix.
                    let mut ref_runner = legacy.create_runner(0).unwrap();
                    let ref_pre = ref_runner
                        .prefill_tokens(&prefix, 0, true)
                        .unwrap()
                        .unwrap();
                    let mut ver_runner = fast.create_runner(0).unwrap();
                    let before_prefix = fast.moe_perf_stats().unwrap();
                    let ver_pre = ver_runner
                        .prefill_tokens(&prefix, 0, true)
                        .unwrap()
                        .unwrap();
                    let after_prefix = fast.moe_perf_stats().unwrap();
                    assert_eq!(
                        after_prefix.fast_calls,
                        before_prefix.fast_calls + 1,
                        "{kv:?} verify prefix {b} fast_calls: {after_prefix:?}"
                    );
                    assert_eq!(
                        after_prefix.fast_layers,
                        before_prefix.fast_layers + cfg.n_layer as u64,
                        "{kv:?} verify prefix {b} fast_layers: {after_prefix:?}"
                    );
                    assert_eq!(
                        after_prefix.fast_submits,
                        before_prefix.fast_submits + 1,
                        "{kv:?} verify prefix {b} fast_submits: {after_prefix:?}"
                    );
                    let vp = max_abs_diff(&ver_pre, &ref_pre);
                    assert!(vp <= 1e-4, "{kv:?} verify prefix diff {vp}");
                    let rows_ref = ref_runner
                        .verify_tokens(&drafts[..b], prefix.len())
                        .unwrap();
                    let rows_fast = ver_runner
                        .verify_tokens(&drafts[..b], prefix.len())
                        .unwrap();
                    let after_verify = fast.moe_perf_stats().unwrap();
                    assert_eq!(
                        after_verify.fast_calls,
                        after_prefix.fast_calls + 1,
                        "{kv:?} verify rows {b} fast_calls: {after_verify:?}"
                    );
                    assert_eq!(
                        after_verify.fast_layers,
                        after_prefix.fast_layers + cfg.n_layer as u64,
                        "{kv:?} verify rows {b} fast_layers: {after_verify:?}"
                    );
                    assert_eq!(
                        after_verify.fast_submits,
                        after_prefix.fast_submits + 1,
                        "{kv:?} verify rows {b} fast_submits: {after_verify:?}"
                    );
                    assert_eq!(rows_fast.len(), b * cfg.n_vocab);
                    assert_eq!(rows_ref.len(), rows_fast.len());
                    let d = max_abs_diff(&rows_fast, &rows_ref);
                    assert!(d <= 1e-4, "{kv:?} verify rows {b} diff {d}");
                }
                let after = fast.moe_perf_stats().unwrap();
                assert_eq!(
                    after.fast_calls,
                    before.fast_calls + 16,
                    "{kv:?} 8 prefix prefills + 8 verify calls: {after:?}"
                );
                assert_eq!(
                    after.fast_layers,
                    before.fast_layers + 16 * cfg.n_layer as u64,
                    "{kv:?}: {after:?}"
                );
                assert_eq!(after.fast_submits, before.fast_submits + 16);
                let st = fast.moe_cache_stats().unwrap();
                assert!(st.poisoned.is_none(), "{st:?}");
            }
        }

        #[test]
        fn moe_gpu_fast_hybrid_suffix_and_multislot_concurrent() {
            if skip("moe_gpu_fast_hybrid_suffix_and_multislot_concurrent") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-hybrid", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::F16;
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let run_hybrid = |fast_path: MoeFastPath| -> (Vec<f32>, Vec<Vec<f32>>, Arc<GpuShared>) {
                let shared = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    1,
                    full_budget(),
                    fast_path,
                );
                let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
                let mut gpu = shared.create_runner(0).unwrap();
                let prefix_layers = gpu.first_layer();
                assert_eq!(prefix_layers, 1);
                let mut pre = Vec::new();
                for (i, &tok) in prompt.iter().enumerate() {
                    let hidden = cpu.forward_prefix_hidden(tok, i, prefix_layers).unwrap();
                    let want = i + 1 == prompt.len();
                    let out = gpu.forward_from_hidden(&hidden, i, want).unwrap();
                    if want {
                        pre = out.expect("hybrid prefill logits").to_vec();
                    }
                }
                let mut dec = Vec::new();
                for (i, &tok) in decode.iter().enumerate() {
                    let pos = prompt.len() + i;
                    let hidden = cpu.forward_prefix_hidden(tok, pos, prefix_layers).unwrap();
                    let out = gpu.forward_from_hidden(&hidden, pos, true).unwrap();
                    dec.push(out.expect("hybrid decode logits").to_vec());
                }
                (pre, dec, shared)
            };
            let (pre_off, dec_off, _) = run_hybrid(MoeFastPath::Off);
            let (pre_fast, dec_fast, fast_hybrid) = run_hybrid(MoeFastPath::Auto);
            let perf = fast_hybrid.moe_perf_stats().unwrap();
            assert!(perf.fast_calls > 0, "{perf:?}");
            assert!(perf.fast_layers >= perf.fast_calls, "{perf:?}");
            let pd = max_abs_diff(&pre_fast, &pre_off);
            assert!(pd <= 1e-4, "hybrid fast prefill diff {pd}");
            for (i, (a, b)) in dec_fast.iter().zip(dec_off.iter()).enumerate() {
                let d = max_abs_diff(a, b);
                assert!(d <= 1e-4, "hybrid fast decode {i} diff {d}");
                assert_eq!(greedy_argmax(a), greedy_argmax(b));
            }

            // Two concurrent slots sharing one complete-cache fast context.
            let prompt_a = prompt_tokens(8);
            let decode_a = decode_tokens(4);
            let prompt_b: Vec<u32> = (0..8).map(|i| ((i * 5 + 1) % 60) as u32).collect();
            let decode_b: Vec<u32> = (0..4).map(|i| ((31 + i * 5) % 61) as u32).collect();
            let legacy = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                2,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let (pre_a_ref, dec_a_ref) = run_shared_solo(&legacy, &prompt_a, &decode_a);
            let (pre_b_ref, dec_b_ref) = run_shared_solo(&legacy, &prompt_b, &decode_b);
            let fast = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                2,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            let mut warm = fast.create_runner(0).unwrap();
            warm.prefill_tokens(&prompt_tokens(40), 0, false).unwrap();
            assert!(fast.moe.as_ref().unwrap().fast_ready());
            let spawn = |slot: usize, prompt: Vec<u32>, decode: Vec<u32>| {
                let shared = Arc::clone(&fast);
                std::thread::spawn(move || {
                    let mut r = shared.create_runner(slot).unwrap();
                    let pre = r.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
                    let mut dec = Vec::new();
                    for (i, &tok) in decode.iter().enumerate() {
                        dec.push(r.forward_token(tok, prompt.len() + i).unwrap().to_vec());
                    }
                    (pre, dec)
                })
            };
            let ha = spawn(0, prompt_a, decode_a);
            let hb = spawn(1, prompt_b, decode_b);
            let (pre_a, dec_a) = ha.join().unwrap();
            let (pre_b, dec_b) = hb.join().unwrap();
            assert!(max_abs_diff(&pre_a, &pre_a_ref) <= 1e-4);
            assert!(max_abs_diff(&pre_b, &pre_b_ref) <= 1e-4);
            for i in 0..4 {
                assert!(max_abs_diff(&dec_a[i], &dec_a_ref[i]) <= 1e-4);
                assert!(max_abs_diff(&dec_b[i], &dec_b_ref[i]) <= 1e-4);
            }
            let perf = fast.moe_perf_stats().unwrap();
            assert!(perf.fast_calls >= 10, "{perf:?}");
            let st = fast.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert!(st.evictions == 0, "{st:?}");
        }

        #[test]
        fn moe_gpu_fast_vs_fast_bit_exact_across_shard_layouts() {
            if skip("moe_gpu_fast_vs_fast_bit_exact_across_shard_layouts") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-shards", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::F16;
            let n_expert = cfg.n_expert as u64;
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let two = {
                let _cap = TestMoeShardCapOverride::set(n_expert);
                build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                    MoeFastPath::Auto,
                )
            };
            let one = {
                let _cap = TestMoeShardCapOverride::set(n_expert * 2);
                build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    full_budget(),
                    MoeFastPath::Auto,
                )
            };
            let p_two = &two.moe.as_ref().unwrap().plan;
            let p_one = &one.moe.as_ref().unwrap().plan;
            assert!(p_two.layer_aligned && p_one.layer_aligned);
            assert_eq!(p_two.shards, 2);
            assert_eq!(p_one.shards, 1);
            let (pre_two, dec_two) = run_shared_solo(&two, &prompt, &decode);
            let (pre_one, dec_one) = run_shared_solo(&one, &prompt, &decode);
            assert_bits_eq(&pre_two, &pre_one, "fast vs fast shard layouts prefill");
            for i in 0..decode.len() {
                assert_bits_eq(
                    &dec_two[i],
                    &dec_one[i],
                    &format!("fast vs fast shard layouts decode {i}"),
                );
            }
            assert!(two.moe_perf_stats().unwrap().fast_calls >= 4);
            assert!(one.moe_perf_stats().unwrap().fast_calls >= 4);
        }

        #[test]
        fn moe_gpu_fast_poison_failstop_at_entry() {
            if skip("moe_gpu_fast_poison_failstop_at_entry") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-poison", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::F16;
            // Complete cache + fast_ready, then poison: fail-stop at entry.
            let complete = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            let mut warm = complete.create_runner(0).unwrap();
            warm.prefill_tokens(&prompt_tokens(40), 0, false).unwrap();
            assert!(complete.moe.as_ref().unwrap().fast_ready());
            complete
                .moe
                .as_ref()
                .unwrap()
                .set_test_poisoned("injected fast poison");
            let mut runner = complete.create_runner(0).unwrap();
            let perf_before = complete.moe_perf_stats().unwrap();
            let err = runner.forward_token(3, 0).unwrap_err().to_string();
            assert!(err.contains("poisoned"), "{err}");
            assert_eq!(runner.position(), 0);
            let err = runner
                .prefill_tokens(&[1, 2, 3], 0, true)
                .unwrap_err()
                .to_string();
            assert!(err.contains("poisoned"), "{err}");
            assert_eq!(runner.position(), 0);
            let err = runner.verify_tokens(&[1, 2], 0).unwrap_err().to_string();
            assert!(err.contains("poisoned"), "{err}");
            assert_eq!(runner.position(), 0);
            let perf_after = complete.moe_perf_stats().unwrap();
            assert_eq!(perf_after.fast_calls, perf_before.fast_calls);
            assert_eq!(perf_after.fast_submits, perf_before.fast_submits);
            // Poisoned before completion (partial cache, fast_ready false):
            // still fails cleanly at entry without advancing position.
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let partial = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                slot,
                MoeFastPath::Auto,
            );
            assert!(!partial.moe.as_ref().unwrap().fast_ready());
            partial
                .moe
                .as_ref()
                .unwrap()
                .set_test_poisoned("injected early poison");
            let mut r2 = partial.create_runner(0).unwrap();
            let err = r2.forward_token(3, 0).unwrap_err().to_string();
            assert!(err.contains("poisoned"), "{err}");
            assert_eq!(r2.position(), 0);
            let st = partial.moe_cache_stats().unwrap();
            assert_eq!(st.poisoned.as_deref(), Some("injected early poison"));
        }
        #[test]
        fn moe_gpu_fast_ineligible_partial_cache_stays_legacy() {
            if skip("moe_gpu_fast_ineligible_partial_cache_stays_legacy") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-partial", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let partial = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                cfg.n_layer,
                slot,
                MoeFastPath::Auto,
            );
            {
                let moe = partial.moe.as_ref().unwrap();
                assert!(
                    !moe.plan.layer_aligned,
                    "partial cache must not be layer-aligned"
                );
                assert_eq!(moe.plan.pinned_layers, 0, "P=0 (wanted <= E)");
                assert_eq!(moe.plan.pinned_slots, 0);
                assert!(moe.plan.layer_blocks.is_empty());
                assert!(!moe.pinned_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 0);
                assert_eq!(moe.legacy_wave_cap(), moe.plan.total_slots as usize);
                assert_eq!(moe.legacy_wave_cap(), 1);
                assert!(!moe.fast_ready());
                assert!(!moe.fast_enabled(&cfg));
                let st0 = partial.moe_cache_stats().unwrap();
                assert_eq!(st0.pinned_layers, Some(0), "{st0:?}");
                assert_eq!(st0.pinned_slots, Some(0), "{st0:?}");
            }
            let prompt = prompt_tokens(6);
            let decode = decode_tokens(3);
            let (pre, dec) = run_shared_solo(&partial, &prompt, &decode);
            assert!(pre.iter().all(|v| v.is_finite()));
            for d in &dec {
                assert!(d.iter().all(|v| v.is_finite()));
            }
            let perf = partial.moe_perf_stats().unwrap();
            assert_eq!(perf.fast_layers, 0, "{perf:?}");
            assert_eq!(perf.fast_calls, 0, "{perf:?}");
            assert_eq!(perf.fast_submits, 0, "{perf:?}");
            assert_eq!(perf.preload_slots, 0, "{perf:?}");
            assert_eq!(perf.preload_bytes, 0, "{perf:?}");
            assert_eq!(perf.preload_ns, 0, "{perf:?}");
            assert!(perf.router_syncs > 0 && perf.ffn_submits > 0, "{perf:?}");
            let st = partial.moe_cache_stats().unwrap();
            assert_eq!(st.pinned_layers, Some(0), "{st:?}");
            assert_eq!(st.pinned_slots, Some(0), "{st:?}");
            assert!(st.evictions > 0 && st.uploads == st.misses, "{st:?}");

            // cap_per_shard < n_expert: complete keyspace still stays legacy
            // (P=0 fallback) even with Auto + allow_partial_pin.
            let keys = cfg.n_layer * cfg.n_expert;
            let narrow = {
                let _cap = TestMoeShardCapOverride::set(3);
                build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    KvCacheType::F16,
                    1,
                    cfg.n_layer,
                    keys as u64 * slot,
                    MoeFastPath::Auto,
                )
            };
            {
                let moe = narrow.moe.as_ref().unwrap();
                assert!(!moe.plan.layer_aligned);
                assert_eq!(moe.plan.pinned_layers, 0, "cap < E => P=0");
                assert_eq!(moe.plan.pinned_slots, 0);
                assert!(moe.plan.layer_blocks.is_empty());
                assert!(!moe.pinned_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 0);
                assert_eq!(moe.plan.total_slots as usize, keys);
                assert_eq!(moe.legacy_wave_cap(), keys);
                assert_eq!(moe.legacy_wave_cap(), moe.wave_cap.min(keys).max(1));
                let st0 = narrow.moe_cache_stats().unwrap();
                assert_eq!(st0.pinned_layers, Some(0), "{st0:?}");
                assert_eq!(st0.pinned_slots, Some(0), "{st0:?}");
            }
            let (npre, ndec) = run_shared_solo(&narrow, &prompt, &decode);
            assert!(npre.iter().all(|v| v.is_finite()));
            for d in &ndec {
                assert!(d.iter().all(|v| v.is_finite()));
            }
            let nperf = narrow.moe_perf_stats().unwrap();
            assert_eq!(nperf.fast_calls, 0, "{nperf:?}");
            assert_eq!(nperf.fast_layers, 0, "{nperf:?}");
            assert_eq!(nperf.fast_submits, 0, "{nperf:?}");
            assert!(nperf.router_syncs > 0 && nperf.ffn_submits > 0, "{nperf:?}");

            // gpu_layers == 1: P formula is always 0 for a partial cache
            // (wanted=5 of 8 keys with E=8, so wanted <= E as well).
            let one_layer = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                1,
                1,
                5 * slot,
                MoeFastPath::Auto,
            );
            {
                let moe = one_layer.moe.as_ref().unwrap();
                assert!(!moe.plan.layer_aligned);
                assert_eq!(moe.plan.pinned_layers, 0, "gpu_layers=1 => P=0");
                assert_eq!(moe.plan.pinned_slots, 0);
                assert!(moe.plan.layer_blocks.is_empty());
                assert!(!moe.pinned_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 0);
                assert_eq!(moe.plan.total_slots, 5);
                assert_eq!(moe.legacy_wave_cap(), 5);
                let st0 = one_layer.moe_cache_stats().unwrap();
                assert_eq!(st0.pinned_layers, Some(0), "{st0:?}");
                assert_eq!(st0.pinned_slots, Some(0), "{st0:?}");
            }
        }
        fn run_route_kernel(
            shared: &GpuShared,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            n_expert: usize,
            params_topk: usize,
            tokens: usize,
            router_off: usize,
            cap_pairs: u32,
            logits_rows: &[f32],
        ) -> Vec<u32> {
            assert_eq!(logits_rows.len(), tokens * n_expert);
            let moe = shared.moe.as_ref().unwrap();
            let mut act_data = vec![0.0f32; router_off + logits_rows.len()];
            act_data[router_off..].copy_from_slice(logits_rows);
            let act = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-helper-act"),
                size: (act_data.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&act, 0, bytemuck::cast_slice(&act_data));
            let route_bytes = 4u64 * cap_pairs as u64 * 4;
            let route = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-helper-route"),
                size: route_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-helper-params"),
                size: MOE_PARAM_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rp = MoeRouteParams::new(
                n_expert as u32,
                params_topk as u32,
                tokens as u32,
                router_off as u32,
                cap_pairs,
                0,
                cap_pairs,
                cap_pairs * 2,
                cap_pairs * 3,
            );
            queue.write_buffer(&params, 0, bytemuck::bytes_of(&rp));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("loki-fast-route-helper-bg"),
                layout: &moe.route_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: route.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: std::num::NonZeroU64::new(MOE_PARAM_BYTES as u64),
                        }),
                    },
                ],
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loki-fast-route-helper-readback"),
                size: route_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-fast-route-helper"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("loki-fast-route-helper-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&moe.pipelines.route);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(tokens as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&route, 0, &readback, 0, route_bytes);
            queue.submit(Some(encoder.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let _ = device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let data: Vec<u32> = {
                let slice = readback.slice(..);
                let view = slice.get_mapped_range();
                bytemuck::cast_slice(&view).to_vec()
            };
            readback.unmap();
            data
        }

        #[allow(clippy::too_many_arguments)]
        fn verify_route_data(
            data: &[u32],
            logits_rows: &[f32],
            n_expert: usize,
            topk: usize,
            tokens: usize,
            cap_pairs: u32,
            ctx: &str,
        ) -> f32 {
            let cap = cap_pairs as usize;
            assert!(data.len() >= 4 * cap, "{ctx}: short route readback");
            let mut max_wdiff = 0f32;
            for tok in 0..tokens {
                let mut host_logits = logits_rows[tok * n_expert..(tok + 1) * n_expert].to_vec();
                let mut host = Vec::new();
                route_logits(&mut host_logits, topk, &mut host);
                assert_eq!(host.len(), topk, "{ctx} token {tok}");
                for (rank, &(he, hw)) in host.iter().enumerate() {
                    let pair = tok * topk + rank;
                    assert!(pair < cap, "{ctx} token {tok} rank {rank} pair >= cap");
                    let ge = data[pair];
                    let gp = data[cap + pair];
                    let gw = f32::from_bits(data[2 * cap + pair]);
                    let gt = data[3 * cap + pair];
                    assert_eq!(ge, he, "{ctx} token {tok} rank {rank} expert mismatch");
                    assert_eq!(gp, pair as u32, "{ctx} token {tok} pair_of identity");
                    assert_eq!(gt, tok as u32, "{ctx} token {tok} token_ids");
                    let wdiff = (gw - hw).abs();
                    max_wdiff = max_wdiff.max(wdiff);
                    assert!(
                        wdiff <= 2e-4,
                        "{ctx} token {tok} rank {rank} weight {gw} vs host {hw} (diff {wdiff})"
                    );
                }
            }
            max_wdiff
        }

        #[test]
        fn moe_fast_route_kernel_boundaries_and_stress() {
            if skip("moe_fast_route_kernel_boundaries_and_stress") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (_info, device, queue) = crate::gpu::test_shared_device().unwrap();
            let (gguf, cfg) = packed_spec("fast-route-bounds", GpuWeightFormat::F16);
            let shared = build_shared(
                &gguf,
                &cfg,
                GpuWeightFormat::F16,
                ExpertStorageMode::Packed(GpuWeightFormat::F16),
                KvCacheType::F16,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let mut max_diff = 0f32;

            // n_expert=1 / topk=1 with a nonzero router_off prefix.
            let rows = [3.0f32, -2.0, 0.0, 5.5];
            let data = run_route_kernel(&shared, &device, &queue, 1, 1, 4, 7, 4, &rows);
            max_diff = max_diff.max(verify_route_data(&data, &rows, 1, 1, 4, 4, "n1-topk1-off"));

            // p.topk > n_expert clamps to the effective top-k (2), including a
            // tied row (lower expert index wins).
            let rows = [1.0f32, 3.0, 4.0, 2.0, 0.5, 0.5];
            let data = run_route_kernel(&shared, &device, &queue, 2, 5, 3, 2, 8, &rows);
            max_diff = max_diff.max(verify_route_data(&data, &rows, 2, 2, 3, 8, "topk-clamp"));

            // Maximum supported geometry: n_expert=512, topk=64 (row 0 finite,
            // row 1 all-NaN uniform tie-break over the lowest 64 indices).
            let mut rows = vec![0f32; 2 * 512];
            for i in 0..512 {
                rows[i] = ((i * 37 % 1009) as f32) / 31.0 - 16.0;
                rows[512 + i] = f32::NAN;
            }
            let data = run_route_kernel(&shared, &device, &queue, 512, 64, 2, 3, 128, &rows);
            max_diff = max_diff.max(verify_route_data(&data, &rows, 512, 64, 2, 128, "512x64"));

            // Pair writes are guarded by p.cap: with cap=2 and 4 tokens the
            // kernel only writes the first two pairs and never touches memory
            // beyond the 2-pair sections.
            let rows = [1.0f32, 2.0, 2.0, 1.0, 9.0, 0.0, 0.0, 9.0];
            let data = run_route_kernel(&shared, &device, &queue, 2, 1, 4, 0, 2, &rows);
            max_diff = max_diff.max(verify_route_data(&data, &rows, 2, 1, 2, 2, "cap-guard"));

            // Stress repeated multi-WG dispatches across finite, all-equal,
            // and NaN rows to exercise shared-memory phase/barrier ordering.
            let n_expert = 32usize;
            let topk = 4usize;
            let tokens = 64usize;
            let cap = (tokens * topk) as u32;
            for iter in 0..24usize {
                let mut rows = vec![0f32; tokens * n_expert];
                for tok in 0..tokens {
                    let row = &mut rows[tok * n_expert..(tok + 1) * n_expert];
                    if (tok + iter) % 17 == 0 {
                        row.fill(f32::NAN);
                    } else if (tok + iter) % 13 == 0 {
                        row.fill(1.25);
                    } else {
                        for (i, v) in row.iter_mut().enumerate() {
                            let seed = (iter * 97 + tok * 31 + i * 17) as u32;
                            *v = ((seed % 1009) as f32) / 17.0 - 30.0;
                        }
                    }
                }
                let data = run_route_kernel(
                    &shared, &device, &queue, n_expert, topk, tokens, 5, cap, &rows,
                );
                max_diff = max_diff.max(verify_route_data(
                    &data,
                    &rows,
                    n_expert,
                    topk,
                    tokens,
                    cap,
                    &format!("stress-iter-{iter}"),
                ));
            }
            eprintln!("route boundaries/stress max weight diff vs host: {max_diff:e}");
            assert!(max_diff <= 2e-4);
        }

        #[test]
        fn moe_fast_dims_predicate_boundaries() {
            let (_, base) = packed_spec("fast-dims-predicate", GpuWeightFormat::F16);
            assert_eq!(MOE_ROUTE_MAX_EXPERTS, 512);
            assert_eq!(MOE_ROUTE_MAX_TOPK, 64);
            for (n_expert, n_expert_used, want) in [
                (1usize, 1usize, true),
                (1, 2, true),   // n_expert_used > n_expert clamps to 1
                (8, 99, true),  // clamps to 8 (<= 64)
                (64, 64, true), // topk boundary 64
                (128, 64, true),
                (512, 64, true),  // max experts + max topk
                (512, 65, false), // effective topk 65
                (513, 1, false),  // n_expert > 512
                (8, 0, false),    // no expert selected
                (1, 0, false),
                (0, 0, false),
            ] {
                let cfg = ModelConfig {
                    n_expert,
                    n_expert_used,
                    ..base.clone()
                };
                assert_eq!(
                    moe_fast_dims_ok(&cfg),
                    want,
                    "n_expert={n_expert} n_expert_used={n_expert_used}"
                );
            }
        }

        #[test]
        fn moe_fast_ready_gate_and_ready_transition() {
            if skip("moe_fast_ready_gate_and_ready_transition") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-ready-gate", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::F16;

            // Complete layer-aligned cache: readiness must stay unpublished for
            // unsupported routing dimensions (same predicate as fast_enabled).
            let gated = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            let moe = gated.moe.as_ref().unwrap();
            assert!(moe.plan.layer_aligned);
            assert!(!moe.fast_ready());
            let keys: Vec<u32> = (0..moe.plan.keys).collect();
            let mut complete = ExpertCache::new(moe.plan.clone());
            let (_slots, misses) = complete.acquire_wave(&keys).unwrap();
            assert_eq!(misses.len(), keys.len());
            assert!(complete.is_complete());
            let too_many_experts = ModelConfig {
                n_expert: 513,
                n_expert_used: 1,
                ..cfg.clone()
            };
            moe.mark_fast_ready_if_complete(&complete, &too_many_experts);
            assert!(
                !moe.fast_ready(),
                "n_expert=513 must not publish fast_ready"
            );
            let too_many_topk = ModelConfig {
                n_expert: 65,
                n_expert_used: 65,
                ..cfg.clone()
            };
            moe.mark_fast_ready_if_complete(&complete, &too_many_topk);
            assert!(
                !moe.fast_ready(),
                "effective topk=65 must not publish fast_ready"
            );
            let zero_topk = ModelConfig {
                n_expert: cfg.n_expert,
                n_expert_used: 0,
                ..cfg.clone()
            };
            moe.mark_fast_ready_if_complete(&complete, &zero_topk);
            assert!(!moe.fast_ready(), "topk=0 must not publish fast_ready");
            assert!(!moe.fast_enabled(&cfg));
            moe.mark_fast_ready_if_complete(&complete, &cfg);
            assert!(moe.fast_ready());
            assert!(moe.fast_enabled(&cfg));

            // Sequential legacy -> fast transition on one shared context; the
            // second runner was created before readiness and later takes the
            // fast path after rewind.
            let fast = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                2,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            assert!(!fast.moe.as_ref().unwrap().fast_ready());
            let mut runner_a = fast.create_runner(0).unwrap();
            let mut runner_b = fast.create_runner(1).unwrap();
            let first_tok = prompt_tokens(1)[0];
            let _ = runner_b.forward_token(first_tok, 0).unwrap();
            let perf0 = fast.moe_perf_stats().unwrap();
            assert!(!fast.moe.as_ref().unwrap().fast_ready());
            assert_eq!(perf0.fast_calls, 0, "{perf0:?}");
            assert!(perf0.router_syncs > 0 && perf0.ffn_submits > 0, "{perf0:?}");
            let warm = prompt_tokens(40);
            runner_a.prefill_tokens(&warm, 0, false).unwrap();
            assert!(fast.moe.as_ref().unwrap().fast_ready());

            let legacy = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let prompt8 = prompt_tokens(8);
            let decode3 = decode_tokens(3);
            let (pre_ref, dec_ref) = run_shared_solo(&legacy, &prompt8, &decode3);
            runner_b.rewind(0);
            let before = fast.moe_perf_stats().unwrap();
            let pre_b = runner_b
                .prefill_tokens(&prompt8, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let after_pre = fast.moe_perf_stats().unwrap();
            assert_eq!(
                after_pre.fast_calls,
                before.fast_calls + 1,
                "transition prefill fast_calls: {after_pre:?}"
            );
            assert_eq!(
                after_pre.fast_layers,
                before.fast_layers + cfg.n_layer as u64,
                "transition prefill fast_layers: {after_pre:?}"
            );
            assert_eq!(after_pre.fast_submits, before.fast_submits + 1);
            let d = max_abs_diff(&pre_b, &pre_ref);
            assert!(d <= 1e-4, "transition prefill diff {d}");
            for (i, &tok) in decode3.iter().enumerate() {
                let before_tok = fast.moe_perf_stats().unwrap();
                let out = runner_b
                    .forward_token(tok, prompt8.len() + i)
                    .unwrap()
                    .to_vec();
                let after_tok = fast.moe_perf_stats().unwrap();
                assert_eq!(after_tok.fast_calls, before_tok.fast_calls + 1);
                assert_eq!(
                    after_tok.fast_layers,
                    before_tok.fast_layers + cfg.n_layer as u64
                );
                assert_eq!(after_tok.fast_submits, before_tok.fast_submits + 1);
                let d = max_abs_diff(&out, &dec_ref[i]);
                assert!(d <= 1e-4, "transition decode {i} diff {d}");
                assert_eq!(greedy_argmax(&out), greedy_argmax(&dec_ref[i]));
            }
            // Rewind + replay (prompt-cache reuse at runner level): fast output
            // is deterministic and bit-identical for the same prefix.
            runner_b.rewind(0);
            let before_re = fast.moe_perf_stats().unwrap();
            let pre_re = runner_b
                .prefill_tokens(&prompt8, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let after_re = fast.moe_perf_stats().unwrap();
            assert_eq!(after_re.fast_calls, before_re.fast_calls + 1);
            assert_eq!(
                after_re.fast_layers,
                before_re.fast_layers + cfg.n_layer as u64
            );
            assert_eq!(after_re.fast_submits, before_re.fast_submits + 1);
            assert_bits_eq(&pre_re, &pre_b, "rewind fast prefill");
            let st = fast.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert_eq!(st.evictions, 0, "{st:?}");
        }

        #[test]
        fn moe_gpu_fast_forward_from_hidden_and_poison() {
            if skip("moe_gpu_fast_forward_from_hidden_and_poison") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = packed_spec("fast-from-hidden", GpuWeightFormat::F16);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::F16;
            let warm_prompt = prompt_tokens(40);
            let legacy = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Off,
            );
            let fast = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                full_budget(),
                MoeFastPath::Auto,
            );
            let mut warm = fast.create_runner(0).unwrap();
            warm.prefill_tokens(&warm_prompt, 0, false).unwrap();
            assert!(fast.moe.as_ref().unwrap().fast_ready());

            // Full-GPU forward_from_hidden: CPU embedding rows (0 prefix
            // layers) fed into the GPU-resident layers.
            let tokens: Vec<u32> = prompt_tokens(6)
                .into_iter()
                .chain(decode_tokens(2))
                .collect();
            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let hidden: Vec<Vec<f32>> = tokens
                .iter()
                .enumerate()
                .map(|(pos, &tok)| cpu.forward_prefix_hidden(tok, pos, 0).unwrap())
                .collect();
            assert_eq!(hidden[0].len(), cfg.n_embd);
            let run_from_hidden = |shared: &Arc<GpuShared>, expect_fast: bool| -> Vec<Vec<f32>> {
                let mut runner = shared.create_runner(0).unwrap();
                let mut outs = Vec::with_capacity(hidden.len());
                for (pos, h) in hidden.iter().enumerate() {
                    let before = expect_fast.then(|| shared.moe_perf_stats().unwrap());
                    let out = runner
                        .forward_from_hidden(h, pos, true)
                        .unwrap()
                        .unwrap()
                        .to_vec();
                    if let Some(b) = before {
                        let after = shared.moe_perf_stats().unwrap();
                        assert_eq!(
                            after.fast_calls,
                            b.fast_calls + 1,
                            "from_hidden pos {pos} fast_calls: {after:?}"
                        );
                        assert_eq!(
                            after.fast_layers,
                            b.fast_layers + cfg.n_layer as u64,
                            "from_hidden pos {pos} fast_layers: {after:?}"
                        );
                        assert_eq!(
                            after.fast_submits,
                            b.fast_submits + 1,
                            "from_hidden pos {pos} fast_submits: {after:?}"
                        );
                    }
                    outs.push(out);
                }
                outs
            };
            let off_outs = run_from_hidden(&legacy, false);
            let fast_outs = run_from_hidden(&fast, true);
            for (pos, (a, b)) in fast_outs.iter().zip(off_outs.iter()).enumerate() {
                let d = max_abs_diff(a, b);
                assert!(d <= 1e-4, "from_hidden pos {pos} diff {d}");
                assert_eq!(greedy_argmax(a), greedy_argmax(b), "from_hidden {pos}");
            }

            // Poison fail-stop at entry for full-GPU forward_from_hidden on a
            // fast-ready context: no position advance, no fast counters.
            let perf_before = fast.moe_perf_stats().unwrap();
            fast.moe
                .as_ref()
                .unwrap()
                .set_test_poisoned("injected from_hidden poison");
            let mut pr = fast.create_runner(0).unwrap();
            let err = pr
                .forward_from_hidden(&hidden[0], 0, true)
                .unwrap_err()
                .to_string();
            assert!(err.contains("poisoned"), "{err}");
            assert_eq!(pr.position(), 0);
            let perf_after = fast.moe_perf_stats().unwrap();
            assert_eq!(perf_after.fast_calls, perf_before.fast_calls);
            assert_eq!(perf_after.fast_layers, perf_before.fast_layers);
            assert_eq!(perf_after.fast_submits, perf_before.fast_submits);
            let st = fast.moe_cache_stats().unwrap();
            assert_eq!(st.poisoned.as_deref(), Some("injected from_hidden poison"));
        }
        fn warm_hybrid_lowbit(
            shared: &Arc<GpuShared>,
            gguf: &Arc<GgufFile>,
            cfg: &ModelConfig,
            kv: KvCacheType,
        ) {
            for attempt in 0..4u32 {
                let warm_tokens: Vec<u32> = match attempt {
                    0 => prompt_tokens(40),
                    1 => (0..40).map(|i| (i * 11 + 5) % 60).collect(),
                    2 => (0..40).map(|i| (i * 13 + 7) % 60).collect(),
                    _ => (0..40).map(|i| (i * 17 + 1) % 60).collect(),
                };
                let mut cpu = Runner::new(Arc::clone(gguf), cfg.clone(), 64, kv).unwrap();
                let mut gpu = shared.create_runner(0).unwrap();
                let prefix_layers = gpu.first_layer();
                for (pos, &tok) in warm_tokens.iter().enumerate() {
                    let hidden = cpu.forward_prefix_hidden(tok, pos, prefix_layers).unwrap();
                    gpu.forward_from_hidden(&hidden, pos, false).unwrap();
                }
                if shared.moe.as_ref().unwrap().fast_ready() {
                    return;
                }
            }
            panic!(
                "hybrid low-bit cache did not complete: {:?}",
                shared.moe_cache_stats().unwrap()
            );
        }

        #[test]
        fn moe_gpu_fast_lowbit_hybrid_snapshot_and_poison() {
            if skip("moe_gpu_fast_lowbit_hybrid_snapshot_and_poison") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let fmt = GpuWeightFormat::F16;
            let kv = KvCacheType::F16;
            let tokens: Vec<u32> = prompt_tokens(6)
                .into_iter()
                .chain(decode_tokens(3))
                .collect();
            for (tag, ty) in [
                ("q2k", GgmlType::Q2_K),
                ("q3k", GgmlType::Q3_K),
                ("mxfp4", GgmlType::MXFP4),
                ("iq2_xxs", GgmlType::IQ2_XXS),
                ("iq2_xs", GgmlType::IQ2_XS),
                ("iq4_xs", GgmlType::IQ4_XS),
                ("iq2_s", GgmlType::IQ2_S),
                ("iq1_s", GgmlType::IQ1_S),
                ("iq1_m", GgmlType::IQ1_M),
                ("q4_1", GgmlType::Q4_1),
                ("q5_1", GgmlType::Q5_1),
                ("q8_1", GgmlType::Q8_1),
                ("q8_k", GgmlType::Q8_K),
                ("q2_0", GgmlType::Q2_0),
                ("q1_0", GgmlType::Q1_0),
                ("iq4_nl", GgmlType::IQ4_NL),
                ("iq3_xxs", GgmlType::IQ3_XXS),
                ("iq3_s", GgmlType::IQ3_S),
                ("tq1_0", GgmlType::TQ1_0),
                ("tq2_0", GgmlType::TQ2_0),
                ("nvfp4", GgmlType::NVFP4),
                ("ptq1_0", GgmlType::PTQ1_0),
            ] {
                let spec = TinyMoeSpec::raw_moe("qwen3moe", ty, ty, ty);
                let (gguf, cfg) =
                    write_tiny_moe_model_in_memory(&format!("fast-lowbit-{tag}"), &spec);
                let gguf = Arc::new(gguf);
                let storage =
                    resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, fmt).unwrap();
                let off = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    1,
                    full_budget(),
                    MoeFastPath::Off,
                );
                let auto = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    1,
                    full_budget(),
                    MoeFastPath::Auto,
                );
                assert!(auto.moe.as_ref().unwrap().plan.layer_aligned, "{tag}");
                warm_hybrid_lowbit(&auto, &gguf, &cfg, kv);
                let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
                let hidden: Vec<Vec<f32>> = tokens
                    .iter()
                    .enumerate()
                    .map(|(pos, &tok)| cpu.forward_prefix_hidden(tok, pos, 1).unwrap())
                    .collect();
                let run = |shared: &Arc<GpuShared>, check_fast: bool| -> Vec<Vec<f32>> {
                    let mut runner = shared.create_runner(0).unwrap();
                    let mut outs = Vec::new();
                    for (pos, h) in hidden.iter().enumerate() {
                        let before = check_fast.then(|| shared.moe_perf_stats().unwrap());
                        let out = runner
                            .forward_from_hidden(h, pos, true)
                            .unwrap()
                            .unwrap()
                            .to_vec();
                        if let Some(b) = before {
                            let a = shared.moe_perf_stats().unwrap();
                            assert_eq!(
                                a.fast_calls,
                                b.fast_calls + 1,
                                "{tag} hybrid pos {pos} fast_calls: {a:?}"
                            );
                            assert_eq!(
                                a.fast_layers,
                                b.fast_layers + 1,
                                "{tag} hybrid pos {pos} fast_layers: {a:?}"
                            );
                            assert_eq!(
                                a.fast_submits,
                                b.fast_submits + 1,
                                "{tag} hybrid pos {pos} fast_submits: {a:?}"
                            );
                        }
                        outs.push(out);
                    }
                    outs
                };
                let off_outs = run(&off, false);
                let auto_outs = run(&auto, true);
                assert_eq!(off.moe_perf_stats().unwrap().fast_calls, 0, "{tag}");
                for (pos, (a, b)) in auto_outs.iter().zip(off_outs.iter()).enumerate() {
                    let d = max_abs_diff(a, b);
                    assert!(d <= 1e-4, "{tag} hybrid pos {pos} diff {d}");
                    assert_eq!(greedy_argmax(a), greedy_argmax(b), "{tag} hybrid {pos}");
                }
                let st = auto.moe_cache_stats().unwrap();
                assert!(st.poisoned.is_none(), "{tag}: {st:?}");
                assert_eq!(st.evictions, 0, "{tag}: {st:?}");
            }

            // Representative int8-KV hybrid fast snapshot restore + poison.
            for (tag, ty) in [
                ("iq2_xxs", GgmlType::IQ2_XXS),
                ("iq1_m", GgmlType::IQ1_M),
                ("nvfp4", GgmlType::NVFP4),
            ] {
                let kv8 = KvCacheType::Int8;
                let spec = TinyMoeSpec::raw_moe("qwen3moe", ty, ty, ty);
                let (gguf, cfg) =
                    write_tiny_moe_model_in_memory(&format!("fast-lowbit-{tag}"), &spec);
                let gguf = Arc::new(gguf);
                let storage =
                    resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Raw, fmt).unwrap();
                let auto = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv8,
                    1,
                    1,
                    full_budget(),
                    MoeFastPath::Auto,
                );
                assert!(auto.moe.as_ref().unwrap().plan.layer_aligned, "{tag}");
                warm_hybrid_lowbit(&auto, &gguf, &cfg, kv8);
                let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv8).unwrap();
                let hidden: Vec<Vec<f32>> = tokens
                    .iter()
                    .enumerate()
                    .map(|(pos, &tok)| cpu.forward_prefix_hidden(tok, pos, 1).unwrap())
                    .collect();
                let mut r0 = auto.create_runner(0).unwrap();
                for pos in 0..6usize {
                    r0.forward_from_hidden(&hidden[pos], pos, false).unwrap();
                }
                let snap = r0.snapshot_kv_prefix(6).unwrap();
                assert!(!snap.is_empty());
                let mut r1 = auto.create_runner(0).unwrap();
                r1.restore_kv_prefix(6, &snap).unwrap();
                assert_eq!(r1.position(), 6);
                let before0 = auto.moe_perf_stats().unwrap();
                let out0 = r0
                    .forward_from_hidden(&hidden[6], 6, true)
                    .unwrap()
                    .unwrap()
                    .to_vec();
                let after0 = auto.moe_perf_stats().unwrap();
                assert_eq!(after0.fast_calls, before0.fast_calls + 1);
                assert_eq!(after0.fast_layers, before0.fast_layers + 1);
                assert_eq!(after0.fast_submits, before0.fast_submits + 1);
                let before1 = auto.moe_perf_stats().unwrap();
                let out1 = r1
                    .forward_from_hidden(&hidden[6], 6, true)
                    .unwrap()
                    .unwrap()
                    .to_vec();
                let after1 = auto.moe_perf_stats().unwrap();
                assert_eq!(after1.fast_calls, before1.fast_calls + 1);
                assert_bits_eq(&out1, &out0, &format!("{tag} int8 hybrid fast snapshot"));
                assert_eq!(r0.position(), 7);
                let perf_before = auto.moe_perf_stats().unwrap();
                auto.moe
                    .as_ref()
                    .unwrap()
                    .set_test_poisoned("injected lowbit hybrid poison");
                let err = r0
                    .forward_from_hidden(&hidden[7], 7, true)
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("poisoned"), "{tag}: {err}");
                assert_eq!(r0.position(), 7);
                let perf_after = auto.moe_perf_stats().unwrap();
                assert_eq!(perf_after.fast_calls, perf_before.fast_calls);
                assert_eq!(perf_after.fast_layers, perf_before.fast_layers);
                assert_eq!(perf_after.fast_submits, perf_before.fast_submits);
                let st = auto.moe_cache_stats().unwrap();
                assert_eq!(
                    st.poisoned.as_deref(),
                    Some("injected lowbit hybrid poison")
                );
            }
        }
    }

    #[cfg(test)]
    mod tests_pinned {
        use super::*;
        use crate::config::{KvCacheType, MoeFastPath};
        use crate::forward::Runner;
        use crate::moe_cache::{
            ExpertSlotLayout, ExpertStorageMode, MoeLayerBlock, MoeSlot, RawExpertKind,
            RawQuantType,
        };
        use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
        use loki_gguf::GgmlType;

        #[allow(clippy::too_many_arguments)]
        fn build_shared(
            gguf: &Arc<GgufFile>,
            cfg: &ModelConfig,
            cfg_fmt: GpuWeightFormat,
            storage: ExpertStorageMode,
            kv_type: KvCacheType,
            slots: usize,
            gpu_layers: usize,
            cache_bytes: u64,
            fast_path: MoeFastPath,
        ) -> Arc<GpuShared> {
            Arc::new(
                GpuShared::new(
                    gguf,
                    cfg.clone(),
                    64,
                    cfg_fmt,
                    gpu_layers,
                    kv_type,
                    slots,
                    None,
                    0x6162_6364_6566_6768,
                    cache_bytes,
                    Some(storage),
                    fast_path,
                )
                .unwrap(),
            )
        }

        fn small_layers_spec(tag: &str, n_layer: usize) -> (Arc<GgufFile>, ModelConfig) {
            let mut spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
            spec.n_layer = n_layer;
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            (Arc::new(gguf), cfg)
        }

        fn raw_partial_spec(
            tag: &str,
            gate: GgmlType,
            down: GgmlType,
        ) -> (Arc<GgufFile>, ModelConfig) {
            let spec = TinyMoeSpec::raw_moe("qwen3moe", gate, gate, down);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            (Arc::new(gguf), cfg)
        }

        fn assert_off_equal_split(plan: &MoeCachePlan, wanted: u32) {
            assert_eq!(plan.pinned_layers, 0);
            assert_eq!(plan.pinned_slots, 0);
            assert!(plan.layer_blocks.is_empty());
            assert!(!plan.layer_aligned);
            assert_eq!(plan.total_slots, wanted);
            assert_eq!(plan.shard_slots.len() as u32, plan.shards);
            let base = wanted / plan.shards;
            let rem = wanted % plan.shards;
            for (s, &n) in plan.shard_slots.iter().enumerate() {
                assert_eq!(n, base + u32::from((s as u32) < rem), "shard {s}");
            }
        }

        fn assert_pinned_keys_resident(shared: &Arc<GpuShared>, cfg: &ModelConfig) {
            let moe = shared.moe.as_ref().unwrap();
            let plan = &moe.plan;
            let state = lock_moe_state(&moe.state);
            for layer in 0..plan.pinned_layers {
                for expert in 0..cfg.n_expert as u32 {
                    let key = layer * cfg.n_expert as u32 + expert;
                    let expected = plan.pinned_global_slot(layer, expert);
                    assert!(
                        state.experts.is_resident(key),
                        "pinned key {key} (layer {layer} expert {expert}) evicted"
                    );
                    assert_eq!(
                        state.experts.slot_of_key(key),
                        Some(expected),
                        "pinned key {key} moved from its dedicated block slot"
                    );
                }
            }
        }

        fn run_solo_shared(
            shared: &Arc<GpuShared>,
            prompt: &[u32],
            decode: &[u32],
        ) -> (Vec<f32>, Vec<Vec<f32>>) {
            let mut runner = shared.create_runner(0).unwrap();
            let pre = runner
                .prefill_tokens(prompt, 0, true)
                .unwrap()
                .expect("prefill logits");
            let mut dec = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                dec.push(
                    runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec(),
                );
            }
            (pre, dec)
        }

        fn run_pinned_solo_case(
            tag: &str,
            gguf: &Arc<GgufFile>,
            cfg: &ModelConfig,
            storage: ExpertStorageMode,
            kv: KvCacheType,
        ) {
            let fmt = GpuWeightFormat::F16;
            let slot = ExpertSlotLayout::from_storage(cfg, storage)
                .unwrap()
                .slot_bytes;
            let l = cfg.n_layer as u64;
            let n_expert = cfg.n_expert as u64;
            let p = l - 1; // P=2 for L=3, P=1 for L=2
            let d = 2u64;
            let keys = l * n_expert;
            let wanted = p * n_expert + d;
            assert!(wanted < keys, "{tag}: wanted {wanted} keys {keys}");
            let budget = wanted * slot;
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);

            let legacy = build_shared(
                gguf,
                cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Off,
            );
            let off_moe = legacy.moe.as_ref().unwrap();
            assert!(!off_moe.plan.is_partial_pinned());
            assert_off_equal_split(&off_moe.plan, wanted as u32);
            assert!(!off_moe.pinned_ready());
            assert_eq!(off_moe.fast_prefix_layers(cfg), 0);
            let off_start = legacy.moe_cache_stats().unwrap();
            assert_eq!(off_start.pinned_layers, Some(0));
            assert_eq!(off_start.pinned_slots, Some(0));
            assert_eq!(off_start.resident, 0);
            assert_eq!(off_start.misses, 0);
            assert_eq!(off_start.uploads, 0);
            assert_eq!(off_start.waves, 0);

            let auto = build_shared(
                gguf,
                cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            {
                let moe = auto.moe.as_ref().unwrap();
                assert!(moe.plan.is_partial_pinned(), "{tag}");
                assert!(!moe.plan.layer_aligned, "{tag}");
                assert_eq!(moe.plan.pinned_layers as u64, p, "{tag}");
                assert_eq!(moe.plan.pinned_slots as u64, p * n_expert, "{tag}");
                assert_eq!(moe.plan.total_slots as u64, wanted, "{tag}");
                assert_eq!(moe.plan.dynamic_slots() as u64, d, "{tag}");
                assert_eq!(moe.plan.layer_blocks.len() as u64, p, "{tag}");
                assert!(moe.pinned_ready(), "{tag}");
                assert!(!moe.fast_ready(), "{tag}");
                assert_eq!(moe.fast_prefix_layers(cfg), p as usize, "{tag}");
                assert!(!moe.fast_enabled(cfg), "{tag}");
            }
            let st = auto.moe_cache_stats().unwrap();
            assert_eq!(st.pinned_layers, Some(p as u32), "{tag}");
            assert_eq!(st.pinned_slots, Some((p * n_expert) as u32), "{tag}");
            assert_eq!(st.slots as u64, wanted, "{tag}");
            assert_eq!(st.keys as u64, keys, "{tag}");
            assert_eq!(st.resident as u64, p * n_expert, "{tag}");
            assert_eq!(st.misses as u64, p * n_expert, "{tag}");
            assert_eq!(st.uploads as u64, p * n_expert, "{tag}");
            assert_eq!(st.uploaded_bytes, p * n_expert * slot, "{tag}");
            assert_eq!(st.waves, 0, "{tag}");
            assert_eq!(st.evictions, 0, "{tag}");
            assert!(st.poisoned.is_none(), "{tag}: {st:?}");
            assert_pinned_keys_resident(&auto, cfg);
            let start_perf = auto.moe_perf_stats().unwrap();
            assert_eq!(
                start_perf.preload_slots,
                p * n_expert,
                "{tag}: preload slots: {start_perf:?}"
            );
            assert_eq!(
                start_perf.preload_bytes,
                p * n_expert * slot,
                "{tag}: preload bytes: {start_perf:?}"
            );
            assert!(
                start_perf.preload_ns > 0,
                "{tag}: preload time missing: {start_perf:?}"
            );
            assert_eq!(start_perf.fast_calls, 0, "{tag}: {start_perf:?}");
            assert_eq!(start_perf.fast_layers, 0, "{tag}: {start_perf:?}");
            assert_eq!(start_perf.fast_submits, 0, "{tag}: {start_perf:?}");

            let mut off_runner = legacy.create_runner(0).unwrap();
            let pre_off = off_runner
                .prefill_tokens(&prompt, 0, true)
                .unwrap()
                .unwrap();
            let mut dec_off = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                dec_off.push(
                    off_runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec(),
                );
            }
            let off_perf = legacy.moe_perf_stats().unwrap();
            assert_eq!(off_perf.fast_calls, 0, "{tag}");
            assert_eq!(off_perf.fast_layers, 0, "{tag}");
            assert_eq!(off_perf.fast_submits, 0, "{tag}");
            assert_eq!(off_perf.preload_slots, 0, "{tag}: {off_perf:?}");
            assert_eq!(off_perf.preload_bytes, 0, "{tag}: {off_perf:?}");
            assert_eq!(off_perf.preload_ns, 0, "{tag}: {off_perf:?}");

            let mut runner = auto.create_runner(0).unwrap();
            let pre_before = auto.moe_perf_stats().unwrap();
            let pre_auto = runner.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            let pre_after = auto.moe_perf_stats().unwrap();
            let legacy_layers = l - p;
            // 40-token prefill = 32 + 8 chunks: two mixed batch calls.
            assert_eq!(
                pre_after.fast_calls,
                pre_before.fast_calls + 2,
                "{tag}: {pre_after:?}"
            );
            assert_eq!(
                pre_after.fast_layers,
                pre_before.fast_layers + 2 * p,
                "{tag}: {pre_after:?}"
            );
            assert_eq!(
                pre_after.fast_submits,
                pre_before.fast_submits + 2,
                "{tag}: {pre_after:?}"
            );
            assert_eq!(
                pre_after.router_syncs,
                pre_before.router_syncs + 2 * legacy_layers,
                "{tag}: {pre_after:?}"
            );
            assert_eq!(
                pre_after.ffn_submits,
                pre_before.ffn_submits + 2 * legacy_layers,
                "{tag}: {pre_after:?}"
            );
            assert!(
                pre_after.wave_submits >= pre_before.wave_submits + 2 * legacy_layers,
                "{tag}: {pre_after:?}"
            );
            let pre_diff = max_abs_diff(&pre_auto, &pre_off);
            assert!(pre_diff <= 2e-3, "{tag}: prefill diff {pre_diff:e}");
            assert_eq!(greedy_argmax(&pre_auto), greedy_argmax(&pre_off), "{tag}");
            let mut max_dec_diff = 0f32;
            for (i, &tok) in decode.iter().enumerate() {
                let before = auto.moe_perf_stats().unwrap();
                let out = runner
                    .forward_token(tok, prompt.len() + i)
                    .unwrap()
                    .to_vec();
                let after = auto.moe_perf_stats().unwrap();
                assert_eq!(
                    after.fast_calls,
                    before.fast_calls + 1,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(
                    after.fast_layers,
                    before.fast_layers + p,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(
                    after.fast_submits,
                    before.fast_submits + 1,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(
                    after.router_syncs,
                    before.router_syncs + legacy_layers,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(
                    after.ffn_submits,
                    before.ffn_submits + legacy_layers,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(
                    after.wave_submits,
                    before.wave_submits + legacy_layers,
                    "{tag} decode {i}: {after:?}"
                );
                assert_eq!(after.fast_layers, p * after.fast_calls, "{tag} decode {i}");
                assert_eq!(after.fast_submits, after.fast_calls, "{tag} decode {i}");
                let d = max_abs_diff(&out, &dec_off[i]);
                max_dec_diff = max_dec_diff.max(d);
                assert!(d <= 2e-3, "{tag}: decode {i} diff {d:e}");
                assert_eq!(
                    greedy_argmax(&out),
                    greedy_argmax(&dec_off[i]),
                    "{tag} decode {i}"
                );
                assert_pinned_keys_resident(&auto, cfg);
            }
            eprintln!(
                "{tag}: pinned P={p} D={d} prefill diff {pre_diff:e} decode max diff {max_dec_diff:e}"
            );
            let st = auto.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{tag}: {st:?}");
            assert!(
                st.evictions > 0,
                "{tag}: expected dynamic evictions: {st:?}"
            );
            assert_eq!(st.uploads, st.misses, "{tag}");
            assert_eq!(st.uploaded_bytes, st.misses * slot, "{tag}");
            assert!(st.hits > 0, "{tag}");
            assert_pinned_keys_resident(&auto, cfg);
            let end_perf = auto.moe_perf_stats().unwrap();
            assert_eq!(end_perf.preload_slots, start_perf.preload_slots);
            assert_eq!(end_perf.preload_bytes, start_perf.preload_bytes);
            assert_eq!(end_perf.preload_ns, start_perf.preload_ns);
            let moe = auto.moe.as_ref().unwrap();
            assert!(moe.pinned_ready(), "{tag}");
            assert!(!moe.fast_ready(), "{tag}");
            assert_eq!(moe.fast_prefix_layers(cfg), p as usize, "{tag}");
            assert!(!moe.fast_enabled(cfg), "{tag}");
            let off_st = legacy.moe_cache_stats().unwrap();
            assert!(off_st.poisoned.is_none(), "{tag}");
            assert!(off_st.evictions > 0, "{tag}");
        }

        #[test]
        fn moe_gpu_pinned_partial_solo_matches_legacy_and_counts() {
            if skip("moe_gpu_pinned_partial_solo_matches_legacy_and_counts") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let kv = KvCacheType::F16;
            let (packed_gguf, packed_cfg) = small_layers_spec("pinned-solo-packed", 3);
            run_pinned_solo_case(
                "packed f16 L=3 E=8",
                &packed_gguf,
                &packed_cfg,
                ExpertStorageMode::Packed(GpuWeightFormat::F16),
                kv,
            );
            let (q4k_gguf, q4k_cfg) =
                raw_partial_spec("pinned-solo-q4k-q6k", GgmlType::Q4_K, GgmlType::Q6_K);
            let q4k_storage = ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q4_K,
                down_ty: RawQuantType::Q6_K,
            });
            run_pinned_solo_case("raw Q4_K/Q6_K mixed", &q4k_gguf, &q4k_cfg, q4k_storage, kv);
            let (q8_gguf, q8_cfg) =
                raw_partial_spec("pinned-solo-q8_0", GgmlType::Q8_0, GgmlType::Q8_0);
            let q8_storage = ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q8_0,
                down_ty: RawQuantType::Q8_0,
            });
            run_pinned_solo_case("raw Q8_0", &q8_gguf, &q8_cfg, q8_storage, kv);
            let (low_gguf, low_cfg) =
                raw_partial_spec("pinned-solo-iq2s-q6k", GgmlType::IQ2_S, GgmlType::Q6_K);
            let low_storage = ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::IQ2_S,
                down_ty: RawQuantType::Q6_K,
            });
            run_pinned_solo_case(
                "raw low-bit IQ2_S/Q6_K",
                &low_gguf,
                &low_cfg,
                low_storage,
                kv,
            );
        }

        #[test]
        fn moe_gpu_pinned_partial_chunked_prefill_verify_and_kv_types_match_legacy() {
            if skip("moe_gpu_pinned_partial_chunked_prefill_verify_and_kv_types_match_legacy") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = small_layers_spec("pinned-chunked", 2);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let n_expert = cfg.n_expert as u64;
            let wanted = n_expert + 1; // P=1, D=1
            let budget = wanted * slot;
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let prefix = prompt_tokens(6);
            let drafts = decode_tokens(8);
            for kv in [KvCacheType::F16, KvCacheType::Int8] {
                let legacy = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    budget,
                    MoeFastPath::Off,
                );
                let auto = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    budget,
                    MoeFastPath::Auto,
                );
                {
                    let moe = auto.moe.as_ref().unwrap();
                    assert!(moe.plan.is_partial_pinned(), "{kv:?}");
                    assert_eq!(moe.plan.pinned_layers, 1);
                    assert_eq!(moe.plan.pinned_slots, n_expert as u32);
                    assert_eq!(moe.plan.dynamic_slots(), 1);
                    assert_eq!(moe.plan.total_slots as u64, wanted);
                    assert!(moe.pinned_ready());
                    assert_eq!(moe.fast_prefix_layers(&cfg), 1);
                    assert_eq!(moe.legacy_wave_cap(), 1, "D=1 dynamic wave cap");
                }
                let st = auto.moe_cache_stats().unwrap();
                assert_eq!(st.resident, n_expert as u32);
                assert_eq!(st.misses, n_expert);
                assert_eq!(st.uploads, n_expert);
                assert_eq!(st.uploaded_bytes, n_expert * slot);
                assert_eq!(st.waves, 0);
                let start_perf = auto.moe_perf_stats().unwrap();
                assert_eq!(start_perf.preload_slots, n_expert, "{kv:?}");
                assert_eq!(start_perf.preload_bytes, n_expert * slot, "{kv:?}");
                assert!(start_perf.preload_ns > 0, "{kv:?}: {start_perf:?}");

                let mut ref_runner = legacy.create_runner(0).unwrap();
                let mut runner = auto.create_runner(0).unwrap();
                let pre_ref = ref_runner
                    .prefill_tokens(&prompt, 0, true)
                    .unwrap()
                    .unwrap();
                let before_pre = auto.moe_perf_stats().unwrap();
                let pre = runner.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
                let after_pre = auto.moe_perf_stats().unwrap();
                assert_eq!(
                    after_pre.fast_calls,
                    before_pre.fast_calls + 2,
                    "{kv:?} prefill chunks"
                );
                assert_eq!(
                    after_pre.fast_layers,
                    before_pre.fast_layers + 2,
                    "{kv:?} prefill chunks"
                );
                assert_eq!(
                    after_pre.fast_submits,
                    before_pre.fast_submits + 2,
                    "{kv:?} prefill chunks"
                );
                assert_eq!(
                    after_pre.router_syncs,
                    before_pre.router_syncs + 2,
                    "{kv:?} prefill chunks"
                );
                assert_eq!(
                    after_pre.ffn_submits,
                    before_pre.ffn_submits + 2,
                    "{kv:?} prefill chunks"
                );
                // D=1 wave cap: 40 tokens = two chunks (32+8); each token
                // selects topk=2 distinct experts, so each chunk's legacy
                // layer needs between 2 and n_expert=8 single-group waves.
                let pre_wave_delta = after_pre.wave_submits - before_pre.wave_submits;
                assert!(
                    (4..=2 * cfg.n_expert as u64).contains(&pre_wave_delta),
                    "{kv:?} prefill wave_submits {pre_wave_delta}: {after_pre:?}"
                );
                let pd = max_abs_diff(&pre, &pre_ref);
                assert!(pd <= 2e-3, "{kv:?} chunked prefill diff {pd:e}");
                assert_eq!(greedy_argmax(&pre), greedy_argmax(&pre_ref), "{kv:?}");
                for (i, &tok) in decode.iter().enumerate() {
                    let ref_out = ref_runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec();
                    let before = auto.moe_perf_stats().unwrap();
                    let out = runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec();
                    let after = auto.moe_perf_stats().unwrap();
                    assert_eq!(
                        after.fast_calls,
                        before.fast_calls + 1,
                        "{kv:?} decode {i}: {after:?}"
                    );
                    assert_eq!(
                        after.fast_layers,
                        before.fast_layers + 1,
                        "{kv:?} decode {i}: {after:?}"
                    );
                    assert_eq!(
                        after.fast_submits,
                        before.fast_submits + 1,
                        "{kv:?} decode {i}: {after:?}"
                    );
                    assert_eq!(
                        after.router_syncs,
                        before.router_syncs + 1,
                        "{kv:?} decode {i}: {after:?}"
                    );
                    assert_eq!(
                        after.ffn_submits,
                        before.ffn_submits + 1,
                        "{kv:?} decode {i}: {after:?}"
                    );
                    // Solo token topk=2 selects 2 distinct experts; D=1 caps
                    // each legacy wave to one group, so exactly 2 waves.
                    let wave_delta = after.wave_submits - before.wave_submits;
                    assert_eq!(
                        wave_delta, 2,
                        "{kv:?} decode {i} wave_submits {wave_delta}: {after:?}"
                    );
                    let dd = max_abs_diff(&out, &ref_out);
                    assert!(dd <= 2e-3, "{kv:?} decode {i} diff {dd:e}");
                    assert_eq!(greedy_argmax(&out), greedy_argmax(&ref_out), "{kv:?}");
                }
                // Verify rows 1..=8: each fresh runner's prefix prefill and
                // verify call is exactly one mixed batch call.
                for b in 1..=8usize {
                    let mut ref_v = legacy.create_runner(0).unwrap();
                    let ref_pre = ref_v.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
                    let mut ver = auto.create_runner(0).unwrap();
                    let before_prefix = auto.moe_perf_stats().unwrap();
                    let ver_pre = ver.prefill_tokens(&prefix, 0, true).unwrap().unwrap();
                    let after_prefix = auto.moe_perf_stats().unwrap();
                    assert_eq!(
                        after_prefix.fast_calls,
                        before_prefix.fast_calls + 1,
                        "{kv:?} verify prefix {b}"
                    );
                    assert_eq!(
                        after_prefix.fast_layers,
                        before_prefix.fast_layers + 1,
                        "{kv:?} verify prefix {b}"
                    );
                    assert_eq!(
                        after_prefix.fast_submits,
                        before_prefix.fast_submits + 1,
                        "{kv:?} verify prefix {b}"
                    );
                    assert_eq!(
                        after_prefix.router_syncs,
                        before_prefix.router_syncs + 1,
                        "{kv:?} verify prefix {b}"
                    );
                    assert_eq!(
                        after_prefix.ffn_submits,
                        before_prefix.ffn_submits + 1,
                        "{kv:?} verify prefix {b}"
                    );
                    let prefix_waves = after_prefix.wave_submits - before_prefix.wave_submits;
                    assert!(
                        (2..=cfg.n_expert as u64).contains(&prefix_waves),
                        "{kv:?} verify prefix {b} wave_submits {prefix_waves}: {after_prefix:?}"
                    );
                    let vpd = max_abs_diff(&ver_pre, &ref_pre);
                    assert!(vpd <= 2e-3, "{kv:?} verify prefix {b} diff {vpd:e}");
                    assert_eq!(greedy_argmax(&ver_pre), greedy_argmax(&ref_pre));
                    let ref_rows = ref_v.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                    let before_verify = auto.moe_perf_stats().unwrap();
                    let rows = ver.verify_tokens(&drafts[..b], prefix.len()).unwrap();
                    let after_verify = auto.moe_perf_stats().unwrap();
                    assert_eq!(
                        after_verify.fast_calls,
                        before_verify.fast_calls + 1,
                        "{kv:?} verify rows {b}"
                    );
                    assert_eq!(
                        after_verify.fast_layers,
                        before_verify.fast_layers + 1,
                        "{kv:?} verify rows {b}"
                    );
                    assert_eq!(
                        after_verify.fast_submits,
                        before_verify.fast_submits + 1,
                        "{kv:?} verify rows {b}"
                    );
                    assert_eq!(
                        after_verify.router_syncs,
                        before_verify.router_syncs + 1,
                        "{kv:?} verify rows {b}"
                    );
                    assert_eq!(
                        after_verify.ffn_submits,
                        before_verify.ffn_submits + 1,
                        "{kv:?} verify rows {b}"
                    );
                    let verify_waves = after_verify.wave_submits - before_verify.wave_submits;
                    assert!(
                        (2..=cfg.n_expert as u64).contains(&verify_waves),
                        "{kv:?} verify rows {b} wave_submits {verify_waves}: {after_verify:?}"
                    );
                    if b == 1 {
                        // One row topk=2 => two distinct groups => 2 waves at D=1.
                        assert_eq!(verify_waves, 2, "{kv:?} verify rows 1");
                    }
                    assert_eq!(rows.len(), b * cfg.n_vocab);
                    let rd = max_abs_diff(&rows, &ref_rows);
                    assert!(rd <= 2e-3, "{kv:?} verify rows {b} diff {rd:e}");
                    for row in 0..b {
                        let a = &rows[row * cfg.n_vocab..(row + 1) * cfg.n_vocab];
                        let r = &ref_rows[row * cfg.n_vocab..(row + 1) * cfg.n_vocab];
                        assert_eq!(
                            greedy_argmax(a),
                            greedy_argmax(r),
                            "{kv:?} verify rows {b} row {row}"
                        );
                    }
                }
                let perf = auto.moe_perf_stats().unwrap();
                assert_eq!(perf.fast_layers, perf.fast_calls, "{kv:?}: {perf:?}");
                assert_eq!(perf.fast_submits, perf.fast_calls, "{kv:?}: {perf:?}");
                let st = auto.moe_cache_stats().unwrap();
                assert!(st.poisoned.is_none(), "{kv:?}: {st:?}");
                assert!(st.evictions > 0, "{kv:?}: {st:?}");
                assert_eq!(st.uploads, st.misses, "{kv:?}");
                assert_eq!(st.uploaded_bytes, st.misses * slot, "{kv:?}");
                let moe = auto.moe.as_ref().unwrap();
                assert!(moe.pinned_ready(), "{kv:?}");
                assert!(!moe.fast_ready(), "{kv:?}");
                assert_eq!(moe.fast_prefix_layers(&cfg), 1, "{kv:?}");
                assert!(!moe.fast_enabled(&cfg), "{kv:?}");
                assert_eq!(moe.legacy_wave_cap(), 1, "{kv:?}");
                let end_perf = auto.moe_perf_stats().unwrap();
                assert_eq!(end_perf.preload_slots, start_perf.preload_slots);
                assert_eq!(end_perf.preload_bytes, start_perf.preload_bytes);
                assert_eq!(end_perf.preload_ns, start_perf.preload_ns);
                assert_pinned_keys_resident(&auto, &cfg);
            }
        }

        #[test]
        fn moe_gpu_pinned_partial_hybrid_suffix_and_multishard_bit_exact() {
            if skip("moe_gpu_pinned_partial_hybrid_suffix_and_multishard_bit_exact") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let fmt = GpuWeightFormat::F16;
            let kv = KvCacheType::F16;

            // Hybrid suffix: 3-layer model, last 2 layers on GPU
            // (first_layer=1), P=1 pinned GPU layer, D=1.
            let (gguf, cfg) = small_layers_spec("pinned-hybrid", 3);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let n_expert = cfg.n_expert as u64;
            let budget = (n_expert + 1) * slot;
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let gpu_layers = 2usize;
            let legacy = build_shared(
                &gguf,
                &cfg,
                fmt,
                ExpertStorageMode::Packed(fmt),
                kv,
                1,
                gpu_layers,
                budget,
                MoeFastPath::Off,
            );
            let auto = build_shared(
                &gguf,
                &cfg,
                fmt,
                ExpertStorageMode::Packed(fmt),
                kv,
                1,
                gpu_layers,
                budget,
                MoeFastPath::Auto,
            );
            {
                let moe = auto.moe.as_ref().unwrap();
                assert!(moe.plan.is_partial_pinned());
                assert_eq!(moe.plan.pinned_layers, 1);
                assert_eq!(moe.plan.pinned_slots, n_expert as u32);
                assert_eq!(moe.plan.dynamic_slots(), 1);
                assert_eq!(moe.first_layer, 1);
                assert!(moe.pinned_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 1);
                let st = auto.moe_cache_stats().unwrap();
                assert_eq!(st.pinned_layers, Some(1));
                assert_eq!(st.pinned_slots, Some(n_expert as u32));
                assert_eq!(st.resident, n_expert as u32);
                assert_eq!(st.misses, n_expert);
                assert_eq!(st.uploads, n_expert);
                assert_eq!(st.waves, 0);
                let start_perf = auto.moe_perf_stats().unwrap();
                assert_eq!(start_perf.preload_slots, n_expert, "{start_perf:?}");
                assert_eq!(start_perf.preload_bytes, n_expert * slot, "{start_perf:?}");
                assert!(start_perf.preload_ns > 0, "{start_perf:?}");
                let off_plan = &legacy.moe.as_ref().unwrap().plan;
                assert_eq!(off_plan.pinned_layers, 0);
                assert_eq!(off_plan.pinned_slots, 0);
                assert!(!off_plan.layer_aligned);
                assert_pinned_keys_resident(&auto, &cfg);
            }
            let mut cpu = Runner::new(Arc::clone(&gguf), cfg.clone(), 64, kv).unwrap();
            let mut hidden = Vec::with_capacity(prompt.len() + decode.len());
            for (pos, &tok) in prompt.iter().chain(decode.iter()).enumerate() {
                hidden.push(cpu.forward_prefix_hidden(tok, pos, 1).unwrap());
            }
            let mut gpu_off = legacy.create_runner(0).unwrap();
            assert_eq!(gpu_off.first_layer(), 1);
            let mut pre_off = Vec::new();
            for (pos, h) in hidden[..prompt.len()].iter().enumerate() {
                let want = pos + 1 == prompt.len();
                let out = gpu_off.forward_from_hidden(h, pos, want).unwrap();
                if want {
                    pre_off = out.unwrap().to_vec();
                }
            }
            let mut dec_off = Vec::new();
            for (i, h) in hidden[prompt.len()..].iter().enumerate() {
                dec_off.push(
                    gpu_off
                        .forward_from_hidden(h, prompt.len() + i, true)
                        .unwrap()
                        .unwrap()
                        .to_vec(),
                );
            }
            let off_perf = legacy.moe_perf_stats().unwrap();
            assert_eq!(off_perf.fast_calls, 0);
            assert_eq!(off_perf.fast_layers, 0);
            assert_eq!(off_perf.fast_submits, 0);

            let mut gpu_auto = auto.create_runner(0).unwrap();
            assert_eq!(gpu_auto.first_layer(), 1);
            let before_pre = auto.moe_perf_stats().unwrap();
            let mut pre_auto = Vec::new();
            for (pos, h) in hidden[..prompt.len()].iter().enumerate() {
                let want = pos + 1 == prompt.len();
                let out = gpu_auto.forward_from_hidden(h, pos, want).unwrap();
                if want {
                    pre_auto = out.unwrap().to_vec();
                }
            }
            let after_pre = auto.moe_perf_stats().unwrap();
            let prompt_calls = prompt.len() as u64;
            assert_eq!(after_pre.fast_calls, before_pre.fast_calls + prompt_calls);
            assert_eq!(after_pre.fast_layers, before_pre.fast_layers + prompt_calls);
            assert_eq!(
                after_pre.fast_submits,
                before_pre.fast_submits + prompt_calls
            );
            assert_eq!(
                after_pre.router_syncs,
                before_pre.router_syncs + prompt_calls
            );
            assert_eq!(after_pre.ffn_submits, before_pre.ffn_submits + prompt_calls);
            let pd = max_abs_diff(&pre_auto, &pre_off);
            assert!(pd <= 2e-3, "hybrid pinned prefill diff {pd:e}");
            assert_eq!(greedy_argmax(&pre_auto), greedy_argmax(&pre_off));
            for (i, h) in hidden[prompt.len()..].iter().enumerate() {
                let before = auto.moe_perf_stats().unwrap();
                let out = gpu_auto
                    .forward_from_hidden(h, prompt.len() + i, true)
                    .unwrap()
                    .unwrap()
                    .to_vec();
                let after = auto.moe_perf_stats().unwrap();
                assert_eq!(after.fast_calls, before.fast_calls + 1);
                assert_eq!(after.fast_layers, before.fast_layers + 1);
                assert_eq!(after.fast_submits, before.fast_submits + 1);
                assert_eq!(after.router_syncs, before.router_syncs + 1);
                assert_eq!(after.ffn_submits, before.ffn_submits + 1);
                assert!(after.wave_submits > before.wave_submits);
                let d = max_abs_diff(&out, &dec_off[i]);
                assert!(d <= 2e-3, "hybrid pinned decode {i} diff {d:e}");
                assert_eq!(greedy_argmax(&out), greedy_argmax(&dec_off[i]));
            }
            let st = auto.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert!(st.evictions > 0, "{st:?}");
            assert_eq!(st.uploads, st.misses);
            assert_pinned_keys_resident(&auto, &cfg);
            assert!(auto.moe.as_ref().unwrap().pinned_ready());
            assert!(!auto.moe.as_ref().unwrap().fast_ready());

            // Forced multi-shard partial plan vs single-shard partial plan
            // with the same P=2, D=2: all logits bit-exact across layouts.
            let (gguf3, cfg3) = small_layers_spec("pinned-shards", 3);
            let slot3 = ExpertSlotLayout::new(&cfg3, fmt).unwrap().slot_bytes;
            let budget3 = (2 * cfg3.n_expert as u64 + 2) * slot3;
            let prompt3 = prompt_tokens(40);
            let decode3 = decode_tokens(4);
            let multi = {
                let _cap = TestMoeShardCapOverride::set(cfg3.n_expert as u64);
                build_shared(
                    &gguf3,
                    &cfg3,
                    fmt,
                    ExpertStorageMode::Packed(fmt),
                    kv,
                    1,
                    3,
                    budget3,
                    MoeFastPath::Auto,
                )
            };
            let single = {
                let _cap = TestMoeShardCapOverride::set(2 * cfg3.n_expert as u64 + 2);
                build_shared(
                    &gguf3,
                    &cfg3,
                    fmt,
                    ExpertStorageMode::Packed(fmt),
                    kv,
                    1,
                    3,
                    budget3,
                    MoeFastPath::Auto,
                )
            };
            {
                let pm = &multi.moe.as_ref().unwrap().plan;
                let ps = &single.moe.as_ref().unwrap().plan;
                assert!(pm.is_partial_pinned() && ps.is_partial_pinned());
                assert_eq!(pm.pinned_layers, 2);
                assert_eq!(ps.pinned_layers, 2);
                assert_eq!(pm.pinned_slots, 16);
                assert_eq!(ps.pinned_slots, 16);
                assert_eq!(pm.dynamic_slots(), 2);
                assert_eq!(ps.dynamic_slots(), 2);
                assert_eq!(pm.total_slots, 18);
                assert_eq!(ps.total_slots, 18);
                assert_eq!(pm.shards, 3);
                assert_eq!(pm.shard_slots, vec![8, 8, 2]);
                assert_eq!(
                    pm.layer_blocks,
                    vec![
                        MoeLayerBlock {
                            shard: 0,
                            local_base: 0
                        },
                        MoeLayerBlock {
                            shard: 1,
                            local_base: 0
                        },
                    ]
                );
                assert_eq!(ps.shards, 1);
                assert_eq!(ps.shard_slots, vec![18]);
                assert_eq!(
                    ps.layer_blocks,
                    vec![
                        MoeLayerBlock {
                            shard: 0,
                            local_base: 0
                        },
                        MoeLayerBlock {
                            shard: 0,
                            local_base: 8
                        },
                    ]
                );
                assert!(multi.moe.as_ref().unwrap().pinned_ready());
                assert!(single.moe.as_ref().unwrap().pinned_ready());
                assert_pinned_keys_resident(&multi, &cfg3);
                assert_pinned_keys_resident(&single, &cfg3);
            }
            let (pre_m, dec_m) = run_solo_shared(&multi, &prompt3, &decode3);
            let (pre_s, dec_s) = run_solo_shared(&single, &prompt3, &decode3);
            assert_bits_eq(
                &pre_m,
                &pre_s,
                "multi-shard vs single-shard partial prefill",
            );
            for i in 0..decode3.len() {
                assert_bits_eq(
                    &dec_m[i],
                    &dec_s[i],
                    &format!("multi-shard vs single-shard partial decode {i}"),
                );
            }
            for shared in [&multi, &single] {
                let perf = shared.moe_perf_stats().unwrap();
                assert!(perf.fast_calls >= 6, "{perf:?}");
                assert_eq!(perf.fast_layers, 2 * perf.fast_calls, "{perf:?}");
                assert_eq!(perf.fast_submits, perf.fast_calls, "{perf:?}");
                let st = shared.moe_cache_stats().unwrap();
                assert!(st.poisoned.is_none(), "{st:?}");
                assert!(st.evictions > 0, "{st:?}");
                assert_eq!(st.uploads, st.misses);
                assert_eq!(perf.preload_slots, 16, "{perf:?}");
                assert_eq!(perf.preload_bytes, 16 * slot3, "{perf:?}");
                assert!(perf.preload_ns > 0, "{perf:?}");
                let moe = shared.moe.as_ref().unwrap();
                assert!(moe.pinned_ready());
                assert!(!moe.fast_ready(), "partial plan must never set fast_ready");
                assert_eq!(moe.fast_prefix_layers(&cfg3), 2);
                assert_pinned_keys_resident(shared, &cfg3);
            }
        }

        #[test]
        fn moe_gpu_pinned_partial_poison_snapshot_and_multislot() {
            if skip("moe_gpu_pinned_partial_poison_snapshot_and_multislot") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = small_layers_spec("pinned-poison-snapshot", 2);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let kv = KvCacheType::Int8;
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let n_expert = cfg.n_expert as u64;
            let wanted = n_expert + 1; // P=1, D=1
            let budget = wanted * slot;
            let prompt_a = prompt_tokens(8);
            let decode_a = decode_tokens(4);
            let prompt_b: Vec<u32> = (0..8).map(|i| ((i * 5 + 1) % 60) as u32).collect();
            let decode_b: Vec<u32> = (0..4).map(|i| ((31 + i * 5) % 61) as u32).collect();

            // Poison fail-stop at entry: position, KV and all counters stay
            // unchanged and stats report the poison.
            let poisoned = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            assert!(poisoned.moe.as_ref().unwrap().pinned_ready());
            poisoned
                .moe
                .as_ref()
                .unwrap()
                .set_test_poisoned("injected pinned poison");
            let mut r_poisoned = poisoned.create_runner(0).unwrap();
            let kv_before = r_poisoned.snapshot_kv_prefix(1).unwrap();
            let perf_before = poisoned.moe_perf_stats().unwrap();
            for err in [
                r_poisoned.forward_token(3, 0).unwrap_err().to_string(),
                r_poisoned
                    .prefill_tokens(&[1, 2], 0, true)
                    .unwrap_err()
                    .to_string(),
                r_poisoned
                    .verify_tokens(&[1, 2], 0)
                    .unwrap_err()
                    .to_string(),
            ] {
                assert!(err.contains("poisoned"), "{err}");
                assert_eq!(r_poisoned.position(), 0);
            }
            assert_eq!(r_poisoned.position(), 0);
            assert_eq!(r_poisoned.snapshot_kv_prefix(1).unwrap(), kv_before);
            let perf_after = poisoned.moe_perf_stats().unwrap();
            assert_eq!(perf_after, perf_before, "poisoned call changed counters");
            let st = poisoned.moe_cache_stats().unwrap();
            assert_eq!(st.poisoned.as_deref(), Some("injected pinned poison"));
            assert_eq!(st.pinned_layers, Some(1));
            assert_eq!(st.pinned_slots, Some(n_expert as u32));

            // Off with the same budget: no pinned layers, equal split, zero
            // fast calls.
            let off = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Off,
            );
            assert_off_equal_split(&off.moe.as_ref().unwrap().plan, wanted as u32);
            let mut off_runner = off.create_runner(0).unwrap();
            let _ = off_runner.prefill_tokens(&prompt_a, 0, false).unwrap();
            let off_perf = off.moe_perf_stats().unwrap();
            assert_eq!(off_perf.fast_calls, 0);
            assert_eq!(off_perf.fast_layers, 0);
            assert_eq!(off_perf.fast_submits, 0);

            // Int8 KV snapshot/restore across shared contexts: restored runner
            // produces bit-exact next-token logits.
            let shared_a = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            let shared_b = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            let prompt6 = prompt_tokens(6);
            let mut r0 = shared_a.create_runner(0).unwrap();
            let pre0 = r0.prefill_tokens(&prompt6, 0, true).unwrap().unwrap();
            assert_eq!(pre0.len(), cfg.n_vocab);
            let snap = r0.snapshot_kv_prefix(prompt6.len()).unwrap();
            assert!(!snap.is_empty());
            let mut r1 = shared_b.create_runner(0).unwrap();
            r1.restore_kv_prefix(prompt6.len(), &snap).unwrap();
            assert_eq!(r1.position(), prompt6.len());
            let next = 37u32;
            let before0 = shared_a.moe_perf_stats().unwrap();
            let out0 = r0.forward_token(next, prompt6.len()).unwrap().to_vec();
            let after0 = shared_a.moe_perf_stats().unwrap();
            assert_eq!(after0.fast_calls, before0.fast_calls + 1);
            assert_eq!(after0.fast_layers, before0.fast_layers + 1);
            assert_eq!(after0.fast_submits, before0.fast_submits + 1);
            let before1 = shared_b.moe_perf_stats().unwrap();
            let out1 = r1.forward_token(next, prompt6.len()).unwrap().to_vec();
            let after1 = shared_b.moe_perf_stats().unwrap();
            assert_eq!(after1.fast_calls, before1.fast_calls + 1);
            assert_bits_eq(&out0, &out1, "pinned partial int8 KV snapshot restore");
            for shared in [&shared_a, &shared_b] {
                let st = shared.moe_cache_stats().unwrap();
                assert!(st.poisoned.is_none(), "{st:?}");
                assert_eq!(st.uploads, st.misses);
                assert_pinned_keys_resident(shared, &cfg);
            }

            // Two concurrent slots on one partial pinned context match a
            // single-slot reference (tokens and logits tolerance), no
            // deadlock/poison.
            let reference = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                1,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            let (pre_a_ref, dec_a_ref) = run_solo_shared(&reference, &prompt_a, &decode_a);
            let (pre_b_ref, dec_b_ref) = run_solo_shared(&reference, &prompt_b, &decode_b);
            let shared = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                2,
                cfg.n_layer,
                budget,
                MoeFastPath::Auto,
            );
            assert!(shared.moe.as_ref().unwrap().pinned_ready());
            let spawn = |slot: usize, prompt: Vec<u32>, decode: Vec<u32>| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let mut r = shared.create_runner(slot).unwrap();
                    let pre = r.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
                    let mut dec = Vec::new();
                    for (i, &tok) in decode.iter().enumerate() {
                        dec.push(r.forward_token(tok, prompt.len() + i).unwrap().to_vec());
                    }
                    (pre, dec)
                })
            };
            let ha = spawn(0, prompt_a.clone(), decode_a.clone());
            let hb = spawn(1, prompt_b.clone(), decode_b.clone());
            let (pre_a, dec_a) = ha.join().expect("slot 0 thread panicked");
            let (pre_b, dec_b) = hb.join().expect("slot 1 thread panicked");
            let diff_a = max_abs_diff(&pre_a, &pre_a_ref);
            let diff_b = max_abs_diff(&pre_b, &pre_b_ref);
            assert!(diff_a <= 2e-3, "slot0 prefill diff {diff_a:e}");
            assert!(diff_b <= 2e-3, "slot1 prefill diff {diff_b:e}");
            assert_eq!(greedy_argmax(&pre_a), greedy_argmax(&pre_a_ref));
            assert_eq!(greedy_argmax(&pre_b), greedy_argmax(&pre_b_ref));
            for i in 0..decode_a.len() {
                let da = max_abs_diff(&dec_a[i], &dec_a_ref[i]);
                let db = max_abs_diff(&dec_b[i], &dec_b_ref[i]);
                assert!(da <= 2e-3, "slot0 decode {i} diff {da:e}");
                assert!(db <= 2e-3, "slot1 decode {i} diff {db:e}");
                assert_eq!(greedy_argmax(&dec_a[i]), greedy_argmax(&dec_a_ref[i]));
                assert_eq!(greedy_argmax(&dec_b[i]), greedy_argmax(&dec_b_ref[i]));
            }
            let perf = shared.moe_perf_stats().unwrap();
            assert!(perf.fast_calls >= 10, "{perf:?}");
            assert_eq!(perf.fast_layers, perf.fast_calls, "{perf:?}");
            assert_eq!(perf.fast_submits, perf.fast_calls, "{perf:?}");
            let st = shared.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert!(st.evictions > 0, "{st:?}");
            assert_eq!(st.uploads, st.misses);
            assert_pinned_keys_resident(&shared, &cfg);
        }

        #[test]
        fn moe_gpu_pinned_partial_slot_not_key_matches_legacy_and_counts() {
            if skip("moe_gpu_pinned_partial_slot_not_key_matches_legacy_and_counts") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = small_layers_spec("pinned-slot-not-key", 3);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let n_expert = cfg.n_expert as u64;
            let budget = (2 * n_expert + 2) * slot; // P=2, D=2
            let kv = KvCacheType::F16;
            // cap = 10 slots/shard: shard_slots [10,8], layer 1 key 8 -> global
            // 10 (!= key 8), global slots 8/9 are the dynamic slots in shard 0.
            let (auto, legacy) = {
                let _cap = TestMoeShardCapOverride::set(10);
                (
                    build_shared(
                        &gguf,
                        &cfg,
                        fmt,
                        storage,
                        kv,
                        1,
                        3,
                        budget,
                        MoeFastPath::Auto,
                    ),
                    build_shared(
                        &gguf,
                        &cfg,
                        fmt,
                        storage,
                        kv,
                        1,
                        3,
                        budget,
                        MoeFastPath::Off,
                    ),
                )
            };
            {
                let moe = auto.moe.as_ref().unwrap();
                let plan = &moe.plan;
                assert!(plan.is_partial_pinned());
                assert!(!plan.layer_aligned);
                assert_eq!(plan.pinned_layers, 2);
                assert_eq!(plan.pinned_slots, 16);
                assert_eq!(plan.dynamic_slots(), 2);
                assert_eq!(plan.total_slots, 18);
                assert_eq!(plan.shards, 2);
                assert_eq!(plan.shard_slots, vec![10, 8]);
                assert_eq!(
                    plan.layer_blocks,
                    vec![
                        MoeLayerBlock {
                            shard: 0,
                            local_base: 0
                        },
                        MoeLayerBlock {
                            shard: 1,
                            local_base: 0
                        },
                    ]
                );
                assert_eq!(plan.pinned_slot(1, 0), MoeSlot { shard: 1, local: 0 });
                assert_eq!(plan.pinned_global_slot(1, 0), 10);
                assert_ne!(plan.pinned_global_slot(1, 0), 8);
                assert_eq!(plan.slot_location(10), plan.pinned_slot(1, 0));
                assert_eq!(plan.slot_location(8), MoeSlot { shard: 0, local: 8 });
                assert_eq!(plan.slot_location(9), MoeSlot { shard: 0, local: 9 });
                for l in 0..2u32 {
                    for e in 0..8u32 {
                        if l == 1 {
                            let global = plan.pinned_global_slot(l, e);
                            assert_eq!(global, 10 + e);
                            assert_ne!(global, l * 8 + e);
                        }
                        assert_eq!(
                            plan.slot_location(plan.pinned_global_slot(l, e)),
                            plan.pinned_slot(l, e)
                        );
                    }
                }
                assert!(moe.pinned_ready());
                assert!(!moe.fast_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 2);
                assert_eq!(moe.legacy_wave_cap(), 2);
                let st = auto.moe_cache_stats().unwrap();
                assert_eq!(st.pinned_layers, Some(2), "{st:?}");
                assert_eq!(st.pinned_slots, Some(16), "{st:?}");
                assert_eq!(st.slots, 18, "{st:?}");
                assert_eq!(st.resident, 16, "{st:?}");
                assert_eq!(st.misses, 16, "{st:?}");
                assert_eq!(st.uploads, 16, "{st:?}");
                assert_eq!(st.uploaded_bytes, 16 * slot, "{st:?}");
                assert_eq!(st.waves, 0, "{st:?}");
                let perf0 = auto.moe_perf_stats().unwrap();
                assert_eq!(perf0.preload_slots, 16, "{perf0:?}");
                assert_eq!(perf0.preload_bytes, 16 * slot, "{perf0:?}");
                assert!(perf0.preload_ns > 0, "{perf0:?}");
                assert_pinned_keys_resident(&auto, &cfg);
            }
            {
                let off_moe = legacy.moe.as_ref().unwrap();
                assert_off_equal_split(&off_moe.plan, 18);
                assert_eq!(off_moe.plan.shard_slots, vec![9, 9]);
                assert!(!off_moe.pinned_ready());
                let st = legacy.moe_cache_stats().unwrap();
                assert_eq!(st.pinned_layers, Some(0));
                assert_eq!(st.pinned_slots, Some(0));
                assert_eq!(st.resident, 0);
                assert_eq!(st.waves, 0);
                let perf0 = legacy.moe_perf_stats().unwrap();
                assert_eq!(perf0.preload_slots, 0);
                assert_eq!(perf0.preload_bytes, 0);
                assert_eq!(perf0.preload_ns, 0);
            }
            let prompt = prompt_tokens(40);
            let decode = decode_tokens(4);
            let mut off_runner = legacy.create_runner(0).unwrap();
            let pre_off = off_runner
                .prefill_tokens(&prompt, 0, true)
                .unwrap()
                .unwrap();
            let mut dec_off = Vec::with_capacity(decode.len());
            for (i, &tok) in decode.iter().enumerate() {
                dec_off.push(
                    off_runner
                        .forward_token(tok, prompt.len() + i)
                        .unwrap()
                        .to_vec(),
                );
            }
            let off_perf = legacy.moe_perf_stats().unwrap();
            assert_eq!(off_perf.fast_calls, 0);
            assert_eq!(off_perf.fast_layers, 0);
            assert_eq!(off_perf.fast_submits, 0);

            let mut runner = auto.create_runner(0).unwrap();
            let pre_before = auto.moe_perf_stats().unwrap();
            let pre_auto = runner.prefill_tokens(&prompt, 0, true).unwrap().unwrap();
            let pre_after = auto.moe_perf_stats().unwrap();
            assert_eq!(pre_after.fast_calls, pre_before.fast_calls + 2);
            assert_eq!(pre_after.fast_layers, pre_before.fast_layers + 4);
            assert_eq!(pre_after.fast_submits, pre_before.fast_submits + 2);
            assert_eq!(pre_after.router_syncs, pre_before.router_syncs + 2);
            assert_eq!(pre_after.ffn_submits, pre_before.ffn_submits + 2);
            assert!(pre_after.wave_submits >= pre_before.wave_submits + 2);
            let pd = max_abs_diff(&pre_auto, &pre_off);
            assert!(pd <= 2e-3, "slot-not-key prefill diff {pd:e}");
            assert_eq!(greedy_argmax(&pre_auto), greedy_argmax(&pre_off));
            let mut max_dec_diff = 0f32;
            for (i, &tok) in decode.iter().enumerate() {
                let before = auto.moe_perf_stats().unwrap();
                let out = runner
                    .forward_token(tok, prompt.len() + i)
                    .unwrap()
                    .to_vec();
                let after = auto.moe_perf_stats().unwrap();
                assert_eq!(after.fast_calls, before.fast_calls + 1, "decode {i}");
                assert_eq!(after.fast_layers, before.fast_layers + 2, "decode {i}");
                assert_eq!(after.fast_submits, before.fast_submits + 1, "decode {i}");
                assert_eq!(after.router_syncs, before.router_syncs + 1, "decode {i}");
                assert_eq!(after.ffn_submits, before.ffn_submits + 1, "decode {i}");
                // D=2, solo topk=2 => one wave for the single legacy layer.
                assert_eq!(after.wave_submits, before.wave_submits + 1, "decode {i}");
                assert_eq!(after.fast_layers, 2 * after.fast_calls, "decode {i}");
                let d = max_abs_diff(&out, &dec_off[i]);
                max_dec_diff = max_dec_diff.max(d);
                assert!(d <= 2e-3, "slot-not-key decode {i} diff {d:e}");
                assert_eq!(
                    greedy_argmax(&out),
                    greedy_argmax(&dec_off[i]),
                    "decode {i}"
                );
                assert_pinned_keys_resident(&auto, &cfg);
            }
            eprintln!(
                "slot-not-key partial P=2 D=2 prefill diff {pd:e} decode max diff {max_dec_diff:e}"
            );
            let st = auto.moe_cache_stats().unwrap();
            assert!(st.poisoned.is_none(), "{st:?}");
            assert!(st.evictions > 0, "{st:?}");
            assert_eq!(st.uploads, st.misses);
            assert_eq!(st.uploaded_bytes, st.misses * slot);
            assert_pinned_keys_resident(&auto, &cfg);
            let moe = auto.moe.as_ref().unwrap();
            assert!(moe.pinned_ready());
            assert!(!moe.fast_ready());
            assert_eq!(moe.fast_prefix_layers(&cfg), 2);
        }

        #[test]
        fn moe_gpu_pinned_partial_preload_failure_names_layer_expert_and_aborts() {
            if skip("moe_gpu_pinned_partial_preload_failure_names_layer_expert_and_aborts") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (gguf, cfg) = small_layers_spec("pinned-preload-fail", 3);
            let fmt = GpuWeightFormat::F16;
            let storage = ExpertStorageMode::Packed(fmt);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let n_expert = cfg.n_expert as u64;
            let budget = (n_expert + 1) * slot; // P=1, D=1
            let gpu_layers = 2usize; // hybrid: first_layer = 1, source layer 1
            let make = || {
                GpuShared::new(
                    &gguf,
                    cfg.clone(),
                    64,
                    fmt,
                    gpu_layers,
                    KvCacheType::F16,
                    1,
                    None,
                    0x6162_6364_6566_6768,
                    budget,
                    Some(storage),
                    MoeFastPath::Auto,
                )
            };
            let marker = "injected preload failure";
            let err = {
                let _fail = TestMoePreloadFailure::after_slots(1, marker);
                make()
                    .err()
                    .expect("preload failure must abort GpuShared::new")
            };
            assert!(
                err.contains("MoE pinned expert preload failed"),
                "missing preload error prefix: {err}"
            );
            assert!(
                err.contains("layer 1 expert 1"),
                "error must name source layer/expert (hybrid first_layer=1): {err}"
            );
            assert!(err.contains(marker), "missing injected marker: {err}");
            // No partial context was published: loading again without the hook
            // succeeds and eagerly preloads the pinned prefix.
            let shared = Arc::new(make().expect("load after clearing preload-failure hook"));
            {
                let moe = shared.moe.as_ref().unwrap();
                assert!(moe.plan.is_partial_pinned());
                assert_eq!(moe.plan.pinned_layers, 1);
                assert_eq!(moe.first_layer, 1);
                assert!(moe.pinned_ready());
                assert_eq!(moe.fast_prefix_layers(&cfg), 1);
                let st = shared.moe_cache_stats().unwrap();
                assert_eq!(st.pinned_layers, Some(1));
                assert_eq!(st.pinned_slots, Some(n_expert as u32));
                assert_eq!(st.resident, n_expert as u32);
                assert_eq!(st.uploads, n_expert);
                assert_eq!(st.waves, 0);
                let perf = shared.moe_perf_stats().unwrap();
                assert_eq!(perf.preload_slots, n_expert);
                assert_eq!(perf.preload_bytes, n_expert * slot);
                assert!(perf.preload_ns > 0, "{perf:?}");
                assert_pinned_keys_resident(&shared, &cfg);
            }
            // A failure on the first slot (skip=0) names layer 1 expert 0.
            let err_first = {
                let _fail = TestMoePreloadFailure::after_slots(0, "first-slot failure");
                make().err().expect("first-slot preload failure")
            };
            assert!(
                err_first.contains("layer 1 expert 0"),
                "first-slot error names layer/expert: {err_first}"
            );
            assert!(
                err_first.contains("first-slot failure"),
                "first-slot marker missing: {err_first}"
            );
            // Hook is reset after the guard drops.
            let shared_again = make().expect("load after second preload-failure hook");
            assert!(shared_again.moe.as_ref().unwrap().pinned_ready());
        }

        #[test]
        fn moe_gpu_pinned_partial_midcall_failure_poisons_and_preserves_pinned() {
            if skip("moe_gpu_pinned_partial_midcall_failure_poisons_and_preserves_pinned") {
                return;
            }
            let _serial = GPU_MOE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let fmt = GpuWeightFormat::F16;
            let kv = KvCacheType::F16;
            let (packed_gguf, packed_cfg) = small_layers_spec("pinned-midfail-packed", 2);
            let packed_slot = ExpertSlotLayout::new(&packed_cfg, fmt).unwrap().slot_bytes;
            let packed_budget = (packed_cfg.n_expert as u64 + 1) * packed_slot;
            let (raw_gguf, raw_cfg) =
                raw_partial_spec("pinned-midfail-raw", GgmlType::Q8_0, GgmlType::Q8_0);
            let raw_storage = ExpertStorageMode::Raw(RawExpertKind {
                gate_ty: RawQuantType::Q8_0,
                down_ty: RawQuantType::Q8_0,
            });
            let raw_slot = ExpertSlotLayout::from_storage(&raw_cfg, raw_storage)
                .unwrap()
                .slot_bytes;
            let raw_budget = (raw_cfg.n_expert as u64 + 1) * raw_slot;

            struct HookCase<'a> {
                name: &'a str,
                raw: bool,
            }
            for case in [
                HookCase {
                    name: "fail_after_acquire",
                    raw: false,
                },
                HookCase {
                    name: "fail_before_compute_submit",
                    raw: false,
                },
                HookCase {
                    name: "copy_failure_after",
                    raw: true,
                },
            ] {
                let marker = format!("injected midcall {} poison", case.name);
                let (gguf, cfg, storage, budget) = if case.raw {
                    (&raw_gguf, &raw_cfg, raw_storage, raw_budget)
                } else {
                    (
                        &packed_gguf,
                        &packed_cfg,
                        ExpertStorageMode::Packed(fmt),
                        packed_budget,
                    )
                };
                let shared = build_shared(
                    gguf,
                    cfg,
                    fmt,
                    storage,
                    kv,
                    1,
                    cfg.n_layer,
                    budget,
                    MoeFastPath::Auto,
                );
                {
                    let moe = shared.moe.as_ref().unwrap();
                    assert!(moe.plan.is_partial_pinned(), "{}", case.name);
                    assert_eq!(moe.plan.pinned_layers, 1, "{}", case.name);
                    assert_eq!(moe.plan.dynamic_slots(), 1, "{}", case.name);
                    assert!(moe.pinned_ready(), "{}", case.name);
                    assert_pinned_keys_resident(&shared, cfg);
                }
                match case.name {
                    "fail_after_acquire" => {
                        assert!(shared.set_test_moe_fail_after_acquire(Some(marker.clone())));
                    }
                    "fail_before_compute_submit" => {
                        assert!(
                            shared.set_test_moe_fail_before_compute_submit(Some(marker.clone()))
                        );
                    }
                    "copy_failure_after" => {
                        assert!(shared.set_test_moe_copy_failure_after(0, marker.clone()));
                    }
                    _ => unreachable!(),
                }
                let mut runner = shared.create_runner(0).unwrap();
                let perf_before = shared.moe_perf_stats().unwrap();
                let err = runner.forward_token(3, 0).unwrap_err().to_string();
                assert!(
                    err.contains(&marker),
                    "{}: error missing marker: {err}",
                    case.name
                );
                assert_eq!(
                    runner.position(),
                    0,
                    "{}: failed mixed call advanced position",
                    case.name
                );
                // The pinned prefix encoder was submitted before the legacy
                // suffix failed: fast counters advanced once, legacy router
                // sync ran once, but no legacy FFN/wave submit completed.
                let perf_after = shared.moe_perf_stats().unwrap();
                assert_eq!(
                    perf_after.fast_calls,
                    perf_before.fast_calls + 1,
                    "{}: {perf_after:?}",
                    case.name
                );
                assert_eq!(
                    perf_after.fast_layers,
                    perf_before.fast_layers + 1,
                    "{}: {perf_after:?}",
                    case.name
                );
                assert_eq!(
                    perf_after.fast_submits,
                    perf_before.fast_submits + 1,
                    "{}: {perf_after:?}",
                    case.name
                );
                assert_eq!(
                    perf_after.router_syncs,
                    perf_before.router_syncs + 1,
                    "{}: {perf_after:?}",
                    case.name
                );
                assert_eq!(
                    perf_after.ffn_submits, perf_before.ffn_submits,
                    "{}: {perf_after:?}",
                    case.name
                );
                assert_eq!(
                    perf_after.wave_submits, perf_before.wave_submits,
                    "{}: {perf_after:?}",
                    case.name
                );
                let st = shared.moe_cache_stats().unwrap();
                assert!(
                    st.poisoned.as_deref().is_some_and(|m| m.contains(&marker)),
                    "{}: poisoned missing marker: {st:?}",
                    case.name
                );
                assert_eq!(st.pinned_layers, Some(1), "{}", case.name);
                assert_eq!(st.pinned_slots, Some(cfg.n_expert as u32), "{}", case.name);
                // Pinned experts remain resident at their dedicated block slots.
                assert_pinned_keys_resident(&shared, cfg);
                // Next calls fail closed before encoding/KV mutation/counters.
                let perf_closed = shared.moe_perf_stats().unwrap();
                for closed_err in [
                    runner.forward_token(4, 0).unwrap_err().to_string(),
                    runner
                        .prefill_tokens(&[1, 2], 0, true)
                        .unwrap_err()
                        .to_string(),
                    runner.verify_tokens(&[1, 2], 0).unwrap_err().to_string(),
                ] {
                    assert!(
                        closed_err.contains("poisoned"),
                        "{}: {closed_err}",
                        case.name
                    );
                    assert_eq!(runner.position(), 0, "{}", case.name);
                }
                let perf_closed_after = shared.moe_perf_stats().unwrap();
                assert_eq!(
                    perf_closed_after, perf_closed,
                    "{}: fail-closed calls changed counters",
                    case.name
                );
                assert_pinned_keys_resident(&shared, cfg);
            }
        }
    }
}

#[cfg(test)]
mod tests_rows {
    // Rows-on vs `TestMoeMultiRowOff` rows-off comparisons below are the
    // per-platform bit-exact oracle: they are verified on the tested RTX 4080
    // Vulkan adapter; WGSL backends/drivers may contract or reassociate
    // differently per code shape, so other adapters/driver updates can differ
    // by a few ULP.
    use super::tests::*;
    use super::tests_raw::RAW_CASES;
    use super::*;
    use crate::config::{GpuWeightFormat, KvCacheType, MoeExpertFormat, MoeFastPath};
    use crate::forward::Runner;
    use crate::gpu::GpuShared;
    use crate::moe::plan_layer_routes;
    use crate::moe_cache::{
        resolve_expert_storage, ExpertSlotLayout, ExpertStorageMode, MoeCacheStats, RawExpertKind,
        RawQuantType,
    };
    use crate::moe_perf::{MoePerfAccum, MoePerfStats};
    use crate::test_support::{write_tiny_moe_model_in_memory, TinyMoeSpec};
    use loki_gguf::GgmlType;
    use std::sync::Arc;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct BatchCtr {
        groups: u64,
        pairs: u64,
        passes: u64,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct FastCtr {
        calls: u64,
        layers: u64,
        submits: u64,
    }

    const ZERO_BATCH: BatchCtr = BatchCtr {
        groups: 0,
        pairs: 0,
        passes: 0,
    };
    const ZERO_FAST: FastCtr = FastCtr {
        calls: 0,
        layers: 0,
        submits: 0,
    };

    fn batch_ctr(st: &MoePerfStats) -> BatchCtr {
        BatchCtr {
            groups: st.batch_pair_groups,
            pairs: st.batch_pairs,
            passes: st.batch_weight_passes,
        }
    }

    fn fast_ctr(st: &MoePerfStats) -> FastCtr {
        FastCtr {
            calls: st.fast_calls,
            layers: st.fast_layers,
            submits: st.fast_submits,
        }
    }

    fn batch_delta(before: &MoePerfStats, after: &MoePerfStats) -> BatchCtr {
        BatchCtr {
            groups: after.batch_pair_groups - before.batch_pair_groups,
            pairs: after.batch_pairs - before.batch_pairs,
            passes: after.batch_weight_passes - before.batch_weight_passes,
        }
    }

    fn fast_delta(before: &MoePerfStats, after: &MoePerfStats) -> FastCtr {
        FastCtr {
            calls: after.fast_calls - before.fast_calls,
            layers: after.fast_layers - before.fast_layers,
            submits: after.fast_submits - before.fast_submits,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_shared(
        gguf: &Arc<GgufFile>,
        cfg: &ModelConfig,
        fmt: GpuWeightFormat,
        storage: ExpertStorageMode,
        kv: KvCacheType,
        budget: u64,
        gpu_layers: usize,
        fast_path: MoeFastPath,
    ) -> Arc<GpuShared> {
        Arc::new(
            GpuShared::new(
                gguf,
                cfg.clone(),
                64,
                fmt,
                gpu_layers,
                kv,
                1,
                None,
                0x2c2c_7777_0000_0001,
                budget,
                Some(storage),
                fast_path,
            )
            .unwrap(),
        )
    }

    fn raw_fixture(
        tag: &str,
        gate: GgmlType,
        down: GgmlType,
        e: usize,
        ffe: usize,
    ) -> (Arc<GgufFile>, ModelConfig, ExpertStorageMode) {
        let spec = TinyMoeSpec::raw_moe_with_dims("qwen3moe", gate, gate, down, e, ffe);
        let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
        let gguf = Arc::new(gguf);
        let storage =
            resolve_expert_storage(&gguf, &cfg, MoeExpertFormat::Auto, GpuWeightFormat::F16)
                .unwrap();
        let kind = RawExpertKind {
            gate_ty: RawQuantType::from_ggml(gate).unwrap(),
            down_ty: RawQuantType::from_ggml(down).unwrap(),
        };
        assert_eq!(storage, ExpertStorageMode::Raw(kind), "{tag}");
        (gguf, cfg, storage)
    }

    #[derive(Debug, Clone)]
    struct RowRun {
        pre: Vec<f32>,
        dec: Vec<f32>,
        vpre: Vec<f32>,
        verify: Vec<Vec<f32>>,
        pre_ctr: BatchCtr,
        dec_ctr: BatchCtr,
        vpre_ctr: BatchCtr,
        verify_ctr: Vec<BatchCtr>,
        pre_fast: FastCtr,
        dec_fast: FastCtr,
        vpre_fast: FastCtr,
        verify_fast: Vec<FastCtr>,
        pre_router: u64,
        cache: MoeCacheStats,
    }

    fn run_rows_sequence(
        shared: &Arc<GpuShared>,
        cfg: &ModelConfig,
        prompt: &[u32],
        decode_tok: u32,
        vprefix: &[u32],
        drafts: &[u32],
    ) -> RowRun {
        let mut runner = shared.create_runner(0).unwrap();
        let p0 = shared.moe_perf_stats().unwrap();
        let pre = runner
            .prefill_tokens(prompt, 0, true)
            .unwrap()
            .expect("prefill logits");
        let p1 = shared.moe_perf_stats().unwrap();
        let dec = runner
            .forward_token(decode_tok, prompt.len())
            .unwrap()
            .to_vec();
        let p2 = shared.moe_perf_stats().unwrap();
        let mut vr = shared.create_runner(0).unwrap();
        let p3 = shared.moe_perf_stats().unwrap();
        let vpre = vr
            .prefill_tokens(vprefix, 0, true)
            .unwrap()
            .expect("verify prefix logits");
        let p4 = shared.moe_perf_stats().unwrap();
        let mut verify = Vec::with_capacity(drafts.len());
        let mut verify_ctr = Vec::with_capacity(drafts.len());
        let mut verify_fast = Vec::with_capacity(drafts.len());
        for b in 1..=drafts.len() {
            let before = shared.moe_perf_stats().unwrap();
            let rows = vr.verify_tokens(&drafts[..b], vprefix.len()).unwrap();
            let after = shared.moe_perf_stats().unwrap();
            assert_eq!(rows.len(), b * cfg.n_vocab, "verify rows length b={b}");
            verify.push(rows);
            verify_ctr.push(batch_delta(&before, &after));
            verify_fast.push(fast_delta(&before, &after));
            vr.rewind(vprefix.len());
        }
        let cache = shared.moe_cache_stats().unwrap();
        RowRun {
            pre: pre.to_vec(),
            dec,
            vpre: vpre.to_vec(),
            verify,
            pre_ctr: batch_delta(&p0, &p1),
            dec_ctr: batch_delta(&p1, &p2),
            vpre_ctr: batch_delta(&p3, &p4),
            verify_ctr,
            pre_fast: fast_delta(&p0, &p1),
            dec_fast: fast_delta(&p1, &p2),
            vpre_fast: fast_delta(&p3, &p4),
            verify_fast,
            pre_router: p1.router_syncs - p0.router_syncs,
            cache,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_rows_pair(
        label: &str,
        cfg: &ModelConfig,
        legacy_layers: usize,
        on: &RowRun,
        off: &RowRun,
        prompt_len: usize,
        vprefix_len: usize,
        drafts_len: usize,
        expect_evictions: bool,
    ) {
        let topk = cfg.n_expert_used.min(cfg.n_expert) as u64;
        let l = legacy_layers as u64;
        let e = cfg.n_expert as u64;
        assert_eq!(on.pre.len(), cfg.n_vocab, "{label}: prefill length");
        assert_eq!(on.dec.len(), cfg.n_vocab, "{label}: decode length");
        assert_eq!(on.vpre.len(), cfg.n_vocab, "{label}: verify prefix length");
        assert_bits_eq(&on.pre, &off.pre, &format!("{label} prefill"));
        assert_bits_eq(&on.dec, &off.dec, &format!("{label} solo decode"));
        assert_bits_eq(&on.vpre, &off.vpre, &format!("{label} verify prefill"));
        assert_eq!(on.verify.len(), drafts_len);
        assert_eq!(off.verify.len(), drafts_len);
        for b in 0..drafts_len {
            assert_bits_eq(
                &on.verify[b],
                &off.verify[b],
                &format!("{label} verify rows={}", b + 1),
            );
        }
        // Solo decode never runs batch kernels and never moves batch counters.
        assert_eq!(
            on.dec_ctr, ZERO_BATCH,
            "{label}: rows-on solo decode batch_*"
        );
        assert_eq!(
            off.dec_ctr, ZERO_BATCH,
            "{label}: rows-off solo decode batch_*"
        );
        // Multi-row dispatch leaves the fast-path counters untouched.
        assert_eq!(on.pre_fast, off.pre_fast, "{label}: prefill fast_*");
        assert_eq!(on.dec_fast, off.dec_fast, "{label}: decode fast_*");
        assert_eq!(on.vpre_fast, off.vpre_fast, "{label}: verify prefix fast_*");
        assert_eq!(on.verify_fast, off.verify_fast, "{label}: verify fast_*");
        let check_call = |what: &str, ctr_on: BatchCtr, ctr_off: BatchCtr, tokens: usize| {
            let pairs = l * tokens as u64 * topk;
            assert_eq!(ctr_on.pairs, pairs, "{label} {what}: rows-on batch_pairs");
            assert_eq!(ctr_off.pairs, pairs, "{label} {what}: rows-off batch_pairs");
            assert_eq!(
                ctr_on.groups, ctr_off.groups,
                "{label} {what}: row modes changed group count"
            );
            if l == 0 {
                assert_eq!(ctr_on, ZERO_BATCH, "{label} {what}: rows-on non-legacy");
                assert_eq!(ctr_off, ZERO_BATCH, "{label} {what}: rows-off non-legacy");
                return;
            }
            assert!(
                ctr_on.groups > 0 && ctr_on.groups <= pairs,
                "{label} {what}: group count {ctr_on:?}"
            );
            assert!(
                ctr_on.groups <= l * e,
                "{label} {what}: groups exceed layers*experts {ctr_on:?}"
            );
            assert_eq!(
                ctr_off.passes, ctr_off.pairs,
                "{label} {what}: rows-off passes must equal pairs {ctr_off:?}"
            );
            assert!(
                ctr_on.passes <= ctr_on.pairs,
                "{label} {what}: rows-on passes exceed pairs {ctr_on:?}"
            );
            assert!(
                ctr_on.passes >= ctr_on.groups,
                "{label} {what}: rows-on passes below groups {ctr_on:?}"
            );
            assert!(
                ctr_on.passes * 4 >= ctr_on.pairs,
                "{label} {what}: rows-on passes violate ROW_TILE=4 bound {ctr_on:?}"
            );
            assert!(
                ctr_on.passes <= ctr_off.passes,
                "{label} {what}: rows-on passes exceed rows-off {ctr_on:?} {ctr_off:?}"
            );
            // With topk tokens per token and > n_expert pairs per legacy
            // layer, pigeonhole guarantees a multi-pair group and therefore
            // strictly fewer weight passes with rows enabled.
            let strict = tokens > 1 && (tokens as u64) * topk > e;
            if strict {
                assert!(
                    ctr_on.passes < ctr_on.pairs,
                    "{label} {what}: expected saved passes {ctr_on:?}"
                );
                assert!(
                    ctr_on.passes < ctr_off.passes,
                    "{label} {what}: expected saved passes vs rows-off {ctr_on:?} {ctr_off:?}"
                );
            }
            if tokens == 1 {
                assert_eq!(
                    ctr_on.passes, ctr_on.pairs,
                    "{label} {what}: single token must use single-row passes {ctr_on:?}"
                );
            }
        };
        check_call("prefill", on.pre_ctr, off.pre_ctr, prompt_len);
        check_call("verify-prefix", on.vpre_ctr, off.vpre_ctr, vprefix_len);
        for b in 0..drafts_len {
            check_call(
                &format!("verify rows={}", b + 1),
                on.verify_ctr[b],
                off.verify_ctr[b],
                b + 1,
            );
        }
        assert_eq!(
            on.cache, off.cache,
            "{label}: row dispatch changed cache stats"
        );
        assert_eq!(
            on.cache.uploads, on.cache.misses,
            "{label}: uploads != misses {on:?}"
        );
        assert!(on.cache.poisoned.is_none(), "{label}: poisoned");
        if expect_evictions {
            assert!(
                on.cache.evictions > 0,
                "{label}: expected evictions: {:?}",
                on.cache
            );
        }
    }

    // ------------------------------------------------------------------
    // CPU-only tests (also run when no GPU adapter is available).
    // ------------------------------------------------------------------

    #[test]
    fn moe_row_tiles_ceiling_and_shader_tile_match() {
        assert_eq!(MOE_ROW_TILE, 4);
        for (pair_len, tiles) in [
            (0u32, 1u32),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 2),
            (8, 2),
            (9, 3),
            (12, 3),
            (16, 4),
            (32, 8),
        ] {
            assert_eq!(moe_row_tiles(pair_len), tiles, "pair_len={pair_len}");
        }
        assert_eq!(RawQuantType::ALL.len(), 28);
        for ty in RawQuantType::ALL {
            let src = raw_shader_source(ty);
            for needle in [
                "const ROW_TILE: u32 = 4u;",
                "fn dot8_pair_rows(",
                "fn dot8_rows(",
                "fn gate_up_rows(",
                "fn down_rows(",
            ] {
                assert!(src.contains(needle), "{ty:?} shader missing `{needle}`");
            }
        }
        let gate_files: [(&str, &str); 3] = [
            (
                "moe_gate_up_f16.wgsl",
                include_str!("shaders/moe_gate_up_f16.wgsl"),
            ),
            (
                "moe_gate_up_f32.wgsl",
                include_str!("shaders/moe_gate_up_f32.wgsl"),
            ),
            (
                "moe_gate_up_q8.wgsl",
                include_str!("shaders/moe_gate_up_q8.wgsl"),
            ),
        ];
        for (name, src) in gate_files {
            assert!(
                src.contains("const ROW_TILE: u32 = 4u;"),
                "{name}: missing ROW_TILE"
            );
            assert!(
                src.contains("fn gate_up_rows("),
                "{name}: missing gate_up_rows entry"
            );
        }
        let down_files: [(&str, &str); 3] = [
            (
                "moe_down_f16.wgsl",
                include_str!("shaders/moe_down_f16.wgsl"),
            ),
            (
                "moe_down_f32.wgsl",
                include_str!("shaders/moe_down_f32.wgsl"),
            ),
            ("moe_down_q8.wgsl", include_str!("shaders/moe_down_q8.wgsl")),
        ];
        for (name, src) in down_files {
            assert!(
                src.contains("const ROW_TILE: u32 = 4u;"),
                "{name}: missing ROW_TILE"
            );
            assert!(
                src.contains("fn down_rows("),
                "{name}: missing down_rows entry"
            );
        }
    }

    fn logits_with_choices(
        tokens: usize,
        n_expert: usize,
        choices: impl Fn(usize) -> Vec<usize>,
    ) -> Vec<f32> {
        let mut logits = vec![-4.0f32; tokens * n_expert];
        for t in 0..tokens {
            let picks = choices(t);
            for (rank, e) in picks.into_iter().enumerate() {
                logits[t * n_expert + e] = 10.0 - rank as f32;
            }
        }
        logits
    }

    fn check_route_tiles(routes: &crate::moe::MoeLayerRoutes) -> (u32, u32) {
        let mut next_start = 0u32;
        let mut prev_expert = None;
        let mut pairs = 0u32;
        let mut passes = 0u32;
        for g in &routes.groups {
            assert!(g.pair_len > 0);
            assert_eq!(g.pair_start, next_start, "groups must be contiguous");
            if let Some(prev) = prev_expert {
                assert!(g.expert > prev, "groups must ascend by expert");
            }
            prev_expert = Some(g.expert);
            next_start += g.pair_len;
            pairs += g.pair_len;
            let tiles = moe_row_tiles(g.pair_len);
            assert_eq!(tiles, g.pair_len.div_ceil(MOE_ROW_TILE).max(1));
            let mut covered = 0u32;
            for tile in 0..tiles {
                let tile_base = tile * MOE_ROW_TILE;
                assert!(tile_base < g.pair_len, "extra tile past group end");
                let rows = (g.pair_len - tile_base).min(MOE_ROW_TILE);
                assert!(rows >= 1 && rows <= MOE_ROW_TILE);
                for r in 0..rows {
                    let idx = g.pair_start + tile_base + r;
                    assert!(idx < g.pair_start + g.pair_len);
                    assert_eq!(
                        routes.token_ids[idx as usize],
                        routes.token_ids[(g.pair_start + covered + r) as usize]
                    );
                }
                covered += rows;
            }
            assert_eq!(covered, g.pair_len, "tiles must cover every pair once");
            passes += tiles;
        }
        assert_eq!(next_start, routes.pairs, "groups must cover all pairs");
        assert_eq!(pairs, routes.pairs);
        assert!(
            passes <= pairs,
            "weight passes {passes} exceed pairs {pairs}"
        );
        let all_single = routes.groups.iter().all(|g| g.pair_len <= 1);
        assert_eq!(
            passes == pairs,
            all_single,
            "passes==pairs iff every group is length <= 1"
        );
        (pairs, passes)
    }

    #[test]
    fn batch_row_group_math_from_plan_layer_routes() {
        // b=32, E=32, topk=4: choices are t%8 + {0,8,16,24} so every expert
        // gets exactly 4 pairs: 32 groups x 1 tile = 32 passes (4x reuse).
        let logits =
            logits_with_choices(32, 32, |t| vec![t % 8, 8 + t % 8, 16 + t % 8, 24 + t % 8]);
        let routes = plan_layer_routes(&logits, 32, 32, 4);
        let (pairs, passes) = check_route_tiles(&routes);
        assert_eq!(routes.groups.len(), 32);
        assert_eq!(pairs, 128);
        assert!(routes.groups.iter().all(|g| g.pair_len == 4));
        assert_eq!(passes, 32);
        assert_eq!(pairs - passes, 96);
        assert!(passes <= pairs / 4);

        // b=8, E=128, topk=2: every token picks expert 0 plus one unique
        // expert (1..=8) -> expert 0 has 8 pairs (2 tiles) and 8 singletons.
        let logits = logits_with_choices(8, 128, |t| vec![0, t + 1]);
        let routes = plan_layer_routes(&logits, 8, 128, 2);
        let (pairs, passes) = check_route_tiles(&routes);
        assert_eq!(routes.groups.len(), 9);
        assert_eq!(pairs, 16);
        assert_eq!(passes, 2 + 8);
        assert_eq!(pairs - passes, 6);
        assert_eq!(routes.groups[0].pair_len, 8);
        assert_eq!(moe_row_tiles(8), 2);

        // b=1, topk=1: one singleton group -> passes == pairs, no savings.
        let logits = logits_with_choices(1, 8, |_| vec![3]);
        let routes = plan_layer_routes(&logits, 1, 8, 1);
        let (pairs, passes) = check_route_tiles(&routes);
        assert_eq!(routes.groups.len(), 1);
        assert_eq!((pairs, passes), (1, 1));

        // b=32, E=8, topk=8: every token selects all experts -> 8 groups of
        // 32 pairs -> 8 tiles each = 64 passes vs 256 pairs (4x reuse).
        let logits = logits_with_choices(32, 8, |_| (0..8).collect());
        let routes = plan_layer_routes(&logits, 32, 8, 8);
        let (pairs, passes) = check_route_tiles(&routes);
        assert_eq!(routes.groups.len(), 8);
        assert_eq!(pairs, 256);
        assert!(routes.groups.iter().all(|g| g.pair_len == 32));
        assert_eq!(passes, 64);
        assert_eq!(pairs - passes, 192);

        // No sharing across tokens: b=4, E=8, topk=1 -> 4 singleton groups
        // and passes == pairs (equality holds iff all groups are length <= 1).
        let logits = logits_with_choices(4, 8, |t| vec![t]);
        let routes = plan_layer_routes(&logits, 4, 8, 1);
        let (pairs, passes) = check_route_tiles(&routes);
        assert_eq!(routes.groups.len(), 4);
        assert_eq!(pairs, 4);
        assert_eq!(passes, 4);
    }

    #[test]
    fn perf_accum_batch_rows_serde_defaults() {
        let acc = MoePerfAccum::default();
        let zero = acc.snapshot();
        assert_eq!(batch_ctr(&zero), ZERO_BATCH);
        assert_eq!(fast_ctr(&zero), ZERO_FAST);
        acc.add_batch_rows(3, 10, 5);
        acc.add_batch_rows(2, 4, 3);
        acc.add_batch_rows(0, 0, 0);
        let st = acc.snapshot();
        assert_eq!(
            batch_ctr(&st),
            BatchCtr {
                groups: 5,
                pairs: 14,
                passes: 8,
            }
        );
        let json = serde_json::to_value(&st).unwrap();
        assert_eq!(json["batch_pair_groups"], 5);
        assert_eq!(json["batch_pairs"], 14);
        assert_eq!(json["batch_weight_passes"], 8);
        let back: MoePerfStats = serde_json::from_value(json).unwrap();
        assert_eq!(back, st);

        // Legacy `/props.moe_perf` payloads without the Phase 2C-2 fields
        // deserialize with the counters defaulted to 0 and re-serialize them.
        let legacy: MoePerfStats =
            serde_json::from_str(r#"{"router_syncs":9,"fast_calls":2,"preload_slots":4}"#).unwrap();
        assert_eq!(legacy.router_syncs, 9);
        assert_eq!(legacy.fast_calls, 2);
        assert_eq!(legacy.preload_slots, 4);
        assert_eq!(batch_ctr(&legacy), ZERO_BATCH);
        let value = serde_json::to_value(&legacy).unwrap();
        assert_eq!(value["batch_pair_groups"], 0);
        assert_eq!(value["batch_pairs"], 0);
        assert_eq!(value["batch_weight_passes"], 0);
        let defaults = serde_json::to_value(MoePerfStats::default()).unwrap();
        assert_eq!(defaults["batch_pair_groups"], 0);
        assert_eq!(defaults["batch_pairs"], 0);
        assert_eq!(defaults["batch_weight_passes"], 0);
    }

    // ------------------------------------------------------------------
    // GPU tests (skipped cleanly without a usable adapter).
    // ------------------------------------------------------------------

    #[test]
    fn moe_gpu_batch_rows_bit_exact_vs_single_row_and_counts() {
        if skip("moe_gpu_batch_rows_bit_exact_vs_single_row_and_counts") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = prompt_tokens(32);
        let decode = decode_tokens(1);
        let vprefix = prompt_tokens(6);
        let drafts = decode_tokens(8);

        // Packed f16 / f32 / q8 pools.
        for (tag, src_ty, fmt) in [
            ("rows-packed-f16", GgmlType::F32, GpuWeightFormat::F16),
            ("rows-packed-f32", GgmlType::F32, GpuWeightFormat::F32),
            ("rows-packed-q8", GgmlType::Q8_0, GpuWeightFormat::Q8_0),
        ] {
            let spec = TinyMoeSpec::small("qwen3moe", src_ty);
            let (gguf, cfg) = write_tiny_moe_model_in_memory(tag, &spec);
            let gguf = Arc::new(gguf);
            let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
            let storage = ExpertStorageMode::Packed(fmt);
            for kv in [KvCacheType::F16, KvCacheType::Int8] {
                for (budget_tag, budget) in [("full", full_budget()), ("1slot", slot)] {
                    let label = format!("{tag} {kv:?} {budget_tag}");
                    let on_shared = build_shared(
                        &gguf,
                        &cfg,
                        fmt,
                        storage,
                        kv,
                        budget,
                        cfg.n_layer,
                        MoeFastPath::Off,
                    );
                    let on =
                        run_rows_sequence(&on_shared, &cfg, &prompt, decode[0], &vprefix, &drafts);
                    let off = {
                        let _off = TestMoeMultiRowOff::set();
                        let off_shared = build_shared(
                            &gguf,
                            &cfg,
                            fmt,
                            storage,
                            kv,
                            budget,
                            cfg.n_layer,
                            MoeFastPath::Off,
                        );
                        run_rows_sequence(&off_shared, &cfg, &prompt, decode[0], &vprefix, &drafts)
                    };
                    check_rows_pair(
                        &label,
                        &cfg,
                        cfg.n_layer,
                        &on,
                        &off,
                        prompt.len(),
                        vprefix.len(),
                        drafts.len(),
                        budget_tag == "1slot",
                    );
                }
            }
        }

        // Representative raw types: K-quant pair, 32-value Q8_0, Q1_0, IQ2_S.
        for tag in ["raw-mixed-q4k-q6k", "raw-q8_0", "raw-q1_0", "raw-iq2_s"] {
            let (_, gate, down, e, ffe) = *RAW_CASES
                .iter()
                .find(|c| c.0 == tag)
                .unwrap_or_else(|| panic!("RAW_CASES missing {tag}"));
            let (gguf, cfg, storage) = raw_fixture(tag, gate, down, e, ffe);
            let fmt = GpuWeightFormat::F16;
            let slot = ExpertSlotLayout::from_storage(&cfg, storage)
                .unwrap()
                .slot_bytes;
            for kv in [KvCacheType::F16, KvCacheType::Int8] {
                for (budget_tag, budget) in [("full", full_budget()), ("1slot", slot)] {
                    let label = format!("{tag} {kv:?} {budget_tag}");
                    let on_shared = build_shared(
                        &gguf,
                        &cfg,
                        fmt,
                        storage,
                        kv,
                        budget,
                        cfg.n_layer,
                        MoeFastPath::Off,
                    );
                    let on =
                        run_rows_sequence(&on_shared, &cfg, &prompt, decode[0], &vprefix, &drafts);
                    let off = {
                        let _off = TestMoeMultiRowOff::set();
                        let off_shared = build_shared(
                            &gguf,
                            &cfg,
                            fmt,
                            storage,
                            kv,
                            budget,
                            cfg.n_layer,
                            MoeFastPath::Off,
                        );
                        run_rows_sequence(&off_shared, &cfg, &prompt, decode[0], &vprefix, &drafts)
                    };
                    check_rows_pair(
                        &label,
                        &cfg,
                        cfg.n_layer,
                        &on,
                        &off,
                        prompt.len(),
                        vprefix.len(),
                        drafts.len(),
                        budget_tag == "1slot",
                    );
                }
            }
        }

        // Batch-3 raw types (NVFP4 / TQ1_0 / PTQ1_0), f16 KV 1-slot evictions.
        for tag in ["raw-nvfp4", "raw-tq1_0", "raw-ptq1_0"] {
            let (_, gate, down, e, ffe) = *RAW_CASES
                .iter()
                .find(|c| c.0 == tag)
                .unwrap_or_else(|| panic!("RAW_CASES missing {tag}"));
            let (gguf, cfg, storage) = raw_fixture(tag, gate, down, e, ffe);
            let fmt = GpuWeightFormat::F16;
            let slot = ExpertSlotLayout::from_storage(&cfg, storage)
                .unwrap()
                .slot_bytes;
            let kv = KvCacheType::F16;
            let label = format!("{tag} {kv:?} 1slot");
            let on_shared = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                kv,
                slot,
                cfg.n_layer,
                MoeFastPath::Off,
            );
            let on = run_rows_sequence(&on_shared, &cfg, &prompt, decode[0], &vprefix, &drafts);
            let off = {
                let _off = TestMoeMultiRowOff::set();
                let off_shared = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    slot,
                    cfg.n_layer,
                    MoeFastPath::Off,
                );
                run_rows_sequence(&off_shared, &cfg, &prompt, decode[0], &vprefix, &drafts)
            };
            check_rows_pair(
                &label,
                &cfg,
                cfg.n_layer,
                &on,
                &off,
                prompt.len(),
                vprefix.len(),
                drafts.len(),
                true,
            );
        }
    }

    #[test]
    fn moe_gpu_batch_rows_all_raw_cases_bit_exact() {
        if skip("moe_gpu_batch_rows_all_raw_cases_bit_exact") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = prompt_tokens(32);
        let decode = decode_tokens(1);
        let vprefix = prompt_tokens(6);
        let drafts = decode_tokens(8);
        let int8_tags = [
            "raw-mixed-q4k-q6k",
            "raw-q4k",
            "raw-q8_0",
            "raw-q1_0",
            "raw-iq2_s",
            "raw-iq4_nl",
        ];
        let fmt = GpuWeightFormat::F16;
        for (tag, gate, down, e, ffe) in RAW_CASES {
            let (gguf, cfg, storage) = raw_fixture(tag, gate, down, e, ffe);
            let slot = ExpertSlotLayout::from_storage(&cfg, storage)
                .unwrap()
                .slot_bytes;
            let kvs: &[KvCacheType] = if int8_tags.contains(&tag) {
                &[KvCacheType::F16, KvCacheType::Int8]
            } else {
                &[KvCacheType::F16]
            };
            for &kv in kvs {
                let label = format!("{tag} {kv:?} 1slot");
                let on_shared = build_shared(
                    &gguf,
                    &cfg,
                    fmt,
                    storage,
                    kv,
                    slot,
                    cfg.n_layer,
                    MoeFastPath::Off,
                );
                let on = run_rows_sequence(&on_shared, &cfg, &prompt, decode[0], &vprefix, &drafts);
                let off = {
                    let _off = TestMoeMultiRowOff::set();
                    let off_shared = build_shared(
                        &gguf,
                        &cfg,
                        fmt,
                        storage,
                        kv,
                        slot,
                        cfg.n_layer,
                        MoeFastPath::Off,
                    );
                    run_rows_sequence(&off_shared, &cfg, &prompt, decode[0], &vprefix, &drafts)
                };
                check_rows_pair(
                    &label,
                    &cfg,
                    cfg.n_layer,
                    &on,
                    &off,
                    prompt.len(),
                    vprefix.len(),
                    drafts.len(),
                    true,
                );
            }
        }
    }

    #[derive(Debug, Clone)]
    struct CompleteRun {
        warm: Vec<f32>,
        warm_ctr: BatchCtr,
        second: Vec<f32>,
        second_ctr: BatchCtr,
        second_fast: FastCtr,
        vpre: Vec<f32>,
        vpre_ctr: BatchCtr,
        vpre_fast: FastCtr,
        verify: Vec<f32>,
        verify_ctr: BatchCtr,
        verify_fast: FastCtr,
        cache: MoeCacheStats,
    }

    fn run_complete_fast_flow(
        shared: &Arc<GpuShared>,
        cfg: &ModelConfig,
        warm_prompt: &[u32],
        prompt: &[u32],
        vprefix: &[u32],
        drafts: &[u32],
    ) -> CompleteRun {
        let p0 = shared.moe_perf_stats().unwrap();
        let mut warm_runner = shared.create_runner(0).unwrap();
        let warm = warm_runner
            .prefill_tokens(warm_prompt, 0, true)
            .unwrap()
            .expect("warmup prefill logits")
            .to_vec();
        let p1 = shared.moe_perf_stats().unwrap();
        assert!(
            shared.moe.as_ref().unwrap().fast_ready(),
            "complete aligned plan must be fast_ready after warmup"
        );
        let mut r = shared.create_runner(0).unwrap();
        let second = r
            .prefill_tokens(prompt, 0, true)
            .unwrap()
            .expect("fast prefill logits")
            .to_vec();
        let p2 = shared.moe_perf_stats().unwrap();
        let mut vr = shared.create_runner(0).unwrap();
        let vpre = vr
            .prefill_tokens(vprefix, 0, true)
            .unwrap()
            .expect("fast verify prefix logits")
            .to_vec();
        let p3 = shared.moe_perf_stats().unwrap();
        let verify = vr.verify_tokens(drafts, vprefix.len()).unwrap();
        let p4 = shared.moe_perf_stats().unwrap();
        assert_eq!(verify.len(), drafts.len() * cfg.n_vocab);
        let cache = shared.moe_cache_stats().unwrap();
        CompleteRun {
            warm,
            warm_ctr: batch_delta(&p0, &p1),
            second,
            second_ctr: batch_delta(&p1, &p2),
            second_fast: fast_delta(&p1, &p2),
            vpre,
            vpre_ctr: batch_delta(&p2, &p3),
            vpre_fast: fast_delta(&p2, &p3),
            verify,
            verify_ctr: batch_delta(&p3, &p4),
            verify_fast: fast_delta(&p3, &p4),
            cache,
        }
    }

    #[test]
    fn moe_gpu_batch_rows_mixed_partial_pinned_and_fast_batch() {
        if skip("moe_gpu_batch_rows_mixed_partial_pinned_and_fast_batch") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let storage = ExpertStorageMode::Packed(fmt);
        let prompt = prompt_tokens(32);
        let decode = decode_tokens(1);
        let vprefix = prompt_tokens(6);
        let drafts = decode_tokens(8);

        // (a) 2C-1 partial pinned mixed path L=3, E=8, P=2, D=2 Auto:
        // pinned prefix stays fast, legacy suffix uses rows.
        let mut spec3 = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec3.n_layer = 3;
        let (gguf3, cfg3) = write_tiny_moe_model_in_memory("rows-pinned", &spec3);
        let gguf3 = Arc::new(gguf3);
        let slot3 = ExpertSlotLayout::new(&cfg3, fmt).unwrap().slot_bytes;
        let budget3 = (2 * cfg3.n_expert as u64 + 2) * slot3;
        let on_shared = build_shared(
            &gguf3,
            &cfg3,
            fmt,
            storage,
            KvCacheType::F16,
            budget3,
            3,
            MoeFastPath::Auto,
        );
        {
            let moe = on_shared.moe.as_ref().unwrap();
            assert!(moe.plan.is_partial_pinned());
            assert_eq!(moe.plan.pinned_layers, 2);
            assert_eq!(moe.plan.pinned_slots as u64, 2 * cfg3.n_expert as u64);
            assert_eq!(moe.plan.dynamic_slots() as u64, 2);
            assert_eq!(moe.plan.total_slots as u64, 18);
            assert_eq!(moe.legacy_wave_cap(), 2);
            assert!(moe.pinned_ready());
            assert_eq!(moe.fast_prefix_layers(&cfg3), 2);
            assert!(!moe.fast_ready());
        }
        let on = run_rows_sequence(&on_shared, &cfg3, &prompt, decode[0], &vprefix, &drafts);
        let off = {
            let _off = TestMoeMultiRowOff::set();
            let off_shared = build_shared(
                &gguf3,
                &cfg3,
                fmt,
                storage,
                KvCacheType::F16,
                budget3,
                3,
                MoeFastPath::Auto,
            );
            run_rows_sequence(&off_shared, &cfg3, &prompt, decode[0], &vprefix, &drafts)
        };
        check_rows_pair(
            "pinned partial Auto L=3 P=2 D=2",
            &cfg3,
            1,
            &on,
            &off,
            prompt.len(),
            vprefix.len(),
            drafts.len(),
            true,
        );
        // Fast prefix counters keep their exact mixed-call pattern and are
        // identical with rows on/off.
        let pinned_fast = FastCtr {
            calls: 1,
            layers: 2,
            submits: 1,
        };
        assert_eq!(on.pre_fast, pinned_fast, "pinned prefill fast counters");
        assert_eq!(on.dec_fast, pinned_fast, "pinned decode fast counters");
        assert_eq!(
            on.vpre_fast, pinned_fast,
            "pinned verify-prefix fast counters"
        );
        for (i, fast) in on.verify_fast.iter().enumerate() {
            assert_eq!(
                *fast,
                pinned_fast,
                "pinned verify rows={} fast counters",
                i + 1
            );
        }
        assert_eq!(
            on.pre_router, 1,
            "32-token prefill runs the single legacy suffix layer once"
        );
        assert_eq!(on.pre_ctr.pairs, 32 * cfg3.n_expert_used as u64);
        assert!(
            on.pre_ctr.passes < on.pre_ctr.pairs,
            "legacy suffix saved passes"
        );
        assert_eq!(off.pre_ctr.groups, on.pre_ctr.groups);

        // (b) Off fallback on the same fixture/budget: equal-split plan, all
        // three layers legacy, rows still bit-exact and save passes.
        let off_on = build_shared(
            &gguf3,
            &cfg3,
            fmt,
            storage,
            KvCacheType::F16,
            budget3,
            3,
            MoeFastPath::Off,
        );
        {
            let moe = off_on.moe.as_ref().unwrap();
            assert!(!moe.plan.is_partial_pinned());
            assert_eq!(moe.plan.pinned_layers, 0);
            assert_eq!(moe.plan.total_slots as u64, 18);
            assert_eq!(moe.legacy_wave_cap(), 18);
        }
        let off_rows_on = run_rows_sequence(&off_on, &cfg3, &prompt, decode[0], &vprefix, &drafts);
        let off_rows_off = {
            let _off = TestMoeMultiRowOff::set();
            let shared = build_shared(
                &gguf3,
                &cfg3,
                fmt,
                storage,
                KvCacheType::F16,
                budget3,
                3,
                MoeFastPath::Off,
            );
            run_rows_sequence(&shared, &cfg3, &prompt, decode[0], &vprefix, &drafts)
        };
        check_rows_pair(
            "Off fallback L=3",
            &cfg3,
            3,
            &off_rows_on,
            &off_rows_off,
            prompt.len(),
            vprefix.len(),
            drafts.len(),
            false,
        );
        for run in [&off_rows_on, &off_rows_off] {
            assert_eq!(
                run.pre_fast, ZERO_FAST,
                "Off prefill must not use fast path"
            );
            assert_eq!(run.dec_fast, ZERO_FAST, "Off decode must not use fast path");
            assert_eq!(run.vpre_fast, ZERO_FAST);
            for fast in &run.verify_fast {
                assert_eq!(*fast, ZERO_FAST);
            }
            assert_eq!(run.pre_ctr.pairs, 3 * 32 * cfg3.n_expert_used as u64);
        }

        // (c) Complete-cache Auto fast batch (L=2, full budget): warmup fills
        // the aligned cache via legacy rows; subsequent prefill and verify
        // calls run moe_batch_fast and leave batch_* untouched.
        let spec2 = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf2, cfg2) = write_tiny_moe_model_in_memory("rows-fast-batch", &spec2);
        let gguf2 = Arc::new(gguf2);
        let slot2 = ExpertSlotLayout::new(&cfg2, fmt).unwrap().slot_bytes;
        let keys2 = (cfg2.n_layer * cfg2.n_expert) as u64;
        let complete_budget = keys2 * slot2;
        let warm_prompt = prompt_tokens(40);
        let on_complete = build_shared(
            &gguf2,
            &cfg2,
            fmt,
            storage,
            KvCacheType::F16,
            complete_budget,
            cfg2.n_layer,
            MoeFastPath::Auto,
        );
        let on_complete_run = run_complete_fast_flow(
            &on_complete,
            &cfg2,
            &warm_prompt,
            &prompt,
            &vprefix,
            &drafts,
        );
        let off_complete_run = {
            let _off = TestMoeMultiRowOff::set();
            let off_complete = build_shared(
                &gguf2,
                &cfg2,
                fmt,
                storage,
                KvCacheType::F16,
                complete_budget,
                cfg2.n_layer,
                MoeFastPath::Auto,
            );
            run_complete_fast_flow(
                &off_complete,
                &cfg2,
                &warm_prompt,
                &prompt,
                &vprefix,
                &drafts,
            )
        };
        let l2 = cfg2.n_layer as u64;
        assert_bits_eq(
            &on_complete_run.warm,
            &off_complete_run.warm,
            "complete Auto warmup prefill",
        );
        assert_eq!(
            on_complete_run.warm_ctr.groups,
            off_complete_run.warm_ctr.groups
        );
        assert_eq!(
            on_complete_run.warm_ctr.pairs,
            off_complete_run.warm_ctr.pairs
        );
        // The 40-token warmup splits into 32 + 8 chunks: the first chunk fills
        // the complete aligned cache via legacy rows, and the trailing chunk
        // already takes moe_batch_fast, so only the 32-token chunk is counted.
        assert_eq!(
            on_complete_run.warm_ctr.pairs,
            l2 * 32 * cfg2.n_expert_used as u64
        );
        assert_eq!(
            off_complete_run.warm_ctr.passes,
            off_complete_run.warm_ctr.pairs
        );
        assert!(on_complete_run.warm_ctr.passes < on_complete_run.warm_ctr.pairs);
        for run in [&on_complete_run, &off_complete_run] {
            assert_eq!(run.second_ctr, ZERO_BATCH, "fast prefill batch_* delta");
            assert_eq!(run.vpre_ctr, ZERO_BATCH, "fast verify-prefix batch_* delta");
            assert_eq!(run.verify_ctr, ZERO_BATCH, "fast verify batch_* delta");
            assert_eq!(
                run.second_fast,
                FastCtr {
                    calls: 1,
                    layers: l2,
                    submits: 1,
                },
                "fast prefill counters"
            );
            assert_eq!(
                run.vpre_fast,
                FastCtr {
                    calls: 1,
                    layers: l2,
                    submits: 1,
                },
                "fast verify-prefix counters"
            );
            assert_eq!(
                run.verify_fast,
                FastCtr {
                    calls: 1,
                    layers: l2,
                    submits: 1,
                },
                "fast verify counters"
            );
            assert_eq!(run.cache.uploads, run.cache.misses);
            assert_eq!(run.cache.evictions, 0, "complete cache evicted");
            assert_eq!(run.cache.resident as u64, keys2);
            assert!(run.cache.poisoned.is_none());
        }
        assert_bits_eq(
            &on_complete_run.second,
            &off_complete_run.second,
            "complete Auto fast prefill",
        );
        assert_bits_eq(
            &on_complete_run.vpre,
            &off_complete_run.vpre,
            "complete Auto fast verify prefix",
        );
        assert_bits_eq(
            &on_complete_run.verify,
            &off_complete_run.verify,
            "complete Auto fast verify",
        );
    }

    fn batch_prefill_sequence(
        shared: &Arc<GpuShared>,
        prompt: &[u32],
        decode_tok: u32,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        BatchCtr,
        BatchCtr,
        u64,
        u64,
        MoeCacheStats,
    ) {
        let mut runner = shared.create_runner(0).unwrap();
        let p0 = shared.moe_perf_stats().unwrap();
        let pre = runner
            .prefill_tokens(prompt, 0, true)
            .unwrap()
            .expect("prefill logits")
            .to_vec();
        let p1 = shared.moe_perf_stats().unwrap();
        let pre_ctr = batch_delta(&p0, &p1);
        let pre_waves = p1.wave_submits - p0.wave_submits;
        let dec = runner
            .forward_token(decode_tok, prompt.len())
            .unwrap()
            .to_vec();
        let p2 = shared.moe_perf_stats().unwrap();
        let dec_ctr = batch_delta(&p1, &p2);
        let dec_waves = p2.wave_submits - p1.wave_submits;
        let cache = shared.moe_cache_stats().unwrap();
        (pre, dec, pre_ctr, dec_ctr, pre_waves, dec_waves, cache)
    }

    #[test]
    fn moe_gpu_batch_rows_chunked_multishard_multiwave_poison_snapshot() {
        if skip("moe_gpu_batch_rows_chunked_multishard_multiwave_poison_snapshot") {
            return;
        }
        let _serial = GPU_MOE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let fmt = GpuWeightFormat::F16;
        let storage = ExpertStorageMode::Packed(fmt);
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (gguf, cfg) = write_tiny_moe_model_in_memory("rows-ops", &spec);
        let gguf = Arc::new(gguf);
        let slot = ExpertSlotLayout::new(&cfg, fmt).unwrap().slot_bytes;
        let l = cfg.n_layer as u64;
        let topk = cfg.n_expert_used.min(cfg.n_expert) as u64;

        // (a) Chunked prefill 32+8 on a 1-slot cache (chunks 32 and 8):
        // bit-exact outputs, exact pair counter, saved passes, evictions.
        let prompt40 = prompt_tokens(40);
        let on_shared = build_shared(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            slot,
            cfg.n_layer,
            MoeFastPath::Off,
        );
        let mut r_on = on_shared.create_runner(0).unwrap();
        let p0 = on_shared.moe_perf_stats().unwrap();
        let pre_on = r_on
            .prefill_tokens(&prompt40, 0, true)
            .unwrap()
            .unwrap()
            .to_vec();
        let p1 = on_shared.moe_perf_stats().unwrap();
        let ctr_on = batch_delta(&p0, &p1);
        assert_eq!(ctr_on.pairs, l * 40 * topk, "chunked prefill pairs");
        assert!(ctr_on.passes < ctr_on.pairs, "chunked prefill saved passes");
        assert_eq!(r_on.position(), 40);
        let (pre_off, ctr_off) = {
            let _off = TestMoeMultiRowOff::set();
            let off_shared = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                slot,
                cfg.n_layer,
                MoeFastPath::Off,
            );
            let mut r = off_shared.create_runner(0).unwrap();
            let q0 = off_shared.moe_perf_stats().unwrap();
            let pre = r
                .prefill_tokens(&prompt40, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let q1 = off_shared.moe_perf_stats().unwrap();
            (pre, batch_delta(&q0, &q1))
        };
        assert_bits_eq(&pre_on, &pre_off, "chunked prefill 32+8 rows bit-exact");
        assert_eq!(ctr_off.groups, ctr_on.groups, "chunked groups");
        assert_eq!(ctr_off.pairs, ctr_on.pairs, "chunked pairs");
        assert_eq!(ctr_off.passes, ctr_off.pairs, "chunked rows-off passes");
        let st = on_shared.moe_cache_stats().unwrap();
        assert!(
            st.evictions > 0 && st.uploads == st.misses && st.poisoned.is_none(),
            "{st:?}"
        );

        // (b) Forced multishard pool + wave cap 2: groups are split across
        // waves; wave boundaries and outputs are identical for rows on/off.
        let prompt = prompt_tokens(32);
        let decode = decode_tokens(1);
        let on_ms = {
            let _shard = TestMoeShardCapOverride::set(2);
            let _wave = TestWaveCapOverride::set(2);
            build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                full_budget(),
                cfg.n_layer,
                MoeFastPath::Off,
            )
        };
        let (pre_ms_on, dec_ms_on, ctr_ms_on, dec_ctr_on, waves_ms_on, dec_waves_on, st_ms_on) =
            batch_prefill_sequence(&on_ms, &prompt, decode[0]);
        assert!(st_ms_on.shards > 1, "expected multishard: {st_ms_on:?}");
        assert!(st_ms_on.uploads == st_ms_on.misses);
        assert!(
            st_ms_on.evictions == 0,
            "full multishard cache: {st_ms_on:?}"
        );
        assert_eq!(ctr_ms_on.pairs, l * 32 * topk);
        assert!(ctr_ms_on.passes < ctr_ms_on.pairs);
        assert_eq!(dec_ctr_on, ZERO_BATCH, "solo decode batch_*");
        assert_eq!(dec_waves_on, l, "solo decode one wave per layer");
        assert!(waves_ms_on >= l, "prefill waves {waves_ms_on} < layers {l}");
        if ctr_ms_on.groups > 2 * l {
            assert!(
                waves_ms_on > l,
                "wave cap 2 must split {} groups across > {l} waves, got {waves_ms_on}",
                ctr_ms_on.groups
            );
        }
        let (pre_ms_off, dec_ms_off, ctr_ms_off, waves_ms_off, st_ms_off) = {
            let _off = TestMoeMultiRowOff::set();
            let _shard = TestMoeShardCapOverride::set(2);
            let _wave = TestWaveCapOverride::set(2);
            let off = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                full_budget(),
                cfg.n_layer,
                MoeFastPath::Off,
            );
            let (pre, dec, pre_ctr, dec_ctr, pre_waves, dec_waves, cache) =
                batch_prefill_sequence(&off, &prompt, decode[0]);
            assert_eq!(dec_ctr, ZERO_BATCH);
            assert_eq!(dec_waves, l);
            (pre, dec, pre_ctr, pre_waves, cache)
        };
        assert_bits_eq(
            &pre_ms_on,
            &pre_ms_off,
            "multishard multiwave prefill rows bit-exact",
        );
        assert_bits_eq(
            &dec_ms_on,
            &dec_ms_off,
            "multishard multiwave decode rows bit-exact",
        );
        assert_eq!(ctr_ms_off.groups, ctr_ms_on.groups, "multiwave groups");
        assert_eq!(ctr_ms_off.pairs, ctr_ms_on.pairs, "multiwave pairs");
        assert_eq!(
            ctr_ms_off.passes, ctr_ms_off.pairs,
            "multiwave rows-off passes"
        );
        assert_eq!(
            waves_ms_off, waves_ms_on,
            "row dispatch changed wave splits"
        );
        assert_eq!(
            st_ms_off, st_ms_on,
            "row dispatch changed shard cache stats"
        );

        // (c) Int8 KV snapshot/restore: rows-on prefill + snapshot restore is
        // bit-exact with the original runner and with rows-off.
        let snap_on = build_shared(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::Int8,
            full_budget(),
            cfg.n_layer,
            MoeFastPath::Off,
        );
        let mut r0 = snap_on.create_runner(0).unwrap();
        let s0 = snap_on.moe_perf_stats().unwrap();
        let snap_pre = r0
            .prefill_tokens(&prompt, 0, true)
            .unwrap()
            .unwrap()
            .to_vec();
        let s1 = snap_on.moe_perf_stats().unwrap();
        let snap_ctr = batch_delta(&s0, &s1);
        assert_eq!(snap_ctr.pairs, l * 32 * topk);
        assert!(snap_ctr.passes < snap_ctr.pairs);
        let snap = r0.snapshot_kv_prefix(prompt.len()).unwrap();
        assert!(!snap.is_empty());
        let mut r1 = snap_on.create_runner(0).unwrap();
        r1.restore_kv_prefix(prompt.len(), &snap).unwrap();
        assert_eq!(r1.position(), prompt.len());
        let next = decode[0];
        let dec_r0 = r0.forward_token(next, prompt.len()).unwrap().to_vec();
        let dec_r1 = r1.forward_token(next, prompt.len()).unwrap().to_vec();
        assert_bits_eq(&dec_r0, &dec_r1, "int8 snapshot restore decode");
        let (snap_pre_off, snap_dec_off) = {
            let _off = TestMoeMultiRowOff::set();
            let off = build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::Int8,
                full_budget(),
                cfg.n_layer,
                MoeFastPath::Off,
            );
            let mut r = off.create_runner(0).unwrap();
            let pre = r
                .prefill_tokens(&prompt, 0, true)
                .unwrap()
                .unwrap()
                .to_vec();
            let dec = r.forward_token(next, prompt.len()).unwrap().to_vec();
            (pre, dec)
        };
        assert_bits_eq(
            &snap_pre,
            &snap_pre_off,
            "int8 snapshot prefill rows bit-exact",
        );
        assert_bits_eq(
            &dec_r0,
            &snap_dec_off,
            "int8 snapshot decode rows bit-exact",
        );
        let snap_st = snap_on.moe_cache_stats().unwrap();
        assert_eq!(snap_st.uploads, snap_st.misses);
        assert!(snap_st.poisoned.is_none());

        // (d) Injected fail_before_compute_submit on rows-on batch waves:
        // first wave counted after submit; failing wave adds no batch_*,
        // poison + position + fail-closed semantics hold.
        let single = build_shared(
            &gguf,
            &cfg,
            fmt,
            storage,
            KvCacheType::F16,
            full_budget(),
            cfg.n_layer,
            MoeFastPath::Off,
        );
        assert!(single.set_test_moe_fail_before_compute_submit(Some(
            "injected rows pre-compute error".into()
        )));
        let mut sr = single.create_runner(0).unwrap();
        let before = single.moe_perf_stats().unwrap();
        let err = sr.prefill_tokens(&prompt, 0, true).unwrap_err().to_string();
        assert!(err.contains("injected rows pre-compute error"), "{err}");
        assert_eq!(sr.position(), 0, "failed prefill advanced position");
        let after = single.moe_perf_stats().unwrap();
        assert_eq!(
            batch_delta(&before, &after),
            ZERO_BATCH,
            "failed wave must not count batch_*"
        );
        assert_eq!(after.wave_submits, before.wave_submits);
        assert_eq!(after.ffn_submits, before.ffn_submits);
        let st_single = single.moe_cache_stats().unwrap();
        assert!(
            st_single
                .poisoned
                .as_deref()
                .is_some_and(|m| m.contains("injected rows pre-compute error")),
            "{st_single:?}"
        );
        assert_eq!(st_single.uploads, st_single.misses);
        assert!(st_single.uploads >= 1);
        let kv_before = sr.snapshot_kv_prefix(1).unwrap();
        assert!(sr
            .forward_token(3, 0)
            .unwrap_err()
            .to_string()
            .contains("poisoned"));
        assert_eq!(sr.position(), 0);
        assert_eq!(sr.snapshot_kv_prefix(1).unwrap(), kv_before);
        assert_eq!(
            single.moe_perf_stats().unwrap(),
            after,
            "fail-closed call changed counters"
        );

        // Two-wave failure (wave cap 1): the first submitted wave's batch
        // counters are kept exactly; the failing second wave is not counted.
        let later = {
            let _wave = TestWaveCapOverride::set(1);
            build_shared(
                &gguf,
                &cfg,
                fmt,
                storage,
                KvCacheType::F16,
                full_budget(),
                cfg.n_layer,
                MoeFastPath::Off,
            )
        };
        assert!(later.set_test_moe_fail_before_compute_submit_after(
            1,
            "injected rows second-wave error".into(),
        ));
        let mut lr = later.create_runner(0).unwrap();
        let err = lr.prefill_tokens(&prompt, 0, true).unwrap_err().to_string();
        assert!(err.contains("injected rows second-wave error"), "{err}");
        assert_eq!(lr.position(), 0);
        let lperf = later.moe_perf_stats().unwrap();
        assert_eq!(lperf.wave_submits, 1, "{lperf:?}");
        assert_eq!(lperf.ffn_submits, 1, "{lperf:?}");
        assert_eq!(
            batch_ctr(&lperf),
            BatchCtr {
                groups: 1,
                pairs: lperf.batch_pairs,
                passes: u64::from(moe_row_tiles(lperf.batch_pairs as u32)),
            },
            "first wave must be counted exactly once: {lperf:?}"
        );
        assert!(lperf.batch_pairs >= 1, "{lperf:?}");
        let lst = later.moe_cache_stats().unwrap();
        assert!(
            lst.poisoned
                .as_deref()
                .is_some_and(|m| m.contains("injected rows second-wave error")),
            "{lst:?}"
        );
        assert_eq!(lst.uploads, lst.misses);

        // (e) Hybrid solo regression: GPU suffix runner has no batch bind
        // groups; forward_from_hidden prefill/decode stay bit-exact and never
        // contribute batch_* counters.
        let mut hspec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        hspec.n_layer = 2;
        let (hgguf, hcfg) = write_tiny_moe_model_in_memory("rows-hybrid", &hspec);
        let hgguf = Arc::new(hgguf);
        let hprompt = prompt_tokens(6);
        let hdecode = decode_tokens(4);
        let run_hybrid = |off: bool| -> (Vec<f32>, Vec<Vec<f32>>, BatchCtr, FastCtr) {
            let _guard = off.then(TestMoeMultiRowOff::set);
            let shared = Arc::new(
                GpuShared::new(
                    &hgguf,
                    hcfg.clone(),
                    64,
                    fmt,
                    1,
                    KvCacheType::F16,
                    1,
                    None,
                    0x2c2c_8888_0000_0001,
                    full_budget(),
                    Some(storage),
                    MoeFastPath::Off,
                )
                .unwrap(),
            );
            let probe = shared.create_runner(0).unwrap();
            assert!(
                probe.moe.as_ref().unwrap().batch_bgs.is_empty(),
                "hybrid runner must not have batch bind groups"
            );
            drop(probe);
            let mut cpu =
                Runner::new(Arc::clone(&hgguf), hcfg.clone(), 64, KvCacheType::F16).unwrap();
            let mut gpu = shared.create_runner(0).unwrap();
            assert_eq!(gpu.first_layer(), 1);
            let p0 = shared.moe_perf_stats().unwrap();
            let mut pre = Vec::new();
            for (pos, &tok) in hprompt.iter().enumerate() {
                let hidden = cpu.forward_prefix_hidden(tok, pos, 1).unwrap();
                let want = pos + 1 == hprompt.len();
                if let Some(out) = gpu.forward_from_hidden(&hidden, pos, want).unwrap() {
                    pre = out.to_vec();
                }
            }
            let mut dec = Vec::new();
            for (i, &tok) in hdecode.iter().enumerate() {
                let pos = hprompt.len() + i;
                let hidden = cpu.forward_prefix_hidden(tok, pos, 1).unwrap();
                let out = gpu
                    .forward_from_hidden(&hidden, pos, true)
                    .unwrap()
                    .unwrap()
                    .to_vec();
                dec.push(out);
            }
            let p1 = shared.moe_perf_stats().unwrap();
            (pre, dec, batch_delta(&p0, &p1), fast_delta(&p0, &p1))
        };
        let (hpre_on, hdec_on, hctr_on, hfast_on) = run_hybrid(false);
        let (hpre_off, hdec_off, hctr_off, hfast_off) = run_hybrid(true);
        assert_eq!(hpre_on.len(), hcfg.n_vocab);
        assert_bits_eq(&hpre_on, &hpre_off, "hybrid solo prefill rows bit-exact");
        assert_eq!(hdec_on.len(), hdec_off.len());
        for i in 0..hdecode.len() {
            assert_bits_eq(
                &hdec_on[i],
                &hdec_off[i],
                &format!("hybrid solo decode {i} rows bit-exact"),
            );
        }
        assert_eq!(hctr_on, ZERO_BATCH, "hybrid solo batch_* counters");
        assert_eq!(
            hctr_off, ZERO_BATCH,
            "hybrid solo batch_* counters (rows-off)"
        );
        assert_eq!(hfast_on, ZERO_FAST, "hybrid solo fast_* counters");
        assert_eq!(hfast_off, ZERO_FAST);
    }
}
