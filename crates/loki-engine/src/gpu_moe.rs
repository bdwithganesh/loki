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
use std::sync::{mpsc, Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgufFile;

use crate::config::{GpuWeightFormat, ModelConfig};
use crate::moe::{plan_layer_routes, MoeLayerRoutes};
#[cfg(test)]
use crate::moe_cache::ExpertSlotLayout;
use crate::moe_cache::{
    expert_tensors, pack_expert, plan_expert_cache, ExpertCache, MoeCachePlan, MoeCacheStats,
    MoePoolLimits,
};
use crate::EngineError;

use super::{
    make_pipeline, BatchState, GpuRunner, GpuShared, ReadbackUnmap, BATCH_MAX, VERIFY_MAX,
};

/// Maximum expert groups dispatched in one uniform-arena wave, in addition to
/// the per-device uniform-buffer binding capacity limit.
pub(crate) const MOE_WAVE_GROUP_CAP: usize = crate::planner::MOE_WAVE_GROUP_CAP;
/// Uniform parameter block size for every MoE kernel (16 u32 words).
pub(crate) const MOE_PARAM_BYTES: usize = 64;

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

pub(crate) struct MoePipelines {
    pub gate_up: wgpu::ComputePipeline,
    pub down: wgpu::ComputePipeline,
    pub combine: wgpu::ComputePipeline,
}

pub(crate) struct MoeCacheState {
    pub experts: ExpertCache,
    pub pack_scratch: Vec<u8>,
    pub poisoned: Option<String>,
    #[cfg(test)]
    test_fail_pack: Option<String>,
}

/// Shared MoE state: sharded expert pool, LRU cache, pipelines and source mmap.
pub(crate) struct GpuMoe {
    pub bgl: wgpu::BindGroupLayout,
    pub _layout: wgpu::PipelineLayout,
    pub pipelines: MoePipelines,
    pub shards: Vec<wgpu::Buffer>,
    pub plan: MoeCachePlan,
    pub source: Arc<GgufFile>,
    pub state: Mutex<MoeCacheState>,
    pub first_layer: usize,
    pub gpu_layers: usize,
    pub wave_cap: usize,
    #[allow(dead_code)]
    pub wave_cap_uniform: usize,
    pub param_stride: usize,
    pub max_wave_params: usize,
}

impl GpuMoe {
    pub(crate) fn new(
        device: &wgpu::Device,
        cfg: &ModelConfig,
        weight_format: GpuWeightFormat,
        gpu_layers: usize,
        cache_budget_bytes: u64,
        source: Arc<GgufFile>,
    ) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 5 {
            return Err(format!(
                "GPU MoE kernels need 5 storage buffers per shader stage, device supports {}",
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
                let slot_bytes = ExpertSlotLayout::new(cfg, weight_format)?.slot_bytes;
                let cap_bytes = forced_cap.saturating_mul(slot_bytes);
                limits.max_buffer_size = limits.max_buffer_size.min(cap_bytes);
                limits.max_storage_binding_size = limits.max_storage_binding_size.min(cap_bytes);
            }
            limits
        };
        #[cfg(not(test))]
        let pool_limits = pool_limits_base;
        let plan = plan_expert_cache(
            cfg,
            weight_format,
            gpu_layers,
            cache_budget_bytes,
            pool_limits,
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
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-moe-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let (gate_up_src, down_src) = match weight_format {
            GpuWeightFormat::F16 => (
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
        let pipelines = MoePipelines {
            gate_up: make_pipeline(device, &layout, "loki-moe-gate-up", gate_up_src),
            down: make_pipeline(device, &layout, "loki-moe-down", down_src),
            combine: make_pipeline(
                device,
                &layout,
                "loki-moe-combine",
                include_str!("shaders/moe_combine.wgsl"),
            ),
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
        let cache = ExpertCache::new(plan.clone());
        Ok(Self {
            bgl,
            _layout: layout,
            pipelines,
            shards,
            plan,
            source,
            state: Mutex::new(MoeCacheState {
                experts: cache,
                pack_scratch: vec![0u8; slot_bytes as usize],
                poisoned: None,
                #[cfg(test)]
                test_fail_pack: None,
            }),
            first_layer,
            gpu_layers,
            wave_cap,
            wave_cap_uniform,
            param_stride,
            max_wave_params,
        })
    }

    pub(crate) fn stats(&self) -> MoeCacheStats {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut stats = state.experts.stats();
        if let Some(err) = &state.poisoned {
            stats.poisoned = Some(err.clone());
        }
        stats
    }

    /// Fail-stop barrier: a poisoned cache must reject MoE work before any GPU
    /// command encoding/queue submission or KV mutation.
    pub(crate) fn ensure_healthy(&self) -> Result<(), EngineError> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(err) = &state.poisoned {
            return Err(EngineError::Inference(format!(
                "MoE expert cache is poisoned (fail-stop): {err}"
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_test_pack_failure(&self, msg: Option<String>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.test_fail_pack = msg;
    }

    #[cfg(test)]
    pub(crate) fn clear_test_pack_failure(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.test_fail_pack = None;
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

/// Per-runner MoE scratch buffers and per-shard bind groups.
pub(crate) struct MoeRunnerState {
    pub route: wgpu::Buffer,
    /// Keepalive handles; bind groups reference these buffers.
    pub _moe_act: wgpu::Buffer,
    pub _moe_tmp: wgpu::Buffer,
    pub params: wgpu::Buffer,
    pub router_staging: wgpu::Buffer,
    pub pairs_cap: u32,
    pub decode_bgs: Vec<wgpu::BindGroup>,
    pub batch_bgs: Vec<wgpu::BindGroup>,
    pub route_scratch: Vec<u32>,
    pub params_scratch: Vec<u8>,
}

impl MoeRunnerState {
    pub(crate) fn new(
        device: &wgpu::Device,
        cfg: &ModelConfig,
        moe: &GpuMoe,
        act: &wgpu::Buffer,
        batch_act: Option<&wgpu::Buffer>,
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
        let route_bytes = pairs_cap_u64 * 3 * 4;
        let moe_act_bytes = pairs_cap_u64 * cfg.n_ff_expert as u64 * 4;
        let moe_tmp_bytes = pairs_cap_u64 * cfg.n_embd as u64 * 4;
        let router_bytes = (BATCH_MAX as u64) * cfg.n_expert as u64 * 4;
        let params_bytes = (moe.param_stride as u64) * (moe.max_wave_params as u64);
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
        let router_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-moe-router-staging"),
            size: router_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
                        ],
                    })
                })
                .collect()
        };
        let decode_bgs = make_bgs(act);
        let batch_bgs = match batch_act {
            Some(buf) => make_bgs(buf),
            None => Vec::new(),
        };
        Ok(Self {
            route,
            _moe_act: moe_act,
            _moe_tmp: moe_tmp,
            params,
            router_staging,
            pairs_cap,
            decode_bgs,
            batch_bgs,
            route_scratch: vec![0u32; 3 * pairs_cap as usize],
            params_scratch: vec![0u8; params_bytes as usize],
        })
    }
}

impl GpuShared {
    /// Snapshot of the GPU MoE expert-cache statistics, if this engine runs
    /// GPU MoE. Includes a `poisoned` error message after a pack failure.
    pub(crate) fn moe_cache_stats(&self) -> Option<MoeCacheStats> {
        self.moe.as_ref().map(|moe| moe.stats())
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
        let wave_cap = shared_moe.wave_cap.max(1);
        let layout = shared_moe.plan.layout;
        let stride = shared_moe.param_stride;
        let mut g0 = 0usize;
        while g0 < routes.groups.len() {
            let g1 = (g0 + wave_cap).min(routes.groups.len());
            let wave = &routes.groups[g0..g1];
            let is_last = g1 == routes.groups.len();
            let gcount = wave.len();
            let base_key = (layer_idx as u32)
                .checked_mul(n_expert as u32)
                .ok_or_else(|| EngineError::Inference("MoE expert key overflow".into()))?;
            let mut cache_state = shared_moe
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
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
            let keys: Vec<u32> = wave
                .iter()
                .map(|g| base_key.checked_add(g.expert).unwrap_or(u32::MAX))
                .collect();
            let (slots, misses) = match cache_state.experts.acquire_wave(&keys) {
                Ok(v) => v,
                Err(err) => {
                    cache_state.poisoned = Some(err.clone());
                    return Err(EngineError::Inference(format!(
                        "MoE expert cache error: {err}"
                    )));
                }
            };
            let source_layer = shared_moe.first_layer + layer_idx;
            for miss in &misses {
                let expert = (miss.key % n_expert as u32) as usize;
                let pack_result = (|| -> Result<(), EngineError> {
                    let tensors = expert_tensors(&shared_moe.source, source_layer)?;
                    pack_expert(
                        cfg,
                        shared.weight_format,
                        &layout,
                        expert,
                        &tensors,
                        &mut cache_state.pack_scratch,
                    )
                })();
                if let Err(err) = pack_result {
                    let msg = err.to_string();
                    cache_state.poisoned =
                        Some(format!("pack layer {source_layer} expert {expert}: {msg}"));
                    return Err(EngineError::Inference(format!(
                        "MoE expert pack failed (layer {source_layer} expert {expert}): {msg}"
                    )));
                }
                let shard = shared_moe.shards.get(miss.shard as usize).ok_or_else(|| {
                    EngineError::Inference(format!("MoE shard {} missing", miss.shard))
                })?;
                shared.queue.write_buffer(
                    shard,
                    u64::from(miss.local) * layout.slot_bytes,
                    &cache_state.pack_scratch,
                );
                cache_state.experts.note_upload(layout.slot_bytes);
            }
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
                let gu = MoeGateUpParams::new(
                    ffe as u32,
                    e as u32,
                    in_off,
                    gate_off,
                    up_off,
                    group.pair_start,
                    group.pair_len,
                );
                let gu_off = 2 * j * stride;
                arena[gu_off..gu_off + MOE_PARAM_BYTES].copy_from_slice(bytemuck::bytes_of(&gu));
                let dn = MoeDownParams::new(
                    e as u32,
                    ffe as u32,
                    down_off,
                    group.pair_start,
                    group.pair_len,
                );
                let dn_off = (2 * j + 1) * stride;
                arena[dn_off..dn_off + MOE_PARAM_BYTES].copy_from_slice(bytemuck::bytes_of(&dn));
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
                arena[cb_off..cb_off + MOE_PARAM_BYTES].copy_from_slice(bytemuck::bytes_of(&cb));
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
            let (gu_gx, gu_gy) = super::row_grid(ffe);
            let (dn_gx, dn_gy) = super::row_grid(e);
            for (j, group) in wave.iter().enumerate() {
                let shard = slots[j].shard as usize;
                let bg = &bgs[shard];
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-gate-up"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.gate_up);
                    pass.set_bind_group(0, bg, &[(2 * j * stride) as u32]);
                    pass.dispatch_workgroups(gu_gx.max(1), gu_gy.max(1), group.pair_len.max(1));
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("loki-moe-down"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&shared_moe.pipelines.down);
                    pass.set_bind_group(0, bg, &[((2 * j + 1) * stride) as u32]);
                    pass.dispatch_workgroups(dn_gx.max(1), dn_gy.max(1), group.pair_len.max(1));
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
            g0 = g1;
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
        shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?
            .ensure_healthy()?;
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
                            Self::encode_step(&mut encoder, &shared, embed);
                        }
                    }
                    for step in &self.pre_steps {
                        Self::encode_step(&mut encoder, &shared, step);
                    }
                } else if let Some(post) = self.post_steps.get(idx - 1) {
                    Self::encode_step(&mut encoder, &shared, post);
                }
                for step in &self.layer_steps[idx] {
                    Self::encode_step(&mut encoder, &shared, step);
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
            let logits = self.read_moe_router_logits(1)?;
            let routes = plan_layer_routes(&logits, 1, n_expert, topk);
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
                Self::encode_step(&mut encoder, &shared, post);
            }
            if need_logits {
                for step in &self.out_steps {
                    Self::encode_step(&mut encoder, &shared, step);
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
        shared
            .moe
            .as_ref()
            .ok_or_else(|| EngineError::Inference("GPU MoE shared state missing".into()))?
            .ensure_healthy()?;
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
            let logits = self.read_moe_router_logits(b)?;
            let routes = plan_layer_routes(&logits, b, n_expert, topk);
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
                    Self::encode_step(&mut encoder, &shared, step);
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
            assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 3);
            assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 2);
        }
        assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _wave = TestWaveCapOverride::set(2);
            let _shard = TestMoeShardCapOverride::set(5);
            panic!("injected override-scope panic");
        }));
        assert!(panicked.is_err());
        assert_eq!(TEST_WAVE_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
        assert_eq!(TEST_MOE_SHARD_CAP_OVERRIDE.load(Ordering::Relaxed), 0);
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
            )
            .unwrap(),
        )
    }

    pub(super) fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.to_bits() != y.to_bits() {
                panic!(
                    "{what}: logit {i} differs: {x:?} ({:#010x}) vs {y:?} ({:#010x})",
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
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
        let max0 = h_logits
            .iter()
            .zip(a_logits.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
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
            let md = hl
                .iter()
                .zip(al.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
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
            let md = cpu_pre
                .iter()
                .zip(gpu_pre.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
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
                let md = cl
                    .iter()
                    .zip(gl.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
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
            poisoned: None,
        };
        let healthy = serde_json::to_value(&stats).unwrap();
        assert_eq!(healthy["slots"], 3);
        assert_eq!(healthy["shards"], 2);
        assert_eq!(healthy["uploads"], 4);
        assert!(healthy.get("poisoned").is_none());
        let mut bad = stats.clone();
        bad.poisoned = Some("pack failed: boom".into());
        let value = serde_json::to_value(&bad).unwrap();
        assert_eq!(value["poisoned"], "pack failed: boom");
        let round: MoeCacheStats = serde_json::from_value(value).unwrap();
        assert_eq!(round, bad);
        // Omitted `poisoned` deserializes as None (legacy shape).
        let parsed: MoeCacheStats = serde_json::from_value(healthy).unwrap();
        assert_eq!(parsed, stats);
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
        let cpu_max_pre = cpu_f_pre
            .iter()
            .zip(cpu_q_pre.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let max_pre = f_pre
            .iter()
            .zip(q_pre.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let mut max_dec = 0f32;
        let mut greedy_eq = usize::from(greedy_argmax(&f_pre) == greedy_argmax(&q_pre));
        for i in 0..decode.len() {
            max_dec = max_dec.max(
                f_dec[i]
                    .iter()
                    .zip(q_dec[i].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max),
            );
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
        let cpu_q8_max = cpu_sf_pre
            .iter()
            .zip(cpu_sq_pre.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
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
        let mut md = a_pre
            .iter()
            .zip(b_pre.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        for (a, b) in a_dec.iter().zip(b_dec.iter()) {
            md = md.max(
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max),
            );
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
