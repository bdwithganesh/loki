//! GPU-side LRU directory for paged KV / expert caches, built on `wgpu` + WGSL.
//!
//! This is a pure-Rust/WGSL adaptation of the GPU-side LRU cache manager idea from
//! MiniMax-AI/MFlashKV's PureLRU (which is C++/CUDA): a standalone directory that tracks
//! integer keys and physical slot indices on the GPU, keeps hits in place, assigns missed keys
//! to the oldest unreferenced slot, and updates recency in input order.
//!
//! # Semantics
//!
//! * A [`GpuLru`] owns `capacity` physical slots (`1..=MAX_LRU_CAPACITY`) and accepts batches of
//!   up to `max_batch` keys per call. Keys are arbitrary `u32` values; **no sentinel key is
//!   reserved**.
//! * Occupied slots are always exactly `0..occupancy` (reported by [`LruView::occupancy`]).
//!   Remaining slots are free. There is no per-slot valid array to synchronize: a slot `s` holds
//!   a valid key iff `s < occupancy`.
//! * **Hit** (key already pooled): `slot` is the existing slot, `missed == 0`; the key moves to
//!   the most-recently-used (MRU) end of the recency order. Its physical slot never changes.
//! * **Miss with a free slot** (`occupancy < capacity`): the new key takes the fresh slot
//!   `occupancy`, `missed == 1`, `evicted_valid == 0`; it becomes MRU.
//! * **Miss on a full pool**: the new key takes the least-recently-used (LRU) slot, `missed == 1`,
//!   `evicted_valid == 1` and `evicted_key` is the key that previously lived there; the reused
//!   slot becomes MRU. With more misses than free slots in one batch (distinct keys), each miss
//!   evicts the current LRU in turn, so keys loaded earlier in the same batch can be evicted
//!   before the call returns.
//! * Recency is updated sequentially in input order. Keys **within one call must be distinct**
//!   (as in MFlashKV PureLRU); duplicate keys within one call are a precondition violation
//!   (checked with `debug_assert!`).
//! * `access` processes up to `max_batch` keys in a single compute dispatch whose loop bound is a
//!   device-side `u32` count read from a GPU buffer. The host updates keys and count with
//!   `queue.write_buffer`; persistent buffers, bind group, and pipeline are reused across calls.
//!
//! # Replay
//!
//! wgpu 0.20 does not allow resubmitting a `CommandBuffer` (submission consumes it), so there is
//! no literal CUDA-Graph-style recorded launch. The replay equivalent is [`GpuLru::write_keys`] +
//! [`GpuLru::set_count`] + [`GpuLru::run_recorded`] (or [`GpuLru::access_submit`] +
//! [`GpuLru::read_results`]): the same persistent buffers, bind group, and compute pipeline are
//! reused, device inputs are rewritten in place, and only a tiny dispatch encoder is re-created
//! per call. The kernel always reads count/keys on the device, so an upstream GPU kernel writing
//! to [`GpuLru::count_buffer`] or [`GpuLru::keys_buffer`] drives the same dispatch.
//!
//! # Not included
//!
//! Data movement for evicted/loaded pages is out of scope for this directory: callers read
//! `evicted_key` (or inspect results on device via [`GpuLru::results_buffer`]) and stage the
//! actual KV/expert pages separately (see [`crate::page_cache`]).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gpu_headless::read_mapped_buffer;

/// Maximum number of physical slots supported by the single-workgroup kernel.
///
/// The workgroup is 256 threads and each thread holds at most 16 shifted entries in registers
/// (`MAX_LRU_CAPACITY / 256 = 16`).
pub const MAX_LRU_CAPACITY: u32 = 4096;

const WORKGROUP_SIZE: u32 = 256;
const LRU_SHADER: &str = include_str!("shaders/lru_access.wgsl");

const _: () = assert!(MAX_LRU_CAPACITY == WORKGROUP_SIZE * 16);

/// Size in bytes of one [`AccessResult`] entry.
const ACCESS_RESULT_BYTES: u64 = std::mem::size_of::<AccessResult>() as u64;

/// Errors returned by [`GpuLru`] and [`CpuLruRef`].
#[derive(Debug, Error)]
pub enum GpuLruError {
    #[error("LRU capacity must be in 1..={MAX_LRU_CAPACITY} (got {0})")]
    InvalidCapacity(u32),
    #[error("LRU max_batch must be at least 1")]
    InvalidMaxBatch,
    #[error("seed contains {len} keys, exceeding capacity {capacity}")]
    SeedTooLong { len: usize, capacity: u32 },
    #[error("seed contains duplicate key {0} (keys must be distinct)")]
    DuplicateKey(u32),
    #[error("key batch length {len} exceeds max_batch {max_batch}")]
    BatchTooLarge { len: usize, max_batch: u32 },
    #[error("count {count} exceeds max_batch {max_batch}")]
    CountTooLarge { count: u32, max_batch: u32 },
    #[error("count {count} exceeds provided key slice length {provided}")]
    NotEnoughKeys { count: u32, provided: usize },
    #[error("device limits are insufficient for the LRU kernel: {0}")]
    UnsupportedDevice(String),
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// Per-key result written by the LRU kernel (16 bytes, `Pod`).
///
/// Only the first `count` entries of a readback are valid.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct AccessResult {
    /// Physical slot assigned to the key.
    pub slot: u32,
    /// `0` for a hit, `1` for a miss.
    pub missed: u32,
    /// `1` if this miss replaced an existing key in `slot`, `0` otherwise.
    pub evicted_valid: u32,
    /// Key that was evicted from `slot` when `evicted_valid == 1`; `0` otherwise.
    pub evicted_key: u32,
}

impl AccessResult {
    /// Whether the access missed the pool.
    pub fn is_miss(&self) -> bool {
        self.missed != 0
    }

    /// The key evicted by this miss, if any.
    pub fn evicted(&self) -> Option<u32> {
        (self.evicted_valid != 0).then_some(self.evicted_key)
    }
}

/// Host-side view of one [`GpuLru::access`] (or [`GpuLru::run_recorded`]) result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AccessResults {
    /// One entry per processed key, in input order.
    pub results: Vec<AccessResult>,
}

impl AccessResults {
    /// Number of per-key results.
    pub fn len(&self) -> usize {
        self.results.len()
    }

    /// Whether there are no results (e.g. `count == 0`).
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Per-key results in input order.
    pub fn iter(&self) -> std::slice::Iter<'_, AccessResult> {
        self.results.iter()
    }

    /// Assigned slot for every processed key.
    pub fn slots(&self) -> Vec<u32> {
        self.results.iter().map(|r| r.slot).collect()
    }

    /// Miss flag (`true` = miss) for every processed key.
    pub fn missed(&self) -> Vec<bool> {
        self.results.iter().map(|r| r.is_miss()).collect()
    }

    /// Evicted key for every processed key (`None` when nothing was evicted).
    pub fn evicted(&self) -> Vec<Option<u32>> {
        self.results.iter().map(|r| r.evicted()).collect()
    }

    /// Result for the `index`-th key, if present.
    pub fn get(&self, index: usize) -> Option<&AccessResult> {
        self.results.get(index)
    }
}

impl std::ops::Index<usize> for AccessResults {
    type Output = AccessResult;

    fn index(&self, index: usize) -> &AccessResult {
        &self.results[index]
    }
}

impl IntoIterator for AccessResults {
    type Item = AccessResult;
    type IntoIter = std::vec::IntoIter<AccessResult>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.into_iter()
    }
}

impl<'a> IntoIterator for &'a AccessResults {
    type Item = &'a AccessResult;
    type IntoIter = std::slice::Iter<'a, AccessResult>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.iter()
    }
}

/// Read-only snapshot of the directory, downloaded without touching recency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LruView {
    /// Physical slot count.
    pub capacity: u32,
    /// Number of occupied slots (always `slot_keys[..occupancy]` and `order[..occupancy]`).
    pub occupancy: u32,
    /// Physical slot indices in LRU→MRU order; the first `occupancy` entries are valid.
    pub order: Vec<u32>,
    /// Key stored in each physical slot; the first `occupancy` entries are valid.
    pub slot_keys: Vec<u32>,
}

impl LruView {
    /// Keys currently pooled, ordered from least to most recently used.
    pub fn keys_lru_to_mru(&self) -> Vec<u32> {
        self.order[..self.occupancy as usize]
            .iter()
            .map(|&slot| self.slot_keys[slot as usize])
            .collect()
    }

    /// Whether physical slot `slot` currently holds a key (`slot < occupancy`).
    pub fn slot_valid(&self, slot: u32) -> bool {
        slot < self.occupancy
    }

    /// Current physical slot of `key`, or `None` if it is not pooled.
    pub fn lookup(&self, key: u32) -> Option<u32> {
        (0..self.occupancy).find(|&slot| self.slot_keys[slot as usize] == key)
    }

    /// Most recently used key, if the pool is non-empty.
    pub fn mru_key(&self) -> Option<u32> {
        self.occupancy
            .checked_sub(1)
            .map(|i| self.slot_keys[self.order[i as usize] as usize])
    }

    /// Least recently used key, if the pool is non-empty.
    pub fn lru_key(&self) -> Option<u32> {
        if self.occupancy == 0 {
            None
        } else {
            Some(self.slot_keys[self.order[0] as usize])
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LruParams {
    capacity: u32,
    max_batch: u32,
    _pad0: u32,
    _pad1: u32,
}

/// GPU-resident LRU directory (PureLRU-style) for `capacity` physical slots.
///
/// All methods that touch GPU state take the [`wgpu::Device`] and [`wgpu::Queue`] that were
/// used to construct the directory; see the module docs for the exact cache semantics.
pub struct GpuLru {
    capacity: u32,
    max_batch: u32,
    keys: wgpu::Buffer,
    count: wgpu::Buffer,
    slot_keys: wgpu::Buffer,
    order: wgpu::Buffer,
    occupancy: wgpu::Buffer,
    results: wgpu::Buffer,
    result_staging: wgpu::Buffer,
    view_staging: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    pending_count: u32,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl GpuLru {
    /// Create an empty LRU directory with `capacity` physical slots (`1..=MAX_LRU_CAPACITY`) and
    /// room for batches of up to `max_batch` keys (`>= 1`).
    ///
    /// The directory starts empty (`occupancy == 0`). All GPU buffers, the bind group, and the
    /// compute pipeline are allocated once here and reused by every call.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capacity: u32,
        max_batch: u32,
    ) -> Result<Self, GpuLruError> {
        if capacity == 0 || capacity > MAX_LRU_CAPACITY {
            return Err(GpuLruError::InvalidCapacity(capacity));
        }
        if max_batch == 0 {
            return Err(GpuLruError::InvalidMaxBatch);
        }
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
        {
            return Err(GpuLruError::UnsupportedDevice(format!(
                "workgroup size {WORKGROUP_SIZE} exceeds device limits (invocations {}, x {})",
                limits.max_compute_invocations_per_workgroup, limits.max_compute_workgroup_size_x
            )));
        }
        // Six storage bindings: keys, count, slot_keys, order, occupancy, results.
        if limits.max_storage_buffers_per_shader_stage < 6 {
            return Err(GpuLruError::UnsupportedDevice(format!(
                "kernel needs 6 storage buffers per stage, device allows {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let slot_bytes = capacity as u64 * 4;
        if (limits.max_storage_buffer_binding_size as u64)
            < slot_bytes.max(max_batch as u64 * ACCESS_RESULT_BYTES)
        {
            return Err(GpuLruError::UnsupportedDevice(format!(
                "storage binding limit {} is below required {} bytes",
                limits.max_storage_buffer_binding_size,
                slot_bytes.max(max_batch as u64 * ACCESS_RESULT_BYTES)
            )));
        }

        let state_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-lru-params"),
            contents: bytemuck::bytes_of(&LruParams {
                capacity,
                max_batch,
                _pad0: 0,
                _pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let keys = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-keys"),
            size: max_batch as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slot_keys = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-slot-keys"),
            size: slot_bytes,
            usage: state_usage,
            mapped_at_creation: false,
        });
        let order = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-order"),
            size: slot_bytes,
            usage: state_usage,
            mapped_at_creation: false,
        });
        let occupancy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-occupancy"),
            size: 4,
            usage: state_usage,
            mapped_at_creation: false,
        });
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-results"),
            size: max_batch as u64 * ACCESS_RESULT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let result_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-result-staging"),
            size: max_batch as u64 * ACCESS_RESULT_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // view_staging layout: [occupancy: 1 word][order: capacity words][slot_keys: capacity words]
        let view_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-lru-view-staging"),
            size: (1 + 2 * capacity as u64) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-lru-shader"),
            source: wgpu::ShaderSource::Wgsl(LRU_SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-lru-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-lru-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("loki-lru-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "lru_access",
            compilation_options: Default::default(),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-lru-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: count.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: slot_keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: order.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: occupancy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: results.as_entire_binding(),
                },
            ],
        });

        // `params` stays alive through the bind group that references it.
        let mut lru = Self {
            capacity,
            max_batch,
            keys,
            count,
            slot_keys,
            order,
            occupancy,
            results,
            result_staging,
            view_staging,
            pipeline,
            bind_group,
            pending_count: 0,
        };
        // Initialize state buffers (order = identity, occupancy = 0, count = 0) through the same
        // path every caller uses, so empty-pool behavior is identical after construction and seed.
        lru.seed(queue, &[])?;
        Ok(lru)
    }

    /// Number of physical slots.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Maximum keys processed by one dispatch.
    pub fn max_batch(&self) -> u32 {
        self.max_batch
    }

    /// Count that the next [`run_recorded`](Self::run_recorded) will read back (also written into
    /// the device-side count buffer by [`set_count`](Self::set_count)).
    pub fn pending_count(&self) -> u32 {
        self.pending_count
    }

    /// The persistent key input buffer (`max_batch` `u32` words). Advanced callers may fill it
    /// from another GPU kernel or with `queue.write_buffer` instead of calling `write_keys`.
    pub fn keys_buffer(&self) -> &wgpu::Buffer {
        &self.keys
    }

    /// The single-word device-side count buffer read by the kernel. Updating it with
    /// `queue.write_buffer` (or from another kernel) before [`run_recorded`](Self::run_recorded)
    /// is the replay path; keep `pending_count` in sync via [`set_count`](Self::set_count) when
    /// the host needs to read results back.
    pub fn count_buffer(&self) -> &wgpu::Buffer {
        &self.count
    }

    /// The persistent results buffer (`max_batch` [`AccessResult`] records, `slot`/`missed`/
    /// `evicted_valid`/`evicted_key`). A downstream GPU kernel (e.g. a page gather) can consume
    /// slots and miss flags on device without a host readback.
    pub fn results_buffer(&self) -> &wgpu::Buffer {
        &self.results
    }

    /// Re-initialize the pool from scratch with existing keys in LRU→MRU order.
    ///
    /// `keys_lru_to_mru.len()` must not exceed `capacity` and keys must be distinct. Slots are
    /// assigned `0..len` in the given order (slot 0 is LRU, slot `len - 1` is MRU). Also resets
    /// the device-side count and `pending_count` to zero.
    pub fn seed(
        &mut self,
        queue: &wgpu::Queue,
        keys_lru_to_mru: &[u32],
    ) -> Result<(), GpuLruError> {
        let cap = self.capacity as usize;
        if keys_lru_to_mru.len() > cap {
            return Err(GpuLruError::SeedTooLong {
                len: keys_lru_to_mru.len(),
                capacity: self.capacity,
            });
        }
        let mut seen = HashSet::with_capacity(keys_lru_to_mru.len());
        for &key in keys_lru_to_mru {
            if !seen.insert(key) {
                return Err(GpuLruError::DuplicateKey(key));
            }
        }
        let n = keys_lru_to_mru.len();
        let mut slots = vec![0u32; cap];
        slots[..n].copy_from_slice(keys_lru_to_mru);
        let mut order = vec![0u32; cap];
        for (i, entry) in order.iter_mut().enumerate() {
            *entry = i as u32;
        }
        let occupancy = n as u32;
        queue.write_buffer(&self.slot_keys, 0, bytemuck::cast_slice(&slots));
        queue.write_buffer(&self.order, 0, bytemuck::cast_slice(&order));
        queue.write_buffer(&self.occupancy, 0, bytemuck::bytes_of(&occupancy));
        queue.write_buffer(&self.count, 0, bytemuck::bytes_of(&0u32));
        self.pending_count = 0;
        Ok(())
    }

    /// Write `keys` into the persistent key input buffer without changing the count.
    ///
    /// `keys.len()` must not exceed `max_batch`.
    pub fn write_keys(&mut self, queue: &wgpu::Queue, keys: &[u32]) -> Result<(), GpuLruError> {
        if keys.len() > self.max_batch as usize {
            return Err(GpuLruError::BatchTooLarge {
                len: keys.len(),
                max_batch: self.max_batch,
            });
        }
        if !keys.is_empty() {
            queue.write_buffer(&self.keys, 0, bytemuck::cast_slice(keys));
        }
        Ok(())
    }

    /// Update the device-side count (and the host's readback count).
    ///
    /// `count` must not exceed `max_batch`; the kernel also clamps to `max_batch`.
    pub fn set_count(&mut self, queue: &wgpu::Queue, count: u32) -> Result<(), GpuLruError> {
        if count > self.max_batch {
            return Err(GpuLruError::CountTooLarge {
                count,
                max_batch: self.max_batch,
            });
        }
        queue.write_buffer(&self.count, 0, bytemuck::bytes_of(&count));
        self.pending_count = count;
        Ok(())
    }

    /// Append the LRU access dispatch to `encoder`.
    ///
    /// The kernel reads keys, count, and all state from the persistent buffers, so this can be
    /// embedded in a larger command encoder (e.g. directly before a consumer kernel that reads
    /// [`results_buffer`](Self::results_buffer)).
    pub fn encode_access(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("loki-lru-access"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Build a command buffer containing only the LRU access dispatch.
    pub fn record_access(&self, device: &wgpu::Device) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-lru-record"),
        });
        self.encode_access(&mut encoder);
        encoder.finish()
    }

    /// Replay the access dispatch with the current device-side keys/count (updated through
    /// [`write_keys`](Self::write_keys) / [`set_count`](Self::set_count) or by another GPU
    /// producer), then copy back `pending_count` results and wait for them.
    ///
    /// This reuses the persistent pipeline, bind group, and buffers; the tiny dispatch encoder is
    /// re-created each call because wgpu 0.20 consumes command buffers on submit.
    pub fn run_recorded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<AccessResults, GpuLruError> {
        let count = self.pending_count;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-lru-run"),
        });
        self.encode_access(&mut encoder);
        if count > 0 {
            encoder.copy_buffer_to_buffer(
                &self.results,
                0,
                &self.result_staging,
                0,
                count as u64 * ACCESS_RESULT_BYTES,
            );
        }
        queue.submit(Some(encoder.finish()));
        self.read_pending_results(device, count)
    }

    /// Process `keys[..count]` in one dispatch and return the results.
    ///
    /// `count <= max_batch` and `keys.len() >= count` are required; trailing keys beyond `count`
    /// are ignored. `count == 0` submits a no-op kernel (the kernel loop executes zero times) and
    /// returns an empty result set. Keys within the batch must be distinct.
    pub fn access(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys: &[u32],
        count: u32,
    ) -> Result<AccessResults, GpuLruError> {
        self.validate_batch(keys, count)?;
        self.write_keys(queue, &keys[..count as usize])?;
        // write_keys validated count <= max_batch and set_count mirrors it into the GPU buffer.
        self.set_count(queue, count)?;
        self.run_recorded(device, queue)
    }

    /// Submit `keys[..count]` without waiting for or reading back results.
    ///
    /// State updates happen in queue order, so back-to-back `access_submit` calls behave like
    /// sequential `access` calls; only the most recent call's results remain in
    /// [`results_buffer`](Self::results_buffer) / staging (use [`read_results`](Self::read_results)
    /// after the last call). Downstream GPU kernels in later submissions can consume each call's
    /// results on device.
    pub fn access_submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys: &[u32],
        count: u32,
    ) -> Result<(), GpuLruError> {
        self.validate_batch(keys, count)?;
        self.write_keys(queue, &keys[..count as usize])?;
        self.set_count(queue, count)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-lru-submit"),
        });
        self.encode_access(&mut encoder);
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Copy back the results of the most recent submitted access (`pending_count` entries), wait
    /// for completion, and return them.
    pub fn read_results(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<AccessResults, GpuLruError> {
        let count = self.pending_count;
        if count > 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-lru-read"),
            });
            encoder.copy_buffer_to_buffer(
                &self.results,
                0,
                &self.result_staging,
                0,
                count as u64 * ACCESS_RESULT_BYTES,
            );
            queue.submit(Some(encoder.finish()));
        }
        self.read_pending_results(device, count)
    }

    fn validate_batch(&self, keys: &[u32], count: u32) -> Result<(), GpuLruError> {
        if count > self.max_batch {
            return Err(GpuLruError::CountTooLarge {
                count,
                max_batch: self.max_batch,
            });
        }
        if (count as usize) > keys.len() {
            return Err(GpuLruError::NotEnoughKeys {
                count,
                provided: keys.len(),
            });
        }
        #[cfg(debug_assertions)]
        {
            let batch = &keys[..count as usize];
            let mut seen = HashSet::with_capacity(batch.len());
            for &key in batch {
                debug_assert!(
                    seen.insert(key),
                    "duplicate key {key} in one GpuLru access batch"
                );
            }
        }
        Ok(())
    }

    fn read_pending_results(
        &mut self,
        device: &wgpu::Device,
        count: u32,
    ) -> Result<AccessResults, GpuLruError> {
        if count == 0 {
            return Ok(AccessResults::default());
        }
        let len = count as usize * ACCESS_RESULT_BYTES as usize;
        let data =
            read_mapped_buffer(device, &self.result_staging, len).map_err(GpuLruError::Readback)?;
        let results: Vec<AccessResult> = bytemuck::cast_slice(&data).to_vec();
        Ok(AccessResults { results })
    }

    /// Download a read-only snapshot of the directory without changing recency.
    ///
    /// Copies occupancy, the recency order, and the per-slot keys into one staging buffer and
    /// maps it; no compute kernel is dispatched.
    pub fn view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<LruView, GpuLruError> {
        let cap = self.capacity as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-lru-view"),
        });
        encoder.copy_buffer_to_buffer(&self.occupancy, 0, &self.view_staging, 0, 4);
        encoder.copy_buffer_to_buffer(&self.order, 0, &self.view_staging, 4, cap * 4);
        encoder.copy_buffer_to_buffer(&self.slot_keys, 0, &self.view_staging, 4 + cap * 4, cap * 4);
        queue.submit(Some(encoder.finish()));
        let len = (1 + 2 * cap) as usize * 4;
        let data =
            read_mapped_buffer(device, &self.view_staging, len).map_err(GpuLruError::Readback)?;
        let words: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
        let c = self.capacity as usize;
        Ok(LruView {
            capacity: self.capacity,
            occupancy: words[0],
            order: words[1..1 + c].to_vec(),
            slot_keys: words[1 + c..1 + 2 * c].to_vec(),
        })
    }
}

/// Host-side reference implementation of the exact [`GpuLru`] semantics.
///
/// O(1) per key using a hash map from key to slot plus an intrusive doubly linked recency list
/// over the fixed slot array. Serves as the differential-test oracle for the WGSL kernel and as
/// the CPU baseline in benchmarks (a host fallback for small pools).
#[derive(Debug, Clone)]
pub struct CpuLruRef {
    capacity: u32,
    occupancy: u32,
    slot_keys: Vec<u32>,
    map: HashMap<u32, u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
}

const NONE: u32 = u32::MAX;

impl CpuLruRef {
    /// Create an empty CPU LRU directory with `capacity` slots.
    pub fn new(capacity: u32) -> Result<Self, GpuLruError> {
        if capacity == 0 || capacity > MAX_LRU_CAPACITY {
            return Err(GpuLruError::InvalidCapacity(capacity));
        }
        let cap = capacity as usize;
        Ok(Self {
            capacity,
            occupancy: 0,
            slot_keys: vec![0; cap],
            map: HashMap::with_capacity(cap),
            prev: vec![NONE; cap],
            next: vec![NONE; cap],
            head: NONE,
            tail: NONE,
        })
    }

    /// Number of physical slots.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Number of occupied slots.
    pub fn occupancy(&self) -> u32 {
        self.occupancy
    }

    /// Reset the directory with existing keys in LRU→MRU order.
    pub fn seed(&mut self, keys_lru_to_mru: &[u32]) -> Result<(), GpuLruError> {
        if keys_lru_to_mru.len() > self.capacity as usize {
            return Err(GpuLruError::SeedTooLong {
                len: keys_lru_to_mru.len(),
                capacity: self.capacity,
            });
        }
        let mut seen = HashSet::with_capacity(keys_lru_to_mru.len());
        for &key in keys_lru_to_mru {
            if !seen.insert(key) {
                return Err(GpuLruError::DuplicateKey(key));
            }
        }
        self.map.clear();
        self.occupancy = 0;
        self.head = NONE;
        self.tail = NONE;
        let n = keys_lru_to_mru.len();
        for (slot, &key) in keys_lru_to_mru.iter().enumerate() {
            let s = slot as u32;
            self.map.insert(key, s);
            self.slot_keys[slot] = key;
            self.prev[slot] = if slot == 0 { NONE } else { s - 1 };
            self.next[slot] = if slot + 1 == n { NONE } else { s + 1 };
        }
        if n > 0 {
            self.head = 0;
            self.tail = (n - 1) as u32;
            self.occupancy = n as u32;
        }
        Ok(())
    }

    fn unlink(&mut self, slot: u32) {
        let s = slot as usize;
        let p = self.prev[s];
        let n = self.next[s];
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[s] = NONE;
        self.next[s] = NONE;
    }

    fn push_back(&mut self, slot: u32) {
        let s = slot as usize;
        let old_tail = self.tail;
        self.prev[s] = old_tail;
        self.next[s] = NONE;
        if old_tail != NONE {
            self.next[old_tail as usize] = slot;
        } else {
            self.head = slot;
        }
        self.tail = slot;
    }

    /// Process `keys` in order and return per-key results (same semantics as [`GpuLru::access`]).
    pub fn access(&mut self, keys: &[u32]) -> AccessResults {
        let mut results = Vec::with_capacity(keys.len());
        for &key in keys {
            if let Some(&slot) = self.map.get(&key) {
                self.unlink(slot);
                self.push_back(slot);
                results.push(AccessResult {
                    slot,
                    missed: 0,
                    evicted_valid: 0,
                    evicted_key: 0,
                });
            } else if self.occupancy < self.capacity {
                let slot = self.occupancy;
                self.occupancy += 1;
                self.slot_keys[slot as usize] = key;
                self.map.insert(key, slot);
                self.push_back(slot);
                results.push(AccessResult {
                    slot,
                    missed: 1,
                    evicted_valid: 0,
                    evicted_key: 0,
                });
            } else {
                let slot = self.head;
                let old_key = self.slot_keys[slot as usize];
                self.unlink(slot);
                self.map.remove(&old_key);
                self.slot_keys[slot as usize] = key;
                self.map.insert(key, slot);
                self.push_back(slot);
                results.push(AccessResult {
                    slot,
                    missed: 1,
                    evicted_valid: 1,
                    evicted_key: old_key,
                });
            }
        }
        AccessResults { results }
    }

    /// Snapshot of the directory in the same form as [`GpuLru::view`].
    pub fn view(&self) -> LruView {
        let mut order = vec![0u32; self.capacity as usize];
        let mut cursor = self.head;
        let mut i = 0usize;
        while cursor != NONE && i < order.len() {
            order[i] = cursor;
            i += 1;
            cursor = self.next[cursor as usize];
        }
        LruView {
            capacity: self.capacity,
            occupancy: self.occupancy,
            order,
            slot_keys: self.slot_keys.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_headless::{open, HeadlessGpu};

    fn test_gpu() -> Option<HeadlessGpu> {
        match open() {
            Some(gpu) => {
                eprintln!("gpu_lru test running on {}", gpu.label());
                Some(gpu)
            }
            None => {
                eprintln!("skipping gpu_lru GPU test: no usable wgpu adapter");
                None
            }
        }
    }

    /// Small deterministic xorshift generator so tests need no extra dependencies.
    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 32) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next_u32() % n
        }
    }

    fn dedup_keys(keys: &[u32]) -> Vec<u32> {
        let mut seen = HashSet::with_capacity(keys.len());
        keys.iter().copied().filter(|k| seen.insert(*k)).collect()
    }

    fn assert_view_eq(gpu_view: &LruView, cpu_view: &LruView, context: &str) {
        assert_eq!(
            gpu_view.occupancy, cpu_view.occupancy,
            "occupancy mismatch: {context}"
        );
        let occ = cpu_view.occupancy as usize;
        assert_eq!(
            &gpu_view.order[..occ],
            &cpu_view.order[..occ],
            "LRU→MRU order mismatch: {context}"
        );
        assert_eq!(
            &gpu_view.slot_keys[..occ],
            &cpu_view.slot_keys[..occ],
            "slot keys mismatch: {context}"
        );
        assert_eq!(
            gpu_view.keys_lru_to_mru(),
            cpu_view.keys_lru_to_mru(),
            "keys by recency mismatch: {context}"
        );
    }

    #[test]
    fn cpu_ref_semantics_basic() {
        let mut cpu = CpuLruRef::new(4).unwrap();
        cpu.seed(&[10, 20, 30]).unwrap();
        assert_eq!(cpu.view().keys_lru_to_mru(), vec![10, 20, 30]);
        assert_eq!(cpu.view().mru_key(), Some(30));
        assert_eq!(cpu.view().lru_key(), Some(10));

        // Hits move to MRU and keep their slot; fresh miss uses slot 3; full miss evicts LRU slot 0.
        let r = cpu.access(&[20, 40, 10, 30, 50]);
        let expected = vec![
            AccessResult {
                slot: 1,
                missed: 0,
                evicted_valid: 0,
                evicted_key: 0,
            },
            AccessResult {
                slot: 3,
                missed: 1,
                evicted_valid: 0,
                evicted_key: 0,
            },
            AccessResult {
                slot: 0,
                missed: 0,
                evicted_valid: 0,
                evicted_key: 0,
            },
            AccessResult {
                slot: 2,
                missed: 0,
                evicted_valid: 0,
                evicted_key: 0,
            },
            AccessResult {
                slot: 1,
                missed: 1,
                evicted_valid: 1,
                evicted_key: 20,
            },
        ];
        assert_eq!(r.results, expected);
        assert_eq!(cpu.view().keys_lru_to_mru(), vec![40, 10, 30, 50]);
        assert_eq!(r.evicted(), vec![None, None, None, None, Some(20)]);
        assert_eq!(r.missed(), vec![false, true, false, false, true]);

        assert!(matches!(
            CpuLruRef::new(0),
            Err(GpuLruError::InvalidCapacity(0))
        ));
        assert!(matches!(
            CpuLruRef::new(MAX_LRU_CAPACITY + 1),
            Err(GpuLruError::InvalidCapacity(_))
        ));
        assert!(matches!(
            cpu.seed(&[1, 2, 3, 4, 5]),
            Err(GpuLruError::SeedTooLong { .. })
        ));
        assert!(matches!(
            cpu.seed(&[1, 2, 1]),
            Err(GpuLruError::DuplicateKey(1))
        ));
    }

    #[test]
    fn cpu_ref_batch_larger_than_capacity_evicts_in_batch() {
        let mut cpu = CpuLruRef::new(4).unwrap();
        cpu.seed(&[1]).unwrap();
        let r = cpu.access(&[2, 3, 4, 5, 6, 7]);
        // 2 fills slot 1, 3 fills slot 2, 4 fills slot 3, then 5 evicts 1 (slot 0), 6 evicts 2, 7 evicts 3.
        assert_eq!(r.slots(), vec![1, 2, 3, 0, 1, 2]);
        assert_eq!(r.missed(), vec![true; 6]);
        assert_eq!(
            r.evicted(),
            vec![None, None, None, Some(1), Some(2), Some(3)]
        );
        assert_eq!(cpu.view().keys_lru_to_mru(), vec![4, 5, 6, 7]);
    }

    #[test]
    fn error_display_and_result_helpers() {
        let e = GpuLruError::CountTooLarge {
            count: 9,
            max_batch: 4,
        };
        assert!(e.to_string().contains("count 9 exceeds max_batch 4"));
        let r = AccessResult {
            slot: 3,
            missed: 1,
            evicted_valid: 1,
            evicted_key: u32::MAX,
        };
        assert!(r.is_miss());
        assert_eq!(r.evicted(), Some(u32::MAX));
        let hit = AccessResult {
            slot: 0,
            missed: 0,
            evicted_valid: 0,
            evicted_key: 0,
        };
        assert!(!hit.is_miss());
        assert_eq!(hit.evicted(), None);
    }

    #[test]
    fn gpu_lru_handcrafted_sequence_matches_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut lru = GpuLru::new(device, queue, 4, 8).unwrap();
        let mut cpu = CpuLruRef::new(4).unwrap();

        // Empty pool view.
        let v = lru.view(device, queue).unwrap();
        assert_eq!(v.occupancy, 0);
        assert_eq!(v.capacity, 4);
        assert!(v.keys_lru_to_mru().is_empty());
        assert_eq!(v.lookup(1), None);
        assert_eq!(v.mru_key(), None);

        // Fill the empty pool in two calls.
        for (keys, count) in [(&[7u32, 9][..], 2u32), (&[11, 13][..], 2)] {
            let g = lru.access(device, queue, keys, count).unwrap();
            let c = cpu.access(&keys[..count as usize]);
            assert_eq!(g, c);
        }
        let gview = lru.view(device, queue).unwrap();
        assert_view_eq(&gview, &cpu.view(), "after fill");
        assert_eq!(gview.keys_lru_to_mru(), vec![7, 9, 11, 13]);

        // Seed in LRU→MRU order (replaces the pool).
        lru.seed(queue, &[10, 20, 30]).unwrap();
        cpu.seed(&[10, 20, 30]).unwrap();
        let gview = lru.view(device, queue).unwrap();
        assert_view_eq(&gview, &cpu.view(), "after seed");
        assert_eq!(gview.lookup(20), Some(1));
        assert!(gview.slot_valid(2));
        assert!(!gview.slot_valid(3));

        // Mixed hits, a fresh miss, and a full-pool miss with eviction.
        let keys = [20u32, 40, 10, 30, 50, 9];
        let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
        let c = cpu.access(&keys);
        assert_eq!(g, c);
        assert_eq!(
            g.evicted(),
            vec![None, None, None, None, Some(20), Some(40)]
        );
        let gview = lru.view(device, queue).unwrap();
        assert_view_eq(&gview, &cpu.view(), "after mixed access");
        assert_eq!(gview.keys_lru_to_mru(), vec![10, 30, 50, 9]);

        // view() must not disturb recency: identical before/after, and a subsequent access sees
        // the same LRU victim.
        let gview2 = lru.view(device, queue).unwrap();
        assert_eq!(gview, gview2);
        let g = lru.access(device, queue, &[99], 1).unwrap();
        let c = cpu.access(&[99]);
        assert_eq!(g, c);
        assert_eq!(g.evicted(), vec![Some(10)]);

        // Keys at u32::MAX and other extremes are ordinary keys (no reserved sentinel).
        lru.seed(queue, &[u32::MAX, 0]).unwrap();
        cpu.seed(&[u32::MAX, 0]).unwrap();
        let keys = [u32::MAX, 0, u32::MAX - 1, 0x8000_0000, 0x7FFF_FFFF];
        let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
        let c = cpu.access(&keys);
        assert_eq!(g, c);
        assert_eq!(g.evicted(), vec![None, None, None, None, Some(u32::MAX)]);
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "after extreme keys",
        );
    }

    #[test]
    fn gpu_lru_capacity_one() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut lru = GpuLru::new(device, queue, 1, 8).unwrap();
        let mut cpu = CpuLruRef::new(1).unwrap();
        let batches: [&[u32]; 6] = [&[1], &[1], &[2], &[2, 4], &[1, 2, 3, 4], &[3]];
        for b in batches {
            let g = lru.access(device, queue, b, b.len() as u32).unwrap();
            let c = cpu.access(b);
            assert_eq!(g, c, "batch {b:?}");
            assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), "capacity 1");
        }
    }

    #[test]
    fn gpu_lru_batch_larger_than_capacity() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut lru = GpuLru::new(device, queue, 4, 16).unwrap();
        let mut cpu = CpuLruRef::new(4).unwrap();
        lru.seed(queue, &[1]).unwrap();
        cpu.seed(&[1]).unwrap();
        let keys: Vec<u32> = (2..16).collect();
        let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
        let c = cpu.access(&keys);
        assert_eq!(g, c);
        // Fresh slots 1,2,3 are used, then each further miss evicts the previous LRU.
        assert_eq!(&g.slots()[..4], &[1, 2, 3, 0]);
        assert_eq!(g[0].evicted(), None);
        assert_eq!(g[3].evicted(), Some(1));
        assert_eq!(g[4].evicted(), Some(2));
        assert_eq!(g[13].evicted(), Some(11));
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "batch > capacity",
        );
    }

    #[test]
    fn gpu_lru_count_zero_and_prefix_count() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut lru = GpuLru::new(device, queue, 8, 8).unwrap();
        let mut cpu = CpuLruRef::new(8).unwrap();
        lru.seed(queue, &[1, 2, 3, 4]).unwrap();
        cpu.seed(&[1, 2, 3, 4]).unwrap();

        // count == 0 with an empty slice: kernel runs zero iterations, pool unchanged.
        let g = lru.access(device, queue, &[], 0).unwrap();
        assert!(g.is_empty());
        assert_eq!(lru.pending_count(), 0);
        assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), "count 0");

        // count == 0 with a non-empty slice: trailing keys must be ignored.
        let g = lru.access(device, queue, &[99, 100], 0).unwrap();
        assert!(g.is_empty());
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "count 0 with slice",
        );

        // count < keys.len(): only the prefix is processed.
        let g = lru.access(device, queue, &[2, 5, 999], 2).unwrap();
        let c = cpu.access(&[2, 5]);
        assert_eq!(g, c);
        assert_eq!(lru.pending_count(), 2);
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "prefix count",
        );

        // A zero-count call after real state changes still leaves everything intact.
        let g = lru.access(device, queue, &[77], 0).unwrap();
        assert!(g.is_empty());
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "count 0 after access",
        );
    }

    #[test]
    fn gpu_lru_replay_and_device_side_count() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut lru = GpuLru::new(device, queue, 6, 8).unwrap();
        let mut cpu = CpuLruRef::new(6).unwrap();
        lru.seed(queue, &[5, 6, 7]).unwrap();
        cpu.seed(&[5, 6, 7]).unwrap();

        // Replay path 1: write_keys + set_count + run_recorded, repeated with updated inputs.
        for batch in [&[5u32, 1, 2][..], &[1, 3, 6, 8][..], &[8, 7][..]] {
            lru.write_keys(queue, batch).unwrap();
            lru.set_count(queue, batch.len() as u32).unwrap();
            let g = lru.run_recorded(device, queue).unwrap();
            let c = cpu.access(batch);
            assert_eq!(g, c, "replay batch {batch:?}");
            assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), "replay");
        }

        // Replay path 2: update the inputs directly on the device buffers (as an upstream GPU
        // kernel would), keeping only the count bookkeeping through set_count.
        let batch = [1u32, 4, 9, 10, 11];
        queue.write_buffer(lru.keys_buffer(), 0, bytemuck::cast_slice(&batch));
        lru.set_count(queue, batch.len() as u32).unwrap();
        let g = lru.run_recorded(device, queue).unwrap();
        assert_eq!(g, cpu.access(&batch));
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "device-written inputs",
        );
        // The results buffer is also readable on device; spot-check via read_results.
        let g2 = lru.read_results(device, queue).unwrap();
        assert_eq!(g, g2);

        // access_submit + read_results (amortized submit path).
        let mut expected = Vec::new();
        for batch in [&[4u32, 12][..], &[12, 13, 14, 15, 16][..], &[5, 6][..]] {
            lru.access_submit(device, queue, batch, batch.len() as u32)
                .unwrap();
            expected.push(cpu.access(batch));
        }
        let g = lru.read_results(device, queue).unwrap();
        assert_eq!(g, *expected.last().unwrap());
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "access_submit",
        );
    }

    #[test]
    fn gpu_lru_matches_cpu_randomized_small_capacities() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut rng = TestRng::new(0xC0FFEE);
        for capacity in [1u32, 2, 3, 5, 8, 17, 32, 64] {
            let max_batch = 64u32;
            let mut lru = GpuLru::new(device, queue, capacity, max_batch).unwrap();
            let mut cpu = CpuLruRef::new(capacity).unwrap();
            // Seed half (or all) of the pool for some capacities.
            if capacity % 2 == 0 {
                let seed_len = (capacity / 2) as usize;
                let seed: Vec<u32> = (0..seed_len as u32).map(|i| 1000 + i).collect();
                lru.seed(queue, &seed).unwrap();
                cpu.seed(&seed).unwrap();
                assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), "seed");
            }
            let key_space = capacity * 3 + 5;
            for call in 0..150 {
                let batch_len = (rng.below(max_batch) + 1) as usize;
                let keys = dedup_keys(
                    &(0..batch_len)
                        .map(|_| {
                            // Mix hot keys (small range) with cold keys across key_space.
                            if rng.below(4) == 0 {
                                rng.below(key_space)
                            } else {
                                rng.below(capacity + 1)
                            }
                        })
                        .collect::<Vec<_>>(),
                );
                let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
                let c = cpu.access(&keys);
                assert_eq!(g, c, "capacity={capacity} call={call} keys={keys:?}");
                if call % 25 == 0 {
                    let ctx = format!("capacity={capacity} call={call}");
                    assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), &ctx);
                }
            }
            let ctx = format!("capacity={capacity} final");
            assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), &ctx);
        }
    }

    #[test]
    fn gpu_lru_matches_cpu_stress_10k() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut rng = TestRng::new(0x5EED_1000);
        let max_batch = 128u32;
        let total_keys = 10_000usize;
        for capacity in [256u32, 512, 1024] {
            let mut lru = GpuLru::new(device, queue, capacity, max_batch).unwrap();
            let mut cpu = CpuLruRef::new(capacity).unwrap();
            // Seed the full pool in LRU→MRU order.
            let seed: Vec<u32> = (0..capacity)
                .map(|i| i.wrapping_mul(2_654_435_761))
                .collect();
            lru.seed(queue, &seed).unwrap();
            cpu.seed(&seed).unwrap();

            let mut processed = 0usize;
            let mut call = 0usize;
            let mut hits = 0usize;
            let mut misses = 0usize;
            let mut evictions = 0usize;
            while processed < total_keys {
                // Vary chunk sizes: tiny sync-heavy calls, mid calls, and full max_batch calls,
                // always staying within max_batch for the planned size.
                let target = match call % 4 {
                    0 => 1,
                    1 => 7,
                    2 => 32,
                    _ => 1 + rng.below(max_batch),
                } as usize;
                let want = target.min(max_batch as usize).min(total_keys - processed);
                // Key distribution: ~60% hot keys (pool-sized range, mostly hits), ~40% cold
                // keys from a wider range (misses that evict LRU entries).
                let keys = dedup_keys(
                    &(0..want)
                        .map(|_| {
                            if rng.below(5) < 3 {
                                rng.below(capacity)
                            } else {
                                rng.below(capacity * 4)
                            }
                        })
                        .collect::<Vec<_>>(),
                );
                if keys.is_empty() {
                    call += 1;
                    continue;
                }
                let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
                let c = cpu.access(&keys);
                assert_eq!(g, c, "stress capacity={capacity} call={call}");
                for r in g.iter() {
                    if r.is_miss() {
                        misses += 1;
                        if r.evicted_valid != 0 {
                            evictions += 1;
                        }
                    } else {
                        hits += 1;
                    }
                }
                processed += keys.len();
                call += 1;
                if call % 40 == 0 {
                    let ctx = format!("stress capacity={capacity} call={call}");
                    assert_view_eq(&lru.view(device, queue).unwrap(), &cpu.view(), &ctx);
                }
            }
            assert_view_eq(
                &lru.view(device, queue).unwrap(),
                &cpu.view(),
                &format!("stress capacity={capacity} final after {call} calls"),
            );
            // Sanity-check the workload actually exercised hits, misses and evictions.
            assert!(
                hits > 0 && misses > 0 && evictions > 0,
                "hits={hits} misses={misses} evictions={evictions}"
            );
        }
    }

    #[test]
    fn gpu_lru_max_capacity_4096() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let capacity = MAX_LRU_CAPACITY;
        let max_batch = 64u32;
        let mut lru = GpuLru::new(device, queue, capacity, max_batch).unwrap();
        let mut cpu = CpuLruRef::new(capacity).unwrap();
        let mut rng = TestRng::new(0x4096);
        let mut hits = 0usize;
        let mut misses = 0usize;
        // Call 0 fills 64 fresh slots with hot keys; later calls mix guaranteed hits from that
        // hot set with fresh keys from the rest of the 4096-slot key space.
        let hot: Vec<u32> = (0..max_batch).map(|i| i * 3 + 1).collect();
        let total_calls = 12;
        for call in 0..total_calls {
            let keys = if call == 0 {
                hot.clone()
            } else {
                let mut keys: Vec<u32> = (0..max_batch / 2)
                    .map(|_| hot[rng.below(max_batch) as usize])
                    .collect();
                // Distinct cold keys outside the hot set.
                let mut cold = max_batch * 3 + call * max_batch * 4 + 1;
                while keys.len() < max_batch as usize {
                    keys.push(cold);
                    cold += 2;
                }
                keys.sort_unstable();
                keys.dedup();
                keys
            };
            let g = lru.access(device, queue, &keys, keys.len() as u32).unwrap();
            let c = cpu.access(&keys);
            assert_eq!(g, c, "capacity 4096 call {call}");
            for r in g.iter() {
                if r.is_miss() {
                    misses += 1;
                } else {
                    hits += 1;
                }
            }
        }
        assert!(hits > 0 && misses > 0);
        assert_view_eq(
            &lru.view(device, queue).unwrap(),
            &cpu.view(),
            "capacity 4096 final",
        );
    }

    #[test]
    fn gpu_lru_rejects_invalid_inputs() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        assert!(matches!(
            GpuLru::new(device, queue, 0, 8),
            Err(GpuLruError::InvalidCapacity(0))
        ));
        assert!(matches!(
            GpuLru::new(device, queue, MAX_LRU_CAPACITY + 1, 8),
            Err(GpuLruError::InvalidCapacity(_))
        ));
        assert!(matches!(
            GpuLru::new(device, queue, 8, 0),
            Err(GpuLruError::InvalidMaxBatch)
        ));

        let mut lru = GpuLru::new(device, queue, 4, 4).unwrap();
        assert!(matches!(
            lru.seed(queue, &[1, 2, 3, 4, 5]),
            Err(GpuLruError::SeedTooLong {
                len: 5,
                capacity: 4
            })
        ));
        assert!(matches!(
            lru.seed(queue, &[1, 2, 1]),
            Err(GpuLruError::DuplicateKey(1))
        ));
        assert!(matches!(
            lru.write_keys(queue, &[1, 2, 3, 4, 5]),
            Err(GpuLruError::BatchTooLarge {
                len: 5,
                max_batch: 4
            })
        ));
        assert!(matches!(
            lru.set_count(queue, 5),
            Err(GpuLruError::CountTooLarge {
                count: 5,
                max_batch: 4
            })
        ));
        assert!(matches!(
            lru.access(device, queue, &[1, 2], 3),
            Err(GpuLruError::NotEnoughKeys {
                count: 3,
                provided: 2
            })
        ));
        assert!(matches!(
            lru.access(device, queue, &[1, 2, 3, 4, 5, 6], 5),
            Err(GpuLruError::CountTooLarge {
                count: 5,
                max_batch: 4
            })
        ));
        // State is untouched after rejected calls.
        assert_eq!(lru.view(device, queue).unwrap().occupancy, 0);
    }
}
