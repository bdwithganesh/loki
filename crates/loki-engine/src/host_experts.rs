//! Host-RAM tier for routed MoE experts that are evaluated on the CPU.
//!
//! Large MoE checkpoints do not fit in VRAM, and moving every routed expert
//! across PCIe costs more than computing it: the CPU reads expert rows
//! straight from RAM at full memory bandwidth, while the staged path copies
//! the same bytes into a staging slab, into the driver's upload buffer and over
//! the bus before the GPU can start. This tier therefore
//!
//! * keeps as many experts as the budget allows in RAM, in the checkpoint's own
//!   row layout, so [`dot_row`] can run on them in place;
//! * loads missing experts with parallel unbuffered reads, one file handle per
//!   reader thread (Windows serialises synchronous I/O per handle, and faulting
//!   a mapping page by page is several times slower than the drive);
//! * evaluates `sum_k w_k * down_k(act(gate_k x, up_k x))` for the experts of
//!   one layer, starting with resident experts while the others are loading.
//!
//! Results never depend on residency, load order or thread scheduling: every
//! expert output is written to its own row and combined in routing order.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use loki_gguf::quant::{dot_row, tensor_byte_len};
use loki_gguf::quant_batch::{dot_rows, min_vectors, BatchScratch, VectorBatch, BATCH_ROWS};
use loki_gguf::{GgmlType, GgufFile, TensorInfo};

use crate::forward::{silu, SendPtr};
use crate::memory::{
    default_host_expert_cache_mib_for, effective_low_memory, HostMemory,
    LOW_MEMORY_HOST_CACHE_CAP_MIB,
};
use crate::par::{parallel_chunks, parallel_for};
use crate::planner::MIB;
use crate::EngineError;

/// Alignment of unbuffered file offsets, lengths and destination addresses.
const PAGE: usize = 4096;
/// Largest single read request; one expert is split across several readers.
const READ_CHUNK: usize = 2 << 20;
/// Reader threads (and therefore outstanding requests) per tier.
const READERS: usize = 12;
/// Experts the background fill keeps in flight.
const WARM_IN_FLIGHT: usize = 3;
/// Predicted experts in flight; more would only queue behind each other.
const PREFETCH_IN_FLIGHT: usize = 16;
/// Forward passes after which an unused expert's heat has halved.
const HEAT_HALF_LIFE: f32 = 64.0;

/// Displacing an expert of the same size reuses its storage, which saves the
/// page faults of a new allocation. Such an expert is preferred as long as it is
/// at most this much (in log2 of the heat) hotter than the coldest one.
const REUSE_HEAT_SLACK: f32 = 1.0;

/// Share of physical memory left to the system, other processes and the
/// engine's own buffers by the automatic budget, and its lower bound.
const RESERVE_DIVISOR: u64 = 6;
const MIN_RESERVE_BYTES: u64 = 8 << 30;
/// Automatic budget when physical memory cannot be queried.
const FALLBACK_BUDGET_MIB: u64 = 8_192;

/// Automatic tier budget: the memory that is available now minus a reserve.
/// Experts are allocated as they are loaded, so small models never use it all.
/// The low-memory profile uses at most 1 GiB.
pub(crate) fn default_host_expert_budget_mib(low_memory: bool) -> u64 {
    let memory = HostMemory::cached();
    if effective_low_memory(&memory, low_memory) {
        return default_host_expert_cache_mib_for(&memory, LOW_MEMORY_HOST_CACHE_CAP_MIB, true, 1);
    }
    host_expert_budget_mib_for(memory.total_bytes().zip(memory.available_bytes()))
}

/// Budget for `(total, available)` physical bytes.
fn host_expert_budget_mib_for(memory: Option<(u64, u64)>) -> u64 {
    match memory {
        Some((total, available)) => {
            let reserve = (total / RESERVE_DIVISOR).max(MIN_RESERVE_BYTES);
            available.saturating_sub(reserve) / MIB
        }
        None => FALLBACK_BUDGET_MIB,
    }
}

/// The checkpoint without the memory mappings of the files that hold routed
/// experts, for backends that read those experts through the tier: Windows
/// serialises unbuffered reads of mapped files, which makes every expert load
/// about twice as slow. `keep` selects the tensors that are still read from
/// memory after loading.
pub(crate) fn release_mapping(
    gguf: &GgufFile,
    keep: impl Fn(&TensorInfo) -> bool,
) -> Result<Arc<GgufFile>, EngineError> {
    Ok(Arc::new(gguf.detached(keep)?))
}

fn tier_err(msg: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("host expert tier: {}", msg.into()))
}

/// Gate/up combination applied between the two expert projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ExpertActivation {
    /// `silu(gate) * up`
    Silu,
    /// `silu(min(gate, limit)) * clamp(up, -limit, limit)`
    SiluClamped(f32),
    /// `(clamp(up, -7, 7) + 1) * g * sigmoid(1.702 g)` with `g = min(gate, 7)`
    OaiClamped,
}

impl ExpertActivation {
    #[inline]
    fn apply(self, gate: f32, up: f32) -> f32 {
        match self {
            Self::Silu => silu(gate) * up,
            Self::SiluClamped(limit) => silu(gate.min(limit)) * up.clamp(-limit, limit),
            Self::OaiClamped => crate::minimaxm3::ops::swiglu_oai_value(gate, up),
        }
    }
}

/// One projection of every expert of a layer.
#[derive(Debug, Clone)]
pub(crate) struct ExpertMatrix {
    pub tensor: String,
    /// Rows of one expert.
    pub rows: usize,
    pub cols: usize,
    /// Byte distance between consecutive experts within the tensor.
    pub stride: usize,
    /// Byte offset of this projection within one expert's stride.
    pub inner: usize,
}

/// Expert projections of one MoE layer.
#[derive(Debug, Clone)]
pub(crate) struct ExpertLayer {
    pub gate: ExpertMatrix,
    pub up: ExpertMatrix,
    pub down: ExpertMatrix,
    pub activation: ExpertActivation,
}

impl ExpertLayer {
    /// Layer stored as three `[experts * rows, cols]` tensors
    /// (`blk.N.ffn_{gate,up,down}_exps.weight`).
    pub(crate) fn split_tensors(
        gguf: &GgufFile,
        layer: usize,
        n_embd: usize,
        n_ff: usize,
        activation: ExpertActivation,
    ) -> Result<Self, EngineError> {
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<ExpertMatrix, EngineError> {
            let tensor = format!("blk.{layer}.ffn_{name}_exps.weight");
            let info = gguf
                .tensor(&tensor)
                .ok_or_else(|| EngineError::MissingTensor(tensor.clone()))?;
            let stride = row_bytes(info.ty, cols)? * rows;
            Ok(ExpertMatrix {
                tensor,
                rows,
                cols,
                stride,
                inner: 0,
            })
        };
        Ok(Self {
            gate: matrix("gate", n_ff, n_embd)?,
            up: matrix("up", n_ff, n_embd)?,
            down: matrix("down", n_embd, n_ff)?,
            activation,
        })
    }
}

fn row_bytes(ty: GgmlType, cols: usize) -> Result<usize, EngineError> {
    let bytes = tensor_byte_len(ty, cols as u64)?;
    usize::try_from(bytes)
        .ok()
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| tier_err(format!("{ty:?} rows of {cols} values have no byte layout")))
}

/// Where the bytes of one projection live.
#[derive(Debug, Clone, Copy)]
enum Source {
    /// Absolute offset of expert 0 in `files[file]`.
    File { file: usize, base: u64 },
    /// In-memory tensor (tests and synthesized containers): byte offset of
    /// expert 0 within the tensor.
    Memory { base: usize },
}

#[derive(Debug, Clone)]
struct Projection {
    tensor: String,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    stride: usize,
    len: usize,
    source: Source,
}

impl Projection {
    /// Row `row` of an expert whose bytes are `bytes`.
    #[inline]
    fn row<'a>(&self, bytes: &'a [u8], row: usize) -> &'a [u8] {
        &bytes[row * self.row_bytes..(row + 1) * self.row_bytes]
    }

    /// The rows from `row` on, which are empty after the last one.
    #[inline]
    fn rows<'a>(&self, bytes: &'a [u8], row: usize) -> [&'a [u8]; BATCH_ROWS] {
        std::array::from_fn(|r| match row + r < self.rows {
            true => self.row(bytes, row + r),
            false => &[],
        })
    }

    /// Aligned byte window of `expert`: `(window start, window length, offset
    /// of the first tensor byte within the window)`.
    fn window(&self, base: u64, expert: usize) -> (u64, usize, usize) {
        let start = base + (expert * self.stride) as u64;
        let head = (start % PAGE as u64) as usize;
        let len = (head + self.len).next_multiple_of(PAGE);
        (start - head as u64, len, head)
    }
}

/// Weights of one projection of an expert.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpertShape {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

struct Layer {
    parts: [Projection; 3],
    activation: ExpertActivation,
    /// Byte offset of each projection's region within a slot.
    regions: [usize; 3],
    /// Storage of one expert of this layer.
    slot_bytes: usize,
}

impl Layer {
    fn shape(&self) -> ([ExpertShape; 3], ExpertActivation) {
        let shape = |part: &Projection| ExpertShape {
            ty: part.ty,
            rows: part.rows,
            cols: part.cols,
            row_bytes: part.row_bytes,
        };
        let [gate, up, down] = &self.parts;
        ([shape(gate), shape(up), shape(down)], self.activation)
    }
}

/// Page-aligned storage of one expert. Contents are written by exactly one
/// load (while the slot is `Loading`) and only read afterwards.
struct SlotBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `SlotBuf` owns its allocation; access is coordinated by slot states.
unsafe impl Send for SlotBuf {}

impl SlotBuf {
    fn new(bytes: usize) -> Self {
        let layout = Layout::from_size_align(bytes.max(PAGE), PAGE).expect("slot layout");
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(ptr) else {
            handle_alloc_error(layout)
        };
        Self { ptr, layout }
    }
}

impl Drop for SlotBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SlotState {
    Empty,
    /// Read requests still outstanding.
    Loading(usize),
    Ready,
    /// A read failed; the slot is reusable once its waiters are gone.
    Failed(String),
}

struct Slot {
    key: u32,
    state: SlotState,
    /// First failed request of the current load. The slot stays `Loading`
    /// until every request has finished, so none can write into a reused slot.
    error: Option<String>,
    pins: u32,
    /// Forward pass for which the expert was predicted. Such a slot is only
    /// displaced during that pass when nothing else is left.
    predicted_in: f32,
    /// Forward pass in which the expert was last evaluated.
    used_in: f32,
    buf: Option<SlotBuf>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HostExpertStats {
    pub slots: u32,
    pub resident: u32,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub warmed: u64,
    pub prefetched: u64,
}

struct Directory {
    slots: Vec<Slot>,
    /// Slots without storage.
    vacant: Vec<usize>,
    map: HashMap<u32, usize>,
    /// Allocated slot storage and its limit. Layers may store their experts
    /// with different weight types, so slots differ in size.
    bytes: u64,
    budget: u64,
    /// Routing frequency per key as `log2(heat) + pass / HEAT_HALF_LIFE`: every
    /// expert cools at the same rate, so stored values order experts by their
    /// current heat without being aged one by one.
    heat: Vec<f32>,
    clock: f32,
    /// The pass needs nearly all experts, each once. See
    /// [`HostExperts::begin_scan`].
    scan: bool,
    /// Unfinished loads per [`LoadClass`].
    in_flight: [usize; LOAD_CLASSES],
    stats: HostExpertStats,
}

impl Directory {
    fn heat_of(&self, key: u32) -> f32 {
        (self.heat[key as usize] - self.clock / HEAT_HALF_LIFE).exp2()
    }

    /// Slot with `need` bytes of storage for a new load, displacing the coldest
    /// unpinned experts once the budget is used up.
    fn claim_slot(&mut self, need: usize) -> Option<usize> {
        loop {
            if self.bytes + need as u64 <= self.budget {
                let index = self.vacant.pop().unwrap_or_else(|| {
                    self.slots.push(Slot {
                        key: u32::MAX,
                        state: SlotState::Empty,
                        error: None,
                        pins: 0,
                        predicted_in: f32::NEG_INFINITY,
                        used_in: f32::NEG_INFINITY,
                        buf: None,
                    });
                    self.slots.len() - 1
                });
                self.slots[index].buf = Some(SlotBuf::new(need));
                self.bytes += need as u64;
                return Some(index);
            }
            let mut best: Option<((Need, f32), usize)> = None;
            let mut same_size = None;
            for (index, slot) in self.slots.iter().enumerate() {
                let heat = match slot.state {
                    SlotState::Ready => self.heat[slot.key as usize],
                    SlotState::Failed(_) => f32::NEG_INFINITY,
                    SlotState::Loading(_) | SlotState::Empty => continue,
                };
                if slot.pins > 0 {
                    continue;
                }
                let when = if self.scan && slot.used_in == self.clock {
                    Need::NextPass
                } else if slot.predicted_in == self.clock {
                    Need::Soon
                } else {
                    Need::Unknown
                };
                let rank = (when, heat);
                if best.is_none_or(|(lowest, _)| rank < lowest) {
                    best = Some((rank, index));
                }
                if slot.buf.as_ref().map(|buf| buf.layout.size()) == Some(need)
                    && same_size.is_none_or(|(lowest, _)| rank < lowest)
                {
                    same_size = Some((rank, index));
                }
            }
            let (coldest, index) = best?;
            let index = match same_size {
                Some(((when, heat), index))
                    if when == coldest.0 && heat <= coldest.1 + REUSE_HEAT_SLACK =>
                {
                    index
                }
                _ => index,
            };
            let slot = &mut self.slots[index];
            if slot.state == SlotState::Ready {
                self.map.remove(&slot.key);
                self.stats.evictions += 1;
            }
            slot.state = SlotState::Empty;
            let size = slot.buf.as_ref().map_or(0, |buf| buf.layout.size());
            if size == need {
                return Some(index);
            }
            slot.buf = None;
            self.bytes -= size as u64;
            self.vacant.push(index);
        }
    }

    fn unpin(&mut self, slot: usize) {
        self.slots[slot].pins -= 1;
        self.slots[slot].used_in = self.clock;
    }
}

/// When an expert is likely to be needed again: the first ones make room first.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
enum Need {
    /// Not in this pass.
    NextPass,
    Unknown,
    Soon,
}

/// Why an expert is loaded, in the order in which readers serve the requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadClass {
    /// An evaluation is waiting for it.
    Demand,
    /// Predicted to be routed to within the next layers.
    Prefetch,
    /// Background fill of unused budget.
    Warm,
}

const LOAD_CLASSES: usize = 3;

/// One aligned read into a slot.
struct ReadJob {
    slot: usize,
    dst: SendMut,
    len: usize,
    /// Bytes that must arrive; a window may extend past the end of the file.
    need: usize,
    from: ReadFrom,
    class: LoadClass,
}

enum ReadFrom {
    File { file: usize, offset: u64 },
    Memory { tensor: String, offset: usize },
}

struct SendMut(*mut u8);
// SAFETY: every job writes a disjoint window of a slot in `Loading` state.
unsafe impl Send for SendMut {}

#[derive(Default)]
struct ReadQueue {
    jobs: [VecDeque<ReadJob>; LOAD_CLASSES],
    closing: bool,
}

impl ReadQueue {
    fn pop(&mut self) -> Option<ReadJob> {
        self.jobs.iter_mut().find_map(VecDeque::pop_front)
    }

    /// Serve the requests of `slot` that have not started before all others.
    fn expedite(&mut self, slot: usize) {
        let [demand, later @ ..] = &mut self.jobs;
        for queue in later {
            let (now, rest) = std::mem::take(queue)
                .into_iter()
                .partition(|job| job.slot == slot);
            *queue = rest;
            demand.extend::<VecDeque<ReadJob>>(now);
        }
    }
}

struct Shared {
    gguf: Arc<GgufFile>,
    files: Vec<PathBuf>,
    layers: Vec<Option<Layer>>,
    n_expert: usize,
    /// Experts the budget holds, assuming an even mix of layers.
    capacity: usize,
    dir: Mutex<Directory>,
    /// Signalled whenever a slot becomes ready, fails or is unpinned.
    changed: Condvar,
    queue: Mutex<ReadQueue>,
    queued: Condvar,
}

/// Borrowed weights of one resident expert.
#[derive(Clone, Copy)]
pub(crate) struct ExpertView<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
}

/// One routed expert of one token.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RoutedExpert {
    pub token: u32,
    pub expert: u32,
    pub weight: f32,
}

/// Most tokens of [`HostExperts::prompt_chunk_tokens`].
pub(crate) const MAX_PROMPT_CHUNK: usize = 2048;
/// Bytes uploaded per forward pass while the VRAM cache still has free slots.
const FILL_BYTES_PER_PASS: u64 = 512 * MIB;
/// Bytes exchanged per forward pass once the VRAM cache is full.
const SWAP_BYTES_PER_PASS: u64 = 48 * MIB;
/// How much hotter a RAM expert must be than the VRAM expert it replaces.
const SWAP_HEAT_RATIO: f32 = 1.25;

/// The VRAM cache above the tier, filled by [`HostExperts::promote`]. Keys are
/// `layer * n_expert + expert`.
pub(crate) trait VramExperts {
    fn slot_bytes(&self) -> u64;
    fn free_slots(&self) -> usize;
    fn cached_keys(&self) -> Vec<u32>;
    fn evict(&mut self, key: u32);
    /// Copy an expert into a free slot and publish it under `key`.
    fn upload(&mut self, key: u32, layer: usize, view: ExpertView<'_>) -> Result<(), EngineError>;
}

/// Reusable buffers of [`HostExperts::evaluate`].
#[derive(Default)]
pub(crate) struct EvalScratch {
    act: Vec<f32>,
    down: Vec<f32>,
    /// `x` and `act` rounded for the experts that serve several tokens.
    inputs: VectorBatch,
    acts: VectorBatch,
}

impl EvalScratch {
    /// Return the memory that only long prompts need.
    pub(crate) fn shrink(&mut self) {
        if self.act.len() + self.down.len() > 16 << 20 {
            *self = Self::default();
        }
    }
}

pub(crate) struct HostExperts {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl HostExperts {
    /// Storage of the largest expert of `layers`: the smallest usable budget.
    pub(crate) fn min_budget_bytes(
        gguf: &GgufFile,
        layers: &[Option<ExpertLayer>],
    ) -> Result<u64, EngineError> {
        let mut largest = 0;
        for layer in layers.iter().flatten() {
            let mut bytes = 0;
            for matrix in [&layer.gate, &layer.up, &layer.down] {
                let info = gguf
                    .tensor(&matrix.tensor)
                    .ok_or_else(|| EngineError::MissingTensor(matrix.tensor.clone()))?;
                bytes += region_bytes(row_bytes(info.ty, matrix.cols)? * matrix.rows);
            }
            largest = largest.max(bytes as u64);
        }
        Ok(largest)
    }

    /// Build a tier holding at most `budget_bytes` of experts. Returns `None`
    /// when no layer has experts or the budget cannot hold the largest one.
    pub(crate) fn new(
        gguf: Arc<GgufFile>,
        layers: Vec<Option<ExpertLayer>>,
        n_expert: usize,
        budget_bytes: u64,
        warm_fill: bool,
    ) -> Result<Option<Self>, EngineError> {
        Self::with_file_override(gguf, layers, n_expert, budget_bytes, warm_fill, None)
    }

    /// [`HostExperts::new`] reading from `file` instead of the container's own
    /// path (tests inject truncated files this way).
    fn with_file_override(
        gguf: Arc<GgufFile>,
        layers: Vec<Option<ExpertLayer>>,
        n_expert: usize,
        budget_bytes: u64,
        warm_fill: bool,
        file: Option<PathBuf>,
    ) -> Result<Option<Self>, EngineError> {
        let min_budget = Self::min_budget_bytes(&gguf, &layers)?;
        let expert_layers = layers.iter().flatten().count();
        if expert_layers * n_expert == 0 || min_budget == 0 || budget_bytes < min_budget {
            return Ok(None);
        }
        let mut files = Vec::new();
        let mut backing_file: HashMap<usize, usize> = HashMap::new();
        let mut resolved: Vec<Option<Layer>> = Vec::with_capacity(layers.len());
        for layer in layers {
            let Some(layer) = layer else {
                resolved.push(None);
                continue;
            };
            let mut parts = Vec::with_capacity(3);
            for matrix in [layer.gate, layer.up, layer.down] {
                parts.push(resolve(
                    &gguf,
                    matrix,
                    n_expert,
                    &mut files,
                    &mut backing_file,
                )?);
            }
            let parts: [Projection; 3] = parts
                .try_into()
                .map_err(|_| tier_err("expert layer needs three projections"))?;
            let [gate, up, down] = [0, 1, 2].map(|index: usize| region_bytes(parts[index].len));
            resolved.push(Some(Layer {
                parts,
                activation: layer.activation,
                regions: [0, gate, gate + up],
                slot_bytes: gate + up + down,
            }));
        }
        if let Some(file) = file {
            files.fill(file);
        }
        let one_of_each: u64 = resolved
            .iter()
            .flatten()
            .map(|layer| layer.slot_bytes as u64)
            .sum();
        let budget = budget_bytes.min(one_of_each * n_expert as u64);
        let capacity = (budget as u128 * expert_layers as u128 / one_of_each as u128) as usize;
        let keys = resolved.len() * n_expert;
        let shared = Arc::new(Shared {
            gguf,
            files,
            layers: resolved,
            n_expert,
            capacity,
            dir: Mutex::new(Directory {
                slots: Vec::with_capacity(capacity),
                vacant: Vec::new(),
                map: HashMap::with_capacity(capacity),
                bytes: 0,
                budget,
                heat: vec![f32::NEG_INFINITY; keys],
                scan: false,
                clock: 0.0,
                in_flight: [0; LOAD_CLASSES],
                stats: HostExpertStats {
                    slots: capacity as u32,
                    ..HostExpertStats::default()
                },
            }),
            changed: Condvar::new(),
            queue: Mutex::new(ReadQueue::default()),
            queued: Condvar::new(),
        });
        let mut tier = Self {
            shared,
            threads: Vec::new(),
        };
        for index in 0..READERS {
            let shared = Arc::clone(&tier.shared);
            tier.threads.push(
                std::thread::Builder::new()
                    .name(format!("loki-expert-read-{index}"))
                    .spawn(move || shared.read_loop())
                    .map_err(|e| tier_err(format!("cannot start reader thread: {e}")))?,
            );
        }
        if warm_fill {
            let shared = Arc::clone(&tier.shared);
            tier.threads.push(
                std::thread::Builder::new()
                    .name("loki-expert-warm".into())
                    .spawn(move || shared.warm_loop())
                    .map_err(|e| tier_err(format!("cannot start warm-up thread: {e}")))?,
            );
        }
        Ok(Some(tier))
    }

    /// Experts the tier holds when full (estimated if layers differ in size).
    pub(crate) fn capacity(&self) -> usize {
        self.shared.capacity
    }

    pub(crate) fn budget_bytes(&self) -> u64 {
        self.shared.lock_dir().budget
    }

    /// Gate, up and down projections of the experts of `layer`.
    pub(crate) fn shape(
        &self,
        layer: usize,
    ) -> Result<([ExpertShape; 3], ExpertActivation), EngineError> {
        Ok(self.shared.layer(layer)?.shape())
    }

    /// [`Self::shape`] of every layer that has experts.
    pub(crate) fn shapes(&self) -> impl Iterator<Item = ([ExpertShape; 3], ExpertActivation)> + '_ {
        self.shared.layers.iter().flatten().map(Layer::shape)
    }

    pub(crate) fn stats(&self) -> HostExpertStats {
        let dir = self.shared.lock_dir();
        let resident = dir
            .slots
            .iter()
            .filter(|slot| slot.state == SlotState::Ready)
            .count();
        HostExpertStats {
            resident: resident as u32,
            bytes: dir.bytes,
            ..dir.stats
        }
    }

    /// Advance the forward-pass clock that ages expert heat.
    pub(crate) fn begin_pass(&self) {
        let mut dir = self.shared.lock_dir();
        dir.clock += 1.0;
        dir.scan = false;
    }

    /// [`Self::begin_pass`] for a pass over many tokens. It needs nearly every
    /// expert, but each one only once, so the first ones to go are those that it is
    /// done with. Giving up the coldest of all instead would hit the experts of the
    /// next layers, and with too little memory for the model every expert would be
    /// read from the file in every pass.
    pub(crate) fn begin_scan(&self) {
        self.begin_pass();
        self.shared.lock_dir().scan = true;
    }

    /// Record that `experts` of `layer` were routed to.
    pub(crate) fn touch(&self, layer: usize, experts: &[u32]) {
        let mut dir = self.shared.lock_dir();
        for &expert in experts {
            let key = self.shared.key(layer, expert);
            dir.heat[key as usize] = (dir.heat_of(key) + 1.0).log2() + dir.clock / HEAT_HALF_LIFE;
        }
    }

    /// Whether some experts have to be read from the file during decoding.
    pub(crate) fn wants_prefetch(&self) -> bool {
        self.shared.capacity < self.shared.layers.iter().flatten().count() * self.shared.n_expert
    }

    /// Start loading experts that `layer` is predicted to route to, while the
    /// layers before it are still being computed. Predictions only affect
    /// timing: a wrong one costs a read, a missing one is loaded on demand.
    pub(crate) fn prefetch(&self, layer: usize, experts: &[u32]) {
        self.prefetch_up_to(layer, experts, PREFETCH_IN_FLIGHT);
    }

    /// [`Self::prefetch`] the `count` experts of `layer` and of the layers after it
    /// that were needed most so far. A prompt needs most experts of every layer, so
    /// nearly all of these predictions come true.
    pub(crate) fn prefetch_scan(&self, layer: usize, count: usize) {
        // Without room for several layers they would displace each other.
        let ahead = (self.shared.capacity / self.shared.n_expert.max(1) / 4).min(2);
        for ahead in 0..=ahead {
            self.prefetch_hottest(layer + ahead, count, count * (ahead + 1));
        }
    }

    fn prefetch_hottest(&self, layer: usize, count: usize, in_flight: usize) {
        if self.shared.layer(layer).is_err() {
            return;
        }
        let first = (layer * self.shared.n_expert) as u32;
        let mut experts: Vec<u32> = (0..self.shared.n_expert as u32).collect();
        let keys: Vec<u32> = experts.iter().map(|expert| first + expert).collect();
        let heats = self.heats(&keys);
        experts.sort_by(|&a, &b| heats[b as usize].total_cmp(&heats[a as usize]));
        experts.truncate(count);
        self.prefetch_up_to(layer, &experts, in_flight);
    }

    /// Tokens of a prompt to evaluate together: the more, the fewer passes over
    /// the weights. The buffers for 2048 tokens take about half a GiB.
    pub(crate) fn prompt_chunk_tokens(&self) -> usize {
        if self.budget_bytes() >= 24 * 1024 * MIB {
            MAX_PROMPT_CHUNK
        } else {
            MAX_PROMPT_CHUNK / 4
        }
    }

    fn prefetch_up_to(&self, layer: usize, experts: &[u32], in_flight: usize) {
        if self.shared.layer(layer).is_err() {
            return;
        }
        let mut dir = self.shared.lock_dir();
        for &expert in experts {
            if expert as usize >= self.shared.n_expert
                || dir.in_flight[LoadClass::Prefetch as usize] >= in_flight
            {
                return;
            }
            let key = self.shared.key(layer, expert);
            self.shared
                .acquire(&mut dir, layer, key, LoadClass::Prefetch);
        }
    }

    /// Current heat of `keys` (`layer * n_expert + expert`).
    pub(crate) fn heats(&self, keys: &[u32]) -> Vec<f32> {
        let dir = self.shared.lock_dir();
        keys.iter().map(|&key| dir.heat_of(key)).collect()
    }

    /// Call `visit` with every expert of `experts` (unique ids), in batches as
    /// they become resident. Resident experts come first; missing ones are
    /// loaded concurrently. Each batch entry is `(index into experts, view)`.
    pub(crate) fn for_each_ready(
        &self,
        layer: usize,
        experts: &[u32],
        mut visit: impl FnMut(&[(usize, ExpertView<'_>)]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let shared = &*self.shared;
        let info = shared.layer(layer)?;
        if let Some(&bad) = experts.iter().find(|&&e| e as usize >= shared.n_expert) {
            return Err(tier_err(format!(
                "expert {bad} of layer {layer} is out of range {}",
                shared.n_expert
            )));
        }
        // Pins are released on every exit path, including panics in `visit`.
        let mut pinned = Pins {
            shared,
            slots: Vec::with_capacity(experts.len()),
        };
        let mut next = 0;
        while next < experts.len() || !pinned.slots.is_empty() {
            let mut ready: Vec<(usize, usize)> = Vec::new();
            let mut views = Vec::new();
            {
                let mut dir = shared.lock_dir();
                loop {
                    while next < experts.len() {
                        let key = shared.key(layer, experts[next]);
                        let Some(slot) = shared.acquire(&mut dir, layer, key, LoadClass::Demand)
                        else {
                            break;
                        };
                        pinned.slots.push((next, slot));
                        next += 1;
                    }
                    for &(index, slot) in &pinned.slots {
                        match &dir.slots[slot].state {
                            SlotState::Ready => ready.push((index, slot)),
                            SlotState::Failed(msg) => {
                                let error = tier_err(format!(
                                    "expert {} of layer {layer}: {msg}",
                                    experts[index]
                                ));
                                drop(dir);
                                return Err(error);
                            }
                            _ => {}
                        }
                    }
                    if !ready.is_empty() {
                        break;
                    }
                    let t = std::time::Instant::now();
                    dir = shared
                        .changed
                        .wait(dir)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    tic(1, t);
                }
                for &(index, slot) in &ready {
                    let buf = dir.slots[slot]
                        .buf
                        .as_ref()
                        .ok_or_else(|| tier_err("resident slot has no storage"))?;
                    // SAFETY: the slot is `Ready` and pinned until after
                    // `visit`, so it is neither rewritten nor freed.
                    views.push((index, unsafe {
                        shared.view(info, buf.ptr.as_ptr(), experts[index] as usize)
                    }));
                }
            }
            let t = std::time::Instant::now();
            visit(&views)?;
            tic(2, t);
            drop(views);
            let mut dir = shared.lock_dir();
            pinned.slots.retain(|entry| {
                let done = ready.contains(entry);
                if done {
                    dir.unpin(entry.1);
                }
                !done
            });
            drop(dir);
            shared.changed.notify_all();
        }
        Ok(())
    }

    /// Run `f` on `(layer, expert)` if it is resident, without loading it.
    pub(crate) fn with_resident<R>(
        &self,
        layer: usize,
        expert: u32,
        f: impl FnOnce(ExpertView<'_>) -> R,
    ) -> Option<R> {
        let shared = &*self.shared;
        let info = shared.layer(layer).ok()?;
        let key = shared.key(layer, expert);
        let mut dir = shared.lock_dir();
        let slot = *dir.map.get(&key)?;
        if dir.slots[slot].state != SlotState::Ready {
            return None;
        }
        let ptr = dir.slots[slot].buf.as_ref()?.ptr.as_ptr();
        dir.slots[slot].pins += 1;
        drop(dir);
        let _pin = Pins {
            shared,
            slots: vec![(0, slot)],
        };
        // SAFETY: the slot is `Ready` and stays pinned until `_pin` drops.
        Some(f(unsafe { shared.view(info, ptr, expert as usize) }))
    }

    /// Move the most used of the `computed` experts (keys this pass evaluated
    /// on the CPU) into VRAM. The bus traffic per pass is bounded, so a changing
    /// topic cannot turn the VRAM cache into a streaming buffer.
    pub(crate) fn promote(
        &self,
        computed: &[u32],
        vram: &mut impl VramExperts,
    ) -> Result<(), EngineError> {
        let slot_bytes = vram.slot_bytes();
        let cached = vram.cached_keys();
        if computed.is_empty() || (cached.is_empty() && vram.free_slots() == 0) {
            return Ok(());
        }
        let mut candidates: Vec<(f32, u32)> = self
            .heats(computed)
            .into_iter()
            .zip(computed.iter().copied())
            .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        candidates.dedup();
        let mut victims: Vec<(f32, u32)> = self.heats(&cached).into_iter().zip(cached).collect();
        victims.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut victims = victims.into_iter();
        let mut budget = if vram.free_slots() > 0 {
            FILL_BYTES_PER_PASS
        } else {
            SWAP_BYTES_PER_PASS
        };
        for (heat, key) in candidates {
            if budget < slot_bytes {
                break;
            }
            let victim = if vram.free_slots() > 0 {
                None
            } else {
                match victims.next() {
                    Some((coldest, victim)) if heat > coldest * SWAP_HEAT_RATIO => Some(victim),
                    _ => break,
                }
            };
            let (layer, expert) = (
                key as usize / self.shared.n_expert,
                key % self.shared.n_expert as u32,
            );
            // An expert displaced from RAM since it was evaluated is skipped.
            let uploaded = self.with_resident(layer, expert, |view| {
                if let Some(victim) = victim {
                    vram.evict(victim);
                }
                vram.upload(key, layer, view)
            });
            if let Some(result) = uploaded {
                result?;
                budget -= slot_bytes;
            }
        }
        Ok(())
    }

    /// TEMP
    /// `out[t] = sum over routes of t: weight * expert(x[t])`.
    ///
    /// `x` and `out` are `[tokens, n_embd]`; routes are combined in slice
    /// order, so equal inputs give bit-identical results.
    pub(crate) fn evaluate(
        &self,
        layer: usize,
        x: &[f32],
        routes: &[RoutedExpert],
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) -> Result<(), EngineError> {
        let info = self.shared.layer(layer)?;
        let [gate, up, down] = &info.parts;
        let (n_embd, n_ff) = (gate.cols, gate.rows);
        if x.len() != out.len() || x.len() % n_embd != 0 {
            return Err(tier_err(format!(
                "input/output lengths {} / {} do not match {n_embd}-wide tokens",
                x.len(),
                out.len()
            )));
        }
        let tokens = x.len() / n_embd;
        if routes.iter().any(|route| route.token as usize >= tokens) {
            return Err(tier_err("route refers to a token outside the batch"));
        }
        out.fill(0.0);
        // Routes grouped by expert: `order[starts[g]..starts[g + 1]]`.
        let mut order: Vec<usize> = (0..routes.len()).collect();
        order.sort_by_key(|&index| (routes[index].expert, index));
        let mut experts: Vec<u32> = Vec::new();
        let mut starts: Vec<usize> = Vec::new();
        for (position, &index) in order.iter().enumerate() {
            if experts.last() != Some(&routes[index].expert) {
                experts.push(routes[index].expert);
                starts.push(position);
            }
        }
        starts.push(order.len());

        // Experts that serve several tokens decode their rows once for all.
        let min_tokens = if n_embd % 256 == 0 && n_ff % 256 == 0 {
            let [gate, up, down] = [gate.ty, up.ty, down.ty].map(min_vectors);
            gate.zip(up).zip(down).map(|((g, u), d)| g.max(u).max(d))
        } else {
            None
        };
        let members = |group: usize| &order[starts[group]..starts[group + 1]];
        let shares = |group: usize| min_tokens.is_some_and(|min| members(group).len() >= min);
        let any_shared = (0..experts.len()).any(shares);

        grow(&mut scratch.act, routes.len() * n_ff);
        grow(&mut scratch.down, routes.len() * n_embd);
        let token_of: Vec<usize> = order.iter().map(|&r| routes[r].token as usize).collect();
        if any_shared {
            scratch.inputs.resize(tokens, n_embd);
            scratch.acts.resize(routes.len(), n_ff);
            let inputs = &scratch.inputs;
            parallel_for(tokens, |token| {
                // SAFETY: every task writes its own vector.
                unsafe { inputs.set(token, &x[token * n_embd..(token + 1) * n_embd]) }
            });
        }
        let (inputs, acts) = (&scratch.inputs, &scratch.acts);
        let act_ptr = SendPtr(scratch.act.as_mut_ptr());
        let down_ptr = SendPtr(scratch.down.as_mut_ptr());
        let activation = info.activation;
        let token_x = |route: usize| {
            let token = routes[route].token as usize;
            &x[token * n_embd..(token + 1) * n_embd]
        };
        // SAFETY of the calls: nobody writes the activations of `route` meanwhile.
        let act_of = |route: usize| unsafe {
            std::slice::from_raw_parts(act_ptr.get().add(route * n_ff), n_ff)
        };
        if std::env::var("HIST").is_ok() {
            let mut sizes: Vec<usize> = (0..experts.len())
                .map(|g| starts[g + 1] - starts[g])
                .collect();
            sizes.sort_unstable();
            eprintln!(
                "layer {layer}: {} experts, sizes {:?}",
                sizes.len(),
                sizes
                    .iter()
                    .step_by((sizes.len() / 16).max(1))
                    .collect::<Vec<_>>()
            );
        }
        self.for_each_ready(layer, &experts, |ready| {
            let failed: Mutex<Option<EngineError>> = Mutex::new(None);
            let record = |error: EngineError| {
                failed
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get_or_insert(error);
            };
            let t = std::time::Instant::now();
            let routed = |index: usize| members(ready[index].0).len();
            let pieces = split_rows(ready.len(), n_ff, 2 * n_embd, routed);
            parallel_chunks(pieces.len(), 1, |piece| {
                let (index, rows) = pieces[piece].clone();
                let (group, view) = &ready[index];
                let routes_here = members(*group);
                for first in rows.step_by(BATCH_ROWS) {
                    if shares(*group) {
                        let tokens_here = &token_of[starts[*group]..starts[*group + 1]];
                        let result = with_batch_scratch(|scratch, gates| {
                            gates.clear();
                            gates.resize(routes_here.len(), [0.0; BATCH_ROWS]);
                            let next = first + BATCH_ROWS;
                            let [rows, ahead] = [first, next].map(|row| gate.rows(view.gate, row));
                            dot_rows(
                                gate.ty,
                                rows,
                                ahead,
                                inputs,
                                tokens_here,
                                scratch,
                                |at, g| {
                                    gates[at] = g;
                                },
                            )?;
                            let [rows, ahead] = [first, next].map(|row| up.rows(view.up, row));
                            dot_rows(up.ty, rows, ahead, inputs, tokens_here, scratch, |at, u| {
                                for r in 0..BATCH_ROWS {
                                    let value = activation.apply(gates[at][r], u[r]);
                                    // SAFETY: `(route, row)` belongs to exactly one
                                    // task and `act` holds `routes * n_ff` values.
                                    unsafe {
                                        act_ptr.write(routes_here[at] * n_ff + first + r, value)
                                    }
                                }
                            })
                        });
                        if let Err(error) = result {
                            record(error.into());
                        }
                        continue;
                    }
                    for row in first..n_ff.min(first + BATCH_ROWS) {
                        let (gate_row, up_row) = (gate.row(view.gate, row), up.row(view.up, row));
                        for &route in routes_here {
                            let x = token_x(route);
                            match (dot_row(gate.ty, gate_row, x), dot_row(up.ty, up_row, x)) {
                                // SAFETY: as above.
                                (Ok(g), Ok(u)) => unsafe {
                                    act_ptr.write(route * n_ff + row, activation.apply(g, u))
                                },
                                (Err(e), _) | (_, Err(e)) => record(e.into()),
                            }
                        }
                    }
                }
            });
            tic(6, t);
            let t = std::time::Instant::now();
            let shared_routes: Vec<usize> = ready
                .iter()
                .filter(|(group, _)| shares(*group))
                .flat_map(|(group, _)| members(*group).iter().copied())
                .collect();
            parallel_for(shared_routes.len(), |task| {
                let route = shared_routes[task];
                // SAFETY: every task writes its own vector.
                unsafe { acts.set(route, act_of(route)) }
            });
            tic(0, t);
            let t = std::time::Instant::now();
            let pieces = split_rows(ready.len(), n_embd, n_ff, routed);
            parallel_chunks(pieces.len(), 1, |piece| {
                let (index, rows) = pieces[piece].clone();
                let (group, view) = &ready[index];
                let routes_here = members(*group);
                for first in rows.step_by(BATCH_ROWS) {
                    if shares(*group) {
                        let result = with_batch_scratch(|scratch, _| {
                            let next = first + BATCH_ROWS;
                            let [rows, ahead] = [first, next].map(|row| down.rows(view.down, row));
                            dot_rows(
                                down.ty,
                                rows,
                                ahead,
                                acts,
                                routes_here,
                                scratch,
                                |at, values| {
                                    for (r, value) in values.into_iter().enumerate() {
                                        // SAFETY: as above, with `routes * n_embd` values.
                                        unsafe {
                                            down_ptr
                                                .write(routes_here[at] * n_embd + first + r, value)
                                        }
                                    }
                                },
                            )
                        });
                        if let Err(error) = result {
                            record(error.into());
                        }
                        continue;
                    }
                    for row in first..n_embd.min(first + BATCH_ROWS) {
                        let down_row = down.row(view.down, row);
                        for &route in routes_here {
                            match dot_row(down.ty, down_row, act_of(route)) {
                                // SAFETY: as above.
                                Ok(value) => unsafe { down_ptr.write(route * n_embd + row, value) },
                                Err(e) => record(e.into()),
                            }
                        }
                    }
                }
            });
            tic(7, t);
            match failed
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
            {
                Some(error) => Err(error),
                None => Ok(()),
            }
        })?;
        // Routes come in token order: sum up the experts of every token.
        let mut by_token: Vec<usize> = (0..routes.len()).collect();
        by_token.sort_by_key(|&index| (routes[index].token, index));
        let mut ends = vec![0usize; tokens + 1];
        for route in routes {
            ends[route.token as usize + 1] += 1;
        }
        for token in 0..tokens {
            ends[token + 1] += ends[token];
        }
        let outputs = &scratch.down;
        let out_ptr = SendPtr(out.as_mut_ptr());
        parallel_for(tokens, |token| {
            // SAFETY: every task has its own token.
            let sum = unsafe {
                std::slice::from_raw_parts_mut(out_ptr.get().add(token * n_embd), n_embd)
            };
            for &index in &by_token[ends[token]..ends[token + 1]] {
                let weight = routes[index].weight;
                let value = &outputs[index * n_embd..(index + 1) * n_embd];
                for (sum, &value) in sum.iter_mut().zip(value) {
                    *sum += weight * value;
                }
            }
        });
        Ok(())
    }
}

/// Divide the rows of `experts` experts into pieces that take about as long,
/// each `(expert, rows)`. An expert may serve a single token or most of them.
fn split_rows(
    experts: usize,
    rows: usize,
    cols: usize,
    tokens: impl Fn(usize) -> usize,
) -> Vec<(usize, std::ops::Range<usize>)> {
    /// Products of a piece in a large batch: about a millisecond.
    const PIECE: usize = 64 << 20;
    /// Pieces of a small batch, for up to 16 cores.
    const PIECES: usize = 256;
    let total: usize = (0..experts).map(&tokens).sum::<usize>() * rows * cols;
    let piece = PIECE.min(total / PIECES);
    let mut pieces = Vec::new();
    for expert in 0..experts {
        let step = piece / (cols * tokens(expert).max(1));
        let step = step.next_multiple_of(BATCH_ROWS).max(BATCH_ROWS);
        let starts = (0..rows).step_by(step);
        pieces.extend(starts.map(|first| (expert, first..rows.min(first + step))));
    }
    pieces
}

/// Buffers of this thread for [`dot_rows`], and one value per vector and row.
fn with_batch_scratch<R>(
    run: impl FnOnce(&mut BatchScratch, &mut Vec<[f32; BATCH_ROWS]>) -> R,
) -> R {
    thread_local! {
        static SCRATCH: RefCell<(BatchScratch, Vec<[f32; BATCH_ROWS]>)> = RefCell::default();
    }
    SCRATCH.with_borrow_mut(|(scratch, values)| run(scratch, values))
}

pub(crate) static TICS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub(crate) fn tic(i: usize, t: std::time::Instant) {
    TICS[i].fetch_add(
        t.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}
pub(crate) fn tics() -> Vec<u64> {
    TICS.iter()
        .map(|t| t.swap(0, std::sync::atomic::Ordering::Relaxed) / 1000)
        .collect()
}

impl Drop for HostExperts {
    fn drop(&mut self) {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .closing = true;
        self.shared.queued.notify_all();
        // Take the directory lock once so the warm-up thread cannot miss the
        // wake-up between checking `closing` and waiting.
        drop(self.shared.lock_dir());
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn grow(buffer: &mut Vec<f32>, len: usize) {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
}

/// Bytes reserved for one projection: its data plus alignment slack at both
/// ends of the read window.
fn region_bytes(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.next_multiple_of(PAGE) + PAGE
    }
}

fn resolve(
    gguf: &GgufFile,
    matrix: ExpertMatrix,
    n_expert: usize,
    files: &mut Vec<PathBuf>,
    backing_file: &mut HashMap<usize, usize>,
) -> Result<Projection, EngineError> {
    let info = gguf
        .tensor(&matrix.tensor)
        .ok_or_else(|| EngineError::MissingTensor(matrix.tensor.clone()))?;
    let row = row_bytes(info.ty, matrix.cols)?;
    let len = row * matrix.rows;
    let end = matrix
        .stride
        .checked_mul(n_expert.saturating_sub(1))
        .and_then(|last| last.checked_add(matrix.inner))
        .and_then(|last| last.checked_add(len));
    if len == 0 || end.is_none_or(|end| end as u64 > info.byte_len) {
        return Err(tier_err(format!(
            "tensor '{}' ({} bytes) does not hold {n_expert} experts of {} x {} {:?}",
            matrix.tensor, info.byte_len, matrix.rows, matrix.cols, info.ty
        )));
    }
    let ty = info.ty;
    let (backing, offset, _) = gguf
        .tensor_backing_range(&matrix.tensor)
        .ok_or_else(|| tier_err(format!("tensor '{}' has no backing", matrix.tensor)))?;
    let source = match gguf.backing_path(backing) {
        Some(path) => {
            let file = *backing_file.entry(backing).or_insert_with(|| {
                files.push(path.to_path_buf());
                files.len() - 1
            });
            Source::File {
                file,
                base: offset + matrix.inner as u64,
            }
        }
        None => Source::Memory { base: matrix.inner },
    };
    Ok(Projection {
        tensor: matrix.tensor,
        ty,
        rows: matrix.rows,
        cols: matrix.cols,
        row_bytes: row,
        stride: matrix.stride,
        len,
        source,
    })
}

struct Pins<'a> {
    shared: &'a Shared,
    /// `(caller index, slot)`
    slots: Vec<(usize, usize)>,
}

impl Drop for Pins<'_> {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let mut dir = self.shared.lock_dir();
        for &(_, slot) in &self.slots {
            dir.unpin(slot);
        }
        drop(dir);
        self.shared.changed.notify_all();
    }
}

impl Shared {
    fn lock_dir(&self) -> MutexGuard<'_, Directory> {
        self.dir
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn lock_queue(&self) -> MutexGuard<'_, ReadQueue> {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn key(&self, layer: usize, expert: u32) -> u32 {
        (layer * self.n_expert) as u32 + expert
    }

    fn layer(&self, layer: usize) -> Result<&Layer, EngineError> {
        self.layers
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| tier_err(format!("layer {layer} has no routed experts")))
    }

    /// Weights of `expert` inside the slot storage at `base`.
    ///
    /// # Safety
    /// The slot must hold `expert` of `layer`, be `Ready`, and stay unmodified
    /// for the returned lifetime.
    unsafe fn view<'a>(&self, layer: &Layer, base: *const u8, expert: usize) -> ExpertView<'a> {
        let part = |index: usize| {
            let projection = &layer.parts[index];
            let head = match projection.source {
                Source::File { base, .. } => projection.window(base, expert).2,
                Source::Memory { .. } => 0,
            };
            // SAFETY: `regions` reserves `region_bytes(len) >= head + len`.
            unsafe {
                std::slice::from_raw_parts(base.add(layer.regions[index] + head), projection.len)
            }
        };
        ExpertView {
            gate: part(0),
            up: part(1),
            down: part(2),
        }
    }

    /// Pin the slot of `key`, starting a load when it is not resident. Returns
    /// `None` when the experts in use fill the budget. Only demanded experts are
    /// pinned.
    fn acquire(
        &self,
        dir: &mut Directory,
        layer: usize,
        key: u32,
        class: LoadClass,
    ) -> Option<usize> {
        let clock = dir.clock;
        if let Some(&index) = dir.map.get(&key) {
            let slot = &mut dir.slots[index];
            match class {
                LoadClass::Demand => {
                    slot.pins += 1;
                    if matches!(slot.state, SlotState::Loading(_)) {
                        self.lock_queue().expedite(index);
                    }
                    dir.stats.hits += 1;
                }
                LoadClass::Prefetch => slot.predicted_in = clock,
                LoadClass::Warm => {}
            }
            return Some(index);
        }
        let info = self.layers[layer].as_ref()?;
        let slot = dir.claim_slot(info.slot_bytes)?;
        let expert = key as usize % self.n_expert;
        let base = dir.slots[slot].buf.as_ref()?.ptr.as_ptr();
        let jobs = self.read_jobs(info, expert, slot, base, class);
        let entry = &mut dir.slots[slot];
        entry.key = key;
        entry.state = SlotState::Loading(jobs.len());
        entry.error = None;
        entry.predicted_in = f32::NEG_INFINITY;
        entry.used_in = f32::NEG_INFINITY;
        match class {
            LoadClass::Demand => {
                entry.pins += 1;
                dir.stats.misses += 1;
            }
            LoadClass::Prefetch => {
                entry.predicted_in = clock;
                dir.stats.prefetched += 1;
            }
            LoadClass::Warm => dir.stats.warmed += 1,
        }
        dir.in_flight[class as usize] += 1;
        dir.map.insert(key, slot);
        self.lock_queue().jobs[class as usize].extend(jobs);
        self.queued.notify_all();
        Some(slot)
    }

    fn read_jobs(
        &self,
        layer: &Layer,
        expert: usize,
        slot: usize,
        base: *mut u8,
        class: LoadClass,
    ) -> Vec<ReadJob> {
        let mut jobs = Vec::new();
        for (projection, &region) in layer.parts.iter().zip(&layer.regions) {
            // SAFETY: `region` lies within the slot allocation.
            let dst = unsafe { base.add(region) };
            let (window, head) = match projection.source {
                Source::File { base, .. } => {
                    let (_, window, head) = projection.window(base, expert);
                    (window, head)
                }
                Source::Memory { .. } => (projection.len, 0),
            };
            let mut at = 0;
            while at < window {
                let len = READ_CHUNK.min(window - at);
                let from = match projection.source {
                    Source::File { file, base } => ReadFrom::File {
                        file,
                        offset: projection.window(base, expert).0 + at as u64,
                    },
                    Source::Memory { base } => ReadFrom::Memory {
                        tensor: projection.tensor.clone(),
                        offset: base + expert * projection.stride + at,
                    },
                };
                jobs.push(ReadJob {
                    slot,
                    // SAFETY: `at + len` stays within the projection's region.
                    dst: SendMut(unsafe { dst.add(at) }),
                    len,
                    need: len.min(head + projection.len - at),
                    from,
                    class,
                });
                at += len;
            }
        }
        jobs
    }

    fn read_loop(&self) {
        let mut handles: Vec<Option<File>> = self.files.iter().map(|_| None).collect();
        loop {
            let job = {
                let mut queue = self.lock_queue();
                loop {
                    if queue.closing {
                        return;
                    }
                    if let Some(job) = queue.pop() {
                        break job;
                    }
                    queue = self
                        .queued
                        .wait(queue)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            };
            let result = self.run_job(&job, &mut handles);
            let mut dir = self.lock_dir();
            let slot = &mut dir.slots[job.slot];
            if let Err(msg) = result {
                slot.error.get_or_insert(msg);
            }
            let SlotState::Loading(left) = slot.state else {
                unreachable!("reads only target loading slots");
            };
            if left > 1 {
                slot.state = SlotState::Loading(left - 1);
                continue;
            }
            match slot.error.take() {
                None => slot.state = SlotState::Ready,
                Some(msg) => {
                    slot.state = SlotState::Failed(msg);
                    let key = slot.key;
                    dir.map.remove(&key);
                }
            }
            dir.in_flight[job.class as usize] -= 1;
            drop(dir);
            self.changed.notify_all();
        }
    }

    fn run_job(&self, job: &ReadJob, handles: &mut [Option<File>]) -> Result<(), String> {
        // SAFETY: jobs cover disjoint windows of a slot that nobody reads
        // while it is `Loading`; the storage outlives the reader threads.
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst.0, job.len) };
        match &job.from {
            ReadFrom::Memory { tensor, offset } => {
                let bytes = self.gguf.tensor_bytes(tensor).map_err(|e| e.to_string())?;
                let src = bytes
                    .get(*offset..*offset + job.len)
                    .ok_or_else(|| format!("tensor '{tensor}' is truncated"))?;
                dst.copy_from_slice(src);
                Ok(())
            }
            ReadFrom::File { file, offset } => {
                let path = &self.files[*file];
                let context = |e: std::io::Error| {
                    format!("reading {} at offset {offset}: {e}", path.display())
                };
                if handles[*file].is_none() {
                    handles[*file] = Some(open_direct(path).map_err(context)?);
                }
                let handle = handles[*file]
                    .as_ref()
                    .ok_or_else(|| "missing file handle".to_string())?;
                read_window(handle, dst, job.need, *offset).map_err(context)
            }
        }
    }

    /// Fill the unused budget in the background, spreading over all layers. Urgent
    /// reads always go first and nothing resident is ever displaced.
    fn warm_loop(&self) {
        for expert in 0..self.n_expert as u32 {
            for layer in 0..self.layers.len() {
                let Some(info) = self.layers[layer].as_ref() else {
                    continue;
                };
                let key = self.key(layer, expert);
                let mut dir = self.lock_dir();
                while dir.in_flight[LoadClass::Warm as usize] >= WARM_IN_FLIGHT
                    && !self.lock_queue().closing
                {
                    dir = self
                        .changed
                        .wait(dir)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                let full = dir.bytes + info.slot_bytes as u64 > dir.budget;
                if self.lock_queue().closing || full {
                    return;
                }
                self.acquire(&mut dir, layer, key, LoadClass::Warm);
            }
        }
    }
}

/// Open `path` for page-aligned reads that bypass the system cache.
#[cfg(windows)]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
        // Some network and filter file systems refuse unbuffered access.
        .or_else(|_| File::open(path))
}

#[cfg(not(windows))]
fn open_direct(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Read at least `need` bytes of `dst` from `offset`. The window may extend
/// past the end of the file, so a short final read is accepted.
fn read_window(file: &File, dst: &mut [u8], need: usize, offset: u64) -> std::io::Result<()> {
    let mut done = 0;
    while done < need {
        let read = read_at(file, &mut dst[done..], offset + done as u64)?;
        if read == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += read;
    }
    Ok(())
}

#[cfg(windows)]
fn read_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, dst, offset)
}

#[cfg(unix)]
fn read_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, dst, offset)
}

#[cfg(not(any(windows, unix)))]
fn read_at(mut file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loki_gguf::builder::GgufBuilder;

    const EMBD: usize = 64;
    const FF: usize = 32;
    const EXPERTS: usize = 6;

    fn noise(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Q8_0 rows with a unit scale: values are the raw int8 payload.
    fn q8_rows(seed: u64, rows: usize, cols: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for (index, value) in noise(seed, rows * cols).into_iter().enumerate() {
            if index % 32 == 0 {
                out.extend_from_slice(&0x3800u16.to_le_bytes()); // 0.5
            }
            out.push((value * 100.0) as i8 as u8);
        }
        out
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Layer 0 stores gate/up/down separately; layer 1 stores gate and up of
    /// each expert back to back in one tensor.
    fn fixture() -> (Vec<u8>, Vec<Option<ExpertLayer>>) {
        let mut builder = GgufBuilder::new();
        builder.add_metadata("general.architecture", loki_gguf::Value::String("t".into()));
        let ff = (FF * EXPERTS) as u64;
        for (seed, name) in [(1, "gate"), (2, "up")] {
            builder.add_tensor(
                format!("blk.0.ffn_{name}_exps.weight"),
                &[EMBD as u64, ff],
                GgmlType::Q8_0,
                q8_rows(seed, FF * EXPERTS, EMBD),
            );
        }
        // Different down types give the layers different slot sizes.
        let down = [FF as u64, (EMBD * EXPERTS) as u64];
        builder.add_tensor(
            "blk.0.ffn_down_exps.weight",
            &down,
            GgmlType::F32,
            f32_bytes(&noise(10, FF * EMBD * EXPERTS)),
        );
        builder.add_tensor(
            "blk.1.ffn_down_exps.weight",
            &down,
            GgmlType::Q8_0,
            q8_rows(11, EMBD * EXPERTS, FF),
        );
        builder.add_tensor(
            "blk.1.ffn_gate_up_exps.weight",
            &[EMBD as u64, 2 * ff],
            GgmlType::Q8_0,
            q8_rows(3, 2 * FF * EXPERTS, EMBD),
        );
        let bytes = builder.build().unwrap();
        let gguf = GgufFile::from_bytes(bytes.clone()).unwrap();
        let split = ExpertLayer::split_tensors(&gguf, 0, EMBD, FF, ExpertActivation::Silu).unwrap();
        let half = FF * EMBD / 32 * 34;
        let joint = |inner: usize| ExpertMatrix {
            tensor: "blk.1.ffn_gate_up_exps.weight".into(),
            rows: FF,
            cols: EMBD,
            stride: 2 * half,
            inner,
        };
        let joined = ExpertLayer {
            gate: joint(0),
            up: joint(half),
            down: ExpertMatrix {
                tensor: "blk.1.ffn_down_exps.weight".into(),
                rows: EMBD,
                cols: FF,
                stride: FF * EMBD / 32 * 34,
                inner: 0,
            },
            activation: ExpertActivation::SiluClamped(0.75),
        };
        (bytes, vec![Some(split), None, Some(joined)])
    }

    /// Reference evaluation straight from the container bytes.
    fn reference(
        gguf: &GgufFile,
        layer: &ExpertLayer,
        x: &[f32],
        routes: &[RoutedExpert],
    ) -> Vec<f32> {
        let mv = |matrix: &ExpertMatrix, expert: usize, x: &[f32]| -> Vec<f32> {
            let ty = gguf.tensor(&matrix.tensor).unwrap().ty;
            let row = row_bytes(ty, matrix.cols).unwrap();
            let start = expert * matrix.stride + matrix.inner;
            gguf.tensor_bytes(&matrix.tensor).unwrap()[start..start + row * matrix.rows]
                .chunks_exact(row)
                .map(|bytes| dot_row(ty, bytes, x).unwrap())
                .collect()
        };
        let mut out = vec![0.0f32; x.len()];
        for route in routes {
            let token = route.token as usize * EMBD..(route.token as usize + 1) * EMBD;
            let gate = mv(&layer.gate, route.expert as usize, &x[token.clone()]);
            let up = mv(&layer.up, route.expert as usize, &x[token.clone()]);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| layer.activation.apply(g, u))
                .collect();
            let down = mv(&layer.down, route.expert as usize, &act);
            for (sum, value) in out[token].iter_mut().zip(down) {
                *sum += route.weight * value;
            }
        }
        out
    }

    fn routes(tokens: u32, topk: u32, step: u32) -> Vec<RoutedExpert> {
        (0..tokens * topk)
            .map(|index| RoutedExpert {
                token: index / topk,
                expert: (index / topk * step + index % topk * 2) % EXPERTS as u32,
                weight: 0.25 + index as f32 * 0.125,
            })
            .collect()
    }

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!(
                "loki-host-experts-{tag}-{}.gguf",
                std::process::id()
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Dense layer indices used by the tests (`fixture` leaves index 1 empty).
    const MOE_LAYERS: [usize; 2] = [0, 2];

    fn check(gguf: Arc<GgufFile>, layers: &[Option<ExpertLayer>], slots: u64, warm: bool) {
        let slot = HostExperts::min_budget_bytes(&gguf, layers).unwrap();
        let tier = HostExperts::new(
            Arc::clone(&gguf),
            layers.to_vec(),
            EXPERTS,
            slots * slot,
            warm,
        )
        .unwrap()
        .unwrap();
        assert_eq!(tier.capacity() as u64, slots.min(12));
        let mut scratch = EvalScratch::default();
        for pass in 0..6u32 {
            tier.begin_pass();
            for &layer in &MOE_LAYERS {
                let tokens = 1 + pass % 3;
                let x = noise(100 + pass as u64, tokens as usize * EMBD);
                let routes = routes(tokens, 3, 1 + pass);
                let experts: Vec<u32> = routes.iter().map(|r| r.expert).collect();
                tier.touch(layer, &experts);
                let mut out = vec![f32::NAN; x.len()];
                tier.evaluate(layer, &x, &routes, &mut out, &mut scratch)
                    .unwrap();
                let want = reference(&gguf, layers[layer].as_ref().unwrap(), &x, &routes);
                assert_eq!(out, want, "slots {slots} pass {pass} layer {layer}");
            }
        }
        let stats = tier.stats();
        assert!(stats.resident > 0 && stats.bytes <= tier.budget_bytes());
        if slots >= 12 {
            assert_eq!(stats.evictions, 0, "{stats:?}");
        }
    }

    #[test]
    fn evaluation_is_exact_for_every_capacity_and_backing() {
        let (bytes, layers) = fixture();
        let file = TempFile::new("exact", &bytes);
        let mapped = Arc::new(GgufFile::open(&file.0).unwrap());
        assert_eq!(mapped.backing_path(0), Some(file.0.as_path()));
        let owned = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        assert_eq!(owned.backing_path(0), None);
        for slots in [1, 2, 5, 100] {
            for warm in [false, true] {
                check(Arc::clone(&mapped), &layers, slots, warm);
                check(Arc::clone(&owned), &layers, slots, warm);
            }
        }
    }

    /// With enough tokens per expert the rows are decoded once for all of them.
    #[test]
    fn shared_experts_give_the_same_result() {
        const EMBD: usize = 512;
        const FF: usize = 256;
        const TOKENS: usize = 40;
        let mut builder = GgufBuilder::new();
        builder.add_metadata("general.architecture", loki_gguf::Value::String("t".into()));
        let types = [GgmlType::Q4_K, GgmlType::IQ3_XXS, GgmlType::IQ4_XS];
        for (seed, (name, ty)) in ["gate", "up", "down"].into_iter().zip(types).enumerate() {
            let (cols, rows) = if name == "down" {
                (FF, EMBD)
            } else {
                (EMBD, FF)
            };
            let values = noise(
                seed as u64 + 1,
                cols * rows * EXPERTS / 256 * ty.type_size(),
            );
            let mut bytes: Vec<u8> = values.iter().map(|v| v.to_bits() as u8).collect();
            for block in bytes.chunks_exact_mut(ty.type_size()) {
                // Scales of about 1/500.
                block[..2].copy_from_slice(&[0x11, 0x18]);
                if ty == GgmlType::Q4_K {
                    block[2..4].copy_from_slice(&[0x25, 0x18]);
                }
            }
            let dims = [cols as u64, (rows * EXPERTS) as u64];
            builder.add_tensor(format!("blk.0.ffn_{name}_exps.weight"), &dims, ty, bytes);
        }
        let gguf = Arc::new(GgufFile::from_bytes(builder.build().unwrap()).unwrap());
        let layer = ExpertLayer::split_tensors(&gguf, 0, EMBD, FF, ExpertActivation::Silu).unwrap();
        let layers = vec![Some(layer)];
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        let tier = HostExperts::new(Arc::clone(&gguf), layers, EXPERTS, 3 * slot, false)
            .unwrap()
            .unwrap();
        let x = noise(77, TOKENS * EMBD);
        // The last expert serves a single token.
        let routes: Vec<RoutedExpert> = (0..2 * TOKENS as u32)
            .map(|index| RoutedExpert {
                token: index / 2,
                expert: if index == 5 {
                    EXPERTS as u32 - 1
                } else {
                    index % (EXPERTS as u32 - 1)
                },
                weight: 0.25 + (index % 7) as f32 * 0.1,
            })
            .collect();
        let mut scratch = EvalScratch::default();
        let mut together = vec![f32::NAN; x.len()];
        tier.evaluate(0, &x, &routes, &mut together, &mut scratch)
            .unwrap();
        for token in 0..TOKENS {
            let at = token * EMBD..(token + 1) * EMBD;
            let alone: Vec<RoutedExpert> = routes
                .iter()
                .filter(|route| route.token as usize == token)
                .map(|route| RoutedExpert { token: 0, ..*route })
                .collect();
            let mut want = vec![f32::NAN; EMBD];
            tier.evaluate(0, &x[at.clone()], &alone, &mut want, &mut scratch)
                .unwrap();
            let size = want.iter().fold(0.0, |m: f32, v| m.max(v.abs()));
            assert!(size > 0.1, "the weights are too small to compare anything");
            for (got, want) in together[at].iter().zip(&want) {
                assert!(
                    (got - want).abs() <= 1e-3 * size,
                    "token {token}: {got} for {want}"
                );
            }
        }
    }

    #[test]
    fn automatic_budget_leaves_a_reserve() {
        const GIB: u64 = 1 << 30;
        let gib = |total, available| {
            host_expert_budget_mib_for(Some((total * GIB, available * GIB))) / 1024
        };
        assert_eq!(gib(96, 88), 72);
        assert_eq!(gib(16, 12), 4);
        assert_eq!(gib(16, 6), 0);
        assert_eq!(host_expert_budget_mib_for(None), FALLBACK_BUDGET_MIB);
    }

    #[test]
    fn eviction_keeps_the_most_used_experts() {
        let (bytes, layers) = fixture();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        let tier = HostExperts::new(gguf, layers, EXPERTS, 2 * slot, false)
            .unwrap()
            .unwrap();
        let load = |experts: &[u32]| {
            tier.begin_pass();
            tier.touch(0, experts);
            tier.for_each_ready(0, experts, |_| Ok(())).unwrap();
        };
        // Expert 0 is used in every pass; the others alternate.
        for other in [1, 2, 3, 4, 5] {
            load(&[0]);
            load(&[0]);
            load(&[other]);
            assert!(tier.with_resident(0, 0, |_| ()).is_some());
            assert!(tier.with_resident(0, other, |_| ()).is_some());
        }
        let stats = tier.stats();
        assert_eq!((stats.misses, stats.evictions), (6, 4), "{stats:?}");
        let heats = tier.heats(&[0, 1, 5]);
        assert!(heats[0] > heats[2] && heats[2] > heats[1], "{heats:?}");
    }

    /// VRAM cache stand-in that records the uploaded gate bytes.
    struct FakeVram {
        slots: usize,
        cached: HashMap<u32, Vec<u8>>,
        slot_bytes: u64,
    }

    impl VramExperts for FakeVram {
        fn slot_bytes(&self) -> u64 {
            self.slot_bytes
        }
        fn free_slots(&self) -> usize {
            self.slots - self.cached.len()
        }
        fn cached_keys(&self) -> Vec<u32> {
            self.cached.keys().copied().collect()
        }
        fn evict(&mut self, key: u32) {
            assert!(self.cached.remove(&key).is_some());
        }
        fn upload(
            &mut self,
            key: u32,
            layer: usize,
            view: ExpertView<'_>,
        ) -> Result<(), EngineError> {
            assert_eq!(key as usize / EXPERTS, layer);
            assert!(self.free_slots() > 0);
            assert!(self.cached.insert(key, view.gate.to_vec()).is_none());
            Ok(())
        }
    }

    /// Load `experts` ahead of time and wait until the reads are done.
    fn prefetch_and_wait(tier: &HostExperts, layer: usize, experts: &[u32]) {
        tier.prefetch(layer, experts);
        let mut dir = tier.shared.lock_dir();
        while dir.in_flight[LoadClass::Prefetch as usize] > 0 {
            dir = tier.shared.changed.wait(dir).unwrap();
        }
    }

    #[test]
    fn predicted_experts_are_ready_and_outlive_hotter_ones_for_one_pass() {
        let (bytes, layers) = fixture();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let one = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        let tier = HostExperts::new(Arc::clone(&gguf), layers.clone(), 4, one * 2, false)
            .unwrap()
            .unwrap();
        let layer = layers.iter().position(Option::is_some).unwrap();
        let resident = |expert| tier.with_resident(layer, expert, |_| ()).is_some();
        let load = |expert| tier.for_each_ready(layer, &[expert], |_| Ok(())).unwrap();
        tier.begin_pass();
        tier.touch(layer, &[0, 0, 1]);
        load(0);
        load(1);
        // The prediction displaces the colder of the two resident experts and is
        // kept although it was never used itself.
        prefetch_and_wait(&tier, layer, &[2]);
        assert!(resident(0) && !resident(1) && resident(2));
        load(3);
        assert!(!resident(0) && resident(2) && resident(3));
        let before = tier.stats();
        assert_eq!(before.prefetched, 1);
        load(2);
        let after = tier.stats();
        assert_eq!((after.misses, after.hits), (before.misses, before.hits + 1));
        // In the next pass an old prediction is an expert like any other.
        tier.touch(layer, &[3]);
        tier.begin_pass();
        load(1);
        assert!(!resident(2) && resident(1));
        // Invalid predictions are ignored.
        tier.prefetch(layer, &[99]);
        tier.prefetch(usize::MAX, &[0]);
        assert_eq!(tier.stats().prefetched, 1);
    }

    #[test]
    fn demand_overtakes_queued_predictions() {
        let job = |slot, class| ReadJob {
            slot,
            dst: SendMut(std::ptr::null_mut()),
            len: 0,
            need: 0,
            from: ReadFrom::File { file: 0, offset: 0 },
            class,
        };
        let mut queue = ReadQueue::default();
        for slot in [1, 2, 3, 2] {
            queue.jobs[LoadClass::Prefetch as usize].push_back(job(slot, LoadClass::Prefetch));
        }
        queue.jobs[LoadClass::Warm as usize].push_back(job(4, LoadClass::Warm));
        queue.expedite(2);
        let order: Vec<usize> = std::iter::from_fn(|| queue.pop())
            .map(|job| job.slot)
            .collect();
        assert_eq!(order, [2, 2, 1, 3, 4]);
    }

    #[test]
    fn promotion_prefers_hot_experts_and_bounds_the_traffic() {
        let (bytes, layers) = fixture();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let tier = HostExperts::new(Arc::clone(&gguf), layers, EXPERTS, u64::MAX, false)
            .unwrap()
            .unwrap();
        let mut vram = FakeVram {
            slots: 2,
            cached: HashMap::new(),
            slot_bytes: SWAP_BYTES_PER_PASS,
        };
        let pass = |experts: &[u32], vram: &mut FakeVram| {
            tier.begin_pass();
            tier.touch(0, experts);
            tier.for_each_ready(0, experts, |_| Ok(())).unwrap();
            tier.promote(experts, vram).unwrap();
            let mut keys = vram.cached_keys();
            keys.sort_unstable();
            keys
        };
        assert_eq!(pass(&[4], &mut vram), [4]);
        assert_eq!(pass(&[1, 3], &mut vram), [1, 4]);
        // Equally warm experts do not displace each other.
        assert_eq!(pass(&[2], &mut vram), [1, 4]);
        // A hotter one replaces the coldest, one slot per pass.
        assert_eq!(pass(&[2], &mut vram), [1, 2]);
        assert_eq!(pass(&[0, 5], &mut vram), [1, 2]);
        assert_eq!(pass(&[0, 5], &mut vram), [0, 2]);
        let row = 34 * EMBD / 32 * FF;
        let gates = gguf.tensor_bytes("blk.0.ffn_gate_exps.weight").unwrap();
        for (&key, bytes) in &vram.cached {
            let start = key as usize * row;
            assert_eq!(bytes, &gates[start..start + row]);
        }
        // Experts that are not resident in RAM are skipped.
        tier.promote(&[2 * EXPERTS as u32], &mut vram).unwrap();
        assert_eq!(vram.cached.len(), 2);
    }

    #[test]
    fn failed_reads_are_reported_and_do_not_poison_the_tier() {
        let (bytes, layers) = fixture();
        let file = TempFile::new("complete", &bytes);
        let gguf = Arc::new(GgufFile::open(&file.0).unwrap());
        let (_, offset, _) = gguf
            .tensor_backing_range("blk.0.ffn_down_exps.weight")
            .unwrap();
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        // Readers open their own handles; hand them a copy that ends after the
        // first expert of layer 0's last projection.
        let short = TempFile::new("short", &bytes[..offset as usize + EMBD * FF * 4]);
        let tier = HostExperts::with_file_override(
            gguf,
            layers,
            EXPERTS,
            2 * slot,
            false,
            Some(short.0.clone()),
        )
        .unwrap()
        .unwrap();
        for _ in 0..3 {
            let error = tier.for_each_ready(0, &[3], |_| Ok(())).unwrap_err();
            assert!(error.to_string().contains("expert 3 of layer 0"), "{error}");
        }
        tier.for_each_ready(0, &[0], |ready| {
            assert_eq!(ready.len(), 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(tier.stats().resident, 1);
    }

    #[test]
    fn invalid_requests_are_rejected() {
        let (bytes, layers) = fixture();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        let build = |layers: Vec<Option<ExpertLayer>>, experts: usize, budget: u64| {
            HostExperts::new(Arc::clone(&gguf), layers, experts, budget, false)
        };
        assert!(build(layers.clone(), EXPERTS, slot - 1).unwrap().is_none());
        assert!(build(vec![None], EXPERTS, slot).unwrap().is_none());
        assert!(build(layers.clone(), EXPERTS + 1, slot).is_err());
        let tier = build(layers, EXPERTS, slot).unwrap().unwrap();
        assert!(tier.for_each_ready(1, &[0], |_| Ok(())).is_err());
        assert!(tier
            .for_each_ready(0, &[EXPERTS as u32], |_| Ok(()))
            .is_err());
        assert!(tier.with_resident(0, 3, |_| ()).is_none());
        // An error from the visitor releases its pins.
        assert!(tier
            .for_each_ready(0, &[1], |_| Err(tier_err("stop")))
            .is_err());
        tier.for_each_ready(0, &[2], |_| Ok(())).unwrap();
        let mut out = vec![0.0; EMBD];
        let route = RoutedExpert {
            token: 1,
            expert: 0,
            weight: 1.0,
        };
        assert!(tier
            .evaluate(
                0,
                &vec![0.0; EMBD],
                &[route],
                &mut out,
                &mut EvalScratch::default()
            )
            .is_err());
    }

    #[test]
    fn concurrent_evaluations_share_one_small_tier() {
        let (bytes, layers) = fixture();
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        let tier = HostExperts::new(Arc::clone(&gguf), layers.clone(), EXPERTS, 3 * slot, true)
            .unwrap()
            .unwrap();
        std::thread::scope(|scope| {
            for worker in 0..4u32 {
                let (tier, gguf, layers) = (&tier, &gguf, &layers);
                scope.spawn(move || {
                    let mut scratch = EvalScratch::default();
                    for pass in 0..20u32 {
                        let layer = MOE_LAYERS[((worker + pass) % 2) as usize];
                        let x = noise((worker * 100 + pass) as u64, 2 * EMBD);
                        let routes = routes(2, 3, 1 + (worker + pass) % 5);
                        let mut out = vec![0.0; x.len()];
                        tier.evaluate(layer, &x, &routes, &mut out, &mut scratch)
                            .unwrap();
                        let want = reference(gguf, layers[layer].as_ref().unwrap(), &x, &routes);
                        assert_eq!(out, want);
                    }
                });
            }
        });
    }
}
