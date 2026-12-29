//! A small model that guesses the next tokens of a large one (DFlash 2).
//!
//! The large model reads its hidden states out at a few layers. For every token that it
//! has seen, the small one turns these into a key and a value for each of its own layers.
//! To guess, it takes the last token and a mask for every token after it, and fills in
//! all masks in one pass over its few layers. The output matrix of the large model then
//! gives the candidates for each place, and a table of pairs decides which of them go
//! together.
//!
//! This follows the reference implementation, <https://github.com/z-lab/dflash>. The
//! guesses only save time: [`crate::lookahead`] checks every one of them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use loki_gguf::{GgufFile, Value};

use crate::config::join_rotary_pairs;
use crate::gpu_attention::{self, AttendParams};
use crate::gpu_context::{Placement, Resize};
use crate::gpu_cores::{Cores, Halves, Input};
use crate::gpu_errors::ErrorScope;
use crate::gpu_gemm;
use crate::gpu_layers::{
    bind_group, bind_group_layout, gated, make_pipeline, norm, read_parts, steps_module, Matrix,
    ParamWriter, Products, Region, Regions, SharedAttention, StepParams, Steps, FEW, ROWS,
    UNIFORM_BYTES,
};
use crate::gpu_memory::WeightBuffer;
use crate::lookahead::Draft;
use crate::sampler::Taste;
use crate::EngineError;

/// Most tokens whose hidden states of the large model are taken in one go.
pub(crate) const CONTEXT_TOKENS: usize = 256;
/// What the driver takes for kernels in the first seconds of use, in MiB.
pub(crate) const DRAFT_RESERVE_MIB: u64 = 144;
/// Most sequences of a pass.
pub(crate) const SEQUENCES: usize = 8;
/// Upper bounds for the steps of a pass, and for those of each sequence.
const LAYER_STEPS: usize = 32;
const SEQUENCE_STEPS: usize = 9;
const OTHER_STEPS: usize = 8;

fn error(message: impl Into<String>) -> EngineError {
    EngineError::Inference(format!("draft model: {}", message.into()))
}

/// Shape of a draft model.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DraftConfig {
    pub(crate) n_embd: usize,
    n_ff: usize,
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    /// Positions that a token sees.
    window: usize,
    /// Whether the places of a block see only those before them.
    causal: bool,
    /// Tokens of a block in training: the last one and the masks.
    block: usize,
    pub(crate) mask_token: u32,
    /// The large model reads out its hidden states before these layers.
    pub(crate) target_layers: Vec<usize>,
    conv_taps: usize,
    conv_group: usize,
    pub(crate) rank: usize,
    pub(crate) top_k: usize,
    /// Tokens in the tables of pairs.
    pub(crate) n_vocab: usize,
    logit_scale: f32,
    logit_cap: f32,
}

impl DraftConfig {
    fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        if gguf.architecture() != Some("dflash") {
            return Err(error("the file holds no DFlash model"));
        }
        let number = |name: &str| {
            let value = gguf.arch_u64(name).filter(|&value| value > 0);
            let value = value.ok_or_else(|| error(format!("dflash.{name} is missing")))?;
            usize::try_from(value).map_err(|_| error(format!("dflash.{name} is too large")))
        };
        if gguf.tensor("selector_hidden.weight").is_none() {
            return Err(error("only DFlash 2 models with a selector are supported"));
        }
        let layers = gguf.arch_get("target_layers").and_then(Value::as_array);
        let layers = layers.unwrap_or_default().iter().map(Value::as_u64);
        let target_layers: Vec<usize> = layers.flatten().map(|layer| layer as usize).collect();
        let mask = gguf.get_u32("tokenizer.ggml.mask_token_id");
        let codes = gguf.tensor("selector_successor.weight");
        let cfg = Self {
            n_embd: number("embedding_length")?,
            n_ff: number("feed_forward_length")?,
            n_layer: number("block_count")?,
            n_head: number("attention.head_count")?,
            n_head_kv: number("attention.head_count_kv")?,
            head_dim: number("attention.key_length")?,
            rms_eps: gguf
                .arch_f32("attention.layer_norm_rms_epsilon")
                .ok_or_else(|| error("dflash.attention.layer_norm_rms_epsilon is missing"))?,
            rope_theta: gguf.arch_f32("rope.freq_base").unwrap_or(10_000.0),
            window: number("attention.sliding_window").unwrap_or(2048),
            causal: gguf.arch_bool("attention.causal").unwrap_or(false),
            block: number("block_size")?,
            mask_token: mask.ok_or_else(|| error("the token for a mask is missing"))?,
            target_layers,
            conv_taps: number("conv_kernel_size")?,
            conv_group: number("conv_group_size")?,
            rank: number("selector_rank")?,
            top_k: number("selector_top_k")?,
            n_vocab: codes.map_or(0, |table| table.rows() as usize),
            logit_scale: gguf.arch_f32("logit_scale").unwrap_or(1.0),
            logit_cap: gguf.arch_f32("final_logit_softcapping").unwrap_or(0.0),
        };
        let fits = cfg.n_head % cfg.n_head_kv == 0
            && gpu_attention::fits(cfg.head_dim, cfg.n_head / cfg.n_head_kv)
            && cfg.conv_group % 4 == 0
            && cfg.n_embd % (4 * cfg.conv_group) == 0
            && cfg.n_ff % 4 == 0
            && cfg.rank % 4 == 0
            && cfg.window > 2 * FEW
            && cfg.block > 1
            && !cfg.target_layers.is_empty();
        if !fits {
            return Err(error("its shape is not supported"));
        }
        Ok(cfg)
    }

    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Floats of the weights of a convolution that depend on the token: for before and
    /// after what it surrounds.
    fn conv_floats(&self) -> usize {
        2 * self.conv_taps * self.n_embd / self.conv_group
    }

    /// Rows of the ring with the keys and values of a layer.
    pub(crate) fn rows(&self) -> usize {
        self.window
    }

    /// Positions that a token may see so that a pass overwrites none of them.
    fn seen(&self) -> usize {
        self.rows() - FEW
    }

    /// A key and a value in half floats.
    fn row_bytes(&self) -> u64 {
        self.kv_dim() as u64 * 4
    }

    /// Memory for the positions of a sequence.
    pub(crate) fn cache_bytes(&self) -> u64 {
        self.n_layer as u64 * self.rows() as u64 * self.row_bytes()
    }
}

/// A draft model on the disk.
pub(crate) struct DraftFile {
    pub(crate) cfg: DraftConfig,
    gguf: GgufFile,
}

impl DraftFile {
    pub(crate) fn open(path: &Path) -> Result<Self, EngineError> {
        let gguf = GgufFile::open(path).map_err(|err| error(err.to_string()))?;
        Self::new(gguf)
    }

    pub(crate) fn new(gguf: GgufFile) -> Result<Self, EngineError> {
        let cfg = DraftConfig::from_gguf(&gguf)?;
        Ok(Self { cfg, gguf })
    }

    /// Whether it was made for a model of this shape.
    pub(crate) fn fits(&self, target: &TargetShape) -> Result<(), EngineError> {
        let cfg = &self.cfg;
        let fits = cfg.n_embd == target.n_embd
            && cfg
                .target_layers
                .iter()
                .all(|&layer| layer < target.n_layer)
            && (cfg.mask_token as usize) < target.n_vocab;
        if fits {
            Ok(())
        } else {
            Err(error("it was made for another model"))
        }
    }

    /// Whether the video memory has room for it and for `later` bytes that the large model
    /// is going to need. Images do not count: while one is read, the driver may move a
    /// part of the models out for a moment.
    pub(crate) fn has_room(
        &self,
        device: &wgpu::Device,
        slots: usize,
        later: u64,
    ) -> Result<(), EngineError> {
        const MIB: u64 = 1 << 20;
        let needed = self.bytes(slots) + later + DRAFT_RESERVE_MIB * MIB;
        match crate::gpu_memory::left(device) {
            Some(left) if left < needed => Err(error(format!(
                "it needs {} MiB of video memory, {} MiB are left",
                needed / MIB,
                left / MIB
            ))),
            _ => Ok(()),
        }
    }

    /// Video memory for the model and the positions of `slots` sequences.
    pub(crate) fn bytes(&self, slots: usize) -> u64 {
        // The tables of pairs stay in main memory.
        let weights = self
            .gguf
            .tensors()
            .iter()
            .filter(|t| !t.name.contains("cessor"));
        let weights = weights.filter_map(|t| self.gguf.tensor_bytes_of(t).ok());
        let weights: usize = weights.map(<[u8]>::len).sum();
        weights as u64 + Places::new(&self.cfg).1 + slots as u64 * self.cfg.cache_bytes()
    }
}

/// The smallest draft model for `target` among the files beside it that have "dflash" in
/// their name.
pub(crate) fn find_beside(target: &Path, shape: &TargetShape) -> Option<PathBuf> {
    let files = std::fs::read_dir(target.parent()?).ok()?;
    let mut found: Vec<(u64, PathBuf)> = files
        .flatten()
        .filter(|file| {
            let name = file.file_name().to_string_lossy().to_lowercase();
            name.contains("dflash") && name.ends_with(".gguf")
        })
        .filter_map(|file| Some((file.metadata().ok()?.len(), file.path())))
        .collect();
    found.sort();
    let fits = |path: &PathBuf| DraftFile::open(path).is_ok_and(|file| file.fits(shape).is_ok());
    let mut paths = found.into_iter().map(|(_, path)| path);
    paths.find(fits)
}

/// Whether the file holds a draft model for the GPU instead of a complete language model.
pub(crate) fn is_draft_file(path: &Path) -> bool {
    GgufFile::open(path).is_ok_and(|gguf| gguf.architecture() == Some("dflash"))
}

/// What a draft model has to fit.
pub(crate) struct TargetShape {
    pub(crate) n_embd: usize,
    pub(crate) n_layer: usize,
    pub(crate) n_vocab: usize,
}

/// Regions of the scratch buffer.
#[derive(Clone, Copy)]
struct Places {
    /// The hidden states of the large model, one after the other for every token.
    features: Region,
    context: Region,
    context_kv: Region,
    x: Region,
    h: Region,
    /// Weights of a convolution.
    conv: Region,
    input: Region,
    /// Queries, keys and values.
    qkv: Region,
    attn: Region,
    /// The gates, then what they let through.
    ffn: Region,
    out: Region,
    hidden: Region,
    gates: Region,
    parts: Region,
    /// The vectors that the matrix units of a GPU take, and their scales.
    halves: Region,
    scales: Region,
}

impl Places {
    fn new(cfg: &DraftConfig) -> (Self, u64) {
        let mut regions = Regions::default();
        let part_floats = SharedAttention::part_floats(cfg.head_dim, cfg.n_head);
        let features = cfg.target_layers.len() * cfg.n_embd;
        let longest = features.max(cfg.n_ff).max(cfg.q_dim());
        let places = Self {
            features: regions.add(features, CONTEXT_TOKENS),
            context: regions.add(cfg.n_embd, CONTEXT_TOKENS),
            context_kv: regions.add(2 * cfg.kv_dim(), CONTEXT_TOKENS),
            x: regions.add(cfg.n_embd, ROWS),
            h: regions.add(cfg.n_embd, ROWS),
            conv: regions.add(cfg.conv_floats(), ROWS),
            input: regions.add(cfg.n_embd, ROWS),
            qkv: regions.add(cfg.q_dim() + 2 * cfg.kv_dim(), ROWS),
            attn: regions.add(cfg.q_dim(), ROWS),
            ffn: regions.add(2 * cfg.n_ff, ROWS),
            out: regions.add(cfg.n_embd, ROWS),
            hidden: regions.add(cfg.n_embd, ROWS),
            gates: regions.add(cfg.rank, ROWS),
            parts: regions.add(part_floats, ROWS),
            halves: regions.add(Halves::floats(longest), Halves::blocks(CONTEXT_TOKENS)),
            scales: regions.add(CONTEXT_TOKENS, 1),
        };
        (places, regions.bytes())
    }
}

/// Where the constants of a layer begin, in floats.
struct LayerConstants {
    attn_norm: u32,
    q_norm: u32,
    k_norm: u32,
    ffn_norm: u32,
    attn_conv: u32,
    ffn_conv: u32,
}

/// Matrices for the same vectors with weights of one type.
struct Weights {
    matrix: Matrix,
    bindings: Arc<wgpu::BindGroup>,
    /// First of their results among those of all matrices for these vectors.
    at: usize,
    _buffer: Arc<WeightBuffer>,
}

struct Layer {
    constants: LayerConstants,
    attn_conv: Vec<Weights>,
    qkv: Vec<Weights>,
    /// Those of `qkv` that a token of the context needs.
    kv: Vec<Weights>,
    attn_output: Vec<Weights>,
    ffn_conv: Vec<Weights>,
    /// The gates, then what they let through.
    ffn_in: Vec<Weights>,
    ffn_down: Vec<Weights>,
}

struct Kernels {
    norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,
    silu_gate: wgpu::ComputePipeline,
    convolve: wgpu::ComputePipeline,
    add_convolved: wgpu::ComputePipeline,
    attention: SharedAttention,
    products: Products,
}

/// A draft model on the GPU, for all sequences, one pass at a time.
pub(crate) struct DraftModel {
    pub(crate) cfg: DraftConfig,
    file: GgufFile,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    places: Places,
    scratch: wgpu::Buffer,
    constants: wgpu::Buffer,
    params: wgpu::Buffer,
    param_stride: u64,
    param_slots: usize,
    /// For bindings without weights.
    no_weights: wgpu::Buffer,
    plain: wgpu::BindGroup,
    kernels: Kernels,
    layers: Vec<Layer>,
    context_in: Vec<Weights>,
    selector: Vec<Weights>,
    context_norm: u32,
    output_norm: u32,
    inv_freq: u32,
    gates: wgpu::Buffer,
}

/// What the draft model knows of a sequence.
pub(crate) struct DraftCache {
    layers: Vec<wgpu::BindGroup>,
    /// Positions whose keys and values are there.
    known: std::ops::Range<usize>,
    /// One past the last position ever written.
    written: usize,
}

impl DraftCache {
    /// Forget the positions from `len` on.
    pub(crate) fn rewind(&mut self, len: usize) {
        self.known.end = self.known.end.min(len);
        self.known.start = self.known.start.min(self.known.end);
        if self.known.is_empty() {
            self.written = 0;
        }
    }

    /// The positions from `start` up to `end` are about to be written. What the ring
    /// loses with them is not known any more.
    fn write(&mut self, end: usize, rows: usize) {
        self.written = self.written.max(end);
        let kept = self.written.saturating_sub(rows);
        self.known.start = self.known.start.max(kept).min(self.known.end);
    }
}

/// Reads the constants and matrices of a draft model.
struct Loader<'a> {
    gguf: &'a GgufFile,
    device: &'a Arc<wgpu::Device>,
    queue: &'a wgpu::Queue,
    /// Floats, but tables come first.
    constants: Vec<u32>,
    /// Makes the bindings for a buffer of weights.
    bind: &'a dyn Fn(&wgpu::Buffer) -> wgpu::BindGroup,
}

impl Loader<'_> {
    /// A vector of constants; the pairs of a rotated one stand next to each other after it.
    fn vector(&mut self, name: &str, floats: usize, rotated: bool) -> Result<u32, EngineError> {
        let mut values = self
            .gguf
            .tensor_f32(name)
            .map_err(|err| error(err.to_string()))?;
        if values.len() != floats {
            return Err(error(format!(
                "{name} has {} values, not {floats}",
                values.len()
            )));
        }
        if rotated {
            join_rotary_pairs(&mut values, 1);
        }
        let at = self.constants.len() as u32;
        self.constants.extend(values.into_iter().map(f32::to_bits));
        Ok(at)
    }

    /// The matrices with `(name, rows, head)`, which get the same vectors of `cols`. Those
    /// of one type that follow each other become one. `head` is the number of rows whose
    /// results are rotated, or 0.
    fn matrices(
        &self,
        parts: &[(&str, usize, usize)],
        cols: usize,
    ) -> Result<Vec<Weights>, EngineError> {
        struct Part {
            matrix: Matrix,
            bytes: Vec<u8>,
            at: usize,
        }
        let mut joined: Vec<Part> = Vec::new();
        let mut at = 0;
        for &(name, rows, head) in parts {
            let name = format!("{name}.weight");
            let info = self.gguf.tensor(&name);
            let info = info.ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
            if info.dims != [cols as u64, rows as u64] {
                return Err(error(format!("{name} has shape {:?}", info.dims)));
            }
            let bytes = self.gguf.tensor_bytes_of(info);
            let mut bytes = bytes.map_err(|err| error(err.to_string()))?.to_vec();
            let row_bytes = bytes.len() / rows;
            if head > 0 {
                for head in bytes.chunks_exact_mut(head * row_bytes) {
                    join_rotary_pairs(head, row_bytes);
                }
            }
            match joined.last_mut() {
                Some(last) if last.matrix.ty == info.ty => {
                    last.matrix.rows += rows;
                    last.bytes.extend(bytes);
                }
                _ => joined.push(Part {
                    matrix: Matrix {
                        ty: info.ty,
                        rows,
                        cols,
                        row_bytes,
                        first: 0,
                    },
                    bytes,
                    at,
                }),
            }
            at += rows;
        }
        let load = |part: Part| {
            let Part { matrix, bytes, at } = part;
            if matrix.division(1).is_none() {
                return Err(error(format!("there is no kernel for {:?}", matrix.ty)));
            }
            let buffer = WeightBuffer::init(self.device, self.queue, "loki-draft", &bytes);
            // Do not keep the copy until the next pass.
            self.queue.submit(None);
            Ok(Weights {
                matrix,
                bindings: Arc::new((self.bind)(&buffer)),
                at,
                _buffer: Arc::new(buffer),
            })
        };
        joined.into_iter().map(load).collect()
    }
}

/// The matrices of `all` that give the results from `first` on.
fn without_first(all: &[Weights], first: usize) -> Vec<Weights> {
    let rest = all.iter().filter_map(|weights| {
        let skipped = first.saturating_sub(weights.at);
        let rows = weights.matrix.rows.checked_sub(skipped)?;
        (rows > 0).then(|| Weights {
            matrix: weights.matrix.part(skipped, rows),
            bindings: Arc::clone(&weights.bindings),
            at: weights.at + skipped - first,
            _buffer: Arc::clone(&weights._buffer),
        })
    });
    rest.collect()
}

impl DraftModel {
    pub(crate) fn new(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        file: DraftFile,
    ) -> Result<Self, EngineError> {
        let scope = ErrorScope::new(device);
        let model = Self::load(device, queue, file);
        scope.finish().map_err(|err| error(err.to_string()))?;
        model
    }

    fn load(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        file: DraftFile,
    ) -> Result<Self, EngineError> {
        let DraftFile { cfg, gguf } = file;
        let limits = device.limits();
        if limits.max_compute_workgroup_storage_size < gpu_gemm::WORKGROUP_BYTES {
            return Err(error("this GPU has too little workgroup memory"));
        }
        let layout = bind_group_layout(device);
        let (places, scratch_bytes) = Places::new(&cfg);
        let resize = Resize::begin(device, queue);
        let scratch = resize.allocate("loki-draft-scratch", scratch_bytes, Placement::Vram)?;
        let [no_weights, no_cache] = ["loki-draft-no-weights", "loki-draft-no-cache"]
            .map(|label| resize.allocate(label, 16, Placement::Vram));
        let (no_weights, no_cache) = (no_weights?, no_cache?);
        let constant_floats = {
            let vectors = cfg.n_layer * (2 + 4 * cfg.conv_taps) + 2;
            let heads = cfg.n_layer * 2 + 1;
            gpu_gemm::table_words().len().next_multiple_of(4)
                + vectors * cfg.n_embd
                + heads * cfg.head_dim
        };
        let bytes = constant_floats as u64 * 4;
        let constants = resize.allocate("loki-draft-constants", bytes, Placement::Vram)?;
        let steps = |steps: usize, each: usize| steps + SEQUENCES * each;
        let param_slots = cfg.n_layer * steps(LAYER_STEPS, SEQUENCE_STEPS) + steps(OTHER_STEPS, 1);
        let align = u64::from(limits.min_uniform_buffer_offset_alignment);
        let param_stride = UNIFORM_BYTES.next_multiple_of(align.max(1));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-draft-params"),
            size: param_slots as u64 * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = |weights: &wgpu::Buffer| {
            let buffers = [&params, &scratch, &constants, weights, &no_cache];
            bind_group(device, &layout, "loki-draft", buffers)
        };

        let mut tables = gpu_gemm::table_words();
        tables.resize(tables.len().next_multiple_of(4), 0);
        let mut loader = Loader {
            gguf: &gguf,
            device,
            queue,
            constants: tables,
            bind: &bind,
        };
        let (n, q_dim, kv_dim, head) = (cfg.n_embd, cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for index in 0..cfg.n_layer {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let mut vector =
                |suffix: &str, floats, rotated| loader.vector(&name(suffix), floats, rotated);
            let bases = 2 * cfg.conv_taps * n;
            let constants = LayerConstants {
                attn_norm: vector("attn_norm.weight", n, false)?,
                q_norm: vector("attn_q_norm.weight", head, true)?,
                k_norm: vector("attn_k_norm.weight", head, true)?,
                ffn_norm: vector("ffn_norm.weight", n, false)?,
                attn_conv: vector("attn_conv_base", bases, false)?,
                ffn_conv: vector("ffn_conv_base", bases, false)?,
            };
            let matrix = |suffix: &str, rows, cols| {
                loader.matrices(&[(name(suffix).as_str(), rows, 0)], cols)
            };
            let qkv = [
                (name("attn_q"), q_dim, head),
                (name("attn_k"), kv_dim, head),
                (name("attn_v"), kv_dim, 0),
            ];
            let qkv = qkv
                .each_ref()
                .map(|(name, rows, head)| (name.as_str(), *rows, *head));
            let qkv = loader.matrices(&qkv, n)?;
            let (gate, up) = (name("ffn_gate"), name("ffn_up"));
            let ffn_in = [(gate.as_str(), cfg.n_ff, 0), (up.as_str(), cfg.n_ff, 0)];
            layers.push(Layer {
                constants,
                attn_conv: matrix("attn_conv_proj", cfg.conv_floats(), n)?,
                kv: without_first(&qkv, q_dim),
                qkv,
                attn_output: matrix("attn_output", n, q_dim)?,
                ffn_conv: matrix("ffn_conv_proj", cfg.conv_floats(), n)?,
                ffn_in: loader.matrices(&ffn_in, n)?,
                ffn_down: matrix("ffn_down", n, cfg.n_ff)?,
            });
        }
        let context_in = loader.matrices(&[("fc", n, 0)], cfg.target_layers.len() * n)?;
        let selector = loader.matrices(&[("selector_hidden", cfg.rank, 0)], n)?;
        let context_norm = loader.vector("enc.output_norm.weight", n, false)?;
        let output_norm = loader.vector("output_norm.weight", n, false)?;
        let inv_freq = loader.constants.len() as u32;
        let half = head as f32 / 2.0;
        let frequency = |i: usize| cfg.rope_theta.powf(-(i as f32) / half).to_bits();
        loader.constants.extend((0..head / 2).map(frequency));
        let values = loader.constants;
        queue.write_buffer(&constants, 0, bytemuck::cast_slice(&values));
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            let table = gguf.tensor(name);
            if table.map(|table| table.dims.as_slice())
                != Some(&[cfg.rank as u64, cfg.n_vocab as u64])
            {
                return Err(error(format!("{name} is missing or has another shape")));
            }
        }

        let pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-draft"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let own = |layer: &Layer| {
            let attention = [&layer.attn_conv, &layer.qkv, &layer.kv, &layer.attn_output];
            let ffn = [&layer.ffn_conv, &layer.ffn_in, &layer.ffn_down];
            let mut all = attention.into_iter().chain(ffn).flatten();
            all.all(|weights| Cores::fits(&weights.matrix))
        };
        let mut others = context_in.iter().chain(&selector);
        let fits = layers.iter().all(own) && others.all(|weights| Cores::fits(&weights.matrix));
        let halves = Halves {
            at: places.halves.at,
            scales: places.scales.at,
        };
        let cores = fits.then(|| Cores::new(device, queue, &layout)).flatten();
        let cores = cores.map(|cores| (cores, halves));
        let steps = steps_module(device);
        let step = |entry: &str| make_pipeline(device, &pipelines, entry, &steps, entry);
        let group = cfg.n_head / cfg.n_head_kv;
        let kernels = Kernels {
            norm: step("norm"),
            rope: step("rope"),
            store: step("store"),
            silu_gate: step("silu_gate"),
            convolve: step("convolve"),
            add_convolved: step("add_convolved"),
            attention: SharedAttention::new(device, &pipelines, head, group),
            products: Products::new(pipelines, cores),
        };
        let gates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-draft-gates"),
            size: (ROWS * cfg.rank * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let plain = bind(&no_weights);
        Ok(Self {
            file: gguf,
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            layout,
            places,
            constants,
            params,
            param_stride,
            param_slots,
            plain,
            no_weights,
            kernels,
            layers,
            context_in,
            selector,
            context_norm,
            output_norm,
            inv_freq,
            gates,
            scratch,
            cfg,
        })
    }

    pub(crate) fn new_cache(&self) -> Result<DraftCache, EngineError> {
        let resize = Resize::begin(&self.device, &self.queue);
        let bytes = self.cfg.rows() as u64 * self.cfg.row_bytes();
        let layer = |_| {
            let kv = resize.allocate("loki-draft-kv", bytes, Placement::Vram)?;
            let (params, constants) = (&self.params, &self.constants);
            let buffers = [params, &self.scratch, constants, &self.no_weights, &kv];
            Ok(bind_group(
                &self.device,
                &self.layout,
                "loki-draft-kv",
                buffers,
            ))
        };
        let layers: Result<_, EngineError> = (0..self.cfg.n_layer).map(layer).collect();
        Ok(DraftCache {
            layers: layers?,
            known: 0..0,
            written: 0,
        })
    }

    /// Buffer and place for the hidden states of the large model before the layer
    /// `target_layers[index]`.
    pub(crate) fn features(&self, index: usize) -> (&wgpu::Buffer, Region) {
        let place = self.places.features.after(index * self.cfg.n_embd);
        (&self.scratch, place)
    }

    /// Most guesses of a pass.
    pub(crate) fn most_guesses(&self) -> usize {
        self.cfg.block.min(FEW) - 1
    }

    /// Whether there is anything to go by at position `pos`.
    pub(crate) fn knows(&self, cache: &DraftCache, pos: usize) -> bool {
        cache.known.end == pos && !cache.known.is_empty()
    }

    fn writer(&self) -> ParamWriter {
        ParamWriter::new(Vec::new(), self.param_stride, self.param_slots)
    }

    /// Turn the [`Self::features`] of the tokens of `parts`, one after the other, into keys
    /// and values. The command buffer must be submitted before anything else happens here.
    pub(crate) fn encode_context(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        parts: &mut [DraftPart<'_>],
    ) -> Result<(), EngineError> {
        let tokens = parts.iter().map(|part| part.tokens).sum();
        let too_long = parts.iter().any(|part| part.tokens > self.cfg.rows());
        if tokens > CONTEXT_TOKENS || too_long || parts.len() > SEQUENCES {
            return Err(error("too many tokens at a time"));
        }
        let layers = self.layers.iter().flat_map(|layer| &layer.kv);
        for weights in self.context_in.iter().chain(layers) {
            if weights.matrix.division(tokens).is_none() {
                return Err(error("a matrix has no kernel for this many tokens"));
            }
            let products = &mut self.kernels.products;
            products.prepare(&self.device, &weights.matrix, tokens);
        }
        for part in &mut *parts {
            let (start, end) = (part.start, part.start + part.tokens);
            let cache = &mut *part.cache;
            cache.rewind(start);
            if cache.known.end != start {
                // The large model got tokens that this one has not seen.
                cache.known = start..start;
            }
            cache.known.end = end;
            cache.write(end, self.cfg.rows());
        }

        let (cfg, at, kernels) = (&self.cfg, &self.places, &self.kernels);
        let parts = &Sequence::all(parts);
        let mut params = self.writer();
        let mut steps = Steps::new(encoder, &mut params, tokens);
        let features = cfg.target_layers.len() * cfg.n_embd;
        steps.vectors(&kernels.products, &self.plain, at.features, features)?;
        multiply(
            &mut steps,
            kernels,
            &self.context_in,
            at.features,
            at.context,
        )?;
        let normed = norm(
            at.context,
            self.context_norm,
            at.context,
            cfg.n_embd,
            cfg.rms_eps,
        );
        let normal = (&kernels.norm, 1);
        steps.input(
            &kernels.products,
            Input::Norm,
            normal,
            &self.plain,
            &normed,
            0,
        )?;
        let (k, v) = (at.context_kv, at.context_kv.after(cfg.kv_dim()));
        for (index, layer) in self.layers.iter().enumerate() {
            multiply(&mut steps, kernels, &layer.kv, at.context, k)?;
            let keys = [(k, layer.constants.k_norm, cfg.n_head_kv)];
            self.place(&mut steps, &keys, parts)?;
            self.store(&mut steps, parts, index, [k, v])?;
        }
        drop(steps);
        self.queue.write_buffer(&self.params, 0, &params.data);
        Ok(())
    }

    /// Normalise queries or keys, given with their gains and heads, and rotate them to their
    /// positions.
    fn place<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        vectors: &[(Region, u32, usize)],
        parts: &[Sequence<'a>],
    ) -> Result<(), EngineError> {
        let cfg = &self.cfg;
        let per_head = |&(a, gains, heads): &(Region, u32, usize)| StepParams {
            vectors: heads as u32,
            ..norm(a, gains, a, cfg.head_dim, cfg.rms_eps)
        };
        steps.together(|steps| {
            vectors.iter().try_for_each(|vector| {
                steps.run(&self.kernels.norm, &self.plain, &per_head(vector), vector.2)
            })
        })?;
        each(steps, parts, |steps, part| {
            vectors.iter().try_for_each(|&(a, gains, heads)| {
                let rotation = StepParams {
                    b: self.inv_freq / 4,
                    start: part.start as u32,
                    ..per_head(&(a.from_token(part.first), gains, heads))
                };
                let groups = (heads * cfg.head_dim).div_ceil(256);
                steps.run(&self.kernels.rope, &self.plain, &rotation, groups)
            })
        })
    }

    fn store<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        parts: &[Sequence<'a>],
        layer: usize,
        [k, v]: [Region; 2],
    ) -> Result<(), EngineError> {
        let kv_dim = self.cfg.kv_dim();
        each(steps, parts, |steps, part| {
            let [k, v] = [k, v].map(|a| a.from_token(part.first));
            let store = StepParams {
                start: part.start as u32,
                span: self.cfg.rows() as u32,
                ..gated(k, v, k, kv_dim)
            };
            let cache = &part.layers[layer];
            steps.run(&self.kernels.store, cache, &store, kv_dim.div_ceil(256))
        })
    }

    /// Fill in what follows the last token of every sequence. The [`DraftPart::tokens`]
    /// from [`DraftPart::start`] on are that token and the masks after it, and `embeddings`
    /// has a row for each of them. Returns where the hidden states of all guesses are, for
    /// the output matrix of the large model. The command buffer must be submitted before
    /// anything else happens here.
    pub(crate) fn encode_guesses(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        parts: &mut [DraftPart<'_>],
        embeddings: &[f32],
    ) -> Result<(&wgpu::Buffer, Region), EngineError> {
        let n = self.cfg.n_embd;
        let tokens: usize = parts.iter().map(|part| part.tokens).sum();
        let right = parts.iter().all(|part| (2..=FEW).contains(&part.tokens))
            && (1..=SEQUENCES).contains(&parts.len())
            && tokens <= ROWS
            && embeddings.len() == tokens * n;
        if !right {
            return Err(error("wrong number of tokens"));
        }
        for layer in &self.layers {
            let attention = [&layer.attn_conv, &layer.qkv, &layer.attn_output];
            let ffn = [&layer.ffn_conv, &layer.ffn_in, &layer.ffn_down];
            for weights in attention.into_iter().chain(ffn).flatten() {
                let products = &mut self.kernels.products;
                products.prepare(&self.device, &weights.matrix, tokens);
            }
        }
        let guesses = tokens - parts.len();
        for weights in &self.selector {
            let products = &mut self.kernels.products;
            products.prepare(&self.device, &weights.matrix, guesses);
        }
        for part in &mut *parts {
            part.cache.write(part.start + part.tokens, self.cfg.rows());
        }
        // The last place of a block sees less than the first, if something is missing.
        let seen: Vec<usize> = parts
            .iter()
            .map(|part| match part.cache.known.start {
                0 => self.cfg.seen(),
                first => (part.start + 1 - first).min(self.cfg.seen()),
            })
            .collect();

        let (cfg, at) = (&self.cfg, &self.places);
        let parts = &Sequence::all(parts);
        let x = bytemuck::cast_slice(embeddings);
        self.queue.write_buffer(&self.scratch, at.x.byte(), x);
        let mut params = self.writer();
        let mut steps = Steps::new(encoder, &mut params, tokens);
        for (index, layer) in self.layers.iter().enumerate() {
            self.encode_layer(&mut steps, (index, layer), parts, &seen)?;
        }
        let kernels = &self.kernels;
        steps.together(|steps| {
            for (skipped, part) in parts.iter().enumerate() {
                steps.tokens = part.tokens - 1;
                let x = at.x.from_token(part.first + 1);
                let hidden = at.hidden.from_token(part.first - skipped);
                let last = norm(x, self.output_norm, hidden, n, cfg.rms_eps);
                steps.run(&kernels.norm, &self.plain, &last, 1)?;
            }
            Ok(())
        })?;
        steps.tokens = guesses;
        steps.vectors(&kernels.products, &self.plain, at.hidden, n)?;
        multiply(&mut steps, kernels, &self.selector, at.hidden, at.gates)?;
        drop(steps);
        self.queue.write_buffer(&self.params, 0, &params.data);
        let bytes = (guesses * cfg.rank * 4) as u64;
        encoder.copy_buffer_to_buffer(&self.scratch, at.gates.byte(), &self.gates, 0, bytes);
        Ok((&self.scratch, at.hidden))
    }

    fn encode_layer<'a>(
        &'a self,
        steps: &mut Steps<'a, '_>,
        (index, layer): (usize, &'a Layer),
        parts: &[Sequence<'a>],
        seen: &[usize],
    ) -> Result<(), EngineError> {
        let (cfg, at, kernels, plain) = (&self.cfg, &self.places, &self.kernels, &self.plain);
        let products = &kernels.products;
        let (n, constants) = (cfg.n_embd, &layer.constants);
        let groups = n.div_ceil(256);
        // The convolution before what it surrounds, and the one after it.
        let conv = |base: u32, side: usize, from: Region, to: Region| StepParams {
            vectors: cfg.conv_taps as u32,
            start: base / 4 + (side * cfg.conv_taps * n / 4) as u32,
            span: (cfg.conv_group / 4) as u32,
            ..gated(from, at.conv.after(side * cfg.conv_floats() / 2), to, n)
        };
        // It takes the token before, so every sequence has its own.
        let convolve = |steps: &mut Steps<'a, '_>, kernel, base, side, from: Region, to: Region| {
            each(steps, parts, |steps, part| {
                let [from, to] = [from, to].map(|a| a.from_token(part.first));
                let params = conv(base, side, from, to);
                let b = params.b + part.first as u32 * params.b_step;
                steps.run(kernel, plain, &StepParams { b, ..params }, groups)
            })
        };

        let input = norm(at.x, constants.attn_norm, at.h, n, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        steps.vectors(products, plain, at.h, n)?;
        multiply(steps, kernels, &layer.attn_conv, at.h, at.conv)?;
        let (before, after) = (&kernels.convolve, &kernels.add_convolved);
        convolve(steps, before, constants.attn_conv, 0, at.h, at.input)?;
        steps.vectors(products, plain, at.input, n)?;
        multiply(steps, kernels, &layer.qkv, at.input, at.qkv)?;
        let (q, k) = (at.qkv, at.qkv.after(cfg.q_dim()));
        let vectors = [
            (q, constants.q_norm, cfg.n_head),
            (k, constants.k_norm, cfg.n_head_kv),
        ];
        self.place(steps, &vectors, parts)?;
        self.store(steps, parts, index, [k, k.after(cfg.kv_dim())])?;
        let attention = |part: &Sequence<'_>, seen: usize| AttendParams {
            q: q.from_token(part.first).at,
            out: at.attn.from_token(part.first).at,
            keys: 0,
            values: (cfg.kv_dim() / 4) as u32,
            kv_heads: cfg.n_head_kv as u32,
            kv_step: (cfg.kv_dim() / 2) as u32,
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            parts: at.parts.from_token(part.first).at,
            span: cfg.rows() as u32,
            window: seen as u32,
            start: part.start as u32,
            tokens: part.tokens as u32,
            q_step: q.step,
            out_step: at.attn.step,
            both: u32::from(!cfg.causal),
            ..Default::default()
        };
        steps.together(|steps| {
            parts.iter().zip(seen).try_for_each(|(part, &seen)| {
                let params = attention(part, seen);
                kernels.attention.share(steps, &part.layers[index], params)
            })
        })?;
        steps.together(|steps| {
            parts.iter().zip(seen).try_for_each(|(part, &seen)| {
                let (cache, params) = (&part.layers[index], attention(part, seen));
                kernels.attention.merge(steps, cache, cfg.n_head, params)
            })
        })?;
        steps.vectors(products, plain, at.attn, cfg.q_dim())?;
        multiply(steps, kernels, &layer.attn_output, at.attn, at.out)?;
        convolve(steps, after, constants.attn_conv, 1, at.out, at.x)?;

        let input = norm(at.x, constants.ffn_norm, at.h, n, cfg.rms_eps);
        steps.run(&kernels.norm, plain, &input, 1)?;
        steps.vectors(products, plain, at.h, n)?;
        multiply(steps, kernels, &layer.ffn_conv, at.h, at.conv)?;
        convolve(steps, before, constants.ffn_conv, 0, at.h, at.input)?;
        steps.vectors(products, plain, at.input, n)?;
        multiply(steps, kernels, &layer.ffn_in, at.input, at.ffn)?;
        let gates = gated(at.ffn, at.ffn.after(cfg.n_ff), at.ffn, cfg.n_ff);
        let gate = (&kernels.silu_gate, cfg.n_ff.div_ceil(256));
        steps.input(products, Input::Silu, gate, plain, &gates, 0)?;
        multiply(steps, kernels, &layer.ffn_down, at.ffn, at.out)?;
        convolve(steps, after, constants.ffn_conv, 1, at.out, at.x)
    }

    /// The [`Self::gates`] after the pass is done, so many floats for each sequence.
    pub(crate) fn read_gates(&self, floats: &[usize]) -> Result<Vec<Vec<f32>>, EngineError> {
        read_parts(&self.device, &self.gates, floats)
    }

    /// The candidates for a guess, from the logits of all tokens.
    pub(crate) fn candidates(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let known = &logits[..logits.len().min(self.cfg.n_vocab)];
        let candidates = largest(known, self.cfg.top_k).into_iter();
        candidates.map(|id| (id, known[id as usize])).collect()
    }

    /// The guesses after `anchor`, from the [`Self::candidates`] for each of them by the
    /// logits that the output matrix of the large model gave for the hidden states of
    /// [`Self::encode_guesses`], and from their part of [`Self::read_gates`]. They are
    /// chosen with `taste`, or as the most likely ones.
    pub(crate) fn choose(
        &self,
        anchor: u32,
        candidates: &[Vec<(u32, f32)>],
        gates: &[f32],
        taste: Option<&Taste>,
    ) -> Result<Vec<Draft>, EngineError> {
        let cfg = &self.cfg;
        let mut taste = taste.cloned();
        let code = |table: &str, token: u32| {
            let row = self.file.tensor_row_f32(table, token as usize);
            row.map_err(|err| error(err.to_string()))
        };
        let mut before = anchor;
        let mut drafts = Vec::with_capacity(candidates.len());
        for (candidates, gates) in candidates.iter().zip(gates.chunks_exact(cfg.rank)) {
            if before as usize >= cfg.n_vocab {
                break;
            }
            let mut follows = code("selector_predecessor.weight", before)?;
            for (value, gate) in follows.iter_mut().zip(gates) {
                *value *= gate;
            }
            let mut best = (before, f32::NEG_INFINITY);
            let mut scores: Vec<(u32, f32)> = Vec::with_capacity(cfg.top_k);
            for &(token, logit) in candidates {
                let mut score = logit * cfg.logit_scale;
                if cfg.logit_cap > 0.0 {
                    score = cfg.logit_cap * (score / cfg.logit_cap).tanh();
                }
                let successor = code("selector_successor.weight", token)?;
                score += follows
                    .iter()
                    .zip(&successor)
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                if score > best.1 {
                    best = (token, score);
                }
                scores.push((token, score));
            }
            let total: f32 = scores.iter().map(|(_, score)| (score - best.1).exp()).sum();
            if !total.is_finite() || total <= 0.0 {
                break;
            }
            let mut draft = Draft {
                token: best.0,
                probability: 1.0 / total,
            };
            if let Some(taste) = &mut taste {
                let Some((chosen, probability)) = taste.choose(&scores) else {
                    break;
                };
                draft = Draft {
                    token: scores[chosen].0,
                    probability,
                };
            }
            before = draft.token;
            drafts.push(draft);
        }
        Ok(drafts)
    }
}

/// Tokens of a sequence in a pass.
pub(crate) struct DraftPart<'a> {
    pub(crate) cache: &'a mut DraftCache,
    /// Position of the first one.
    pub(crate) start: usize,
    pub(crate) tokens: usize,
}

/// The same while the steps are recorded.
struct Sequence<'a> {
    layers: &'a [wgpu::BindGroup],
    start: usize,
    /// First token among those of the pass.
    first: usize,
    tokens: usize,
}

impl<'a> Sequence<'a> {
    fn all(parts: &'a [DraftPart<'_>]) -> Vec<Self> {
        let mut first = 0;
        let sequence = |part: &'a DraftPart<'_>| {
            let sequence = Self {
                layers: &part.cache.layers,
                start: part.start,
                first,
                tokens: part.tokens,
            };
            first += part.tokens;
            sequence
        };
        parts.iter().map(sequence).collect()
    }
}

/// Steps for one sequence after the other, which do not wait for each other.
fn each<'a>(
    steps: &mut Steps<'a, '_>,
    parts: &[Sequence<'a>],
    mut step: impl FnMut(&mut Steps<'a, '_>, &Sequence<'a>) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let tokens = steps.tokens;
    let result = steps.together(|steps| {
        parts.iter().try_for_each(|part| {
            steps.tokens = part.tokens;
            step(steps, part)
        })
    });
    steps.tokens = tokens;
    result
}

/// All matrices for the vectors at `from`.
fn multiply<'a>(
    steps: &mut Steps<'a, '_>,
    kernels: &'a Kernels,
    matrices: &'a [Weights],
    from: Region,
    to: Region,
) -> Result<(), EngineError> {
    steps.together(|steps| {
        matrices.iter().try_for_each(|weights| {
            let matrix = (&weights.matrix, &*weights.bindings);
            steps.multiply(&kernels.products, matrix, from, to.after(weights.at))
        })
    })
}

/// Indices of the `count` largest values.
fn largest(values: &[f32], count: usize) -> Vec<u32> {
    // In blocks, because hardly any of them has a value that counts.
    const BLOCK: usize = 64;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(count + 1);
    let mut least = f32::NEG_INFINITY;
    for (block, values) in values.chunks(BLOCK).enumerate() {
        let most = values.iter().fold(
            f32::NEG_INFINITY,
            |most, &v| if v > most { v } else { most },
        );
        if most <= least {
            continue;
        }
        for (i, &value) in values.iter().enumerate() {
            if value > least {
                let at = top.partition_point(|&(other, _)| other >= value);
                top.insert(at, (value, (block * BLOCK + i) as u32));
                if top.len() > count {
                    top.pop();
                }
                if top.len() == count {
                    least = top[count - 1].0;
                }
            }
        }
    }
    top.into_iter().map(|(_, index)| index).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::on_demand::tests::noise;
    use half::f16;
    use loki_gguf::{GgmlType, GgufBuilder};

    const N: usize = 128;
    const FF: usize = 256;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD: usize = 32;
    const LAYERS: usize = 2;
    const TAPS: usize = 2;
    const GROUP: usize = 16;
    const RANK: usize = 32;
    const VOCAB: usize = 64;
    const WINDOW: usize = 48;
    const EPS: f32 = 1e-5;
    const THETA: f32 = 10_000.0;

    fn small_model(causal: bool, ty: GgmlType) -> GgufFile {
        random_model([N, GROUP, VOCAB, WINDOW], [1, 3], causal, ty)
    }

    /// A model of random weights for a large one with these values per token and tokens,
    /// from which it takes the hidden states before the layers `targets`. It remembers
    /// `window` positions, and its matrices have the type `ty`.
    pub(crate) fn random_model(
        [n_embd, group, n_vocab, window]: [usize; 4],
        targets: [i32; 2],
        causal: bool,
        ty: GgmlType,
    ) -> GgufFile {
        let mut file = GgufBuilder::new();
        file.add_metadata("general.architecture", Value::String("dflash".into()));
        for (key, value) in [
            ("embedding_length", n_embd),
            ("feed_forward_length", FF),
            ("block_count", LAYERS),
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", KV_HEADS),
            ("attention.key_length", HEAD),
            ("attention.sliding_window", window),
            ("block_size", 8),
            ("conv_kernel_size", TAPS),
            ("conv_group_size", group),
            ("selector_rank", RANK),
            ("selector_top_k", 4),
        ] {
            file.add_metadata(format!("dflash.{key}"), Value::U32(value as u32));
        }
        file.add_metadata("dflash.attention.causal", Value::Bool(causal));
        file.add_metadata("dflash.rope.freq_base", Value::F32(THETA));
        let eps = "dflash.attention.layer_norm_rms_epsilon";
        file.add_metadata(eps, Value::F32(EPS));
        let layers = Value::Array {
            ty: Value::I32(0).type_id(),
            values: targets.map(Value::I32).to_vec(),
        };
        file.add_metadata("dflash.target_layers", layers);
        file.add_metadata("tokenizer.ggml.mask_token_id", Value::U32(5));
        let mut seed = 0;
        let mut tensor = |name: String, dims: &[usize], scale: f32, base: f32| {
            seed += 1;
            let values = noise(seed, dims.iter().product());
            let values: Vec<f32> = values.iter().map(|v| base + scale * v).collect();
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            // Some matrices for the same vectors have different types.
            let mixed = name.contains("ffn_up") || name.contains("attn_v");
            let ty = if mixed && n_embd == N {
                GgmlType::Q8_0
            } else if dims.len() == 2 && !name.contains("cessor") {
                ty
            } else {
                GgmlType::F32
            };
            file.add_f32_tensor(name, &dims, ty, &values).unwrap();
        };
        let conv = 2 * TAPS * n_embd / group;
        for layer in 0..LAYERS {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            tensor(name("attn_norm.weight"), &[n_embd], 0.3, 1.0);
            tensor(name("ffn_norm.weight"), &[n_embd], 0.3, 1.0);
            tensor(name("attn_q_norm.weight"), &[HEAD], 0.3, 1.0);
            tensor(name("attn_k_norm.weight"), &[HEAD], 0.3, 1.0);
            tensor(name("attn_conv_base"), &[n_embd, TAPS, 2], 0.5, 0.5);
            tensor(name("ffn_conv_base"), &[n_embd, TAPS, 2], 0.5, 0.5);
            tensor(name("attn_conv_proj.weight"), &[n_embd, conv], 0.05, 0.0);
            tensor(name("ffn_conv_proj.weight"), &[n_embd, conv], 0.05, 0.0);
            tensor(name("attn_q.weight"), &[n_embd, HEADS * HEAD], 0.2, 0.0);
            tensor(name("attn_k.weight"), &[n_embd, KV_HEADS * HEAD], 0.2, 0.0);
            tensor(name("attn_v.weight"), &[n_embd, KV_HEADS * HEAD], 0.2, 0.0);
            tensor(
                name("attn_output.weight"),
                &[HEADS * HEAD, n_embd],
                0.2,
                0.0,
            );
            tensor(name("ffn_gate.weight"), &[n_embd, FF], 0.2, 0.0);
            tensor(name("ffn_up.weight"), &[n_embd, FF], 0.2, 0.0);
            tensor(name("ffn_down.weight"), &[FF, n_embd], 0.1, 0.0);
        }
        tensor("fc.weight".into(), &[2 * n_embd, n_embd], 0.1, 0.0);
        tensor("enc.output_norm.weight".into(), &[n_embd], 0.3, 1.0);
        tensor("output_norm.weight".into(), &[n_embd], 0.3, 1.0);
        tensor("selector_hidden.weight".into(), &[n_embd, RANK], 0.1, 0.0);
        tensor(
            "selector_predecessor.weight".into(),
            &[RANK, n_vocab],
            1.0,
            0.0,
        );
        tensor(
            "selector_successor.weight".into(),
            &[RANK, n_vocab],
            1.0,
            0.0,
        );
        GgufFile::from_bytes(file.build().unwrap()).unwrap()
    }

    /// The reference implementation without any cache, value by value.
    struct Reference<'a>(&'a GgufFile);

    impl Reference<'_> {
        fn times(&self, name: &str, x: &[f32]) -> Vec<f32> {
            let weights = self.0.tensor_f32(&format!("{name}.weight")).unwrap();
            let rows = weights.chunks_exact(x.len());
            rows.map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        }

        fn normed(&self, name: &str, x: &[f32]) -> Vec<f32> {
            let gains = self.0.tensor_f32(&format!("{name}.weight")).unwrap();
            let square = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let vectors = x.chunks_exact(gains.len()).flat_map(|x| {
                let scale = 1.0 / (square(x) + EPS).sqrt();
                x.iter().zip(&gains).map(move |(v, gain)| v * scale * gain)
            });
            vectors.collect()
        }

        /// Heads after norm and rotation, whose pairs are half a head apart.
        fn placed(&self, name: &str, x: &[f32], position: usize) -> Vec<f32> {
            let mut out = self.normed(name, x);
            for head in out.chunks_exact_mut(HEAD) {
                for i in 0..HEAD / 2 {
                    let frequency = THETA.powf(-(i as f32) / (HEAD / 2) as f32);
                    let (sin, cos) = (position as f32 * frequency).sin_cos();
                    let (a, b) = (head[i], head[i + HEAD / 2]);
                    head[i] = a * cos - b * sin;
                    head[i + HEAD / 2] = b * cos + a * sin;
                }
            }
            out
        }

        fn convolved(
            &self,
            base: &str,
            x: &[Vec<f32>],
            dynamic: &[Vec<f32>],
            side: usize,
        ) -> Vec<Vec<f32>> {
            let base = self.0.tensor_f32(base).unwrap();
            let groups = N / GROUP;
            let value = |t: usize, i: usize| {
                let taps = (0..TAPS.min(t + 1)).map(|tap| {
                    let dynamic = dynamic[t][(side * TAPS + tap) * groups + i / GROUP];
                    (base[(side * TAPS + tap) * N + i] + dynamic) * x[t - tap][i]
                });
                taps.sum()
            };
            (0..x.len())
                .map(|t| (0..N).map(|i| value(t, i)).collect())
                .collect()
        }

        /// Hidden states of a block at position `start` with the features of `context`,
        /// the tokens before it.
        fn block(
            &self,
            context: &[Vec<f32>],
            x: &[Vec<f32>],
            window: usize,
            causal: bool,
        ) -> Vec<Vec<f32>> {
            let start = context.len();
            let context = context
                .iter()
                .map(|features| self.normed("enc.output_norm", &self.times("fc", features)));
            let context: Vec<Vec<f32>> = context.collect();
            let mut x = x.to_vec();
            let halves = |v: Vec<f32>| -> Vec<f32> {
                v.into_iter().map(|v| f16::from_f32(v).to_f32()).collect()
            };
            for layer in 0..LAYERS {
                let name = |suffix: &str| format!("blk.{layer}.{suffix}");
                let each = |f: &dyn Fn(&[f32]) -> Vec<f32>, x: &[Vec<f32>]| -> Vec<Vec<f32>> {
                    x.iter().map(|x| f(x)).collect()
                };
                let h = each(&|x| self.normed(&name("attn_norm"), x), &x);
                let dynamic = each(&|x| self.times(&name("attn_conv_proj"), x), &h);
                let input = self.convolved(&name("attn_conv_base"), &h, &dynamic, 0);
                let seen: Vec<(Vec<f32>, Vec<f32>)> = context
                    .iter()
                    .chain(&input)
                    .enumerate()
                    .map(|(position, x)| {
                        let k = self.times(&name("attn_k"), x);
                        let k = self.placed(&name("attn_k_norm"), &k, position);
                        (halves(k), halves(self.times(&name("attn_v"), x)))
                    })
                    .collect();
                let attend = |t: usize| {
                    let position = start + t;
                    let q = self.times(&name("attn_q"), &input[t]);
                    let q = self.placed(&name("attn_q_norm"), &q, position);
                    let mut out = Vec::new();
                    for (head, q) in q.chunks_exact(HEAD).enumerate() {
                        let at = head / (HEADS / KV_HEADS) * HEAD;
                        let visible = (0..seen.len()).filter(|&other| {
                            other + window > position && (other <= position || !causal)
                        });
                        let weights: Vec<(usize, f32)> = visible
                            .map(|other| {
                                let k = &seen[other].0[at..at + HEAD];
                                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                                (other, (dot / (HEAD as f32).sqrt()).exp())
                            })
                            .collect();
                        let total: f32 = weights.iter().map(|(_, w)| w).sum();
                        out.extend((at..at + HEAD).map(|i| {
                            let values = weights.iter().map(|(other, w)| w * seen[*other].1[i]);
                            values.sum::<f32>() / total
                        }));
                    }
                    self.times(&name("attn_output"), &out)
                };
                let out: Vec<Vec<f32>> = (0..x.len()).map(attend).collect();
                let out = self.convolved(&name("attn_conv_base"), &out, &dynamic, 1);
                for (x, out) in x.iter_mut().zip(&out) {
                    x.iter_mut().zip(out).for_each(|(x, out)| *x += out);
                }
                let h = each(&|x| self.normed(&name("ffn_norm"), x), &x);
                let dynamic = each(&|x| self.times(&name("ffn_conv_proj"), x), &h);
                let input = self.convolved(&name("ffn_conv_base"), &h, &dynamic, 0);
                let out = each(
                    &|x| {
                        let gate = self.times(&name("ffn_gate"), x);
                        let up = self.times(&name("ffn_up"), x);
                        let gated = gate
                            .iter()
                            .zip(&up)
                            .map(|(g, u)| g / (1.0 + (-g).exp()) * u);
                        self.times(&name("ffn_down"), &gated.collect::<Vec<f32>>())
                    },
                    &input,
                );
                let out = self.convolved(&name("ffn_conv_base"), &out, &dynamic, 1);
                for (x, out) in x.iter_mut().zip(&out) {
                    x.iter_mut().zip(out).for_each(|(x, out)| *x += out);
                }
            }
            x.iter().map(|x| self.normed("output_norm", x)).collect()
        }

        /// The path through the candidates of all places.
        fn walk(&self, anchor: u32, hidden: &[Vec<f32>], logits: &[Vec<f32>]) -> Vec<u32> {
            let before = self.0.tensor_f32("selector_predecessor.weight").unwrap();
            let after = self.0.tensor_f32("selector_successor.weight").unwrap();
            let mut token = anchor as usize;
            let step = |(hidden, logits): (&Vec<f32>, &Vec<f32>)| {
                let gate = self.times("selector_hidden", hidden);
                let mut order: Vec<usize> = (0..VOCAB).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let score = |&next: &usize| {
                    let pair = (0..RANK)
                        .map(|i| before[token * RANK + i] * gate[i] * after[next * RANK + i]);
                    logits[next] + pair.sum::<f32>()
                };
                let best = order[..4]
                    .iter()
                    .max_by(|a, b| score(a).total_cmp(&score(b)));
                token = *best.unwrap();
                token as u32
            };
            hidden.iter().zip(logits).map(step).collect()
        }
    }

    #[test]
    fn damaged_files_are_errors() {
        let gpu = crate::gpu::test_shared_device().ok();
        let model = small_model(false, GgmlType::Q8_0);
        let works = crate::damage::endure(&model, 0, 300, |bytes| {
            let file = DraftFile::new(GgufFile::from_bytes(bytes)?)?;
            if let Some((_, device, queue)) = &gpu {
                DraftModel::new(device, queue, file)?.new_cache()?;
            }
            Ok::<_, EngineError>(())
        });
        println!("{works} of 300 still load");
    }

    #[test]
    fn guesses_match_the_reference() {
        let Ok((_, device, queue)) = crate::gpu::test_shared_device() else {
            eprintln!("no GPU, skipped");
            return;
        };
        for (causal, ty) in [
            (false, GgmlType::F32),
            (true, GgmlType::F32),
            (false, GgmlType::Q8_0),
            (true, GgmlType::Q8_0),
        ] {
            let file = DraftFile::new(small_model(causal, ty)).unwrap();
            let source = small_model(causal, ty);
            // Matrix units take half floats.
            let tolerance = if ty == GgmlType::F32 { 4e-3 } else { 1e-2 };
            let reference = Reference(&source);
            let mut model = DraftModel::new(&device, &queue, file).unwrap();
            let mut caches = [0; 2].map(|_| model.new_cache().unwrap());
            assert!(!model.knows(&caches[0], 0));
            let mut contexts: [Vec<Vec<f32>>; 2] = Default::default();
            let mut seed = 1000;
            let mut vectors = |count: usize, floats: usize| -> Vec<Vec<f32>> {
                seed += 1;
                noise(seed, count * floats)
                    .chunks_exact(floats)
                    .map(<[f32]>::to_vec)
                    .collect()
            };
            // The model leaves room for a pass in the ring.
            const SEEN: usize = WINDOW - FEW;
            // For two sequences: length to go back to, new tokens in the context, guesses,
            // and what a token sees. Before the sixth round, the ring of the first one has
            // lost the positions before 37.
            let rounds = [
                [(0, 30, 4, SEEN), (0, 12, 2, SEEN)],
                [(30, 3, 7, SEEN), (12, 20, 7, SEEN)],
                [(31, 5, 1, SEEN), (32, 1, 3, SEEN)],
                [(36, 40, 4, SEEN), (33, 30, 1, SEEN)],
                [(76, 1, 7, SEEN), (63, 3, 5, SEEN)],
                [(60, 2, 3, 63 - 37), (66, 45, 7, SEEN)],
                [(62, 45, 4, SEEN), (111, 2, 2, SEEN)],
            ];
            for (round, both) in rounds.into_iter().enumerate() {
                // Together in either order, or one after the other.
                let passes: &[&[usize]] = match round % 3 {
                    0 => &[&[0, 1]],
                    1 => &[&[1], &[0]],
                    _ => &[&[1, 0]],
                };
                for &pass in passes {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    let mut token = 0;
                    for &which in pass {
                        let (kept, new, ..) = both[which];
                        let features = vectors(new, 2 * N);
                        let (buffer, at) = model.features(0);
                        for features in &features {
                            let at = at.from_token(token).byte();
                            queue.write_buffer(buffer, at, bytemuck::cast_slice(features));
                            token += 1;
                        }
                        contexts[which].truncate(kept);
                        contexts[which].extend(features);
                    }
                    let mut parts =
                        self::parts(&mut caches, pass, |which| (both[which].0, both[which].1));
                    model.encode_context(&mut encoder, &mut parts).unwrap();
                    queue.submit(Some(encoder.finish()));
                    for &which in pass {
                        let length = contexts[which].len();
                        assert!(model.knows(&caches[which], length));
                        assert!(!model.knows(&caches[which], length + 1));
                    }

                    let blocks: Vec<Vec<Vec<f32>>> = pass
                        .iter()
                        .map(|&which| vectors(both[which].2 + 1, N))
                        .collect();
                    let mut encoder = device.create_command_encoder(&Default::default());
                    let mut parts = self::parts(&mut caches, pass, |which| {
                        (contexts[which].len(), both[which].2 + 1)
                    });
                    let x = blocks.concat().concat();
                    let guessed = model.encode_guesses(&mut encoder, &mut parts, &x);
                    let (buffer, at) = guessed.unwrap();
                    let guesses: Vec<usize> = pass.iter().map(|&which| both[which].2).collect();
                    let floats: Vec<usize> = guesses.iter().map(|guesses| guesses * N).collect();
                    let bytes = (floats.iter().sum::<usize>() * 4) as u64;
                    let staging = device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: bytes,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    encoder.copy_buffer_to_buffer(buffer, at.byte(), &staging, 0, bytes);
                    queue.submit(Some(encoder.finish()));
                    let got = read_parts(&device, &staging, &floats).unwrap();
                    let rank = model.cfg.rank;
                    let gates: Vec<usize> = guesses.iter().map(|guesses| guesses * rank).collect();
                    let gates = model.read_gates(&gates).unwrap();
                    for (at, &which) in pass.iter().enumerate() {
                        let (kept, new, guesses, window) = both[which];
                        let want = reference.block(&contexts[which], &blocks[at], window, causal);
                        let rows = got[at].chunks_exact(N).zip(&want[1..]);
                        for (token, (got, want)) in rows.enumerate() {
                            for (got, want) in got.iter().zip(want) {
                                assert!(
                                    (got - want).abs() < tolerance,
                                    "causal {causal}, sequence {which}, {new} after {kept}, \
                                     guess {token}: {got}, not {want}"
                                );
                            }
                        }
                        let logits: Vec<Vec<f32>> = vectors(guesses, VOCAB);
                        let candidates = logits.iter().map(|logits| model.candidates(logits));
                        let candidates: Vec<_> = candidates.collect();
                        let drafts = model.choose(7, &candidates, &gates[at], None);
                        let drafts = drafts.unwrap();
                        let tokens: Vec<u32> = drafts.iter().map(|draft| draft.token).collect();
                        assert_eq!(tokens, reference.walk(7, &want[1..], &logits));
                        assert!(drafts.iter().all(|d| (0.25..=1.0).contains(&d.probability)));
                    }
                }
            }
        }
    }

    /// Those of the sequences in `pass`, in that order, with their first position and
    /// number of tokens.
    fn parts<'a>(
        caches: &'a mut [DraftCache; 2],
        pass: &[usize],
        tokens: impl Fn(usize) -> (usize, usize),
    ) -> Vec<DraftPart<'a>> {
        let mut caches = caches.each_mut().map(Some);
        let part = |&which: &usize| {
            let (start, tokens) = tokens(which);
            DraftPart {
                cache: caches[which].take().expect("each sequence once"),
                start,
                tokens,
            }
        };
        pass.iter().map(part).collect()
    }

    #[test]
    fn the_largest_values_come_first() {
        let mut values = noise(9, 1000);
        values[999] = 3.0;
        values[64] = 2.0;
        values[7] = f32::NAN;
        let mut order: Vec<u32> = (0..1000).filter(|&i| i != 7).collect();
        order.sort_by(|&a, &b| values[b as usize].total_cmp(&values[a as usize]));
        assert_eq!(largest(&values, 16), order[..16]);
        assert_eq!(largest(&values[..3], 16).len(), 3);
    }
}
