//! Kernels for a step of several sequences at once, with one token of each.
//!
//! The matrices are the same for all of them, so the weights are loaded and decoded
//! once for up to 16 sequences. Each has its own position and cache, which the
//! attention finds in the metadata of its row.

use super::stored;
use super::{Compiler, GpuShared, Pipeline, MD_MAX_ROWS};
use crate::config::KvCacheType;
use crate::gpu_attention;

/// Sequences that share the loaded weights. There are so many sizes because a kernel
/// computes the products for all places of its tile, also for empty ones.
const TILES: [usize; 6] = [2, 4, 8, 12, 16, 20];

/// Most parts of the positions of a sequence. Fewer than for a single one, since the
/// other sequences give the GPU work as well.
const SPLITS: usize = 64;

/// The attention with the bindings of the kernels for several sequences.
const ATTENTION: gpu_attention::Bindings = gpu_attention::Bindings {
    source: "
@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: AttendParams;
@group(0) @binding(3) var<storage, read_write> kv: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> row_meta: array<u32>;

fn first_position() -> u32 { return row_meta[ROWS + row]; }
fn token_count() -> u32 { return 1u; }
fn kv_offset() -> u32 { return row_meta[2u * ROWS + row] / 2u; }
",
    ring: false,
    splits: SPLITS,
    int8: false,
};

/// For the sequences of a step: the length of the lists in its metadata.
pub(super) fn with_rows(source: &str) -> String {
    format!("const ROWS: u32 = {MD_MAX_ROWS}u;\n{source}")
}

/// Kernels for matrices in the format of the file, for tiles of so many sequences.
struct Tile {
    layout: stored::Layout,
    /// One for each combination in [`stored::Kinds`].
    matvec: Vec<Pipeline>,
    qkv: Vec<Pipeline>,
    gate_up: Vec<Pipeline>,
}

pub(super) struct Products {
    tiles: Vec<Tile>,
}

/// A kernel and its grid.
type Tiled<'a> = (&'a wgpu::ComputePipeline, u32, u32, u32);

impl Products {
    pub(super) fn new(
        kinds: &stored::Kinds,
        batch: &Compiler<'_, '_>,
        qkv: &Compiler<'_, '_>,
    ) -> Self {
        let tiles = TILES.map(|tokens| {
            let [two, three] = [[4, 6, 0], [4, 5, 6]].map(|matrices| stored::Layout {
                matrices,
                tokens,
                shape: stored::SEVERAL_SHAPE,
            });
            let matvec = |&kinds: &_| batch.pipeline("loki-md-matrix", &two.matvec(kinds));
            let gate_up = |&kinds: &_| batch.pipeline("loki-md-gate-up", &two.gate_up(kinds));
            let qkv = |&kinds: &_| qkv.pipeline("loki-md-qkv", &three.qkv(kinds));
            Tile {
                matvec: kinds.matvec.iter().map(matvec).collect(),
                qkv: kinds.qkv.iter().map(qkv).collect(),
                gate_up: kinds.gate_up.iter().map(gate_up).collect(),
                layout: two,
            }
        });
        Self {
            tiles: tiles.into(),
        }
    }

    fn tiled(
        &self,
        rows: &[usize],
        sequences: usize,
        kernel: impl Fn(&Tile) -> &Pipeline,
    ) -> Tiled<'_> {
        let tiles = |tile: &Tile| sequences.div_ceil(tile.layout.tokens);
        // To load the weights takes about as long as 8 products with them.
        let cost = |tile: &&Tile| tiles(tile) * (8 + tile.layout.tokens);
        let tile = self.tiles.iter().min_by_key(cost).expect("not empty");
        let (x, y) = tile.layout.grid(rows);
        (kernel(tile), x, y, tiles(tile) as u32)
    }

    pub(super) fn matvec(&self, kernel: usize, rows: usize, sequences: usize) -> Tiled<'_> {
        self.tiled(&[rows], sequences, |tile| &tile.matvec[kernel])
    }

    pub(super) fn qkv(&self, kernel: usize, rows: [usize; 3], sequences: usize) -> Tiled<'_> {
        self.tiled(&rows, sequences, |tile| &tile.qkv[kernel])
    }

    pub(super) fn gate_up(&self, kernel: usize, rows: usize, sequences: usize) -> Tiled<'_> {
        self.tiled(&[rows], sequences, |tile| &tile.gate_up[kernel])
    }
}

impl GpuShared {
    /// Kernels `part` and `join` for several sequences, if they fit the model.
    pub(super) fn row_attention(&self, compiler: &Compiler<'_, '_>) -> Option<[Pipeline; 2]> {
        let cfg = &self.cfg;
        let fits = self.kv_type == KvCacheType::F16
            && cfg.key_len == cfg.value_len
            && gpu_attention::fits(cfg.key_len, cfg.gqa_group())
            && self.k_layer_words % 2 == 0
            && self.kv_layer_words % 2 == 0;
        fits.then(|| {
            let source = gpu_attention::source(cfg.key_len, cfg.gqa_group(), 1, ATTENTION);
            let source = with_rows(&source);
            ["part", "join"].map(|entry| compiler.entry("loki-md-attention", &source, entry))
        })
    }

    /// Floats that a sequence needs for the parts of [`Self::row_attention`].
    pub(super) fn row_part_floats(&self) -> usize {
        SPLITS * self.cfg.n_head * (self.cfg.key_len + 4)
    }
}

/// Parts for sequences of which the longest attends to `positions`.
pub(super) fn parts(positions: usize) -> u32 {
    gpu_attention::parts(positions, SPLITS)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use loki_gguf::GgmlType::{Q4_K, Q5_K, Q6_K, Q8_0};

    use super::super::prompt::tests::{model, Shape, VOCAB};
    use super::super::{GpuShared, PendingReq};
    use crate::config::{GpuWeightFormat, KvCacheType, ModelConfig, MoeFastPath};

    #[test]
    fn a_lost_gpu_is_not_replaced_by_another() {
        use super::super::is_same_gpu;
        assert!(is_same_gpu(None, "Radeon").is_ok());
        assert!(is_same_gpu(Some("GeForce"), "GeForce").is_ok());
        assert!(is_same_gpu(Some("GeForce"), "Radeon").is_err());
    }

    /// A step for many sequences gives what each of them gets alone, whatever their
    /// number, their lengths, and the formats of weights and cache.
    #[test]
    fn sequences_at_once_match_single_ones() {
        if crate::gpu_headless::open().is_none() {
            eprintln!("no GPU, skipped");
            return;
        }
        const SLOTS: usize = 23;
        let shape = |arch, heads, kv_heads| Shape {
            arch,
            embd: 256,
            heads,
            kv_heads,
            head: 64,
            ff: 512,
        };
        let cases = [
            (
                shape("qwen3", 4, 1),
                KvCacheType::F16,
                GpuWeightFormat::Auto,
            ),
            (
                shape("llama", 8, 4),
                KvCacheType::Int8,
                GpuWeightFormat::Auto,
            ),
            (shape("qwen2", 4, 2), KvCacheType::F16, GpuWeightFormat::F16),
            (
                shape("llama", 4, 4),
                KvCacheType::F16,
                GpuWeightFormat::Q8_0,
            ),
        ];
        for (shape, kv_type, format) in cases {
            let gguf = model(shape, [Q4_K, Q6_K, Q5_K, Q8_0]);
            let cfg = ModelConfig::from_gguf(&gguf).unwrap();
            let shared = GpuShared::new(
                &gguf,
                cfg,
                512,
                format,
                2,
                kv_type,
                SLOTS,
                None,
                1,
                0,
                None,
                MoeFastPath::Off,
            );
            let shared = Arc::new(shared.unwrap());
            assert!(shared.md.is_some(), "all slots fit into the shared cache");
            let mut requests = Vec::new();
            let mut wanted = Vec::new();
            let mut runners = Vec::new();
            for slot in 0..SLOTS {
                let token = |at: usize| ((at * at / 7 + at * (slot + 1)) % VOCAB) as u32;
                let pos = (slot * 137) % 480 + 1;
                let prompt: Vec<u32> = (0..pos).map(token).collect();
                let mut runner = shared.create_runner(slot).unwrap();
                runner.prefill_tokens(&prompt, 0, false).unwrap();
                wanted.push(runner.forward_token(token(pos), pos).unwrap().to_vec());
                runners.push(runner);
                let request = PendingReq {
                    token: token(pos),
                    pos,
                    need_logits: slot != 3,
                    seq: 0,
                };
                requests.push((slot, request));
            }
            for (first, count) in [(0, 2), (4, 3), (1, 5), (9, 9), (3, 13), (6, 17), (0, 23)] {
                let requests = &requests[first..first + count];
                let results = shared.execute_multi_batch(requests).unwrap();
                assert_eq!(results.len(), count);
                for ((slot, request), logits) in requests.iter().zip(results) {
                    let logits = logits.unwrap();
                    if !request.need_logits {
                        assert!(logits.is_empty());
                        continue;
                    }
                    let want = &wanted[*slot];
                    let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    assert_eq!(logits.len(), want.len());
                    for (got, want) in logits.iter().zip(want) {
                        assert!(
                            (got - want).abs() <= 4e-3 * size,
                            "{kv_type:?}, {format:?}, slot {slot} of {count}: {got} not {want}"
                        );
                    }
                }
            }
        }
    }
}
