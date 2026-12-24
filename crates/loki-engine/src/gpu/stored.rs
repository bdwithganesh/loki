//! Kernels for matrices that are in video memory the way the file has them.
//!
//! The formats of a file differ from matrix to matrix, and the kernels that take
//! several matrices at once need one pipeline for each combination.

use loki_gguf::GgufFile;

use crate::gpu_gemm;
use crate::planner::gpu_storage;
use crate::GpuWeightFormat;

/// Rows that a workgroup of these kernels takes of a matrix.
pub(super) const ROWS: usize = 4;
/// Workgroup width of `stored_matrix.wgsl`.
const LANES: usize = 32;

/// [`Layout::shape`] of the kernels for several tokens. Fewer invocations leave some of
/// a large GPU without work, and with more rows per workgroup there are too few of them.
/// Measured with 1 to 9 billion weights on an RTX 4080.
pub(super) const SEVERAL_SHAPE: [usize; 2] = [4, 32];

/// What the matrices in video memory are made of.
pub(super) struct Kinds {
    /// Of each matrix.
    weights: Vec<&'static str>,
    /// Combinations with a pipeline each, in that order.
    pub(super) matvec: Vec<[&'static str; 1]>,
    pub(super) qkv: Vec<[&'static str; 3]>,
    pub(super) gate_up: Vec<[&'static str; 2]>,
}

impl Kinds {
    /// `names` are the matrices to upload.
    pub(super) fn new(
        gguf: &GgufFile,
        names: &[String],
        format: GpuWeightFormat,
    ) -> Result<Self, String> {
        let mut weights = Vec::with_capacity(names.len());
        for name in names {
            let info = gguf
                .tensor(name)
                .ok_or_else(|| format!("tensor '{name}' missing"))?;
            weights.push(gpu_storage(info, format).map_err(|e| e.to_string())?.0);
        }
        let kind = |name: String| {
            let at = names.iter().position(|other| *other == name);
            at.map(|at| weights[at])
        };
        let (mut matvec, mut qkv, mut gate_up) = (Vec::new(), Vec::new(), Vec::new());
        for &kind in &weights {
            note(&mut matvec, [kind]);
        }
        for name in names {
            let Some(layer) = name.strip_suffix(".attn_q.weight") else {
                continue;
            };
            let kind = |part: &str| kind(format!("{layer}.{part}.weight"));
            if let (Some(q), Some(k), Some(v)) = (kind("attn_q"), kind("attn_k"), kind("attn_v")) {
                note(&mut qkv, [q, k, v]);
            }
            if let (Some(gate), Some(up)) = (kind("ffn_gate"), kind("ffn_up")) {
                note(&mut gate_up, [gate, up]);
            }
        }
        if gate_up.is_empty() {
            // Models with experts have none; the pipeline is there anyway.
            gate_up.push([weights[0]; 2]);
        }
        Ok(Self {
            weights,
            matvec,
            qkv,
            gate_up,
        })
    }

    /// Pipeline for the matrix `index`.
    pub(super) fn of_matrix(&self, index: usize) -> usize {
        find(&self.matvec, [self.weights[index]])
    }

    pub(super) fn of_qkv(&self, indices: [usize; 3]) -> usize {
        find(&self.qkv, indices.map(|index| self.weights[index]))
    }

    pub(super) fn of_gate_up(&self, indices: [usize; 2]) -> usize {
        find(&self.gate_up, indices.map(|index| self.weights[index]))
    }

    /// Kind of the matrix `index`.
    pub(super) fn kind(&self, index: usize) -> &'static str {
        self.weights[index]
    }

    /// The tables that the kernels expect at the start of the buffer of small vectors.
    pub(super) fn tables(&self) -> Vec<f32> {
        let grid = |kind: &&str| kind.starts_with("iq") && !kind.starts_with("iq4");
        if self.weights.iter().any(grid) {
            let words = gpu_gemm::table_words();
            words.into_iter().map(f32::from_bits).collect()
        } else {
            Vec::new()
        }
    }
}

fn note<T: PartialEq>(known: &mut Vec<T>, new: T) {
    if !known.contains(&new) {
        known.push(new);
    }
}

fn find<T: PartialEq>(known: &[T], wanted: T) -> usize {
    known
        .iter()
        .position(|other| *other == wanted)
        .expect("all combinations were noted")
}

/// How a bind group layout passes the matrices and the number of the tokens.
pub(super) struct Layout {
    /// Bindings of up to three matrices.
    pub(super) matrices: [u32; 3],
    /// Tokens per workgroup; one for the layout of single tokens.
    pub(super) tokens: usize,
    /// For several tokens: groups of four rows per workgroup, and the invocations that
    /// divide the columns.
    pub(super) shape: [usize; 2],
}

const PARAMS: &str = "struct Params { rows: u32, cols: u32, in_off: u32, out_off: u32, \
    bias_off: u32, _p0: u32, _p1: u32, _p2: u32 };";
const QKV_PARAMS: &str = "struct Params { rows_q: u32, rows_k: u32, rows_v: u32, cols: u32, \
    in_off: u32, q_out: u32, k_out: u32, v_out: u32, \
    q_bias: u32, k_bias: u32, v_bias: u32, _p0: u32 };";
const EMBED_PARAMS: &str = "struct Params { n_embd: u32, out_off: u32, _p0: u32, _p1: u32, \
    _p2: u32, _p3: u32, _p4: u32, _p5: u32 };";

const SOURCE: &str = include_str!("../shaders/stored_matrix.wgsl");
const SEVERAL: &str = include_str!("../shaders/stored_matrices.wgsl");

impl Layout {
    fn source(&self, entry: &str, params: &str, kinds: &[&str]) -> String {
        let several = self.tokens > 1 && entry != "embed";
        let text = if several { SEVERAL } else { SOURCE };
        self.source_from(text, entry, params, kinds)
    }

    /// Workgroups for matrices of so many rows, one after the other.
    pub(super) fn grid(&self, rows: &[usize]) -> (u32, u32) {
        let each = ROWS * self.shape[0];
        super::row_grid(rows.iter().map(|rows| rows.div_ceil(each)).sum())
    }

    /// The lines of `text` may end with a carriage return, as Git writes them on Windows.
    fn source_from(&self, text: &str, entry: &str, params: &str, kinds: &[&str]) -> String {
        let section = |name: &str| {
            let (_, after) = text
                .split_once(&format!("// ==== {name} ===="))
                .expect("stored_matrix.wgsl has all sections");
            after.split_once("\n// ==== ").map_or(after, |(it, _)| it)
        };
        let (common, _) = text
            .split_once("// ==== ")
            .expect("stored_matrix.wgsl has sections");
        let tokens = self.tokens;
        // Matrices whose products a workgroup needs at the same time.
        let together = if entry == "gate_up" { 2 } else { 1 };
        let [quads, blocks] = self.shape;
        let parts = if tokens == 1 {
            LANES * together
        } else {
            quads * blocks * together
        };
        let mut out = format!(
            "{params}\n@group(0) @binding(2) var<uniform> p: Params;\n\
             const TOKENS: u32 = {tokens}u;\n\
             const QUADS: u32 = {quads}u;\n\
             const BLOCKS: u32 = {blocks}u;\n\
             const PARTS: u32 = {parts}u;\n",
        );
        let names = ["a", "b", "c"];
        for (name, binding) in names.iter().zip(self.matrices).take(kinds.len()) {
            out.push_str(&format!(
                "@group(0) @binding({binding}) var<storage, read> weights_{name}: array<vec4<u32>>;\n"
            ));
        }
        let matrices: Vec<_> = names
            .iter()
            .take(kinds.len())
            .map(|name| (format!("{name}_"), format!("weights_{name}")))
            .collect();
        out.push_str(&gpu_gemm::weights_in(&matrices));
        out.push_str(common);
        if entry == "embed" {
            out.push_str(if tokens == 1 {
                "fn token_id(t: u32) -> u32 { return state.tokens; }\n"
            } else {
                "@group(0) @binding(6) var<storage, read> token_ids: array<u32>;\n\
                 fn token_id(t: u32) -> u32 { return token_ids[t]; }\n"
            });
            out.push_str(&section(entry).replace("KIND", kinds[0]));
            return out;
        }
        for (name, kind) in names.iter().zip(kinds) {
            let matrix = section("matrix");
            out.push_str(&matrix.replace("NAME", name).replace("KIND", kind));
        }
        out + section(entry)
    }

    pub(super) fn matvec(&self, kinds: [&str; 1]) -> String {
        self.source("matvec", PARAMS, &kinds)
    }

    pub(super) fn qkv(&self, kinds: [&str; 3]) -> String {
        self.source("qkv", QKV_PARAMS, &kinds)
    }

    pub(super) fn gate_up(&self, kinds: [&str; 2]) -> String {
        self.source("gate_up", PARAMS, &kinds)
    }

    pub(super) fn embed(&self, kind: &str) -> String {
        self.source("embed", EMBED_PARAMS, &[kind])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use loki_gguf::GgmlType::{self, *};

    use super::super::prompt::tests::{model, Shape, VOCAB};
    use super::super::{GpuShared, PendingReq};
    use super::{Layout, LANES, PARAMS, SOURCE};
    use crate::config::{GpuWeightFormat, KvCacheType, ModelConfig, MoeFastPath};

    /// A checkout with carriage returns once made every start fail.
    #[test]
    fn line_ends_do_not_matter() {
        let unix = SOURCE.replace('\r', "");
        let windows = unix.replace('\n', "\r\n");
        let layout = Layout {
            matrices: [1, 4, 5],
            tokens: 1,
            shape: [1, LANES],
        };
        for (entry, kinds) in [("matvec", 1), ("gate_up", 2)] {
            let kinds = &["Q4_K", "Q4_K"][..kinds];
            let source = |text| layout.source_from(text, entry, PARAMS, kinds);
            let with_returns = source(&windows);
            assert!(with_returns.contains("fn main("));
            assert_eq!(
                with_returns.replace('\r', ""),
                source(&unix).replace('\r', "")
            );
        }
    }

    /// All ways to run a model with the weights of the file give the same as single
    /// tokens with the decoded weights.
    #[test]
    fn stored_weights_match_decoded_ones() {
        if crate::gpu_headless::open().is_none() {
            eprintln!("no GPU, skipped");
            return;
        }
        let wide = |arch, heads, kv_heads| Shape {
            arch,
            embd: 256,
            heads,
            kv_heads,
            head: 64,
            ff: 512,
        };
        // Too narrow for the types with blocks of 256.
        let narrow = Shape {
            arch: "qwen2",
            embd: 192,
            heads: 6,
            kv_heads: 2,
            head: 32,
            ff: 320,
        };
        let cases: [(Shape, [GgmlType; 4]); 9] = [
            (wide("llama", 4, 2), [Q4_K, Q6_K, Q4_K, Q4_K]),
            (wide("qwen3", 4, 1), [Q5_K, Q8_0, Q6_K, Q5_K]),
            (wide("llama", 8, 4), [Q3_K, Q5_K, Q3_K, F16]),
            (wide("qwen2", 4, 4), [Q2_K, Q4_K, Q2_K, Q8_0]),
            (wide("llama", 4, 2), [IQ4_XS, Q5_K, IQ4_XS, Q6_K]),
            (wide("qwen3", 4, 2), [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS]),
            (narrow, [Q8_0, Q4_0, Q5_0, Q8_0]),
            (narrow, [Q4_1, IQ4_NL, Q5_1, Q4_0]),
            // Without a kernel, so as halves.
            (wide("llama", 4, 2), [Q4_K, F32, TQ2_0, BF16]),
        ];
        for (shape, types) in cases {
            let gguf = model(shape, types);
            let cfg = ModelConfig::from_gguf(&gguf).unwrap();
            let shared = |format, slots| {
                let shared = GpuShared::new(
                    &gguf,
                    cfg.clone(),
                    256,
                    format,
                    2,
                    KvCacheType::F16,
                    slots,
                    None,
                    1,
                    0,
                    None,
                    MoeFastPath::Off,
                );
                Arc::new(shared.unwrap())
            };
            let token = |pos: usize| ((pos * pos / 7 + pos) % VOCAB) as u32;
            let tokens: Vec<u32> = (0..150).map(token).collect();
            let mut decoded = shared(GpuWeightFormat::F32, 1).create_runner(0).unwrap();
            let wanted: Vec<Vec<f32>> = (0..)
                .zip(&tokens)
                .map(|(pos, &token)| decoded.forward_token(token, pos).unwrap().to_vec())
                .collect();
            let check = |got: &[f32], pos: usize, how: &str| {
                let want = &wanted[pos];
                let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert_eq!(got.len(), want.len());
                for (got, want) in got.iter().zip(want) {
                    assert!(
                        (got - want).abs() <= 4e-3 * size,
                        "{types:?}, {how}, position {pos}: {got} instead of {want}"
                    );
                }
            };

            let stored = shared(GpuWeightFormat::Auto, 2);
            assert_eq!(stored.weight_format, GpuWeightFormat::Auto);
            let mut single = stored.create_runner(0).unwrap();
            for (pos, &token) in tokens[..20].iter().enumerate() {
                check(single.forward_token(token, pos).unwrap(), pos, "single");
            }
            let mut batch = stored.create_runner(1).unwrap();
            let logits = batch.prefill_tokens(&tokens[..11], 0, true).unwrap();
            check(&logits.unwrap(), 10, "short prompt");
            let logits = batch.verify_tokens(&tokens[11..14], 11).unwrap();
            for (at, logits) in logits.chunks_exact(VOCAB).enumerate() {
                check(logits, 11 + at, "draft");
            }
            let logits = batch.prefill_tokens(&tokens[14..100], 14, true).unwrap();
            check(&logits.unwrap(), 99, "long prompt");
            assert!(stored.md.is_some());
            {
                let request = |pos: usize| PendingReq {
                    token: tokens[pos],
                    pos,
                    need_logits: true,
                    seq: 0,
                };
                let requests = [(0, request(20)), (1, request(100))];
                let results = stored.execute_multi_batch(&requests).unwrap();
                for ((_, request), logits) in requests.iter().zip(results) {
                    check(&logits.unwrap(), request.pos, "two sequences");
                }
            }
        }
    }
}
