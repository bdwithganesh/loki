//! Kernels that multiply a quantized matrix with the vectors of many tokens.
//!
//! One vector needs every weight once, so a GPU spends its time on loading and
//! decoding them. With many tokens that is done once for 16 of them, which makes
//! a product several times cheaper per token.

use loki_gguf::quant_tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID};
use loki_gguf::GgmlType;

/// Tokens and rows that a workgroup of these kernels handles.
pub(crate) const GROUP_TOKENS: usize = 16;
pub(crate) const GROUP_ROWS: usize = 64;
/// Workgroup memory that [`experts`] needs, which is more than for [`dense`].
pub(crate) const WORKGROUP_BYTES: u32 = 16_384;

const WEIGHTS: &str = include_str!("shaders/weights.wgsl");
const PRODUCT: &str = include_str!("shaders/gemm.wgsl");

/// Name of a weight type in the shaders.
pub(crate) fn kind(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => "f32",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q2_K => "q2k",
        GgmlType::Q3_K => "q3k",
        GgmlType::Q4_K => "q4k",
        GgmlType::Q5_K => "q5k",
        GgmlType::Q6_K => "q6k",
        GgmlType::IQ4_XS => "iq4_xs",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ2_XXS => "iq2_xxs",
        GgmlType::IQ2_XS => "iq2_xs",
        GgmlType::IQ1_M => "iq1_m",
        _ => return None,
    })
}

/// Whether the kernels can handle matrices of this shape.
pub(crate) fn fits(ty: GgmlType, rows: usize, cols: usize, row_bytes: usize) -> bool {
    kind(ty).is_some() && rows % 4 == 0 && cols % ty.block_size().max(64) == 0 && row_bytes % 4 == 0
}

/// Kernels `gate_up` and `down` for experts with these kinds of weights.
pub(crate) fn experts([gate, up, down]: [&str; 3]) -> String {
    let products = [
        ("gate", gate, "expert"),
        ("up", up, "expert"),
        ("down", down, "hidden"),
    ];
    source(&products, include_str!("shaders/gemm_experts.wgsl"))
}

/// Parameters of the kernel [`dense`]. Offsets and steps count words and are
/// multiples of 4, the ones of the weights excepted.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DenseParams {
    pub rows: u32,
    pub cols: u32,
    pub weights: u32,
    /// Vector of the first token, and the distance to the one of the next.
    pub x: u32,
    pub y: u32,
    pub x_step: u32,
    pub y_step: u32,
    pub tokens: u32,
    /// Distance between the matrices of two heads.
    pub head_words: u32,
    pub padding: [u32; 3],
}

/// Kernel `dense` for weights of `kind`. `bindings` declares `B0` (weights), `X`
/// and `Y` (vectors) and `TABLES` ([`table_words`]) next to the parameters at
/// binding 0.
pub(crate) fn dense(kind: &str, bindings: &str) -> String {
    let entry = include_str!("shaders/gemm_dense.wgsl");
    let params = "
struct DenseParams {
    rows: u32,
    cols: u32,
    weights: u32,
    x: u32,
    y: u32,
    x_step: u32,
    y_step: u32,
    tokens: u32,
    head_words: u32,
    _p0: u32,
    _p1: vec2<u32>,
};
@group(0) @binding(0) var<uniform> P: DenseParams;
";
    source(
        &[("dense", kind, "vector")],
        &format!("{params}{bindings}{entry}"),
    )
}

/// Workgroups of [`dense`] for `heads` matrices.
pub(crate) fn dense_grid(tokens: usize, rows: usize, heads: usize) -> (u32, u32, u32) {
    (
        tokens.div_ceil(GROUP_TOKENS) as u32,
        rows.div_ceil(GROUP_ROWS) as u32,
        heads as u32,
    )
}

/// The kernels of `entries` with the functions `product_NAME`, given as name, kind
/// of weights and name of the input.
fn source(products: &[(&str, &str, &str)], entries: &str) -> String {
    let (common, product) = PRODUCT
        .split_once("// ==== product ====")
        .expect("gemm.wgsl has a product section");
    let mut out = format!("{WEIGHTS}\n{common}\n");
    for (name, kind, input) in products {
        out.push_str(
            &product
                .replace("NAME", name)
                .replace("KIND", kind)
                .replace("SOURCE", input),
        );
    }
    out + entries
}

/// Grids of the IQ types, in the order that `weights.wgsl` expects in `TABLES`.
pub(crate) fn table_words() -> Vec<u32> {
    let pairs = |grid: &[u64]| -> Vec<u32> {
        let words = grid.iter().flat_map(|&v| [v as u32, (v >> 32) as u32]);
        words.collect()
    };
    let mut words = IQ3XXS_GRID.to_vec();
    words.extend(pairs(&IQ2XXS_GRID));
    words.extend(pairs(&IQ2XS_GRID));
    words.extend(pairs(&IQ1S_GRID));
    words
}
