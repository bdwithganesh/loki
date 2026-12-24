//! Attention kernels for caches of half floats, see `shaders/attention.wgsl`.

use bytemuck::{Pod, Zeroable};

/// Queries that a workgroup handles at most.
pub(crate) const QUERIES: usize = 16;
/// Most parts of the positions of a single token.
pub(crate) const SPLITS: usize = 256;
/// Positions per part, up to the most parts.
const PART: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct AttendParams {
    /// In vec4s of the scratch buffer.
    pub(crate) q: u32,
    pub(crate) out: u32,
    /// In pairs of words of the cache.
    pub(crate) keys: u32,
    pub(crate) values: u32,
    pub(crate) kv_heads: u32,
    /// Distance between the rows of two positions.
    pub(crate) kv_step: u32,
    pub(crate) scale: f32,
    /// Parts of a single token, in vec4s of the scratch buffer.
    pub(crate) parts: u32,
    /// Rows of the cache, and positions that a token sees. Only for [`Bindings`] with
    /// a ring.
    pub(crate) span: u32,
    pub(crate) window: u32,
    /// Position of the first token, and their number, if the bindings take them from
    /// here.
    pub(crate) start: u32,
    pub(crate) tokens: u32,
}

const PARAMS: &str = "
struct AttendParams {
    q: u32,
    out: u32,
    keys: u32,
    values: u32,
    kv_heads: u32,
    kv_step: u32,
    scale: f32,
    parts: u32,
    span: u32,
    window: u32,
    start: u32,
    tokens: u32,
};
";

/// Declarations of `p`, `act`, `kv`, `first_position`, `token_count` and `kv_offset`.
#[derive(Clone, Copy)]
pub(crate) struct Bindings {
    pub(crate) source: &'static str,
    /// If the caches may be rings.
    pub(crate) ring: bool,
    /// Most parts of the positions of a token.
    pub(crate) splits: usize,
}

/// If the kernels work for heads of this size and `group` of them per key/value head.
pub(crate) fn fits(head: usize, group: usize) -> bool {
    [32, 64, 128].contains(&head) && group <= QUERIES
}

pub(crate) fn source(head: usize, group: usize, batch: usize, bindings: Bindings) -> String {
    let queries = group * batch;
    let mut source: String = [
        ("HD4", head / 4),
        ("GROUP", group),
        ("BATCH", batch),
        ("QUERIES", queries),
        ("QUERY_VEC4S", queries.next_multiple_of(4) * head / 4),
        ("SPLITS", bindings.splits),
    ]
    .iter()
    .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
    .collect();
    source.push_str(&format!("const RING: bool = {};\n", bindings.ring));
    source.push_str(PARAMS);
    source.push_str(bindings.source);
    source.push_str(include_str!("shaders/attention.wgsl"));
    source
}

/// Parts for a token that attends to `positions`, `splits` at most.
pub(crate) fn parts(positions: usize, splits: usize) -> u32 {
    let each = 64 * positions.div_ceil(64 * splits).max(PART / 64);
    positions.div_ceil(each) as u32
}

/// Floats for the parts of `heads` queries with up to `positions`.
pub(crate) fn part_floats(head: usize, heads: usize, positions: usize) -> usize {
    positions.div_ceil(PART).min(SPLITS) * heads * (head + 4)
}
