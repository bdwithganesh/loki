// Fused partial split-half RoPE (Q/K) + value scaling + KV cache store for
// mimo2. One dispatch performs all four independent phases: Q pairs, K pairs
// (rotated and stored to the cache), non-rotary K tail stores, and scaled V
// stores.

struct RopeParams {
    pos: u32,
    n_q_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    v_head_dim: u32,
    rope_half: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    value_scale: f32,
    is_ring: u32,
    span: u32,
    inv_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read_write> kv: array<f32>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;
@group(0) @binding(3) var<uniform> p: RopeParams;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let q_items = p.n_q_head * p.rope_half;
    let k_rope_items = p.n_kv_head * p.rope_half;
    let rope_dim = p.rope_half * 2u;
    let tail_dim = p.head_dim - rope_dim;
    let k_tail_items = p.n_kv_head * tail_dim;
    let total = q_items + k_rope_items + k_tail_items + p.n_kv_head * p.v_head_dim;
    if (idx >= total) {
        return;
    }
    if (idx < q_items) {
        let head = idx / p.rope_half;
        let j = idx % p.rope_half;
        let base = p.q_off + head * p.head_dim;
        let angle = f32(p.pos) * aux[p.inv_off + j];
        let cs = cos(angle);
        let sn = sin(angle);
        let a = act[base + j];
        let b = act[base + j + p.rope_half];
        act[base + j] = a * cs - b * sn;
        act[base + j + p.rope_half] = b * cs + a * sn;
        return;
    }
    let slot = select(p.pos, p.pos % p.span, p.is_ring != 0u);
    if (idx < q_items + k_rope_items) {
        let t = idx - q_items;
        let head = t / p.rope_half;
        let j = t % p.rope_half;
        let base = p.k_off + head * p.head_dim;
        let angle = f32(p.pos) * aux[p.inv_off + j];
        let cs = cos(angle);
        let sn = sin(angle);
        let a = act[base + j];
        let b = act[base + j + p.rope_half];
        let na = a * cs - b * sn;
        let nb = b * cs + a * sn;
        act[base + j] = na;
        act[base + j + p.rope_half] = nb;
        let dst = p.k_cache_off + slot * p.k_row_stride + head * p.head_dim;
        kv[dst + j] = na;
        kv[dst + j + p.rope_half] = nb;
        return;
    }
    if (idx < q_items + k_rope_items + k_tail_items) {
        let t = idx - q_items - k_rope_items;
        let tail_div = max(tail_dim, 1u);
        let head = t / tail_div;
        let d = t % tail_div;
        let dim = rope_dim + d;
        let src = p.k_off + head * p.head_dim + dim;
        let dst = p.k_cache_off + slot * p.k_row_stride + head * p.head_dim + dim;
        kv[dst] = act[src];
        return;
    }
    let t = idx - q_items - k_rope_items - k_tail_items;
    let head = t / p.v_head_dim;
    let d = t % p.v_head_dim;
    let v = act[p.v_off + head * p.v_head_dim + d] * p.value_scale;
    kv[p.v_cache_off + slot * p.v_row_stride + head * p.v_head_dim + d] = v;
}
