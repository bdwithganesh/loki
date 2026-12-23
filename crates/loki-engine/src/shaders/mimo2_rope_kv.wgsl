// Fused partial split-half RoPE (Q/K) + value scaling + KV cache store for
// mimo2. One dispatch performs all independent phases: Q pairs rotated in
// place, and pairs of neighbouring K and V values, rotated or scaled, stored to
// the cache as half floats.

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
@group(0) @binding(1) var<storage, read_write> kv: array<u32>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;
@group(0) @binding(3) var<uniform> p: RopeParams;

// Dimension `d` of the rotated key at `base`.
fn rotated_key(base: u32, d: u32) -> f32 {
    if (d >= 2u * p.rope_half) {
        return act[base + d];
    }
    let j = d % p.rope_half;
    let angle = f32(p.pos) * aux[p.inv_off + j];
    let a = act[base + j];
    let b = act[base + j + p.rope_half];
    if (d < p.rope_half) {
        return a * cos(angle) - b * sin(angle);
    }
    return b * cos(angle) + a * sin(angle);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let q_items = p.n_q_head * p.rope_half;
    let k_items = p.n_kv_head * p.head_dim / 2u;
    let total = q_items + k_items + p.n_kv_head * p.v_head_dim / 2u;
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
    if (idx < q_items + k_items) {
        let t = 2u * (idx - q_items);
        let d = t % p.head_dim;
        let base = p.k_off + t - d;
        let pair = vec2<f32>(rotated_key(base, d), rotated_key(base, d + 1u));
        kv[(p.k_cache_off + slot * p.k_row_stride + t) >> 1u] = pack2x16float(pair);
        return;
    }
    let t = 2u * (idx - q_items - k_items);
    let v = vec2<f32>(act[p.v_off + t], act[p.v_off + t + 1u]) * p.value_scale;
    kv[(p.v_cache_off + slot * p.v_row_stride + t) >> 1u] = pack2x16float(v);
}
