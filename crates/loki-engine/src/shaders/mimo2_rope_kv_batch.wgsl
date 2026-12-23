// Batched partial split-half RoPE + value scale + KV staging (mimo2).
// Full-attention layers write half floats directly to the KV cache at `pos_start +
// token`; sliding-window layers write scaled K/V rows to the per-chunk temp
// buffers instead (so earlier ring rows needed by earlier chunk queries are
// not overwritten before attention). The host commits ring rows after
// attention.

struct BatchRopeParams {
    pos_start: u32,
    n_tokens: u32,
    n_q_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    v_head_dim: u32,
    rope_half: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    qkv_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    value_scale: f32,
    is_ring: u32,
    span: u32,
    inv_off: u32,
    store_temp: u32,
    k_tmp_stride: u32,
    v_tmp_stride: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read_write> kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> bk_tmp: array<u32>;
@group(0) @binding(3) var<storage, read_write> bv_tmp: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<f32>;
@group(0) @binding(5) var<uniform> p: BatchRopeParams;

// Dimension `d` of the key at `base`, rotated for position `pos`.
fn rotated_key(base: u32, d: u32, pos: u32) -> f32 {
    if (d >= 2u * p.rope_half) {
        return act[base + d];
    }
    let j = d % p.rope_half;
    let angle = f32(pos) * aux[p.inv_off + j];
    let a = act[base + j];
    let b = act[base + j + p.rope_half];
    if (d < p.rope_half) {
        return a * cos(angle) - b * sin(angle);
    }
    return b * cos(angle) + a * sin(angle);
}

@compute @workgroup_size(128)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let token = wg.y;
    if (token >= p.n_tokens) {
        return;
    }
    let idx = wg.x * 128u + lid3.x;
    let q_items = p.n_q_head * p.rope_half;
    let k_items = p.n_kv_head * p.head_dim / 2u;
    let total = q_items + k_items + p.n_kv_head * p.v_head_dim / 2u;
    if (idx >= total) {
        return;
    }
    let pos = p.pos_start + token;
    let q_base_tok = p.q_off + token * p.qkv_stride;
    let k_base_tok = p.k_off + token * p.qkv_stride;
    let v_base_tok = p.v_off + token * p.qkv_stride;
    if (idx < q_items) {
        let head = idx / p.rope_half;
        let j = idx % p.rope_half;
        let base = q_base_tok + head * p.head_dim;
        let angle = f32(pos) * aux[p.inv_off + j];
        let cs = cos(angle);
        let sn = sin(angle);
        let a = act[base + j];
        let b = act[base + j + p.rope_half];
        act[base + j] = a * cs - b * sn;
        act[base + j + p.rope_half] = b * cs + a * sn;
        return;
    }
    let slot = select(pos, pos % p.span, p.is_ring != 0u);
    if (idx < q_items + k_items) {
        let t = 2u * (idx - q_items);
        let d = t % p.head_dim;
        let base = k_base_tok + t - d;
        let pair = vec2<f32>(rotated_key(base, d, pos), rotated_key(base, d + 1u, pos));
        let packed = pack2x16float(pair);
        if (p.store_temp != 0u) {
            bk_tmp[(token * p.k_tmp_stride + t) >> 1u] = packed;
        } else {
            kv[(p.k_cache_off + slot * p.k_row_stride + t) >> 1u] = packed;
        }
        return;
    }
    let t = 2u * (idx - q_items - k_items);
    let v = vec2<f32>(act[v_base_tok + t], act[v_base_tok + t + 1u]) * p.value_scale;
    if (p.store_temp != 0u) {
        bv_tmp[(token * p.v_tmp_stride + t) >> 1u] = pack2x16float(v);
    } else {
        kv[(p.v_cache_off + slot * p.v_row_stride + t) >> 1u] = pack2x16float(v);
    }
}
