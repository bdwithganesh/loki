// Batched partial split-half RoPE + value scale + KV staging (mimo2).
// Full-attention layers write directly to the f32 KV cache at `pos_start +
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
@group(0) @binding(1) var<storage, read_write> kv: array<f32>;
@group(0) @binding(2) var<storage, read_write> bk_tmp: array<f32>;
@group(0) @binding(3) var<storage, read_write> bv_tmp: array<f32>;
@group(0) @binding(4) var<storage, read> aux: array<f32>;
@group(0) @binding(5) var<uniform> p: BatchRopeParams;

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
    let k_rope_items = p.n_kv_head * p.rope_half;
    let rope_dim = p.rope_half * 2u;
    let tail_dim = p.head_dim - rope_dim;
    let k_tail_items = p.n_kv_head * tail_dim;
    let total = q_items + k_rope_items + k_tail_items + p.n_kv_head * p.v_head_dim;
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
    if (idx < q_items + k_rope_items) {
        let t = idx - q_items;
        let head = t / p.rope_half;
        let j = t % p.rope_half;
        let base = k_base_tok + head * p.head_dim;
        let angle = f32(pos) * aux[p.inv_off + j];
        let cs = cos(angle);
        let sn = sin(angle);
        let a = act[base + j];
        let b = act[base + j + p.rope_half];
        let na = a * cs - b * sn;
        let nb = b * cs + a * sn;
        act[base + j] = na;
        act[base + j + p.rope_half] = nb;
        if (p.store_temp != 0u) {
            let dst = token * p.k_tmp_stride + head * p.head_dim;
            bk_tmp[dst + j] = na;
            bk_tmp[dst + j + p.rope_half] = nb;
        } else {
            let dst = p.k_cache_off + slot * p.k_row_stride + head * p.head_dim;
            kv[dst + j] = na;
            kv[dst + j + p.rope_half] = nb;
        }
        return;
    }
    if (idx < q_items + k_rope_items + k_tail_items) {
        let t = idx - q_items - k_rope_items;
        let tail_div = max(tail_dim, 1u);
        let head = t / tail_div;
        let d = t % tail_div;
        let dim = rope_dim + d;
        let val = act[k_base_tok + head * p.head_dim + dim];
        if (p.store_temp != 0u) {
            bk_tmp[token * p.k_tmp_stride + head * p.head_dim + dim] = val;
        } else {
            kv[p.k_cache_off + slot * p.k_row_stride + head * p.head_dim + dim] = val;
        }
        return;
    }
    let t = idx - q_items - k_rope_items - k_tail_items;
    let head = t / p.v_head_dim;
    let d = t % p.v_head_dim;
    let v = act[v_base_tok + head * p.v_head_dim + d] * p.value_scale;
    if (p.store_temp != 0u) {
        bv_tmp[token * p.v_tmp_stride + head * p.v_head_dim + d] = v;
    } else {
        kv[p.v_cache_off + slot * p.v_row_stride + head * p.v_head_dim + d] = v;
    }
}
