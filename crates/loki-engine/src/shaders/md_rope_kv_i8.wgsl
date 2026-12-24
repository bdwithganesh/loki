// Multi-slot decode: fused RoPE + int8 KV-cache store for independent rows.
//
// Workgroup (wg.x = head, wg.y = row). Row metadata in `row_meta`:
//   row_meta[ROWS..2 ROWS) positions, row_meta[2 ROWS..3 ROWS) per-row KV slot base word offsets.
// Per-row arithmetic matches `rope_kv_store_i8.wgsl` exactly.

struct Params {
    q_off: u32,
    k_off: u32,
    v_in: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    q_stride: u32,
    k_stride: u32,
    v_stride: u32,
    k_base_layer: u32,
    v_base_layer: u32,
    k_scale_layer_base: u32,
    v_scale_layer_base: u32,
    k_words: u32,
    v_words: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read_write> kv: array<u32>;
@group(0) @binding(4) var<storage, read> row_meta: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let head = wg.x;
    let row = wg.y;
    let pos = row_meta[ROWS + row];
    let slot_off = row_meta[2u * ROWS + row];
    let half = p.rope_dim >> 1u;
    if (head < p.n_head) {
        let base = p.q_off + row * p.q_stride + head * p.head_dim;
        var pair: u32 = lid;
        loop {
            if (pair >= half) {
                break;
            }
            let theta = f32(pos) * aux[p.freq_off + pair];
            let c = cos(theta) * p.attn_factor;
            let s = sin(theta) * p.attn_factor;
            let x0 = act[base + pair];
            let x1 = act[base + pair + half];
            act[base + pair] = x0 * c - x1 * s;
            act[base + pair + half] = x0 * s + x1 * c;
            pair = pair + 256u;
        }
        return;
    }
    if (head >= p.n_head + p.n_head_kv) {
        return;
    }
    let kvh = head - p.n_head;
    let k_base = p.k_base_layer + slot_off;
    let k_scale_base = p.k_scale_layer_base + slot_off;
    let v_base = p.v_base_layer + slot_off;
    let v_scale_base = p.v_scale_layer_base + slot_off;

    let k_in = p.k_off + row * p.k_stride + kvh * p.head_dim;
    var pair: u32 = lid;
    loop {
        if (pair >= half) {
            break;
        }
        let theta = f32(pos) * aux[p.freq_off + pair];
        let c = cos(theta) * p.attn_factor;
        let s = sin(theta) * p.attn_factor;
        let x0 = act[k_in + pair];
        let x1 = act[k_in + pair + half];
        act[k_in + pair] = x0 * c - x1 * s;
        act[k_in + pair + half] = x0 * s + x1 * c;
        pair = pair + 256u;
    }
    workgroupBarrier();
    storageBarrier();

    var amax: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.head_dim) {
            break;
        }
        amax = max(amax, abs(act[k_in + i]));
        i = i + 256u;
    }
    red[lid] = amax;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let amaxv = red[0];
    var stored: f32 = 0.0;
    var inv: f32 = 0.0;
    if (amaxv > 1.0e-30 && amaxv < 3.0e38) {
        stored = amaxv;
        inv = 127.0 / amaxv;
    }
    if (lid == 0u) {
        kv[k_scale_base + kvh * p.capacity + pos] = bitcast<u32>(stored);
    }
    let k_head_words = p.head_dim >> 2u;
    var w: u32 = lid;
    loop {
        if (w >= k_head_words) {
            break;
        }
        var word: u32 = 0u;
        var j: u32 = 0u;
        loop {
            if (j >= 4u) {
                break;
            }
            let x = act[k_in + w * 4u + j];
            let q = i32(clamp(round(x * inv), -127.0, 127.0));
            word = word | ((bitcast<u32>(q) & 0xffu) << (j * 8u));
            j = j + 1u;
        }
        kv[k_base + pos * p.k_words + kvh * k_head_words + w] = word;
        w = w + 256u;
    }
    workgroupBarrier();

    let v_in = p.v_in + row * p.v_stride + kvh * p.value_len;
    var vamax: f32 = 0.0;
    i = lid;
    loop {
        if (i >= p.value_len) {
            break;
        }
        vamax = max(vamax, abs(act[v_in + i]));
        i = i + 256u;
    }
    red[lid] = vamax;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = max(red[lid], red[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let vamaxv = red[0];
    var vstored: f32 = 0.0;
    var vinv: f32 = 0.0;
    if (vamaxv > 1.0e-30 && vamaxv < 3.0e38) {
        vstored = vamaxv;
        vinv = 127.0 / vamaxv;
    }
    if (lid == 0u) {
        kv[v_scale_base + kvh * p.capacity + pos] = bitcast<u32>(vstored);
    }
    let v_head_words = p.value_len >> 2u;
    var vw: u32 = lid;
    loop {
        if (vw >= v_head_words) {
            break;
        }
        var vword: u32 = 0u;
        var vj: u32 = 0u;
        loop {
            if (vj >= 4u) {
                break;
            }
            let x = act[v_in + vw * 4u + vj];
            let q = i32(clamp(round(x * vinv), -127.0, 127.0));
            vword = vword | ((bitcast<u32>(q) & 0xffu) << (vj * 8u));
            vj = vj + 1u;
        }
        kv[v_base + pos * p.v_words + kvh * v_head_words + vw] = vword;
        vw = vw + 256u;
    }
}
