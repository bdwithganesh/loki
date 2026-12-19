// Int8 KV store (batched prefill path): quantize one token per wg.y.
// wg.x selects: 0..n_head_kv = K heads, n_head_kv..2*n_head_kv = V heads.
// Same buffer layout and scale convention as kv_store_i8.wgsl.

struct Params {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_scale_base: u32,
    v_scale_base: u32,
    k_words: u32,
    v_words: u32,
    n_head_kv: u32,
    key_dim: u32,
    value_dim: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    kv_off: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(5) var<storage, read_write> kv: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wg.y;
    if (tok >= state.tokens) {
        return;
    }
    let lid = lid3.x;
    let is_v = wg.x >= p.n_head_kv;
    let h = select(wg.x, wg.x - p.n_head_kv, is_v);
    let pos = state.start_pos + tok;
    let head_dim = select(p.key_dim, p.value_dim, is_v);
    let words_per_token = select(p.k_words, p.v_words, is_v);
    let in_base = select(p.k_in, p.v_in, is_v) + tok * (words_per_token * 4u) + h * head_dim;
    let data_base = select(p.k_base, p.v_base, is_v) + state.kv_off;
    let scale_base = select(p.k_scale_base, p.v_scale_base, is_v) + state.kv_off;

    var amax: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= head_dim) {
            break;
        }
        amax = max(amax, abs(act[in_base + i]));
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
        kv[scale_base + h * p.capacity + pos] = bitcast<u32>(stored);
    }

    let word_count = head_dim >> 2u;
    var w: u32 = lid;
    loop {
        if (w >= word_count) {
            break;
        }
        var word: u32 = 0u;
        var j: u32 = 0u;
        loop {
            if (j >= 4u) {
                break;
            }
            let x = act[in_base + w * 4u + j];
            let q = i32(clamp(round(x * inv), -127.0, 127.0));
            word = word | ((bitcast<u32>(q) & 0xffu) << (j * 8u));
            j = j + 1u;
        }
        kv[data_base + pos * words_per_token + h * word_count + w] = word;
        w = w + 256u;
    }
}
