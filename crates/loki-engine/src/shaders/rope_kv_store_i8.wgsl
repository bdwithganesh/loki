// Fused RoPE + int8 KV-cache store (decode path).
//
// One workgroup per head: wg.x < n_head rotates a Q head in place; each KV
// head workgroup rotates its K head, then quantizes that head's K and V rows
// into packed i8 words + per-(kv_head, pos) absmax scales in the same layout
// and arithmetic order as `rope.wgsl` + `kv_store_i8.wgsl`.

struct Params {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_scale_base: u32,
    v_scale_base: u32,
    k_words: u32,
    v_words: u32,
    capacity: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;
@group(0) @binding(5) var<storage, read_write> kv: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let pos = state.pos;
    let half = p.rope_dim >> 1u;
    if (wg.x < p.n_head) {
        // Q head: rotary embedding only.
        let base = p.q_off + wg.x * p.head_dim;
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
    if (wg.x >= p.n_head + p.n_head_kv) {
        return;
    }
    let kvh = wg.x - p.n_head;

    // K head rotary embedding.
    let k_in = p.k_off + kvh * p.head_dim;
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

    // Quantize K head into packed i8 words + absmax scale.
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
        kv[p.k_scale_base + kvh * p.capacity + pos] = bitcast<u32>(stored);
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
        kv[p.k_base + pos * p.k_words + kvh * k_head_words + w] = word;
        w = w + 256u;
    }
    workgroupBarrier();

    // Quantize V head into packed i8 words + absmax scale.
    let v_in = p.v_in + kvh * p.value_len;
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
        kv[p.v_scale_base + kvh * p.capacity + pos] = bitcast<u32>(vstored);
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
        kv[p.v_base + pos * p.v_words + kvh * v_head_words + vw] = vword;
        vw = vw + 256u;
    }
}
