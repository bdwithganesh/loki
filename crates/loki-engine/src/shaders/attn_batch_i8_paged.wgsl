// Paged int8-KV attention (batched prefill/verify path): one head of one batch token.
//
// Same arithmetic as `attn_batch_i8.wgsl`; position = state.start_pos + p.token,
// and KV data/scale addresses go through the page table. Page layout (u32 words):
//   [K rows: P * k_words_tok][V rows: P * v_words_tok]
//   [K scales: n_head_kv * P][V scales: n_head_kv * P][pad]

struct Params {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    score_stride: u32,
    scale: f32,
    token: u32,
    table_base: u32,
    k_words_tok: u32,
    v_words_tok: u32,
    n_head_kv: u32,
    page_words: u32,
    page_shift: u32,
    _pad: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(5) var<storage, read_write> pool: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let head = wg.x;
    let kvh = head / p.group_size;
    let n = state.start_pos + p.token + 1u;
    let qbase = p.q_off + head * p.key_dim;
    let sbase = p.scores_off + head * p.score_stride;
    let k_words = p.key_dim >> 2u;
    let p_size = 1u << p.page_shift;
    let mask = p_size - 1u;
    let page_v_off = p_size * p.k_words_tok;
    let page_ks_off = p_size * (p.k_words_tok + p.v_words_tok);
    let page_vs_off = page_ks_off + p.n_head_kv * p_size;

    var lmax: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        let slot = page_table[p.table_base + (t >> p.page_shift)];
        let off = t & mask;
        let page_base = slot * p.page_words;
        var raw: f32 = 0.0;
        let amax = bitcast<f32>(pool[page_base + page_ks_off + kvh * p_size + off]);
        if (amax != 0.0) {
            let kbase = page_base + off * p.k_words_tok + kvh * k_words;
            var dw: u32 = 0u;
            loop {
                if (dw >= k_words) {
                    break;
                }
                let kk = unpack4x8snorm(pool[kbase + dw]);
                let qb = qbase + 4u * dw;
                raw = raw
                    + act[qb] * kk.x
                    + act[qb + 1u] * kk.y
                    + act[qb + 2u] * kk.z
                    + act[qb + 3u] * kk.w;
                dw = dw + 1u;
            }
        }
        let s = raw * amax * p.scale;
        act[sbase + t] = s;
        lmax = max(lmax, s);
        t = t + 256u;
    }
    red[lid] = lmax;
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
    let maxv = red[0];
    workgroupBarrier();

    var lsum: f32 = 0.0;
    t = lid;
    loop {
        if (t >= n) {
            break;
        }
        let e = exp(act[sbase + t] - maxv);
        act[sbase + t] = e;
        lsum = lsum + e;
        t = t + 256u;
    }
    red[lid] = lsum;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = 1.0 / red[0];
    workgroupBarrier();
    storageBarrier();

    let v_words = p.value_dim >> 2u;
    var w_idx: u32 = lid;
    loop {
        if (w_idx >= v_words) {
            break;
        }
        var sum: vec4<f32> = vec4<f32>(0.0);
        var tt: u32 = 0u;
        loop {
            if (tt >= n) {
                break;
            }
            let slot = page_table[p.table_base + (tt >> p.page_shift)];
            let off = tt & mask;
            let page_base = slot * p.page_words;
            let amax = bitcast<f32>(pool[page_base + page_vs_off + kvh * p_size + off]);
            if (amax != 0.0) {
                let vv = unpack4x8snorm(
                    pool[page_base + page_v_off + off * p.v_words_tok + kvh * v_words + w_idx],
                ) * amax;
                let w = act[sbase + tt] * inv;
                sum = sum + vv * w;
            }
            tt = tt + 1u;
        }
        let o = p.out_off + head * p.value_dim + 4u * w_idx;
        act[o] = sum.x;
        act[o + 1u] = sum.y;
        act[o + 2u] = sum.z;
        act[o + 3u] = sum.w;
        w_idx = w_idx + 256u;
    }
}
