// Paged f16-KV attention (batched prefill/verify path): one head of one batch token.
//
// Same arithmetic as `attn_batch.wgsl`; position = state.start_pos + p.token,
// and KV addresses go through the page table. Page layout:
//   [K rows: P * k_words_tok][V rows: P * v_words_tok].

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
    let d_pairs = p.key_dim >> 1u;
    let p_size = 1u << p.page_shift;
    let mask = p_size - 1u;
    let page_v_off = p_size * p.k_words_tok;

    var lmax: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        let slot = page_table[p.table_base + (t >> p.page_shift)];
        let off = t & mask;
        let page_base = slot * p.page_words;
        let kbase = page_base + off * p.k_words_tok + kvh * d_pairs;
        var dot: f32 = 0.0;
        var dp: u32 = 0u;
        loop {
            if (dp >= d_pairs) {
                break;
            }
            let kk = unpack2x16float(pool[kbase + dp]);
            dot = dot
                + act[qbase + 2u * dp] * kk.x
                + act[qbase + 2u * dp + 1u] * kk.y;
            dp = dp + 1u;
        }
        let s = dot * p.scale;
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

    let pairs = p.value_dim >> 1u;
    if (lid < pairs) {
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        var tt: u32 = 0u;
        loop {
            if (tt >= n) {
                break;
            }
            let slot = page_table[p.table_base + (tt >> p.page_shift)];
            let off = tt & mask;
            let vbase = slot * p.page_words + page_v_off + off * p.v_words_tok
                + kvh * pairs + lid;
            let vv = unpack2x16float(pool[vbase]);
            let w = act[sbase + tt] * inv;
            sum0 = sum0 + w * vv.x;
            sum1 = sum1 + w * vv.y;
            tt = tt + 1u;
        }
        act[p.out_off + head * p.value_dim + 2u * lid] = sum0;
        act[p.out_off + head * p.value_dim + 2u * lid + 1u] = sum1;
    }
}
