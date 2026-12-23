// Batched GQA attention with causal masking, full or sliding-window spans, and
// optional attention sinks (mimo2). One workgroup (256 lanes) per (token,
// query head). Sliding-window batches read the current chunk's new K/V rows
// from the temp buffers and older rows from the ring cache. Keys and values are
// half floats; their offsets, strides and head sizes are even.

struct AttnBatchParams {
    pos_start: u32,
    n_tokens: u32,
    n_q_head: u32,
    n_kv_head: u32,
    group: u32,
    head_dim: u32,
    v_head_dim: u32,
    q_off: u32,
    out_off: u32,
    qkv_stride: u32,
    out_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    score_stride: u32,
    scale: f32,
    sink_off: u32,
    is_ring: u32,
    span: u32,
    temp_k_stride: u32,
    temp_v_stride: u32,
    store_temp: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> kv: array<u32>;
@group(0) @binding(2) var<storage, read> bk_tmp: array<u32>;
@group(0) @binding(3) var<storage, read> bv_tmp: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<f32>;
@group(0) @binding(5) var<storage, read_write> scores: array<f32>;
@group(0) @binding(6) var<uniform> p: AttnBatchParams;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let head = wg.x;
    let token = wg.y;
    if (head >= p.n_q_head || token >= p.n_tokens) {
        return;
    }
    let lid = lid3.x;
    let pos = p.pos_start + token;
    var start: u32 = 0u;
    let window = p.span - 1u;
    if (p.is_ring != 0u && pos > window) {
        start = pos - window;
    }
    let n = pos - start + 1u;
    let kvh = head / p.group;
    let qbase = p.q_off + token * p.qkv_stride + head * p.head_dim;
    let sbase = (token * p.n_q_head + head) * p.score_stride;
    var local_max: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        let j = start + t;
        var dot: f32 = 0.0;
        if (p.store_temp != 0u && j >= p.pos_start) {
            let kbase = (j - p.pos_start) * p.temp_k_stride + kvh * p.head_dim;
            for (var d: u32 = 0u; d < p.head_dim; d = d + 2u) {
                let k = unpack2x16float(bk_tmp[(kbase + d) >> 1u]);
                dot = dot + act[qbase + d] * k.x;
                dot = dot + act[qbase + d + 1u] * k.y;
            }
        } else {
            let slot = select(j, j % p.span, p.is_ring != 0u);
            let kbase = p.k_cache_off + slot * p.k_row_stride + kvh * p.head_dim;
            for (var d: u32 = 0u; d < p.head_dim; d = d + 2u) {
                let k = unpack2x16float(kv[(kbase + d) >> 1u]);
                dot = dot + act[qbase + d] * k.x;
                dot = dot + act[qbase + d + 1u] * k.y;
            }
        }
        let s = dot * p.scale;
        scores[sbase + t] = s;
        local_max = max(local_max, s);
        t = t + 256u;
    }
    red[lid] = local_max;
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
    var maxv = red[0];
    if (p.sink_off != 0xffffffffu) {
        maxv = max(maxv, aux[p.sink_off + head]);
    }
    workgroupBarrier();
    storageBarrier();

    var local_sum: f32 = 0.0;
    t = lid;
    loop {
        if (t >= n) {
            break;
        }
        let e = exp(scores[sbase + t] - maxv);
        scores[sbase + t] = e;
        local_sum = local_sum + e;
        t = t + 256u;
    }
    red[lid] = local_sum;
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
    var sum = red[0];
    if (p.sink_off != 0xffffffffu) {
        sum = sum + exp(aux[p.sink_off + head] - maxv);
    }
    let inv = select(0.0, 1.0 / sum, sum > 0.0);
    workgroupBarrier();
    storageBarrier();

    var d_v: u32 = lid;
    loop {
        if (d_v >= p.v_head_dim) {
            break;
        }
        var acc: f32 = 0.0;
        var tt: u32 = 0u;
        loop {
            if (tt >= n) {
                break;
            }
            let j = start + tt;
            if (p.store_temp != 0u && j >= p.pos_start) {
                let vbase = (j - p.pos_start) * p.temp_v_stride + kvh * p.v_head_dim;
                let v = unpack2x16float(bv_tmp[(vbase + d_v) >> 1u])[d_v & 1u];
                acc = acc + scores[sbase + tt] * v;
            } else {
                let slot = select(j, j % p.span, p.is_ring != 0u);
                let vbase = p.v_cache_off + slot * p.v_row_stride + kvh * p.v_head_dim;
                let v = unpack2x16float(kv[(vbase + d_v) >> 1u])[d_v & 1u];
                acc = acc + scores[sbase + tt] * v;
            }
            tt = tt + 1u;
        }
        act[p.out_off + token * p.out_stride + head * p.v_head_dim + d_v] = acc * inv;
        d_v = d_v + 256u;
    }
}
