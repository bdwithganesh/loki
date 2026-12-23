// Muse-Glimmer GQA attention (full causal NoPE table or sliding-window RoPE
// ring, no sinks). One workgroup (256 lanes) per query head; per-head scores
// live in the activation scratch buffer. The KV cache holds half floats; its
// offsets, strides and the head size are even.

struct AttnParams {
    pos: u32,
    start: u32,
    n_q_head: u32,
    n_kv_head: u32,
    group: u32,
    head_dim: u32,
    q_off: u32,
    out_off: u32,
    scores_off: u32,
    score_stride: u32,
    k_cache_off: u32,
    v_cache_off: u32,
    row_stride: u32,
    scale: f32,
    is_ring: u32,
    span: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let head = wg.x;
    if (head >= p.n_q_head) {
        return;
    }
    let kvh = head / p.group;
    let qbase = p.q_off + head * p.head_dim;
    let n = p.pos - p.start + 1u;
    let sbase = p.scores_off + head * p.score_stride;

    var local_max: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        let j = p.start + t;
        let slot = select(j, j % p.span, p.is_ring != 0u);
        let kbase = p.k_cache_off + slot * p.row_stride + kvh * p.head_dim;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < p.head_dim; d = d + 2u) {
            let k = unpack2x16float(kv[(kbase + d) >> 1u]);
            dot = dot + act[qbase + d] * k.x;
            dot = dot + act[qbase + d + 1u] * k.y;
        }
        let s = dot * p.scale;
        act[sbase + t] = s;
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
    let maxv = red[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    t = lid;
    loop {
        if (t >= n) {
            break;
        }
        let e = exp(act[sbase + t] - maxv);
        act[sbase + t] = e;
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
    let sum = red[0];
    let inv = select(0.0, 1.0 / sum, sum > 0.0);
    workgroupBarrier();

    var d_v: u32 = lid;
    loop {
        if (d_v >= p.head_dim) {
            break;
        }
        var acc: f32 = 0.0;
        var tt: u32 = 0u;
        loop {
            if (tt >= n) {
                break;
            }
            let j = p.start + tt;
            let slot = select(j, j % p.span, p.is_ring != 0u);
            let vbase = p.v_cache_off + slot * p.row_stride + kvh * p.head_dim;
            let v = unpack2x16float(kv[(vbase + d_v) >> 1u])[d_v & 1u];
            acc = acc + act[sbase + tt] * v;
            tt = tt + 1u;
        }
        act[p.out_off + head * p.head_dim + d_v] = acc * inv;
        d_v = d_v + 256u;
    }
}
