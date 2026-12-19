// Multi-slot decode: fused f16-KV attention (scores + softmax + weighted V)
// for independent rows. Workgroup (wg.x = head, wg.y = row); per-row position
// and KV slot word offset come from `row_meta` (pos at [8..16), slot offset at
// [16..24)). Per-row arithmetic matches `attn_fused.wgsl` exactly.

struct Params {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base_layer: u32,
    k_dim: u32,
    v_base_layer: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
    q_stride: u32,
    out_stride: u32,
    scores_row_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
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
    let kvh = head / p.group_size;
    let pos = row_meta[8u + row];
    let slot_off = row_meta[16u + row];
    let n = pos + 1u;
    let qbase = p.q_off + row * p.q_stride + head * p.key_dim;
    let sbase = p.scores_off + row * p.scores_row_stride + head * p.score_stride;
    let kbase = p.k_base_layer + slot_off + kvh * (p.key_dim >> 1u);
    let d_pairs = p.key_dim >> 1u;

    var lmax: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        var dot: f32 = 0.0;
        var dp: u32 = 0u;
        loop {
            if (dp >= d_pairs) {
                break;
            }
            let kk = unpack2x16float(kv[kbase + t * p.k_dim + dp]);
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
        let vbase = p.v_base_layer + slot_off + kvh * pairs + lid;
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        var tt: u32 = 0u;
        loop {
            if (tt >= n) {
                break;
            }
            let vv = unpack2x16float(kv[vbase + tt * p.v_dim]);
            let w = act[sbase + tt] * inv;
            sum0 = sum0 + w * vv.x;
            sum1 = sum1 + w * vv.y;
            tt = tt + 1u;
        }
        let o = p.out_off + row * p.out_stride + head * p.value_dim + 2u * lid;
        act[o] = sum0;
        act[o + 1u] = sum1;
    }
}
