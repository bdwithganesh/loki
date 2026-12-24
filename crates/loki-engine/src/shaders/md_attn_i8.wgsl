// Multi-slot decode: fused int8-KV attention for independent rows.
// Workgroup (wg.x = head, wg.y = row); per-row position and KV slot word
// offset come from `row_meta`. Per-row arithmetic matches `attn_fused_i8.wgsl`.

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
    k_scale_layer_base: u32,
    v_scale_layer_base: u32,
    q_stride: u32,
    out_stride: u32,
    scores_row_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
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
    let pos = row_meta[ROWS + row];
    let slot_off = row_meta[2u * ROWS + row];
    let n = pos + 1u;
    let qbase = p.q_off + row * p.q_stride + head * p.key_dim;
    let sbase = p.scores_off + row * p.scores_row_stride + head * p.score_stride;
    let k_words = p.key_dim >> 2u;
    let kbase = p.k_base_layer + slot_off + kvh * k_words;
    let kscale_base = p.k_scale_layer_base + slot_off + kvh * p.score_stride;

    var lmax: f32 = -3.402823e38;
    var t: u32 = lid;
    loop {
        if (t >= n) {
            break;
        }
        var raw: f32 = 0.0;
        let amax = bitcast<f32>(kv[kscale_base + t]);
        if (amax != 0.0) {
            var dw: u32 = 0u;
            loop {
                if (dw >= k_words) {
                    break;
                }
                let kk = unpack4x8snorm(kv[kbase + t * p.k_dim + dw]);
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
    let vhead_base = p.v_base_layer + slot_off + kvh * v_words;
    let vscale_base = p.v_scale_layer_base + slot_off + kvh * p.score_stride;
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
            let amax = bitcast<f32>(kv[vscale_base + tt]);
            if (amax != 0.0) {
                let vv = unpack4x8snorm(kv[vhead_base + tt * p.v_dim + w_idx]) * amax;
                let w = act[sbase + tt] * inv;
                sum = sum + vv * w;
            }
            tt = tt + 1u;
        }
        let o = p.out_off + row * p.out_stride + head * p.value_dim + 4u * w_idx;
        act[o] = sum.x;
        act[o + 1u] = sum.y;
        act[o + 2u] = sum.z;
        act[o + 3u] = sum.w;
        w_idx = w_idx + 256u;
    }
}
