// Batched F32 matrix-matrix product with optional residual add (mimo2).
// One workgroup (128 lanes) computes one output row for up to four tokens,
// reusing each loaded weight across the token tile while keeping the same
// per-token accumulation/reduction order as the single-token GEMV.

struct GemvBatchParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    n_tokens: u32,
    _p0: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<uniform> p: GemvBatchParams;

var<workgroup> red: array<f32, 512>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let idx = wg.x + wg.y * 65535u;
    if (idx >= p.rows) {
        return;
    }
    let t0 = wg.z * 4u;
    if (t0 >= p.n_tokens) {
        return;
    }
    let v1 = t0 + 1u < p.n_tokens;
    let v2 = t0 + 2u < p.n_tokens;
    let v3 = t0 + 3u < p.n_tokens;
    let row = p.row_start + idx;
    let base_w = row * p.cols;
    let in0 = p.in_off + t0 * p.cols;
    let in1 = in0 + p.cols;
    let in2 = in0 + 2u * p.cols;
    let in3 = in0 + 3u * p.cols;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.cols) {
            break;
        }
        let w = weight[base_w + i];
        s0 = s0 + w * act[in0 + i];
        if (v1) {
            s1 = s1 + w * act[in1 + i];
        }
        if (v2) {
            s2 = s2 + w * act[in2 + i];
        }
        if (v3) {
            s3 = s3 + w * act[in3 + i];
        }
        i = i + 128u;
    }
    red[lid] = s0;
    red[128u + lid] = s1;
    red[256u + lid] = s2;
    red[384u + lid] = s3;
    workgroupBarrier();
    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
            red[128u + lid] = red[128u + lid] + red[128u + lid + stride];
            red[256u + lid] = red[256u + lid] + red[256u + lid + stride];
            red[384u + lid] = red[384u + lid] + red[384u + lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let out_stride = p.rows;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            var valid = true;
            if (j == 1u && !v1) {
                valid = false;
            }
            if (j == 2u && !v2) {
                valid = false;
            }
            if (j == 3u && !v3) {
                valid = false;
            }
            if (valid) {
                var v = red[j * 128u];
                if (p.res_off != 0xffffffffu) {
                    v = v + act[p.res_off + (t0 + j) * out_stride + idx];
                }
                act[p.out_off + (t0 + j) * out_stride + idx] = v;
            }
        }
    }
}
