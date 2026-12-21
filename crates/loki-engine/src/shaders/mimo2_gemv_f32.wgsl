// F32 matrix-vector product with optional residual add (mimo2).
// One workgroup (128 lanes) per output row; rows beyond 65535 are folded
// into the y grid dimension.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<uniform> p: GemvParams;

var<workgroup> red: array<f32, 128>;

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
    let row = p.row_start + idx;
    let base = row * p.cols;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.cols) {
            break;
        }
        sum = sum + weight[base + i] * act[p.in_off + i];
        i = i + 128u;
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 64u;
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
    if (lid == 0u) {
        var v = red[0];
        if (p.res_off != 0xffffffffu) {
            v = v + act[p.res_off + idx];
        }
        act[p.out_off + idx] = v;
    }
}
