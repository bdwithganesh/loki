// Decode matvec for f16-packed GPU weights.
//
// Grid mapping: one workgroup (8 warps, 256 threads) computes 8 rows; each
// warp owns one row and reduces its 32 lane partials with 5 shared-memory
// barriers (instead of 256 threads and 8 barriers per single row). Rows are
// numbered `block * 8 + warp` where `block = wg.x + wg.y * 65535`.

struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> weight: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + warp;
    let pairs = p.cols >> 1u;
    var sum: f32 = 0.0;
    if (row < p.rows) {
        let base_w = row * pairs;
        var i: u32 = lane;
        loop {
            if (i >= pairs) {
                break;
            }
            let wp = unpack2x16float(weight[base_w + i]);
            sum = sum
                + act[p.in_off + 2u * i] * wp.x
                + act[p.in_off + 2u * i + 1u] * wp.y;
            i = i + 32u;
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let base = warp * 32u + lane;
            red[base] = red[base] + red[base + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && row < p.rows) {
        var v = red[warp * 32u];
        if (p.bias_off != 0xffffffffu) {
            v = v + aux[p.bias_off + row];
        }
        act[p.out_off + row] = v;
    }
}
