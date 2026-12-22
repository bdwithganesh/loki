// Decode matvec for f32 GPU weights (8 rows per workgroup; one warp per row).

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
@group(0) @binding(4) var<storage, read> weight: array<f32>;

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
    var sum: f32 = 0.0;
    if (row < p.rows) {
        let base_w = row * p.cols;
        var i: u32 = lane;
        loop {
            if (i >= p.cols) {
                break;
            }
            sum = sum + weight[base_w + i] * act[p.in_off + i];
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
