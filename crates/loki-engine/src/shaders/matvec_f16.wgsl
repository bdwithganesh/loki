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
    let row = wg.x + wg.y * 65535u;
    if (row >= p.rows) {
        return;
    }
    let pairs = p.cols >> 1u;
    let base_w = row * pairs;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let wp = unpack2x16float(weight[base_w + i]);
        sum = sum
            + act[p.in_off + 2u * i] * wp.x
            + act[p.in_off + 2u * i + 1u] * wp.y;
        i = i + 256u;
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 128u;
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
        if (p.bias_off != 0xffffffffu) {
            v = v + aux[p.bias_off + row];
        }
        act[p.out_off + row] = v;
    }
}
