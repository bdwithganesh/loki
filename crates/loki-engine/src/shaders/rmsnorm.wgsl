struct Params {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let base_in = p.in_off + wg.x * p.n;
    let base_out = p.out_off + wg.x * p.n;
    var sum2: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.n) {
            break;
        }
        let v = act[base_in + i];
        sum2 = sum2 + v * v;
        i = i + 256u;
    }
    red[lid] = sum2;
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
    let scale = inverseSqrt(red[0] / f32(p.n) + p.eps);
    workgroupBarrier();
    i = lid;
    loop {
        if (i >= p.n) {
            break;
        }
        act[base_out + i] = act[base_in + i] * scale * aux[p.weight_off + i];
        i = i + 256u;
    }
}
