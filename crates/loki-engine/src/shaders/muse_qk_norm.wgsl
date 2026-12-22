// Muse-Glimmer per-head scaleless RMSNorm with a stored per-element head gain
// (applied to Q with the 3.87 gain and K with the 1.0 gain). One workgroup per
// head; in-place safe (`in_off == out_off`).

struct QkNormParams {
    n_heads: u32,
    head_dim: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: QkNormParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let head = wg.x;
    let base_in = p.in_off + head * p.head_dim;
    let base_out = p.out_off + head * p.head_dim;
    var sum2: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.head_dim) {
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
    let scale = inverseSqrt(red[0] / f32(p.head_dim) + p.eps);
    workgroupBarrier();
    i = lid;
    loop {
        if (i >= p.head_dim) {
            break;
        }
        act[base_out + i] = act[base_in + i] * scale * aux[p.weight_off + i];
        i = i + 256u;
    }
}
