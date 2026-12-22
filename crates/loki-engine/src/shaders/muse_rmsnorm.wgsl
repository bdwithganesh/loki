// Muse-Glimmer RMSNorm and per-head QK RMSNorm kernels.
// `muse_rmsnorm.wgsl` handles full-width pre/post norms (optional gain);
// `muse_qk_norm.wgsl` handles per-head query/key norms (one workgroup per head).

struct RmsParams {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    has_gain: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;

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
        var v = act[base_in + i] * scale;
        if (p.has_gain != 0u) {
            v = v * aux[p.weight_off + i];
        }
        act[base_out + i] = v;
        i = i + 256u;
    }
}
