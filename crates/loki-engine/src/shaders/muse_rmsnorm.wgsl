// Muse-Glimmer RMSNorm and per-head QK RMSNorm kernels.
// `muse_rmsnorm.wgsl` handles full-width pre/post norms (optional gain);
// Offsets are multiples of four and regions are padded to four floats, so the
// kernel works on vec4s: one workgroup is latency-bound on its loop count.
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
@group(0) @binding(1) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> aux: array<vec4<f32>>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    let base_in = p.in_off >> 2u;
    let base_out = p.out_off >> 2u;
    let base_gain = p.weight_off >> 2u;
    let vecs = (p.n + 3u) >> 2u;
    var sum2: f32 = 0.0;
    for (var i: u32 = lid; i < vecs; i = i + 256u) {
        // Zero the padding lanes of a partial last vec4.
        let used = vec4<u32>(i * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(p.n);
        let v = select(vec4<f32>(0.0), act[base_in + i], used);
        sum2 = sum2 + dot(v, v);
    }
    red[lid] = sum2;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 2u) {
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride] + red[lid + 2u * stride]
                + red[lid + 3u * stride];
        }
        workgroupBarrier();
    }
    let scale = inverseSqrt(red[0] / f32(p.n) + p.eps);
    for (var i: u32 = lid; i < vecs; i = i + 256u) {
        var v = act[base_in + i] * scale;
        if (p.has_gain != 0u) {
            v = v * aux[base_gain + i];
        }
        act[base_out + i] = v;
    }
}
