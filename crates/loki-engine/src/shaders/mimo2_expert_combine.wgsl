// Weighted MoE expert output accumulation into the residual stream (mimo2).
// act[res_off + i] += sum_k weights[k] * moe_tmp[k * tmp_stride + i].

struct CombineParams {
    n: u32,
    res_off: u32,
    tmp_stride: u32,
    topk: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> tmp: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> p: CombineParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let topk = p.topk;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < topk; k = k + 1u) {
        acc = acc + weights[k] * tmp[k * p.tmp_stride + i];
    }
    act[p.res_off + i] = act[p.res_off + i] + acc;
}
