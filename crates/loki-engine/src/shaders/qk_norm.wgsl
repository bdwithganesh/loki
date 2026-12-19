// Fused per-head RMSNorm for Q and K projections (Qwen3-style QK-norm).
//
// One workgroup per head: wg.x < q_heads normalizes Q head wg.x with the Q
// norm weights, remaining workgroups normalize K heads. The reduction and
// scaling arithmetic mirror `rmsnorm.wgsl` exactly (in place), so outputs are
// bit-identical to two separate rmsnorm dispatches.

struct Params {
    n: u32,
    q_off: u32,
    k_off: u32,
    q_weight_off: u32,
    k_weight_off: u32,
    q_heads: u32,
    k_heads: u32,
    eps: f32,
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
    if (wg.x >= p.q_heads + p.k_heads) {
        return;
    }
    let is_k = wg.x >= p.q_heads;
    let h = select(wg.x, wg.x - p.q_heads, is_k);
    let base = select(p.q_off + h * p.n, p.k_off + h * p.n, is_k);
    let weight_off = select(p.q_weight_off, p.k_weight_off, is_k);
    var sum2: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.n) {
            break;
        }
        let v = act[base + i];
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
        act[base + i] = act[base + i] * scale * aux[weight_off + i];
        i = i + 256u;
    }
}
