// Batched weighted MoE expert combine into each token's residual stream (mimo2).
// One workgroup covers 256 hidden elements of one token in a contiguous wave.

struct CombineBatchParams {
    n: u32,
    res_off: u32,
    tmp_stride: u32,
    topk: u32,
    token_start: u32,
    wave_tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> tmp: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> p: CombineBatchParams;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let local_tok = wg.y;
    if (local_tok >= p.wave_tokens) {
        return;
    }
    let i = wg.x * 256u + lid3.x;
    if (i >= p.n) {
        return;
    }
    let global_tok = p.token_start + local_tok;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < p.topk; k = k + 1u) {
        let w = weights[global_tok * p.topk + k];
        let local_pair = local_tok * p.topk + k;
        acc = acc + w * tmp[local_pair * p.tmp_stride + i];
    }
    act[p.res_off + global_tok * p.n + i] = act[p.res_off + global_tok * p.n + i] + acc;
}
