// Batched SwiGLU (silu(gate) * up) over contiguous [tokens][n] regions (mimo2).

struct SiluBatchParams {
    n_tokens: u32,
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: SiluBatchParams;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let token = wg.y;
    if (token >= p.n_tokens) {
        return;
    }
    let i = wg.x * 256u + lid3.x;
    if (i >= p.n) {
        return;
    }
    let off = token * p.n + i;
    let g = act[p.a_off + off];
    let u = act[p.b_off + off];
    act[p.out_off + off] = (g / (1.0 + exp(-g))) * u;
}
