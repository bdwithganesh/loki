struct Params {
    n_embd: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> weight: array<f32>;
@group(0) @binding(6) var<storage, read> tokens: array<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let i = wg.x * 256u + lid3.x;
    if (i >= p.n_embd) {
        return;
    }
    let tok = wg.y;
    let token = tokens[tok];
    let row = token * p.n_embd;
    let out = p.out_off + tok * p.n_embd + i;
    act[out] = weight[row + i];
}
