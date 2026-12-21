// act[res_off + i] += weights[rank] * act[src_off + i] (mimo2 F32 expert path).

struct ScaleAddParams {
    n: u32,
    res_off: u32,
    src_off: u32,
    rank: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<uniform> p: ScaleAddParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    act[p.res_off + i] = act[p.res_off + i] + weights[p.rank] * act[p.src_off + i];
}
