// F32 token embedding row copy (mimo2).

struct EmbedParams {
    token: u32,
    out_off: u32,
    hidden: u32,
    _p0: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<uniform> p: EmbedParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hidden) {
        return;
    }
    act[p.out_off + i] = weight[p.token * p.hidden + i];
}
