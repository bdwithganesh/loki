// Muse-Glimmer interleaved adjacent-pair RoPE in place (stored GGUF NORM
// layout). `inv_freq` has `half = head_dim / 2` entries in the aux buffer.

struct RopeParams {
    pos: u32,
    heads: u32,
    head_dim: u32,
    half: u32,
    x_off: u32,
    inv_off: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: RopeParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<storage, read> aux: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.heads * p.half;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let head = idx / p.half;
    let i = idx % p.half;
    let base = p.x_off + head * p.head_dim;
    let angle = f32(p.pos) * aux[p.inv_off + i];
    let cs = cos(angle);
    let sn = sin(angle);
    let a = act[base + 2u * i];
    let b = act[base + 2u * i + 1u];
    act[base + 2u * i] = a * cs - b * sn;
    act[base + 2u * i + 1u] = a * sn + b * cs;
}
