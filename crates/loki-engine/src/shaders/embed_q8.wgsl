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

struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;
@group(0) @binding(4) var<storage, read> weight: array<u32>;

// Q8_0 layout per 32-value block: 8 packed i8 words + 1 f32 scale word.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let chunks = p.n_embd >> 2u;
    let i = gid.x;
    if (i >= chunks) {
        return;
    }
    let blocks_per_row = p.n_embd >> 5u;
    let base = state.token * blocks_per_row * 9u;
    let block = i >> 3u;
    let q = unpack4x8snorm(weight[base + block * 9u + (i & 7u)]);
    let scale = bitcast<f32>(weight[base + block * 9u + 8u]);
    let v = q * scale;
    let out = p.out_off + i * 4u;
    act[out] = v.x;
    act[out + 1u] = v.y;
    act[out + 2u] = v.z;
    act[out + 3u] = v.w;
}
