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
}

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;
@group(0) @binding(4) var<storage, read> weight: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pairs = p.n_embd >> 1u;
    let i = gid.x;
    if (i >= pairs) {
        return;
    }
    let base = state.token * pairs;
    let w = unpack2x16float(weight[base + i]);
    act[p.out_off + 2u * i] = w.x;
    act[p.out_off + 2u * i + 1u] = w.y;
}
