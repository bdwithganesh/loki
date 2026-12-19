struct Params {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_pairs: u32,
    v_pairs: u32,
    _p0: u32,
    _p1: u32,
}

struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;
@group(0) @binding(5) var<storage, read_write> kv: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let pos = state.pos;
    if (i < p.k_pairs) {
        let a = act[p.k_in + 2u * i];
        let b = act[p.k_in + 2u * i + 1u];
        kv[p.k_base + pos * p.k_pairs + i] = pack2x16float(vec2<f32>(a, b));
    }
    if (i < p.v_pairs) {
        let a = act[p.v_in + 2u * i];
        let b = act[p.v_in + 2u * i + 1u];
        kv[p.v_base + pos * p.v_pairs + i] = pack2x16float(vec2<f32>(a, b));
    }
}
