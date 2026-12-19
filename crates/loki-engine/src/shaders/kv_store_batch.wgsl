struct Params {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_pairs: u32,
    v_pairs: u32,
    _p0: u32,
    _p1: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    kv_off: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(5) var<storage, read_write> kv: array<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wg.y;
    if (tok >= state.tokens) {
        return;
    }
    let i = wg.x * 256u + lid3.x;
    let pos = state.start_pos + tok;
    if (i < p.k_pairs) {
        let koff = p.k_in + tok * (2u * p.k_pairs) + 2u * i;
        let a = act[koff];
        let b = act[koff + 1u];
        kv[p.k_base + state.kv_off + pos * p.k_pairs + i] = pack2x16float(vec2<f32>(a, b));
    }
    if (i < p.v_pairs) {
        let voff = p.v_in + tok * (2u * p.v_pairs) + 2u * i;
        let a = act[voff];
        let b = act[voff + 1u];
        kv[p.v_base + state.kv_off + pos * p.v_pairs + i] = pack2x16float(vec2<f32>(a, b));
    }
}
