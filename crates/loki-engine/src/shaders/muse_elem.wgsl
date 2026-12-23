// Muse-Glimmer elementwise epilogues (mode-selected):
//   0 = attention output * sigmoid(gate)
//   1 = SwiGLU: silu(gate) * up
//   2 = residual add: a = a + b (out_off == a_off)
//   3 = logit post-process: cap * tanh(a * scale / cap), or a * scale when cap <= 0

struct ElemParams {
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    mode: u32,
    f0: f32,
    f1: f32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> p: ElemParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let a = act[p.a_off + i];
    if (p.mode == 0u) {
        let g = act[p.b_off + i];
        act[p.out_off + i] = a / (1.0 + exp(-g));
    } else if (p.mode == 1u) {
        let u = act[p.b_off + i];
        act[p.out_off + i] = (a / (1.0 + exp(-a))) * u;
    } else if (p.mode == 2u) {
        act[p.out_off + i] = a + act[p.b_off + i];
    } else {
        if (p.f1 > 0.0) {
            act[p.out_off + i] = p.f1 * tanh(a * p.f0 / p.f1);
        } else {
            act[p.out_off + i] = a * p.f0;
        }
    }
}
