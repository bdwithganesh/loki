struct Params {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
};

struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.rope_dim >> 1u;
    let total = (p.n_head + p.n_head_kv) * half;
    let tid = gid.x;
    if (tid >= total) {
        return;
    }
    let head = tid / half;
    let pair = tid % half;
    var base: u32;
    if (head < p.n_head) {
        base = p.q_off + head * p.head_dim;
    } else {
        base = p.k_off + (head - p.n_head) * p.head_dim;
    }
    let theta = f32(state.pos) * aux[p.freq_off + pair];
    let c = cos(theta) * p.attn_factor;
    let s = sin(theta) * p.attn_factor;
    let x0 = act[base + pair];
    let x1 = act[base + pair + half];
    act[base + pair] = x0 * c - x1 * s;
    act[base + pair + half] = x0 * s + x1 * c;
}
