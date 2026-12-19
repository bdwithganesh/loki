struct Params {
    scores_off: u32,
    out_off: u32,
    head_dim: u32,
    group_size: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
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
@group(0) @binding(5) var<storage, read_write> kv: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let head = wg.x;
    let d = lid3.x;
    if (d >= p.head_dim) {
        return;
    }
    let kvh = head / p.group_size;
    let n = state.pos + 1u;
    let sbase = p.scores_off + head * p.score_stride;
    let vbase = p.v_base + kvh * p.head_dim + d;
    var sum: f32 = 0.0;
    var t: u32 = 0u;
    loop {
        if (t >= n) {
            break;
        }
        sum = sum + act[sbase + t] * kv[vbase + t * p.v_dim];
        t = t + 1u;
    }
    act[p.out_off + head * p.head_dim + d] = sum;
}
