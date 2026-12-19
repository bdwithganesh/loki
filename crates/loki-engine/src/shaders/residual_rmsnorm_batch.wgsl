struct Params {
    n: u32,
    x_off: u32,
    delta_off: u32,
    norm_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;

var<workgroup> red: array<f32, 256>;

// One workgroup per token: fused residual add + RMSNorm.
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wg.x;
    if (tok >= state.tokens) {
        return;
    }
    let lid = lid3.x;
    let xb = p.x_off + tok * p.n;
    let db = p.delta_off + tok * p.n;
    let nb = p.norm_off + tok * p.n;
    var sum2: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.n) {
            break;
        }
        let v = act[xb + i] + act[db + i];
        act[xb + i] = v;
        sum2 = sum2 + v * v;
        i = i + 256u;
    }
    red[lid] = sum2;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let scale = inverseSqrt(red[0] / f32(p.n) + p.eps);
    i = lid;
    loop {
        if (i >= p.n) {
            break;
        }
        act[nb + i] = act[xb + i] * scale * aux[p.weight_off + i];
        i = i + 256u;
    }
}
