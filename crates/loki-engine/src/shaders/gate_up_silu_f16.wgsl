// Fused gate/up projections + SwiGLU for f16-packed GPU weights.
// One workgroup (8 warps) computes 8 rows; each warp owns one row and reduces
// its 32 lane partials with shared memory.

struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> weight_gate: array<u32>;
@group(0) @binding(6) var<storage, read> weight_up: array<u32>;

var<workgroup> red_g: array<f32, 256>;
var<workgroup> red_u: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + warp;
    let pairs = p.cols >> 1u;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    if (row < p.rows) {
        let base = row * pairs;
        var i: u32 = lane;
        loop {
            if (i >= pairs) {
                break;
            }
            let x0 = act[p.in_off + 2u * i];
            let x1 = act[p.in_off + 2u * i + 1u];
            let wg = unpack2x16float(weight_gate[base + i]);
            let wu = unpack2x16float(weight_up[base + i]);
            sum_g = sum_g + wg.x * x0 + wg.y * x1;
            sum_u = sum_u + wu.x * x0 + wu.y * x1;
            i = i + 32u;
        }
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let base = warp * 32u + lane;
            red_g[base] = red_g[base] + red_g[base + stride];
            red_u[base] = red_u[base] + red_u[base + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && row < p.rows) {
        let g = red_g[warp * 32u];
        let u = red_u[warp * 32u];
        act[p.out_off + row] = (g / (1.0 + exp(-g))) * u;
    }
}
