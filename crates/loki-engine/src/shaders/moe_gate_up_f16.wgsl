struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    gate_off: u32,
    up_off: u32,
    pair_start: u32,
    pair_len: u32,
    token_ids_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read_write> moe_act: array<f32>;

var<workgroup> red_g: array<f32, 256>;
var<workgroup> red_u: array<f32, 256>;

// One workgroup computes output row `row` of expert pair `pair_start + wgid.z`:
// gate/up dot products over the token's normalized hidden state, then SwiGLU
// into `moe_act[pair * rows + row]`. 256 threads, tree reduction matching the
// dense gate_up kernels.
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    if (row >= p.rows || wgid.z >= p.pair_len) {
        return;
    }
    let pair = p.pair_start + wgid.z;
    let tok = route[p.token_ids_off + pair];
    let pairs = p.cols >> 1u;
    let gate_base = p.gate_off + row * pairs;
    let up_base = p.up_off + row * pairs;
    let in_base = p.in_off + tok * p.cols;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let x0 = act[in_base + 2u * i];
        let x1 = act[in_base + 2u * i + 1u];
        let qg = unpack2x16float(pool[gate_base + i]);
        let qu = unpack2x16float(pool[up_base + i]);
        sum_g = sum_g + qg.x * x0 + qg.y * x1;
        sum_u = sum_u + qu.x * x0 + qu.y * x1;
        i = i + 256u;
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red_g[lid] = red_g[lid] + red_g[lid + stride];
            red_u[lid] = red_u[lid] + red_u[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let g = red_g[0];
        let u = red_u[0];
        moe_act[p.out_off + pair * p.rows + row] = (g / (1.0 + exp(-g))) * u;
    }
}
