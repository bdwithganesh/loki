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

// Q8_0 layout per 32-value block: 8 words of packed i8 quants (little-endian,
// q = i8 in [-127, 127]) followed by 1 word holding bitcast<f32>(scale * 127).
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wg.x + wg.y * 65535u;
    if (row >= p.rows) {
        return;
    }
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    let base = row * blocks_per_row * 9u;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let word_idx = base + block * 9u + (i & 7u);
        let scale_idx = base + block * 9u + 8u;
        let qg = unpack4x8snorm(weight_gate[word_idx]);
        let qu = unpack4x8snorm(weight_up[word_idx]);
        let sg = bitcast<f32>(weight_gate[scale_idx]);
        let su = bitcast<f32>(weight_up[scale_idx]);
        let a_off = p.in_off + i * 4u;
        let x = vec4<f32>(
            act[a_off],
            act[a_off + 1u],
            act[a_off + 2u],
            act[a_off + 3u],
        );
        sum_g = sum_g + dot(qg, x) * sg;
        sum_u = sum_u + dot(qu, x) * su;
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
        act[p.out_off + row] = (g / (1.0 + exp(-g))) * u;
    }
}
