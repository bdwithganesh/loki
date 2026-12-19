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

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(4) var<storage, read> weight_gate: array<u32>;
@group(0) @binding(6) var<storage, read> weight_up: array<u32>;

// 8 tokens per workgroup tile, 128 threads; 8 KiB workgroup storage total.
var<workgroup> red_g: array<f32, 1024>;
var<workgroup> red_u: array<f32, 1024>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wg.x + wg.y * 65535u;
    if (row >= p.rows) {
        return;
    }
    let t0 = wg.z * 8u;
    if (t0 >= state.tokens) {
        return;
    }
    let cols = p.cols;
    let pairs = cols >> 1u;
    let o0 = p.in_off + t0 * cols;
    let o1 = p.in_off + (t0 + 1u) * cols;
    let o2 = p.in_off + (t0 + 2u) * cols;
    let o3 = p.in_off + (t0 + 3u) * cols;
    let o4 = p.in_off + (t0 + 4u) * cols;
    let o5 = p.in_off + (t0 + 5u) * cols;
    let o6 = p.in_off + (t0 + 6u) * cols;
    let o7 = p.in_off + (t0 + 7u) * cols;
    let v1 = t0 + 1u < state.tokens;
    let v2 = t0 + 2u < state.tokens;
    let v3 = t0 + 3u < state.tokens;
    let v4 = t0 + 4u < state.tokens;
    let v5 = t0 + 5u < state.tokens;
    let v6 = t0 + 6u < state.tokens;
    let v7 = t0 + 7u < state.tokens;
    let base = row * pairs;
    var g0: f32 = 0.0;
    var g1: f32 = 0.0;
    var g2: f32 = 0.0;
    var g3: f32 = 0.0;
    var g4: f32 = 0.0;
    var g5: f32 = 0.0;
    var g6: f32 = 0.0;
    var g7: f32 = 0.0;
    var u0: f32 = 0.0;
    var u1: f32 = 0.0;
    var u2: f32 = 0.0;
    var u3: f32 = 0.0;
    var u4: f32 = 0.0;
    var u5: f32 = 0.0;
    var u6: f32 = 0.0;
    var u7: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let wgv = unpack2x16float(weight_gate[base + i]);
        let wuv = unpack2x16float(weight_up[base + i]);
        let ii = 2u * i;
        let xa = act[o0 + ii];
        let xb = act[o0 + ii + 1u];
        g0 = g0 + wgv.x * xa + wgv.y * xb;
        u0 = u0 + wuv.x * xa + wuv.y * xb;
        if (v1) {
            let xa1 = act[o1 + ii];
            let xb1 = act[o1 + ii + 1u];
            g1 = g1 + wgv.x * xa1 + wgv.y * xb1;
            u1 = u1 + wuv.x * xa1 + wuv.y * xb1;
        }
        if (v2) {
            let xa2 = act[o2 + ii];
            let xb2 = act[o2 + ii + 1u];
            g2 = g2 + wgv.x * xa2 + wgv.y * xb2;
            u2 = u2 + wuv.x * xa2 + wuv.y * xb2;
        }
        if (v3) {
            let xa3 = act[o3 + ii];
            let xb3 = act[o3 + ii + 1u];
            g3 = g3 + wgv.x * xa3 + wgv.y * xb3;
            u3 = u3 + wuv.x * xa3 + wuv.y * xb3;
        }
        if (v4) {
            let xa4 = act[o4 + ii];
            let xb4 = act[o4 + ii + 1u];
            g4 = g4 + wgv.x * xa4 + wgv.y * xb4;
            u4 = u4 + wuv.x * xa4 + wuv.y * xb4;
        }
        if (v5) {
            let xa5 = act[o5 + ii];
            let xb5 = act[o5 + ii + 1u];
            g5 = g5 + wgv.x * xa5 + wgv.y * xb5;
            u5 = u5 + wuv.x * xa5 + wuv.y * xb5;
        }
        if (v6) {
            let xa6 = act[o6 + ii];
            let xb6 = act[o6 + ii + 1u];
            g6 = g6 + wgv.x * xa6 + wgv.y * xb6;
            u6 = u6 + wuv.x * xa6 + wuv.y * xb6;
        }
        if (v7) {
            let xa7 = act[o7 + ii];
            let xb7 = act[o7 + ii + 1u];
            g7 = g7 + wgv.x * xa7 + wgv.y * xb7;
            u7 = u7 + wuv.x * xa7 + wuv.y * xb7;
        }
        i = i + 128u;
    }
    red_g[lid] = g0;
    red_g[128u + lid] = g1;
    red_g[256u + lid] = g2;
    red_g[384u + lid] = g3;
    red_g[512u + lid] = g4;
    red_g[640u + lid] = g5;
    red_g[768u + lid] = g6;
    red_g[896u + lid] = g7;
    red_u[lid] = u0;
    red_u[128u + lid] = u1;
    red_u[256u + lid] = u2;
    red_u[384u + lid] = u3;
    red_u[512u + lid] = u4;
    red_u[640u + lid] = u5;
    red_u[768u + lid] = u6;
    red_u[896u + lid] = u7;
    workgroupBarrier();
    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red_g[lid] = red_g[lid] + red_g[lid + stride];
            red_g[128u + lid] = red_g[128u + lid] + red_g[128u + lid + stride];
            red_g[256u + lid] = red_g[256u + lid] + red_g[256u + lid + stride];
            red_g[384u + lid] = red_g[384u + lid] + red_g[384u + lid + stride];
            red_g[512u + lid] = red_g[512u + lid] + red_g[512u + lid + stride];
            red_g[640u + lid] = red_g[640u + lid] + red_g[640u + lid + stride];
            red_g[768u + lid] = red_g[768u + lid] + red_g[768u + lid + stride];
            red_g[896u + lid] = red_g[896u + lid] + red_g[896u + lid + stride];
            red_u[lid] = red_u[lid] + red_u[lid + stride];
            red_u[128u + lid] = red_u[128u + lid] + red_u[128u + lid + stride];
            red_u[256u + lid] = red_u[256u + lid] + red_u[256u + lid + stride];
            red_u[384u + lid] = red_u[384u + lid] + red_u[384u + lid + stride];
            red_u[512u + lid] = red_u[512u + lid] + red_u[512u + lid + stride];
            red_u[640u + lid] = red_u[640u + lid] + red_u[640u + lid + stride];
            red_u[768u + lid] = red_u[768u + lid] + red_u[768u + lid + stride];
            red_u[896u + lid] = red_u[896u + lid] + red_u[896u + lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let ob = p.out_off + row;
        let os = p.rows;
        let gv0 = red_g[0];
        let uv0 = red_u[0];
        act[ob + t0 * os] = (gv0 / (1.0 + exp(-gv0))) * uv0;
        if (v1) {
            let gv = red_g[128u];
            let uv = red_u[128u];
            act[ob + (t0 + 1u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v2) {
            let gv = red_g[256u];
            let uv = red_u[256u];
            act[ob + (t0 + 2u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v3) {
            let gv = red_g[384u];
            let uv = red_u[384u];
            act[ob + (t0 + 3u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v4) {
            let gv = red_g[512u];
            let uv = red_u[512u];
            act[ob + (t0 + 4u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v5) {
            let gv = red_g[640u];
            let uv = red_u[640u];
            act[ob + (t0 + 5u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v6) {
            let gv = red_g[768u];
            let uv = red_u[768u];
            act[ob + (t0 + 6u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
        if (v7) {
            let gv = red_g[896u];
            let uv = red_u[896u];
            act[ob + (t0 + 7u) * os] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }
}
