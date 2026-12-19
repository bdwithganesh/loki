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
@group(0) @binding(4) var<storage, read> weight_gate: array<f32>;
@group(0) @binding(6) var<storage, read> weight_up: array<f32>;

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
    let base = row * cols;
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
        if (i >= cols) {
            break;
        }
        let wg = weight_gate[base + i];
        let wu = weight_up[base + i];
        let x0 = act[o0 + i];
        g0 = g0 + wg * x0;
        u0 = u0 + wu * x0;
        if (v1) {
            let x = act[o1 + i];
            g1 = g1 + wg * x;
            u1 = u1 + wu * x;
        }
        if (v2) {
            let x = act[o2 + i];
            g2 = g2 + wg * x;
            u2 = u2 + wu * x;
        }
        if (v3) {
            let x = act[o3 + i];
            g3 = g3 + wg * x;
            u3 = u3 + wu * x;
        }
        if (v4) {
            let x = act[o4 + i];
            g4 = g4 + wg * x;
            u4 = u4 + wu * x;
        }
        if (v5) {
            let x = act[o5 + i];
            g5 = g5 + wg * x;
            u5 = u5 + wu * x;
        }
        if (v6) {
            let x = act[o6 + i];
            g6 = g6 + wg * x;
            u6 = u6 + wu * x;
        }
        if (v7) {
            let x = act[o7 + i];
            g7 = g7 + wg * x;
            u7 = u7 + wu * x;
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
