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
    let chunks = cols >> 2u;
    let blocks_per_row = cols >> 5u;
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
    let base = row * blocks_per_row * 9u;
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
        let ii = i * 4u;
        let vg0 = dot(
            qg,
            vec4<f32>(act[o0 + ii], act[o0 + ii + 1u], act[o0 + ii + 2u], act[o0 + ii + 3u]),
        ) * sg;
        let vu0 = dot(
            qu,
            vec4<f32>(act[o0 + ii], act[o0 + ii + 1u], act[o0 + ii + 2u], act[o0 + ii + 3u]),
        ) * su;
        g0 = g0 + vg0;
        u0 = u0 + vu0;
        if (v1) {
            let x1 = vec4<f32>(act[o1 + ii], act[o1 + ii + 1u], act[o1 + ii + 2u], act[o1 + ii + 3u]);
            g1 = g1 + dot(qg, x1) * sg;
            u1 = u1 + dot(qu, x1) * su;
        }
        if (v2) {
            let x2 = vec4<f32>(act[o2 + ii], act[o2 + ii + 1u], act[o2 + ii + 2u], act[o2 + ii + 3u]);
            g2 = g2 + dot(qg, x2) * sg;
            u2 = u2 + dot(qu, x2) * su;
        }
        if (v3) {
            let x3 = vec4<f32>(act[o3 + ii], act[o3 + ii + 1u], act[o3 + ii + 2u], act[o3 + ii + 3u]);
            g3 = g3 + dot(qg, x3) * sg;
            u3 = u3 + dot(qu, x3) * su;
        }
        if (v4) {
            let x4 = vec4<f32>(act[o4 + ii], act[o4 + ii + 1u], act[o4 + ii + 2u], act[o4 + ii + 3u]);
            g4 = g4 + dot(qg, x4) * sg;
            u4 = u4 + dot(qu, x4) * su;
        }
        if (v5) {
            let x5 = vec4<f32>(act[o5 + ii], act[o5 + ii + 1u], act[o5 + ii + 2u], act[o5 + ii + 3u]);
            g5 = g5 + dot(qg, x5) * sg;
            u5 = u5 + dot(qu, x5) * su;
        }
        if (v6) {
            let x6 = vec4<f32>(act[o6 + ii], act[o6 + ii + 1u], act[o6 + ii + 2u], act[o6 + ii + 3u]);
            g6 = g6 + dot(qg, x6) * sg;
            u6 = u6 + dot(qu, x6) * su;
        }
        if (v7) {
            let x7 = vec4<f32>(act[o7 + ii], act[o7 + ii + 1u], act[o7 + ii + 2u], act[o7 + ii + 3u]);
            g7 = g7 + dot(qg, x7) * sg;
            u7 = u7 + dot(qu, x7) * su;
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
