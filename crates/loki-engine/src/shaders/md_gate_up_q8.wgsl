// Multi-slot decode: fused gate+up+SwiGLU for independent rows (Q8_0 blockwise weights).
//
// 256 threads per workgroup, mirroring the solo `gate_up_silu*.wgsl` kernels
// exactly (same per-thread accumulation order and 256-lane reduction tree) so
// each row's output is bit-identical to solo decode. Up to 8 rows share one
// weight read; a single 8-row reduction buffer is reused for gate then up.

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

var<workgroup> red: array<f32, 2048>;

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
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    let base = row * blocks_per_row * 9u;
    var g0: f32 = 0.0;
    var u0: f32 = 0.0;
    var g1: f32 = 0.0;
    var u1: f32 = 0.0;
    var g2: f32 = 0.0;
    var u2: f32 = 0.0;
    var g3: f32 = 0.0;
    var u3: f32 = 0.0;
    var g4: f32 = 0.0;
    var u4: f32 = 0.0;
    var g5: f32 = 0.0;
    var u5: f32 = 0.0;
    var g6: f32 = 0.0;
    var u6: f32 = 0.0;
    var g7: f32 = 0.0;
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
        let xa = vec4<f32>(act[o0 + ii], act[o0 + ii + 1u], act[o0 + ii + 2u], act[o0 + ii + 3u]);
        g0 = g0 + dot(qg, xa) * sg;
        u0 = u0 + dot(qu, xa) * su;
        if (v1) {
            let xa = vec4<f32>(act[o1 + ii], act[o1 + ii + 1u], act[o1 + ii + 2u], act[o1 + ii + 3u]);
            g1 = g1 + dot(qg, xa) * sg;
            u1 = u1 + dot(qu, xa) * su;
        }
        if (v2) {
            let xa = vec4<f32>(act[o2 + ii], act[o2 + ii + 1u], act[o2 + ii + 2u], act[o2 + ii + 3u]);
            g2 = g2 + dot(qg, xa) * sg;
            u2 = u2 + dot(qu, xa) * su;
        }
        if (v3) {
            let xa = vec4<f32>(act[o3 + ii], act[o3 + ii + 1u], act[o3 + ii + 2u], act[o3 + ii + 3u]);
            g3 = g3 + dot(qg, xa) * sg;
            u3 = u3 + dot(qu, xa) * su;
        }
        if (v4) {
            let xa = vec4<f32>(act[o4 + ii], act[o4 + ii + 1u], act[o4 + ii + 2u], act[o4 + ii + 3u]);
            g4 = g4 + dot(qg, xa) * sg;
            u4 = u4 + dot(qu, xa) * su;
        }
        if (v5) {
            let xa = vec4<f32>(act[o5 + ii], act[o5 + ii + 1u], act[o5 + ii + 2u], act[o5 + ii + 3u]);
            g5 = g5 + dot(qg, xa) * sg;
            u5 = u5 + dot(qu, xa) * su;
        }
        if (v6) {
            let xa = vec4<f32>(act[o6 + ii], act[o6 + ii + 1u], act[o6 + ii + 2u], act[o6 + ii + 3u]);
            g6 = g6 + dot(qg, xa) * sg;
            u6 = u6 + dot(qu, xa) * su;
        }
        if (v7) {
            let xa = vec4<f32>(act[o7 + ii], act[o7 + ii + 1u], act[o7 + ii + 2u], act[o7 + ii + 3u]);
            g7 = g7 + dot(qg, xa) * sg;
            u7 = u7 + dot(qu, xa) * su;
        }
        i = i + 256u;
    }
    var gs0: f32 = 0.0;
    var gs1: f32 = 0.0;
    var gs2: f32 = 0.0;
    var gs3: f32 = 0.0;
    var gs4: f32 = 0.0;
    var gs5: f32 = 0.0;
    var gs6: f32 = 0.0;
    var gs7: f32 = 0.0;
    red[lid] = g0;
    red[256u + lid] = g1;
    red[512u + lid] = g2;
    red[768u + lid] = g3;
    red[1024u + lid] = g4;
    red[1280u + lid] = g5;
    red[1536u + lid] = g6;
    red[1792u + lid] = g7;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
            red[lid + 256u] = red[lid + 256u] + red[lid + 256u + stride];
            red[lid + 512u] = red[lid + 512u] + red[lid + 512u + stride];
            red[lid + 768u] = red[lid + 768u] + red[lid + 768u + stride];
            red[lid + 1024u] = red[lid + 1024u] + red[lid + 1024u + stride];
            red[lid + 1280u] = red[lid + 1280u] + red[lid + 1280u + stride];
            red[lid + 1536u] = red[lid + 1536u] + red[lid + 1536u + stride];
            red[lid + 1792u] = red[lid + 1792u] + red[lid + 1792u + stride];

        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        gs0 = red[0];
        gs1 = red[256u];
        gs2 = red[512u];
        gs3 = red[768u];
        gs4 = red[1024u];
        gs5 = red[1280u];
        gs6 = red[1536u];
        gs7 = red[1792u];
    }
    workgroupBarrier();
    red[lid] = u0;
    red[256u + lid] = u1;
    red[512u + lid] = u2;
    red[768u + lid] = u3;
    red[1024u + lid] = u4;
    red[1280u + lid] = u5;
    red[1536u + lid] = u6;
    red[1792u + lid] = u7;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
            red[lid + 256u] = red[lid + 256u] + red[lid + 256u + stride];
            red[lid + 512u] = red[lid + 512u] + red[lid + 512u + stride];
            red[lid + 768u] = red[lid + 768u] + red[lid + 768u + stride];
            red[lid + 1024u] = red[lid + 1024u] + red[lid + 1024u + stride];
            red[lid + 1280u] = red[lid + 1280u] + red[lid + 1280u + stride];
            red[lid + 1536u] = red[lid + 1536u] + red[lid + 1536u + stride];
            red[lid + 1792u] = red[lid + 1792u] + red[lid + 1792u + stride];

        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let ob = p.out_off + row;
        let os = p.rows;
        act[ob + t0 * os] = (gs0 / (1.0 + exp(-gs0))) * red[0];
        if (v1) {
            act[ob + (t0 + 1u) * os] = (gs1 / (1.0 + exp(-gs1))) * red[256u];
        }
        if (v2) {
            act[ob + (t0 + 2u) * os] = (gs2 / (1.0 + exp(-gs2))) * red[512u];
        }
        if (v3) {
            act[ob + (t0 + 3u) * os] = (gs3 / (1.0 + exp(-gs3))) * red[768u];
        }
        if (v4) {
            act[ob + (t0 + 4u) * os] = (gs4 / (1.0 + exp(-gs4))) * red[1024u];
        }
        if (v5) {
            act[ob + (t0 + 5u) * os] = (gs5 / (1.0 + exp(-gs5))) * red[1280u];
        }
        if (v6) {
            act[ob + (t0 + 6u) * os] = (gs6 / (1.0 + exp(-gs6))) * red[1536u];
        }
        if (v7) {
            act[ob + (t0 + 7u) * os] = (gs7 / (1.0 + exp(-gs7))) * red[1792u];
        }
    }
}
