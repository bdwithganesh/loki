struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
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
@group(0) @binding(4) var<storage, read> weight: array<u32>;

// 8 tokens per workgroup tile, 256 threads reducing one output row per tile.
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
    let base_w = row * blocks_per_row * 9u;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var s4: f32 = 0.0;
    var s5: f32 = 0.0;
    var s6: f32 = 0.0;
    var s7: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let word_idx = base_w + block * 9u + (i & 7u);
        let q = unpack4x8snorm(weight[word_idx]);
        let scale = bitcast<f32>(weight[base_w + block * 9u + 8u]);
        let ii = i * 4u;
        s0 = s0
            + dot(
                q,
                vec4<f32>(act[o0 + ii], act[o0 + ii + 1u], act[o0 + ii + 2u], act[o0 + ii + 3u]),
            ) * scale;
        if (v1) {
            s1 = s1
                + dot(
                    q,
                    vec4<f32>(act[o1 + ii], act[o1 + ii + 1u], act[o1 + ii + 2u], act[o1 + ii + 3u]),
                ) * scale;
        }
        if (v2) {
            s2 = s2
                + dot(
                    q,
                    vec4<f32>(act[o2 + ii], act[o2 + ii + 1u], act[o2 + ii + 2u], act[o2 + ii + 3u]),
                ) * scale;
        }
        if (v3) {
            s3 = s3
                + dot(
                    q,
                    vec4<f32>(act[o3 + ii], act[o3 + ii + 1u], act[o3 + ii + 2u], act[o3 + ii + 3u]),
                ) * scale;
        }
        if (v4) {
            s4 = s4
                + dot(
                    q,
                    vec4<f32>(act[o4 + ii], act[o4 + ii + 1u], act[o4 + ii + 2u], act[o4 + ii + 3u]),
                ) * scale;
        }
        if (v5) {
            s5 = s5
                + dot(
                    q,
                    vec4<f32>(act[o5 + ii], act[o5 + ii + 1u], act[o5 + ii + 2u], act[o5 + ii + 3u]),
                ) * scale;
        }
        if (v6) {
            s6 = s6
                + dot(
                    q,
                    vec4<f32>(act[o6 + ii], act[o6 + ii + 1u], act[o6 + ii + 2u], act[o6 + ii + 3u]),
                ) * scale;
        }
        if (v7) {
            s7 = s7
                + dot(
                    q,
                    vec4<f32>(act[o7 + ii], act[o7 + ii + 1u], act[o7 + ii + 2u], act[o7 + ii + 3u]),
                ) * scale;
        }
        i = i + 256u;
    }
    red[lid] = s0;
    red[256u + lid] = s1;
    red[512u + lid] = s2;
    red[768u + lid] = s3;
    red[1024u + lid] = s4;
    red[1280u + lid] = s5;
    red[1536u + lid] = s6;
    red[1792u + lid] = s7;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
            red[256u + lid] = red[256u + lid] + red[256u + lid + stride];
            red[512u + lid] = red[512u + lid] + red[512u + lid + stride];
            red[768u + lid] = red[768u + lid] + red[768u + lid + stride];
            red[1024u + lid] = red[1024u + lid] + red[1024u + lid + stride];
            red[1280u + lid] = red[1280u + lid] + red[1280u + lid + stride];
            red[1536u + lid] = red[1536u + lid] + red[1536u + lid + stride];
            red[1792u + lid] = red[1792u + lid] + red[1792u + lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        var bias: f32 = 0.0;
        if (p.bias_off != 0xffffffffu) {
            bias = aux[p.bias_off + row];
        }
        let ob = p.out_off + row;
        let os = p.rows;
        act[ob + t0 * os] = red[0] + bias;
        if (v1) {
            act[ob + (t0 + 1u) * os] = red[256u] + bias;
        }
        if (v2) {
            act[ob + (t0 + 2u) * os] = red[512u] + bias;
        }
        if (v3) {
            act[ob + (t0 + 3u) * os] = red[768u] + bias;
        }
        if (v4) {
            act[ob + (t0 + 4u) * os] = red[1024u] + bias;
        }
        if (v5) {
            act[ob + (t0 + 5u) * os] = red[1280u] + bias;
        }
        if (v6) {
            act[ob + (t0 + 6u) * os] = red[1536u] + bias;
        }
        if (v7) {
            act[ob + (t0 + 7u) * os] = red[1792u] + bias;
        }
    }
}
