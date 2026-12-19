// Multi-slot decode: fused Q/K/V projection for independent rows (Q8_0 blockwise weights).
//
// Workgroups partition the output row space as [Q rows | K rows | V rows];
// each workgroup computes one output row against up to 8 row-tile inputs,
// reading bindings 4/5/6 for Q/K/V weights. Per-row dot order and reduction
// mirror `matvec_batch_q8.wgsl`, so results stay bit-identical per row.

struct Params {
    rows_q: u32,
    rows_k: u32,
    rows_v: u32,
    cols: u32,
    in_off: u32,
    q_out: u32,
    k_out: u32,
    v_out: u32,
    q_bias: u32,
    k_bias: u32,
    v_bias: u32,
    _p0: u32,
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
@group(0) @binding(4) var<storage, read> weight_q: array<u32>;
@group(0) @binding(5) var<storage, read> weight_k: array<u32>;
@group(0) @binding(6) var<storage, read> weight_v: array<u32>;

// 8 tokens per workgroup tile, 256 threads reducing one output row per tile.
var<workgroup> red: array<f32, 2048>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wg.x + wg.y * 65535u;
    let kv_rows = p.rows_q + p.rows_k;
    let total = kv_rows + p.rows_v;
    if (row >= total) {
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
    let chunks = cols >> 2u;
    let blocks_per_row = cols >> 5u;
    var base_w: u32 = 0u;
    if (row < p.rows_q) {
        base_w = row * blocks_per_row * 9u;
    } else if (row < kv_rows) {
        base_w = (row - p.rows_q) * blocks_per_row * 9u;
    } else {
        base_w = (row - kv_rows) * blocks_per_row * 9u;
    }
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
        let scale_idx = base_w + block * 9u + 8u;
        var qv: vec4<f32> = vec4<f32>(0.0);
        var sc: f32 = 0.0;
        if (row < p.rows_q) {
            qv = unpack4x8snorm(weight_q[word_idx]);
            sc = bitcast<f32>(weight_q[scale_idx]);
        } else if (row < kv_rows) {
            qv = unpack4x8snorm(weight_k[word_idx]);
            sc = bitcast<f32>(weight_k[scale_idx]);
        } else {
            qv = unpack4x8snorm(weight_v[word_idx]);
            sc = bitcast<f32>(weight_v[scale_idx]);
        }
        let ii = i * 4u;
        s0 = s0
            + dot(
                qv,
                vec4<f32>(act[o0 + ii], act[o0 + ii + 1u], act[o0 + ii + 2u], act[o0 + ii + 3u]),
            ) * sc;
        if (v1) {
            s1 = s1
            + dot(
                qv,
                vec4<f32>(act[o1 + ii], act[o1 + ii + 1u], act[o1 + ii + 2u], act[o1 + ii + 3u]),
            ) * sc;
        }
        if (v2) {
            s2 = s2
            + dot(
                qv,
                vec4<f32>(act[o2 + ii], act[o2 + ii + 1u], act[o2 + ii + 2u], act[o2 + ii + 3u]),
            ) * sc;
        }
        if (v3) {
            s3 = s3
            + dot(
                qv,
                vec4<f32>(act[o3 + ii], act[o3 + ii + 1u], act[o3 + ii + 2u], act[o3 + ii + 3u]),
            ) * sc;
        }
        if (v4) {
            s4 = s4
            + dot(
                qv,
                vec4<f32>(act[o4 + ii], act[o4 + ii + 1u], act[o4 + ii + 2u], act[o4 + ii + 3u]),
            ) * sc;
        }
        if (v5) {
            s5 = s5
            + dot(
                qv,
                vec4<f32>(act[o5 + ii], act[o5 + ii + 1u], act[o5 + ii + 2u], act[o5 + ii + 3u]),
            ) * sc;
        }
        if (v6) {
            s6 = s6
            + dot(
                qv,
                vec4<f32>(act[o6 + ii], act[o6 + ii + 1u], act[o6 + ii + 2u], act[o6 + ii + 3u]),
            ) * sc;
        }
        if (v7) {
            s7 = s7
            + dot(
                qv,
                vec4<f32>(act[o7 + ii], act[o7 + ii + 1u], act[o7 + ii + 2u], act[o7 + ii + 3u]),
            ) * sc;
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
        var os: u32 = 0u;
        var out_off: u32 = 0u;
        var bias_off: u32 = 0xffffffffu;
        var lrow: u32 = 0u;
        if (row < p.rows_q) {
            os = p.rows_q;
            out_off = p.q_out;
            bias_off = p.q_bias;
            lrow = row;
        } else if (row < kv_rows) {
            os = p.rows_k;
            out_off = p.k_out;
            bias_off = p.k_bias;
            lrow = row - p.rows_q;
        } else {
            os = p.rows_v;
            out_off = p.v_out;
            bias_off = p.v_bias;
            lrow = row - kv_rows;
        }
        var bias: f32 = 0.0;
        if (bias_off != 0xffffffffu) {
            bias = aux[bias_off + lrow];
        }
        let ob = out_off + lrow;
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
