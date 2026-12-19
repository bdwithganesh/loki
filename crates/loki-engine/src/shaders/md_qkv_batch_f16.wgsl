// Multi-slot decode: fused Q/K/V projection for independent rows (f16-packed weights).
//
// Workgroups partition the output row space as [Q rows | K rows | V rows];
// each workgroup computes one output row against up to 8 row-tile inputs,
// reading bindings 4/5/6 for Q/K/V weights. Per-row dot order and reduction
// mirror `matvec_batch_f16.wgsl`, so results stay bit-identical per row.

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
    let pairs = cols >> 1u;
    var base_w: u32 = 0u;
    if (row < p.rows_q) {
        base_w = row * pairs;
    } else if (row < kv_rows) {
        base_w = (row - p.rows_q) * pairs;
    } else {
        base_w = (row - kv_rows) * pairs;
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
        if (i >= pairs) {
            break;
        }
        var wp: vec2<f32> = vec2<f32>(0.0);
        if (row < p.rows_q) {
            wp = unpack2x16float(weight_q[base_w + i]);
        } else if (row < kv_rows) {
            wp = unpack2x16float(weight_k[base_w + i]);
        } else {
            wp = unpack2x16float(weight_v[base_w + i]);
        }
        let ii = 2u * i;
        s0 = s0 + wp.x * act[o0 + ii] + wp.y * act[o0 + ii + 1u];
        if (v1) {
            s1 = s1 + wp.x * act[o1 + ii] + wp.y * act[o1 + ii + 1u];
        }
        if (v2) {
            s2 = s2 + wp.x * act[o2 + ii] + wp.y * act[o2 + ii + 1u];
        }
        if (v3) {
            s3 = s3 + wp.x * act[o3 + ii] + wp.y * act[o3 + ii + 1u];
        }
        if (v4) {
            s4 = s4 + wp.x * act[o4 + ii] + wp.y * act[o4 + ii + 1u];
        }
        if (v5) {
            s5 = s5 + wp.x * act[o5 + ii] + wp.y * act[o5 + ii + 1u];
        }
        if (v6) {
            s6 = s6 + wp.x * act[o6 + ii] + wp.y * act[o6 + ii + 1u];
        }
        if (v7) {
            s7 = s7 + wp.x * act[o7 + ii] + wp.y * act[o7 + ii + 1u];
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
