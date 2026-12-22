// Fused Q/K/V projection for Q8_0 GPU weights.
//
// Row space is partitioned as [Q rows | K rows | V rows]. One workgroup (8
// warps) computes 8 rows; each warp owns one row and reduces its 32 lane
// partials with shared memory. Rows in the Q/K/V ranges read bindings 4/6/7
// respectively. The per-row dot loop and reduction mirror `matvec_q8.wgsl`.
//
// Q8_0 layout per 32-value block: 8 words of packed i8 quants (little-endian,
// q = i8 in [-127, 127]) followed by 1 word holding bitcast<f32>(scale * 127).
// Decoded value = unpack4x8snorm(word) * stored_scale.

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

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> weight_q: array<u32>;
@group(0) @binding(6) var<storage, read> weight_k: array<u32>;
@group(0) @binding(7) var<storage, read> weight_v: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let warp = lid >> 5u;
    let lane = lid & 31u;
    let row = (wg.x + wg.y * 65535u) * 8u + warp;
    let kv_rows = p.rows_q + p.rows_k;
    let total = kv_rows + p.rows_v;
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    var sum: f32 = 0.0;
    if (row < total) {
        var i: u32 = lane;
        if (row < p.rows_q) {
            let base_w = row * blocks_per_row * 9u;
            loop {
                if (i >= chunks) {
                    break;
                }
                let block = i >> 3u;
                let word_idx = base_w + block * 9u + (i & 7u);
                let q = unpack4x8snorm(weight_q[word_idx]);
                let scale = bitcast<f32>(weight_q[base_w + block * 9u + 8u]);
                let a_off = p.in_off + i * 4u;
                let x = vec4<f32>(
                    act[a_off],
                    act[a_off + 1u],
                    act[a_off + 2u],
                    act[a_off + 3u],
                );
                sum = sum + dot(q, x) * scale;
                i = i + 32u;
            }
        } else if (row < kv_rows) {
            let base_w = (row - p.rows_q) * blocks_per_row * 9u;
            loop {
                if (i >= chunks) {
                    break;
                }
                let block = i >> 3u;
                let word_idx = base_w + block * 9u + (i & 7u);
                let q = unpack4x8snorm(weight_k[word_idx]);
                let scale = bitcast<f32>(weight_k[base_w + block * 9u + 8u]);
                let a_off = p.in_off + i * 4u;
                let x = vec4<f32>(
                    act[a_off],
                    act[a_off + 1u],
                    act[a_off + 2u],
                    act[a_off + 3u],
                );
                sum = sum + dot(q, x) * scale;
                i = i + 32u;
            }
        } else {
            let base_w = (row - kv_rows) * blocks_per_row * 9u;
            loop {
                if (i >= chunks) {
                    break;
                }
                let block = i >> 3u;
                let word_idx = base_w + block * 9u + (i & 7u);
                let q = unpack4x8snorm(weight_v[word_idx]);
                let scale = bitcast<f32>(weight_v[base_w + block * 9u + 8u]);
                let a_off = p.in_off + i * 4u;
                let x = vec4<f32>(
                    act[a_off],
                    act[a_off + 1u],
                    act[a_off + 2u],
                    act[a_off + 3u],
                );
                sum = sum + dot(q, x) * scale;
                i = i + 32u;
            }
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let base = warp * 32u + lane;
            red[base] = red[base] + red[base + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && row < total) {
        var v = red[warp * 32u];
        if (row < p.rows_q) {
            if (p.q_bias != 0xffffffffu) {
                v = v + aux[p.q_bias + row];
            }
            act[p.q_out + row] = v;
        } else if (row < kv_rows) {
            let r = row - p.rows_q;
            if (p.k_bias != 0xffffffffu) {
                v = v + aux[p.k_bias + r];
            }
            act[p.k_out + r] = v;
        } else {
            let r = row - kv_rows;
            if (p.v_bias != 0xffffffffu) {
                v = v + aux[p.v_bias + r];
            }
            act[p.v_out + r] = v;
        }
    }
}
