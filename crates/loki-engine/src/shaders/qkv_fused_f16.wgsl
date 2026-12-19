// Fused Q/K/V projection for f16-packed GPU weights.
//
// Row space is partitioned as [Q rows | K rows | V rows]. Each workgroup
// computes one output row against the shared normalized input; workgroups in
// the Q/K/V ranges read bindings 4/6/7 respectively. The per-row dot loop and
// tree reduction mirror `matvec_f16.wgsl` exactly, so results are bit-identical.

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
    let row = wg.x + wg.y * 65535u;
    let kv_rows = p.rows_q + p.rows_k;
    let total = kv_rows + p.rows_v;
    if (row >= total) {
        return;
    }
    let pairs = p.cols >> 1u;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    if (row < p.rows_q) {
        let base_w = row * pairs;
        loop {
            if (i >= pairs) {
                break;
            }
            let wp = unpack2x16float(weight_q[base_w + i]);
            sum = sum
                + act[p.in_off + 2u * i] * wp.x
                + act[p.in_off + 2u * i + 1u] * wp.y;
            i = i + 256u;
        }
    } else if (row < kv_rows) {
        let base_w = (row - p.rows_q) * pairs;
        loop {
            if (i >= pairs) {
                break;
            }
            let wp = unpack2x16float(weight_k[base_w + i]);
            sum = sum
                + act[p.in_off + 2u * i] * wp.x
                + act[p.in_off + 2u * i + 1u] * wp.y;
            i = i + 256u;
        }
    } else {
        let base_w = (row - kv_rows) * pairs;
        loop {
            if (i >= pairs) {
                break;
            }
            let wp = unpack2x16float(weight_v[base_w + i]);
            sum = sum
                + act[p.in_off + 2u * i] * wp.x
                + act[p.in_off + 2u * i + 1u] * wp.y;
            i = i + 256u;
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        var v = red[0];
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
