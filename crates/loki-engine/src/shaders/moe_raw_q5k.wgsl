struct RawParams {
    rows: u32,
    cols: u32,
    gate_off: u32,
    up_off: u32,
    pair_start: u32,
    pair_len: u32,
    token_ids_off: u32,
    in_off: u32,
    out_off: u32,
    row_words: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<uniform> p: RawParams;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read_write> moe_act: array<f32>;
@group(0) @binding(5) var<storage, read_write> moe_tmp: array<f32>;

var<workgroup> red_g: array<f32, 256>;
var<workgroup> red_u: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

// Raw GGML Q5_K block (176 bytes = 44 words): d f16, dmin f16,
// 12 scale/min bytes, 32 qh bytes (one high bit per sub-block), 128 qs bytes.
fn byte_at(base: u32, off: u32) -> u32 {
    return (pool[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn scale_min_k4(base: u32, j: u32) -> vec2<f32> {
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = byte_at(base, 4u + j) & 63u;
        mn = byte_at(base, 8u + j) & 63u;
    } else {
        sc = (byte_at(base, 8u + j) & 0xfu) | ((byte_at(base, j) >> 6u) << 4u);
        mn = (byte_at(base, 8u + j) >> 4u) | ((byte_at(base, 4u + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn dequant_at(block_word: u32, j: u32, ql: u32) -> f32 {
    let dm = unpack2x16float(pool[block_word]);
    let scm = scale_min_k4(block_word, j);
    let qb = byte_at(block_word, 48u + (j >> 1u) * 32u + ql);
    let nib = (qb >> (4u * (j & 1u))) & 0xfu;
    let qh = byte_at(block_word, 16u + ql);
    let hi = (qh >> j) & 1u;
    let qv = nib | (hi << 4u);
    return (dm.x * scm.x) * f32(qv) - dm.y * scm.y;
}

@compute @workgroup_size(256)
fn gate_up(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    if (row >= p.rows || wgid.z >= p.pair_len) {
        return;
    }
    let pair = p.pair_start + wgid.z;
    let tok = route[p.token_ids_off + pair];
    let blocks = p.cols >> 8u;
    let j = lid >> 5u;
    let ql = lid & 31u;
    let gate_row = p.gate_off + row * p.row_words;
    let up_row = p.up_off + row * p.row_words;
    let in_base = p.in_off + tok * p.cols;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var b: u32 = 0u;
    loop {
        if (b >= blocks) {
            break;
        }
        let x = act[in_base + b * 256u + lid];
        let g = dequant_at(gate_row + b * 44u, j, ql);
        let u = dequant_at(up_row + b * 44u, j, ql);
        sum_g = sum_g + g * x;
        sum_u = sum_u + u * x;
        b = b + 1u;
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
        let gv = red_g[0];
        let uv = red_u[0];
        moe_act[p.out_off + pair * p.rows + row] = (gv / (1.0 + exp(-gv))) * uv;
    }
}

@compute @workgroup_size(256)
fn down(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    if (row >= p.rows || wgid.z >= p.pair_len) {
        return;
    }
    let pair = p.pair_start + wgid.z;
    let blocks = p.cols >> 8u;
    let j = lid >> 5u;
    let ql = lid & 31u;
    let down_row = p.gate_off + row * p.row_words;
    let in_base = pair * p.cols;
    var sum: f32 = 0.0;
    var b: u32 = 0u;
    loop {
        if (b >= blocks) {
            break;
        }
        let x = moe_act[in_base + b * 256u + lid];
        let w = dequant_at(down_row + b * 44u, j, ql);
        sum = sum + w * x;
        b = b + 1u;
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
        moe_tmp[pair * p.rows + row] = red[0];
    }
}
