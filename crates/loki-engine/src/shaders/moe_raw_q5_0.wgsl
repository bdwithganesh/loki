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

// Raw GGML Q5_0 block (22 bytes; rows are word-padded): d f16 at bytes 0..2,
// qh u32 at 2..6, 16 qs bytes at 6..22. Low/high nibbles give positions j and
// j+16, with the corresponding qh bit supplying the 5th bit; values are
// (q - 16) * d.
fn byte_at(base: u32, off: u32) -> u32 {
    return (pool[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return pool[w] & 0xffffu;
    }
    let lo = pool[w] >> sh;
    let hi = pool[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn u32_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return pool[w];
    }
    return (pool[w] >> sh) | (pool[w + 1u] << (32u - sh));
}

fn f16_at(base: u32, off: u32) -> f32 {
    return unpack2x16float(u16_at(base, off)).x;
}

fn dequant_at(row_base: u32, i: u32) -> f32 {
    let bo = (i >> 5u) * 22u;
    let l = i & 31u;
    let d = f16_at(row_base, bo);
    let qh = u32_at(row_base, bo + 2u);
    let j = l & 15u;
    let qb = byte_at(row_base, bo + 6u + j);
    var nib: u32 = 0u;
    var hb: u32 = 0u;
    if (l < 16u) {
        nib = qb & 0xfu;
        hb = (qh >> j) & 1u;
    } else {
        nib = qb >> 4u;
        hb = (qh >> (j + 16u)) & 1u;
    }
    return (f32(nib | (hb << 4u)) - 16.0) * d;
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
    let gate_row = p.gate_off + row * p.row_words;
    let up_row = p.up_off + row * p.row_words;
    let in_base = p.in_off + tok * p.cols;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.cols) {
            break;
        }
        let x = act[in_base + i];
        let g = dequant_at(gate_row, i);
        let u = dequant_at(up_row, i);
        sum_g = sum_g + g * x;
        sum_u = sum_u + u * x;
        i = i + 256u;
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
    let down_row = p.gate_off + row * p.row_words;
    let in_base = pair * p.cols;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= p.cols) {
            break;
        }
        let w = dequant_at(down_row, i);
        sum = sum + w * moe_act[in_base + i];
        i = i + 256u;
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
