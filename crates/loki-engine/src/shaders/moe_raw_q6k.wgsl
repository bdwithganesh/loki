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

// Raw GGML Q6_K block (210 bytes; rows are word-padded). Layout: ql[128],
// qh[64], sc[16] signed i8, d f16 at byte 208. Block offsets can be 2 mod 4
// inside a row, so all reads go through byte/u16 helpers on the row base word.
fn byte_at(base: u32, off: u32) -> u32 {
    return (pool[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return pool[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (pool[w] >> 16u) & 0xffffu;
    }
    let lo = pool[w] >> sh;
    let hi = pool[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn f16_at(base: u32, off: u32) -> f32 {
    return unpack2x16float(u16_at(base, off)).x;
}

fn dequant_at(row_base: u32, block_byte: u32, lid: u32) -> f32 {
    let half = lid >> 7u;
    let within = lid & 127u;
    let quarter = within >> 5u;
    let l = within & 31u;
    let is = l >> 4u;
    var ql_add: u32 = 0u;
    if ((quarter & 1u) == 1u) {
        ql_add = 32u;
    }
    var ql_shift: u32 = 0u;
    if (quarter >= 2u) {
        ql_shift = 4u;
    }
    let ql_off = half * 64u + l + ql_add;
    let ql_b = byte_at(row_base, block_byte + ql_off);
    let qh_b = byte_at(row_base, block_byte + 128u + half * 32u + l);
    let q_lo = (ql_b >> ql_shift) & 0xfu;
    let q_hi = ((qh_b >> (quarter * 2u)) & 3u) << 4u;
    let qv = i32(q_lo | q_hi) - 32;
    let sc_b = byte_at(row_base, block_byte + 192u + half * 8u + is + quarter * 2u);
    let sc_i = i32(sc_b);
    var sc_s: i32 = sc_i;
    if (sc_b >= 128u) {
        sc_s = sc_i - 256;
    }
    let d = f16_at(row_base, block_byte + 208u);
    return d * f32(sc_s) * f32(qv);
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
        let g = dequant_at(gate_row, b * 210u, lid);
        let u = dequant_at(up_row, b * 210u, lid);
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
    let down_row = p.gate_off + row * p.row_words;
    let in_base = pair * p.cols;
    var sum: f32 = 0.0;
    var b: u32 = 0u;
    loop {
        if (b >= blocks) {
            break;
        }
        let x = moe_act[in_base + b * 256u + lid];
        let w = dequant_at(down_row, b * 210u, lid);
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
