// Raw GGML dense GEMV kernels for the Muse-Glimmer GPU backend.
// Supports F32, IQ4_XS, Q5_K and Q6_K matrices. Rows are byte-addressed
// inside a word storage buffer so unaligned Q6_K row strides work.
// 8 rows per workgroup, one warp (32 lanes) per row, 8 consecutive values per
// lane when decoding a 256-value quant block.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    row_bytes: u32,
    blocks: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> p: GemvParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<u32>;

var<workgroup> red: array<f32, 256>;
var<workgroup> iq4_table: array<f32, 16>;

fn byte_at(off: u32) -> u32 {
    return (weight[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(off: u32) -> u32 {
    let w = off >> 2u;
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return weight[w] & 0xffffu;
    }
    if (sh == 16u) {
        return (weight[w] >> 16u) & 0xffffu;
    }
    let lo = weight[w] >> sh;
    let hi = weight[w + 1u] << (32u - sh);
    return (lo | hi) & 0xffffu;
}

fn u32_at(off: u32) -> u32 {
    let w = off >> 2u;
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return weight[w];
    }
    return (weight[w] >> sh) | (weight[w + 1u] << (32u - sh));
}

fn f16_at(off: u32) -> f32 {
    return unpack2x16float(u16_at(off)).x;
}

fn signed_i8(b: u32) -> i32 {
    if (b >= 128u) {
        return i32(b) - 256;
    }
    return i32(b);
}

fn iq4nl_value(nib: u32) -> f32 {
    let n = nib & 15u;
    let b0 = (n & 1u) != 0u;
    let b1 = (n & 2u) != 0u;
    let b2 = (n & 4u) != 0u;
    let b3 = (n & 8u) != 0u;
    let v00 = select(-127.0, -104.0, b0);
    let v01 = select(-83.0, -65.0, b0);
    let v02 = select(-49.0, -35.0, b0);
    let v03 = select(-22.0, -10.0, b0);
    let v04 = select(1.0, 13.0, b0);
    let v05 = select(25.0, 38.0, b0);
    let v06 = select(53.0, 69.0, b0);
    let v07 = select(89.0, 113.0, b0);
    let v10 = select(v00, v01, b1);
    let v11 = select(v02, v03, b1);
    let v12 = select(v04, v05, b1);
    let v13 = select(v06, v07, b1);
    let v20 = select(v10, v11, b2);
    let v21 = select(v12, v13, b2);
    return select(v20, v21, b3);
}

fn q5_scales(bo: u32, j: u32) -> vec2<f32> {
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = byte_at(bo + 4u + j) & 63u;
        mn = byte_at(bo + 8u + j) & 63u;
    } else {
        sc = (byte_at(bo + 8u + j) & 0xfu) | ((byte_at(bo + j) >> 6u) << 4u);
        mn = (byte_at(bo + 8u + j) >> 4u) | ((byte_at(bo + 4u + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn finish_row(lid: u32, lane: u32, r: u32, valid: bool, sum: f32, row: u32) {
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let idx = r * 32u + lane;
            red[idx] = red[idx] + red[idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && valid) {
        act[p.out_off + row] = red[r * 32u];
    }
}

@compute @workgroup_size(256)
fn gemv_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let row_base = row * p.row_bytes;
        let in_base = p.in_off;
        var i: u32 = lane;
        loop {
            if (i >= p.cols) {
                break;
            }
            let w = bitcast<f32>(u32_at(row_base + i * 4u));
            sum = sum + w * act[in_base + i];
            i = i + 32u;
        }
    }
    finish_row(lid, lane, r, valid, sum, row);
}

@compute @workgroup_size(256)
fn gemv_iq4xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    if (lid < 16u) {
        iq4_table[lid] = iq4nl_value(lid);
    }
    workgroupBarrier();
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let row_base = row * p.row_bytes;
        let ib = lane >> 2u;
        let lpos = (lane & 3u) * 8u;
        let shift = select(0u, 4u, lpos >= 16u);
        var b: u32 = 0u;
        loop {
            if (b >= p.blocks) {
                break;
            }
            let bo = row_base + b * 136u;
            let gidx = b * 256u + lane * 8u;
            let sh = u16_at(bo + 2u);
            let sl = byte_at(bo + 4u + (ib >> 1u));
            let ls = select(sl & 0xfu, sl >> 4u, (ib & 1u) != 0u)
                | (((sh >> (2u * ib)) & 3u) << 4u);
            let dl = f16_at(bo) * f32(i32(ls) - 32);
            let qoff = bo + 8u + ib * 16u + (lpos & 15u);
            let q0 = u32_at(qoff);
            let q1 = u32_at(qoff + 4u);
            let base = p.in_off + gidx;
            for (var t: u32 = 0u; t < 8u; t = t + 1u) {
                let qw = select(q1, q0, t < 4u);
                let qb = (qw >> ((t & 3u) * 8u)) & 0xffu;
                let val = dl * iq4_table[(qb >> shift) & 0xfu];
                sum = sum + val * act[base + t];
            }
            b = b + 1u;
        }
    }
    finish_row(lid, lane, r, valid, sum, row);
}

@compute @workgroup_size(256)
fn gemv_q5k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let row_base = row * p.row_bytes;
        let j = lane >> 2u;
        let lpos = (lane & 3u) * 8u;
        var b: u32 = 0u;
        loop {
            if (b >= p.blocks) {
                break;
            }
            let bo = row_base + b * 176u;
            let gidx = b * 256u + lane * 8u;
            let dm = unpack2x16float(u32_at(bo));
            let scm = q5_scales(bo, j);
            let dsc = dm.x * scm.x;
            let dmn = dm.y * scm.y;
            let qh_off = bo + 16u + lpos;
            let qs_off = bo + 48u + (j >> 1u) * 32u + lpos;
            let qh0 = u32_at(qh_off);
            let qh1 = u32_at(qh_off + 4u);
            let qs0 = u32_at(qs_off);
            let qs1 = u32_at(qs_off + 4u);
            let qshift = (j & 1u) * 4u;
            let base = p.in_off + gidx;
            for (var t: u32 = 0u; t < 8u; t = t + 1u) {
                let qhw = select(qh1, qh0, t < 4u);
                let qsw = select(qs1, qs0, t < 4u);
                let qhb = (qhw >> ((t & 3u) * 8u)) & 0xffu;
                let qsb = (qsw >> ((t & 3u) * 8u)) & 0xffu;
                let nib = (qsb >> qshift) & 0xfu;
                let hi = ((qhb >> j) & 1u) << 4u;
                let w = dsc * f32(nib | hi) - dmn;
                sum = sum + w * act[base + t];
            }
            b = b + 1u;
        }
    }
    finish_row(lid, lane, r, valid, sum, row);
}

@compute @workgroup_size(256)
fn gemv_q6k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wg.x + wg.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let row_base = row * p.row_bytes;
        let j = lane >> 2u;
        let lpos = (lane & 3u) * 8u;
        let half = j >> 2u;
        let quarter = j & 3u;
        var ql_add: u32 = 0u;
        if ((quarter & 1u) == 1u) {
            ql_add = 32u;
        }
        var ql_shift: u32 = 0u;
        if (quarter >= 2u) {
            ql_shift = 4u;
        }
        let qhi_shift = quarter * 2u;
        var b: u32 = 0u;
        loop {
            if (b >= p.blocks) {
                break;
            }
            let bo = row_base + b * 210u;
            let gidx = b * 256u + lane * 8u;
            let ql_off = bo + half * 64u + lpos + ql_add;
            let qh_off = bo + 128u + half * 32u + lpos;
            let sc_off = bo + 192u + half * 8u + (lpos >> 4u) + quarter * 2u;
            let ql0 = u32_at(ql_off);
            let ql1 = u32_at(ql_off + 4u);
            let qh0 = u32_at(qh_off);
            let qh1 = u32_at(qh_off + 4u);
            let d = f16_at(bo + 208u);
            let sc = signed_i8(byte_at(sc_off));
            let dscale = d * f32(sc);
            let base = p.in_off + gidx;
            for (var t: u32 = 0u; t < 8u; t = t + 1u) {
                let qlw = select(ql1, ql0, t < 4u);
                let qhw = select(qh1, qh0, t < 4u);
                let qlb = (qlw >> ((t & 3u) * 8u)) & 0xffu;
                let qhb = (qhw >> ((t & 3u) * 8u)) & 0xffu;
                let qv = i32(((qlb >> ql_shift) & 0xfu) | (((qhb >> qhi_shift) & 3u) << 4u)) - 32;
                sum = sum + dscale * f32(qv) * act[base + t];
            }
            b = b + 1u;
        }
    }
    finish_row(lid, lane, r, valid, sum, row);
}
