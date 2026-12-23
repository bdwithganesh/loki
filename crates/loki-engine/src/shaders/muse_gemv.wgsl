// Raw GGML dense GEMV kernels for the Muse-Glimmer GPU backend.
// Supports F32, IQ4_XS, Q5_K and Q6_K matrices. Rows are byte-addressed
// inside a word storage buffer so unaligned Q6_K row strides work.
// F32/Q6_K: 8 rows per workgroup, one warp (32 lanes) per row, 8
// consecutive values per lane when decoding a 256-value quant block.
// IQ4_XS (nearly all of the model) and Q5_K: see `gemv_iq4xs`, `gemv_q5k`.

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
// vec4 view of the same activation buffer (an entry point uses one view only).
@group(0) @binding(1) var<storage, read_write> act4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<u32>;

var<workgroup> red: array<f32, 256>;
var<workgroup> red4: array<vec4<f32>, 32>;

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

// Nibbles of a word as `1 + n / 16`, written straight into the f32 mantissa.
fn nib_lo(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 19u, v << 11u, v << 3u, v >> 5u) & vec4<u32>(0x780000u))
            | vec4<u32>(0x3f800000u));
}

fn nib_hi(v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(
        (vec4<u32>(v << 15u, v << 7u, v >> 1u, v >> 9u) & vec4<u32>(0x780000u))
            | vec4<u32>(0x3f800000u));
}

// The 16-entry IQ4 non-linear table (-127, -104, ... 89, 113) as a rounded
// quartic of `f = 1 + n / 16`. The polynomial stays within 0.434 of every
// entry and the 1.5 * 2^23 bias rounds it to the exact integer, so the result
// equals the table bit for bit; `iq4_quartic_reproduces_table` checks this.
fn iq4_lut(f: vec4<f32>) -> vec4<f32> {
    let h = fma(
        fma(fma(vec4<f32>(103.9299545288086), f, vec4<f32>(-288.36676025390625)),
            f, vec4<f32>(-109.7056655883789)),
        f, vec4<f32>(1055.575439453125));
    return fma(h, f, vec4<f32>(12582024.0)) - vec4<f32>(12582912.0);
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

// IQ4_XS: 4 rows per workgroup, 32 lanes. One lane decodes the same 32-value
// sub-block of all four rows, so every activation vec4 is fetched once per four
// weights rows. Activation fetches, not weight bandwidth or decode arithmetic,
// limit a one-row-per-warp layout. `in_off` must be a multiple of 4.
fn iq4_scale(bw: u32, ib: u32) -> f32 {
    let head = weight[bw];
    let ls = ((weight[bw + 1u] >> (4u * ib)) & 0xfu)
        | (((head >> (16u + 2u * ib)) & 3u) << 4u);
    return unpack2x16float(head).x * f32(i32(ls) - 32);
}

@compute @workgroup_size(32)
fn gemv_iq4xs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row0 = (wg.x + wg.y * 65535u) * 4u;
    // Rows past the end re-read row 0 of the group and are not stored.
    let rows = row0 + select(vec4<u32>(0u), vec4<u32>(0u, 1u, 2u, 3u),
        vec4<u32>(row0) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(p.rows));
    let base = rows * (p.row_bytes >> 2u);
    let xbase = p.in_off >> 2u;
    let subs = p.blocks * 8u;
    var sum = vec4<f32>(0.0);
    for (var s: u32 = lane; s < subs; s = s + 32u) {
        let ib = s & 7u;
        let bw = base + vec4<u32>((s >> 3u) * 34u);
        let dl = vec4<f32>(
            iq4_scale(bw.x, ib), iq4_scale(bw.y, ib),
            iq4_scale(bw.z, ib), iq4_scale(bw.w, ib),
        );
        let q = bw + vec4<u32>(2u + ib * 4u);
        let xb = xbase + s * 8u;
        var acc = vec4<f32>(0.0);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let x0 = act4[xb + k];
            let x1 = act4[xb + 4u + k];
            let w0 = weight[q.x + k];
            let w1 = weight[q.y + k];
            let w2 = weight[q.z + k];
            let w3 = weight[q.w + k];
            acc = acc + vec4<f32>(
                dot(iq4_lut(nib_lo(w0)), x0) + dot(iq4_lut(nib_hi(w0)), x1),
                dot(iq4_lut(nib_lo(w1)), x0) + dot(iq4_lut(nib_hi(w1)), x1),
                dot(iq4_lut(nib_lo(w2)), x0) + dot(iq4_lut(nib_hi(w2)), x1),
                dot(iq4_lut(nib_lo(w3)), x0) + dot(iq4_lut(nib_hi(w3)), x1),
            );
        }
        sum = sum + acc * dl;
    }
    red4[lane] = sum;
    workgroupBarrier();
    if (lane == 0u) {
        var total = vec4<f32>(0.0);
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            total = total + red4[k];
        }
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            if (row0 + r < p.rows) {
                let dst = p.out_off + row0 + r;
                act4[dst >> 2u][dst & 3u] = total[r];
            }
        }
    }
}

// Q5_K: 2 rows per workgroup, 128 lanes per row, 8 values per lane and step.
// The model only uses it for the 256-row value projection, whose time is the
// length of the per-lane loop rather than bandwidth.
@compute @workgroup_size(256)
fn gemv_q5k(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let r = lid >> 7u;
    let row = (wg.x + wg.y * 65535u) * 2u + r;
    let valid = row < p.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let row_base = row * p.row_bytes;
        let chunks = p.blocks * 32u;
        for (var c: u32 = lid & 127u; c < chunks; c = c + 128u) {
            let b = c >> 5u;
            let lane = c & 31u;
            let j = lane >> 2u;
            let lpos = (lane & 3u) * 8u;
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
        }
    }
    red[lid] = sum;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
        if ((lid & 127u) < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
    }
    if ((lid & 127u) == 0u && valid) {
        act[p.out_off + row] = red[lid];
    }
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
