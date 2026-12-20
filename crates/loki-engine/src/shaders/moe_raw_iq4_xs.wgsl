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

// Raw GGML IQ4_XS block (136 bytes; rows word-padded).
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

// Raw GGML IQ4_XS block (136 bytes = 34 words): d f16 at 0, scales_h u16 at
// 2, scales_l bytes 4..8, qs 128 bytes at 8..136. 256 values/block = 8
// sub-blocks of 32 values (ib = 0..7): ls = low nibble scales_l[ib/2] at
// 4*(ib%2) | ((scales_h >> 2*ib)&3) << 4; dl = d * (ls - 32); q bytes
// qs[ib*16..+16]: low nibble -> value j (0..15), high nibble -> j+16.
// 8 rows/WG; 32 lanes/row; each lane handles 8 consecutive values.
fn iq4nl_value(i: u32) -> f32 {
    // KVALUES_IQ4NL from ggml-common.h.
    let n = i & 15u;
    var v: f32 = 0.0;
    if (n == 0u) {
        v = -127.0;
    } else if (n == 1u) {
        v = -104.0;
    } else if (n == 2u) {
        v = -83.0;
    } else if (n == 3u) {
        v = -65.0;
    } else if (n == 4u) {
        v = -49.0;
    } else if (n == 5u) {
        v = -35.0;
    } else if (n == 6u) {
        v = -22.0;
    } else if (n == 7u) {
        v = -10.0;
    } else if (n == 8u) {
        v = 1.0;
    } else if (n == 9u) {
        v = 13.0;
    } else if (n == 10u) {
        v = 25.0;
    } else if (n == 11u) {
        v = 38.0;
    } else if (n == 12u) {
        v = 53.0;
    } else if (n == 13u) {
        v = 69.0;
    } else if (n == 14u) {
        v = 89.0;
    } else {
        v = 113.0;
    }
    return v;
}

fn dot8_pair(gate_row: u32, up_row: u32, x_base: u32, gidx: u32, lane: u32) -> vec2<f32> {
    let b = gidx >> 8u;
    let bo = b * 136u;
    let ib = lane >> 2u;
    let l = (lane & 3u) * 8u;
    let shift = select(0u, 4u, l >= 16u);
    let qoff = bo + 8u + ib * 16u + (l & 15u);
    let gsh = u16_at(gate_row, bo + 2u);
    let ush = u16_at(up_row, bo + 2u);
    let gsl = byte_at(gate_row, bo + 4u + (ib >> 1u));
    let usl = byte_at(up_row, bo + 4u + (ib >> 1u));
    let gls = select(gsl & 0xfu, gsl >> 4u, (ib & 1u) != 0u)
        | (((gsh >> (2u * ib)) & 3u) << 4u);
    let uls = select(usl & 0xfu, usl >> 4u, (ib & 1u) != 0u)
        | (((ush >> (2u * ib)) & 3u) << 4u);
    let gdl = f16_at(gate_row, bo) * f32(i32(gls) - 32);
    let udl = f16_at(up_row, bo) * f32(i32(uls) - 32);
    let g0 = u32_at(gate_row, qoff);
    let g1 = u32_at(gate_row, qoff + 4u);
    let u0 = u32_at(up_row, qoff);
    let u1 = u32_at(up_row, qoff + 4u);
    var sg: f32 = 0.0;
    var su: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let gw = select(g1, g0, t < 4u);
        let uw = select(u1, u0, t < 4u);
        let gb = (gw >> ((t & 3u) * 8u)) & 0xffu;
        let ub = (uw >> ((t & 3u) * 8u)) & 0xffu;
        let gval = gdl * iq4nl_value((gb >> shift) & 0xfu);
        let uval = udl * iq4nl_value((ub >> shift) & 0xfu);
        let x = act[x_base + t];
        sg = sg + gval * x;
        su = su + uval * x;
    }
    return vec2<f32>(sg, su);
}

fn dot8(down_row: u32, x_base: u32, gidx: u32, lane: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 136u;
    let ib = lane >> 2u;
    let l = (lane & 3u) * 8u;
    let shift = select(0u, 4u, l >= 16u);
    let qoff = bo + 8u + ib * 16u + (l & 15u);
    let sh = u16_at(down_row, bo + 2u);
    let sl = byte_at(down_row, bo + 4u + (ib >> 1u));
    let ls = select(sl & 0xfu, sl >> 4u, (ib & 1u) != 0u) | (((sh >> (2u * ib)) & 3u) << 4u);
    let dl = f16_at(down_row, bo) * f32(i32(ls) - 32);
    let q0 = u32_at(down_row, qoff);
    let q1 = u32_at(down_row, qoff + 4u);
    var sum: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let qw = select(q1, q0, t < 4u);
        let qb = (qw >> ((t & 3u) * 8u)) & 0xffu;
        let val = dl * iq4nl_value((qb >> shift) & 0xfu);
        let x = moe_act[x_base + t];
        sum = sum + val * x;
    }
    return sum;
}

@compute @workgroup_size(256)
fn gate_up(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let valid = row < p.rows && wgid.z < p.pair_len;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    if (valid) {
        let pair = p.pair_start + wgid.z;
        let tok = route[p.token_ids_off + pair];
        let gate_row = p.gate_off + row * p.row_words;
        let up_row = p.up_off + row * p.row_words;
        let in_base = p.in_off + tok * p.cols;
        let chunks = (p.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < p.cols) {
                let s = dot8_pair(gate_row, up_row, in_base + gidx, gidx, lane);
                sum_g = sum_g + s.x;
                sum_u = sum_u + s.y;
            }
        }
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let idx = r * 32u + lane;
            red_g[idx] = red_g[idx] + red_g[idx + stride];
            red_u[idx] = red_u[idx] + red_u[idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && valid) {
        let gv = red_g[r * 32u];
        let uv = red_u[r * 32u];
        let pair = p.pair_start + wgid.z;
        moe_act[p.out_off + pair * p.rows + row] = (gv / (1.0 + exp(-gv))) * uv;
    }
}

@compute @workgroup_size(256)
fn down(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let valid = row < p.rows && wgid.z < p.pair_len;
    var sum: f32 = 0.0;
    if (valid) {
        let pair = p.pair_start + wgid.z;
        let down_row = p.gate_off + row * p.row_words;
        let in_base = pair * p.cols;
        let chunks = (p.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < p.cols) {
                sum = sum + dot8(down_row, in_base + gidx, gidx, lane);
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
            let idx = r * 32u + lane;
            red[idx] = red[idx] + red[idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && valid) {
        let pair = p.pair_start + wgid.z;
        moe_tmp[pair * p.rows + row] = red[r * 32u];
    }
}

// Phase 2B-2 device-routed expert kernels. `dp` occupies binding 2 in its own
// entry points (per-entry-point globals do not collide with `p` above).
struct DevParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    experts_off: u32,
    slot_words: u32,
    layer_base_word: u32,
    mat_off_words: u32,
    row_words: u32,
    topk: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
};

@group(0) @binding(2) var<uniform> dp: DevParams;

@compute @workgroup_size(256)
fn gate_up_dev(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let pair = wgid.z;
    let valid = row < dp.rows;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    if (valid) {
        let topk = max(dp.topk, 1u);
        let tok = pair / topk;
        let expert = route[dp.experts_off + pair];
        let gate_row =
            dp.layer_base_word + expert * dp.slot_words + dp.mat_off_words + row * dp.row_words;
        let up_row = gate_row + dp.rows * dp.row_words;
        let in_base = dp.in_off + tok * dp.cols;
        let chunks = (dp.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < dp.cols) {
                let s = dot8_pair(gate_row, up_row, in_base + gidx, gidx, lane);
                sum_g = sum_g + s.x;
                sum_u = sum_u + s.y;
            }
        }
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let idx = r * 32u + lane;
            red_g[idx] = red_g[idx] + red_g[idx + stride];
            red_u[idx] = red_u[idx] + red_u[idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && valid) {
        let gv = red_g[r * 32u];
        let uv = red_u[r * 32u];
        moe_act[dp.out_off + pair * dp.rows + row] = (gv / (1.0 + exp(-gv))) * uv;
    }
}

@compute @workgroup_size(256)
fn down_dev(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let pair = wgid.z;
    let valid = row < dp.rows;
    var sum: f32 = 0.0;
    if (valid) {
        let expert = route[dp.experts_off + pair];
        let down_row =
            dp.layer_base_word + expert * dp.slot_words + dp.mat_off_words + row * dp.row_words;
        let in_base = pair * dp.cols;
        let chunks = (dp.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < dp.cols) {
                sum = sum + dot8(down_row, in_base + gidx, gidx, lane);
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
            let idx = r * 32u + lane;
            red[idx] = red[idx] + red[idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u && valid) {
        moe_tmp[dp.out_off + pair * dp.rows + row] = red[r * 32u];
    }
}

struct PairRows4 {
    g0: f32,
    u0: f32,
    g1: f32,
    u1: f32,
    g2: f32,
    u2: f32,
    g3: f32,
    u3: f32,
};

struct SumRows4 {
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
};

// Phase 2C-2 multi-row batch kernels: one workgroup processes a tile of
// `ROW_TILE` consecutive expert pairs, decoding each weight once per k into
// small local arrays and reusing it across the tile's rows. Each row runs the
// same 8-step dot-product loop as the single-row `dot8_pair`/`dot8` helpers so
// per-pair accumulation and rounding order match the single-row entries
// (verified bit-exact on the tested adapter; see caveat below); the tile early
// return and all barriers depend only on workgroup-uniform values.
// Cross-platform caveat: rows-on vs rows-off outputs are verified bit-exact
// on the tested RTX 4080 Vulkan adapter (the shipped rows-on/rows-off tests
// are the per-platform oracle); WGSL backends/drivers may contract or
// reassociate differently per code shape, so other adapters or driver
// updates can differ by a few ULP.

const ROW_TILE: u32 = 4u;

fn dot8_pair_rows(gate_row: u32, up_row: u32, xb0: u32, xb1: u32, xb2: u32, xb3: u32, nrows: u32, gidx: u32, lane: u32) -> PairRows4 {
    let b = gidx >> 8u;
    let bo = b * 136u;
    let ib = lane >> 2u;
    let l = (lane & 3u) * 8u;
    let shift = select(0u, 4u, l >= 16u);
    let qoff = bo + 8u + ib * 16u + (l & 15u);
    let gsh = u16_at(gate_row, bo + 2u);
    let ush = u16_at(up_row, bo + 2u);
    let gsl = byte_at(gate_row, bo + 4u + (ib >> 1u));
    let usl = byte_at(up_row, bo + 4u + (ib >> 1u));
    let gls = select(gsl & 0xfu, gsl >> 4u, (ib & 1u) != 0u)
        | (((gsh >> (2u * ib)) & 3u) << 4u);
    let uls = select(usl & 0xfu, usl >> 4u, (ib & 1u) != 0u)
        | (((ush >> (2u * ib)) & 3u) << 4u);
    let gdl = f16_at(gate_row, bo) * f32(i32(gls) - 32);
    let udl = f16_at(up_row, bo) * f32(i32(uls) - 32);
    let g0 = u32_at(gate_row, qoff);
    let g1 = u32_at(gate_row, qoff + 4u);
    let u0 = u32_at(up_row, qoff);
    let u1 = u32_at(up_row, qoff + 4u);
    var wg_v: array<f32, 8>;
    var wu_v: array<f32, 8>;
    var acc_g0: f32 = 0.0;
    var acc_u0: f32 = 0.0;
    var acc_g1: f32 = 0.0;
    var acc_u1: f32 = 0.0;
    var acc_g2: f32 = 0.0;
    var acc_u2: f32 = 0.0;
    var acc_g3: f32 = 0.0;
    var acc_u3: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let gw = select(g1, g0, t < 4u);
        let uw = select(u1, u0, t < 4u);
        let gb = (gw >> ((t & 3u) * 8u)) & 0xffu;
        let ub = (uw >> ((t & 3u) * 8u)) & 0xffu;
        let gval = gdl * iq4nl_value((gb >> shift) & 0xfu);
        let uval = udl * iq4nl_value((ub >> shift) & 0xfu);
        wg_v[t] = gval;
        wu_v[t] = uval;
    }
    if (0u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            let x = act[xb0 + gidx + kk];
            acc_g0 = acc_g0 + wg_v[kk] * x;
            acc_u0 = acc_u0 + wu_v[kk] * x;
        }
    }
    if (1u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            let x = act[xb1 + gidx + kk];
            acc_g1 = acc_g1 + wg_v[kk] * x;
            acc_u1 = acc_u1 + wu_v[kk] * x;
        }
    }
    if (2u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            let x = act[xb2 + gidx + kk];
            acc_g2 = acc_g2 + wg_v[kk] * x;
            acc_u2 = acc_u2 + wu_v[kk] * x;
        }
    }
    if (3u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            let x = act[xb3 + gidx + kk];
            acc_g3 = acc_g3 + wg_v[kk] * x;
            acc_u3 = acc_u3 + wu_v[kk] * x;
        }
    }
    return PairRows4(acc_g0, acc_u0, acc_g1, acc_u1, acc_g2, acc_u2, acc_g3, acc_u3);
}

fn dot8_rows(down_row: u32, xb0: u32, xb1: u32, xb2: u32, xb3: u32, nrows: u32, gidx: u32, lane: u32) -> SumRows4 {
    let b = gidx >> 8u;
    let bo = b * 136u;
    let ib = lane >> 2u;
    let l = (lane & 3u) * 8u;
    let shift = select(0u, 4u, l >= 16u);
    let qoff = bo + 8u + ib * 16u + (l & 15u);
    let sh = u16_at(down_row, bo + 2u);
    let sl = byte_at(down_row, bo + 4u + (ib >> 1u));
    let ls = select(sl & 0xfu, sl >> 4u, (ib & 1u) != 0u) | (((sh >> (2u * ib)) & 3u) << 4u);
    let dl = f16_at(down_row, bo) * f32(i32(ls) - 32);
    let q0 = u32_at(down_row, qoff);
    let q1 = u32_at(down_row, qoff + 4u);
    var ws_v: array<f32, 8>;
    var acc_s0: f32 = 0.0;
    var acc_s1: f32 = 0.0;
    var acc_s2: f32 = 0.0;
    var acc_s3: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let qw = select(q1, q0, t < 4u);
        let qb = (qw >> ((t & 3u) * 8u)) & 0xffu;
        let val = dl * iq4nl_value((qb >> shift) & 0xfu);
        ws_v[t] = val;
    }
    if (0u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            acc_s0 = acc_s0 + ws_v[kk] * moe_act[xb0 + gidx + kk];
        }
    }
    if (1u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            acc_s1 = acc_s1 + ws_v[kk] * moe_act[xb1 + gidx + kk];
        }
    }
    if (2u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            acc_s2 = acc_s2 + ws_v[kk] * moe_act[xb2 + gidx + kk];
        }
    }
    if (3u < nrows) {
        for (var kk: u32 = 0u; kk < 8u; kk = kk + 1u) {
            acc_s3 = acc_s3 + ws_v[kk] * moe_act[xb3 + gidx + kk];
        }
    }
    return SumRows4(acc_s0, acc_s1, acc_s2, acc_s3);
}

@compute @workgroup_size(256)
fn gate_up_rows(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    let tile_base = wgid.z * ROW_TILE;
    if (tile_base >= p.pair_len) {
        return;
    }
    let nrows = min(ROW_TILE, p.pair_len - tile_base);
    var x_bases: array<u32, ROW_TILE>;
    for (var rr: u32 = 0u; rr < ROW_TILE; rr = rr + 1u) {
        x_bases[rr] = 0u;
    }
    for (var rr: u32 = 0u; rr < nrows; rr = rr + 1u) {
        let pair = p.pair_start + tile_base + rr;
        let tok = route[p.token_ids_off + pair];
        x_bases[rr] = p.in_off + tok * p.cols;
    }
    var sum_g: array<f32, ROW_TILE>;
    var sum_u: array<f32, ROW_TILE>;
    for (var rr: u32 = 0u; rr < ROW_TILE; rr = rr + 1u) {
        sum_g[rr] = 0.0;
        sum_u[rr] = 0.0;
    }
    if (valid) {
        let gate_row = p.gate_off + row * p.row_words;
        let up_row = p.up_off + row * p.row_words;
        let chunks = (p.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < p.cols) {
                let s = dot8_pair_rows(gate_row, up_row, x_bases[0], x_bases[1], x_bases[2], x_bases[3], nrows, gidx, lane);
                sum_g[0] = sum_g[0] + s.g0;
                sum_u[0] = sum_u[0] + s.u0;
                sum_g[1] = sum_g[1] + s.g1;
                sum_u[1] = sum_u[1] + s.u1;
                sum_g[2] = sum_g[2] + s.g2;
                sum_u[2] = sum_u[2] + s.u2;
                sum_g[3] = sum_g[3] + s.g3;
                sum_u[3] = sum_u[3] + s.u3;
            }
        }
    }
    for (var rr: u32 = 0u; rr < nrows; rr = rr + 1u) {
        red_g[lid] = sum_g[rr];
        red_u[lid] = sum_u[rr];
        workgroupBarrier();
        var stride: u32 = 16u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lane < stride) {
                let idx = r * 32u + lane;
                red_g[idx] = red_g[idx] + red_g[idx + stride];
                red_u[idx] = red_u[idx] + red_u[idx + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (lane == 0u && valid) {
            let gv = red_g[r * 32u];
            let uv = red_u[r * 32u];
            let pair = p.pair_start + tile_base + rr;
            moe_act[p.out_off + pair * p.rows + row] = (gv / (1.0 + exp(-gv))) * uv;
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn down_rows(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let lane = lid & 31u;
    let r = lid >> 5u;
    let row = (wgid.x + wgid.y * 65535u) * 8u + r;
    let valid = row < p.rows;
    let tile_base = wgid.z * ROW_TILE;
    if (tile_base >= p.pair_len) {
        return;
    }
    let nrows = min(ROW_TILE, p.pair_len - tile_base);
    var x_bases: array<u32, ROW_TILE>;
    for (var rr: u32 = 0u; rr < ROW_TILE; rr = rr + 1u) {
        x_bases[rr] = 0u;
    }
    for (var rr: u32 = 0u; rr < nrows; rr = rr + 1u) {
        let pair = p.pair_start + tile_base + rr;
        x_bases[rr] = pair * p.cols;
    }
    var sum: array<f32, ROW_TILE>;
    for (var rr: u32 = 0u; rr < ROW_TILE; rr = rr + 1u) {
        sum[rr] = 0.0;
    }
    if (valid) {
        let down_row = p.gate_off + row * p.row_words;
        let chunks = (p.cols + 255u) >> 8u;
        for (var c: u32 = 0u; c < chunks; c = c + 1u) {
            let gidx = c * 256u + lane * 8u;
            if (gidx < p.cols) {
                let s = dot8_rows(down_row, x_bases[0], x_bases[1], x_bases[2], x_bases[3], nrows, gidx, lane);
                sum[0] = sum[0] + s.v0;
                sum[1] = sum[1] + s.v1;
                sum[2] = sum[2] + s.v2;
                sum[3] = sum[3] + s.v3;
            }
        }
    }
    for (var rr: u32 = 0u; rr < nrows; rr = rr + 1u) {
        red[lid] = sum[rr];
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
            let pair = p.pair_start + tile_base + rr;
            moe_tmp[pair * p.rows + row] = red[r * 32u];
        }
        workgroupBarrier();
    }
}
