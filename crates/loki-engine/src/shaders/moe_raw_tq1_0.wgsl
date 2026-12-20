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

fn byte_at(base: u32, off: u32) -> u32 {
    return (pool[base + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(base: u32, off: u32) -> u32 {
    let w = base + (off >> 2u);
    let sh = (off & 3u) * 8u;
    if (sh == 0u) {
        return pool[w] & 0xffffu;
    }
    if (sh == 8u) {
        return (pool[w] >> 8u) & 0xffffu;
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

// Raw GGML TQ1_0 block (54 bytes; rows word-padded): qs[48] at 0..48, qh[4]
// at 48..52, d f16 at 52..54. Base-3 trit packing (quant.rs::trit_value):
//   stage 1: qs[0..32), 5 pow3 positions x 32 values (values 0..160);
//   stage 2: qs[32..48), 5 positions x 16 values (160..240);
//   tail:    qh[0..4), 4 positions (1,3,9,27) x 4 values (240..256).
// 8 rows/WG; 32 lanes/row; each lane handles 8 consecutive values of one
// 256-value block (gidx >> 8 = block, gidx & 255 = first value index).
fn pow3_at(i: u32) -> u32 {
    if (i == 0u) {
        return 1u;
    }
    if (i == 1u) {
        return 3u;
    }
    if (i == 2u) {
        return 9u;
    }
    if (i == 3u) {
        return 27u;
    }
    return 81u;
}

fn trit_value(byte: u32, p: u32) -> f32 {
    let q = (byte * p) & 0xffu;
    let xi = (q * 3u) >> 8u;
    return f32(xi) - 1.0;
}

fn dot8_pair(gate_row: u32, up_row: u32, x_base: u32, gidx: u32) -> vec2<f32> {
    let b = gidx >> 8u;
    let r = gidx & 255u;
    let bo = b * 54u;
    let d_g = f16_at(gate_row, bo + 52u);
    let d_u = f16_at(up_row, bo + 52u);
    var sg: f32 = 0.0;
    var su: f32 = 0.0;
    if (r < 160u) {
        let p = pow3_at(r >> 5u);
        let off = bo + (r & 31u);
        let g0 = u32_at(gate_row, off);
        let g1 = u32_at(gate_row, off + 4u);
        let u0 = u32_at(up_row, off);
        let u1 = u32_at(up_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let gw = select(g1, g0, k < 4u);
            let uw = select(u1, u0, k < 4u);
            let gb = (gw >> ((k & 3u) * 8u)) & 0xffu;
            let ub = (uw >> ((k & 3u) * 8u)) & 0xffu;
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            let x = act[x_base + k];
            sg = sg + gval * x;
            su = su + uval * x;
        }
    } else if (r < 240u) {
        let u = r - 160u;
        let p = pow3_at(u >> 4u);
        let off = bo + 32u + (u & 15u);
        let g0 = u32_at(gate_row, off);
        let g1 = u32_at(gate_row, off + 4u);
        let u0 = u32_at(up_row, off);
        let u1 = u32_at(up_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let gw = select(g1, g0, k < 4u);
            let uw = select(u1, u0, k < 4u);
            let gb = (gw >> ((k & 3u) * 8u)) & 0xffu;
            let ub = (uw >> ((k & 3u) * 8u)) & 0xffu;
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            let x = act[x_base + k];
            sg = sg + gval * x;
            su = su + uval * x;
        }
    } else {
        let u = r - 240u;
        let p_lo = pow3_at(u >> 2u);
        let p_hi = pow3_at((u >> 2u) + 1u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let uu = u + k;
            let p = select(p_hi, p_lo, k < 4u);
            let h = uu & 3u;
            let gb = byte_at(gate_row, bo + 48u + h);
            let ub = byte_at(up_row, bo + 48u + h);
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            let x = act[x_base + k];
            sg = sg + gval * x;
            su = su + uval * x;
        }
    }
    return vec2<f32>(sg, su);
}

fn dot8(down_row: u32, x_base: u32, gidx: u32) -> f32 {
    let b = gidx >> 8u;
    let r = gidx & 255u;
    let bo = b * 54u;
    let d = f16_at(down_row, bo + 52u);
    var sum: f32 = 0.0;
    if (r < 160u) {
        let p = pow3_at(r >> 5u);
        let off = bo + (r & 31u);
        let w0 = u32_at(down_row, off);
        let w1 = u32_at(down_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = select(w1, w0, k < 4u);
            let qb = (w >> ((k & 3u) * 8u)) & 0xffu;
            let val = trit_value(qb, p) * d;
            sum = sum + val * moe_act[x_base + k];
        }
    } else if (r < 240u) {
        let u = r - 160u;
        let p = pow3_at(u >> 4u);
        let off = bo + 32u + (u & 15u);
        let w0 = u32_at(down_row, off);
        let w1 = u32_at(down_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = select(w1, w0, k < 4u);
            let qb = (w >> ((k & 3u) * 8u)) & 0xffu;
            let val = trit_value(qb, p) * d;
            sum = sum + val * moe_act[x_base + k];
        }
    } else {
        let u = r - 240u;
        let p_lo = pow3_at(u >> 2u);
        let p_hi = pow3_at((u >> 2u) + 1u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let uu = u + k;
            let p = select(p_hi, p_lo, k < 4u);
            let h = uu & 3u;
            let qb = byte_at(down_row, bo + 48u + h);
            let val = trit_value(qb, p) * d;
            sum = sum + val * moe_act[x_base + k];
        }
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
                let s = dot8_pair(gate_row, up_row, in_base + gidx, gidx);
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
                sum = sum + dot8(down_row, in_base + gidx, gidx);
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
                let s = dot8_pair(gate_row, up_row, in_base + gidx, gidx);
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
                sum = sum + dot8(down_row, in_base + gidx, gidx);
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

fn dot8_pair_rows(gate_row: u32, up_row: u32, xb0: u32, xb1: u32, xb2: u32, xb3: u32, nrows: u32, gidx: u32) -> PairRows4 {
    let b = gidx >> 8u;
    let r = gidx & 255u;
    let bo = b * 54u;
    let d_g = f16_at(gate_row, bo + 52u);
    let d_u = f16_at(up_row, bo + 52u);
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
    if (r < 160u) {
        let p = pow3_at(r >> 5u);
        let off = bo + (r & 31u);
        let g0 = u32_at(gate_row, off);
        let g1 = u32_at(gate_row, off + 4u);
        let u0 = u32_at(up_row, off);
        let u1 = u32_at(up_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let gw = select(g1, g0, k < 4u);
            let uw = select(u1, u0, k < 4u);
            let gb = (gw >> ((k & 3u) * 8u)) & 0xffu;
            let ub = (uw >> ((k & 3u) * 8u)) & 0xffu;
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            wg_v[k] = gval;
            wu_v[k] = uval;
        }
    } else if (r < 240u) {
        let u = r - 160u;
        let p = pow3_at(u >> 4u);
        let off = bo + 32u + (u & 15u);
        let g0 = u32_at(gate_row, off);
        let g1 = u32_at(gate_row, off + 4u);
        let u0 = u32_at(up_row, off);
        let u1 = u32_at(up_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let gw = select(g1, g0, k < 4u);
            let uw = select(u1, u0, k < 4u);
            let gb = (gw >> ((k & 3u) * 8u)) & 0xffu;
            let ub = (uw >> ((k & 3u) * 8u)) & 0xffu;
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            wg_v[k] = gval;
            wu_v[k] = uval;
        }
    } else {
        let u = r - 240u;
        let p_lo = pow3_at(u >> 2u);
        let p_hi = pow3_at((u >> 2u) + 1u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let uu = u + k;
            let p = select(p_hi, p_lo, k < 4u);
            let h = uu & 3u;
            let gb = byte_at(gate_row, bo + 48u + h);
            let ub = byte_at(up_row, bo + 48u + h);
            let gval = trit_value(gb, p) * d_g;
            let uval = trit_value(ub, p) * d_u;
            wg_v[k] = gval;
            wu_v[k] = uval;
        }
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

fn dot8_rows(down_row: u32, xb0: u32, xb1: u32, xb2: u32, xb3: u32, nrows: u32, gidx: u32) -> SumRows4 {
    let b = gidx >> 8u;
    let r = gidx & 255u;
    let bo = b * 54u;
    let d = f16_at(down_row, bo + 52u);
    var ws_v: array<f32, 8>;
    var acc_s0: f32 = 0.0;
    var acc_s1: f32 = 0.0;
    var acc_s2: f32 = 0.0;
    var acc_s3: f32 = 0.0;
    if (r < 160u) {
        let p = pow3_at(r >> 5u);
        let off = bo + (r & 31u);
        let w0 = u32_at(down_row, off);
        let w1 = u32_at(down_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = select(w1, w0, k < 4u);
            let qb = (w >> ((k & 3u) * 8u)) & 0xffu;
            let val = trit_value(qb, p) * d;
            ws_v[k] = val;
        }
    } else if (r < 240u) {
        let u = r - 160u;
        let p = pow3_at(u >> 4u);
        let off = bo + 32u + (u & 15u);
        let w0 = u32_at(down_row, off);
        let w1 = u32_at(down_row, off + 4u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = select(w1, w0, k < 4u);
            let qb = (w >> ((k & 3u) * 8u)) & 0xffu;
            let val = trit_value(qb, p) * d;
            ws_v[k] = val;
        }
    } else {
        let u = r - 240u;
        let p_lo = pow3_at(u >> 2u);
        let p_hi = pow3_at((u >> 2u) + 1u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let uu = u + k;
            let p = select(p_hi, p_lo, k < 4u);
            let h = uu & 3u;
            let qb = byte_at(down_row, bo + 48u + h);
            let val = trit_value(qb, p) * d;
            ws_v[k] = val;
        }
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
                let s = dot8_pair_rows(gate_row, up_row, x_bases[0], x_bases[1], x_bases[2], x_bases[3], nrows, gidx);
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
                let s = dot8_rows(down_row, x_bases[0], x_bases[1], x_bases[2], x_bases[3], nrows, gidx);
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
