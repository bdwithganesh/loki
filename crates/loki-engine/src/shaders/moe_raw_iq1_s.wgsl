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
@group(0) @binding(6) var<storage, read> iq_tables: array<u32>;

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

fn signed_i8(b: u32) -> i32 {
    let v = i32(b);
    if (b >= 128u) {
        return v - 256;
    }
    return v;
}

// IQ2 lookup tables live in the read-only storage buffer at binding 6:
// words 0..32 KSIGNS_W, 32..288 XXS_LO, 288..544 XXS_HI, 544..1056 XS_LO,
// 1056..1568 XS_HI (see gpu_moe.rs MOE_RAW_IQ2_* offsets).
const IQ_SIGNS_OFF: u32 = 0u;
const IQ1S_LO_OFF: u32 = 3616u;
const IQ1S_HI_OFF: u32 = 5664u;

fn iq_signs(idx: u32) -> u32 {
    let w = iq_tables[IQ_SIGNS_OFF + (idx >> 2u)];
    return (w >> ((idx & 3u) * 8u)) & 0xffu;
}

fn grid_byte(lo_off: u32, hi_off: u32, idx: u32, j: u32) -> f32 {
    let w = iq_tables[select(lo_off, hi_off, j >= 4u) + idx];
    return f32((w >> ((j & 3u) * 8u)) & 0xffu);
}

// Raw GGML IQ1_S block (50 bytes; rows word-padded): d f16 at 0, 32 qs
// bytes at 2..34, 16 qh bytes at 34..50 (8 little-endian u16 words).
// 256 values/block, 8 sub-blocks of 32 values; each lane handles one 8-value
// grid group: block b = gidx >> 8, ib = lane >> 2, l = lane & 3.
// qhw = qh[ib]: dl = d * (2*((qhw>>12)&7)+1), delta = sign bit15 ? -0.125 :
// +0.125, idx = qs[4*ib+l] | (((qhw >> (3*l)) & 7) << 8) (0..2047).
// Grid bytes are signed i8 values from IQ1S_GRID at the binding-6 table.
fn dot8_pair(gate_row: u32, up_row: u32, x_base: u32, gidx: u32, lane: u32) -> vec2<f32> {
    let b = gidx >> 8u;
    let bo = b * 50u;
    let ib = lane >> 2u;
    let l = lane & 3u;
    let gqhw = u16_at(gate_row, bo + 34u + 2u * ib);
    let uqhw = u16_at(up_row, bo + 34u + 2u * ib);
    let gdl = f16_at(gate_row, bo) * f32(2u * ((gqhw >> 12u) & 7u) + 1u);
    let udl = f16_at(up_row, bo) * f32(2u * ((uqhw >> 12u) & 7u) + 1u);
    let gdelta = select(0.125, -0.125, (gqhw & 0x8000u) != 0u);
    let udelta = select(0.125, -0.125, (uqhw & 0x8000u) != 0u);
    let gidx_g = byte_at(gate_row, bo + 2u + 4u * ib + l)
        | (((gqhw >> (3u * l)) & 7u) << 8u);
    let uidx_g = byte_at(up_row, bo + 2u + 4u * ib + l)
        | (((uqhw >> (3u * l)) & 7u) << 8u);
    var sg: f32 = 0.0;
    var su: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let gv = f32(signed_i8(u32(grid_byte(IQ1S_LO_OFF, IQ1S_HI_OFF, gidx_g, j))));
        let uv = f32(signed_i8(u32(grid_byte(IQ1S_LO_OFF, IQ1S_HI_OFF, uidx_g, j))));
        let gval = gdl * (gv + gdelta);
        let uval = udl * (uv + udelta);
        let x = act[x_base + j];
        sg = sg + gval * x;
        su = su + uval * x;
    }
    return vec2<f32>(sg, su);
}

fn dot8(down_row: u32, x_base: u32, gidx: u32, lane: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 50u;
    let ib = lane >> 2u;
    let l = lane & 3u;
    let qhw = u16_at(down_row, bo + 34u + 2u * ib);
    let dl = f16_at(down_row, bo) * f32(2u * ((qhw >> 12u) & 7u) + 1u);
    let delta = select(0.125, -0.125, (qhw & 0x8000u) != 0u);
    let idx_g = byte_at(down_row, bo + 2u + 4u * ib + l)
        | (((qhw >> (3u * l)) & 7u) << 8u);
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let v = f32(signed_i8(u32(grid_byte(IQ1S_LO_OFF, IQ1S_HI_OFF, idx_g, j))));
        let val = dl * (v + delta);
        let x = moe_act[x_base + j];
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
