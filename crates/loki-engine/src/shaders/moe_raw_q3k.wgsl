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

// Raw GGML Q3_K block (110 bytes; rows word-padded).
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

// Raw GGML Q3_K block (110 bytes; rows word-padded): hm[32], qs[64],
// raw[12] (16 signed 6-bit scales via ggml aux word shuffle), d f16 at 108.
// 256 values/block; 8 rows/WG; 32 lanes/row; each lane handles 8
// consecutive values. Group g = lane >> 1 (16 values): n = g >> 3, k = g & 7,
// shift = (k >> 1)*2, hm mask = 1 << (g >> 1), q/flags bytes at half = k & 1
// offsets (hm: half*16 + l, qs: 32 + n*32 + half*16 + l).
fn q3k_scale(word0: u32, word1: u32, tmp: u32, g: u32) -> f32 {
    let w0 = (word0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
    let w1 = (word1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
    let w2 = ((word0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
    let w3 = ((word1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
    var w: u32 = w0;
    if (g >= 4u) {
        w = w1;
    }
    if (g >= 8u) {
        w = w2;
    }
    if (g >= 12u) {
        w = w3;
    }
    let byte = (w >> ((g & 3u) * 8u)) & 0xffu;
    return f32(signed_i8(byte) - 32);
}

fn dot8_pair(gate_row: u32, up_row: u32, x_base: u32, gidx: u32, lane: u32) -> vec2<f32> {
    let b = gidx >> 8u;
    let bo = b * 110u;
    let g = lane >> 1u;
    let l = (lane & 1u) * 8u;
    let n = g >> 3u;
    let k = g & 7u;
    let half = k & 1u;
    let shift = (k >> 1u) * 2u;
    let mask = 1u << (g >> 1u);
    let hm_off = bo + half * 16u + l;
    let q_off = bo + 32u + n * 32u + half * 16u + l;
    let gdl = f16_at(gate_row, bo + 108u)
        * q3k_scale(
            u32_at(gate_row, bo + 96u),
            u32_at(gate_row, bo + 100u),
            u32_at(gate_row, bo + 104u),
            g,
        );
    let udl = f16_at(up_row, bo + 108u)
        * q3k_scale(
            u32_at(up_row, bo + 96u),
            u32_at(up_row, bo + 100u),
            u32_at(up_row, bo + 104u),
            g,
        );
    let gh0 = u32_at(gate_row, hm_off);
    let gh1 = u32_at(gate_row, hm_off + 4u);
    let gq0 = u32_at(gate_row, q_off);
    let gq1 = u32_at(gate_row, q_off + 4u);
    let uh0 = u32_at(up_row, hm_off);
    let uh1 = u32_at(up_row, hm_off + 4u);
    let uq0 = u32_at(up_row, q_off);
    let uq1 = u32_at(up_row, q_off + 4u);
    var sg: f32 = 0.0;
    var su: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let ghs = select(gh1, gh0, t < 4u);
        let gqs = select(gq1, gq0, t < 4u);
        let uhs = select(uh1, uh0, t < 4u);
        let uqs = select(uq1, uq0, t < 4u);
        let ghb = (ghs >> ((t & 3u) * 8u)) & 0xffu;
        let gqb = (gqs >> ((t & 3u) * 8u)) & 0xffu;
        let uhb = (uhs >> ((t & 3u) * 8u)) & 0xffu;
        let uqb = (uqs >> ((t & 3u) * 8u)) & 0xffu;
        let gh = select(4, 0, (ghb & mask) != 0u);
        let uh = select(4, 0, (uhb & mask) != 0u);
        let gval = gdl * f32(i32((gqb >> shift) & 3u) - gh);
        let uval = udl * f32(i32((uqb >> shift) & 3u) - uh);
        let x = act[x_base + t];
        sg = sg + gval * x;
        su = su + uval * x;
    }
    return vec2<f32>(sg, su);
}

fn dot8(down_row: u32, x_base: u32, gidx: u32, lane: u32) -> f32 {
    let b = gidx >> 8u;
    let bo = b * 110u;
    let g = lane >> 1u;
    let l = (lane & 1u) * 8u;
    let n = g >> 3u;
    let k = g & 7u;
    let half = k & 1u;
    let shift = (k >> 1u) * 2u;
    let mask = 1u << (g >> 1u);
    let hm_off = bo + half * 16u + l;
    let q_off = bo + 32u + n * 32u + half * 16u + l;
    let dl = f16_at(down_row, bo + 108u)
        * q3k_scale(
            u32_at(down_row, bo + 96u),
            u32_at(down_row, bo + 100u),
            u32_at(down_row, bo + 104u),
            g,
        );
    let h0 = u32_at(down_row, hm_off);
    let h1 = u32_at(down_row, hm_off + 4u);
    let q0 = u32_at(down_row, q_off);
    let q1 = u32_at(down_row, q_off + 4u);
    var sum: f32 = 0.0;
    for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let hs = select(h1, h0, t < 4u);
        let qs = select(q1, q0, t < 4u);
        let hb = (hs >> ((t & 3u) * 8u)) & 0xffu;
        let qb = (qs >> ((t & 3u) * 8u)) & 0xffu;
        let hv = select(4, 0, (hb & mask) != 0u);
        let val = dl * f32(i32((qb >> shift) & 3u) - hv);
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
