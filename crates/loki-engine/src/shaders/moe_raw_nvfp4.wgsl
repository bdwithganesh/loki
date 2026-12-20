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

// Raw GGML NVFP4 block (36 bytes): four UE4M3 sub-block scale bytes at 0..4,
// then 32 nibble bytes at 4..36 (8 bytes per 16-value sub-block; low nibble ->
// value j 0..7, high nibble -> value j+8). UE4M3 decode matches
// quant.rs::ue4m3_to_fp32 (x==0 or 0x7F -> 0; exp=(x>>3)&0xF, 3-bit mantissa,
// bias 7, returned scaled by 0.5). E2M1 values match quant.rs KVALUES_FP4.
// 8 rows/WG; 32 lanes/row; each lane handles 8 consecutive values of one
// 64-value block (gidx >> 6 = block, gidx & 63 = first value index).
fn ue4m3_scale(x: u32) -> f32 {
    if (x == 0u || x == 0x7fu) {
        return 0.0;
    }
    let e = (x >> 3u) & 0xfu;
    let man = f32(x & 7u);
    if (e == 0u) {
        let sc = bitcast<f32>(117u << 23u);
        return man * sc;
    }
    let sc = bitcast<f32>((e + 119u) << 23u);
    return (1.0 + man * 0.125) * sc;
}

// KVALUES_FP4 from ggml-common.h / quant.rs (E2M1 codebook; codes 0 and 8
// are both +0.0, signs are codes 8..15). Module-scope `var<private>` (not
// `const`) so naga/backends accept the runtime index in `fp4_value`; 16 f32
// values stay in registers/private memory as a branch-free lookup.
var<private> KVALUES_FP4: array<f32, 16> = array<f32, 16>(
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
);

fn fp4_value(i: u32) -> f32 {
    return KVALUES_FP4[i & 15u];
}

fn dot8_pair(gate_row: u32, up_row: u32, x_base: u32, gidx: u32) -> vec2<f32> {
    let b = gidx >> 6u;
    let r = gidx & 63u;
    let bo = b * 36u;
    let s = r >> 4u;
    let d_g = ue4m3_scale(byte_at(gate_row, bo + s));
    let d_u = ue4m3_scale(byte_at(up_row, bo + s));
    let shift = select(0u, 4u, (r & 8u) != 0u);
    let qoff = bo + 4u + s * 8u;
    let g0 = u32_at(gate_row, qoff);
    let g1 = u32_at(gate_row, qoff + 4u);
    let u0 = u32_at(up_row, qoff);
    let u1 = u32_at(up_row, qoff + 4u);
    var sg: f32 = 0.0;
    var su: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let gw = select(g1, g0, k < 4u);
        let uw = select(u1, u0, k < 4u);
        let gb = (gw >> ((k & 3u) * 8u)) & 0xffu;
        let ub = (uw >> ((k & 3u) * 8u)) & 0xffu;
        let gval = fp4_value((gb >> shift) & 0xfu) * d_g;
        let uval = fp4_value((ub >> shift) & 0xfu) * d_u;
        let x = act[x_base + k];
        sg = sg + gval * x;
        su = su + uval * x;
    }
    return vec2<f32>(sg, su);
}

fn dot8(down_row: u32, x_base: u32, gidx: u32) -> f32 {
    let b = gidx >> 6u;
    let r = gidx & 63u;
    let bo = b * 36u;
    let s = r >> 4u;
    let d = ue4m3_scale(byte_at(down_row, bo + s));
    let shift = select(0u, 4u, (r & 8u) != 0u);
    let qoff = bo + 4u + s * 8u;
    let w0 = u32_at(down_row, qoff);
    let w1 = u32_at(down_row, qoff + 4u);
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let w = select(w1, w0, k < 4u);
        let qb = (w >> ((k & 3u) * 8u)) & 0xffu;
        let val = fp4_value((qb >> shift) & 0xfu) * d;
        sum = sum + val * moe_act[x_base + k];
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
