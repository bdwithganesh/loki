// Raw GGML embedding-row lookup kernels for the Muse-Glimmer GPU backend.
// One invocation per hidden element; supports F32, IQ4_XS, Q5_K and Q6_K.

struct EmbedParams {
    token: u32,
    out_off: u32,
    hidden: u32,
    row_bytes: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
};

@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<u32>;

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

@compute @workgroup_size(256)
fn embed_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    let row_base = p.token * p.row_bytes;
    act[p.out_off + d] = bitcast<f32>(u32_at(row_base + d * 4u));
}

@compute @workgroup_size(256)
fn embed_iq4xs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    let row_base = p.token * p.row_bytes;
    let b = d >> 8u;
    let within = d & 255u;
    let ib = within >> 5u;
    let pos = within & 31u;
    let bo = row_base + b * 136u;
    let sh = u16_at(bo + 2u);
    let sl = byte_at(bo + 4u + (ib >> 1u));
    let ls = select(sl & 0xfu, sl >> 4u, (ib & 1u) != 0u)
        | (((sh >> (2u * ib)) & 3u) << 4u);
    let dl = f16_at(bo) * f32(i32(ls) - 32);
    let qb = byte_at(bo + 8u + ib * 16u + (pos & 15u));
    let nib = select(qb & 0xfu, qb >> 4u, pos >= 16u);
    act[p.out_off + d] = dl * iq4nl_value(nib);
}

@compute @workgroup_size(256)
fn embed_q5k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    let row_base = p.token * p.row_bytes;
    let b = d >> 8u;
    let within = d & 255u;
    let j = within >> 5u;
    let l = within & 31u;
    let bo = row_base + b * 176u;
    let dm = unpack2x16float(u32_at(bo));
    var sc: u32 = 0u;
    var mn: u32 = 0u;
    if (j < 4u) {
        sc = byte_at(bo + 4u + j) & 63u;
        mn = byte_at(bo + 8u + j) & 63u;
    } else {
        sc = (byte_at(bo + 8u + j) & 0xfu) | ((byte_at(bo + j) >> 6u) << 4u);
        mn = (byte_at(bo + 8u + j) >> 4u) | ((byte_at(bo + 4u + j) >> 6u) << 4u);
    }
    let d1 = dm.x * f32(sc);
    let m1 = dm.y * f32(mn);
    let qh = byte_at(bo + 16u + l);
    let qs = byte_at(bo + 48u + (j >> 1u) * 32u + l);
    let nib = (qs >> ((j & 1u) * 4u)) & 0xfu;
    let hi = ((qh >> j) & 1u) << 4u;
    act[p.out_off + d] = d1 * f32(nib | hi) - m1;
}

@compute @workgroup_size(256)
fn embed_q6k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= p.hidden) {
        return;
    }
    let row_base = p.token * p.row_bytes;
    let b = d >> 8u;
    let within = d & 255u;
    let half = within >> 7u;
    let rem = within & 127u;
    let l = rem & 31u;
    let which = rem >> 5u;
    let bo = row_base + b * 210u;
    let is = l >> 4u;
    let dscale = f16_at(bo + 208u)
        * f32(signed_i8(byte_at(bo + 192u + half * 8u + is + which * 2u)));
    let ql = byte_at(bo + half * 64u + (which & 1u) * 32u + l);
    let nib = select(ql & 0xfu, ql >> 4u, which >= 2u);
    let qh = byte_at(bo + 128u + half * 32u + l);
    let bits = (qh >> (which * 2u)) & 3u;
    let qv = i32(nib | (bits << 4u)) - 32;
    act[p.out_off + d] = dscale * f32(qv);
}
