// Raw GGML Q8_0 token embedding row dequantization (mimo2).

struct EmbedParams {
    token: u32,
    out_off: u32,
    hidden: u32,
    _p0: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<uniform> p: EmbedParams;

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

fn signed_byte_at(off: u32) -> f32 {
    let w = weight[off >> 2u];
    let sh = (off & 3u) * 8u;
    let b = (w >> sh) & 0xffu;
    return f32(i32(b << 24u) >> 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hidden) {
        return;
    }
    let blocks = p.hidden >> 5u;
    let b = i >> 5u;
    let within = i & 31u;
    let row_off = p.token * blocks * 34u;
    let block_off = row_off + b * 34u;
    let d = unpack2x16float(u16_at(block_off)).x;
    let q = signed_byte_at(block_off + 2u + within);
    act[p.out_off + i] = q * d;
}
