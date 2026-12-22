// Batched token embedding (mimo2): raw F32 or Q8_0 rows selected by a token
// id buffer. One workgroup of 256 lanes covers one hidden slice of one token.

struct EmbedBatchParams {
    n_tokens: u32,
    hidden: u32,
    out_off: u32,
    is_q8: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<uniform> p: EmbedBatchParams;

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
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let i = wg.x * 256u + lid3.x;
    if (i >= p.hidden) {
        return;
    }
    let tok = wg.y;
    if (tok >= p.n_tokens) {
        return;
    }
    let token = tokens[tok];
    let out = p.out_off + tok * p.hidden + i;
    if (p.is_q8 != 0u) {
        let blocks = p.hidden >> 5u;
        let b = i >> 5u;
        let within = i & 31u;
        let block_off = token * blocks * 34u + b * 34u;
        let d = unpack2x16float(u16_at(block_off)).x;
        let q = signed_byte_at(block_off + 2u + within);
        act[out] = q * d;
    } else {
        act[out] = bitcast<f32>(weight[token * p.hidden + i]);
    }
}
