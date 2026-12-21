// Raw GGML Q8_0 matrix-vector product (mimo2).
// Raw block: 34 bytes = f16 d (little-endian) followed by 32 signed i8 values.
// Rows are byte-addressed inside a word storage buffer, so paths with 34-byte
// blocks remain correct for any row alignment.

struct GemvParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<uniform> p: GemvParams;

var<workgroup> red: array<f32, 128>;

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

fn quads4(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(w << 24u) >> 24u),
        f32(i32(w << 16u) >> 24u),
        f32(i32(w << 8u) >> 24u),
        f32(i32(w) >> 24u),
    );
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let idx = wg.x + wg.y * 65535u;
    if (idx >= p.rows) {
        return;
    }
    let row = p.row_start + idx;
    let blocks = p.cols >> 5u;
    let row_bytes = row * blocks * 34u;
    var sum: f32 = 0.0;
    var b: u32 = lid;
    loop {
        if (b >= blocks) {
            break;
        }
        let bo = row_bytes + b * 34u;
        let d = f16_at(bo);
        let x_base = p.in_off + b * 32u;
        var blk: f32 = 0.0;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = u32_at(bo + 2u + k * 4u);
            let xi = x_base + k * 4u;
            let x = vec4<f32>(
                act[xi],
                act[xi + 1u],
                act[xi + 2u],
                act[xi + 3u],
            );
            blk = blk + dot(quads4(w), x);
        }
        sum = sum + blk * d;
        b = b + 128u;
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        var v = red[0];
        if (p.res_off != 0xffffffffu) {
            v = v + act[p.res_off + idx];
        }
        act[p.out_off + idx] = v;
    }
}
