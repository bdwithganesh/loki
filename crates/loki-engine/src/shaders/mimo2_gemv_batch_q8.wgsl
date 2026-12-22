// Batched raw GGML Q8_0 matrix-matrix product with optional residual add
// (mimo2). One workgroup (128 lanes) computes one output row for up to four
// tokens, decoding each weight block once and reusing it across the token tile
// with the same per-token accumulation order as the single-token GEMV.

struct GemvBatchParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    res_off: u32,
    row_start: u32,
    n_tokens: u32,
    _p0: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<u32>;
@group(0) @binding(2) var<uniform> p: GemvBatchParams;

var<workgroup> red: array<f32, 512>;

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
    let t0 = wg.z * 4u;
    if (t0 >= p.n_tokens) {
        return;
    }
    let v1 = t0 + 1u < p.n_tokens;
    let v2 = t0 + 2u < p.n_tokens;
    let v3 = t0 + 3u < p.n_tokens;
    let row = p.row_start + idx;
    let blocks = p.cols >> 5u;
    let row_bytes = row * blocks * 34u;
    let in0 = p.in_off + t0 * p.cols;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var b: u32 = lid;
    loop {
        if (b >= blocks) {
            break;
        }
        let bo = row_bytes + b * 34u;
        let d = f16_at(bo);
        let x0 = in0 + b * 32u;
        let x1 = x0 + p.cols;
        let x2 = x0 + 2u * p.cols;
        let x3 = x0 + 3u * p.cols;
        var b0: f32 = 0.0;
        var b1: f32 = 0.0;
        var b2: f32 = 0.0;
        var b3: f32 = 0.0;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let w = u32_at(bo + 2u + k * 4u);
            let q = quads4(w);
            let o = k * 4u;
            b0 = b0 + dot(q, vec4<f32>(act[x0 + o], act[x0 + o + 1u], act[x0 + o + 2u], act[x0 + o + 3u]));
            if (v1) {
                b1 = b1 + dot(q, vec4<f32>(act[x1 + o], act[x1 + o + 1u], act[x1 + o + 2u], act[x1 + o + 3u]));
            }
            if (v2) {
                b2 = b2 + dot(q, vec4<f32>(act[x2 + o], act[x2 + o + 1u], act[x2 + o + 2u], act[x2 + o + 3u]));
            }
            if (v3) {
                b3 = b3 + dot(q, vec4<f32>(act[x3 + o], act[x3 + o + 1u], act[x3 + o + 2u], act[x3 + o + 3u]));
            }
        }
        s0 = s0 + b0 * d;
        if (v1) {
            s1 = s1 + b1 * d;
        }
        if (v2) {
            s2 = s2 + b2 * d;
        }
        if (v3) {
            s3 = s3 + b3 * d;
        }
        b = b + 128u;
    }
    red[lid] = s0;
    red[128u + lid] = s1;
    red[256u + lid] = s2;
    red[384u + lid] = s3;
    workgroupBarrier();
    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red[lid] = red[lid] + red[lid + stride];
            red[128u + lid] = red[128u + lid] + red[128u + lid + stride];
            red[256u + lid] = red[256u + lid] + red[256u + lid + stride];
            red[384u + lid] = red[384u + lid] + red[384u + lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let out_stride = p.rows;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            var valid = true;
            if (j == 1u && !v1) {
                valid = false;
            }
            if (j == 2u && !v2) {
                valid = false;
            }
            if (j == 3u && !v3) {
                valid = false;
            }
            if (valid) {
                var v = red[j * 128u];
                if (p.res_off != 0xffffffffu) {
                    v = v + act[p.res_off + (t0 + j) * out_stride + idx];
                }
                act[p.out_off + (t0 + j) * out_stride + idx] = v;
            }
        }
    }
}
