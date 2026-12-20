struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    gate_off: u32,
    up_off: u32,
    pair_start: u32,
    pair_len: u32,
    token_ids_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read_write> moe_act: array<f32>;

var<workgroup> red_g: array<f32, 256>;
var<workgroup> red_u: array<f32, 256>;

// Q8_0 pool layout per 32-value block: 8 words packed i8 quants (little-endian
// q in [-127, 127]) + 1 word bitcast<f32>(scale * 127).
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    if (row >= p.rows || wgid.z >= p.pair_len) {
        return;
    }
    let pair = p.pair_start + wgid.z;
    let tok = route[p.token_ids_off + pair];
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    let gate_base = p.gate_off + row * blocks_per_row * 9u;
    let up_base = p.up_off + row * blocks_per_row * 9u;
    let in_base = p.in_off + tok * p.cols;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let lane = i & 7u;
        let g_word = gate_base + block * 9u + lane;
        let u_word = up_base + block * 9u + lane;
        let qg = unpack4x8snorm(pool[g_word]);
        let qu = unpack4x8snorm(pool[u_word]);
        let sg = bitcast<f32>(pool[gate_base + block * 9u + 8u]);
        let su = bitcast<f32>(pool[up_base + block * 9u + 8u]);
        let x = vec4<f32>(
            act[in_base + i * 4u],
            act[in_base + i * 4u + 1u],
            act[in_base + i * 4u + 2u],
            act[in_base + i * 4u + 3u],
        );
        sum_g = sum_g + dot(qg, x) * sg;
        sum_u = sum_u + dot(qu, x) * su;
        i = i + 256u;
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red_g[lid] = red_g[lid] + red_g[lid + stride];
            red_u[lid] = red_u[lid] + red_u[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let g = red_g[0];
        let u = red_u[0];
        moe_act[p.out_off + pair * p.rows + row] = (g / (1.0 + exp(-g))) * u;
    }
}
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
    let row = wgid.x + wgid.y * 65535u;
    if (row >= dp.rows) {
        return;
    }
    let pair = wgid.z;
    let topk = max(dp.topk, 1u);
    let tok = pair / topk;
    let expert = route[dp.experts_off + pair];
    let chunks = dp.cols >> 2u;
    let blocks_per_row = dp.cols >> 5u;
    let gate_base =
        dp.layer_base_word + expert * dp.slot_words + dp.mat_off_words + row * dp.row_words;
    let up_base = gate_base + dp.rows * dp.row_words;
    let in_base = dp.in_off + tok * dp.cols;
    var sum_g: f32 = 0.0;
    var sum_u: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let lane = i & 7u;
        let g_word = gate_base + block * 9u + lane;
        let u_word = up_base + block * 9u + lane;
        let qg = unpack4x8snorm(pool[g_word]);
        let qu = unpack4x8snorm(pool[u_word]);
        let sg = bitcast<f32>(pool[gate_base + block * 9u + 8u]);
        let su = bitcast<f32>(pool[up_base + block * 9u + 8u]);
        let x = vec4<f32>(
            act[in_base + i * 4u],
            act[in_base + i * 4u + 1u],
            act[in_base + i * 4u + 2u],
            act[in_base + i * 4u + 3u],
        );
        sum_g = sum_g + dot(qg, x) * sg;
        sum_u = sum_u + dot(qu, x) * su;
        i = i + 256u;
    }
    red_g[lid] = sum_g;
    red_u[lid] = sum_u;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            red_g[lid] = red_g[lid] + red_g[lid + stride];
            red_u[lid] = red_u[lid] + red_u[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u) {
        let g = red_g[0];
        let u = red_u[0];
        moe_act[dp.out_off + pair * dp.rows + row] = (g / (1.0 + exp(-g))) * u;
    }
}

// Phase 2C-2 multi-row batch kernels: one workgroup computes output row
// `row` for a tile of up to `ROW_TILE` consecutive pairs of the same expert
// group (`wgid.z` selects the tile), unpacking each Q8_0 weight block once per
// chunk and reusing it across the tile's rows. Per-pair accumulation and
// tree-reduction order match `main` (verified bit-exact on the tested
// adapter; see caveat below).
// Cross-platform caveat: rows-on vs rows-off outputs are verified bit-exact
// on the tested RTX 4080 Vulkan adapter (the shipped rows-on/rows-off tests
// are the per-platform oracle); WGSL backends/drivers may contract or
// reassociate differently per code shape, so other adapters or driver
// updates can differ by a few ULP.

const ROW_TILE: u32 = 4u;

@compute @workgroup_size(256)
fn gate_up_rows(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    let tile_base = wgid.z * ROW_TILE;
    if (row >= p.rows || tile_base >= p.pair_len) {
        return;
    }
    let nrows = min(ROW_TILE, p.pair_len - tile_base);
    var in_base: array<u32, ROW_TILE>;
    for (var r: u32 = 0u; r < nrows; r = r + 1u) {
        let pair = p.pair_start + tile_base + r;
        let tok = route[p.token_ids_off + pair];
        in_base[r] = p.in_off + tok * p.cols;
    }
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    let gate_base = p.gate_off + row * blocks_per_row * 9u;
    let up_base = p.up_off + row * blocks_per_row * 9u;
    var sum_g: array<f32, ROW_TILE>;
    var sum_u: array<f32, ROW_TILE>;
    for (var r: u32 = 0u; r < ROW_TILE; r = r + 1u) {
        sum_g[r] = 0.0;
        sum_u[r] = 0.0;
    }
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let lane = i & 7u;
        let g_word = gate_base + block * 9u + lane;
        let u_word = up_base + block * 9u + lane;
        let qg = unpack4x8snorm(pool[g_word]);
        let qu = unpack4x8snorm(pool[u_word]);
        let sg = bitcast<f32>(pool[gate_base + block * 9u + 8u]);
        let su = bitcast<f32>(pool[up_base + block * 9u + 8u]);
        for (var r: u32 = 0u; r < nrows; r = r + 1u) {
            let x = vec4<f32>(
                act[in_base[r] + i * 4u],
                act[in_base[r] + i * 4u + 1u],
                act[in_base[r] + i * 4u + 2u],
                act[in_base[r] + i * 4u + 3u],
            );
            sum_g[r] = sum_g[r] + dot(qg, x) * sg;
            sum_u[r] = sum_u[r] + dot(qu, x) * su;
        }
        i = i + 256u;
    }
    for (var r: u32 = 0u; r < nrows; r = r + 1u) {
        red_g[lid] = sum_g[r];
        red_u[lid] = sum_u[r];
        workgroupBarrier();
        var stride: u32 = 128u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lid < stride) {
                red_g[lid] = red_g[lid] + red_g[lid + stride];
                red_u[lid] = red_u[lid] + red_u[lid + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (lid == 0u) {
            let g = red_g[0];
            let u = red_u[0];
            let pair = p.pair_start + tile_base + r;
            moe_act[p.out_off + pair * p.rows + row] = (g / (1.0 + exp(-g))) * u;
        }
        workgroupBarrier();
    }
}
