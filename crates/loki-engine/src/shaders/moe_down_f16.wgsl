struct Params {
    rows: u32,
    cols: u32,
    down_off: u32,
    pair_start: u32,
    pair_len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
    _p6: u32,
    _p7: u32,
    _p8: u32,
    _p9: u32,
    _p10: u32,
};

@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read_write> moe_act: array<f32>;
@group(0) @binding(5) var<storage, read_write> moe_tmp: array<f32>;

var<workgroup> red: array<f32, 256>;

// Down projection for expert pair `pair_start + wgid.z`: dot row `row` of the
// slot's down matrix with `moe_act[pair * cols ..]`, storing
// `moe_tmp[pair * rows + row]`.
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
    let pairs = p.cols >> 1u;
    let base_w = p.down_off + row * pairs;
    let in_base = pair * p.cols;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let q = unpack2x16float(pool[base_w + i]);
        sum = sum + moe_act[in_base + 2u * i] * q.x + moe_act[in_base + 2u * i + 1u] * q.y;
        i = i + 256u;
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 128u;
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
        moe_tmp[pair * p.rows + row] = red[0];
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

@group(0) @binding(1) var<storage, read> route: array<u32>;

@compute @workgroup_size(256)
fn down_dev(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wgid.x + wgid.y * 65535u;
    if (row >= dp.rows) {
        return;
    }
    let pair = wgid.z;
    let expert = route[dp.experts_off + pair];
    let base_w =
        dp.layer_base_word + expert * dp.slot_words + dp.mat_off_words + row * dp.row_words;
    let pairs = dp.cols >> 1u;
    let in_base = pair * dp.cols;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let q = unpack2x16float(pool[base_w + i]);
        sum = sum + moe_act[in_base + 2u * i] * q.x + moe_act[in_base + 2u * i + 1u] * q.y;
        i = i + 256u;
    }
    red[lid] = sum;
    workgroupBarrier();
    var stride: u32 = 128u;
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
        moe_tmp[dp.out_off + pair * dp.rows + row] = red[0];
    }
}

// Phase 2C-2 multi-row batch kernels: one workgroup computes output row
// `row` for a tile of up to `ROW_TILE` consecutive pairs of the same expert
// group (`wgid.z` selects the tile), loading each packed weight once per
// column pair and reusing it across the tile's rows. Per-pair accumulation and
// tree-reduction order match `main` (verified bit-exact on the tested
// adapter; see caveat below).
// Cross-platform caveat: rows-on vs rows-off outputs are verified bit-exact
// on the tested RTX 4080 Vulkan adapter (the shipped rows-on/rows-off tests
// are the per-platform oracle); WGSL backends/drivers may contract or
// reassociate differently per code shape, so other adapters or driver
// updates can differ by a few ULP.

const ROW_TILE: u32 = 4u;

@compute @workgroup_size(256)
fn down_rows(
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
        in_base[r] = (p.pair_start + tile_base + r) * p.cols;
    }
    let pairs = p.cols >> 1u;
    let base_w = p.down_off + row * pairs;
    var sum: array<f32, ROW_TILE>;
    for (var r: u32 = 0u; r < ROW_TILE; r = r + 1u) {
        sum[r] = 0.0;
    }
    var i: u32 = lid;
    loop {
        if (i >= pairs) {
            break;
        }
        let q = unpack2x16float(pool[base_w + i]);
        for (var r: u32 = 0u; r < nrows; r = r + 1u) {
            sum[r] = sum[r] + moe_act[in_base[r] + 2u * i] * q.x
                + moe_act[in_base[r] + 2u * i + 1u] * q.y;
        }
        i = i + 256u;
    }
    for (var r: u32 = 0u; r < nrows; r = r + 1u) {
        red[lid] = sum[r];
        workgroupBarrier();
        var stride: u32 = 128u;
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
            let pair = p.pair_start + tile_base + r;
            moe_tmp[pair * p.rows + row] = red[0];
        }
        workgroupBarrier();
    }
}
