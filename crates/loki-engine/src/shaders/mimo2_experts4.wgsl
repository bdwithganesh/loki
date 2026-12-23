// Raw K-quant expert projections for mimo2, four rows per workgroup.
//
// The Rust side prepends `quant_segments.wgsl` and replaces KIND with the weight
// type. The super-block size makes all row and column counts multiples of 256,
// so every activation can be read and written as vec4.
//
// Grid = (rows / 4, 1, pairs), one pair per (token, expert).

struct ExpertParams {
    rows: u32,
    cols: u32,
    // First activation of token 0 (gate/up only).
    in_off: u32,
    // Word offset in `route` of the slot of each pair.
    slots_off: u32,
    // 0, or 1 + word offset in `route` of the output index of each pair, which
    // is otherwise the pair number.
    outputs_off: u32,
    slot_words: u32,
    mat_off_words: u32,
    row_words: u32,
    // Pairs per token.
    topk: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<uniform> p: ExpertParams;
@group(0) @binding(3) var<storage, read> B0: array<u32>;
@group(0) @binding(4) var<storage, read_write> moe_act: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> moe_tmp: array<vec4<f32>>;

var<workgroup> red_a: array<vec4<f32>, 32>;
var<workgroup> red_b: array<vec4<f32>, 32>;

fn sum_segment() {
    xsum_lo = dot(xs[0] + xs[1] + xs[2] + xs[3], vec4<f32>(1.0));
    xsum_hi = dot(xs[4] + xs[5] + xs[6] + xs[7], vec4<f32>(1.0));
}

fn output_index(pair: u32) -> u32 {
    if (p.outputs_off == 0u) {
        return pair;
    }
    return route[p.outputs_off - 1u + pair];
}

fn row_offsets(group: u32, pair: u32) -> vec4<u32> {
    let base = route[p.slots_off + pair] * p.slot_words + p.mat_off_words;
    return vec4<u32>(base)
        + (vec4<u32>(group * 4u) + vec4<u32>(0u, 1u, 2u, 3u)) * p.row_words;
}

// Gate and up projections (up follows gate in the slot) with SiLU(gate) * up.
@compute @workgroup_size(32)
fn gate_up(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let segs = p.cols >> 5u;
    let xb = (p.in_off + (wg.z / p.topk) * p.cols) >> 2u;
    let gb = row_offsets(wg.x, wg.z);
    let ub = gb + vec4<u32>(p.rows * p.row_words);
    var g = vec4<f32>(0.0);
    var u = vec4<f32>(0.0);
    for (var s: u32 = lane; s < segs; s = s + 32u) {
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            xs[k] = act[xb + s * 8u + k];
        }
        sum_segment();
        g = g + vec4<f32>(
            dot32_KIND(gb.x, s), dot32_KIND(gb.y, s),
            dot32_KIND(gb.z, s), dot32_KIND(gb.w, s));
        u = u + vec4<f32>(
            dot32_KIND(ub.x, s), dot32_KIND(ub.y, s),
            dot32_KIND(ub.z, s), dot32_KIND(ub.w, s));
    }
    red_a[lane] = g;
    red_b[lane] = u;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
            red_b[lane] = red_b[lane] + red_b[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let gate = red_a[0];
        moe_act[output_index(wg.z) * (p.rows >> 2u) + wg.x] =
            gate / (vec4<f32>(1.0) + exp(-gate)) * red_b[0];
    }
}

@compute @workgroup_size(32)
fn down(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let segs = p.cols >> 5u;
    let at = output_index(wg.z);
    let xb = at * (p.cols >> 2u);
    let rb = row_offsets(wg.x, wg.z);
    var sum = vec4<f32>(0.0);
    for (var s: u32 = lane; s < segs; s = s + 32u) {
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            xs[k] = moe_act[xb + s * 8u + k];
        }
        sum_segment();
        sum = sum + vec4<f32>(
            dot32_KIND(rb.x, s), dot32_KIND(rb.y, s),
            dot32_KIND(rb.z, s), dot32_KIND(rb.w, s));
    }
    red_a[lane] = sum;
    workgroupBarrier();
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            red_a[lane] = red_a[lane] + red_a[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        moe_tmp[at * (p.rows >> 2u) + wg.x] = red_a[0];
    }
}
