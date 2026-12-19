struct Params {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read> weight: array<u32>;

var<workgroup> red: array<f32, 256>;

// Q8_0 layout per 32-value block: 8 words of packed i8 quants (little-endian,
// q = i8 in [-127, 127]) followed by 1 word holding bitcast<f32>(scale * 127).
// Decoded value = (q / 127.0) * stored_scale = unpack4x8snorm(word) * stored_scale.
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    let row = wg.x + wg.y * 65535u;
    if (row >= p.rows) {
        return;
    }
    let chunks = p.cols >> 2u;
    let blocks_per_row = p.cols >> 5u;
    let base_w = row * blocks_per_row * 9u;
    var sum: f32 = 0.0;
    var i: u32 = lid;
    loop {
        if (i >= chunks) {
            break;
        }
        let block = i >> 3u;
        let word_idx = base_w + block * 9u + (i & 7u);
        let q = unpack4x8snorm(weight[word_idx]);
        let scale = bitcast<f32>(weight[base_w + block * 9u + 8u]);
        let a_off = p.in_off + i * 4u;
        let x = vec4<f32>(
            act[a_off],
            act[a_off + 1u],
            act[a_off + 2u],
            act[a_off + 3u],
        );
        sum = sum + dot(q, x) * scale;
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
        var v = red[0];
        if (p.bias_off != 0xffffffffu) {
            v = v + aux[p.bias_off + row];
        }
        act[p.out_off + row] = v;
    }
}
