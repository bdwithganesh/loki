// Kernel `dense` of `gemm_dense.wgsl` for single precision matrices with few rows.
// The lanes share the columns, so that such a matrix fills the GPU as well.

var<workgroup> parts: array<vec4<f32>, 64>;

// Grid: (rows / 4, tokens, heads).
@compute @workgroup_size(64)
fn dense(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let quads = P.cols / 4u;
    let row = wg.x * 4u;
    let x = (P.x + wg.y * P.x_step) / 4u + wg.z * quads;
    let weights = P.weights + wg.z * P.head_words + row * P.cols;
    var part = vec4<f32>(0.0);
    for (var i: u32 = lane; i < quads; i = i + 64u) {
        let v = X[x + i];
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            let at = weights + r * P.cols + i * 4u;
            let w = vec4<u32>(B0[at], B0[at + 1u], B0[at + 2u], B0[at + 3u]);
            part[r] += dot(bitcast<vec4<f32>>(w), v);
        }
    }
    parts[lane] = part;
    workgroupBarrier();
    if (lane < 8u) {
        for (var i: u32 = 8u; i < 64u; i = i + 8u) {
            part += parts[lane + i];
        }
        parts[lane] = part;
    }
    workgroupBarrier();
    if (lane == 0u) {
        for (var i: u32 = 1u; i < 8u; i = i + 1u) {
            part += parts[i];
        }
        Y[(P.y + wg.y * P.y_step + wg.z * P.rows + row) / 4u] = part;
    }
}
