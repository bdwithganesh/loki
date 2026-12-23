// Kernel `dense` of `gemm_dense.wgsl` for single precision matrices of any shape:
// one product after the other, for matrices too small to matter.

// Grid: (tokens / 16, rows / 64, heads).
@compute @workgroup_size(64)
fn dense(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = wg.y * 64u + lane;
    if (row >= P.rows) {
        return;
    }
    let weights = P.weights + wg.z * P.head_words + row * P.cols;
    for (var t: u32 = wg.x * 16u; t < min(P.tokens, wg.x * 16u + 16u); t = t + 1u) {
        let x = P.x + t * P.x_step + wg.z * P.cols;
        var sum = 0.0;
        for (var i: u32 = 0u; i < P.cols; i = i + 1u) {
            sum += bitcast<f32>(B0[weights + i]) * X[x + i];
        }
        Y[P.y + t * P.y_step + wg.z * P.rows + row] = sum;
    }
}
