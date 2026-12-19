struct Params {
    n: u32,
    src_off: u32,
    dst_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(4) var<storage, read> src: array<f32>;

// Copy the final RMSNorm row of the last token in the batch into the
// decode activation buffer for the single-token vocabulary head.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n || state.tokens == 0u) {
        return;
    }
    let last = state.tokens - 1u;
    dst[p.dst_off + i] = src[p.src_off + last * p.n + i];
}
