struct Params {
    n_embd: u32,
    out_off: u32,
    topk: u32,
    tokens: u32,
    map_off: u32,
    w_off: u32,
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
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(5) var<storage, read_write> moe_tmp: array<f32>;

// One workgroup per token: weighted sum of the token's top-k expert outputs in
// ranked order (matching the CPU accumulation order):
//   out[t] = sum_{k=0..topk} w[t,k] * moe_tmp[pair_of[t,k]]
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wgid.x;
    if (tok >= p.tokens) {
        return;
    }
    let lid = lid3.x;
    var i: u32 = lid;
    loop {
        if (i >= p.n_embd) {
            break;
        }
        var acc: f32 = 0.0;
        var k: u32 = 0u;
        loop {
            if (k >= p.topk) {
                break;
            }
            let idx = tok * p.topk + k;
            let pair = route[p.map_off + idx];
            let w = bitcast<f32>(route[p.w_off + idx]);
            acc = acc + w * moe_tmp[pair * p.n_embd + i];
            k = k + 1u;
        }
        act[p.out_off + tok * p.n_embd + i] = acc;
        i = i + 256u;
    }
}
