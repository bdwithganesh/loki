// Muse-Glimmer KV store: copies K and V rows from the activation scratch into
// the layer's KV buffer at a host-computed row slot (table or ring row).
// `main` stores half floats (kv_dim even); `main_i8` packs signed bytes with one
// f32 absmax scale per (position, kv head) for K and V.

struct KvStoreParams {
    kv_dim: u32,
    k_src: u32,
    v_src: u32,
    // In half-float elements for `main`, in u32 words of the K/V region for `main_i8`.
    k_dst: u32,
    v_dst: u32,
    kv_heads: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: KvStoreParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv: array<u32>;

var<workgroup> red_k: array<f32, 128>;
var<workgroup> red_v: array<f32, 128>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x * 2u;
    if (i >= p.kv_dim) {
        return;
    }
    let k = vec2<f32>(act[p.k_src + i], act[p.k_src + i + 1u]);
    let v = vec2<f32>(act[p.v_src + i], act[p.v_src + i + 1u]);
    kv[(p.k_dst + i) >> 1u] = pack2x16float(k);
    kv[(p.v_dst + i) >> 1u] = pack2x16float(v);
}

// One workgroup per kv head; a row holds K (kv_dim/4 words), V (kv_dim/4 words),
// then kv_heads K scales and kv_heads V scales. `k_dst` is the row's first word
// and `v_dst = k_dst + kv_dim / 4`.
@compute @workgroup_size(128)
fn main_i8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let head = wg.x;
    if (head >= p.kv_heads) {
        return;
    }
    let head_dim = p.kv_dim / p.kv_heads;
    let hd4 = head_dim >> 2u;
    let k_src = p.k_src + head * head_dim;
    let v_src = p.v_src + head * head_dim;
    var kmax: f32 = 0.0;
    var vmax: f32 = 0.0;
    for (var d: u32 = lid; d < head_dim; d = d + 128u) {
        kmax = max(kmax, abs(act[k_src + d]));
        vmax = max(vmax, abs(act[v_src + d]));
    }
    red_k[lid] = kmax;
    red_v[lid] = vmax;
    workgroupBarrier();
    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            red_k[lid] = max(red_k[lid], red_k[lid + stride]);
            red_v[lid] = max(red_v[lid], red_v[lid + stride]);
        }
        workgroupBarrier();
    }
    let kamax = red_k[0];
    let vamax = red_v[0];
    var kscale: f32 = 0.0;
    var kinv: f32 = 0.0;
    if (kamax > 1.0e-30 && kamax < 3.0e38) {
        kscale = kamax;
        kinv = 1.0 / kamax;
    }
    var vscale: f32 = 0.0;
    var vinv: f32 = 0.0;
    if (vamax > 1.0e-30 && vamax < 3.0e38) {
        vscale = vamax;
        vinv = 1.0 / vamax;
    }
    if (lid == 0u) {
        // Scales follow K + V in the same row; k_dst is already a word offset.
        let scale_at = p.k_dst + 2u * (p.kv_dim >> 2u);
        kv[scale_at + head] = bitcast<u32>(kscale);
        kv[scale_at + p.kv_heads + head] = bitcast<u32>(vscale);
    }
    for (var w: u32 = lid; w < hd4; w = w + 128u) {
        let d = w * 4u;
        let k4 = vec4<f32>(
            act[k_src + d], act[k_src + d + 1u], act[k_src + d + 2u], act[k_src + d + 3u],
        ) * kinv;
        let v4 = vec4<f32>(
            act[v_src + d], act[v_src + d + 1u], act[v_src + d + 2u], act[v_src + d + 3u],
        ) * vinv;
        kv[p.k_dst + head * hd4 + w] = pack4x8snorm(k4);
        kv[p.v_dst + head * hd4 + w] = pack4x8snorm(v4);
    }
}
