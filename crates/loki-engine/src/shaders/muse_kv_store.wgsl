// Muse-Glimmer KV store: copies K and V rows from the activation scratch into
// the layer's KV buffer of half floats at a host-computed row slot (table or
// ring row). `kv_dim`, `k_dst` and `v_dst` are even.

struct KvStoreParams {
    kv_dim: u32,
    k_src: u32,
    v_src: u32,
    k_dst: u32,
    v_dst: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: KvStoreParams;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv: array<u32>;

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
