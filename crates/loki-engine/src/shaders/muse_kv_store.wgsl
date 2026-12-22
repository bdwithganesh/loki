// Muse-Glimmer KV store: copies K and V rows from the activation scratch into
// the layer's f32 KV buffer at a host-computed row slot (table or ring row).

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
@group(0) @binding(4) var<storage, read_write> kv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.kv_dim) {
        return;
    }
    kv[p.k_dst + i] = act[p.k_src + i];
    kv[p.v_dst + i] = act[p.v_src + i];
}
