// Fused RoPE + f16 KV-cache store (decode path).
//
// One workgroup per head: wg.x < n_head rotates a Q head in place;
// wg.x >= n_head rotates a K head, then (after a workgroup/storage barrier)
// packs that head's K and V rows into the f16 KV cache at state.pos.
// Per-pair RoPE arithmetic and KV packing match `rope.wgsl` + `kv_store.wgsl`
// exactly, so outputs are bit-identical.

struct Params {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    value_len: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_pairs: u32,
    v_pairs: u32,
    _p0: u32,
    _p1: u32,
};

struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<storage, read> aux: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: ForwardState;
@group(0) @binding(5) var<storage, read_write> kv: array<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let lid = lid3.x;
    if (wg.x >= p.n_head + p.n_head_kv) {
        return;
    }
    let is_kv = wg.x >= p.n_head;
    let h = select(wg.x, wg.x - p.n_head, is_kv);
    let pos = state.pos;
    let half = p.rope_dim >> 1u;
    let base = select(p.q_off + h * p.head_dim, p.k_off + h * p.head_dim, is_kv);
    var pair: u32 = lid;
    loop {
        if (pair >= half) {
            break;
        }
        let theta = f32(pos) * aux[p.freq_off + pair];
        let c = cos(theta) * p.attn_factor;
        let s = sin(theta) * p.attn_factor;
        let x0 = act[base + pair];
        let x1 = act[base + pair + half];
        act[base + pair] = x0 * c - x1 * s;
        act[base + pair + half] = x0 * s + x1 * c;
        pair = pair + 256u;
    }
    if (is_kv) {
        workgroupBarrier();
        storageBarrier();
        let k_head_pairs = p.head_dim >> 1u;
        let k_src = p.k_off + h * p.head_dim;
        let k_row = p.k_base + pos * p.k_pairs + h * k_head_pairs;
        var j: u32 = lid;
        loop {
            if (j >= k_head_pairs) {
                break;
            }
            let a = act[k_src + 2u * j];
            let b = act[k_src + 2u * j + 1u];
            kv[k_row + j] = pack2x16float(vec2<f32>(a, b));
            j = j + 256u;
        }
        let v_head_pairs = p.value_len >> 1u;
        let v_src = p.v_in + h * p.value_len;
        let v_row = p.v_base + pos * p.v_pairs + h * v_head_pairs;
        var jv: u32 = lid;
        loop {
            if (jv >= v_head_pairs) {
                break;
            }
            let a = act[v_src + 2u * jv];
            let b = act[v_src + 2u * jv + 1u];
            kv[v_row + jv] = pack2x16float(vec2<f32>(a, b));
            jv = jv + 256u;
        }
    }
}
