// Paged f16 KV store (batched prefill/verify path), one token per wg.y.
//
// Same packing arithmetic as `kv_store_batch.wgsl`; positions map through the
// page table. Page layout: [K rows: P * k_words_tok][V rows: P * v_words_tok].

struct Params {
    k_in: u32,
    v_in: u32,
    k_words_tok: u32,
    v_words_tok: u32,
    n_head_kv: u32,
    key_dim: u32,
    value_dim: u32,
    table_base: u32,
    page_words: u32,
    page_shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
};

struct BatchState {
    start_pos: u32,
    tokens: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> state: BatchState;
@group(0) @binding(5) var<storage, read_write> pool: array<u32>;
@group(0) @binding(6) var<storage, read> page_table: array<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let tok = wg.y;
    if (tok >= state.tokens) {
        return;
    }
    let i = wg.x * 256u + lid3.x;
    let pos = state.start_pos + tok;
    let p_size = 1u << p.page_shift;
    let mask = p_size - 1u;
    let page_v_off = p_size * p.k_words_tok;
    let slot = page_table[p.table_base + (pos >> p.page_shift)];
    let off = pos & mask;
    let page_base = slot * p.page_words;
    if (i < p.k_words_tok) {
        let koff = p.k_in + tok * (2u * p.k_words_tok) + 2u * i;
        let a = act[koff];
        let b = act[koff + 1u];
        pool[page_base + off * p.k_words_tok + i] = pack2x16float(vec2<f32>(a, b));
    }
    if (i < p.v_words_tok) {
        let voff = p.v_in + tok * (2u * p.v_words_tok) + 2u * i;
        let a = act[voff];
        let b = act[voff + 1u];
        pool[page_base + page_v_off + off * p.v_words_tok + i] =
            pack2x16float(vec2<f32>(a, b));
    }
}
