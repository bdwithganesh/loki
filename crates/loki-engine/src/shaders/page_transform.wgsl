// Synthetic page-consumer kernel for the GPU page cache: gathers logical pages through a
// page table (logical page -> physical pool slot), applies a tunable integer mixing transform
// to every 32-bit word, and writes the result. It stands in for a real attention / expert
// kernel that would read paged KV or weight blocks through the same page table.

struct Params {
    page_base: u32,
    num_pages: u32,
    words_per_page: u32,
    rounds: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pages: array<u32>;
@group(0) @binding(2) var<storage, read> page_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

const WORKGROUP_SIZE: u32 = 256u;

@compute @workgroup_size(256)
fn transform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let words = params.num_pages * params.words_per_page;
    let idx = gid.x;
    if (idx >= words) {
        return;
    }
    let local_page = idx / params.words_per_page;
    let word = idx % params.words_per_page;
    let logical = params.page_base + local_page;
    let slot = page_table[logical];
    var v = pages[slot * params.words_per_page + word];
    for (var r = 0u; r < params.rounds; r = r + 1u) {
        v = v * 1664525u + 1013904223u;
        v = (v << 13u) | (v >> 19u);
    }
    out[logical * params.words_per_page + word] = v;
}
