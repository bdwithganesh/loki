# Paged / Streamed KV Cache with Disk Tier — Design Blueprint (Phase 1)

Status: design blueprint for implementation on top of master `831398b` (continuous batching,
GPU LRU + staged page cache + `loki-io` block-file fetchers, INT8 KV, slot persistence,
logprobs, grammar, speculative decoding all merged). Read-only design; no code yet.

## 0. Ground truth the design relies on

**0.1 GPU KV layouts (`crates/loki-engine/src/gpu.rs`)**
- Word layout built in `GpuShared::new`; bases: `k_data_base(idx)=idx*k_layer_words`,
  `v_data_base(idx)=num_layers*k_layer_words+idx*v_layer_words`, `k_scale_base`/`v_scale_base`
  after all K/V layers.
- **f16**: K `[layer][pos][kv_head][key_dim/2 words]` (packed f16 pairs), then all V layers
  `[layer][pos][kv_head][value_len/2 words]`. Per-token words: `kv_dim/2`, `v_dim/2`.
- **int8**: K `[layer][pos][kv_head][key_dim/4 words]` (4×i8/word), V likewise, then K scales
  `[layer][kv_head][pos]` (f32 bitcast, head stride `capacity`) and V scales. Per-token words:
  `kv_dim/4`, `v_dim/4`.
- Decode kernels: `rope_kv_store[_i8].wgsl` (one wg per head, writes at `state.pos`),
  `attn_fused[_i8].wgsl` (one wg per head; score loop `t = lid, lid+256, … < n` storing
  `act[sbase+t]`; fixed tree max/sum over 256 lanes; V loop `tt = 0..n` sequential per thread —
  this order is what makes bit-exactness achievable), `qkv_fused*`, `md_*` fused variants.
- Batch prefill / verify kernels: `rope_batch.wgsl`, `kv_store_batch[_i8].wgsl`
  (`pos = state.start_pos + tok`), `attn_batch[_i8].wgsl` (`n = state.start_pos + p.token + 1`),
  driven by `BatchRunner` ops. Batch KV ops share `BatchBgKey::Dummy` bind group + dynamic-offset
  64-byte params arena.
- Bind-group layout `bgl` has 8 entries: 0 act (rw), 1 aux, 2 params uniform, 3 state uniform,
  4/6/7 read-only storage (`weight`, `weight2`, `weight3`; binding 6 currently ignored by KV
  shaders → reusable for the page table with no bind-group-layout change), 5 kv (rw storage).

**0.2 Shared multi-slot pool (continuous batching)**
- `GpuShared.kv_words` (per-slot words) and `slot_count`; `GpuRunner { _kv_own: Option<Buffer>,
  slot: usize, kv_slot_off: u32 }`.
- `try_enable_md` enables multi-slot batching only for full-GPU, `slot_count > 1`, pool fitting
  device limits. `MdResources.kv` = `[slot][kv_words]`; `md_rope_kv*.wgsl`/`md_attn*.wgsl` take
  per-row position and slot word offset; solo path bakes `k_data_base(idx)+kv_slot_off` into
  params; batch shaders use `state.kv_off`.
- `snapshot_kv_prefix`/`restore_kv_prefix` operate on the active KV buffer (`_kv_own` or
  `md.kv`) plus `kv_slot_off`; pool buffers carry `COPY_SRC | COPY_DST`.

**0.3 Page-cache primitives (`gpu_lru.rs`, `page_cache.rs`, `gpu_headless.rs`)**
- `StagingRing`: mapped `MAP_WRITE|COPY_SRC` buffers; `acquire` waits via
  `Maintain::WaitForSubmissionIndex` on ring wrap, `write_slot` (copies + unmaps),
  `mark_submitted(indices, SubmissionIndex)`, `wait_all`.
- `GpuPagePool`: `pages` storage buffer, `upload_page(s)_batch` submit `copy_buffer_to_buffer`
  chunks per ring depth, single-page synchronous `download_page` (46–74 µs).
- `BlockFileFetcher` / `BlockWaveFetcher`: `AlignedFile`-backed page readers; pages are
  contiguous `K` 4 KiB blocks at `key*K`; wave reads use `IoLink`/`IoBatch`
  `submit_batch`/`finish_batch` with per-request `IoStatus` checks.
- `GpuLru`: capacity ≤ 4096 slots, ~74 µs sync round trip; `CpuLruRef` host oracle;
  `gpu_headless::open()` for adapter-less test skipping, `LOKI_GPU_ADAPTER` honored.

**0.4 `loki-io` API facts**
- `BLOCK_SIZE = 4096`; `AlignedFile::create/open/open_or_create` (file length exact block
  multiple, preallocated with `set_len`, unbuffered on Windows); methods take `&self`
  (per-caller handle pool for overlap).
- `IoBatch` = fixed-capacity request slots (`block: u64`, `AlignedBuffer`, one block/request);
  `IoLink::new(backend: Arc<dyn BlockBackend>, first_block, queue_depth)` spawns workers;
  `submit_batch` launches first wave and returns, `finish_batch` drains waves;
  `batch.results()[i].is_success()`; `Operation::{Read, Write}`.
- `MemoryBlocks` implements `BlockBackend` → host-logic tests run without a file.

**0.5 Engine plumbing**
- `EngineOptions`, `load_backends`, `load_gpu_backends`, `RunnerBackend`, `Engine::generate`
  prefill + decode + speculative loops, `SlotGuard`, `build_slot_snapshot`,
  `restore_snapshot_into`, `HybridRunner` (GPU suffix snapshot delegates to `gpu.rs`).
- `slot_cache.rs`: `LOKI-KV1` header 80 B; canonical payload per layer `[K rows][V rows]` +
  int8 `[K scales][V scales]` head-major.
- Per-slot KV at 8192 ctx: Qwen2.5-0.5B 96→51 MiB (f16→int8), SmolLM2-135M 180→95.6 MiB,
  Qwen3-0.6B 896→462 MiB. Per-position-per-layer bytes: 512 / 272 (Qwen2.5), 768 (SmolLM2),
  4096 (Qwen3 f16), 2112 (Qwen3 int8).

---

## 1. Recommended Phase-1 milestone

**"Paged KV with a disk tier"**: virtualized GPU KV addressed through a GPU page table,
backed by a host-authoritative page directory (LRU), a 4 KiB-aligned `loki-io` container file,
and `StagingRing` uploads; usable in two regimes:

1. **Resident-slot mode** (`pool_pages ≥ pages used by one submit`): all pages a token/chunk
   needs are made resident before encoding; the token is still **one submit**. Eviction happens
   across slots / idle cached prefixes; dirty pages are written back on eviction; evicted pages
   reload on demand.
2. **Layer-streamed mode** (`pages_per_layer ≤ pool_pages < slot's used pages`, validated
   `pool_pages ≥ pages_per_layer`): encode and submit one layer segment at a time; between
   segments ensure that layer's pages resident, evicting/reloading through pool and disk. Lets a
   **single request's context exceed the pool/VRAM** — bit-exactly, at disk-streaming speed.

Both regimes use the same page geometry, page table, manager, container, and 8 paged shaders.
The non-paged path is untouched. Paging is opt-in and disabled whenever `kv_page_dir` is unset,
so non-paged outputs/latency are unchanged by construction.

Works for full-GPU (md coordinator disabled in paged mode) and hybrid (GPU suffix layers paged;
CPU prefix unchanged). f16 and int8 KV both supported; int8 scale slices packed in the page.
Deferred (with design hooks): §10/§9 (CPU paging, tiled attention below one layer, md + paging,
async prefetch overlap, planner pool accounting).

---

## 2. Design decisions

### 2.1 Page geometry

**Choice: per `(slot, gpu_layer, position-block of P tokens)` pages, token-major within the
layer.** One page contains K rows, V rows, and (int8) scale slices for `P` consecutive positions
of **one** layer, laid out exactly like the existing per-position stride:

- **f16 page** (u32 words): `[K rows: P × k_words_tok][V rows: P × v_words_tok][pad]`,
  `k_words_tok = kv_dim/2`, `v_words_tok = v_dim/2`; row `off`, head `kvh` at
  `off*k_words_tok + kvh*(key_len/2) + dp`.
- **int8 page**: `[K rows][V rows][K scales: n_head_kv × P f32][V scales: n_head_kv × P f32][pad]`,
  K/V rows as today (`kv_head` words = `key_len/4`), scales head-major inside page (`kvh*P + off`).
- **P is a power of two** (`page_shift`, `mask = P-1`), so addressing is `t >> shift`, `t & mask`.
  P = largest power of two with `P × bytes_per_pos_per_layer ≤ target`, clamped to
  `≤ capacity.next_power_of_two()`; `page_bytes = ceil(useful_words*4 / 4096) * 4096` (always ≤
  target when target is a multiple of 4096), `page_words = page_bytes/4`. Explicit
  `--kv-page-kib` (min 4, default 64).

Why (a) and not layer-spanning: layer-spanning pages force all layers of KV resident for any
attention and make per-layer streaming impossible; (a) matches attention's layer-by-layer
processing, gives layer-locality to LRU, and lets minimum residency be one layer. Token-major
within the layer preserves inner arithmetic order for bit-exactness.

Concrete local-model geometry (default 64 KiB target):

| model | kv_type | bytes/pos/layer | P | page_bytes (blocks) | pages/layer @ctx8192 | slot pages @ctx8192 |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | f16 | 512 | 128 | 65536 (16) | 64 | 1536 (96 MiB) |
| Qwen2.5-0.5B | int8 | 272 | 128 | 36864 (9) | 64 | 1536 (54 MiB) |
| SmolLM2-135M | f16 | 768 | 64 | 49152 (12) | 128 | 3840 (180 MiB) |
| Qwen3-0.6B | f16 | 4096 | 16 | 65536 (16) | 512 | 14336 (896 MiB) |
| Qwen3-0.6B | int8 | 2112 | 16 | 36864 (9) | 512 | 14336 (504 MiB) |

With `--kv-page-kib 4`: Qwen2.5 f16 P=8, SmolLM2 f16 P=4, Qwen3 f16 P=1 → tiny streaming tests.

**Virtualized indexing.** Decode/prefill shaders gain
`@group(0) @binding(6) var<storage, read> page_table: array<u32>;` and read `pages` (binding 5)
at `slot = page_table[table_base + (t >> shift)]`,
`pages[slot*page_words + page_off + (t & mask)*row_words + head_off + …]`.
`table_base = (slot*gpu_layers + layer)*pages_per_layer` is static per layer step and baked
into that layer's params at creation. Table buffer = `logical_pages × u32`
(`logical_pages = slots*gpu_layers*pages_per_layer`), created zeroed; host writes only changed
entries via `queue.write_buffer`; entries for non-resident pages are never read by submitted
compute.

### 2.2 Residency/eviction: host directory + GPU indirection table; **not** `GpuLru`

Host-authoritative page directory (dense arrays + intrusive LRU over pool slots), GPU page
table is a plain `u32` indirection buffer updated by the host. `GpuLru` is not used in the KV
paging path because:
- The host must know logical→physical placement to schedule disk fetch/write-back, write the
  table, and track dirty state anyway; a GPU-resolved LRU would require a readback
  (`read_results`, ~74 µs/call floor) *per batch before* new page data can overwrite an evicted
  slot — serializing I/O behind a round trip.
- `GpuLru` capacity ≤ 4096 slots; realistic page counts exceed that quickly (Qwen3 ctx 8192,
  6 slots = 86k pages).
- Host LRU (O(1)/key, 45–1300× faster than a GPU round trip per benchmarks) is private to the
  mutex held around the residency transition.

We use a direct-indexed directory (`page_slot[logical]`, `slot_page[slot]`, `prev/next`
intrusive list), ~60 lines, unit-tested. `GpuLru`/`CpuLruRef` stay as tested primitives for a
future truly device-driven consumer (e.g., MoE expert slots where the key producer is a GPU
kernel and the consumer reads `results_buffer()` on device).

### 2.3 I/O + staging + synchronization

- **Host disk tier (`KvContainer`)**: `AlignedFile` data file (unique per engine:
  `<dir>/loki-kvpages-<fingerprint:016x>-<pid>-<n>.bin`, block count = `total_pages*blocks_per_page`,
  no header block so page key `p` sits at blocks `p*K..p*K+K`, compatible with
  `BlockFileFetcher::open(path, page_bytes)` for tests/tools) + tiny sibling `.meta` header file
  (magic/version/fingerprint/layout/pool info). Reads/writes use a dedicated `IoLink` (queue
  depth 64), a persistent `IoBatch` of ≤ 512 single-block requests (2 MiB), chunked pages,
  `submit_batch`/`finish_batch`, strict `IoStatus` checks. Page host buffers are
  `AlignedBuffer::try_new_blocks(K)`.
- **GPU staging (`PagedIo` transport)**: `StagingRing` (default 16 slots), pool buffer `pages`
  (`STORAGE|COPY_DST|COPY_SRC`, size `pool_pages*page_bytes`), batched readback buffer of 16
  pages. `upload`: copy host page → acquired staging slot (`write_slot` unmaps) → one encoder
  of `copy_buffer_to_buffer` copies → `queue.submit` → `mark_submitted`. `download`
  (write-back/snapshot): chunk of slots → copies into readback slices → submit → `map_async` +
  `poll(Wait)` → copy into `AlignedBuffer`s → unmap. GPU errors map to `EngineError::KvPaging`.
- **Per-token / per-chunk residency protocol (under one manager mutex held from residency
  decision to compute submit):**
  - `ensure_layer(slot, layer, last_pos)`: ensures logical pages
    `table_base..table_base + (last_pos/P)+1`. Order for failure atomicity: (1) touch all
    already-resident requested pages to MRU; (2) validate `disk_valid` for missing pages, read
    them from the container into host buffers (any `IoStatus` failure → error, no state
    mutated); (3) pop LRU victims (free slots have `slot_page == NONE`; requested pages are MRU
    so never victims if never > `pool_pages` requested); (4) for dirty victims: batched
    download, write to container, mark `disk_valid`, clear dirty — failure aborts before any
    slot is overwritten; (5) upload missing pages into victims; (6) `queue.write_buffer` table
    updates (contiguous runs); (7) update directory/LRU/stats (loads are clean). Stale table
    entries for evicted pages are harmless because every submitted compute is preceded by an
    `ensure_layer` for its layer.
  - `mark_dirty_range(slot, layer, start_pos, end_pos)`: marks resident pages covering the store
    positions dirty (the compute about to be submitted writes them).
  - **Resident mode** (`gpu_layers * pages_upto(last_pos) ≤ pool_pages`): ensure+mark every
    layer, then encode the whole token/chunk as today (one submit).
  - **Streamed mode** (else; requires `pool_pages ≥ pages_per_layer`, validated at load): for
    each layer `l`: ensure+mark layer `l`, encode that layer's steps into an encoder and submit;
    next layer. Correctness is maintained by queue order: upload copies and table
    `write_buffer`s for layer `l+1` are enqueued after layer `l`'s compute submit, so
    evict-overwrite and table updates never race a previously submitted kernel; dirty-victim
    downloads submit a readback copy after the producer compute and `poll(Wait)` observes it.
    If layer `l+1`'s ensure fails, `pos` is unchanged and retry overwrites the same rows
    deterministically (no cross-layer KV reads in attention).
- **Decode sync in resident mode**: no per-token GPU waits. When pages are already resident the
  host only does directory lookups (O(layers × pages/layer), a few µs) and submits once. Misses
  add host disk reads + copy submissions ordered before the token's compute submit; the only
  host stalls are staging-ring wraps (which wait on tiny copy submissions) and the disk read.
- **Why not stream within one layer's attention in Phase 1**: scores already live in a
  full-context VRAM buffer (`act_layout.scores` = `n_head × capacity` floats), and the V pass
  accumulates `tt = 0..n` in one thread's order. Splitting that across page waves while staying
  bit-exact is Phase 3.
- **Prefill of long prompts**: resident mode: one submit per 32-token chunk as today
  (`prefill_chunk`), each chunk ensuring at most `ceil(32/P)+1` new pages per layer. Streamed
  mode: per chunk, per layer ensure+encode+submit; disk traffic per chunk ≈ full KV per layer
  visited (slow but correct — tests use tiny ctx).

### 2.4 Backends, int8, hybrid, speculation, snapshots

- **Full-GPU** (`first_layer == 0`): batch runner + solo decode both paged. **Hybrid**: only GPU
  suffix layers are paged (`gpu_layers = num_layers`, table indexed by GPU layer index);
  `forward_from_hidden` gets a paged variant; CPU prefix unchanged. **CPU-only**: error at load
  ("KV paging requires the GPU backend") — CPU spill is Phase 3.
- **int8**: scales packed in-page (`[kvh][off]`); waste ≤ ~6% at 64 KiB target. Store shaders
  keep identical quantization arithmetic → page bytes identical to in-memory path → paged
  attention bit-exact for the same backend too.
- **Speculation**: `verify_tokens` uses the paged batch chunk path (ensure pages up to
  `start+b-1`, mark dirty for all `b` positions); `rewind` needs no paging action (stale rows
  beyond `pos` never read; rewrites overwrite them).
- **Snapshots / prompt cache**: `snapshot_kv_prefix(rows)` (paged): ensure every layer's pages
  for `rows`, download pages, scatter into canonical `LOKI-KV1` layer payload with pure
  functions (`KvPageLayout::scatter_page_to_canonical`); `restore_kv_prefix(rows, payload)`:
  invalidate slot's resident pages and `disk_valid` flags, gather canonical into page images
  (`gather_page_from_canonical`), write pages to container in one wave, mark `disk_valid`, set
  `pos = rows` (pages become resident lazily). Canonical payload stays byte-compatible with
  CPU/non-paged GPU snapshots (K rows and int8 K bytes memory-identical on little-endian;
  scales are `[kvh][pos]` in both).
- **md coordinator**: in paged mode `try_enable_md` returns early (`coord = None`, `md = None`),
  so batched decode is bypassed; slots still run concurrently through separate runners sharing
  the page pool. Combining md with paging is Phase 2.

### 2.5 Config / CLI / API

`EngineOptions` additions (all default `None`):
```rust
pub kv_page_dir: Option<PathBuf>,   // enables paging when Some
pub kv_pool_mib: Option<u64>,       // GPU pool cap; requires kv_page_dir; None => full logical KV
pub kv_page_kib: Option<u32>,       // page target, default 64 (min 4)
```
Validation at load: `kv_pool_mib`/`kv_page_kib` without `kv_page_dir` → error; paging + resolved
backend CPU → error (disable `Device::Auto` silent CPU fallback when paging requested);
`pool_pages = floor(pool_mib*MiB / page_bytes)` must be `≥ pages_per_layer` and pool bytes
≤ `min(max_buffer_size, max_storage_buffer_binding_size)`; table bytes within limits;
`logical_pages ≤ u32::MAX` and word addressing within u32 (pool bytes ≤ 16 GiB). Default pool
when `kv_pool_mib` is None = all logical pages if it fits device limits, else error asking for
`--kv-pool-mib`.

CLI: global flags on `Cli` (into `RuntimeFlags`, used by `run`/`chat`/`bench` via `load_model`):
`--kv-page-dir <DIR>` (`LOKI_KV_PAGE_DIR`), `--kv-pool-mib <MIB>` (`LOKI_KV_POOL_MIB`, >0),
`--kv-page-kib <KIB>` (`LOKI_KV_PAGE_KIB`). `ServeArgs`: same three wired into `ServerConfig` →
`spawn_model_load`. Backend label suffix and `ModelInfo.kv_cache_bytes` stays logical per-slot
bytes. New public `KvPagingStats` (Serialize) + `Engine::kv_paging_stats() -> Option<KvPagingStats>`;
`/props` gains `"kv_paging": {...}` when present (optional `/metrics` counters). Engine startup
log line mentions pool/pages/dir. Docs: README section + this doc + update
`docs/MFLASHKV_WINDOWS.md` status.

### 2.6 Failure handling, concurrency, deadlock

- **Errors:** new `EngineError::KvPaging(String)`. Disk read/write failures occur **before**
  any directory/table mutation (fallible I/O first) → manager stays consistent and retryable; a
  failed write-back leaves the dirty page resident (request fails; next request `reset()`s
  pos to 0). GPU upload/table errors are treated as fatal for the request; manager returns
  error on subsequent calls until process-level GPU recovery is assumed (documented).
- **Locking order:** `slots[i]` mutex (Engine) → `PagedKv.io` mutex. Manager never locks slot
  mutexes. Manager mutex is held across `ensure_* + mark_dirty + encode + queue.submit` so no
  other thread can enqueue an overwrite copy for a slot whose table the about-to-be-submitted
  compute reads; all wgpu queue ordering stays linear. Staging-ring waits inside the lock only
  wait on GPU progress → no deadlock.
- **Coordinator:** disabled in paged mode (`try_enable_md` returns early; `forward` sees
  `coord == None`), eliminating coordinator/leader lock interactions. Phase 2 (md + paging)
  will let the leader ensure residency for all rows of a batch.
- **Drops:** `KvPageManager` Drop closes links/`Arc<AlignedFile>` then best-effort removes the
  data + meta files (unless `LOKI_KEEP_KV_PAGES=1`). `PagedKv` must be `Send + Sync`; if `IoLink`
  is not `Send`, wrap it in a dedicated I/O thread with channels (the `KvPageIo` trait isolates
  I/O).

---

## 3. Architecture

```text
                         host (per slot thread, Engine slot mutex held)
   ┌──────────────────────────────────────────────────────────────────────────────┐
   │ GpuRunner::forward_paged / prefill_chunk_paged / verify_tokens_paged          │
   │   lock PagedKv.io  ──► KvPageManager (host directory, LRU, dirty, disk_valid)  │
   │      used = gpu_layers * (last_pos / P + 1)                                   │
   │      if used <= pool_pages:  ensure_layer(all l); mark_dirty; encode ALL; submit
   │      else (streamed):  for l in layers: ensure_layer(l); mark_dirty(l);       │
   │                                            encode layer l; submit              │
   │   unlock                                                                      │
   └───────────────┬───────────────────────────────────────────────┬──────────────┘
                   │ KvPageIo::upload / download / write_table      │ encode paged steps
                   ▼                                                ▼
        ┌──────────────────────┐                        ┌────────────────────────────┐
        │ PagedIo (transport)  │                        │ wgpu queue (one device)    │
        │ StagingRing (16)     │  copy_buffer_to_buffer │  compute: paged shaders    │
        │ readback (16 pages)  │ ─────────────────────► │   pages[table[idx]]        │
        │ device/queue         │  queue.write_buffer    │   bindings 5=pages, 6=table│
        └──────────┬───────────┘  table updates         └────────────────────────────┘
                   │ host memcpy (AlignedBuffer pages)               ▲ pages buffer
                   ▼                                                 │ (pool_pages × page_bytes)
        ┌──────────────────────┐                                     │
        │ KvContainer (loki-io)│   PagedKv { pages, table, io: Mutex<PagedIo>, pipelines }
        │ IoLink qd=64, IoBatch│
        │ 4KiB-block pages     │
        └──────────┬───────────┘
                   ▼
        NVMe: <dir>/loki-kvpages-<fp>-<pid>-<n>.bin  (+ .meta)
```

Page-table entry: `table[(slot*gpu_layers + layer)*pages_per_layer + page] = pool_slot`.
Logical page id == table index. Pool slot `s` holds bytes `s*page_bytes .. (s+1)*page_bytes`.

---

## 4. Data structures and contracts

### 4.1 `crates/loki-engine/src/kv_page.rs` (new; compiled always, no wgpu)

```rust
pub(crate) const KVPAGE_MAGIC: &[u8; 8] = b"LOKI-KVP";
pub(crate) const KVPAGE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) struct KvPageLayout {
    pub positions_per_page: u32, // power of two (P)
    pub page_shift: u32,         // log2(P)
    pub page_bytes: u32,         // multiple of 4096, <= target
    pub blocks_per_page: u32,    // page_bytes / 4096
    pub page_words: u32,         // page_bytes / 4
    pub int8: bool,
    pub k_words_tok: u32,        // kv_dim/2 (f16) or kv_dim/4 (i8)
    pub v_words_tok: u32,        // v_dim/2 (f16) or v_dim/4 (i8)
    pub n_head_kv: u32,
    pub page_v_off: u32,         // P * k_words_tok
    pub page_ks_off: u32,        // P * (k_words_tok + v_words_tok)   (0 for f16)
    pub page_vs_off: u32,        // page_ks_off + n_head_kv * P         (0 for f16)
    pub useful_words: u32,       // <= page_words
}
impl KvPageLayout {
    pub fn for_model(cfg: &ModelConfig, kv_type: KvCacheType, capacity: usize,
                     target_page_bytes: usize) -> Result<Self, String>;
    pub fn pages_per_layer(&self, capacity: usize) -> u32;
    pub fn logical_page(&self, slot: u32, layer: u32, page: u32,
                        pages_per_layer: u32, gpu_layers: u32) -> u32;
    pub fn table_base(&self, slot: u32, layer: u32, pages_per_layer: u32, gpu_layers: u32) -> u32;
    pub fn scatter_page_to_canonical(&self, page_idx: u32, page: &[u8], total_rows: usize,
                                     layer_payload: &mut [u8]);
    pub fn gather_page_from_canonical(&self, page_idx: u32, total_rows: usize,
                                      layer_payload: &[u8], page_out: &mut [u8]);
}
```

```rust
/// Minimal I/O seam so residency logic is testable without wgpu.
pub(crate) trait KvPageIo {
    fn upload(&mut self, uploads: &[(u32, &[u8])]) -> Result<(), String>;
    fn download(&mut self, slots: &[u32], dst: &mut [loki_io::AlignedBuffer]) -> Result<(), String>;
    fn write_table(&mut self, entries: &[(u32, u32)]) -> Result<(), String>;
}

pub(crate) struct KvContainer { /* Arc<dyn BlockBackend>, IoLink, IoBatch, layout, total_pages, path */ }
impl KvContainer {
    pub fn from_backend(backend: Arc<dyn BlockBackend>, layout: KvPageLayout,
                        total_pages: u32, queue_depth: usize, batch_blocks: usize)
        -> Result<Self, EngineError>;
    pub fn create_file(path: &Path, meta_path: &Path, layout: KvPageLayout,
                       total_pages: u32, header: &KvContainerHeader) -> Result<Self, EngineError>;
    pub fn read_pages(&mut self, pages: &[u32]) -> Result<(), EngineError>;
    pub fn write_pages(&mut self, pages: &[u32]) -> Result<(), EngineError>;
    pub fn take_read_buffer(&mut self, i: usize) -> AlignedBuffer;
    pub fn read_one(&mut self, page: u32, dst: &mut [u8]) -> Result<(), EngineError>;
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct KvPagingStats {
    pub pool_pages: u32, pub logical_pages: u32, pub pages_resident: u32,
    pub page_hits: u64, pub page_loads: u64, pub evictions: u64,
    pub writebacks: u64, pub bytes_read: u64, pub bytes_written: u64,
    pub streamed_layer_submits: u64, pub table_updates: u64,
}

pub(crate) struct KvPageManager {
    layout: KvPageLayout, gpu_layers: u32, slots: u32, capacity: u32,
    pages_per_layer: u32, pages_per_slot: u32, logical_pages: u32, pool_pages: u32,
    container: KvContainer,
    page_slot: Vec<u32>, slot_page: Vec<u32>,   // NONE = u32::MAX sentinel
    dirty: Vec<bool>, disk_valid: Vec<bool>,
    prev: Vec<u32>, next: Vec<u32>, lru_head: u32, lru_tail: u32,
    scratch_missing: Vec<u32>, scratch_victims: Vec<u32>, scratch_blocks: Vec<u32>,
    stats: KvPagingStats,
}
impl KvPageManager {
    pub fn new(layout: KvPageLayout, gpu_layers: u32, slots: u32, capacity: usize,
               pool_pages: u32, container: KvContainer) -> Result<Self, EngineError>;
    pub fn pool_pages(&self) -> u32; pub fn layout(&self) -> &KvPageLayout;
    pub fn stats(&self) -> KvPagingStats;
    pub fn resident_mode_fits(&self, gpu_layers: u32, last_pos: usize) -> bool;
    pub fn ensure_layer(&mut self, io: &mut dyn KvPageIo, slot: u32, layer: u32,
                        last_pos: usize) -> Result<(), EngineError>;
    pub fn mark_dirty_range(&mut self, slot: u32, layer: u32, start_pos: usize,
                            end_pos: usize) -> Result<(), EngineError>;
    pub fn snapshot_rows(&mut self, io: &mut dyn KvPageIo, slot: u32, rows: usize)
        -> Result<Vec<u8>, EngineError>;
    pub fn restore_rows(&mut self, slot: u32, rows: usize, payload: &[u8])
        -> Result<(), EngineError>;
}
```

### 4.2 GPU side: `crates/loki-engine/src/gpu_paged.rs` (new, `#[path = "gpu_paged.rs"] mod paged;`)

```rust
pub(crate) struct PagedKv {
    pub layout: KvPageLayout,
    pub pages: wgpu::Buffer,       // pool: pool_pages * page_bytes
    pub table: wgpu::Buffer,       // logical_pages u32 (STORAGE | COPY_DST)
    pub pipelines: PagedPipelines, // rope_kv, attn, kv_batch, attn_batch (active kv_type only)
    pub io: Mutex<PagedIo>,
    pub gpu_layers: u32, pub pages_per_layer: u32, pub pool_pages: u32,
    pub dir: PathBuf, pub data_path: PathBuf, pub meta_path: PathBuf,
}
pub(crate) struct PagedIo {
    device: wgpu::Device, queue: wgpu::Queue,
    ring: StagingRing, readback: wgpu::Buffer, readback_pages: u32,
    page_bytes: u32, pool_pages: u32,
    manager: KvPageManager,
}
pub(crate) struct GpuPageIo<'a> { /* &Device, &Queue, &mut StagingRing, &mut readback, &pages, &table, ... */ }
impl KvPageIo for GpuPageIo<'_> { /* upload via ring; download chunked readback; write_table runs */ }

impl PagedKv {
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, bgl: &wgpu::BindGroupLayout,
               pipeline_layout: &wgpu::PipelineLayout, cfg: &ModelConfig, kv_type: KvCacheType,
               capacity: usize, gpu_layers: u32, slots: u32, fingerprint: u64,
               req: &KvPagingRequest) -> Result<Self, String>;
    pub fn stats(&self) -> KvPagingStats;
    pub fn table_base(&self, slot: u32, layer: u32) -> u32;
}
```

All paged uniform params are `#[repr(C)] Pod` **exactly 64 bytes** (16 words, explicit `_pad`)
because WGSL uniform struct size rounds to 16 and the batch arena stride is
`max(64, min_uniform_buffer_offset_alignment)`; add
`debug_assert_eq!(size_of::<…>(), 64)` for each.

```rust
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)]
struct PagedAttnParams {
    q_off: u32, scores_off: u32, out_off: u32, key_dim: u32, value_dim: u32,
    group_size: u32, score_stride: u32, scale: f32, token: u32, table_base: u32,
    k_words_tok: u32, v_words_tok: u32, n_head_kv: u32, page_words: u32, page_shift: u32,
    _pad: u32,
}
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)]
struct PagedStoreParams {
    q_off: u32, k_off: u32, n_head: u32, n_head_kv: u32, head_dim: u32, value_len: u32,
    rope_dim: u32, freq_off: u32, attn_factor: f32, v_in: u32, table_base: u32,
    k_words_tok: u32, v_words_tok: u32, page_words: u32, page_shift: u32, _pad: u32,
}
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)]
struct PagedKvStoreParams {
    k_in: u32, v_in: u32, k_words_tok: u32, v_words_tok: u32, n_head_kv: u32,
    key_dim: u32, value_dim: u32, table_base: u32, page_words: u32, page_shift: u32,
    _pad0: u32, _pad1: u32, _pad2: u32, _pad3: u32, _pad4: u32, _pad5: u32,
}
```

Step wiring in `gpu.rs`:
- `Step` gains `paged_kv: bool`; `Builder` gains `push_paged_kv(kind, params)` creating the
  bind group with binding 5 = pool buffer and **binding 6 = table buffer** (via new
  `Builder.page_table: Option<&wgpu::Buffer>`); `StepKind::RopeKv`/`Attn` unchanged.
- `encode_step(encoder, shared, step)`: when `step.paged_kv`, use `shared.paged.pipelines.rope_kv`
  / `.attn`.
- `BatchOp` gains `paged_kv: bool`; `create_batch_runner` gains paged KV info; for paged KV ops
  push `PagedKvStoreParams`/`PagedAttnParams` (with layer `table_base` baked, `token` set) and
  route them to a new shared bind group `BatchBgKey::PagedKv` (bindings: 4 dummy, 5 pages,
  6 table, 7 dummy). Non-KV batch ops unchanged.
- `create_runner(slot)`: when paged → do **not** allocate a per-runner KV buffer
  (`_kv_own = None`, `kv_slot_off = 0`); `Builder.kv = &paged.pages`.
- `try_enable_md`: `if self.paged.is_some() { return; }`.

### 4.3 WGSL address formulas (only address arithmetic changes; arithmetic order copied verbatim)

Let `p_size = 1u << p.page_shift`, `mask = p_size - 1u`,
`page_v_off = p_size * p.k_words_tok`,
`page_ks_off = p_size * (p.k_words_tok + p.v_words_tok)`,
`page_vs_off = page_ks_off + p.n_head_kv * p_size`. `slot(t) = page_table[p.table_base + (t >> p.page_shift)]`,
`off(t) = t & mask`.

- **f16 decode attention** (`attn_fused_paged.wgsl`): score loop keeps `t = lid; t += 256`; inner
  word: `pool[slot(t)*p.page_words + off(t)*p.k_words_tok + kvh*(p.key_dim >> 1u) + dp]`; V pass
  keeps `tt = 0..n`: `pool[slot(tt)*p.page_words + page_v_off + off(tt)*p.v_words_tok + kvh*pairs + lid]`.
- **int8 decode attention** (`attn_fused_i8_paged.wgsl`): K word
  `pool[slot(t)*p.page_words + off(t)*p.k_words_tok + kvh*k_words + dw]`; K scale
  `bitcast<f32>(pool[slot(t)*p.page_words + page_ks_off + kvh*p_size + off(t)])`; V word
  `pool[slot(tt)*p.page_words + page_v_off + off(tt)*p.v_words_tok + kvh*v_words + w_idx]`; V scale
  `bitcast<f32>(pool[slot(tt)*p.page_words + page_vs_off + kvh*p_size + off(tt)])`
  (`k_words = key_dim>>2`, `v_words = value_dim>>2`).
- **store (decode)** `rope_kv_store_paged[_i8].wgsl`: `pos = state.pos;
  slot = page_table[p.table_base + (pos >> shift)]; off = pos & mask;` K at
  `slot*page_words + off*k_words_tok + h*(head_dim>>1) + j` (f16) / `+ h*(head_dim>>2) + w` (i8);
  V at `slot*page_words + page_v_off + off*v_words_tok + …`; int8 K/V scale at
  `slot*page_words + page_ks_off/page_vs_off + h*p_size + off`.
- **batch** `kv_store_batch_paged[_i8].wgsl` / `attn_batch_paged[_i8].wgsl`: identical to decode
  variants with `pos = state.start_pos + tok` (store) and `n = state.start_pos + p.token + 1`
  (attn, using `p.token`); f16 `attn_batch_paged` uses `p.k_words_tok`/`p.v_words_tok`; int8
  `attn_batch_i8_paged` derives scale offsets as above. Grid dims identical to originals.

---

## 5. File-by-file change list

**Create**
1. `crates/loki-engine/src/kv_page.rs` — `KvPageLayout`, `KvContainer`, `KvContainerHeader`,
   `KvPageIo`, `KvPageManager`, `KvPagingStats`, `KvPagingRequest` + unit tests.
2. `crates/loki-engine/src/gpu_paged.rs` — params structs, `PagedPipelines`, `PagedKv`,
   `PagedIo`, `GpuPageIo` (`impl KvPageIo`), `PagedKv::new`, stats, table_base, Drop cleanup.
3. Shaders (8): `attn_fused_paged.wgsl`, `attn_fused_i8_paged.wgsl`,
   `rope_kv_store_paged.wgsl`, `rope_kv_store_i8_paged.wgsl`, `attn_batch_paged.wgsl`,
   `attn_batch_i8_paged.wgsl`, `kv_store_batch_paged.wgsl`, `kv_store_batch_i8_paged.wgsl`.
4. `docs/PAGED_KV.md` — user/design doc (flags, modes, limits, measurements).

**Modify**
- `crates/loki-engine/src/lib.rs`: `mod kv_page;`, `pub use kv_page::KvPagingStats;`,
  `EngineError::KvPaging(String)`.
- `crates/loki-engine/src/gpu.rs`: `GpuShared { paged: Option<paged::PagedKv> }`;
  `GpuShared::new(..., slots, paging: Option<KvPagingRequest>)`; `Builder` + `push_paged_kv`;
  `create_runner(slot)` paged branches; `BatchOp.paged_kv` + bind group; `encode_step` /
  `encode_batch_op` selection; `forward_solo`/`forward_from_hidden`/`prefill_chunk`/
  `verify_tokens` delegate to paged variants; `snapshot_kv_prefix`/`restore_kv_prefix` branch to
  manager; `GpuRunner::paged_stats()`; `create_gpu_runners[_partial]` take paging option.
- `crates/loki-engine/src/generate.rs`: `EngineOptions` fields; `load_backends`/
  `load_gpu_backends` thread options + validation; `Inner` holds paging handle (cfg gpu);
  `Engine::kv_paging_stats()`; backend label; test literals; GPU paged tests.
- `crates/loki-cli/src/main.rs`: global flags in `Cli`, `RuntimeFlags`, `ServeArgs`;
  pass-through in `load_model` and `cmd_serve`; CLI parse tests.
- `crates/loki-serve/src/state.rs`: `ServerConfig` fields + defaults, `spawn_model_load` options.
- `crates/loki-serve/src/lib.rs`: `load_engine` literal, startup log, test literal.
- `crates/loki-serve/src/compat.rs`: `/props` optional `"kv_paging"` object (optional `/metrics`).
- `docs/MFLASHKV_WINDOWS.md`, `README.md`, `docs/PORTING.md`: feature/docs/flags/verification.

---

## 6. Ordered implementation steps

1. **Prerequisite gate (no code):** verify master `831398b` state — snapshot/restore on shared
   pool, `gpu.rs` / `page_cache.rs` / `loki-io` APIs, tests pass.
2. **`kv_page.rs` pure logic + tests** (layout, canonical scatter/gather, container on
   `MemoryBlocks`/temp `AlignedFile`, manager with fake `KvPageIo`, fault-injected backend).
3. **Shaders** (8 paged copies) + params structs + `PagedPipelines` in `gpu_paged.rs`; validate
   WGSL compiles against existing `bgl`.
4. **`gpu.rs` wiring (decode first):** `GpuShared.paged` creation; `Builder`/`push_paged_kv`;
   `create_runner` paged branch; `encode_step` selection; `forward_paged` resident mode
   (single-submit) then streamed per-layer loop. Add GPU parity tests (f16 & int8, resident &
   streamed, tiny synthetic model) as soon as decode works.
5. **Batch paths:** paged `create_batch_runner`, `prefill_chunk_paged`, `verify_tokens_paged`
   (resident + streamed); tests for multi-chunk prompts and verify/rewind.
6. **Hybrid + snapshots:** `forward_from_hidden_paged`; paged `snapshot_kv_prefix`/
   `restore_kv_prefix`; cross-parity tests (paged↔non-paged snapshots; restore-then-continue;
   auto-persist under `--prompt-cache-dir`).
7. **Engine/CLI/serve wiring:** `EngineOptions`, validation, `load_backends`,
   `kv_paging_stats`, flags, `ServerConfig`, `/props`; CLI parse tests.
8. **Real-model verification + benchmarks** (§7.3–§7.4): parity scripts on Qwen2.5-0.5B
   (f16/int8), Qwen3-0.6B, SmolLM2-135M; measure overheads; record numbers in README/docs.
9. **Docs + fmt/clippy/check/full tests**, self-review diff.

---

## 7. Test & verification matrix

### 7.1 CPU-only unit tests (always run)
- Layout: P derivation for Qwen/SmolLM/Qwen3-like dims at 4/64 KiB (table in §2.1), power-of-two
  clamp, capacity clamp, `page_bytes ≤ target`, `useful_words ≤ page_words`, offset formulas,
  error cases (target < per-pos bytes, non-multiple dims, page > 16 MiB).
- Canonical scatter/gather: random page images ↔ canonical payloads, f16 & int8, rows multiple
  and non-multiple of P (tail zeroing, no writes past `rows`), brute-force reference comparison.
- Manager (fake transport + `MemoryBlocks`/temp `AlignedFile` container): residency/LRU order;
  hits don't reload; dirty write-back content equals simulated pool bytes; clean eviction writes
  nothing; reload equals original; `disk_valid` invariants; table updates equal expected
  placements; `pool_pages == pages_per_layer` tight case; randomized op sequences vs dumb
  reference model; stats counters.
- Fault injection: read failure → error, directory/table unchanged; write-back failure → error,
  victim still resident+dirty, new page absent; retry succeeds after clearing fault; malformed
  layout/limits errors.
- Snapshot: `snapshot_rows` equals canonical layout of simulated KV; `restore_rows` then reload
  matches; invalidation of stale resident pages.
- Config/CLI parse tests for the three flags (defaults, zero/too-small rejected).

### 7.2 Automated GPU tests (skip when `gpu_headless::open() == None`)
Tiny synthetic llama GGUF via `loki_gguf::builder` (choose dims so P is small, e.g.
`n_layer=3, n_head=2, n_head_kv=2, key_len=32, value_len=32, n_embd=64, n_ff=128, vocab=64,
rope_dim=32`, capacity 64 → f16 per-pos/layer 256 B, P=16 at 4 KiB target, 4 pages/layer,
12 pages/slot):
- **Parity resident + eviction:** non-paged runner vs 2 paged slots with `pool_pages = 8`
  (12 pages/slot → cross-slot eviction/reload); interleave prefills/decodes across slots;
  compare logits bitwise every step and token ids.
- **Parity streamed:** `pool_pages = pages_per_layer = 4` (pool < slot), 2 slots interleaved,
  prefill + decode ≥ 2 page boundaries; bitwise logits/tokens vs non-paged. Exercises write-back
  of dirty pages and reload inside one request.
- **int8 parity:** both regimes with `KvCacheType::Int8`.
- **Batch/prefill parity:** prompt > `BATCH_MAX` (two chunks) crossing page boundaries;
  `verify_tokens` rows bitwise + rewind + subsequent decode; capacity-boundary
  `ContextLengthExceeded`.
- **Snapshot parity:** paged snapshot → non-paged restore → continue == baseline; non-paged
  snapshot → paged restore → continue == baseline; paged→paged.
- **Hybrid parity (stretch):** `first_layer = 1` hybrid vs paged hybrid on same tiny model.
- Add `debug_assert_eq!(size_of::<Paged…Params>(), 64)` and a host/WGSL uniform-layout test.

### 7.3 Real-model verification on RTX 4080 (release build, scripted; documented)
Baseline vs paged, greedy, same max-tokens, compare full text / token IDs:
```powershell
# Resident-mode parity (pool >= slot KV): Qwen2.5-0.5B ctx 512 (slot KV = 6 MiB)
loki run models/qwen2.5-0.5b-instruct-q4_k_m.gguf --device gpu --ctx-size 512 --prompt "..." --max-tokens 64 --temperature 0
loki run models/qwen2.5-0.5b-instruct-q4_k_m.gguf --device gpu --ctx-size 512 --kv-page-dir $env:TEMP\lkp --kv-pool-mib 16 --prompt "..." --max-tokens 64 --temperature 0
# Streamed-mode parity (pool < slot KV, >= 1 layer): Qwen3-0.6B ctx 512 (1 layer = 2 MiB, slot = 28 MiB)
loki run models/Qwen3-0.6B-Q4_K_M.gguf --device gpu --ctx-size 512 --kv-page-dir $env:TEMP\lkp --kv-pool-mib 4 --prompt "..." --max-tokens 32 --temperature 0
# Same with --kv-type int8; and SmolLM2 with --kv-page-kib 4 --ctx-size 128 --kv-pool-mib 1
# Multi-slot eviction across concurrent requests (6 slots x 96 MiB logical vs 128 MiB pool):
loki serve models/qwen2.5-0.5b-instruct-q4_k_m.gguf --device gpu --max-concurrency 6 --ctx-size 1024 --kv-page-dir $env:TEMP\lkp --kv-pool-mib 128
# drive 6 concurrent greedy chats twice (different + shared prompt), compare with non-paged serve
```
Also check `/props` `kv_paging` counters increase (loads/writebacks > 0 in pooled runs),
`POST /slots/{id}?action=save|restore`, `--prompt-cache-dir` auto-persist with paging,
`--speculative prompt` under paging (identical to `--speculative off`), `--gpu-layers 8`
hybrid suffix paging.

### 7.4 Performance verification
- Non-paged regression: `loki bench qwen2.5-0.5b-instruct --device gpu --max-tokens 64
  --ctx-size 512` (f16, int8) before/after — within run-to-run noise (expected zero change).
- Paged resident fast path: same bench with `--kv-page-dir --kv-pool-mib 256` (ctx 512) — record
  tok/s and stats.
- Paged streamed: Qwen3 ctx 512 `--kv-pool-mib 4` — record ms/token and I/O volume honestly
  (capability, not speed).
- Multi-slot serve: 6 concurrent at pool 128 MiB vs 1 GiB: aggregate tok/s + eviction/load/
  writeback counts.

---

## 8. Risks, fallbacks, open questions

| Risk | Mitigation / fallback |
|---|---|
| Paged shaders not bit-identical (FMA contraction/codegen changes) | Keep FP expressions textually identical; logits-level parity in GPU tests + real models. If ULP mismatch appears, bisect by layer/step; fallback = identical greedy tokens for real models with documented logit-ULP caveat (paging opt-in). |
| Shader index bug (scales offsets, partial pages) | Single Rust `KvPageLayout` derives offsets; pure-Rust reference tests mirror shader formulas; GPU parity crosses page boundaries with capacity not multiple of P. |
| Long-context paged-attention cost (extra table load per position) | Measure; optional: V pass outer loop over pages, inner `off` preserving `tt` order, hoist `slot*page_words`; keep bit-exact. |
| Streamed mode slow (sync disk reads, pool↔disk churn, ring wrap waits behind queued compute) | Document as capability path with tiny-model tests; Phase 2 adds prefetch threads, host-RAM page cache, pinning/pipelining. |
| Single manager mutex serializes slot host work | wgpu already serializes queue submissions; Phase 2 introduces pinning with `SubmissionIndex` to shorten critical section. |
| `IoLink` / `KvPageManager` not `Send` | `KvPageIo` isolates I/O; fallback: dedicated container I/O thread with channel if `IoLink` is not `Send`. |
| wgpu 0.20 buffers are not `Clone` | Keep `pages`/`table` owned by `PagedKv` outside the mutex; `GpuPageIo<'a>` borrows them. |
| Windows container size / disk-full on preallocation | Container unique per engine and removed on drop; surface creation errors as `KvPaging`; tests use small capacities; Phase 2: chunked containers. |
| Snapshot cost in paged mode | Same order as existing full-KV readback; document; optional later compose from clean container pages + dirty pages only. |
| `--gpu-layers auto` with paging over-counts KV in planner | Phase 1 planner uses logical KV (conservative); user sets `--kv-pool-mib` + `--gpu-layers all/N`. Phase 2 adds pool-aware planner. |
| Shader work overruns | Ship resident-slot mode first (same primitives; streamed loop is isolated ~60 lines), then enable streamed. |

Open choices: default `--kv-page-kib` 64 vs 32; three `EngineOptions` fields (chosen, mirrors
`--prompt-cache-dir` style). Streamed mode triggers automatically when `pool_pages < slot pages`
(validated `pool_pages ≥ pages_per_layer`).

---

## 9. Explicit non-goals (Phase 1)

- **CPU backend KV paging** (Phase 3).
- **Tiled/wave attention when `pool_pages < pages_per_layer`** (Phase 3).
- **md multi-slot batched decode + paging** (coordinator disabled in paged mode; Phase 2).
- **GPU-initiated I/O / doorbells, CUDA graphs, peer memory** (not possible via wgpu/WDDM).
- **Cross-restart page container reuse / crash recovery** (scratch pages; durability stays with
  `--prompt-cache-dir` snapshots).
- **Non-LRU eviction, page compression, cross-slot KV dedup.**
- **Using `GpuLru` in the KV data path** (kept for future on-device consumers).
- Changes to sampling/logprobs/logit-bias/grammar/speculation algorithms, `ModelInfo` schema, or
  non-paged outputs/latency.
