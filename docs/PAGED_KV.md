# Paged / streamed KV cache with a disk tier

Loki's GPU KV cache can be backed by a bounded-page GPU pool and a page table, with a
host-authoritative LRU residency manager and a disk-tier container built on `loki-io`. This lets
one or more sequence slots keep a context larger than GPU KV memory (streamed layer-by-layer mode)
or share a pool smaller than `slots × context` (resident mode with eviction), while keeping greedy
outputs **bit-exact** with the non-paged path.

Implementation lives in:

- `crates/loki-engine/src/kv_page.rs` — pure host page geometry, page-table math, container file
  format, `KvPageManager` (residency/dirty/LRU/I/O), `KvPagingStats`, `KvPagingRequest`.
- `crates/loki-engine/src/gpu_paged.rs` — GPU page pool, page table buffer, paged pipeline wrapper,
  `StagingRing` upload transport, readback transport, parameter structs.
- `crates/loki-engine/src/shaders/*_paged.wgsl` — 8 paged kernels (decode + batched prefill/verify,
  f16 + int8).
- `crates/loki-engine/src/gpu.rs` — paged step construction, dispatch, `forward_paged`,
  `prefill_chunk_paged`, `verify_tokens_paged`, paged `snapshot_kv_prefix`/`restore_kv_prefix`.
- `crates/loki-engine/src/generate.rs` — `EngineOptions` fields, validation, backend loading,
  `Engine::kv_paging_stats()`.
- `crates/loki-cli/src/main.rs`, `crates/loki-serve/src/{state,lib,compat}.rs` — flags, startup log,
  `/props` `kv_paging`.

The non-paged code path is unchanged: without `--kv-page-dir`, no paged buffers, pipelines,
tables, or files are created, and continuous-batching/MD behavior is untouched.

## Flags and API

Three global CLI flags (usable before or after `run`/`chat`/`bench`/`serve`):

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--kv-page-dir DIR` | `LOKI_KV_PAGE_DIR` | none | Enables paged / streamed GPU KV; directory for page container files |
| `--kv-pool-mib MIB` | `LOKI_KV_POOL_MIB` | all logical pages | GPU page-pool cap in MiB (`> 0`); requires `--kv-page-dir` |
| `--kv-page-kib KIB` | `LOKI_KV_PAGE_KIB` | `64` | Page target in KiB (`4..=16384`); requires `--kv-page-dir` |

`EngineOptions` adds `kv_page_dir: Option<PathBuf>`, `kv_pool_mib: Option<u64>`,
`kv_page_kib: Option<u32>` (defaults `None`). Errors are returned as `EngineError::KvPaging`.
`Engine::kv_paging_stats() -> Option<KvPagingStats>` returns live counters when paging is enabled.
`GET /props` includes `"kv_paging": {...}` only for a paged engine.

Validation at load:

- `--kv-pool-mib` or `--kv-page-kib` without `--kv-page-dir` is rejected.
- `--kv-page-dir` with `--device cpu` or `--gpu-layers 0` is rejected (CPU KV paging is not
  implemented). `--device auto` does **not** silently fall back to CPU when paging was requested.
- `--kv-pool-mib 0` and `--kv-page-kib` outside `4..=16384` are rejected at CLI parse time
  (engine validation repeats the page-size check).
- The requested pool must hold at least `pages_per_layer` pages of the computed page size, and the
  pool and page table must fit `max_buffer_size` / `max_storage_buffer_binding_size`; pool word
  addressing must fit `u32`. Otherwise loading fails with a `KvPaging` error (for example Qwen3
  0.6B int8 with 64 KiB target pages needs 32 pages per layer; `--kv-pool-mib 1` holds only 28 and
  is rejected with a message to raise `--kv-pool-mib`).
- The effective pool is `min(requested_pages, logical_pages)`: asking for more than the full
  logical KV clamps to all logical pages. The startup label reports the effective pool, e.g.
  `gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu), paged kv 96 pages x 64 KiB (6 MiB pool, dir ...)`
  or, for non-MiB-aligned sizes, `paged kv 15 pages x 68 KiB (1020 KiB pool, dir ...)`.

## Page geometry and layouts

All GPU-resident layers of a model share one `KvPageLayout` per engine:

- `P = positions_per_page` is the largest power of two such that the useful bytes for `P`
  positions fit in the page target (`--kv-page-kib`); `page_shift = log2(P)`.
- `page_bytes = ceil(useful_bytes / 4096) * 4096`, `blocks_per_page = page_bytes / 4096`,
  `page_words = page_bytes / 4`.
- Positions are token-major inside a page, with K rows then V rows:
  - f16: `[K rows: P * k_words_tok][V rows: P * v_words_tok][pad]`, where one word packs two f16
    values (`k_words_tok = n_head_kv * key_len / 2`, etc.).
  - int8: `[K rows: P * k_words_tok][V rows: P * v_words_tok][K scales: n_head_kv * P]
    [V scales: n_head_kv * P][pad]`; data words pack four i8 bytes, scales are one `f32` per
    `(kv_head, position)` stored head-major inside the page.
- Logical page count: `pages_per_layer = ceil(capacity / P)`, `pages_per_slot = pages_per_layer *
  gpu_layers`, `logical_pages = pages_per_slot * slots`.
- Page-table index for `(slot, gpu_layer, page)`:
  `(slot * gpu_layers + layer) * pages_per_layer + page`. The table is a `u32` GPU buffer; entry
  values are physical pool-slot indices.

The disk container is a pair of files per paged context in `--kv-page-dir`, named
`loki-kvpages-<fingerprint>-<pid>-<seq>.bin` / `.meta` (header records fingerprint, slot count,
GPU layer count, capacity, pool pages). Pages are written and read through `loki-io` block I/O
(`AlignedFile`, `IoBatch`, `IoLink`, 4 KiB blocks; see `docs/MFLASHKV_WINDOWS.md`). Container
files are removed when the engine drops, unless `LOKI_KEEP_KV_PAGES=1` is set (debugging).

## Residency, dirty tracking, and write-back

`KvPageManager` is host-authoritative (it does not use `GpuLru` for this path). It keeps:

- `page_slot[logical]` / `slot_page[physical]` directories (`u32::MAX` sentinel),
- an intrusive LRU list over resident physical slots,
- `dirty` bits and `disk_valid` bits per logical page.

`ensure_layer(io, slot, layer, last_pos)` makes all pages for positions `0..=last_pos` of that
`(slot, layer)` resident:

- Resident pages are touched in LRU and counted in `page_hits`.
- A missing page that was never written (`disk_valid == false`) is allocated as a fresh blank page
  **without a disk read** (new prefill pages start zeroed and are filled by the KV-store kernel).
- A missing page with `disk_valid == true` is read from the disk container into a staging slot,
  uploaded to the GPU pool via `StagingRing`, and counted in `page_loads` / `bytes_read`.
- If the pool is full, the LRU page is evicted. If it is dirty it is downloaded from GPU memory
  (copy to readback buffer, mapped after `poll(Wait)`), written to the container, and counted in
  `writebacks` / `bytes_written`; clean evictions never write disk. Evictions count every
  displaced page.

`mark_dirty_range(slot, layer, start_pos, end_pos)` marks pages covering the inclusive position
range dirty after the compute that writes them. Page-table entries that change are written with
`queue.write_buffer` (only changed entries; contiguous runs batched); `table_updates` counts
entries written.

Disk read/write errors occur before any directory update, leaving the manager consistent and
retryable. A failed GPU upload or table update poisons the manager (`poisoned` message): the
current request errors and later calls fail with the same message until the engine is restarted.

The `PagedKv` I/O mutex is held by the caller across `ensure_layer + mark_dirty_range + encode +
queue.submit`. This keeps residency transitions and queue ordering linear with respect to other
slots: no other thread can overwrite or evict pages whose addresses a pending compute command
buffer references. Upload/download completes before the lock is released on those paths.

### Resident vs. streamed mode

For a forward/prefill/verify step ending at `last_pos`:

```
resident_mode_fits(gpu_layers, last_pos) =
    gpu_layers * (last_pos / P + 1) <= effective_pool_pages
```

- **Resident mode** (fits): ensure all layers for the step, mark all layers dirty, encode the whole
  layer stack (plus head/readback) into one command buffer, and submit once. No per-layer
  submission overhead; for short contexts this is a single submit per token like non-paged mode.
- **Streamed mode** (does not fit): for each layer, ensure that layer's pages, mark its pages
  dirty, encode that layer's compute, and submit; the next layer's `ensure_layer` may evict pages
  from earlier layers (writing back dirty pages and later reloading them). The GPU processes one
  layer at a time while the host performs page I/O between submits. `streamed_layer_submits`
  counts these per-layer submits. A context larger than the pool therefore still computes every
  token, at the cost of host-mediated I/O and synchronization per layer.

`pos` advances only after a successful submit; a logits read failure rolls `pos` back.

## Paged kernels and bit-exactness

Eight WGSL kernels mirror the original non-paged kernels (same FP expressions, accumulation order,
softmax reductions, and f16/int8 quantization arithmetic); only KV address arithmetic changes:

- `rope_kv_store[_i8]_paged.wgsl` — fused RoPE + KV store, decode (per-head workgroups; quantized
  K/V rows write through the page table).
- `attn_fused[_i8]_paged.wgsl` — decode scores + softmax + weighted V.
- `kv_store_batch[_i8]_paged.wgsl` — batched prefill/verify KV store.
- `attn_batch[_i8]_paged.wgsl` — batched prefill/verify attention per query token/head.

Solo decode pipelines use the existing single-row pipeline layout; batched pipelines use the batch
layout. In both cases binding 5 is the page pool (`read_write` storage) and binding 6 reuses the
existing read-only binding slot for the page table. The `PagedStoreParams`, `PagedAttnParams`, and
`PagedKvStoreParams` uniform structs are 64 bytes (static-asserted).

Paged mode supports:

- greedy decoding, prefill chunks (up to 32 tokens), speculative verification batches
  (`verify_tokens_paged`, including rewind), logprobs/logit_bias, JSON-constrained decoding,
- f16 and int8 KV, full-GPU and hybrid `--gpu-layers N` (the GPU suffix is paged; the CPU prefix is
  unchanged),
- paged snapshot/restore (`snapshot_rows` gathers canonical per-layer f16/int8 rows identical to
  the non-paged snapshot bytes; `restore_rows` scatters them back to disk pages and invalidates the
  slot's resident pages).
- `--speculative prompt` (and draft-mode targets) use the paged forward/verify paths. Under paging,
  continuous-batching/MD is disabled (`try_enable_md` returns early; `md`/`coord` stay `None`):
  concurrent slots run as independent solo paged steps serialized by the `PagedKv` mutex.

## Stats

`KvPagingStats` (serialized into `/props` `kv_paging`):

| Field | Meaning |
|---|---|
| `pool_pages` | Effective GPU physical page slots |
| `logical_pages` | Total logical pages (`slots * gpu_layers * pages_per_layer`) |
| `pages_resident` | Physical slots currently occupied |
| `page_hits` | Requested pages already resident during `ensure_layer` |
| `page_loads` | Missing pages admitted (fresh blank + disk-backed) |
| `evictions` | Resident pages displaced by an admission |
| `writebacks` | Dirty pages written to the container |
| `bytes_read` / `bytes_written` | Actual disk page bytes transferred (not table/graph bytes) |
| `streamed_layer_submits` | Per-layer submits issued in streamed mode |
| `table_updates` | Page-table entries written to the GPU |

Example resident stats (Qwen2.5-0.5B f16 ctx 512, pool 16 MiB clamped to 96 logical pages, one
5-token prompt + 64 generated tokens):

```json
{"bytes_read":0,"bytes_written":0,"evictions":0,"logical_pages":96,"page_hits":1512,
 "page_loads":24,"pages_resident":24,"pool_pages":96,"streamed_layer_submits":0,
 "table_updates":24,"writebacks":0}
```

## Verification (RTX 4080, Vulkan, Windows 11, release)

Commands:

```powershell
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
cargo test -p loki-engine --lib paged_gpu_
$env:LOKI_GPU_ADAPTER="__no_such_adapter__"; cargo test -p loki-engine --lib paged_gpu_ -- --nocapture
cargo build --release -p loki-cli
cargo build --release -p loki-engine --examples
```

Outcomes:

- `cargo fmt --all -- --check`: clean.
- `cargo check --workspace --all-targets`: succeeds with zero warnings.
- `cargo test --workspace`: **328 unit/integration tests passed** after merging master `60c9646`
  (GGUF 70, CLI 10, tokenizer 7, engine 137, registry 4, server 51, loki-io 49) plus 2 `loki-io`
  doctests (330 test cases). Baseline before this feature was 295 + 2; master's audit fixes add 13
  tests and this feature adds 20 engine/CLI tests:
  - 11 `kv_page::tests` CPU tests: layout geometry/errors and canonical sizes, f16/int8
    canonical scatter/gather including tail pages, container file round-trip/bounds/mismatch
    errors, manager residency/LRU/write-back/reload and clean-eviction behavior, tight-pool
    streamed layer ordering, snapshot/restore round-trip and cross-manager restore, backend read
    failure atomicity and retry, and fault injection (read/write-back failure/retry).
  - 1 `gpu_paged` uniform-size test.
  - 5 paged GPU tests (run on the RTX 4080; each prints
    `skipping paged_gpu_...: no usable wgpu adapter` and passes when
    `LOKI_GPU_ADAPTER=__no_such_adapter__`): resident-eviction parity f16/int8 on 2 slots,
    streamed parity f16/int8 on 2 slots, multi-chunk prefill + verify + rewind parity and capacity
    boundary (including streamed verify), paged/non-paged snapshot byte equality and cross-restore
    f16/int8 with tight pool, and hybrid suffix parity through `forward_from_hidden` with a
    streamed pool. Every logits comparison is bitwise (`to_bits()`).
  - 2 engine tests for paging option validation and rejection of CPU/`--gpu-layers 0` paging
    (including `Device::Auto` with zero GPU layers).
  - 1 CLI parse/validation test for `--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib` (before and
    after `serve`, defaults, range/zero rejection).
- `cargo build --release -p loki-cli` and `cargo build --release -p loki-engine --examples`:
  succeed.

### Non-paged regression and resident parity

Qwen2.5-0.5B-Instruct Q4_K_M, verdicts compared against the master `5f6ae77` release binary:

- Non-paged f16 short prompt (`The capital of France is`, 16 greedy tokens) and int8 64-token
  prompt output are byte-identical to baseline
  (` Paris. It is the largest city in Europe and the second largest in the world`; int8 64-token
  text identical).
- `bench --max-tokens 64 --ctx-size 512 --runs 3 --json` f16 tok/s runs: baseline 110.0 / 171.5 /
  183.3; new non-paged 109.0 / 173.9 / 179.7; paged resident (`--kv-page-dir --kv-pool-mib 16`)
  107.8 / 167.1 / 179.1 — all within run-to-run noise (first run is cold). int8 non-paged
  93.7 / 156.7 / 172.7 vs paged resident 95.9 / 162.2 / 170.6.
- Resident paging (`--kv-pool-mib 16`, clamped to 96 pages = 6 MiB f16 or 3456 KiB int8) matches
  baseline byte-for-byte for raw f16/int8 64-token completions and chat
  (`What is the capital of France?` → `The capital of France is Paris.`, f16 and int8).
- `--speculative prompt` under paging (f16, 64 tokens) produces output identical to
  `--speculative off` under paging and to baseline (`spec: 1 rounds, 1/6 drafts accepted`).

### 6-slot eviction server and persistence

Qwen2.5-0.5B f16, `serve --max-concurrency 6 --ctx-size 1024 --kv-page-dir ... --kv-pool-mib 8`
(pool 128 pages = 8 MiB; logical 1152 pages = 72 MiB), six concurrent distinct prompts × 24 greedy
tokens with `ignore_eos`:

- All six responses are byte-identical to the non-paged baseline server (tokens and content).
- `/props` `kv_paging` after the batch:
  `pool_pages 128, logical_pages 1152, pages_resident 128, page_hits 0, page_loads 3600,
  evictions 3472, writebacks 3456, bytes_read 226492416, bytes_written 226492416,
  streamed_layer_submits 0, table_updates 3600`.
- Repeating the first prompt hits the slot prompt cache (`tokens_cached: 4`, identical text; stats
  delta `page_hits 600`, no new loads because pages were still resident).
- Manual `POST /slots/0?action=save` on a paged slot saved 28 tokens / 344,256 bytes; `erase`
  cleared `/slots` cached count to 0; `restore` returned `tokens: 28` and restored the cached
  prefix (28); the next request reported `tokens_cached: 4` with identical content, and stats delta
  showed 24 lazy disk page loads (1,572,864 bytes read).
- Restarting a fresh paged server with the same `--prompt-cache-dir` restored slot 0 (28 cached
  tokens) at startup; the first request after restart reported `tokens_cached: 4`, identical
  content, and 24 disk page loads (1,572,864 bytes read). The auto snapshot file was
  344,256 bytes.

### Streamed mode (context / working set larger than pool)

Each streamed server used a single request with `ignore_eos: true`, 64 greedy tokens, prompt
`The capital of France is`, compared against a non-paged baseline server (same model/KV type):

| Case | Effective pages / pool | Baseline ms/tok (tok/s) | Streamed ms/tok (tok/s) | bytes read / written | submits / loads / evictions / writebacks | Output |
|---|---|---:|---:|---:|---|---|
| Qwen2.5 f16, page 64 KiB, pool 1 MiB (16 pages), logical 96 | 16 × 64 KiB | 8.64 (115.8) | 19.24 (52.0) | 99,090,432 / 99,614,720 B (94.5 / 95.0 MiB) | 1536 / 1536 / 1520 / 1520 | identical |
| Qwen2.5 int8, page target 128 KiB → effective 68 KiB (P=256), pool 1 MiB (15 pages), logical 48 | 15 × 68 KiB (1020 KiB) | 10.85 (92.1) | 18.79 (53.2) | 105,283,584 / 105,910,272 B (100.4 / 101.0 MiB) | 1536 / 1536 / 1521 / 1521 | identical |
| Qwen3 f16, page 64 KiB, pool 4 MiB (64 pages), logical 896 | 64 × 64 KiB | 8.76 (114.2) | 21.61 (46.3) | 235,470,848 / 68,878,336 B (224.6 / 65.7 MiB) | 1008 / 3733 / 3669 / 1051 | identical |

Notes:

- Qwen2.5 with a pool smaller than 24 layer-pages streams every layer of every step
  (`page_hits 0`): each layer's page is evicted before its next use, so the expensive path is
  honest per-layer reload/write-back. The bytes above are actual disk transfers; the mode is
  slower than the non-paged baseline and is intended for memory-constrained contexts, not speed.
- Qwen3 f16 at pool 4 MiB is resident while the active pages fit (early positions) and switches to
  streamed submits once the active set exceeds 64 pages (`streamed_layer_submits = 1008 = 36
  tokens × 28 layers`, with 1195 page hits while resident pages were reused).
- Qwen3 int8 with the default 64 KiB page target and `--kv-pool-mib 1` fails validation because
  `pages_per_layer = 32 > 28` pages in 1 MiB; with `--kv-pool-mib 2` (56 × 36 KiB) a 64-token
  streamed run was token-identical to baseline (41.5 tok/s decode).
- Page-boundary and hybrid checks: Qwen2.5 f16 with `--kv-page-kib 8 --kv-pool-mib 2` (256 pages of
  8 KiB, P=16) crossing page boundaries matched baseline for 64 tokens (96.2 tok/s decode); a
  streamed hybrid run (`--gpu-layers 8 --kv-pool-mib 1 --kv-page-kib 256`, 4 pages of 256 KiB)
  matched baseline, as did resident hybrid `--gpu-layers 8 --kv-pool-mib 4`; hybrid
  `--speculative prompt` matched both `off` and baseline.

### Post-merge audit-fix interactions (master `60c9646`)

After merging master `60c9646` (audit fixes for streaming snapshots, `SlotOpGuard`, autosave
skip/reconcile, uniform-alignment fallback, grammar schema caps, canonical `logit_bias` keys,
Unicode-scalar completion `text_offset`, LRU `storageBarrier`, and `open_with_limits`) into
`feat/paged-kv`, the release binary was re-verified on the RTX 4080 (Vulkan):

- CLI parity: non-paged f16, resident paged pool 16, streamed paged pool 1, hybrid `--gpu-layers
  8` paged, hybrid baseline vs paged, and int8 resident paged all produced
  ` Paris. It is the largest city in Europe and the second largest in the world` identically to
  the baseline binary (16 greedy tokens).
- 6-slot eviction server (`--max-concurrency 6 --ctx-size 1024 --kv-pool-mib 8`, 6 concurrent
  distinct prompts x 16 tokens): all outputs identical to the non-paged baseline server; `/props`
  `kv_paging`: `evictions 2176`, `page_loads 2304`, `writebacks 2176`, `bytes_read 141557760`,
  `bytes_written 142606336`.
- Streamed quick server (Qwen2.5 f16 ctx 512, `--kv-pool-mib 1`, 16 tokens): output identical to
  baseline; delta `streamed_layer_submits 384`, `page_loads 384`, `evictions 368`, `writebacks
  368`, `bytes_read 23592960`, `bytes_written 24117248`.
- Audit interactions under resident paged serve (`--kv-pool-mib 16 --prompt-cache-dir ...
  --slot-save-path ...`): first request wrote a 245,920-byte auto snapshot; an identical repeat
  returned `tokens_cached: 4` with identical text and left the auto file's SHA-256, mtime and size
  unchanged (autosave skipped); restarting restored slot 0 with 20 cached tokens and the first
  request returned `tokens_cached: 4` with identical output and lazy-loaded 24 pages (1,572,864
  bytes read); manual `/slots` save (20 tokens, 245,920 bytes; `payload_bytes` 245,840), erase
  (cached 0) and restore (cached 20) worked, and the continuation returned `tokens_cached: 4`
  with identical output, 24 lazy page loads and reconciled the auto-persist file.
- API/grammar fixes: `logit_bias {"01":100}` returned 400 (`canonical decimal token id without
  leading zeros`), canonical `{"19846":100}` returned 200; a 100 KB `json_schema` property name
  returned 400 and `/health` stayed 200; a valid JSON schema request returned 200 with
  `finish_reason: "stop"`; non-ASCII `/v1/completions` with `logprobs: 1, echo: true` returned
  200 with character `text_offset`s; `/props` kept existing fields and `kv_paging`.
- Paged GPU tests under `LOKI_GPU_ADAPTER=__no_such_adapter__`: 5/5 passed with the skip
  messages.

## Deviations from `docs/PAGED_KV_DESIGN.md`

- Residency uses the host-authoritative `KvPageManager` LRU rather than `GpuLru`; `StagingRing`
  and `loki-io` `AlignedFile`/`IoBatch`/`IoLink` are reused for upload/download and disk I/O.
- Freshly allocated, never-written pages (`disk_valid == false`) are treated as blank and skip the
  disk read; only disk-backed missing pages are read+uploaded.
- `mark_dirty_range(slot, layer, start_pos, end_pos)` treats `end_pos` as inclusive.
- `KvPagingRequest` has an internal `pool_pages: Option<u32>` exact override for tests; engine
  configuration uses `pool_mib`. The effective pool is clamped to `logical_pages`.
- `PagedKv::new` receives both the solo and batch pipeline layouts so paged batch kernels can share
  the existing bind-group layouts; container file creation happens after GPU resources are built
  and removes files if manager initialization fails; `Drop` drops the manager (closing `IoLink`
  workers and file handles) before removing container files unless `LOKI_KEEP_KV_PAGES=1`.
- Paged batch operations reuse `BatchStepKind::{Kv, Attn}` with a `paged_kv` flag and a
  `BatchBgKey::PagedKv` bind-group key; paged attention backends still iterate the existing batch
  op slots.
- Download readback is chunked at most 16 pages per mapped buffer; uploads use the existing
  16-slot staging ring, submitting in chunks and waiting on acquisition as needed.
- Startup labels show the effective pool (clamped) and use KiB when a pool size is not an exact
  MiB multiple.

## Limitations and deferred work

- **No continuous-batching / MD coordinator in paged mode.** `try_enable_md` returns early, so
  concurrent paged slots do not coalesce decode rows into one multi-row pass; they serialize their
  per-step paged submits on the host mutex. Non-paged MD/batching is unchanged.
- **No CPU KV paging.** `--device cpu` and `--gpu-layers 0` with paging error; `--device auto` with
  paging fails rather than falling back to CPU. Hybrid only pages the GPU suffix layers.
- **No tiled sub-layer streaming.** Residency and streaming are per whole layer-pages; when a
  layer's active pages exceed the pool the implementation falls back to per-layer submits and
  may reload/write back every layer each token (honest numbers above), not an attention tiling
  scheme that streams sub-page tiles on demand.
- **I/O is host-mediated and synchronous within the step.** Uploads wait on staging slots and use
  blocking `StagingRing` lifetimes; write-backs copy to a readback buffer and `poll(Wait)` before
  disk writes. There is no GPU-initiated NVMe path or overlapped prefetch thread in the KV paging
  path (the separate `page_cache` overlapped pipeline is not wired into inference).
- **Disk container is residency scratch, not a persistent cache across restarts.** Container files
  are unique per process/fingerprint and removed on drop (unless `LOKI_KEEP_KV_PAGES=1`).
  Persistence across restarts uses prompt-cache/slot snapshots (`LOKI_PROMPT_CACHE_DIR`,
  `/slots`), which restore canonical KV rows into fresh pages at startup/first use.
- **Planner accounting.** `--gpu-layers auto` plans per-slot logical KV bytes, not the paged pool;
  use explicit `--gpu-layers N` and `--kv-pool-mib` for paged sizing.
- **Page size is a power-of-two position count target.** `--kv-page-kib` is the target useful byte
  budget; the actual `page_bytes` is rounded to 4 KiB and `P` is a power of two (e.g. 128 KiB
  target int8 on Qwen2.5 gives 68 KiB pages at P=256). Pool page count is
  `floor(pool_mib * MiB / page_bytes)`, so a 1 MiB pool can hold fewer pages than the nominal size.
- **Stats are only on `/props` `kv_paging` (and `Engine::kv_paging_stats`).** No Prometheus
  `/metrics` series were added for paging counters. Stats do not include `page_bytes`; the startup
  label reports page/pool sizing.
- **Failure handling.** Disk I/O errors are retryable and leave the directory untouched; GPU
  upload/table failures poison the manager for the process lifetime (documented above). There is
  no checkpoint/compaction/encryption/compression of container files.
- Paged mode was verified with real models on full GPU and hybrid suffix, f16/int8, speculative
  `prompt`, prompt-cache save/restore/restart; draft-model speculation under paging and hybrid
  snapshot/restore on real models use the same paged verify/snapshot primitives but were not
  separately benchmarked in the matrix above.
