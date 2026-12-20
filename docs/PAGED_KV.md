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

`LOKI_KV_PAGE_IO` is an environment-only engine selector (no CLI flag): `auto` (default; 4 KiB
pages use `IoLink`, 16/64 KiB pages use multi-block `OverlappedFile`), `iolink`, `iocp`/
`overlapped`, or `sync`/`sync_fallback`/`sync-fallback`/`fallback`; any other non-empty value
fails container creation with a `KvPaging` error. The selected engine is reported as
`KvPagingStats.io_engine` (`iolink`, `iocp`, or `sync-multiblock`; `block` in tests).

`EngineOptions` adds `kv_page_dir: Option<PathBuf>`, `kv_pool_mib: Option<u64>`,
`kv_page_kib: Option<u32>` (defaults `None`). Errors are returned as `EngineError::KvPaging`.
`Engine::kv_paging_stats() -> Option<KvPagingStats>` returns a non-blocking, last-committed
statistics snapshot (including `poisoned` / `last_error` state) when paging is enabled.
`GET /props` includes `"kv_paging": {...}` only for a paged engine.

Validation at load:

- `--kv-pool-mib` or `--kv-page-kib` without `--kv-page-dir` is rejected.
- `--kv-page-dir` with `--device cpu` or `--gpu-layers 0` is rejected (CPU KV paging is not
  implemented). `--device auto` does **not** silently fall back to CPU when paging was requested.
- `--gpu-layers auto` with `--kv-page-dir` is rejected with a clear `KvPaging` error directing to
  `--gpu-layers all` (full GPU KV limited by `--kv-pool-mib`) or an explicit fixed layer count
  for hybrid suffix paging. The GPU-layer planner sizes logical full-capacity KV (and hybrid
  would allocate a full-capacity CPU prefix KV), which defeats paging; it is not silently mapped
  to `all`. Fixed `--gpu-layers N` (hybrid) and `all` remain supported.
- `--kv-pool-mib 0` and `--kv-page-kib` outside `4..=16384` are rejected at CLI parse time
  (engine validation repeats the page-size check).
- The requested pool must hold at least `pages_per_layer` pages of the computed page size, and the
  pool, page table, and staging/readback buffers must fit `max_buffer_size` /
  `max_storage_buffer_binding_size`; pool word addressing must fit `u32`. Otherwise loading fails
  with a `KvPaging` error (for example Qwen3 0.6B int8 with 64 KiB target pages needs 32 pages per
  layer; `--kv-pool-mib 1` holds only 28 and is rejected with a message to raise `--kv-pool-mib`).
- **Logical (non-paged) KV buffer limits are not applied in paged mode.** Paged mode never
  allocates the logical `kv_bytes` / `kv_words` buffer, so the non-paged checks against 32-bit word
  addressing, 64 GiB, and `max_buffer_size` are skipped when `--kv-page-dir` is active; only the
  pool/table/aux buffers and the activation scratch are validated. Non-paged mode keeps those
  limits unchanged.
- The effective pool is `min(requested_pages, logical_pages)`: asking for more than the full
  logical KV clamps to all logical pages. Auxiliary GPU buffers use a **1 MiB budget per class**:
  `staging_slots = min(16, max(1, 1 MiB / page_bytes))` and
  `readback_pages = min(16, max(1, 1 MiB / page_bytes), effective_pool_pages, max_buffer_size /
  page_bytes)`. For 64 KiB pages this is 16 + 16 slots (2 MiB total overhead); for 16 MiB pages it
  is 1 + 1 (32 MiB total overhead) instead of up to 512 MiB. The startup label reports the effective
  pool and auxiliary overhead, e.g.
  `gpu: NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu), paged kv 96 pages x 64 KiB (6 MiB pool + 2 MiB staging/readback, dir ...)`
  or, for non-MiB-aligned sizes,
  `paged kv 15 pages x 68 KiB (1020 KiB pool + 2040 KiB staging/readback, dir ...)`.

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
`loki-kvpages-<fingerprint>-<pid>-<seq>.bin` / `.meta`; the `.meta` header records fingerprint,
slot count, GPU layer count, capacity, and pool pages but is **diagnostic only** — containers are
process-local scratch files and are not reopened or validated from the meta header. Pages are
written and read through the engine selected by `KvContainer`:
- `LOKI_KV_PAGE_IO=auto` (default): 4 KiB logical pages (`K = blocks_per_page == 1`) use the
  single-block `IoLink`/`IoBatch` worker pipeline (the previous container path: `K` 4 KiB
  requests per page through a 32-worker `IoLink`, preserving 4 KiB read/write throughput);
  pages of 2+ blocks (`K >= 2`, e.g. 16/64 KiB) use `OverlappedFile` - one multi-block operation
  of `K` blocks per page (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` + IOCP on Windows,
  synchronous `AlignedFile` fallback on non-Windows or setup failure).
- `LOKI_KV_PAGE_IO=iolink` forces `IoLink` for any page size (including write-heavy 16 KiB
  workloads); `iocp`/`overlapped` forces multi-block `OverlappedFile` (with fallback);
  `sync`/`sync_fallback`/`sync-fallback`/`fallback` forces synchronous multi-block
  `OverlappedFile` (`OverlappedEngine::SyncFallback`). Unset/empty means `auto`; any other
  non-empty value fails container creation with a clear `invalid LOKI_KV_PAGE_IO value '...'`
  `KvPaging` error before touching files.
For multi-block `OverlappedFile`, a `read_pages`/`write_pages` batch submits all pages of a chunk
(up to `max(1, 512 / K)` pages = at most 512 4 KiB blocks = 2 MiB of in-flight page data) in one
`OverlappedFile::submit` call and waits, so every page of the batch is in flight concurrently on
Windows. Exact-page `AlignedBuffer`s move through the overlapped request/completion and are
restored in place before returning (no bounce copy; `read_one` and oversized `> K`-block buffers
use an exact-page staging buffer; a missing or wrong-size completion is replaced with a fresh
exact-page buffer and reported as an error, so manager scratch never keeps an empty buffer).
`IoLink` keeps `K` single-block requests per batch through its worker pool and copies 4 KiB blocks
into/out of page buffers. The selected engine is reported in `KvPagingStats.io_engine`
(`"iolink"`, `"iocp"`, or `"sync-multiblock"`; `"block"` for the in-memory/fault `BlockBackend`
test seam) via `Engine::kv_paging_stats()` and `/props` `kv_paging.io_engine`. Partial page writes
before a failed page are possible, but the residency directory/table are committed only after the
container call returns `Ok`. See [`NATIVE_IO.md`](NATIVE_IO.md) and §"Native multi-block / IOCP
container" below. See [`NATIVE_IO.md`](NATIVE_IO.md) and §"Native multi-block / IOCP container" below.
**The `.bin` container is preallocated for the full logical KV:
`logical_pages * page_bytes` = all slots x GPU layers x `ceil(capacity / P)` x `page_bytes`,
regardless of `--kv-pool-mib`.** Paging bounds GPU residency only; it does not shrink disk
scratch. `--kv-page-dir` must have that much free disk space (for example 6 slots x 24 layers x
512/128 pages x 64 KiB = 72 MiB for Qwen2.5 f16 ctx 512, or proportionally more for huge contexts).
Container create failures remove both `.bin` and `.meta` (including partial files) and report the
required byte count + GiB, container path, and a `--kv-page-dir` free-space hint. Container files
are cleaned up on failure/drop, unless `LOKI_KEEP_KV_PAGES=1` is set (debugging).

## Residency, dirty tracking, and write-back

`KvPageManager` is host-authoritative (it does not use `GpuLru` for this path). It keeps:

- `page_slot[logical]` / `slot_page[physical]` directories (`u32::MAX` sentinel),
- an intrusive LRU list over resident logical pages,
- `dirty` bits and `disk_valid` bits per logical page,
- a free-slot stack (`free_slots`) for O(1) physical-slot allocation,
- a per-`(slot, gpu_layer)` contiguous resident-prefix count (`resident_prefix`) so fully-resident
  layers take an O(1) all-hit fast path without scanning the directory or free list,
- reused scratch vectors and host page buffers (`EnsureScratch`) so steady-state `ensure_layer`
  calls avoid per-call allocations.

`ensure_layer(io, slot, layer, last_pos)` makes all pages for positions `0..=last_pos` of that
`(slot, layer)` resident:

- Resident pages are touched in LRU and counted in `page_hits`.
- A missing page that was never written (`disk_valid == false`) is allocated **without any disk
  I/O**. Its physical pool slot may contain stale bytes: fresh allocations are not zeroed, and
  every position later read is overwritten by the KV-store kernel before attention reads it.
  `page_loads` counts the fresh admission; `bytes_read` does not increase.
- A missing page with `disk_valid == true` is read from the disk container into a staging slot,
  uploaded to the GPU pool via `StagingRing`, and counted in `page_loads` / `bytes_read`.
- If the pool is full, the LRU page is evicted. If it is **dirty** it is downloaded from GPU memory
  (copy to readback buffer, guarded by an RAII unmap, mapped after `poll(Wait)`), written to the
  container, and counted in `writebacks` / `bytes_written`; a completed write-back sets
  `disk_valid = true`. **Clean evictions never write disk and preserve the prior `disk_valid`
  state** (a clean never-written page stays `disk_valid = false`; a clean page with a valid disk
  copy stays `disk_valid = true`). Evictions count every displaced page.

`mark_dirty_range(slot, layer, start_pos, end_pos)` marks pages covering the inclusive position
range dirty after the compute that writes them. Page-table entries that change are written with
`queue.write_buffer` (only changed entries; contiguous runs batched); `table_updates` counts
entries written.

Failure and poisoning contract:

- During `ensure_layer`, container read/write-back, victim download, and upload/table I/O happen
  before the directory/table commit. Disk read/write-back/download errors leave the residency
  directory and table untouched and retryable; a write-back failure keeps the dirty victim
  resident/dirty for the next retry (tested), and a partial multi-page container write may have
  written some pages but never commits the directory/table. A failed container read may leave the
  manager's scratch page buffers partially overwritten, but they are only uploaded on a retry
  whose container read succeeded. A failed GPU upload or table update poisons the manager
  (`poisoned` / `last_error`) without committing the directory.
- Restore differs: validation errors (bad slot/rows/payload size) happen before any mutation and
  leave the slot untouched. Once restore begins (`begin_restore`), the slot's resident pages are
  invalidated; any container write or later failure invalidates the slot's pages and `disk_valid`
  flags and returns an error with `slot_invalidated = true`, so the runner resets `pos` to 0 and
  the engine clears the slot's cached tokens and persisted tracking (the next request does a full
  prefill; the slot remains usable).
- A poisoned manager fails all later paged operations with the stored error until the engine is
  restarted. `KvPagingStats` surfaces `poisoned: bool` and `last_error: Option<String>`. A panic
  unwinding through `PagedLock` poisons the manager in its `Drop` guard; a poisoned `PagedKv` I/O
  mutex is detected through `TryLockError::Poisoned` / `LockResult::Err` on `stats()`/`lock()`,
  which also mark the manager poisoned and publish the error to the stats cache.

Locking scope:

- Decode/prefill/verify holds the `PagedKv` I/O mutex across `ensure_layer + mark_dirty_range +
  encode + queue.submit` for the step (resident: whole layer stack; streamed: all per-layer submits
  of the step). This keeps residency transitions and queue ordering linear: no other thread can
  overwrite or evict pages whose addresses a pending compute command buffer references.
- Snapshot and restore acquire/release the mutex once per layer: each layer's ensure/download or
  writeback/write runs under the lock, then the lock is released before the next layer. The slot is
  reserved busy by the engine, so its data stays stable; other slots can interleave between layers.
- `/props` and `Engine::kv_paging_stats()` are non-blocking: `PagedKv::stats()` uses `try_lock` on
  the I/O mutex and falls back to a cached last-committed `KvPagingStats` snapshot maintained under
  a tiny separate lock (updated after each paged operation/layer submit and on guard release). It
  never waits for long page I/O or a whole paged step.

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
- paged snapshot/restore (`snapshot_layer_buffers` ensures/downloads one layer at a time under a
  per-layer lock; the gathered canonical per-layer f16/int8 rows are identical to non-paged
  snapshot bytes. Restore validates the entire request before mutation, invalidates the slot,
  writes the restored page images layer by layer while releasing the lock between layers, and marks
  restored pages `disk_valid` for lazy reload. Post-validation write failures invalidate the slot
  and signal `slot_invalidated` so runner position and engine cached tokens are cleared).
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
| `page_loads` | Missing pages admitted (fresh never-written + disk-backed) |
| `evictions` | Resident pages displaced by an admission |
| `writebacks` | Dirty pages written to the container |
| `bytes_read` / `bytes_written` | Actual disk page bytes transferred (not table/graph bytes) |
| `streamed_layer_submits` | Per-layer submits issued in streamed mode |
| `table_updates` | Page-table entries written to the GPU |
| `io_engine` | Selected container disk engine: `"iolink"`, `"iocp"`, or `"sync-multiblock"` (`"block"` in tests); absent/None in older JSON (`serde(default)`) |
| `poisoned` / `last_error` | Fatal paged transport failure state and first error message |

Example resident stats (Qwen2.5-0.5B f16 ctx 512, pool 16 MiB clamped to 96 logical pages, one
5-token prompt + 64 generated tokens):

```json
{"bytes_read":0,"bytes_written":0,"evictions":0,"last_error":null,"logical_pages":96,
 "page_hits":1512,"page_loads":24,"pages_resident":24,"poisoned":false,"pool_pages":96,
 "streamed_layer_submits":0,"table_updates":24,"writebacks":0}
```

`stats()` returns the cached last-committed snapshot without blocking on page I/O; a poisoned
manager reports `poisoned: true` and `last_error` instead of hiding the failure.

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
- `cargo test --workspace`: **343 unit/integration tests passed** after merging master `60c9646`,
  the audit-hardening fixes, and the focused follow-up fixes (GGUF 70, CLI 10, tokenizer 7,
  engine 151, registry 4, server 52, loki-io 49) plus 2 `loki-io` doctests (345 test cases).
  Baseline before this feature was 295 + 2; master's audit fixes added 13 tests, this feature
  added 20 engine/CLI tests, the audit hardening added 13 tests (12 engine + 1 serve), and the
  focused follow-up adds 2 engine-crate tests (`engine_rejects_auto_gpu_layers_with_paging` in
  `generate` and `container_required_bytes_and_create_failure_context` in `kv_page`), plus
  extended mid-loop restore-failure (layer 1 after layer 0 written) and RAII readback coverage:
  - 16 `kv_page::tests` CPU tests: layout geometry/errors and canonical sizes, f16/int8
    canonical scatter/gather including tail pages, container file round-trip/bounds/mismatch
    errors, required container size math, create-failure size/path/hint context and partial-file
    cleanup (including simulated container create failure and meta-dir/backend failures),
    manager residency/LRU/write-back/reload, clean-eviction
    behavior (no write-back, `disk_valid` preserved, no disk read/upload on re-allocation),
    tight-pool streamed layer ordering, snapshot/restore round-trip and cross-manager restore,
    backend read failure atomicity and retry, upload/partial-upload/table failure poisoning, and
    mid-restore write-failure slot invalidation, plus a 250-step randomized reference parity test
    checking directory/LRU/resident-prefix/free-stack/stats/pool/disk invariants.
  - 3 `gpu_paged` CPU tests: uniform sizes and pure pool/table/aux planning (floor/clamp,
    multi-slot pool == `pages_per_layer`, pool/table/binding limit rejection, 16 MiB page aux
    budgeting: 1 staging + 1 readback slot).
  - 9 paged GPU tests (run on the RTX 4080; each prints
    `skipping paged_gpu_...: no usable wgpu adapter` and passes when
    `LOKI_GPU_ADAPTER=__no_such_adapter__`): resident-eviction parity f16/int8 on 2 slots,
    streamed parity f16/int8 on 2 slots, multi-chunk prefill + verify + rewind parity and capacity
    boundary (including streamed verify), paged/non-paged snapshot byte equality and cross-restore
    f16/int8 with tight pool, hybrid suffix parity through `forward_from_hidden` with a streamed
    pool, 16 MiB-page `PagedKv::new` staging/readback budget check, partial-tail int8/f16 snapshot
    + asymmetric `key_len != value_len` layout parity, paged restore write-failure runner position
    reset + correct recompute, and poison/non-blocking cached-stats behavior (lock-held
    `paged_stats`, panic-in-lock and raw mutex poison, Drop cleanup). Every logits comparison is
    bitwise (`to_bits()`).
  - 4 engine tests: paging option validation and rejection of CPU/`--gpu-layers 0`/`--gpu-layers
    auto` paging (including `Device::Auto` with zero GPU layers; fixed N accepted), end-to-end
    mid-loop paged restore write-failure at layer 1 through `Engine::restore_slot_from` (layer 0
    persisted to container, runner pos 0, cache cleared, `tokens_cached: 0`, recomputed output
    identical, autosave reconciled, retry restore + continuation identical).
  - 1 CLI parse/validation test for `--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib` (before and
    after `serve`, defaults, range/zero rejection).
  - 1 serve test: `/props` omits `kv_paging` for a CPU unpaged engine and includes it (with
    counters/poison fields) for a paged GPU engine, while preserving existing `/props` fields.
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
- Background autosave (`feat/async-autosave`, audit follow-up): the same `--prompt-cache-dir`
  persistence runs on the engine's `loki-autosave` worker for paged and non-paged engines alike.
  Completed requests return/Done before the worker reads the slot's KV rows or writes the file;
  the slot stays reserved (`/slots` `is_processing=true`) until the worker finishes, and paged
  snapshot/restore still locks the paged state per layer on the worker (other slots proceed between
  layers). Auto-persist files are eventually consistent: `Engine::flush_persistence()` (or engine
  drop) waits for queued autosaves, while `/v1/cache/clear` (serialized with request admission and
  run on `spawn_blocking`), manual `save`/`restore`/`erase`, and queued/in-flight autosaves
  coordinate so stale snapshots cannot overwrite cleared/restored/erased state. Manual `save` waits
  for the queued/in-flight autosave; `restore`/`erase` supersede (cancel a queued autosave, wait
  for an in-flight one), but because the worker releases the slot to the shared free list and wakes
  all waiters, a woken manual operation can still return `409 slot_busy` if another request or
  waiter claims the slot first. Manual `restore` validates the snapshot before reserving the slot
  (validation errors preserve pending autosaves); a successful restore removes the stale
  auto-persist file (so restart does not resurrect pre-restore cache), a non-invalidating backend
  restore failure requeues the canceled autosave only if no clear claimed a new epoch, and
  invalidating failures clear the slot; `clear_prompt_cache` increments a clear generation and uses
  a panic-safe clearing epoch that prevents completions during clear from re-enqueueing old-epoch
  jobs, serializes concurrent direct callers, waits for in-flight synchronous fallback writes, and
  ends the epoch atomically with its final wipe under the pool lock; a worker exit guard recovers
  reserved slots, marks the worker exited, and wakes parked waiters so worker death cannot hang
  them. See README/PORTING
  background-autosave notes, single-slot scope, and live latency numbers.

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

### Native multi-block / IOCP container (branch `feat/paged-native-io`, audit revision)

`KvContainer` (`kv_page.rs`) keeps both disk engines and selects between them:

- **Auto policy** (`LOKI_KV_PAGE_IO=auto`, the default): 4 KiB pages (`K == 1`) use the
  single-block `IoLink`/`IoBatch` worker pipeline (the previous container path, restoring the
  4 KiB read/write numbers below); pages of 2+ blocks (`K >= 2`) use multi-block `OverlappedFile`
  (native Windows IOCP `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`, synchronous `AlignedFile`
  fallback on non-Windows/setup failure). Explicit engines: `iolink`, `iocp`/`overlapped`,
  `sync`/`sync_fallback`/`sync-fallback`/`fallback`/`syncfallback`; invalid non-empty values fail
  container creation with `invalid LOKI_KV_PAGE_IO value '...'` before touching files.
  `KvContainer::create_file_with_engine(..., KvContainerEngine::{Auto,Iolink,Overlapped,SyncFallback})`
  is the explicit API; `from_backend` remains the multi-block `BlockBackend::read_at/write_at` test
  seam.
- **Multi-block `OverlappedFile`**: `read_pages`/`write_pages` move exact-page `AlignedBuffer`s
  into `OverlappedRequest`s and submit all pages of a chunk (`max(1, 512 / K)` pages = 512 blocks
  = 2 MiB) in one `OverlappedFile::submit` call, so every page is in flight concurrently on
  Windows; buffers are restored in place before returning, including on error. Missing or
  wrong-size completions are replaced with a fresh exact-page buffer (never an empty placeholder)
  and reported; the manager also validates/repairs scratch buffer block counts in
  `ensure_host_buffers` and clears scratch read/write-back buffers after a container error.
- **Observability**: `KvPagingStats.io_engine: Option<String>` (`serde(default)`) reports
  `"iolink"`, `"iocp"`, or `"sync-multiblock"` (`"block"` in tests) in
  `Engine::kv_paging_stats()` and `/props` `kv_paging.io_engine`.
- **Invariants**: request validation (length mismatch, page range, buffer too small) happens
  before any I/O, and `ensure_layer` still commits directory/LRU/stats only after container read
  + victim write-back + upload + table update succeed. Container write-back failures keep every
  dirty victim resident and dirty (retryable; including partial multi-victim write-back failure);
  failed multi-page writes may have touched some pages but never commit the directory; restore
  write failures still invalidate the slot. `KvPageIo`, `.meta` diagnostics,
  `LOKI_KEEP_KV_PAGES=1`, and page bytes (multiples of 4096) are unchanged.

**Container benchmark** (`cargo run --release -p loki-io --example paged_io_bench`): random page
order over a 128 MiB container on Gen5 `C:` (64 MiB on Gen4 `E:`), best of 2 reps; rows are
`IoLink4K` (old single-block path), `Auto(policy)` (K==1 IoLink, K>=2 OverlappedIOCP),
`SyncMultiBlock` (`OverlappedFile` `SyncFallback`), and `OverlappedIOCP` (multi-block submit with
moved page buffers). The benchmark prints the observed `is_native_iocp` state and accepts the
supported synchronous fallback (no hard IOCP assertion):

| drive | page | op | IoLink4K MiB/s, pages/s | Auto(policy) | SyncMultiBlock | OverlappedIOCP |
|---|---:|---|---:|---:|---:|---:|
| Gen5 `C:` 128 MiB | 4 KiB | read | **970.0, 248,332** | **957.4, 245,085** | 78.8, 20,172 | 522.9, 133,860 |
| | 4 KiB | write | **1,223.5, 313,216** | **1,135.6, 290,715** | 192.7, 49,331 | 177.7, 45,483 |
| | 16 KiB | read | 943.4, 60,381 | **2,041.8, 130,678** | 302.6, 19,368 | 2,031.5, 130,014 |
| | 16 KiB | write | **1,236.1, 79,110** | 818.8, 52,405 | 750.8, 48,053 | 811.9, 51,961 |
| | 64 KiB | read | 1,049.8, 16,797 | **5,624.4, 89,991** | 961.2, 15,380 | 5,993.1, 95,889 |
| | 64 KiB | write | 1,355.7, 21,692 | **3,445.7, 55,132** | 2,618.8, 41,901 | 3,418.4, 54,694 |
| Gen4 `E:` 64 MiB | 4 KiB | read | **823.7, 210,871** | **796.0, 203,775** | 63.6, 16,293 | 538.9, 137,970 |
| | 4 KiB | write | **1,326.1, 339,489** | **1,190.5, 304,778** | 197.2, 50,473 | 192.4, 49,266 |
| | 16 KiB | read | 774.0, 49,535 | **1,935.7, 123,882** | 137.5, 8,801 | 1,877.8, 120,177 |
| | 16 KiB | write | **1,295.4, 82,907** | 655.6, 41,959 | 665.0, 42,562 | 661.4, 42,331 |
| | 64 KiB | read | 652.8, 10,445 | **2,936.0, 46,975** | 579.1, 9,265 | 2,959.2, 47,346 |
| | 64 KiB | write | 1,427.0, 22,832 | **3,432.9, 54,927** | 2,082.9, 33,327 | 3,554.5, 56,872 |

Honest regressions and limits: Auto restores the old 32-worker `IoLink` path for 4 KiB pages
(957/1,136 MiB/s read/write on Gen5 vs 523/178 MiB/s for forced multi-block IOCP; the small
IoLink vs Auto differences in the table are run-to-run noise, Auto delegates to the same
IoLink code). 16 KiB Auto uses IOCP: reads win 2.2x (943 -> 2,041 MiB/s on Gen5, 2.5x on Gen4),
but **16 KiB writes regress 1.5x-2.0x** vs the old worker pool (1,236 -> 819 MiB/s Gen5,
1,295 -> 656 MiB/s Gen4) - use `LOKI_KV_PAGE_IO=iolink` for write-heavy 16 KiB workloads. 64 KiB
reads/writes are large multi-block IOCP wins (5.4x/2.5x Gen5, 4.5x/2.4x Gen4). The synchronous
multi-block fallback (`sync`) beats the old path only at 64 KiB (fewer syscalls); it exists for
portability and forced mode, not peak throughput. Caller-poll IOCP remains single-thread
syscall-bound for `K == 1`; the separate `page_cache` overlapped prefetch pipeline is still not
wired into inference.

**Live RTX 4080 / Gen5 verification** (release, Qwen2.5-0.5B-Instruct Q4_K_M f16, 32/64 greedy
tokens, `ctx 512`, page dirs under `%TEMP%` on `C:`):

- **Parity**: baseline master `loki.exe` vs new non-paged, resident paged (`--kv-pool-mib 16`,
  clamped to 96 pages = 6 MiB), streamed paged (`--kv-pool-mib 1`), 16 KiB paged
  (`--kv-page-kib 16`, pool 2 MiB), 4 KiB paged (`--kv-page-kib 4`, pool 2 MiB), 16 KiB streamed
  (pool 1 MiB), and `LOKI_KV_PAGE_IO=sync` all produced byte-identical 32-token output (SHA-256
  `0668393e...59c30`, 296 bytes, prefix ` Paris. It is the largest city in Europe and the second
  largest in the world.`). The audit revision was re-checked against the same baseline: 4 KiB
  resident (`--kv-page-kib 4 --kv-pool-mib 1`, Auto -> `iolink`) and 64 KiB streamed
  (`--kv-pool-mib 1`, Auto -> `iocp`) 32-token outputs are identical (`0668393e...59c30`); 4 KiB
  streamed (`--kv-page-kib 4 --kv-pool-mib 1 --max-tokens 128`: 17 pages/layer x 24 layers > 256
  pool pages) is identical to the baseline 128-token output (`70c1c591...b58f156`); forced
  `LOKI_KV_PAGE_IO=iolink` and `sync_fallback` are identical; `LOKI_KV_PAGE_IO=bogus` exits 1
  with `invalid LOKI_KV_PAGE_IO value 'bogus'`. Live `/props` `kv_paging.io_engine` reported
  `iolink` (4 KiB Auto), `iocp` (64 KiB Auto), `sync-multiblock` (`sync_fallback`), and `iolink`
  (forced `iolink` on 64 KiB).
- **Dense/non-paged regression**: `bench --max-tokens 64 --ctx-size 512 --runs 5 --json` median
  baseline 223.4 tok/s (runs 211.5/223.0/227.0/227.6/223.4) vs new 233.8 tok/s
  (180.6 cold/233.8/237.3/237.2/231.8) — within run-to-run noise (first run in each process is
  cold). Resident paged pool 16: baseline median 236.1 tok/s vs new 232.3 tok/s (-1.6%, within
  noise).
- **Streamed** (`--kv-pool-mib 1`, 16 pages of 64 KiB, 64-token bench, 3 runs, clean host window):
  baseline median 93.9 tok/s / 681.3 ms decode (10.65 ms/token; runs 95.6/93.9/89.6) vs new median
  **119.8 tok/s / 534.3 ms decode (8.35 ms/token; runs 90.4 cold/119.8/120.4)** — **+27.5%
  throughput, -21.6% ms/token**; `LOKI_KV_PAGE_IO=sync` multi-block fallback measured 118.4 tok/s
  median (540.6 ms = 8.45 ms/token; 119.8/118.4/115.1). Later reruns while other workloads were
  active on the shared workstation showed large host-load outliers for both old and new binaries,
  so this clean paired window is reported.
- **6-slot eviction server** (`--max-concurrency 6 --ctx-size 1024 --kv-page-dir ... --kv-pool-mib 8`,
  6 concurrent distinct prompts x 16 greedy tokens): all outputs identical to the baseline
  non-paged and baseline paged servers; `/props` `kv_paging` identical to baseline paged:
  `evictions 2176, page_loads 2304, writebacks 2176, bytes_read 141557760, bytes_written 142606336,
  table_updates 2304, pages_resident 128, pool_pages 128, logical_pages 1152`. Batch wall time:
  baseline non-paged 522 ms, baseline paged 1567 ms, new paged 1246 ms (~20% faster than old paged
  in that run).
- **Snapshot / auto-persist / restart**: auto file 245,920 bytes (`...-slot-0.lokikv`); cached
  tokens 0 -> 4 -> 4 with identical text and unchanged auto-file SHA-256/size/mtime on repeat;
  `POST /slots/0?action=save` saved 20 tokens / 245,920 bytes (payload 245,840), `erase` cleared
  cached count to 0, `restore` returned 20 tokens, next request reported `tokens_cached 4`,
  identical text, and lazily read 1,572,864 bytes (24 pages); restarting with the same
  `--prompt-cache-dir` restored slot 0 with 20 cached tokens and the first request reported
  `tokens_cached 4`, identical text, 1,572,864 bytes read.
- **`LOKI_KEEP_KV_PAGES=1`**: leaves the 6,291,456-byte `.bin` (96 x 64 KiB) and 92-byte `.meta`
  (`LOKI-KVP` magic, version 1) in place after process exit; normal drop removes them.
- **Tests** (counts at paged-KV verification; current after Phase 2C-2 Scope A + batch-3 merge and
  follow-ups: 592 unit/integration + 2 doctests = 594, engine 363 passed + 1 ignored, RTX 4080
  zero skips, no-adapter 95 skip lines):
  workspace **565
  passed + 2 `loki-io` doctests (2 ignored helpers)** — engine 336
  (incl. 29 `kv_page` tests: the 24 prior tests plus 5 audit tests covering 36 KiB/68 KiB
  non-divisor-K round-trips across all file engines, `io_engine` stats/serde + Auto engine
  reporting, missing/wrong-size overlapped completions replaced with valid exact-page buffers,
  `ensure_host_buffers` scratch repair, and two-dirty-victim partial write-back failure/retry;
  the prior `LOKI_KV_PAGE_IO` parsing test now covers `iolink`, `iocp`/`overlapped`, `sync`/
  `sync_fallback`/aliases, invalid values and the Auto policy; plus 34 background-autosave engine
  tests and updated paged restore expectations), GGUF 75 (incl. 1 ignored
  microbenchmark), CLI 13, tokenizer 7, registry 4, serve 56, `loki-io` 74. All 9 `paged_gpu`
  tests pass on the RTX 4080 with zero skips; with
  `LOKI_GPU_ADAPTER=__no_such_adapter__` 9/9 pass with `skipping paged_gpu_...: no usable wgpu
  adapter` (and the engine paged restore test passes with its skip message). `cargo fmt --all --
  --check`, `cargo check --workspace --all-targets` (zero warnings), release builds of `loki-cli`,
  `loki-engine --features fixtures --examples`, and `loki-io --examples` all succeed.

### Audit hardening (post-merge fixes)

Independent audit fixes were applied and verified on top of the merged tree:

- **H1 logical-limit gating:** paged mode skips the non-paged logical KV buffer checks (32-bit
  words / 64 GiB / `max_buffer_size`) and relies on `plan_paged_kv` for pool/table/aux limits;
  regression test covers logical KV > `max_buffer_size` (and >64 GiB / >u32 words) accepted with
  paging and rejected without. Pool floor/clamp, multi-slot `pool == pages_per_layer`, and
  pool/table/binding rejection are covered by planning tests.
- **H2 restore failure consistency:** paged restore validates before mutation; mid-restore write
  failure invalidates the slot, resets runner `pos` to 0, and clears engine cached tokens/persisted
  tracking so the next request full-prefills correctly (manager, GPU-runner and engine-level
  fault-injection tests; `restore_slot_from` docs updated).
- **M1 clean eviction:** clean evictions preserve prior `disk_valid` (never-written stay false, no
  bytes_read/upload on re-allocation; only completed dirty write-backs set true), with unit tests.
- **M2 poisoning/readback safety:** `PagedLock::Drop` poisons the manager on unwind, `lock()`/
  `stats()` detect poisoned mutexes and surface `poisoned`/`last_error` in `KvPagingStats`/`/props`;
  readback uses an RAII unmap guard; `fail_table`/partial-upload failure tests and lock-poison GPU
  tests are included.
- **M3 manager efficiency:** O(1) free-slot stack, per-layer resident-prefix all-hit fast path, and
  reused scratch buffers/host pages; randomized reference parity checks directory/LRU/prefix/free
  stack/stats/content.
- **M4 auxiliary budget:** staging/readback slots derive from a 1 MiB budget per class capped at
  16 (64 KiB pages: 16+16 = 2 MiB; 16 MiB pages: 1+1 = 32 MiB); startup label shows pool + aux;
  plan and live GPU 16 MiB-page tests pass.
- **M5 concurrency/non-blocking stats:** snapshot and restore acquire the paged lock per layer;
  `/props`/`Engine::kv_paging_stats()` use cached non-blocking stats including poison state. Live
  streamed server test during a 96-token streamed request returned `/props` in avg 4.0 ms / max
  19.2 ms (`streamed_layer_submits 2304`). Remaining scope: forward/prefill/verify still hold the
  paged lock across one step.
- **L1/L2:** container create failure removes both data/meta paths (tested); docs/comments updated
  for stale-byte fresh pages, restore-failure slot invalidation, diagnostic `.meta`, aux budgets,
  cached stats/poison fields, and lock scope.
- **Test flake:** `coord_converges_from_inflight_solo_peer` now uses a start barrier, waits for the
  peer's coordinator registration, and retries a bounded number of attempts to tolerate host
  preemption without changing production coordinator behavior.

### Focused follow-up review fixes

- **Auto planner under paging:** `--gpu-layers auto` + `--kv-page-dir` now fails validation before
  backend setup with guidance to `--gpu-layers all` or an explicit fixed layer count; fixed-N
  hybrid suffix paging remains supported.
- **Container preallocation:** `required_container_bytes(layout, logical_pages)` documents/computes
  `logical_pages * page_bytes`; `KvContainer::create_file` cleans both `.bin`/`.meta` on any
  create/backend/meta failure (including simulated partial container create failure) and its
  create error includes required bytes + GiB, path, and a `--kv-page-dir` free-disk-space hint.
- **Mid-loop restore failure:** GPU and engine fault-injection tests now fail on layer 1 after
  layer 0 page images were written (GPU test checks container bytes and stats/zero resident pages;
  engine test checks runner pos 0, cache/persisted clear, recompute and successful retry/continue).
- **Readback unmapping:** shared `ReadbackUnmap` RAII guard is used by paged and all non-paged GPU
  readback helpers (MD logits, KV snapshot, solo/row logits).
- **Plan errors:** page-size-above-buffer check now runs before pool validation with a
  `--kv-page-kib` hint; pool errors mention `--kv-pool-mib`/`--kv-page-kib`; unreachable readback
  limit check removed (debug-asserted).

Live post-fix measurements on the RTX 4080 (release, Qwen2.5-0.5B f16, `bench --max-tokens 64
--ctx-size 512 --runs 3 --json`): baseline 231.5 / 239.8 tok/s (median 231.5), new non-paged
152.3 / 239.3 / 234.8 (median 234.8, first run cold), resident paged 64 KiB pool 16 MiB
235.5 / 233.9 / 232.4 (median 233.9), resident paged 4 KiB page target (`--kv-page-kib 4`,
pool 16 MiB) 228.1 / 231.6 / 237.1 (median 231.6) — no regression.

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
  is reused for upload/download and `loki-io` `OverlappedFile`/`AlignedBuffer` (multi-block page
  I/O, Windows IOCP with synchronous fallback) for the disk container.
- Freshly allocated, never-written pages (`disk_valid == false`) skip disk I/O but are **not**
  zeroed/cleared; pool slots may hold stale bytes, and every position later read is written by
  the KV store first. Clean evictions preserve prior `disk_valid`; only dirty write-back sets it.
  Only disk-backed missing pages are read+uploaded.
- `mark_dirty_range(slot, layer, start_pos, end_pos)` treats `end_pos` as inclusive.
- `KvPagingRequest` has an internal `pool_pages: Option<u32>` exact override for tests; engine
  configuration uses `pool_mib`. The effective pool is clamped to `logical_pages`.
- `PagedKv::new` receives both the solo and batch pipeline layouts so paged batch kernels can share
  the existing bind-group layouts; container file creation happens after GPU resources are built
  and removes files if manager initialization fails; `Drop` drops the manager (closing the
  container backend: `OverlappedFile` handle or `IoLink` workers + `AlignedFile` handle) before
  removing container files unless `LOKI_KEEP_KV_PAGES=1`.
- Paged batch operations reuse `BatchStepKind::{Kv, Attn}` with a `paged_kv` flag and a
  `BatchBgKey::PagedKv` bind-group key; paged attention backends still iterate the existing batch
  op slots.
- Download readback and upload staging slots derive from the 1 MiB per-class auxiliary budget
  (`min(16, max(1, 1 MiB / page_bytes))`, readback further bounded by pool pages and
  `max_buffer_size`), so 64 KiB pages use 16+16 slots and 16 MiB pages use 1+1 (32 MiB overhead).
  Uploads/readback still submit in chunks and wait on acquisition as needed.
- `KvPageManager::snapshot_rows`/`restore_rows` remain test wrappers over the per-layer
  production APIs used by `PagedKv`; `PagedKv::stats` serves a cached snapshot and includes
  `poisoned`/`last_error`. Restore post-validation failures return `slot_invalidated` to reset
  runner position and clear engine cache tokens.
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
  disk writes. The disk container engine is selected by `LOKI_KV_PAGE_IO`: `auto` (default) uses
  the single-block `IoLink` pipeline for 4 KiB pages (preserving 4 KiB read/write throughput) and
  multi-block `OverlappedFile` for 16/64 KiB pages (one overlapped `K`-block request per page;
  all pages of a batch submitted together on Windows IOCP; synchronous fallback on non-Windows or
  setup failure). `iolink` forces the old pipeline for any page size (recovery option for
  16 KiB writes, which regress ~1.5-2x under caller-poll multi-block IOCP while 16 KiB reads
  improve ~2.2x); `iocp`/`overlapped` forces multi-block overlapped; `sync`/`sync_fallback`
  forces synchronous multi-block. Missing/wrong-size overlapped completions are replaced with
  fresh exact-page buffers, and the manager repairs/clears scratch page buffers after container
  errors. There is still no GPU-initiated NVMe path and no background prefetch thread overlapping
  disk I/O with GPU compute in the KV paging path; the separate `page_cache` overlapped prefetch
  pipeline is still not wired into inference.
- **Disk container is residency scratch, not a persistent cache across restarts.** Container files
  are unique per process/fingerprint and removed on failure/drop (unless `LOKI_KEEP_KV_PAGES=1`).
  They are preallocated for the full logical KV (`logical_pages * page_bytes`, independent of
  `--kv-pool-mib`), so huge logical contexts need that much free disk space on `--kv-page-dir`
  (paging reduces GPU residency, not disk scratch); create failures report required bytes/GiB,
  path, and a free-space hint. Persistence across restarts uses prompt-cache/slot snapshots
  (`LOKI_PROMPT_CACHE_DIR`, `/slots`), which restore canonical KV rows into fresh pages at
  startup/first use.
- **Planner / `--gpu-layers auto`.** `--gpu-layers auto` with paging is rejected with a clear error:
  the planner sizes logical full-capacity KV (and hybrid would allocate a full-capacity CPU
  prefix). Use `--gpu-layers all` with `--kv-pool-mib`, or an explicit fixed `--gpu-layers N` for
  hybrid suffix paging.
- **Small-page host LRU cost.** The all-hit fast path skips directory/free-list scans, but
  `ensure_layer` still touches every requested page in LRU order per layer per step. With very
  small pages (for example `--kv-page-kib 4`, where some models have P=1-8) per-token host-side
  LRU touch work grows with the number of active pages; the 64-token f16 bench at ctx 512 showed
  no regression (4 KiB median 231.6 vs 64 KiB 233.9 tok/s), but very long contexts with 4 KiB
  pages should expect host LRU-touch overhead.
- **Page size is a power-of-two position count target.** `--kv-page-kib` is the target useful byte
  budget; the actual `page_bytes` is rounded to 4 KiB and `P` is a power of two (e.g. 128 KiB
  target int8 on Qwen2.5 gives 68 KiB pages at P=256). Pool page count is
  `floor(pool_mib * MiB / page_bytes)`, so a 1 MiB pool can hold fewer pages than the nominal size.
- **Stats are only on `/props` `kv_paging` (and `Engine::kv_paging_stats`).** No Prometheus
  `/metrics` series were added for paging counters. Stats do not include `page_bytes`; the startup
  label reports page/pool sizing.
- **Failure handling.** During `ensure_layer`, disk read/write-back/download errors are retryable
  and leave the residency directory/table untouched; GPU upload/table failures or a panic through
  the paged lock poison the manager for the process lifetime (reported via `poisoned`/`last_error`
  in `/props`). A restore failure after validation starts is different: it invalidates the slot's
  pages and clears the runner position/cached tokens so the next request full-prefills. There is
  no checkpoint/compaction/encryption/compression of container files.
- **Remaining lock scope.** Forward/prefill/verify still hold the paged I/O mutex across a full
  step (including all per-layer submits in streamed mode), so concurrent slots serialize paged
  steps; snapshot/restore release the lock per layer and `/props` uses cached non-blocking stats.
  Background prompt-cache snapshots (`loki-autosave` worker) still reserve their slot busily
  (`draining`) while reading the paged rows and writing the file; other slots can proceed between
  layers, auto-persist files are eventually consistent until the worker finishes or
  `Engine::flush_persistence()` returns, and `max_slots=1` sequential requests wait for the
  draining slot (multi-slot/idle-slot workloads get the request-path win).
- Paged mode was verified with real models on full GPU and hybrid suffix, f16/int8, speculative
  `prompt`, prompt-cache save/restore/restart; draft-model speculation under paging and hybrid
  snapshot/restore on real models use the same paged verify/snapshot primitives but were not
  separately benchmarked in the matrix above.
