# Qwen4-35B-A3B (`qwen4exp`) wgpu hybrid GPU backend

Status: **hybrid GPU execution implemented** in `crates/loki-engine/src/qwen4exp/gpu.rs`
with WGSL kernels in `crates/loki-engine/src/shaders/qwen4_gemv.wgsl` and
`qwen4_ops.wgsl`. This is an explicit **hybrid** runner, not a full-GPU claim: the
dominant dense projections, batched dense GEMMs, attention / gated-delta-rule
recurrence, hyper-connections, PLE projections, GPU-side router softmax/top-k,
GPU-side indexer block selection and routed-expert GEMVs run on the GPU, while
the 14.08 GB PLE n-gram table stays in host RAM/mmap and is gathered by the CPU,
the 19.08 GiB routed experts stay in host mmap and are staged into VRAM-cache
slots/temporary active buffers on the CPU side, and a compact top-k router index
readback drives that staging. The existing CPU runner (`--device cpu`,
`crates/loki-engine/src/qwen4exp/runner.rs`) is unchanged and stays bit-identical
to the previous release ([`QWEN4EXP_CPU.md`](QWEN4EXP_CPU.md)).

**GPU-managed expert cache (default where possible).** When the adapter can bind
host-visible memory and all routed experts fit into RAM, they are copied there at load
time. Compute shaders (`qwen4_expert_cache.wgsl`) then look up the routes, fetch
missing experts over PCIe and choose the victims, so a token needs one submission and
no router readback. The descriptions of index readback, CPU staging and LRU slots below
apply to the CPU-managed path, which is used otherwise. The Q8_0/K-quant decoders were
also rewritten to unpack whole words (`qwen4_quant.wgsl`). On a card with 16 GB the
default budget is 14,580 MiB: 5,904 expert slots / 11.18 GiB next to 2.38 GiB of dense
weights and the buffers of long passes.

- **Start:** the cache is filled at load time with the experts whose router rows are
  longest, which are chosen most often.
- **Misses:** in passes of one or two tokens the expert kernels copy a missing expert
  themselves, row group by row group, while the other experts compute. In larger passes
  an expert that several tokens want is copied once before (`expert_fetch`).
- **Replacement** is least recently used per layer. Frequency-based policies were
  simulated on recorded routes and were not better.

**Long passes for prompts (default).** From 16 tokens on, a prompt is read in passes of up
to 512 tokens (`qwen4exp/gpu/many.rs`):

- `qwen4_many.wgsl` multiplies dense matrices with 128 lanes that share the unpacked
  blocks and add up in the memory the vectors were staged in.
- `qwen4_expert_places.wgsl` sorts the tokens by expert and gives each expert a place. If
  a layer wants more experts than there are places, it takes several rounds. The experts
  that the most tokens want come last, so they are still there for the next pass.
- `qwen4_experts_many.wgsl` computes one expert for all of its tokens at once.
- `qwen4_attention.wgsl` lets the eight query heads of a key head share what they load.
  Short passes split the positions among workgroups and join them afterwards.

Every layer and every round is a submission of its own, so none comes near the two seconds
after which Windows resets a driver. Short passes give the same bits however many tokens
they have. Long ones differ from them by rounding, as other batch sizes do elsewhere.

**Room for the driver.** The default budget leaves 700 MiB of what the driver offers. Loki
allocates nothing after loading, but some 5 to 30 seconds into the work the NVIDIA driver
compiles the kernels again and then holds 400 MiB more, for a moment 494. A plan that took
all memory ended 280 MiB above the budget. Windows then moved buffers into main memory,
layers took 100 to 300 times as long, and twice the driver was reset.

**Next-token prediction (default).** Block 40 of the checkpoint predicts the token after
next. `Qwen4ExpGpuRunner::speculate` forwards the last token and the guess in one pass,
chooses the best token after each on the GPU, and runs the draft block on both, so the
CPU waits once per pass. `lookahead.rs` compares the sampler's choices with the guesses
and drops wrong ones with `rewind`, which costs nothing for the tokens of the last pass.
`--speculative off` disables it; `--draft-max` limits the tokens per pass that are copied
from earlier text. Output does not depend on it.

**Dense weights.** Q8_0 matrices are repacked at load into groups of four interleaved
rows (`pack_q8_0`), and the kernels for them exist for one to eight tokens, so all tokens
of a pass share one read of the weights. Router and indexer matrices stay BF16. The
output head is stored as two planes of four bits (`split_halves`). For greedy requests
`head_upper` estimates all logits from the upper plane, `head_limits` finds the best
lower bound, and `head_refine` computes the rows exactly whose upper bound reaches it:
usually none or a few besides the winner. Guesses use the estimates only, and only of
the 65,536 lowest token ids unless recent text contains many higher ones. Requests that
sample, or need logits for another reason, get exact logits of all rows.

## Coverage (what runs where)

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| Token embedding row + 4-stream expansion | Yes | - | `embed_row_q8_0` / `embed_row_f32` write all four streams in one dispatch per token; `token_embd` stays in VRAM |
| Hyper-connection read | Yes | - | grouped RMSNorm (batched across prefill tokens), fused concatenated down+inject GEMV with row-split SiLU epilogue, fused up-GEMV + sigmoid + stream-mix kernel; no separate hc_mix or inject dispatch |
| Hyper-connection write | Yes | - | fused `hc_write_norm` updates the stack and applies the next grouped RMS norm in one dispatch per stream |
| GDN layer | Yes | - | concatenated `qkv|beta_alpha` Q8_0/f32 GEMV/GEMM, depthwise causal conv + SiLU (token loop inside the kernel for prefill), combined q/k L2 norm+scale, gated delta-rule recurrence (token loop inside the kernel for prefill), gated output norm + tiled reorder, `ssm_out` GEMV/GEMM |
| QSA sparse attention layer | Yes | - | concatenated `q|k|v` and `indexer q|k` GEMVs/GEMMs, q/k RMSNorm + partial RoPE + sigmoid gate (batched across prefill tokens), indexer q norm/RoPE, indexer block pooling, indexer block scoring, f16/int8-KV attention with gate (batched across prefill tokens; `--kv-type int8` adds packed int8 store/read and per-head f32 absmax scales), output GEMV/GEMM |
| Indexer top-k block selection / attended positions | Yes | - | `indexer_select_attended` radix-selects the top `budget_blocks` scores with lower-index tie-breaking and emits the ascending attended-position list on the GPU; no score readback. Dense context uses direct positions with no list write |
| Hyper-connection FFN read | Yes | - | same fused kernels as the attention read |
| MoE router logits + softmax/top-k | Yes | index staging | router GEMV/GEMM on GPU; `moe_route_select` computes softmax, top-k (total-order keys; ties prefer lower expert indices) and renormalized weights on GPU, flags non-finite logits (host rejects with `EngineError::Inference`), and only the compact top-k **indices + 1 flag word** (`9 u32` per layer for decode, `chunk * 9` for batched prefill) are read back to drive cache staging |
| Shared expert | Yes | - | concatenated gate+up rank-batched kernel (one dispatch for all prefill chunk tokens), batched down GEMV/GEMM, batched score dot, combined in the fused combine/write/norm kernel |
| Routed experts (top-8, 256/layer) | Yes | - | raw Q4_K / Q5_K / Q6_K / Q8_0 (or F32 in synthetic fixtures) rank-batched `gate_up` + `down` GEMVs over the active-expert buffer; batched prefill stages all chunk tokens' ranks into the prefill active buffer and runs one rank-batched `gate_up`/`down` using (token, rank-in-token) strides |
| Expert cache lookup / upload | - | Yes | LRU slot choice and host-slice extraction from the mmap; misses copy host slices into the active/batched buffer and mirror GPU-side into the cache slot; hits are GPU copies from the cache slot into the active/batched buffer |
| PLE n-gram hashing + table gather | - | Yes | `row_ids` + `lookup_rows` over the 14.08 GB Q5_0/Q8_0 table in host RAM/mmap (reused runner row/embedding scratch buffers, no per-token allocation); 8 KiB embedding uploaded to GPU |
| PLE projections/gate/conv/injection | Yes | - | concatenated key+value GEMV, stream gate (signed-sqrt + sigmoid), gated RMSNorm, dilated convolution with 9-step history + SiLU, stack injection |
| Sampler / final logits | - | Yes | output head GEMV on GPU; `n_vocab` logits copied back once per final decode/prefill token (skipped for non-final prefill tokens) |

There is no silent fallback of a "GPU" op to the CPU: the table above is the full
split, and `ModelInfo.qwen4exp.gpu` reports the layout and both operation lists.

## GPU/hybrid memory layout

Reported by `loki info` / `ModelInfo.qwen4exp.gpu` (`Qwen4ExpGpuLayout` in
`qwen4exp/config.rs`) and summarized in the backend label
`gpu (qwen4exp hybrid: <adapter> <api>; dense X GiB + expert cache N slots/Y GiB
in VRAM, PLE table gather on CPU; GPU routing)`:

| Tier | Contents | Measured on the reference checkpoint |
|---|---|---|
| VRAM - dense | token_embd (Q8_0), output head (Q8_0), hyper-connection down/up/inject, GDN qkv/beta/out, QSA q/k/v/out + indexer q/k (BF16 converted to F32), PLE key/value, shared expert, router weights, concatenated projections | **2.89 GiB** (`dense_vram_bytes = 3,105,206,784`) |
| VRAM - routed expert cache | LRU slots holding complete gate+up+down expert slices per layer (largest layer slot 2,301,952 B); chunks are 256 MiB targets with an exact-size final chunk, so allocation is always exactly `slots * slot_bytes` (no whole-chunk over-allocation) | default **8.00 GiB exact** (`8,588,582,912` B), **3,731 slots**; configurable with `--moe-expert-cache-mib` / `--vram-budget-mib`, validated against the 12,288 MiB default budget and adapter buffer limits |
| VRAM - active experts | per-slot-tile staging buffer for the current layer's top-8 (single-token path; one buffer so rank-batched kernels read one binding) | 18.4 MB (`top_k * slot_bytes`, reported as `active_expert_bytes`) |
| VRAM - batched prefill experts | per-slot staging buffer for `PREFILL_CHUNK_TOKENS (8) * top_k` expert slices, so a batched prefill chunk stages and executes a whole layer's routed experts in one submission | 147.3 MB (`8 * top_k * slot_bytes`, reported as `batch_active_expert_bytes`) |
| VRAM - per-slot state | f32 GDN conv+delta state (2.09 MiB/layer x 30), f32 sparse KV cache + pooled indexer rows + tails, PLE conv history | 83.73 MiB at capacity 512 (63.09 MiB fixed + ~20.63 MiB sparse KV/indexer), same accounting as CPU (`state_bytes`) and reported as `state_vram_bytes_per_slot` |
| VRAM - scratch/uniform/readback | 8-token activation+logits scratch arena (`PREFILL_CHUNK_TOKENS` token slots for batched prefill), per-runner compact router-index readback (`max((top_k + 1) * 8, 4)` words) and logits readback (`n_vocab`), 32 MiB dynamic-uniform arena, bind-group cache | scratch arena reported as `scratch_vram_bytes_per_slot` (single-token layout multiplied by 8); readback is now ~1 MiB dominated by logits (the old full-`n_expert` router and indexer-score readbacks were removed); per-runner bind groups are purged when a runner is dropped |
| Host RAM / mmap | routed expert weights (all 256 experts x 40 layers) | **19.08 GiB** checkpoint bytes, streamed on cache misses |
| Host RAM / mmap | PLE n-gram table | **14.08 GB** (Q5_0 in this GGUF; Q8_0 from legacy v3 containers) |
| Host | expert cache LRU, compact index readback, sampling, logits readback | negligible |

The routed-expert working set per token is the top-8 of 256 experts over 40
layers: roughly 320 expert slices (~600 MB) per token. With the default cache
(36% of all 10,240 experts) randomly distributed routing hits about a third of
them; misses are limited by host-to-VRAM transfer and dominate the difference
between the warm-cache and cold/miss rows below. Large `--moe-expert-cache-mib`
values (up to 131,072 MiB accepted by validation, bounded by the budget and
adapter buffer limits) raise the hit rate; the reported slot count and byte
total are exact (`slots * expert_slot_bytes`).

**Budget accounting and failure behavior.** `--vram-budget-mib` bounds the
whole GPU footprint: dense weights + aux/perm tables + 32 MiB uniform arena +
`slots x (state_bytes(capacity) + scratch/logits arena + active expert buffer +
batched prefill expert buffer + readback buffers)` + exact expert-cache bytes.
With no `--vram-budget-mib`, the same accounting uses a default **15,360 MiB**
budget (`DEFAULT_QWEN4_VRAM_BUDGET_MIB`); the default 8,192 MiB expert-cache cap
fits that budget on the reference model (8,190.7 MiB exact cache). If a
configuration does not fit, loading fails with a clear `UnsupportedFeature`
error naming every component before allocating buffers. Buffer/storage-binding
limits (`max_buffer_size`, `max_storage_buffer_binding_size`) and u32
word-offset ranges are validated for dense tensors, expert slots/chunks, scratch
(including the 8-token slots), KV/indexer, GDN and PLE state and the batched
expert buffer; allocations run inside wgpu validation + out-of-memory error
scopes, so VRAM exhaustion on a smaller card or an oversized cache surfaces as
a clean `EngineError` (suggesting lower `--moe-expert-cache-mib`/
`--vram-budget-mib` or `--device cpu`), never a wgpu uncaptured-error panic.
Minimum VRAM for the default cache is roughly 11.7 GiB on the reference
checkpoint; smaller cards should pass a smaller budget/cache. Context capacity
is also validated: a request whose per-buffer KV/indexer state exceeds the
adapter's buffer/storage-binding limit is rejected early with a clear error; use
a capacity that fits (the default min(context, 8192) fits easily, and
`--kv-type int8` halves the sparse K/V buffers). `Qwen4ExpGpuLayout` reports
`configured_capacity`, `state_vram_bytes_per_slot`,
`scratch_vram_bytes_per_slot`, `active_expert_bytes` and
`batch_active_expert_bytes`.

## Options and validation

`Engine::load` / `loki run` / `loki serve`:

- `--device cpu`: unchanged CPU runner (`backend = "cpu (qwen4exp)"`, byte-identical
  outputs to the previous release).
- `--device gpu`: requires the wgpu hybrid runner; errors clearly when the `gpu`
  feature is absent or no adapter matches `LOKI_GPU_ADAPTER`.
- `--device auto` (CLI default): selects the wgpu hybrid runner when an adapter is
  available and falls back to the CPU runner otherwise (label
  `cpu (qwen4exp; auto: GPU unavailable: ...)`).
- `--gpu-layers all` (default) and `--gpu-layers auto`: execute the full 40-layer
  text stack on the wgpu hybrid runner. `--gpu-layers 0`: CPU runner.
  `--gpu-layers N` with `N >= n_layer` (for example 40 or more) is treated as all
  layers; `1 <= N < n_layer` is **rejected** with an explicit message because
  partial per-layer CPU/GPU offload is not implemented for this architecture.
- `--moe-expert-cache-mib M`: VRAM routed-expert cache budget (`M > 0`; `0` is
  rejected for the GPU runner because routed experts are executed on the GPU;
  maximum 131,072 MiB). Default 8,192 MiB. The number of slots is
  `cache_bytes / max_layer_expert_slot_bytes`, the allocation is exact
  `slots * slot_bytes` (last chunk sized to the remaining slots), and there
  must be at least `top_k` (8) slots.
- `--vram-budget-mib B`: total VRAM budget for dense weights, aux/arena,
  per-slot state + scratch/logits + active-expert + batched prefill expert +
  readback buffers, and the expert cache (default 15,360 MiB when omitted; on a 16 GB
  card 15,800 MiB already made the driver move memory to RAM and cost a third of the
  speed). The
  loader fails fast when the budget is smaller than the fixed/per-slot footprint
  plus the minimum 8-slot cache, or when an explicit `--moe-expert-cache-mib`
  exceeds the leftover VRAM.
- Dense and routed-expert tensors must have 4-byte word-aligned row strides
  (Q8_0/F32/Q4_K/Q5_K/Q6_K layouts are validated explicitly; e.g. Q8_0 cols=96
  or Q6_K cols=256 are rejected instead of silently truncating row strides).
- `loki info` / `loki tokenize` do their header/weight validation on the CPU
  runner and clear GPU-only budget/cache/format flags first (so
  `loki --vram-budget-mib N info model` works), and their `ModelInfo` reports
  the CPU validation path (`qwen4exp.gpu` absent). The wgpu hybrid layout is
  reported by `loki run`/`serve` (`/props`) through `ModelInfo.qwen4exp.gpu`.
- `--kv-type f16|int8`: on the GPU backend, `f16` is the default and `int8` stores
  per-(position, kv-head) symmetric int8 QSA K/V with a companion f32 absmax scale table
  (2× smaller K/V buffers and 2× less host-KV PCIe traffic once a long context grows past
  VRAM capacity). The CPU runner still uses f32 KV and rejects `--kv-type int8`.
- Still rejected on both paths: paged KV (`--kv-page-dir*`), persistent prompt
  cache (`--prompt-cache-dir`), separate draft models, speculative decoding on the
  CPU, `--moe-expert-format` / `--moe-fast-path` flags, non-default
  `--gpu-weights` (raw Q8_0/Q4_K/Q5_K/Q6_K/F32 weights are executed directly),
  snapshots. The CPU runner skips nextn block 40; image input is described in
  [VISION.md](VISION.md).

## Execution design

- **Shared resources**: one `Qwen4ExpGpuShared` per loaded model holds the device,
  pipelines, dense weight buffers, 1-D aux tables (norms, decode taps, biases,
  RoPE frequencies), permutation table, uniform arena, bind-group cache and the
  routed-expert cache; all slots share it and keep only their own scratch, state
  and active/batched-expert buffers.
- **Low-overhead dispatch**: all kernels share one bind-group layout (uniform at
  binding 0 with a dynamic offset, eight storage buffers). Per-dispatch uniform
  parameters are packed into 256-byte stride slots inside a per-batch 64 KiB
  region of a 32 MiB uniform arena and uploaded with one `write_buffer` per
  batch; bind groups are cached by runner id + eight storage-buffer identities
  (per-runner buffer addresses are stable after construction). A batch encodes
  all its dispatches into one compute pass. Buffers that exceed the batch
  dispatch budget return an `EngineError` from `submit` instead of panicking;
  the uniform cursor mutex is never held across `device.poll`. The bind-group
  cache purges all entries for a runner in its `Drop`, so dropped slots release
  their private VRAM even while other slots share the model. Generic `gemv_*`
  kernels cover only Q8_0/F32 dense weights; K-quant decoders exist only in the
  rank-batched routed/shared expert kernels (no dead K-quant GEMV pipelines).
- **Weight concatenation**: related projections with identical input width and
  storage type are concatenated at load into one GPU buffer so one GEMV/GEMM
  dispatch produces contiguous outputs: `attn_qkv_gate | ssm_beta_alpha` (GDN),
  `attn_q | attn_k | attn_v` and `indexer.q_proj | indexer.k_proj` (QSA),
  `ffn_gate_shexp | ffn_up_shexp`, and `ple_key | ple_value`. BF16 dense tensors
  (indexer projections) are converted to f32 on upload.
- **Fused kernels**: dense GEMV epilogues apply `silu(x*factor)` (HC down) and
  `sigmoid` (HC up), with a row-split epilogue mode that lets one GEMV produce
  both the low-rank rows (`silu(x/streams)`) and the trailing raw injection rows
  of `hc_*_down_inject`; `hc_up_mix_*` fuses the up GEMV + sigmoid + stream mix
  with an 8-lane per-stream segmented reduction (4/2/1 tree, block partition
  `b=sub; b+=8`) instead of the single-row GEMV's 32-lane 16/8/4/2/1 tree
  (`b=lane; b+=32`): mathematically equivalent up to f32 summation order; it
  gives identical values on the real lowrank=256/Q8_0 shape (8 blocks) and tiny
  fixtures (synthetic tests report 0.000000 diff) but is not guaranteed
  bit-identical to the previous release/CPU for arbitrary lowrank widths; `hc_write_norm` fuses the hyper-connection write with the next grouped
  RMS norm; `moe_combine_hc_norm` fuses MoE combine + FFN hyper-connection write
  + next grouped RMS norm. The GDN recurrence computes its decay/beta gates
  inline from the `beta_alpha` rows; the combined q/k L2 norm handles both head
  groups in one dispatch; expert `gate_up` kernels fuse `SiLU(gate)*up` and batch
  all top-k ranks with `grid.y = rank`; a single `experts_down` dispatch writes
  per-rank down outputs and the fused combine kernel adds the weighted routed
  sum to the gated shared-expert output.
- **GPU-side routing and indexer selection**: `moe_route_select` computes the
  softmax, top-k and renormalized weights on the GPU in one workgroup per token
  (shared-memory top-k with a sentinel; ties prefer lower expert indices),
  matching the CPU `moe_route` semantics. Only the compact top-k indices are
  read back (8 `u32` words per layer in decode; `chunk * 8` words in batched
  prefill). For sparse contexts past the indexer budget, `indexer_scores` is
  followed in the same batch by `indexer_select_attended`, which radix-selects
  the k-th largest score key, applies lower-block-index tie-breaking and writes
  the ascending attended-position list for `qsa_attention`; the dense path sets
  the attention kernel's direct-position flag and reads no position list at all.
- **Batched prefill**: `prefill_batch` processes up to `PREFILL_CHUNK_TOKENS`
  (8) prompt tokens per chunk layer-major when the whole chunk is inside the
  dense indexer budget (`complete_blocks <= budget_blocks`; sparse positions
  fall back to the sequential path). Dense projections use `gemm_q8_0` /
  `gemm_f32`, which load each weight row once and apply it to up to 8 token
  columns with the same per-token reduction order as `gemv_*` (bit-exact
  per token). Hyper-connection reads/writes, GDN convolution/delta/output-norm,
  QSA norm/RoPE/attention, router selection, shared-expert gate_up/down/dot and
  the MoE combine/write/norm all run batched across the chunk's scratch slots
  (8 shifted copies of the single-token layout in the scratch arena). All chunk
  tokens' routed experts are staged into the batched expert buffer and executed
  in one rank-batched `gate_up` + `down` dispatch per layer
  (`rank = token * top_k + rank_in_token`), so a layer needs one main batch, one
  compact readback (submitted copy) and one routed-expert batch regardless of
  chunk size. GDN recurrence state, indexer tail pooling and PLE n-gram context
  advance sequentially in token order inside the kernels/host loop.
- **Expert cache**: per-expert key `(layer, expert)`; slot stride is the largest
  layer's gate+up+down bytes; slots are packed into 256 MiB storage buffers; LRU
  by monotonic stamp. Hits copy the slot into the active/batched buffer on the
  GPU; misses write the mmap slice into the active/batched buffer (host-to-VRAM)
  and mirror it into the cache slot with a GPU copy. The active/batched buffer
  is bound as a single weight buffer for the rank-batched expert kernels. Host
  slice validation happens before any cache entry is acquired, and the shared
  `cache` mutex is held through encoding **and** `queue.submit` so residency
  metadata/eviction order is serialized with the GPU copy commands across slots
  sharing one `Qwen4ExpGpuShared`; if staging or submit fails, the cache
  residency metadata is invalidated so a retry cannot mistake a partially
  populated slot for a hit.
- **Numerics**: f32 activations and f32 accumulation on the GPU; Q8_0/K-quant
  weights are decoded inline with the same GGML block layouts as the CPU kernels
  (`moe_raw_*.wgsl` / `quant.rs`). Parallel reduction order differs from CPU
  float summation, so synthetic parity tests use tolerances where needed; the
  F32/quantized synthetic GPU tests and the batched-prefill parity test currently
  measure `0.000000` max abs logit diff (the batched test asserts exact equality
  and the tiny F32 test asserts `< 2e-3`, the quantized test `< 5e-3`); the GPU
  route-selection unit test asserts exact top-k indices and weights within
  `2e-5` against CPU `moe_route`, and the indexer-selection unit test asserts
  exact positions against CPU for ties/tails/bounds. Greedy real-checkpoint runs
  matched CPU token-for-token on France and the 16-token Eiffel prompt
  (including the near-tie token 16 " designed"). GPU runs are bit-deterministic
  across fresh runners.
- **Rewind/reset/error rollback**: mirrors the CPU runner semantics (reset
  zeroes GDN state, indexer tails and PLE conv history on the GPU; rewind
  replays the retained token prefix on the GPU; invalid positions error; replay
  failures leave the runner reset). If any error occurs after `forward_inner` /
  `forward_batch_chunk` has started mutating GPU state (for example a readback
  failure or a missing expert slice), `forward_token`/`prefill_batch` reset the
  slot so a retry starts from position 0 instead of double-applying
  recurrence/convolution.

## Tests

- `qwen4exp_synthetic_gpu_runner_matches_cpu`: builds the tiny synthetic
  all-F32 two-layer GGUF (one GDN + one QSA/PLE layer), compares first-token and
  6-step greedy logits/argmax against the CPU runner, checks determinism,
  reset/prefill/rewind parity, capacity overflow and expert-cache budget errors.
  The 3-token `prefill_batch` equality check now exercises the batched prefill
  path bit-for-bit.
- `qwen4exp_synthetic_quantized_gpu_parity_and_cache_eviction`: builds a
  block-aligned synthetic checkpoint with **Q8_0 dense weights**, **BF16**
  indexer/PLE-conv tensors, a **Q5_0** PLE table, and routed experts exercising
  **Q4_K/Q6_K** (layer 0) and **Q5_K/Q8_0** (layer 1), with a 2 MiB expert cache
  (6 slots < 8 keys). Asserts CPU-vs-GPU logits parity across 8 varied tokens
  (max abs diff 0.000000), hits+misses accounting, uploads (miss path),
  evictions/reloads (unit-tested LRU), exact cache allocation and that dropping
  the runner purges its cached bind groups. Its 8-token trajectory exercises the
  GPU-side indexer selection past the tiny synthetic budget (`indexer_budget=4`,
  ratio 2) with measured `0.000000` logit diff within the test's `5e-3`
  tolerance; the direct kernel unit test asserts exact positions.
- `qwen4exp_synthetic_gpu_batched_prefill_parity`: quantized synthetic fixture
  checks `layout.batch_active_expert_bytes == PREFILL_CHUNK_TOKENS *
  active_expert_bytes`, prefills 8 tokens (5-token batched dense chunk + 3-token
  sequential sparse fallback) with exact logits/argmax equality vs
  token-by-token decode and continued decode parity; an 8-token full dense chunk
  and an 11-token multi-chunk prompt with `start_pos > 0` are also asserted
  exactly; readback-failure rollback, injected staging-failure cache
  invalidation, `Batch::submit` error-state clearing, and two concurrent runner
  slots sharing one 6-slot cache (forced evictions) matching an isolated
  reference exactly are covered in the same test.
- GPU kernel unit tests in `qwen4exp/gpu.rs` (skip cleanly without an adapter):
  `gpu_route_select_matches_cpu_semantics_on_ties_extremes_and_nonfinite`
  (ties, all-zero, extreme negative finite logits, NaN/+inf rejection flag) and
  `gpu_indexer_select_matches_cpu_on_ties_tails_and_bounds` (radix top-k ties,
  tails, ratios and bounds against CPU `select_indexer_blocks` +
  `indexer_attended_positions`).
- `qwen4exp_synthetic_gpu_budget_capacity_and_bounds`: rejects budgets below
  fixed+arena+state+scratch, explicit caches over the leftover VRAM, and
  capacities over adapter buffer limits; verifies a tight valid budget reports
  exact cache bytes/slots and the per-slot layout fields.
- `qwen4exp_synthetic_gpu_runner_error_rolls_back_slot`: injects a readback
  failure at the router-index readback and verifies the slot resets to position
  0 and retrying reproduces the first token exactly.
- Unit tests in `qwen4exp/gpu.rs`: exact last-chunk sizing (3731 slots -> last
  chunk 19 slots; exact bytes), unaligned expert row rejection (Q8_0 cols=96,
  Q6_K cols=256, Q4_K cols=64), capacity/limit validation, and deterministic LRU
  eviction/reload with hit/miss stats.
- `qwen4exp_rejects_gpu_and_deferred_options` (env-gated real checkpoint): CPU
  deferred rejections, `Device::Auto` resolving to GPU hybrid with layout/backend
  assertions when an adapter exists (CPU fallback label otherwise), reported
  `kv_type = "f16"` on GPU / `"f32"` on CPU and
  `kv_cache_bytes_at == info.kv_cache_bytes`, a GPU `--kv-type int8` load reporting
  `kv_type = "int8"` and smaller `kv_cache_bytes`, explicit GPU
  partial-offload / zero-budget / over-max rejections, and `--device gpu
  --gpu-layers 0` selecting the CPU runner.
- `qwen4exp_synthetic_gpu_int8_kv_parity_and_resize`: tiny synthetic fixture compares
  f16 and int8 per-head QSA KV caches over dense and sparse prefill and decode
  (max abs logit difference < 5e-2, finite int8 logits), grows capacity from 8 to 16
  positions so KV spills to host memory while scales stay VRAM-preferred, then
  rewinds and replays; also checks `kv_type`/label and int8 state bytes <= f16.
- `qwen4exp_gpu_real_smoke_and_speed` (`LOKI_QWEN4EXP_MODEL` + adapter): loads
  with `--device gpu`, reports the layout, runs greedy France cold/warm (batched
  prefill chunks from the CPU tokenizer prompt), Eiffel 16 tokens, asserts
  `Paris` / the 15-token Eiffel prefix + full 16-token CPU/GPU match and prints
  measured prefill/decode timings (see below).

`loki-engine` still compiles with the default features; the GPU module is gated
behind `#[cfg(feature = "gpu")]`.

## Measured performance

**Current (2026-12-23), default settings:** greedy 159–226 tok/s depending on the text,
sampled 171–204 tok/s, 128–136 tok/s with `--speculative off`; commit `e4030b1` reached
13.1–27.8 tok/s. Prompts, averages and conditions are in
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md). The rest of this section records older
versions.

Machine: Windows 11, Ryzen 9 7950X, 96 GiB DDR5, **NVIDIA GeForce RTX 4080
16 GB (Vulkan)**, release build (`cargo test --release -p loki-engine --test
qwen4exp qwen4exp_gpu_real_smoke_and_speed`), one slot, context capacity 512,
greedy, `prompt_cache` disabled. Checkpoint:
`Qwen4-35B-A3B-v2-AD-Q4_K_M.gguf` (38.58 GB, 40 text layers, 256 experts top-8,
PLE Q5_0 table; passed via `LOKI_QWEN4EXP_MODEL` only). GPU load + VRAM
upload: **3.0-4.4 s** (dense
2.89 GiB + 8.00 GiB cache / 3731 slots + 8-token scratch + batched expert
buffer). Measurements below are two alternating warm-OS-cache runs of this
build and two of the master `e09a119` build in the same session (the workstation
had variable background load, so use the same-session before/after ranges; the
second new-build Eiffel decode run saw GPU contention and is listed explicitly
rather than omitted). After merging latest master (dbf72bf) and the cache-lock/readback audit fixes, two further release runs on the merged tree gave one heavily contended run (cold France 11.0 s, Eiffel decode 1,904 ms) and one clean run (load 3.07 s; France warm prompt 598.3 ms, decode 27.4 ms / 36.4 tok/s; Eiffel prompt 1,387.2 ms, decode 700.7 ms / 22.8 tok/s); the clean run overlaps the ranges below and the contended run is reported rather than excluded.

| Workload | This build | Baseline `e09a119` | Change |
|---|---|---|---|
| France prompt (35 tok) cold expert cache: prefill | 3,145-3,174 ms (11.0-11.3 tok/s) | 3,500-3,506 ms (10.0-10.2 tok/s) | ~10% faster |
| France prompt warm (same prompt re-prefill, batched chunks) | **597-600 ms (58.3-58.6 tok/s)** | 874-890 ms (39.3-40.0 tok/s) | **~32% faster** |
| France decode token (warm cache) | **26.6-27.0 ms (37.1-37.6 tok/s)** | 28.5-30.0 ms (33.3-35.1 tok/s) | ~7-9% faster |
| Eiffel prompt (33 tok) prefill (warm prefix from France run) | 1,346-1,442 ms (22.9-24.5 tok/s) | 1,743-1,777 ms (18.6-18.9 tok/s) | ~22% faster |
| Eiffel 16-token decode | 776.6 ms (20.6 tok/s) uncontended; 1,119.9 ms (14.3 tok/s) contended | 765.8-784.5 ms (20.4-20.9 tok/s) | ~unchanged / overlapping (miss/upload-bound) |
| Eiffel total (16 tokens + prompt) | 2.12-2.56 s wall (contended second run 2.56 s) | 2.51-2.56 s wall | overlapping ranges; no robust total-time gain |

Outputs: France greedy `[57590]` -> `"Paris"` with stop on 248,046; Eiffel
16 tokens identical GPU vs CPU: `[760, 242476, 300, 21262, 12965, 383, 279,
53723, 401, 20403, 303, 11751, 11, 9338, 11, 5995]` -> `"The Eiffel Tower stands
on the Champ de Mars in Paris, France, designed"`. The real CLI smoke
(`loki run --device gpu --no-thinking --greedy --max-tokens 8 --raw`, 44-token
chat prompt) still prints `Paris` with finish `stop`. Cold-cache prompt rows
include reading/uploading expert slices from the checkpoint and are much slower
than the warm-cache rows.

Honest reading of these numbers: what changed measurably is the **prompt
path** (batched prefill: ~32% faster warm France prefill, ~22% faster Eiffel
prefill, ~10% faster cold France prefill) and a modest **warm decode** gain
(~7-9%, 35 -> 37 tok/s on France) from GPU routing, compact readbacks and
dispatch fusion; Eiffel decode is dominated by cache misses/host uploads and
overlaps the baseline (one contended run observed 1,119.9 ms / 14.3 tok/s).
Eiffel total wall time also overlaps the baseline (2.12 s uncontended vs
2.51-2.56 s baseline, but 2.56 s in the contended run), so no total-time speedup
is claimed. Warm France decode is now **~37 tok/s** (27 ms/token)
versus ~8-10 tok/s CPU. The 40-100 tok/s full-stack target is still **not
reached**: on cache-hit tokens the remaining time is GPU expert staging copies
plus raw-quant expert GEMV, the per-layer router-index readback drain, and
host encode/staging. Reported figures are a small number of single-session
runs; expect variation with GPU clocks and with other processes sharing the GPU.

**Int8 KV long-context check (2026-12-26):** one slot, release build, RTX 4080 Vulkan,
`--kv-type int8`, incremental prefix up to 349K prompt tokens, median of three greedy
160-token probes per length (f16 values are the preceding build in the same session):

| Prompt tokens | Prefill (int8) | Prefill (f16) | Decode median (int8) | Decode median (f16) |
|---|---|---|---|---|
| 2,754 | 1,130.6 tok/s | 1,077.6 tok/s | 177.1 tok/s | 168.2 tok/s |
| 42,564 | 1,271.4 tok/s | 1,266.9 tok/s | 130.5 tok/s | 135.0 tok/s |
| 173,875 | 1,110.3 tok/s (118.3 s) | 1,001.4 tok/s (131.1 s) | 148.8 tok/s | 127.4 tok/s |
| 349,427 | 1,065.4 tok/s (164.8 s) | 851.3 tok/s (206.2 s) | 144.8 tok/s | 132.7 tok/s |

MTP acceptance was 84.6-88.4%; a needle-in-a-haystack probe at 349K returned its hidden
key (`KESTREL-94827-DELTA`). Greedy probe hashes differ from f16 because KV values are
quantized: int8 is a long-context memory/speed trade-off, not exact-output parity.

## Remaining TODOs / limits

- **Per-layer router-index readback** (CPU-managed path only): routing selection and weights now run on
  the GPU and only `top_k` u32 indices are read back, but the host still needs
  those indices before staging routed experts because the 19.08 GiB expert pool
  lives in host mmap (the GPU cannot gather directly from host RAM). That sync
  readback remains per layer per token/chunk; removing it requires a
  GPU-resident expert pool (larger VRAM or a two-phase/prefetch schedule) or an
  indirect GPU-side gather from cache slots.
- **Expert staging copies / cache misses** (CPU-managed path only): on cache hits each routed expert is
  still copied GPU-side from its LRU cache slot into the active (or batched)
  expert buffer before the rank-batched GEMVs, and misses upload host slices
  and mirror them into the cache slot. A multi-chunk cache binding or
  direct-from-cache-slot expert GEMV would remove these copies and is the
  largest remaining decode/prefill win; larger/LFU caches raise hit rate but
  need VRAM.
- **Batched prefill limits**: chunks are capped at 8 tokens and only cover
  positions inside the dense indexer budget (`complete_blocks <= budget_blocks`);
  sparse positions fall back to the token-sequential path. Routed experts are
  batched across `token * top_k` ranks but experts are not deduplicated/grouped
  across tokens (a repeated expert is still staged/read once per token), and
  PLE table gathers stay on the CPU. Grouped/deduplicated expert execution and
  larger chunks are the next prefill wins.
- **Dispatch count / host overhead**: kernel fusion and GPU routing/indexer
  selection remove separate hc_mix/inject/combine/HC-write/norm and indexer
  selection dispatches (single-token decode) and batched prefill uses ~one main +
  one routed batch per layer per chunk; a still-significant number of small
  dispatches and host encodes remain, and raw Q8_0/K-quant GEMV decoding is not
  vectorized/repacked (byte extraction per block). The earlier draft's exact
  "~790 dispatches/token" figure was an unmeasured estimate and is removed.
- **PLE host path**: row hashing/table gather still runs on the CPU over the
  14.08 GB mmap table; the GPU runner now reuses row/embedding scratch buffers,
  but SIMD dequant, prefetching and overlap with GPU compute remain open.
- **Partial layer offload**: `--gpu-layers N` with `1 <= N < 40` is still
  rejected; only full-stack hybrid or CPU is supported.
- **Deferred features**: paged KV, slot snapshots/persistent prompt caches and
  partial layer offload remain unimplemented for this architecture; the CPU runner
  keeps an f32 KV cache and rejects `--kv-type int8`.
