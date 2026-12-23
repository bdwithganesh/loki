# CPU MoE Execution: Grouped Batch Prefill/Verify + Fused Decode

Status: **merged in master at `9bc5e3f`** (CPU MoE optimizations from `b8ab804`, merged together
with the Phase 2A raw-expert branch). Covers the CPU MoE path for the existing
`qwen3moe` / `mixtral` top-k routing semantics and all GGUF source tensor types supported by the
CPU dequantizers (`F32`, `F16`, `Q8_0`, `Q4_K`, ...). The CPU path is the semantic oracle/fallback
for GPU MoE, so every optimization here is **bit-exact** with the historical per-token CPU
sequence. Verification uses synthetic tiny MoE fixtures only: no real large MoE checkpoint is on
disk yet, so all performance numbers below are explicitly synthetic and are not claims about
35B-class models.

## Summary of changes

| Area | Before | After |
|---|---|---|
| `Runner::prefill_batch` (MoE) | sequential `forward_inner` per token | 32-token chunks through the shared batch pipeline: exact batched Q/K/V/O projections + norm/attention/RoPE/KV, grouped-token MoE FFN (route all tokens, group pairs by expert, two fused phases, ranked combine), last-token output head |
| `Runner::verify_batch` (MoE) | sequential `forward_inner` per token | same batched chunks for all candidate rows + exact batched output head (`[tokens, n_vocab]`) |
| `Runner::forward_prefix_hidden_batch` (MoE) | sequential `forward_prefix_hidden` per token | same batched chunks for layers `0..n_layers` (including `n_layers = 0`) for hybrid CPU/GPU prefix |
| Single-token MoE FFN decode | per-ranked-expert `matvec_view` gate, up, SiLU loop, down, `ffn_out += w*tmp` (3·topk pool dispatches) | one fused gate+up+SiLU phase across all routed pairs + one fused down phase across all pairs (2 dispatches when large enough), reusable per-pair scratch, ranked combine |
| Scratch | per-expert `ffn_gate/up/act/expert_tmp` | reusable `MoeBatchScratch` (batch up to 32 tokens × topk pairs) and per-pair decode scratch in `Scratch`; MoE/batch/scratch vector size products use `checked_mul` and return `EngineError::Inference` on overflow (base lengths such as `capacity`/`n_vocab` are allocated as-is) |

New code lives in `crates/loki-engine/src/cpu_moe.rs`; `forward.rs` wires it into the decode block,
the batched chunk pipeline, and the three `Runner` batch entry points. `moe.rs` routing code
(`route_logits` / `plan_layer_routes`) is unchanged.

## Parity rules (bit-exact CPU MoE oracle)

The CPU MoE path must stay the exact reference for GPU parity tests and fallback behavior, so
arithmetic order is preserved rather than approximated:

1. **Shared routing semantics:** single-token decode still calls `route_logits` on the router
   matvec output; batched chunks call `plan_layer_routes`, which copies each token's row through
   the same `route_logits` implementation. NaN / `+inf` / `-inf` rules, `total_cmp` ranking,
   lower-expert tie-break, and renormalization are therefore identical on CPU and GPU.
2. **Exact batched projections (`matmul_batch_exact_view`):** each output element
   `out[b * rows + o]` is computed by calling `dot_row(ty, weight_row, x_token_b)` — the same
   runtime SIMD/scalar kernel and per-row accumulation order as single-token `matvec_view`. Dense
   chunks keep using the faster dequantize-row-once `matmul_batch_view` path (unchanged).
   Parallelism is over independent output rows only.
3. **Router logits:** `[batch, n_embd] × [n_embd, n_expert]` uses the exact batched projection, so
   every logit matches the per-token matvec bit-for-bit; routing weights/selections therefore match
   too.
4. **Grouped expert FFN (`expert_pairs_ffn`):**
   - Phase 1 has one task per `(routed pair, ffe row)`: `gate = dot_row(gate_row[e, o], norm[t])`,
     `up = dot_row(up_row[e, o], norm[t])`,
     `act[p, o] = silu(gate) * up`. This is the exact per-token elementwise expression.
   - Phase 2 has one task per `(routed pair, n_embd row)`:
     `tmp[p, o] = dot_row(down_row[e, o], act[p])`.
   - Tasks write disjoint output indices through `SendPtr` (no float atomics, no cross-thread
     reductions), so results are independent of thread scheduling.
5. **Ranked combine (`combine_ranked`):** for each token and embedding index the accumulation is
   `acc = 0.0; for k in 0..topk { acc += weights[t*topk + k] * tmp[pair_of[t*topk + k], i] }`
   (ascending rank), matching the historical `ffn_out = 0; for route in ranked { ffn_out += w*tmp }`
   order. The residual add is `x += ffn_out` per token as before.
6. **Attention / KV / norms / RoPE / output head:** batched chunks reuse the existing dense
   batched attention path (per-token RMSNorm, Q/K/V/O projections through the exact helper, QK
   norm, RoPE, per-token KV store and attention with f16/int8 cache semantics, `kv.pos`
   bookkeeping, capacity/error checks). `verify_batch` applies the exact output head per chunk;
   `prefill_batch` reuses `output_head_from_scratch` for the last token.
7. **No nested pool entry:** the low-latency pool (`par.rs`) serializes submissions with a
   non-reentrant lock, so MoE phases only parallelize at the top task level; tasks call plain
   sequential `dot_row` work.

## Implementation map

- `crates/loki-engine/src/cpu_moe.rs`
  - `matmul_batch_exact_view` / `matmul_batch_exact_ex`: exact row-wise batched matmul
    (row-parallel above `PARALLEL_MIN_BYTES`), with shape/bounds validation; zero output rows are
    accepted only for an exhausted range (`row_start == view.rows`), never silently ignored for a
    non-empty matrix.
  - `expert_pairs_ffn`: grouped two-phase expert MLP with input validation (matrix widths/rows,
    token/expert ids, norm/act/tmp lengths and checked size products; zero routed pairs is a no-op
    only after the token/norm/scratch contract validates). Parallelizes each phase when estimated
    weight bytes `>= MOE_PARALLEL_MIN_BYTES` (192 KiB = 1.5× the dense 128 KiB threshold, so tiny
    single-token fixtures stay serial while medium/large experts fan out).
  - `combine_ranked`: ranked per-token combine with route-index validation.
  - `validate_batch_routes`: defensive one-pass invariant check on a `MoeLayerRoutes` plan before
    it indexes scratch (`tokens == batch`, `pairs == batch * topk`, token_ids/pair_of/weights
    lengths, in-range token/pair/expert ids, non-empty contiguous ascending groups covering every
    pair) returning `EngineError::Inference` instead of panicking on stale/invalid data.
  - `moe_batch_ffn`: one layer's batched MoE FFN: exact router matmul, `plan_layer_routes`,
    `validate_batch_routes`, per-pair `pair_expert` map from ascending expert groups,
    `expert_pairs_ffn`, `combine_ranked`; writes `ffn_out` (`[batch, n_embd]`) without touching
    `x`.
  - `batch_scratch_lens` / `MoeBatchScratch`: checked MoE scratch sizing
    (`pairs = 32 * topk`, `router = 32 * n_expert`, `act = pairs * n_ff_expert`,
    `tmp = pairs * n_embd`, overflow -> `EngineError::Inference`).
- `crates/loki-engine/src/forward.rs`
  - `Scratch` owns per-pair decode buffers (`moe_pair_expert`, `moe_pair_token`,
    `moe_weights`, `moe_pair_of`, `moe_act`, `moe_tmp`) built with checked multiplication
    (including q/k/v/o widths and `capacity * key_len/value_len`; base lengths like `n_vocab` /
    `capacity` are allocated directly).
  - `forward_layers` MoE block: router `matvec` -> `route_logits` -> fill per-pair scratch ->
    `expert_pairs_ffn` -> `combine_ranked` -> residual add.
  - `run_batch_chunk`: no longer asserts dense-only; attention projections choose
    `matmul_batch_exact_ex` for MoE (dense still uses `matmul_batch_ex` with `prefer_reuse`), and
    the FFN block dispatches to `moe_batch_ffn` for MoE or the unchanged dense FFN path.
  - `prefill_batch`, `verify_batch`, `forward_prefix_hidden_batch`: MoE fallbacks removed;
    `verify_batch` uses exact batched output head for MoE; `BatchScratch::new` / `Scratch::new`
    return checked errors for their vector size products and allocate MoE scratch only for MoE
    models (dense FFN buffers only for dense).
- `crates/loki-engine/src/lib.rs`: declares the private `cpu_moe` module.
- `crates/loki-engine/src/test_support.rs`: `TinyMoeSpec.byte_vocab` builds a SentencePiece byte
  vocabulary (`<0x00>`.. plus a final `▁` space token, `add_space_prefix=false`) so text prompts
  encode one token per ASCII byte on synthetic benchmark fixtures; `TinyMoeSpec` also supports
  `tied_output` (omits `output.weight`), `logit_scale`, and `final_logit_softcap`, and
  `write_tiny_moe_model_to` writes a fixture to an explicit path for the manual bench writer.

## Performance (synthetic only)

Fixture generated by the ignored test
`cpu_moe::tests::write_synthetic_moe_bench_fixture`
(`cargo test --release -p loki-engine write_synthetic_moe_bench_fixture -- --ignored --nocapture`,
writes `%TEMP%\loki-synth-moe-q4k-bench.gguf`, 11,118,848 bytes):

- Synthetic `qwen3moe` Q4_K (all matrices Q4_K, norms F32; standard dense like attention/router
  included but no real-model structure): `n_layer=4`, `n_expert=8`, `n_expert_used=2`,
  `n_embd=256`, `n_ff_expert=768`, `n_head=4`, `n_head_kv=2`, `key_len=64`, `value_len=64`,
  `rope_dim=64`, `n_vocab=128`, `context_length=256`, byte-tokenizer vocab (one token per ASCII
  byte incl. a `▁` space token), seed `0x5EED1234`, qk_norm on.
- Prompt (147 byte tokens / 147 ASCII bytes):
  `The capital of France is the city of Paris. It is the largest city in Europe and the second
  largest in the world, and it has many famous landmarks.`
- Command: `bench <fixture> --device cpu --prompt <above> --max-tokens 64 --ctx-size 256 --runs 5`
  (JSON stats; default `LOKI_THREADS` = 12 total threads = caller + 11 pool workers on the Ryzen 9
  7950X, since the pool of that version capped total threads at `min(logical CPUs, 12)`). Baseline binary is the
  master `40ccd0c` release build (`loki_cpumoe_baseline.exe`); new binary is the merged
  `feat/cpu-moe` (`b8ab804`, merged at `9bc5e3f`) release build (`target\release\loki.exe`).

| Metric (median of 5 runs) | Baseline `40ccd0c` | `feat/cpu-moe` (`b8ab804`) | Speedup |
|---|---:|---:|---:|
| Prefill 147 tokens | 165.304 ms (1.125 ms/tok, ~889 tok/s) | 45.339 ms (0.308 ms/tok, ~3242 tok/s) | **3.65×** |
| Decode 64 tokens | 74.393 ms (1.162 ms/tok, 860.3 tok/s) | 27.657 ms (0.432 ms/tok, 2314.1 tok/s) | **2.69×** |

- Greedy output check on the same synthetic fixture/prompt (`run --device cpu --greedy
  --max-tokens 16 --ctx-size 256`): baseline and new binaries emitted the **same 16 tokens**
  through the 147-token prompt (5 chunks: 32+32+32+32+19) and 16 decode steps.
- Why the synthetic speedup is large: at this fixture size each old per-expert matrix is
  ~108 KiB (< 128 KiB pool threshold), so the old decode path ran all gate/up/down matvecs
  serially; the fused phases exceed the pool threshold and also collapse 3·topk dispatches per
  layer into two. On real large MoE layers the old path already parallelized each large matvec,
  so real-model decode gains are expected to be smaller (fewer dispatches, fused SiLU/gate+up,
  reusable scratch) and are **not measured here**.
- Dense regression check (unchanged dense path): `bench qwen2.5-0.5b-instruct --device cpu
  --models-dir E:\loki\models --max-tokens 64 --ctx-size 512 --runs 3`, baseline `40ccd0c`
  binary vs new binary, two independent pairs on a noisy shared machine: pair 1 baseline prompt
  96.862 ms / 88.47 tok/s decode vs new 96.705 ms / 86.68 tok/s decode; pair 2 baseline 91.528 ms
  / 87.19 tok/s vs new 94.384 ms / 86.92 tok/s (prompt 5 tokens; run-to-run medians 82.9–88.5
  tok/s on both binaries). Differences are within run-to-run noise; dense code paths are
  untouched. Dense GPU quick output (`--device gpu`, 24 greedy tokens) is identical between
  baseline and new: ` Paris. It is the largest city in Europe and the second largest in the
  world. It is also the capital of the`.

## Tests added (13; 12 runnable + 1 ignored bench helper)

`crates/loki-engine/src/cpu_moe.rs` (`cpu_moe::tests`, 12 tests: 11 runnable + 1 ignored):

1. `matmul_batch_exact_matches_per_token_matvec_bits` — bit-exact `matmul_batch_exact_view` vs
   per-token `matvec_view` for F32/F16/Q8_0/Q4_K, batches 1/2/7/16 (parallel path) and a small
   serial row-start boundary.
2. `matmul_batch_exact_rejects_bad_shapes` — validation errors, zero-row rejection unless
   `row_start == rows`, and last-row boundary.
3. `grouped_expert_ffn_matches_naive_per_token_reference_bits` — grouped `expert_pairs_ffn` +
   `combine_ranked` vs naive per-token/per-expert `matvec_view` loop bitwise for 9 geometry/type
   cases: F32/F16/Q8_0/Q4_K, tokens 1/3/8, topk 2/4, Q4_K 256-width, single-token ranked decode
   layout, and a (256 embd, 512 ffe, F32, tokens=1) case large enough that both fused phases
   cross `MOE_PARALLEL_MIN_BYTES` (serial-vs-parallel single-token fused path bit-exact).
4. `expert_ffn_and_combine_validate_bounds` — expert/token index, norm/scratch length, pair
   length, zero-pairs contract validation (bad norm/tokens rejected; valid zero-pairs no-op),
   combine pair/tmp length errors.
5. `validate_batch_routes_rejects_inconsistent_plans` — valid plan accepted; wrong token/topk/pair
   counts, route array lengths, out-of-range token/pair/expert ids, non-contiguous/empty groups,
   uncovered pairs and group overrun rejected.
6. `moe_cpu_independent_full_forward_reference_matches_runner_bits` — an independent test-local
   full-forward reference (raw GGUF rows + `matvec_view` for every projection, manual RMSNorm/RoPE/
   f16 KV attention/softmax, historical per-token per-expert MoE FFN loop with ranked
   `ffn_out += w*tmp`, output norm/head, logit scale/softcap) matches `Runner` single-token
   decode, `prefill_batch` last logits, and `verify_batch` rows bitwise on plain and
   tied-output+scale+softcap tiny fixtures.
7. `moe_cpu_tied_output_and_logit_transforms_match_reference_bits` — tied output (`output.weight`
   absent) with `logit_scale=0.8` / `final_logit_softcap=15.0` on `qwen3moe` F32 and `mixtral`
   Q8_0 across f16/int8 KV: prefill/verify/prefix logits + KV snapshots bit-exact.
8. `moe_cpu_batch_prefill_verify_and_prefix_match_per_token_bits` — 88 fixture combos across
   `qwen3moe`/`mixtral` × F32/Q8_0/Q4_K × f16/int8 KV × prompt lengths 1/7/32/33/65 (Q4_K
   1/33/40): `prefill_batch` last logits + KV snapshot, `verify_batch` every row + KV snapshot,
   `forward_prefix_hidden_batch` hidden states + KV snapshot for `n_layers` 0/1/full, all asserted
   bit-exact against per-token `forward_token` / `forward_prefix_hidden` loops.
9. `moe_cpu_prefix_cache_and_decode_match_reference_bits` — nonzero `start_pos` (5-token prefix +
   40-token chunked tail) prefill + KV snapshot bit-exact; single-token decode vs
   `verify_batch`/`prefill_batch`/reference across the three source quant types and both KV types.
10. `moe_cpu_topk4_all_experts_and_small_expert_counts_match_reference` — topk=4 over 8 experts,
    all-experts topk=4 over 4, and topk=2 over 2 experts; prefill/verify/prefix parity both KV
    types.
11. `moe_scratch_sizing_detects_overflow_and_dense_is_none` — checked batch scratch sizes overflow
    errors and dense `None`.
12. `write_synthetic_moe_bench_fixture` (`#[ignore]`) — writes the synthetic Q4_K fixture for
    manual CLI benchmarking.
13. `generate::tests::moe_cpu_engine_greedy_matches_per_token_reference_cache_snapshot_speculative`
    — end-to-end CPU MoE `Engine` greedy tokens equal a per-token `Runner::forward_token` greedy
    reference; prompt-cache repeat/erase; slot snapshot save/erase/restore; speculative
    prompt-lookup decoding uses grouped `verify_batch` and produces identical tokens.

Full workspace (including Phase 2A/2B-1/2B-2/2C-1/2C-2 Scope A + AVX-512/native I/O/paged KV + low-bit + batch-2
+ batch-3 raw + background autosave): 592 unit/integration tests pass + 2 `loki-io` doctests = 594
passing test cases (GGUF 75 passed + 1 ignored microbenchmark, CLI 13, tokenizer 7, engine 363
passed of 364 + 1 ignored bench helper, registry 4, server 56, loki-io 74; this includes the 13
CPU MoE tests above,
34 background-autosave engine tests and 2 serve admission tests, 23 raw-expert/audit tests
from the raw branch, 18 Phase 2B-1
instrumentation/synthetic-fixture/upload-ring tests, 18 Phase 2B-2 tests, 1 low-bit GPU test
(`moe_gpu_fast_lowbit_hybrid_snapshot_and_poison`), 6 low-bit CPU-only review tests, 2 batch-2
and 3 batch-3 CPU-only tests (handcrafted-block finiteness/exact values + shader
wiring/constants), 1 batch-3 follow-up full-scale (`expert_value_scale = 1.0`) RTX solo parity
test, and Phase 2C-1's 16 new tests (8 CPU-only `moe_cache`, 7 RTX GPU `tests_pinned`,
1 GPU engine integration; plus planner/serve assertions inside existing tests), extending raw
fixture coverage to 28 raw types / 52 RAW_CASES / 58 fast storage cases; 2 ignored helpers total;
RTX 4080 zero skips, no-adapter 95 skip lines; Phase 2C-2 Scope A adds 7 engine tests: 3 CPU +
4 RTX GPU rows-on vs rows-off bit-exact (tested adapter)/counter tests, see
`docs/MOE_PHASE2C_DESIGN.md` §12); all existing 397 tests from `40ccd0c` pass
unchanged, including
the RTX 4080 GPU MoE tests (which use `Runner::prefill_batch`/hybrid CPU prefix as the oracle and
still pass because the grouped CPU path is bit-exact with the old per-token path).
`cargo fmt --all -- --check`, `cargo check --workspace --all-targets` (zero warnings),
`cargo build --release -p loki-cli`, and `cargo build --release -p loki-engine --examples` pass.

## Limitations / deferred

- No real MoE checkpoint on disk: all parity/speed measurements are on synthetic tiny/medium
  fixtures; real 35B-class (`Qwen4-35B-A3B` etc.) benchmarking and arch adapters (shared experts,
  sigmoid/group routing, MLA, dense lead layers, per-layer expert widths) remain deferred.
- MoE batched projections use exact per-row `dot_row` per token (re-reading quantized rows for
  each token) to preserve bit-exact parity. Deliberately not using dense-style
  dequantize-row-once f32 dots for MoE; a specialized exact multi-token quant kernel (same
  accumulation order as `dot_row`) could improve real-model MoE prefill bandwidth further.
- No AVX2-fused gate+up multi-token kernel; the speedup comes from grouped routing, row-parallel
  multi-expert phases, fused SiLU, ranked combine, and fewer pool dispatches.
- Decode still allocates inside `route_logits`/`plan_layer_routes` (`ranked`/selection vectors) per
  layer; single-token decode conserves the existing `route_logits` path and scratch reuse for the
  expert computation.
- GPU MoE Phase 1 path and dense paths are unchanged except shared visibility helpers; MoE + paged
  KV remains rejected; hybrid MoE batches the CPU prefix while the GPU suffix remains per-token.
