# Speculative decoding and drafters for dedicated adapters

Scope: lossless greedy speculative decoding through the shared engine decode
loop for both standard dense/MoE models and the dedicated adapters
(`qwen4exp`, `muse-glimmer`). Speculation is opt-in (`--speculative off|auto|prompt|draft`) and only
runs for deterministic greedy requests, with two exceptions on the GPU, which work for every
request, sampled ones included: Qwen4 uses its own draft block by default (`--speculative mtp`, see
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md)), and Muse-Glimmer a DFlash-2 draft model if one is
given with `--draft-model` (see [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md)).

## Modes and shared orchestration

| Flag | Behaviour |
|---|---|
| `--speculative off` | Original decode loop, no drafter, no verification. |
| `--speculative prompt` (aliases `lookup`, `prompt-lookup`) | Model-agnostic prompt-lookup n-gram drafter. |
| `--speculative draft` | Draft GGUF model; requires `--draft-model <path|id>`. |
| `--speculative auto` | Draft GGUF model when `--draft-model` is set, else prompt-lookup. |
| `--draft-max N` | Maximum drafts per round, `1..=8` (default `6`). |

`Engine::load` resolves the effective mode once for every architecture (including
all dedicated adapters) and validates `draft_max`, `--draft-model` + `prompt`,
and missing draft paths. The shared decode loop in `generate.rs` owns proposal,
greedy verification, stop/stream/logprobs handling, cancellation and stats, so
the same lossless invariants hold for every adapter:

- Verification accepts a draft only when it equals the target's greedy token
  under the exact same logits and repetition/frequency/presence penalties
  (`speculative::verify_greedy`); output tokens, content, reasoning, finish
  reason, streamed deltas and stop handling are identical to `--speculative off`.
- Speculation is disabled automatically for JSON-constrained requests,
  `logprobs`, non-empty `logit_bias`, and non-greedy sampling (`temperature > 0`
  and `top_k != 1`); those requests take the original loop and report
  `speculative_rounds: 0`.
- Rejected draft rows are discarded by rewinding the target runner to
  `pos + accepted` (and the draft runner to the same accepted prefix); the
  decode loop verifies the runner reached the requested position.
- The adaptive cost gate measures the full propose + target verify + rewind
  round against an EMA of single-token target forward time (`GATE_COOLDOWN_BASE`
  48 tokens, doubling to 128, disabled after 4 consecutive unproductive rounds,
  1.25x profit margin, 1.05x + one-spike tolerance for >=75% acceptance rounds).
  Including rewind time is important for adapters whose rewind replays a prefix.
- If the active backend cannot verify a batch exactly, the request falls back to
  the ordinary greedy decode loop instead of failing (reported with zero
  speculative rounds).

## Adapter coverage

| Backend / runner | Prompt-lookup | Draft GGUF | Verification implementation | Rewind | Notes |
|---|---|---|---|---|---|
| Dense/MoE CPU (`Runner`) | Yes | Yes | Batched `verify_batch` (row-reuse + batched output norm/head) | O(1) KV rewind | Existing path. |
| Dense/MoE full GPU / hybrid | Yes | Yes | Existing batched GPU / hybrid `verify_tokens` | GPU hybrid rewind | Existing path; full GPU requires an embedding step. |
| `qwen4exp` CPU | Yes | Yes | `Qwen4ExpRunner::verify_batch` (sequential rows via `forward_inner`) | Replays retained token prefix | CPU accepted; all rows bit-identical to per-token forwards. |
| `muse-glimmer` CPU | Yes | Yes | `MuseGlimmerRunner::verify_batch` (sequential rows) | Position truncate with sliding-ring retention check | CPU accepted; bounded-window rewind semantics preserved. |
| `Qwen4ExpGpu` | Yes | No (rejected) | The next pass verifies the previous draft while it computes, and draws the next one | n/a | Works for sampled, constrained and logprobs requests too. |
| `MuseGlimmerGpu` | No | DFlash-2 models | One pass of the target verifies the block of guesses, and the next block is drawn from its hidden states | Position truncate | Needs the whole model on the GPU, and leaves room for one conversation at a time on 16 GB. |
| Muse-Glimmer divided between GPU and CPU | Options accepted | DFlash-2: a warning, then plain decoding | None | n/a | Requests succeed with `speculative_rounds: 0`. |

For the CPU adapters with sequential verification, each verification round still
executes one target forward per candidate row (with validation before mutation
and all rows copied into a bounded `[k, n_vocab]` buffer, at most 8 rows). The
cost gate therefore backs off quickly unless target forwards are expensive
enough or acceptance is high; all-drafts-accepted rounds rewind to the current
position and skip the replay cost entirely.

## Drafters

### Prompt-lookup n-gram

`prompt_lookup(history, max_drafts)` searches the longest suffix n-gram
(4 down to 2 tokens) in earlier history, preferring the most recent earlier
occurrence, and proposes up to `max_drafts` known continuation tokens. It is
tokenizer-agnostic and works for every adapter CPU backend.

### Draft GGUF model

`DraftModel::load` opens a standard GGUF model on one CPU runner with its
own KV cache, prefix reuse across requests and greedy drafting, shared across
slots behind a mutex. Loading requires exact tokenizer compatibility with the
target (vocabulary size, tokenizer kind, pre-tokenizer, per-id strings/types and
special tokens), so token ids map identically; a mismatch fails with
`EngineError::DraftModel`. Because the check uses the target tokenizer, it works
for dedicated adapter targets when the draft GGUF is tokenizer-compatible. The
draft KV is synchronized with accepted/corrected tokens and rewound on
rejection. This draft model runs on the CPU and has one KV slot.

### Drafts of the models themselves

| Model | Validated evidence in repo | Execution status |
|---|---|---|
| `qwen4exp` MTP block 40 | Geometry/inventory validates block 40 (QSA + MoE + hyper-connection tensors) plus `nextn.eh_proj`, `enorm`, `hnorm`, `hc_head_norm/down/up`; legacy v3 mapper materializes them. | Executed by the GPU backend (`--speculative mtp`, the default there); not executed on the CPU. |
| `muse-glimmer` DFlash-2 | A separate GGUF for this model; its layers, shapes and the layers of the target it reads are validated. | Executed by the GPU backend with `--draft-model`; not executed on the CPU. |

## Resource limits and 12 GB guidance

- Verification buffers are bounded by `SPEC_MAX_DRAFTS = 8` rows:
  `8 * n_vocab * 4` bytes (about 8 MB for a 248k vocabulary), no prompt-sized
  copy. Sequential adapter verifiers copy each row's logits.
- No new persistent multi-GiB caches are introduced. Draft models are loaded
  only with an explicit `--draft-model` path, run on one CPU runner with an f16
  KV cache sized to the target capacity, and are shared across slots.
- Replay-rewind adapters (`qwen4exp`) include replay time in the cost gate, so a long-context unproductive probe is
  followed by the adaptive cooldown and normally disabled after four strikes.
  Prefer `--speculative prompt` on contexts where draft acceptance is unknown,
  and keep `--draft-max` moderate (2-4) for replay-rewind adapters.

## Tests

- `loki-engine/src/speculative.rs`: mode parsing, prompt-lookup longest/recent/
  self-match rules, gate cooldowns/strong-round tolerance, profitability,
  greedy verification accept/mismatch/penalty/shape cases.
- Runner parity tests: `qwen4exp_verify_batch_matches_sequential_rows_and_rewinds`,
  `muse_verify_batch_matches_sequential_rows_and_rewinds`,
  (rows bit-identical to
  sequential forwards, rewind continuation, invalid token/position/capacity).
- Engine integration: `muse_engine_speculative_parity_stream_cache_and_disables`
  (prompt-lookup runs on Muse-Glimmer, greedy token/content/finish parity,
  streamed deltas, prompt-cache reuse, logprobs/logit-bias/non-greedy disable,
  negative draft/prompt/draft-max config and missing draft model errors).
- GPU fallback: `muse_gpu_adapter_speculative_falls_back_to_standard_decode`
  (when an adapter exists; skipped cleanly without one).
- Serve: `props_reports_adapter_speculative_mode` (`/props` speculative flags).
- Option validation: adapter validators accept `Prompt`/`Auto`/`Draft` modes;
  deferred non-spec options remain rejected; `adapter_draft_model_rejects_incompatible_tokenizer_before_decode`
  checks a draft GGUF with the wrong vocabulary is rejected with `EngineError::DraftModel`
  for a dedicated adapter target before decoding.
- Dense/MoE existing speculative tests remain unchanged.

## Measured performance (synthetic, small runs)

Measured on the development machine (release build, shared desktop, light runs;
medians of 7 iterations after one warmup, 24-token repeated `1..5` prompt,
64 greedy tokens, all speculative tokens verified equal to baseline):

| Model / drafter | `draft_max` | Baseline median | Speculative median | Speedup | Rounds / offered / accepted | Accept rate |
|---|---|---|---|---|---|---|
| Synthetic dense 4-layer 512-hidden cycle model (`spec_adapter_bench cycle`, ~48 MiB F32, greedy output repeats `1..5`) | 4 | 102.674 ms (623.3 tok/s) | 83.838 ms (763.4 tok/s) | **1.225x** | 81 / 318 / 318 | 1.000 |
| Same synthetic cycle model | 8 | 110.981 ms (576.7 tok/s) | 79.437 ms (805.7 tok/s) | **1.397x** | 77 / 371 / 371 | 1.000 |

The dense synthetic cycle model reproduces the batched
row-reuse speedup (1.225x at K=4, 1.397x at K=8). Reproduce with:

```text
cargo run --release -p loki-engine --example spec_adapter_bench -- cycle 4 64 7
cargo run --release -p loki-engine --example spec_adapter_bench -- cycle 8 64 7
```

What the drafts of Qwen4 and Muse-Glimmer gain on the GPU is in
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md) and [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md). The
sequential verification on the CPU was not measured with real models, and no speedup is claimed.
The example never asserts a speed threshold.
