# Speculative decoding and drafters for dedicated adapters

Scope: lossless greedy speculative decoding through the shared engine decode
loop for both standard dense/MoE models and the dedicated adapters
(`qwen4exp`, `mimo2`, `muse-glimmer`, `deepseek_v41`, `glm5-next`,
`minimaxm31_sakura`). Speculation is opt-in (`--speculative off|auto|prompt|draft`) and only
runs for deterministic greedy requests, with one exception: Qwen4 on the GPU uses
its own draft block by default for every request (`--speculative mtp`, see
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md)).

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
| `mimo2` CPU | Yes | Yes | `Mimo2Runner::verify_batch` (sequential rows) | Replays retained token prefix (including sliding rings) | CPU accepted; rows bit-identical to per-token forwards. |
| `muse-glimmer` CPU | Yes | Yes | `MuseGlimmerRunner::verify_batch` (sequential rows) | Position truncate with sliding-ring retention check | CPU accepted; bounded-window rewind semantics preserved. |
| `deepseek_v41` CPU | Yes | Yes | `DeepSeekV41Runner::verify_batch` (sequential rows) | Replays retained token prefix / state machine | CPU accepted; DSpark tensors remain inert. |
| `glm5-next` CPU | Yes | Yes | `Glm5NextRunner::verify_batch` (sequential rows) | Replays retained token prefix / recurrent state | CPU accepted; MTP block 45 remains inert. |
| `minimaxm31_sakura` CPU | Yes | Yes | `MinimaxM3Runner::verify_batch` (one batched forward producing all `[k, n_vocab]` rows including batched output norm/head) | O(1) positional state truncate | CPU accepted; true batched verification. |
| `Qwen4ExpGpu` | Yes | No (rejected) | The next pass verifies the previous draft while it computes, and draws the next one | n/a | Works for sampled, constrained and logprobs requests too. |
| Other dedicated GPU/hybrid runners (`Mimo2Gpu`/`Mimo2Hybrid`, `MuseGlimmerGpu`/`Hybrid`, `DeepSeekV41Gpu`, `Glm5NextGpu`/`Hybrid`, `minimaxm31_sakura` GPU hybrid) | Options accepted | Options accepted | Not implemented -> clean fallback to standard greedy decode | n/a | Requests still succeed with `speculative_rounds: 0`; bounded by existing GPU/hybrid memory limits. |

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
rejection. There is no GPU draft model and only one draft KV slot.

### MTP / NextN / DSpark / DFlash2 status

Only the Qwen4 block is executed; no draft-quality claim is made for these paths:

| Model | Validated evidence in repo | Execution status |
|---|---|---|
| `mimo2` NextN blocks 48..50 | Config/inventory validates blocks, `nextn.eh_proj.weight`, `enorm`/`hnorm`/`layer_output_norm` norms are loaded, tiny golden confirms text-only logits unchanged; no state allocated for NextN. | Deferred. Roadmap below. |
| `qwen4exp` MTP block 40 | Geometry/inventory validates block 40 (QSA + MoE + hyper-connection tensors) plus `nextn.eh_proj`, `enorm`, `hnorm`, `hc_head_norm/down/up`; legacy v3 mapper materializes them. | Executed by the GPU backend (`--speculative mtp`, the default there); not executed on the CPU. |
| `glm5-next` MTP block 45 | Geometry/inventory validates 29 block-45 tensors (`nextn.eh_proj/enorm/hnorm/shared_head_norm`, MLA/indexer/MoE) when `nextn_predict_layers = 1`. | Deferred. |
| `deepseek_v41` DSpark | 75 `dspark.*` tensors mapped/validated inert in the virtual GGUF. | Deferred; needs DSpark noise schedule/draft forward. |
| `muse-glimmer` DFlash2 | External drafter is not a local GGUF architecture; no local artifact/reference in this tree. | Deferred. |
| `minimaxm31_sakura` DSpark | External `dspark/model-dspark-00001.safetensors` is inspect-only; draft forward schedule not wired. | Deferred. |

MTP/NextN roadmap (for a follow-up with the real artifacts and a reference
oracle; the environment used here had neither a standalone MTP GGUF artifact
nor the reference architecture documentation beyond the tensor inventories):

1. **Hidden-state capture:** expose the target post-block hidden state (before
   final norm) from `Mimo2Runner::forward_layers` / `Qwen4ExpRunner::forward_inner`
   without allocating a per-token hidden cache; keep only the last state plus
   any verify-round journal needed for rollback.
2. **NextN KV state:** allocate per-slot sliding-ring state for the NextN
   blocks only when MTP is enabled (MiMo2: one 129-row ring per active block,
   ~1.3 MB/block/slot; allocate lazily so default memory is unchanged). Journal
   overwritten ring rows during verification and restore on rejected drafts.
3. **Block forward:** for MiMo2 block 48+, compute
   `x = eh_proj(concat(enorm(embed(next_token)), hnorm(hidden)))`, run the same
   dense sliding-attention/FFN block math as main sliding layers at the current
   position, normalize with `layer_output_norm`, then share the output head for
   candidate logits (exact concat order/norm placement must be pinned against a
   reference implementation first).
4. **Proposal + verification:** always include the target's free greedy next
   token, add block-48 (then chained blocks 49/50 if the reference semantics are
   pinned) proposals up to `draft_max`, verify through the existing batched
   `verify_tokens` path with the same greedy parity tests used above, and gate
   with measured economics.
5. **Artifacts:** gate real-model MTP tests behind env vars and keep synthetic
   tiny fixtures deterministic; do not enable by default without measured
   acceptance.

## Resource limits and 12 GB guidance

- Verification buffers are bounded by `SPEC_MAX_DRAFTS = 8` rows:
  `8 * n_vocab * 4` bytes (about 8 MB for a 248k vocabulary), no prompt-sized
  copy. Sequential adapter verifiers copy each row's logits; batched Minimax
  allocates one norm buffer of `k * hidden`.
- No new persistent multi-GiB caches are introduced. Draft models are loaded
  only with an explicit `--draft-model` path, run on one CPU runner with an f16
  KV cache sized to the target capacity, and are shared across slots.
- Dedicated adapter CPU state memory is unchanged (`qwen4exp` f32
  recurrent/KV/indexer/PLE state, `mimo2` f32 KV + rings, `muse-glimmer` f32
  KV/rings, `deepseek_v41` latent/Engram state, `glm5-next` f32 KDA/MLA state,
  `minimaxm31_sakura` f16 KV + f32 indexer state + configured expert cache).
  MTP KV/journal state is not allocated while MTP is unimplemented.
- Replay-rewind adapters (`qwen4exp`, `mimo2`, `deepseek_v41`, `glm5-next`)
  include replay time in the cost gate, so a long-context unproductive probe is
  followed by the adaptive cooldown and normally disabled after four strikes.
  Prefer `--speculative prompt` on contexts where draft acceptance is unknown,
  and keep `--draft-max` moderate (2-4) for replay-rewind adapters.
- Dedicated GPU/hybrid backends fall back to standard decode today, so enabling
  speculation there adds no extra VRAM.

## Tests

- `loki-engine/src/speculative.rs`: mode parsing, prompt-lookup longest/recent/
  self-match rules, gate cooldowns/strong-round tolerance, profitability,
  greedy verification accept/mismatch/penalty/shape cases.
- Runner parity tests: `qwen4exp_verify_batch_matches_sequential_rows_and_rewinds`,
  `mimo2_verify_batch_matches_sequential_and_rewinds`,
  `muse_verify_batch_matches_sequential_rows_and_rewinds`,
  `deepseek_verify_batch_matches_sequential_rows_and_rewinds`,
  `glm5_verify_batch_matches_sequential_rows_and_rewinds`,
  `tiny_runner_verify_batch_matches_sequential_logits` (rows bit-identical to
  sequential forwards, rewind continuation, invalid token/position/capacity).
- Engine integration: `tiny_engine_adapter_speculative_parity_stream_cache_and_disables`
  (Minimax adapter prompt-lookup runs, greedy token/content/finish parity,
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
| Committed `minimaxm3_tiny.gguf` fixture, prompt-lookup | 4 | 2.784 ms (22,991.8 tok/s) | 3.050 ms (20,983.6 tok/s) | **0.913x** | 10 / 40 / 0 | 0.000 |

The tiny Minimax fixture is cache-resident and emits non-repeating tokens, so
the gate probes then stops with no accepted drafts and slight overhead (honest
negative result). The dense synthetic cycle model reproduces the batched
row-reuse speedup (1.225x at K=4, 1.397x at K=8). Reproduce with:

```text
cargo run --release -p loki-engine --example spec_adapter_bench -- cycle 4 64 7
cargo run --release -p loki-engine --example spec_adapter_bench -- cycle 8 64 7
cargo run --release -p loki-engine --example spec_adapter_bench
```

Real-model adapter speedup was not measured here and is not claimed; the
sequential-verification adapters (`qwen4exp`, `mimo2`, `muse-glimmer`,
`deepseek_v41`, `glm5-next`) are expected to benefit mainly from high-acceptance
repetitive prompts, while `minimaxm31_sakura` uses true batched verification.
The example never asserts a speed threshold.
