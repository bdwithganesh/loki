# MiMo-V2.6-Flash (`mimo2`) CPU backend

Status: **CPU-only text inference implemented** in `crates/loki-engine/src/mimo2/`.
The model loads from a `mimo2` GGUF checkpoint (`general.architecture = mimo2`),
strictly validates the metadata and tensor inventory, and runs greedy/sampled text
generation on the existing CPU quantization kernels. GPU execution, hybrid offload,
NextN/MTP drafting, speculative decoding, paged KV, slot snapshots, int8 KV and
vision/audio input are deferred; the loader rejects those options explicitly instead
of silently ignoring them.

## Geometry and schedule

| Item | Value |
|---|---|
| Checkpoint geometry | hidden 4096, vocab 152,576, context 1,048,576, dense FF 16,384, RMS epsilon 1e-6 |
| Blocks | 51 total: 48 main text layers (0..47) + 3 NextN/MTP blocks (48..50, parsed and validated, not executed) |
| Attention schedule | full attention at blocks 0, 5, 11, 17, 23, 29, 35, 41, 47 (9 blocks, 4 KV heads, no sinks); sliding-window attention on the remaining 39 main layers + 3 NextN blocks (42 blocks, 8 KV heads, sinks) |
| Attention heads | 64 query heads, query/key head dim 192, value head dim 128; logit scale `1/sqrt(192)`; GQA groups 16 (full) / 8 (sliding) |
| RoPE | partial rotary embedding on the first 64 dims of every Q/K head (split-half pairing); theta 1e7 on full layers, 1e4 on sliding layers |
| Sliding window | metadata `attention.sliding_window = 128`; attended span 129 positions (128 previous + query, matching the reference mask `q - kv <= 128`); ring capacity 129 |
| Value scaling | `attention.value_scale = 0.707` applied to V after the V projection and before the KV cache store |
| Attention sinks | `attn_sinks.weight [64]` F32 on every sliding-window block (raw logit column included in the softmax denominator and dropped); full layers have no sink tensor |
| FFN schedule | dense SwiGLU on blocks 0, 48, 49, 50 (width 16,384); routed MoE on blocks 1..47 |
| MoE | 256 routed experts, top-8; expert width 2,048; sigmoid gating (`expert_gating_func = 2`), selection score `sigmoid(logits) + exp_probs_b.bias`, weights from unbiased `sigmoid(logits)` normalized by `sum + 1e-20` (routed scaling 1.0); no shared expert; grouping `n_group = 1`, `topk_group = 1` (no-op) |
| Quantization | matrix tensors accept any supported GGML storage type with block-aligned rows; the reference checkpoint uses Q8_0 (embeddings/head/attention/dense FFN), Q3_K (expert gate/up), Q4_K (expert down, blocks 3..47) and Q5_K (expert down, blocks 1..2); norms, sinks, router weights/bias and NextN norms are F32 |

## Metadata validation

Metadata validation requires 34 keys: 22 `mimo2.*` architecture keys
(`block_count`, `context_length`, `embedding_length`, `feed_forward_length`,
`attention.head_count`, `attention.head_count_kv`, `attention.key_length`,
`attention.value_length`, `attention.sliding_window`,
`attention.sliding_window_pattern`, `attention.layer_norm_rms_epsilon`,
`attention.value_scale`, `rope.freq_base`, `rope.freq_base_swa`,
`rope.dimension_count`, `expert_count`, `expert_used_count`,
`expert_feed_forward_length`, `expert_group_count`, `expert_group_used_count`,
`expert_gating_func`, `nextn_predict_layers`), 10 tokenizer keys (`model`, `pre`,
`tokens`, `token_type`, `merges`, `eos_token_id`, `padding_token_id`,
`add_bos_token`, `add_eos_token`, `chat_template`) and `general.architecture` +
`general.type`. Optional `general.name`, `general.file_type` and
`general.quantization_version` (must be 2 when present) are validated when present.
Other namespaces (`caliper.*`, sampling/license/tags/size-label keys, split-file
keys) are ignored; unknown `mimo2.*` keys are rejected.

Geometry is checked against the implemented constants (51 blocks, 3 NextN layers,
4096 hidden, 152,576 vocab, 16,384 dense FF, 64 heads, 192/128 key/value head dims,
64 rotary dims, 256 experts top-8, 2,048 expert FF, gating 2, value scale within
1e-4 of 0.707, epsilon 1e-6, theta 1e7 / 1e4, sliding window 128). The 51-entry
`sliding_window_pattern` must be exactly 0 on the nine full-attention blocks and 1
elsewhere; the 51-entry `head_count_kv` must be 4 on full blocks and 8 on sliding
blocks. Tokenizer metadata must be GPT-2 BPE with `pre = qwen2`, 152,576 tokens,
152,576 token types, 151,387 merges, eos id 151,645, padding id 151,643,
`add_bos_token = false`, `add_eos_token = false`, a non-empty chat template, and the
expected special token strings at 151,643 (`<|endoftext|>`), 151,644
(`<|im_start|>`), 151,645 (`<|im_end|>`), 151,657 (`<tool_call>`), 151,658
(`</tool_call>`), 151,667 (`<think>`) and 151,668 (`</think>`).

## Tensor map and layout

The 508-tensor inventory is derived from the geometry fields and validated exactly
(names, dimensions, storage rules, and checked tensor byte ranges against the file
length):

- Global: `token_embd.weight [4096, 152576]`, `output.weight [4096, 152576]`
  (untied), `output_norm.weight [4096]` F32.
- Every block 0..50: `attn_norm.weight`, `ffn_norm.weight` [4096] F32;
  `attn_output.weight [8192, 4096]`; fused `attn_qkv.weight [4096, 13568]` on full
  blocks and `[4096, 14848]` on sliding blocks.
- Sliding blocks (42): `attn_sinks.weight [64]` F32.
- Dense blocks 0, 48, 49, 50: `ffn_gate.weight [4096, 16384]`,
  `ffn_up.weight [4096, 16384]`, `ffn_down.weight [16384, 4096]`.
- MoE blocks 1..47: `ffn_gate_inp.weight [4096, 256]` F32,
  `exp_probs_b.bias [256]` F32, `ffn_gate_exps.weight [4096, 2048, 256]`,
  `ffn_up_exps.weight [4096, 2048, 256]`, `ffn_down_exps.weight [2048, 4096, 256]`
  (expert-major; gate/up share one storage type per block; down may use a different
  type per block).
- NextN blocks 48..50 (in addition to the block tensors above):
  `nextn.eh_proj.weight [8192, 4096]`, `nextn.enorm.weight [4096]` F32,
  `nextn.hnorm.weight [4096]` F32, `layer_output_norm.weight [4096]` F32.

Fused `attn_qkv` rows are contiguous `[Q | K | V]`: Q rows `0..12288` (64 heads x
192), K rows `12288..12288 + kv*192` (768 full / 1536 sliding), V rows
`next..next + kv*128` (512 full / 1024 sliding). Q is reshaped `[64][192]`, K
`[kv][192]`, V `[kv][128]`; `attn_output` consumes `[64][128]` = 8192 values.

## Forward semantics

Each token runs sequentially through the 48 main blocks with f32 activations
(pre-norm residual):

1. Embed the token from `token_embd.weight` (row dequantization).
2. For each main block:
   - `x = RMSNorm(h, attn_norm.weight)` with direct multiplicative gain and
     `rsqrt(mean(x^2) + 1e-6)`.
   - One fused QKV projection over `x`.
   - Partial RoPE on the first 64 dims of each Q and K head with the layer-type
     theta; dims 64..191 are unchanged. Split-half rotation:
     `out[i] = a*cos - b*sin`, `out[i+32] = b*cos + a*sin` for `i in 0..32`.
   - Multiply every V element by `value_scale` (0.707).
   - Store K/V at `pos`: full layers append to a lazily growing f32 cache; sliding
     layers write row `pos % 129` of a fixed ring.
   - Per query head (kv head `h / group`): scores `(q . k) * 1/sqrt(192)` over the
     eligible positions (full: `0..=pos`; sliding: `max(0, pos-128)..=pos`). On
     sliding layers append the raw `attn_sinks[h]` logit, softmax with
     max-subtraction, drop the sink probability. Output is the weighted sum of
     128-wide V rows.
   - Project `attn_output.weight` (8192 -> 4096) and add the residual.
   - `x = RMSNorm(h, ffn_norm.weight)`.
     - Dense block: `down(silu(gate(x)) * up(x))` (16,384 wide) and residual add.
     - MoE block: router `logits = ffn_gate_inp @ x`, `scores = sigmoid(logits)`,
       `choice = scores + exp_probs_b.bias`; top-8 by `choice` (ties prefer the
       lower expert index); weights are unbiased `scores[idx]` normalized by
       `sum + 1e-20`. For each selected expert (ascending expert index):
       `act = silu(gate_e(x)) * up_e(x)` (2,048 wide), `y += w * down_e(act)`, then
       residual add.
3. Final `RMSNorm(h, output_norm.weight)`; if logits are requested, project
   `output.weight` (4096 -> 152,576). No logit scale or softcap.

The NextN/MTP blocks 48..50 and their glue tensors are validated and their norm
vectors loaded, but never executed; `ModelInfo.warnings` reports this on load. A
`loki` load of a real checkpoint reports `cpu (mimo2)` and `kv_type = "f32"`.

### Conventions and decisions

- **Sliding-window boundary**: metadata `sliding_window = 128` is interpreted as
  128 previous tokens + the query = 129-position span (the reference mask allows
  distance <= 128). `swa_prev` and `swa_span` are separate config fields so a
  distance-127 variant would be a one-line change. The committed tiny golden
  fixture uses window 5 (4 previous) and crosses its ring boundary, verifying the
  boundary and ring indexing together.
- **RoPE theta**: the GGUF metadata (1e7 full / 1e4 sliding) is authoritative; the
  older upstream configuration default of 5e6 is not used.
- **Value scale placement**: multiplied into V before cache store (reference
  placement); mathematically equivalent to scaling after the output projection for
  f32 KV, but fixed here so future quantized KV matches the reference.
- **Expert accumulation order**: deterministic ascending expert index; tie-breaks
  choose the lower expert index (documented difference from unordered top-k ties).
- **PAD/unused tokens**: token ids 151,675..152,575 (`[PAD...]`, type 5) are not
  specials and their logits are not masked.

## Slot state

| Component | Per slot |
|---|---|
| Full layers (9) | f32 KV `[pos][4 kv heads][192 + 128]`: 5,120 B/pos/layer = **45 KiB per token** across 9 layers; grows lazily with `pos`, bounded by capacity |
| Sliding layers (39) | fixed f32 ring `129 rows x 8 kv heads x (192 + 128)` per layer = 1,320,960 B/layer x 39 = **49.1 MiB fixed** |
| At capacity 8192 | 377.5 MB full KV + 51.5 MB rings = **429.0 MB (409 MiB) per slot** |

NextN blocks allocate no state. `loki info`/`/props` report the estimate
`9*capacity*4*320*4 + 39*min(capacity,129)*8*320*4` bytes as `kv_cache_bytes` with
`kv_type = "f32"`. The internal snapshot trait label is inert; snapshots are
rejected. `reset()` clears both caches; `rewind(pos)` replays the retained token
prefix from position 0.

## Tokenizer and chat

The checkpoint tokenizer is GPT-2 byte-level BPE with the `qwen2` pre-tokenizer
pattern (already supported by `loki-tokenizer`): 152,576 tokens, 151,387 merges,
special control tokens at 151,643..151,668 and media controls at 151,669..151,674;
`<|im_start|>`/`<|im_end|>`/`<think>`/`</think>`/`<tool_call>`/`</tool_call>` are
atomic special tokens. No BOS/EOS tokens are added automatically. Stop id is
151,645 (`<|im_end|>`); 151,643 (`<|endoftext|>`) is the padding token.

The embedded chat template is rendered through `minijinja` with a custom `tojson`
filter that reproduces Python `json.dumps` semantics (`ensure_ascii`, `indent`,
`separators`, `sort_keys`, default `", "`/`": "` separators, insertion-order keys,
literal UTF-8 when `ensure_ascii=false`, no HTML escaping, lowercase
`\uXXXX`/surrogate escapes when `ensure_ascii=true`). The `minijinja`
`preserve_order` feature keeps object key insertion order. The template renders
`<|im_start|>role\n...<|im_end|>` turns, a leading system tools block
(`<tools>\n{json}\n</tools>`), assistant `<think>reasoning</think>content` plus
`<tool_call><function=NAME>...` blocks, and generation prompt
`<|im_start|>assistant\n` (plus `<think></think>` when `enable_thinking=false`).
`ThinkParser` handles both thinking modes.

Golden fixtures cover four scenarios and assert both the rendered text and exact
token ids: France default (19 ids), France thinking-off (21 ids), tool definitions
+ system message (92 ids), and assistant history with reasoning, tool call and tool
result (36 ids). JSON edge cases (nested objects/arrays, non-ASCII text, emoji,
control characters, `<>&'` characters, separators/indent/sort_keys) are covered by
unit tests.

## Engine and CLI integration

- `Engine::load` probes `general.architecture = mimo2` before the legacy
  configuration parser, validates metadata and tensors, and builds `Mimo2Runner`
  slots. `Device::Auto` resolves to `cpu (mimo2)`; `ModelInfo.mimo2` carries the
  `Mimo2Summary` (layers, schedules, KV heads, dims, experts, ...); `kv_type` is
  reported as `f32`; a non-fatal warning notes that NextN blocks are not executed.
- `loki info` prints the summary via the normal `ModelInfo` JSON; serve `/props`
  reports the backend and `kv_type`; `run`/`chat`/`bench`/`serve`/`tokenize`
  accept the GGUF path like other architectures.
- `loki inspect` lists `mimo2` in its supported GGUF architectures and marks the
  file loadable when all tensor types are supported and tokenizer metadata exists.
- `loki convert` keeps its existing behavior for GGUF inputs (already GGUF; use
  direct loading or `loki quantize`); Hugging Face/SafeTensors conversion for this
  architecture is not implemented (GGUF-only support).
- The CLI rejects explicit non-CPU `--gpu-layers` (`all`, `auto`, `N > 0`) for
  `mimo2` (and `qwen4exp`).
- Deferred options fail fast with `EngineError::UnsupportedFeature` naming the
  architecture: GPU device, hybrid/GPU layers (`Fixed(n > 0)`, `Auto`), speculative
  decoding/draft model, paged KV flags, prompt-cache directory/snapshots, int8 KV
  ("mimo2 uses an f32 KV cache"), MoE expert cache/format/fast-path options, VRAM
  budget and non-default GPU weight formats. Snapshot and speculative verification
  APIs also return clear unsupported errors.

## Verification

Always-run tests (no real checkpoint required):

- `mimo2::config` unit tests: metadata accept/reject cases (missing required keys,
  wrong architecture, corrupt geometry values, wrong schedule arrays, wrong KV-head
  schedule, wrong tokenizer inventory/special ids/empty template, unknown
  `mimo2.*` key, optional general/quantizer keys), tensor byte-range overflow/
  truncation helper, and the derived 508-tensor inventory / summary / tiny
  inventory counts.
- `mimo2::ops` unit tests: RMSNorm vs f64, sigmoid/SiLU/SwiGLU, partial RoPE
  (first 64 dims only, split-half signs, both thetas), sink softmax vs explicit
  softmax over `[scores..., sink]` then drop, sliding-window boundary (distance 128
  eligible, 129 masked, 129-row ring distinctness), attention head with optional
  sink and asymmetric Q/K vs V widths, MoE routing (bias-driven selection, unbiased
  normalized weights, 1e-20 denominator, tie-break, top-8 of 256, ascending expert
  order).
- `mimo2::state` unit tests: layer allocation (text layers only, 1 full + 1 sliding
  in the tiny fixture), byte-size formula, lazy full-cache growth/overwrite, ring
  wrap/modulo reads and reset.
- `tests/mimo2.rs` synthetic tests:
  - tiny fp32 golden parity: all 8 positions match the committed reference logits
    (measured max-abs error **2.38e-7**, argmax matches at every position, ring
    wrap crossed, value scale perturbs output when disabled); batch prefill equals
    token-by-token forward bit-for-bit; rewind replay/reset/empty-prefill/invalid
    token/position/capacity errors;
  - NextN block added to the tiny model is validated (32 tensors), loaded, and
    never executed (logits equal the 2-layer golden output; no NextN state
    allocated);
  - quantized synthetic model (hidden 256, 3 layers: full dense + 2 sliding MoE)
    with Q8_0 attention/embeddings/dense FFN, Q3_K expert gate/up, Q4_K (layer 1)
    and Q5_K (layer 2) expert down, F32 norms/sinks/router; validates inventory,
    runs prefill/token/rewind deterministically, and checks `validate_tensors`
    rejects missing/extra tensors, wrong shapes, non-F32 where F32 is required,
    mismatched expert gate/up types and non-block-aligned matrix rows;
  - chat template render + tokenizer encode match all four golden scenarios
    (France 19, no-think 21, tools 92, assistant history 36 ids) using a sparse
    4.4 KiB tokenizer fixture (227 token strings + 177 merges in original rank
    order extracted from the full checkpoint vocabulary);
  - content-part/media marker rendering and undefined `enable_thinking` behavior;
  - `loki inspect` reports `mimo2` loadable; truncated GGUF is rejected early by
    `Engine::load`.
- `chat.rs` unit tests cover the Python-compatible `tojson` filter (ordering,
  UTF-8, ASCII escaping, surrogate pairs, control characters, no HTML escaping,
  sort_keys, separators, indentation, unknown kwargs) and template tools rendering.
- `generate.rs` unit tests cover deferred-option rejection for `mimo2`.
- `loki-cli` unit test covers the explicit `--gpu-layers` guard for `mimo2` and
  `qwen4exp`.

Env-gated real-checkpoint tests in `crates/loki-engine/tests/mimo2.rs` run only
when `LOKI_MIMO2_MODEL` names a file of exactly 151,608,437,152 bytes (otherwise
they print a skip line and return): metadata/tensor validation, `ModelInfo.mimo2`
summary, `kv_type = "f32"`, NextN warning, chat/tokenizer golden prompts, a short
4-token greedy France run with timing/output logged, and deferred-option rejection
plus `Device::Auto -> cpu (mimo2)`. No real-checkpoint performance numbers are
claimed until the full file is available and those tests are run.

## Performance and memory expectations

The reference checkpoint is 151,608,437,152 bytes (~141.2 GiB: expert pool
144.05 GB including gate/up Q3_K and down K-quants; non-expert weights 7.56 GB
including attention 5.06 GB, dense FFN 0.86 GB, embeddings/head 1.33 GB, routers
0.20 GB and NextN glue 0.11 GB). It does not fit in 96 GiB RAM; weights are
mmap-backed and demand-paged through the OS page cache.

Per decode token the fixed non-expert weights touched are about 5.84 GB (output
head 0.66 GB, attention 4.76 GB, dense block 0 0.21 GB, routers 0.20 GB) plus 8
experts per MoE layer (47 x 8 = 376 experts x ~11.97 MB = 4.50 GB), totaling
roughly **10.34 GB**. With a warm cache and ~30 GB/s effective bandwidth the fixed
part is ~0.19 s; expert hits/misses (NVMe at 3-5 GB/s) dominate when the expert
pool is cold, so roughly 1-3 tok/s warm-cache and ~0.5-1 tok/s cold-ish is the
honest expectation. Prompt prefill is sequential per token in v1 (no cross-token
batching or grouped-expert reuse), so prefill costs about the same per token.
Chunked prefill/grouped MoE and an optional CPU expert LRU cache are deferred.

## Limits and deferred work

- **Deferred**: GPU/hybrid execution and WGSL kernels; NextN/MTP execution and
  speculative verification; paged KV; slot snapshots and prompt-cache directory;
  int8 KV; MoE expert cache/format/fast-path options; chunked prefill/grouped MoE
  CPU optimization and expert cache; vision/audio input (media tokens render only
  as template placeholders, no mmproj support); Hugging Face/SafeTensors
  conversion for `mimo2`.
- **Open probes**: long-context sliding-window boundary parity against other
  engines (distance 128 vs 127; HF semantics implemented, `swa_prev` configurable);
  rope theta 1e7 vs the older 5e6 upstream config default; NextN/MTP drafting
  semantics; unused PAD token logits; value-scale placement with quantized KV
  (currently f32 KV only).
- Long-context cost for the 9 full-attention layers is O(context) per token and
  their f32 KV grows linearly with capacity; use `--ctx-size` to bound memory.
