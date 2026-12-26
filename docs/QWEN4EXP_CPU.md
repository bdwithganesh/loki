# Qwen4-35B-A3B (`qwen4exp`) CPU backend

Status: **CPU backend implemented** in `crates/loki-engine/src/qwen4exp/`. The
model loads from a Qwen4-35B-A3B GGUF checkpoint with `general.architecture = qwen4exp`,
validates all metadata and tensor layouts, and runs greedy/sampled text generation on the
existing CPU quantization kernels. A wgpu/WGSL **hybrid GPU runner** for the same
architecture lives in `crates/loki-engine/src/qwen4exp/gpu.rs` (dense weights, recurrent/
attention state and a VRAM routed-expert cache on the GPU; PLE n-gram table and small
routing/selection steps on the CPU) and is documented in
[`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md); `--device cpu` preserves this CPU path
bit-identically. CPU speculative decoding (prompt-lookup / draft GGUF) is supported;
MTP/next-token block-40 drafting/execution, partial per-layer offload, paged KV, slot
and snapshots are still deferred; the loader rejects those options explicitly
instead of silently ignoring them. See [`SPECULATION.md`](SPECULATION.md).

## Geometry and schedule

| Item | Value |
|---|---|
| Checkpoint geometry | hidden 2048, vocab 248,320, context 1,048,576, RMS epsilon 1e-6 |
| Blocks | 41 total: text layers 0..39 + nextn/MTP block 40 (parsed and validated, not executed) |
| Text mixer schedule | 30 gated-delta-rule linear-attention layers, 10 sparse-attention layers at 3, 7, ..., 39 |
| Sparse attention | 16 query heads / 2 KV heads, head dim 256, scale 1/16, partial RoPE on 64 dims (theta 1e7) |
| Indexer | 4 query heads x 128 dims against one pooled key head x 128 dims per 4-token block; budget 2048 tokens = 512 blocks |
| Gated delta rule | 16 key heads / 32 value heads, head dim 128, depthwise causal conv kernel 4, 16 key groups; value head `v` reads key head `v / 2` |
| Hyper-connections | 4 residual streams (width 8192), low-rank 256, per-sublayer norm/down/up/inject |
| MoE | 256 routed experts, top-8, expert width 512, plus one shared expert width 512; every text block |
| Per-layer embedding | PLE on block 1; 16 n-gram hash heads x 128 = 2048; table 160,003,584 rows x 128 in Q5_0 (GGUF) or Q8_0 (legacy v3 containers) |
| Quantization | Q8_0, Q4_K, Q5_K, Q6_K, Q5_0, BF16 and F32, as stored by the checkpoint (the PLE table may be Q5_0 or Q8_0) |

Metadata validation requires the geometry, schedule, PLE and tokenizer keys for this
checkpoint layout (39 `qwen4exp.*` keys, 12 tokenizer keys, `general.architecture` and
`general.type`), derives the n-gram hash constants from the declared specification and
compares them with the stored multipliers/primes/offsets/row count, validates the tokenizer
metadata (GPT-2 BPE, `qwen4` pre-tokenizer, 248,320 tokens, 247,587 merges, special ids
248,044 `<|endoftext|>`, 248,045 `<|im_start|>`, 248,046 `<|im_end|>`), and validates the exact
912-tensor inventory (names, shapes and storage types, including per-layer expert quantization
types and the nextn block tensors). Of the auxiliary keys, only `general.name`,
`general.file_type` and `general.quantization_version` are validated when present and
defaulted when absent; all other non-architecture metadata (sampling/license/description keys,
quantizer imatrix keys and namespaces such as split-file keys) is ignored, so split or
re-quantized files with the same geometry load correctly. Unknown `qwen4exp.*` keys are
rejected explicitly because they may affect geometry or semantics. Every tensor's computed byte range
(`data_offset + offset + byte_len`, checked arithmetic) is verified against the file length
at load, with errors naming the tensor and the needed/available bytes.

## Tensor map and stored layout conventions

Global tensors: `token_embd.weight` [2048, 248320] Q8_0, `output.weight` [2048, 248320] Q8_0,
`output_hc_norm.weight` [8192] F32, `output_hc_down.weight` [8192, 256] Q8_0,
`output_hc_up.weight` [256, 8192] Q8_0, `per_layer_token_embd.weight` [128, 160003584] Q5_0 or
Q8_0 (GGUF checkpoints store Q5_0; legacy v3 `.ninfer` containers store Q8_0 and both decode
row-wise with the same row lookup).

Every block carries its two hyper-connection sets (`hc_attn_*`, `hc_ffn_*`): F32 norm [8192],
down/inject Q8_0 [8192, 260] where rows 0..255 are the low-rank down matrix and rows 256..259
are the four injection rows, and up Q8_0 [256, 8192]. MoE tensors are
`ffn_gate_inp.weight` [2048, 256] F32, `ffn_gate_inp_shexp.weight` [2048] F32, shared
gate/up [2048, 512] Q8_0 + down [512, 2048] Q8_0, and routed `ffn_gate_exps`/`ffn_up_exps`
[2048, 512, 256] + `ffn_down_exps` [512, 2048, 256] (expert-major; gate and up share a type).

Linear-attention layers: `attn_qkv_gate.weight` [2048, 12288] Q8_0 with rows
`q(2048) | k(2048) | v(4096) | z(4096)`, `ssm_beta_alpha.weight` [2048, 64] Q8_0 with rows
`b(32) | a(32)`, `ssm_a` [32] F32 (negative decay rate `-exp(A_log)`), `ssm_dt.bias` [32] F32,
`ssm_conv1d.weight` [4, 8192] F32 (per-channel taps contiguous, oldest first),
`ssm_norm.weight` [128] F32, `ssm_out.weight` [4096, 2048] Q8_0. Value-related rows and
channels are stored in tiled value-head order (even grouped heads then odd grouped heads);
the runner maps them back to the grouped order (`value head v -> key head v / 2`) and gathers
the activation columns into the stored tiled order for `ssm_out`.

Sparse-attention layers: `attn_q.weight` [2048, 8192] Q8_0 with head-interleaved rows
`query(256) | gate(256)` per head, `attn_k.weight`/`attn_v.weight` [2048, 512] Q8_0,
`attn_output.weight` [4096, 2048] Q8_0, `attn_q_norm.weight`/`attn_k_norm.weight` [256] F32,
`indexer.q_proj.weight` [2048, 512] BF16, `indexer.k_proj.weight` [2048, 128] BF16,
`indexer.q_norm.weight`/`indexer.k_norm.weight` [128] F32.

PLE block (block 1): `ple_key.weight` [2048, 8192] Q8_0, `ple_value.weight` [2048, 2048]
Q8_0, `ple_norm_key.weight`/`ple_norm_query.weight`/`ple_norm_conv.weight` [8192] F32,
`ple_conv1d.weight` [4, 8192] BF16 (per-channel taps contiguous, oldest first).

Nextn block 40: the sparse-attention, MoE and hyper-connection tensors plus
`nextn.eh_proj.weight` [4096, 2048] Q8_0, `nextn.enorm.weight` [2048] F32,
`nextn.hnorm.weight` [8192] F32, `nextn.hc_head_norm.weight` [8192] F32,
`nextn.hc_head_down.weight` [8192, 256] Q8_0, `nextn.hc_head_up.weight` [256, 8192] Q8_0.
These are validated but never executed by the text-only CPU runner.

Norm vectors stored in the checkpoint are already direct multiplicative gains (including the
hyper-connection, PLE, attention and indexer norms, and the GDN output norm).

## Forward semantics

Each token is processed sequentially through the 40 text blocks with f32 activations (the
reference engine runs the same math with reduced-precision activations and KV):

1. Embed the token (Q8_0 row lookup), expand into four identical streams of 2048 values.
2. For each block:
   - On block 1 only: run the PLE layer. The 16 n-gram row ids are hashed from the current
     token and its two predecessors (EOS-delimited; initialized to 248,044), looked up as 128
     Q5_0 or Q8_0 values per head, projected to a shared 8192-wide key and 2048-wide value, gated per
     stream by a signed-sqrt dot product of normalized key/query, normalized again, passed
     through the dilated depthwise convolution (kernel 4, dilation 3, 9-step history) with
     SiLU, and added to the four streams.
   - Hyper-connection read: per-stream RMSNorm over 8192 values, low-rank down/up path
     (down/4, SiLU, up, sigmoid) producing 8192 mixing weights; streams are averaged as
     `mean(sigmoid(weights) * normalized_streams)`; a separate four-row projection produces
     `2 * sigmoid(raw/4)` injection weights.
   - Mixer:
     - **Gated delta rule**: q/k/v/z and beta/alpha projections; depthwise causal conv
       (kernel 4) with SiLU over `q|k|v`; L2 normalization of q and k per head and q scaling by
       `1/sqrt(128)`; `g = ssm_a * softplus(a + dt_bias)` and `beta = sigmoid(b)`; per value
       head `S = exp(g) * S`, `delta = beta * (v - S^T k)`, `S += k outer delta`, `o = S^T q`;
       gated RMSNorm with the 128-wide weight and `sigmoid(z)` output gate; output projection.
     - **Sparse attention**: q/k norms (256-wide), partial RoPE over the first 64 dimensions
       of q, k, indexer q and pooled indexer keys; append k/v to the per-layer f32 KV cache;
       pool raw indexer keys by mean over complete 4-token blocks, apply the 128-wide key
       norm and RoPE at the block start position; score blocks by
       `sum_heads(relu(q_h . pooled_key)) / sqrt(128)`, take the top 512 complete blocks
       (all blocks when the context is at most 2048 tokens) plus the incomplete tail;
       f32 softmax attention over the selected positions with 8 query heads per KV head;
       multiply by `sigmoid(gate)` and project.
   - Hyper-connection write: `stream[d] += mixer_out[d] * inject_weight[stream]`.
   - Hyper-connection read for the FFN input, then MoE: softmax over 256 router logits,
     top-8, renormalized routing weights; shared expert gated by a sigmoid score; routed
     experts in routing-rank order (`silu(gate) * up` then down), accumulated in f32 and
     added to the shared expert output.
   - Hyper-connection write of the MoE output.
3. Final hyper-connection read collapses the four streams to 2048 values; the output head
   produces 248,320 f32 logits.

Stop tokens are 248,046 (`<|im_end|>`) and 248,044 (`<|endoftext|>`). The CPU runner keeps
the GDN convolution and delta state, the QSA KV cache and indexer pooled rows/tail, and the
PLE convolution history and n-gram context per slot; token processing is sequential (no
cross-token batching in the first implementation).

## Tokenizer and chat rendering

`loki-tokenizer` uses the `qwen4` pre-tokenizer pattern (combining marks stay with letters,
digits are split per character), with the existing GPT-2 byte-level BPE merge loop. Special
tokens 248,044..248,076 are control tokens; PAD slots above the vocabulary are unused type 5.

The embedded chat template uses a `generation` loss-mask block that generic Jinja engines
without that extension reject, so `loki-engine` renders the Qwen4 chat layout natively when the
template markers are present. It supports system/developer/user/assistant/tool messages,
assistant reasoning blocks, `enable_thinking`, `reasoning_effort`, `preserve_thinking`, tool
definitions and tool calls. Tool definitions, tool-call arguments and object/array content are
serialized as JSON with the embedded template's spacing (`", "` / `": "`), insertion-order
keys and literal UTF-8 text (standard escapes only). With thinking disabled (`--no-thinking` /
`enable_thinking=false`) the generation prefix ends with the open think tag
immediately followed by the close think tag; with thinking enabled it ends with the
open think tag only. For a single user prompt of
"What is the capital of France? Answer with one word." the rendered prompt tokenizes to 35
tokens, matching the reference prompt token count; the Eiffel prompt below renders to 33.

## Engine and CLI integration

- `Engine::load` probes `general.architecture = qwen4exp` before the legacy configuration
  parser, validates metadata and tensors, and builds `Qwen4ExpRunner` slots for the CPU
  path. `Device::Cpu` (and `--gpu-layers 0`) select the CPU runner with label
  `cpu (qwen4exp)`. `Device::Gpu` and `Device::Auto` select the wgpu hybrid runner when
  the `gpu` feature is compiled and a matching adapter is visible (`Device::Auto` falls
  back to the CPU runner on machines without an adapter); its label, VRAM layout and
  operation coverage are reported through `ModelInfo.backend` and
  `ModelInfo.qwen4exp.gpu` and documented in [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md).
- Canonical Qwen4-35B-A3B **legacy v3 containers** (`.ninfer`) load directly: `loki-formats`
  parses the container header/metadata, synthesizes the same GGUF metadata (tokenizer and chat
  template come from embedded container resources) and maps/transforms the 912 tensors into a
  read-only virtual `GgufFile` (`ModelInfo.format = "legacy_v3"`, `general.source_format =
  "legacy_v3"`). Direct loading materializes 14,611,213,824 bytes (13.61 GiB: gate/up
  de-interleave, head/row reorders, concats, casts and `-exp`/`+1` transforms) inside the default
  16 GiB budget while the 21.76 GiB Q8_0 PLE table and routed down experts stay zero-copy;
  `loki convert` streams the same transforms to a canonical GGUF without whole-tensor copies
  (a preflight line prints the estimated output size and fallbacks; block-incompatible
  already-quantized rows such as the Q8_0 PLE table under `--quant q4_k_m` keep their source
  quantization instead of being inflated to F32).
  Other legacy v3 architectures are inspect-only (`docs/MODEL_FORMATS.md`).
- `loki info` reports the usual model fields plus a `qwen4exp` summary (30 GDN + 10 sparse
  layers, 1 nextn block, 256 experts top-8 + shared, PLE heads/table rows, indexer budget)
  and the file/tensor byte counts. `loki info` and serve `/props` report the actual KV cache
  type as `f32` for `qwen4exp` (the CPU runner stores f32 KV rows; the internal snapshot
  placeholder is never exposed).
- `loki run <gguf> --device cpu|auto --messages ...` / `--system ...` / `--no-thinking` /
  `--raw` / `--greedy` / `--max-tokens` work through the normal sampling, streaming, stop-token
  and chat paths; the embedded tokenizer and chat renderer are reused. `loki serve` uses the
  same loader with its default CPU-capable options (`/health`, `/props` and
  `/v1/chat/completions` were smoke-tested: the France chat request returns `Paris` with
  `finish_reason: stop`).
- Deferred features still fail fast with `EngineError::UnsupportedFeature` naming the
  flag: `--kv-type int8` (the runner always uses f32 KV), `--kv-page-dir` /
  `--kv-pool-mib` / `--kv-page-kib`, `--prompt-cache-dir`, GPU MoE expert
  format/fast-path flags, non-default GPU weight formats, partial GPU layer offload
  (`--gpu-layers N` with `1 <= N < 40`), and the snapshot APIs. CPU speculative
  decoding (`--speculative auto|prompt|draft` + `--draft-model`) is supported; the wgpu
  hybrid runner accepts those options and falls back to standard decode. On the CPU-only
  path (`--device cpu` or
  `--gpu-layers 0`), GPU options such as `--gpu-layers auto`/`N > 0`, explicit
  `--vram-budget-mib` and `--moe-expert-cache-mib` are also rejected. On the wgpu hybrid
  path `--vram-budget-mib` and `--moe-expert-cache-mib` are validated instead (see
  [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md)). `EngineOptions` callers that leave `gpu_layers`
  at its `All` default on a CPU device keep the CPU runner; `Device::Auto` with `All`
  picks the GPU when available.

## Slot state

| Component | Per slot |
|---|---|
| GDN layers (30) | per layer: conv history 8192 x 3 f32 (96 KiB) + delta matrix 32 x 128 x 128 f32 (2 MiB) = 2.094 MiB/layer, **62.81 MiB** for 30 layers |
| PLE | conv history 8192 x 9 f32 = **0.28 MiB** (288 KiB) + 2-token n-gram context |
| Fixed state total | **63.09 MiB** (~63.1 MiB) |
| Sparse layers (10) | f32 KV cache 4 KiB per token per layer (40 KiB/token) + pooled indexer rows 128 B/token/layer + tail 128 f32/layer; at 512 positions ≈ **20.63 MiB** (20.0 MiB KV + 0.63 MiB pooled/tail) |
| Logits/scratch | 248,320 f32 logits (~1 MiB) plus per-call scratch |

The state estimate reported by `loki info` (`kv_cache_bytes`) includes the fixed GDN/PLE
state and the capacity-proportional sparse KV/indexer storage. KV growth is lazy, so a large
configured capacity does not allocate unused cache rows.

## Verification

CPU-only unit tests cover:

- metadata validation (required geometry/schedule/tokenizer keys, ignored auxiliary/split
  keys, rejected missing required keys, corrupt geometry values and unknown `qwen4exp.*`
  keys), tensor bounds helper (truncated/overflowing ranges), key/shape/type inventory (912
  tensors), PLE n-gram constant derivation and row-count arithmetic;
- n-gram row ids including EOS cuts, wrapping u64 arithmetic and the stored multiplier
  vectors;
- RMSNorm (rows and per-stream groups), L2 norm, partial RoPE, gated delta step against an
  explicit matrix reference, GDN output norm, softplus/gates/sigmoid/SiLU;
- causal/dilated convolution steps and history advance;
- hyper-connection mixing/injection/write math, MoE routing (softmax, top-k ties,
  renormalization), indexer per-block scoring, top-k block selection, attended position
  construction and dense equivalence for every position up to 2048 tokens;
- tokenizer `qwen4` pre-tokenization (combining marks), extra stop ids, native chat rendering
  for thinking-off/on/conflict and role handling, and the `ThinkParser`;
- golden chat-template renders for tools definitions (multiple tools, nested parameters,
  non-ASCII text, insertion-order keys), assistant tool calls with nested JSON arguments,
  tool-result reordering, object/array content values and reasoning arrays, matching the
  embedded template's JSON spacing, UTF-8 text and key order.

Synthetic tests (always run, no real checkpoint needed) build a tiny two-layer `qwen4exp`
GGUF in memory (tiny hidden/head/vocab/expert dims, one gated-delta layer + one sparse layer
with PLE) and cover forward/token-by-token prefill equality, greedy argmax determinism, state
reset, rewind replay and invalid rewind positions, empty/single-token prefill errors, EOS
tokens in the PLE context, invalid tokens, position mismatches and capacity overflow. A
separate test writes a truncated GGUF and asserts `Engine::load` fails early.

Real-checkpoint tests live in `crates/loki-engine/tests/qwen4exp.rs` and run only when
`LOKI_QWEN4EXP_MODEL` points to the GGUF (otherwise each prints a skip line and returns; the
default workspace run stays self-contained):

- metadata and tensor validation, `loki info` summary fields including `kv_type = "f32"`,
  exact golden 35-token France and 33-token Eiffel rendered prompt id vectors, and stop ids
  248,046 + 248,044;
- France greedy: generated tokens `[57590, 248046]` with EOS ignored; the normal run stops on
  248,046 and emits `Paris`, matching the reference output `Paris<|im_end|>` (the terminal
  stop token is not part of the Loki text output); a stop-string request with logprobs and a
  fixed-seed non-greedy request exercise those paths;
- Eiffel 64-token greedy run: the first 15 tokens match the reference token-for-token
  (golden prefix `[760, 242476, 300, 21262, 12965, 383, 279, 53723, 401, 20403, 303, 11751,
  11, 9338, 11]`, text "The Eiffel Tower stands on the Champ de Mars in Paris, France,"). The
  first divergence is token 16 (0-based 15): the f32 CPU path chose token 5995 (" designed",
  log-probability -0.9156) while the runner-up token 3055 (" along", log-probability -1.0273)
  is only 0.1117 nats behind, and the reduced-precision reference chose " along". The test
  asserts the 15-token prefix, the chosen/runner-up ids and the near-tie gap; the strict
  full-64-token comparison is available via `LOKI_QWEN4EXP_STRICT_LONG=1` and the measured
  result is documented here. Reduced-precision reference variants behave the same way:
  switching the reference to an int8 KV cache makes it choose token 5995 (" designed") as well
  and share 22 initial tokens with the f32 CPU path, while keeping the GDN recurrent state in
  fp16 moves its first divergence to token 22. The divergence is therefore at a
  precision-sensitive near-tie rather than a structural mismatch;
- deferred-option rejection on the CPU path (int8 KV, `Fixed(n > 0)`, `Auto`
  layers, paged KV, snapshots, speculative, MoE format, VRAM budget), GPU-path
  option validation and `Device::Auto` resolution (GPU hybrid when an adapter is
  visible, CPU fallback otherwise); the real GPU smoke/speed test and synthetic
  GPU-vs-CPU parity test live in the same file and are described in
  [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md).

The measured CPU results on this machine (Windows 11, Ryzen 9 7950X, 96 GiB RAM, 12 worker
threads, `target/release/loki.exe`) are in the next section.

## Measured CPU performance

Machine: Windows 11, Ryzen 9 7950X (12 worker threads), 96 GiB DDR5, release build
(`loki-cli`), one slot, context capacity 512, greedy decoding. Timings are from the CLI
statistics line; total wall time adds process startup and model load.

| Measurement | Result |
|---|---|
| `loki info` (header/metadata/tensor validation) | 1.48 s wall |
| `loki run` load line (mmap, validation, runner init) | 0.28–0.36 s |
| France chat prompt (35 tokens), OS file cache warm | prefill 4.56 s (**7.7 tok/s**), first decode token 106.5 ms (**9.39 tok/s**), 6.23 s wall |
| Eiffel chat prompt (33 tokens) + 64 greedy tokens, warm | prefill 4.62–4.72 s (**7.0–7.1 tok/s**), decode 7.17–7.25 s (**8.83–8.93 tok/s**), 13.8–14.1 s wall |
| Raw 5-token prompt + 32 greedy tokens, warm | prefill 1.25 s (**4.0 tok/s**), decode 4.06 s (**7.88 tok/s**), 6.95 s wall |
| Same runs with a cold OS file cache (first touch of active weights) | roughly **0.5–1.0 tok/s** for both prefill and decode; a single 5-token prompt + 32 tokens took 41.9 s wall and the 35-token France run took 36.7 s |
| `loki info` reported slot estimate at 512 positions | 83.73 MiB (63.09 MiB fixed GDN/PLE state + 20.63 MiB sparse KV/indexer growth + tails) |

The workload reads roughly 3 GB of active weights per token (output head ~540 MB, GDN
projections ~1.1 GB, routed experts ~0.6 GB, shared expert/attention/hyper-connection
projections the remainder, plus the Q5_0/Q8_0 n-gram table row lookup). Warm decode therefore
runs at roughly 25–30 GB/s of effective weight traffic, close to the memory-bandwidth limit
of this single socket. Prefill processes prompt tokens sequentially (no cross-token
batching), so its per-token cost is similar to decode until the output head and attention
costs shift the balance. First-touch page faults from disk dominate unscientific first runs;
the cold numbers above are reported for honesty, and the warm numbers are the steady-state
CPU result. The wgpu hybrid GPU runner's measured GPU vs CPU numbers are reported separately
in [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md).

## Limits and deferred work

- GPU/hybrid execution is implemented as the wgpu/WGSL hybrid runner documented in
  [`QWEN4EXP_GPU.md`](QWEN4EXP_GPU.md) (dense weights, recurrent/attention state and a
  VRAM routed-expert cache on the GPU; 14 GiB PLE table lookup and small routing/selection
  steps on the CPU). Partial per-layer offload (`1 <= N < 40`) is not implemented.
- MTP/nextn block 40 is parsed and validated but not executed; CPU speculative decoding
  (prompt-lookup / draft GGUF) is supported while the GPU hybrid runner falls back to
  standard decode.
- Image input needs `--mmproj`; see [VISION.md](VISION.md).
- Paged KV, slot snapshots/persistent prompt caches and int8 KV are not implemented on this CPU
  backend (int8 KV is available on the GPU runner; see [QWEN4EXP_GPU.md](QWEN4EXP_GPU.md)); the
  CPU runners use an in-memory f32 KV cache.
- Sparse indexer selection beyond the 2048-token dense-equivalent range is covered by unit
  tests (selection, causality, tail handling) but has not been benchmarked on a real
  long-context prompt; the f32 CPU path is expected to be slow at long contexts because
  attention and indexer scoring run sequentially per token.
- Numerical differences against the reduced-precision reference engine are expected on
  near-ties; the first 15 Eiffel tokens and the exact France output above are the measured
  parity evidence for this checkpoint.
- `loki-engine` with `--no-default-features` has pre-existing build issues unrelated to this
  backend; the normal workspace and release builds are the verified targets.
