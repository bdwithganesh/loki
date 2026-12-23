# Muse-Glimmer 1.5 30B (`muse-glimmer`) CPU backend

Status: **CPU and wgpu GPU/hybrid text inference implemented** in
`crates/loki-engine/src/muse_glimmer/`. The model loads from a GGUF checkpoint
with `general.architecture = muse-glimmer`, validates the full metadata and
tensor contract, and runs greedy/sampled text generation through the existing
CPU quantization kernels and engine/CLI/serve paths. The CPU runner is
unchanged and bit-identical; a separate wgpu/WGSL GPU/hybrid runner executes
GPU-resident IQ4_XS/Q5_K/Q6_K/F32 layers and hands the residual stream to the
CPU tail when not all layers fit VRAM (see
[`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md)). Image input takes an `mmproj` file
([`VISION.md`](VISION.md)). The DFlash2 drafter/execution, batched prompt prefill, paged KV, slot snapshots, persistent prompt
caches and int8/F16 KV are deferred and rejected by the loader. CPU speculative decoding
(prompt-lookup / draft GGUF) is supported; GPU/hybrid falls back to standard decode. See
[`SPECULATION.md`](SPECULATION.md).

## Geometry and schedule

| Item | Value |
|---|---|
| Checkpoint geometry | hidden 6656, vocab 202,048, layers 52, feed-forward 19,968, context 1,048,576 |
| Attention | 32 query heads / 2 KV heads (GQA group 16), head dim 128, scale `1/sqrt(128)` |
| Layer schedule | 39 sliding-window attention layers (window 2048) + 13 full-attention **NoPE** layers at indices 3, 7, ..., 51 |
| Positional encoding | Sliding layers only: interleaved adjacent-pair RoPE, theta 500,000, layout stored in GGUF (HF `rotate_half` rows un-permuted at conversion) |
| Norms | RMS epsilon 1e-5; post-attention / post-FFN norms epsilon 1e-8; final norm epsilon 1e-5 |
| Output | Untied head (`output.weight`); `0.1961161345243454 * logits`, then `20 * tanh(logits / 20)` |
| Quantization | Supported GGML matrix types (real IQ4_XS file: 365 IQ4_XS + 52 Q5_K + 1 Q6_K + 313 F32 norms); synthetic F32 checkpoints supported |
| Tokenizer | GPT-2 byte-level BPE, `tokenizer.ggml.pre = "llama4"` (GPT-4o/o200k pre-tokenizer) |
| Chat | Embedded Muse-Glimmer template (`<|start|>ROLE [to=RECIPIENT]<|message|>BODY<|eom|>/<|eot|>`), rendered natively |

`MuseGlimmerConfig::from_gguf` requires all of the real checkpoint's architecture
keys (`muse-glimmer.block_count`, `context_length`, `embedding_length`,
`feed_forward_length`, `attention.head_count`, `attention.head_count_kv`,
`attention.key_length`, `attention.value_length`,
`attention.layer_norm_rms_epsilon`, `attention.sliding_window`,
`attention.sliding_window_pattern`, `rope.freq_base`,
`final_logit_softcapping`, `logit_scale`) plus `general.architecture = muse-glimmer`,
`general.type = model` and the tokenizer keys (`model = gpt2`, `pre = llama4`,
`tokens`). Unknown `muse-glimmer.*` keys are rejected; other namespaces
(`general.*` auxiliary/sampling fields, `atomic.*` abliteration metadata,
`quantize.*` importance matrices, split-file keys) are ignored because the
edit/importance metadata is already baked into the stored weights. Geometry is
validated (positive dimensions, `key_length == value_length`, even head dim,
`head_count % head_count_kv == 0`, pattern length == block count, positive
window when any sliding layer exists, finite positive epsilon/theta/scale/cap).
Only for the real 52-layer geometry is the `[sliding, sliding, sliding, full] * 13`
schedule enforced; tiny synthetic fixtures may carry any explicit pattern.
Vocabulary size is derived from `token_embd.weight` `[hidden, vocab]`, and the
optional special ids (`eos_token_id`, `eot_token_id`) must fall inside it.

## Tensor map and stored conventions

Global tensors (3): `token_embd.weight` `[hidden, vocab]`,
`output_norm.weight` `[hidden]` F32, `output.weight` `[hidden, vocab]` (untied).

Per block `blk.N.*` (14, N = 0..51): `attn_norm.weight` `[hidden]` F32,
`attn_q.weight` `[hidden, 4096]`, `attn_k.weight` `[hidden, 256]`,
`attn_v.weight` `[hidden, 256]`, `attn_output.weight` `[4096, hidden]`,
`attn_gate.weight` `[hidden, 4096]`, `attn_q_norm.weight` `[128]` F32,
`attn_k_norm.weight` `[128]` F32, `post_attention_norm.weight` `[hidden]` F32,
`ffn_norm.weight` `[hidden]` F32, `ffn_gate.weight` `[hidden, 19968]`,
`ffn_up.weight` `[hidden, 19968]`, `ffn_down.weight` `[19968, hidden]`,
`post_ffw_norm.weight` `[hidden]` F32. No biases, no MoE/MTP/vision tensors.
`validate_tensors` checks the exact inventory (3 + 14 * layers), every name,
shape, storage type and full-file byte range; norm tensors must be F32 and
matrix tensors must use a supported floating/quantized GGML type.

Stored conventions (already transformed in the GGUF; do not apply HF transforms
again):

- The four centered per-layer norms (`attn_norm`, `post_attention_norm`,
  `ffn_norm`, `post_ffw_norm`) store `1 + weight` gains. `output_norm.weight`
  is an ordinary RMSNorm gain without the shift.
- `attn_q_norm.weight` is synthesized as all `3.87` (`qk_scale_factor`) and
  `attn_k_norm.weight` as all `1.0`. Both are applied as per-head scaleless
  RMSNorm gains (eps 1e-5), absorbing the query scale factor.
- Q/K projection rows are stored in the interleaved GGML-NORM layout
  (`real_0, imag_0, real_1, imag_1, ...`) rather than HF's split-half
  `rotate_half` order. The runner applies adjacent-pair RoPE directly in this
  stored layout. Full-attention layers skip RoPE entirely (NoPE).

## Forward semantics

All activations, residuals, logits and KV rows are f32:

1. Embedding row lookup, then weightless RMSNorm (`eps = 1e-5`): no gain before
   layer 0.
2. For each layer:
   - `h = rms(x, attn_norm)`; project `q = W_q h`, `k = W_k h`, `v = W_v h`.
   - Per-head Q/K RMSNorm with the stored gain vectors (query 3.87, key 1.0),
     then interleaved RoPE on sliding layers only (position `pos`, theta 500k).
   - Store K/V at `pos` in the layer's f32 cache; GQA head `h` reads KV head
     `h / 16`. Sliding layers attend `j in [max(0, pos - 2047), pos]`; full
     layers attend `j in [0, pos]`. Dot product scale `1/sqrt(128)`, f32
     softmax and value accumulation.
   - Gate: `sigmoid(W_gate h)` multiplies the attention output before
     `W_output`; the gate input is the pre-attention normed `h`.
   - `x = residual + rms(attn_out, post_attention_norm, eps = 1e-8)`.
   - FFN: `h2 = rms(x, ffn_norm, eps = 1e-5)`,
     `f = (silu(W_gate h2) * (W_up h2)) W_down`, then
     `x = residual + rms(f, post_ffw_norm, eps = 1e-8)`.
3. Final `h = rms(x, output_norm, eps = 1e-5)`, untied head `logits = W_out h`,
   then multiply by `logit_scale` (0.1961161345243454) followed by
   `softcap * tanh(logits / softcap)` (20.0). The runner leaves logits raw if a
   manually constructed config has neither option.

## KV state and memory

One `SlotState` per engine slot owns f32 K and V tables in the per-position
layout `[kv_head * head_dim]` (256 K floats + 256 V floats = 512 floats =
2 KiB per layer per position for the real geometry):

- Full-attention layers keep every position: `13 * capacity * 512 * 4` bytes
  (26 KiB/token; 208 MiB at 8,192; 3.25 GiB at 131,072; 26 GiB at 1,048,576).
- Sliding layers use a ring of `min(capacity, 2048 + 64)` rows
  (2,112 rows at real capacity): `39 * 2112 * 2048 = 168,689,664` bytes
  (~160.9 MiB) regardless of context above 2,112.
- Total per slot: **386,793,472 bytes** (~368.9 MiB) at 8,192, ~3.41 GiB at
  131,072, ~26.2 GiB at 1,048,576. `max_slots` multiplies memory; each slot owns a
  full `SlotState` and scratch buffers.

`SlotState::rewind(pos)` retains full-layer rows and accepts a rewind only if
every sliding layer still has `high_water - ring_len <= pos - (window - 1)`,
where `high_water` is the highest position written plus one since the last
reset (meaning all positions needed by the next query are still in the ring
and no earlier rewind can have left stale rows); `high_water` never regresses
on rewind, `pos = 0` resets both position and high-water mark, and
`pos > current` errors. `RunnerBackend::rewind` resets on a
refused rewind, and `Engine::generate` checks the runner position after rewind
and falls back to a full prefill from position 0 (`reused = 0`) when the
bounded ring cannot retain the cached prefix. Slot snapshots, persistent prompt
caches and paging are not implemented for this backend and report
`UnsupportedFeature`.

## Tokenizer and chat rendering

- `loki-tokenizer` maps `llama4` (and aliases `gpt-4o`, `kanana2`, `talkie`) to
  the GPT-4o/o200k pre-tokenizer pattern: case-aware word runs, 1–3 digit
  groups, punctuation + `/\r\n` runs, newline handling and whitespace. `llama3`
  and the other existing pre-tokenizers are unchanged. `encode_raw` skips
  prepending BOS when the text already starts with the BOS token literal
  (Muse-Glimmer templates render `<|begin_of_text|>` themselves).
- Special ids: BOS 200000 `<|begin_of_text|>`, EOS 200001 `<|end_of_text|>`,
  `<|eom|>` 200007 (message separator, **not** a stop id), `<|eot|>` 200008
  (registered as an extra stop id at engine load), `<|start|>` 200022,
  `<|message|>` 200023.
- `render_muse_glimmer_template` (in `chat.rs`, dispatched automatically when
  the embedded template contains `atem:function_calls`, `Reasoning effort` and
  `<|start|>system`) reproduces the embedded 290-line template layout natively
  for template-valid inputs because minijinja does not support its
  `{% generation %}` loss-mask block. Output matches the Python Jinja2 oracle
  byte-for-byte for template-valid inputs; Loki-specific extensions are marked
  below and applied before the same layout:
  - the synthetic system preamble (`You are an open source large language model
    trained by Meta Superintelligence Labs`, `Knowledge cutoff`, `Current date`,
    `Reasoning strength`, valid recipients list);
  - first-message system/developer instructions folded into the preamble with
    the four `Reasoning effort` → `Reasoning strength` rewrites; subsequent
    system/developer messages emitted as role messages;
  - reasoning effort `low`=8, `medium`=32, `high`=256, `xhigh`=512 (default),
    aliases `minimal`→`low` and `max`→`xhigh`; unknown values raise
    `Template("Unsupported reasoning_effort: ...")`;
  - no-thinking mode (`enable_thinking = false`, or effort `none`/`off`): uses
    low strength (8) and, when `add_generation_prompt` is true, appends the
    closed empty reasoning message
    `<|start|>assistant to=self<|message|><|eom|><|start|>assistant`;
  - user messages (with optional `render_timestamp` string prefix), assistant
    reasoning (`reasoning_content` or `reasoning`) as `to=self ... <|eom|>`,
    content to user/commentary/self/custom recipients with `end_turn`, ATEM
    tool calls (`<atem:function_calls>...`) with mapping-only arguments and
    typed JSON values, tool results by name or matched `tool_call_id`;
  - tool definitions (function and `namespace` tools, deferred/ eager members,
    `tool_name_only` deferred-render mode, empty parameter schemas and
    `additionalProperties: false` insertion), `response_format` JSON-schema
    instruction, escaping of `<|`, media placeholders, headers and attributes,
    and template-compatible JSON spacing / key order / UTF-8 literals;
  - common template errors (tool message without name/id, non-mapping tool
    arguments).
  - Extensions beyond the embedded Jinja template: reasoning-effort aliases
    `minimal` mapped to `low` and `max` mapped to `xhigh`, and no-thinking
    mode (`none`/`off` effort or `enable_thinking=false`) are handled before
    rendering because the embedded template rejects unknown efforts and has no
    reasoning-off branch (the Python oracle applies the same mapping first).
    OpenAI/Anthropic tool-call history with JSON-string `function.arguments` is
    parsed to a mapping (invalid or non-object strings still raise a template
    error). Namespace tool `tools` must be an array (a truthy non-array value
    raises a template error). Absent optional tool/function names render as
    empty strings rather than `None`. The public
    `render_muse_glimmer_template` uses `<|begin_of_text|>` literally while
    `render_chat_template` substitutes the tokenizer's BOS token.
- `ChatMessage` carries optional `recipient`, `end_turn`, `reasoning`,
  `render_timestamp` and `timestamp` fields for the template branches.
  `timestamp` is a display string only; non-string datetime objects and their
  `strftime` formatting are not representable in `ChatMessage`.
- The native ATEM **output parser** lives in `loki-serve` (`src/output.rs`):
  generated `<|start|>assistant to=RECIPIENT<|message|>...<|eom|>/<|eot|>`
  output is parsed incrementally into reasoning (`to=self`), content
  (`to=commentary`/`to=user`/other recipients), `end_turn` (`<|eot|>`), and
  `<atem:function_calls>`/`<atem:invoke>`/`<atem:parameter>` tool calls for
  OpenAI and Anthropic responses. Streaming and non-streaming share the same
  state machine (identical across arbitrary chunk boundaries), malformed frames
  and blocks pass through literally, and buffers are bounded to 1 MiB per tool
  block. The engine/CLI still emit the raw decoded markup; the Qwen-style
  `ThinkParser` remains for `<think>`/`<mm:think>` models.

## Engine and CLI integration

- `Engine::load` detects `general.architecture = muse-glimmer`, validates
  options, config and tensors, registers the `<|eot|>` stop id, builds
  `MuseGlimmerRunner` slots with backend label `cpu (muse-glimmer)` and reports
  `ModelInfo.kv_type = "f32"` plus a `muse_glimmer` summary (`hidden_size`,
  `vocab_size`, `layers`, `sliding_layers`, `full_attention_layers`, `heads`,
  `kv_heads`, `head_dim`, `intermediate_size`, `sliding_window`,
  `context_length`). `/props` and `loki info` expose the same summary; the GPU
  path adds the optional `gpu` layout object documented in
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md).
- `loki-formats` lists `muse-glimmer` among supported GGUF architectures, so
  `loki inspect` reports `architecture: muse-glimmer`, `loadable: true` and the
  tensor/type inventory for GGUF files. HF SafeTensors/PyTorch directory
  conversion for `muse_glimmer` is deferred; GGUF is the supported input.
- GPU/hybrid options (`--device gpu|auto`, `--gpu-layers N|auto|all`,
  `--vram-budget-mib`) are documented in
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md); the CPU path (`--device cpu` or
  `--gpu-layers 0`) accepts the default-compatible `--gpu-layers all` no-op and
  rejects `--gpu-layers fixed N>0`, `--gpu-layers auto` and
  `--vram-budget-mib`. `ModelInfo.offload` stays `None` for muse-glimmer (the
  dedicated summary/GPU layout is authoritative). Deferred
  options are rejected with `UnsupportedFeature("muse-glimmer: ...")` on both
  paths: persistent prompt-cache directories,
  paged KV flags, int8 KV, MoE cache/format/fast-path options and non-default
  GPU weight formats. Speculative options are accepted: the CPU runner implements
  prompt-lookup/draft verification while GPU/hybrid falls back to standard decode.
  The CLI `--gpu-layers` CPU-only guard still rejects
  `minimaxm31_sakura`, `glm5-next` and `deepseek_v41`; `muse-glimmer` (like
  `mimo2`/`qwen4exp`) now passes explicit GPU-layer requests to the engine.
- Slot snapshot save/restore returns clear unsupported errors on CPU, GPU and
  hybrid paths; speculative verification runs on CPU (GPU/hybrid fall back to
  standard decode).

## Verification

Always-run tests (`cargo test --workspace`):

- `muse_glimmer` unit tests: no-gain RMSNorm, per-head 3.87/1.0 QK norm,
  interleaved RoPE vs HF split-half on the un-permuted layout, gate/SwiGLU,
  softcap range/order, sliding-window bounds, ring lengths/memory formulas,
  rewind boundaries, metadata rejection matrix (missing/unknown/bad fields,
  schedule check, tokenizer constraints, 52-layer schedule).
- Synthetic tiny model oracle: an 8-layer 32-hidden model (window 4, full NoPE
  layers at 3 and 7) and a 6-layer non-multiple-of-4 edge model built from the
  same deterministic seed/LCG specification as an offline HF
  `MuseGlimmerTextModel` oracle. The golden file stores logits for every prompt
  position, a long 80-token prompt (positions across the sliding-ring wrap) and
  greedy sequences. Observed maximum absolute logit difference ≈ 1.8e-6
  (test tolerance 1e-4); token-by-token, full `prefill_batch`, chunked prefill
  and post-reset logits are bitwise identical; greedy ids match HF. Rewind
  replay is bitwise identical and rewind refusal boundaries are checked.
- Tiny tokenizer fixture generated by Python `tokenizers` with the llama4
  pre-tokenizer: exact id parity for ASCII, contractions, digit runs,
  punctuation, newlines, slashes, accented/Latin, CJK, Cyrillic/Greek/Arabic,
  combining marks, emoji and special tokens; BOS dedup; alias pre-types;
  llama3 still differs.
- 34 chat-template golden cases from Python Jinja2 (generation tags stripped,
  reference `tojson`): simple France prompt (823 chars), system rewrite,
  strength-line omission, effort values/aliases, no-thinking variants, assistant
  reasoning/content/recipients/end_turn, consecutive messages, ATEM tool calls
  with nested/typed/escaped arguments, tool results by id/name, complex
  tool/namespace/deferral definitions (both deferred modes), response formats,
  timestamps/escaping, cutoff/date handling and template errors.
- Synthetic engine tests: `Engine::load` metadata/ModeInfo/summary, KV byte
  estimates, stop-id registration (EOS + EOT, not EOM), native chat dispatch,
  greedy parity through `Engine::generate`, the full deferred-option rejection
  matrix, snapshot rejection, safe prompt-cache reuse and far-rewind fallback
  matching a fresh engine.
- GPU/hybrid synthetic tests (feature-gated, clean skip when no adapter):
  F32 and quantized IQ4_XS/Q5_K/Q6_K/F32 kernel parity (tolerances tightened to
  `< 1e-4`, measured ~5.9e-7 F32, ~2.2e-6 quantized, ~7.2e-7 mixed-type,
  ~3.6e-7-9.5e-7 embed/head types), odd-row F32 (vocab 65/FFN 49) and
  multi-block quantized odd-row embed/head (hidden 512, vocab 65) fixtures,
  hybrid splits 1..all, KV ring wrap/rewind, multi-slot concurrency,
  budget/validation negatives, planner matrix/head buffer-limit and `all`
  alias (3 MiB -> 1-layer hybrid) tests, `ModelInfo.offload = None` checks,
  unit tests for the RAII error-scope helper and card-mismatch OOM message /
  retry schedule, Engine integration/labels/summary fields, serve `/props`
  layout, and an env-gated real-checkpoint GPU/CPU greedy + speed test. See
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md).
- `loki-formats` inspect test reports `muse-glimmer` GGUF as loadable; CLI guard
  unit test covers the CPU-only architectures (`minimaxm31_sakura`,
  `glm5-next`, `deepseek_v41`) and accepts explicit GPU layers for `muse-glimmer`.
- Hugging Face Muse-Glimmer synthesis/convert coverage lives in
  `crates/loki-formats/tests/muse_glimmer_hf.rs` (6 tests: metadata/tensor semantics,
  F32/BF16/F16 and PyTorch `.bin` round-trips, multimodal vision-tensor skipping,
  config/tokenizer/tensor rejections, dedicated-HF inspect hints) and
  `crates/loki-engine/tests/muse_glimmer_hf.rs` (direct HF `Engine::load` vs converted
  copy GGUF greedy/logprob parity, q8_0 converted GGUF load, materialization budget).

Full workspace after merging master `55d6a77` and the GPU audit fixes (env
unset): `cargo test --workspace` = **1051 unit/integration + 2 doctests = 1053
passed, 2 ignored** (RTX 4080 zero GPU skips; `loki-engine` 663 passed + 1
ignored including 21 `muse_glimmer`, `loki-serve` 65 including the Muse
`/props` test). No-adapter (`LOKI_GPU_ADAPTER=__no_such_adapter__`, env unset,
`--nocapture`) passes the same 1053 tests with clean GPU/env skip lines
(**154** total: 150 after the master merge + 4 new GPU/skip lines). Release
builds (`loki-cli`, `loki-engine --features fixtures --examples`), dense/paged
regression hashes and real IQ4_XS release tests (including the env-gated chat
greedy golden and the GPU/hybrid real test) pass on the merged tree.

Real-checkpoint tests (`crates/loki-engine/tests/muse_glimmer.rs`) run only
when the `LOKI_MUSE_GLIMMER_MODEL` environment variable points to the GGUF
checkpoint (no workstation path is committed); otherwise each prints a skip
line and returns. They assert the 731-tensor / IQ4_XS 365 + Q5_K 52 + Q6_K 1 +
F32 313 inventory, `loki inspect` loadability, real geometry/summary/KV sizes,
special ids, France prompt rendering/token ids (166 tokens) and plain tokenizer
goldens, greedy generation matching the recorded raw-prompt token sequence
`[200007, 200022, 140680, 328, 76976, 200023, 65811]` with finish `Stop` and
deterministic reruns, and short token-by-token/prefill parity. Setting
`LOKI_MUSE_GLIMMER_CHAT_GREEDY=1` additionally runs the heavier 166-token
chat-prefill golden asserting `[328, 19669, 200023, 2991, 1657, 328, 3168, 38]`
with finish `Length`. The GPU/hybrid real test
(`real_muse_glimmer_gpu_greedy_and_speed`, feature-gated and also gated on an
adapter) loads the same artifact with `--device gpu --gpu-layers auto`, asserts
identical raw France/chat greedy tokens against the CPU baseline, checks
ctx-512 KV accounting and prints GPU/hybrid vs CPU timings; see
[`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md). No workstation path is committed
for either test.

**Measured on the complete IQ4_XS artifact (15,218,454,464 bytes, byte-exact
final size; release `loki-cli` / release test binary, Windows 11, Ryzen 9
7950X, 96 GiB RAM):**

- `loki inspect --json` (header-only): **1,372 ms** — architecture
  `muse-glimmer`, 731 tensors, 27,854,794,240 parameters, 15,205,315,840 tensor
  bytes, dtypes `f32: 313`, `iq4_xs: 365`, `q5_K: 52`, `q6_K: 1`, `loadable:
  true`.
- `loki info` (engine load + validation + runner init, default 8,192 context):
  **1,662 ms**, `kv_cache_bytes = 386,793,472`, `kv_type = "f32"`, backend
  `cpu (muse-glimmer)`, tokenizer `gpt2`/`llama4`, `muse_glimmer` summary
  (52 layers, 39 sliding, 13 full, 32/2 heads, head dim 128, FFN 19,968,
  window 2,048, context 1,048,576).
- `loki tokenize "What is the capital of France?" --json`: **572 ms**, ids
  `[3668, 373, 290, 7963, 323, 11698, 43]` matching the offline reference
  tokenizer exactly.
- Real gated tests (`real_muse_glimmer_inspect_info_and_tokenizer`,
  `real_muse_glimmer_greedy_sanity`): **both pass**. Engine load 533 ms (inspect
  test) / 381 ms (greedy test); the rendered 823-char France chat prompt
  tokenizes to the expected **166 ids** (`REAL_FRANCE_PROMPT_IDS`); greedy
  8-token budget with 512 context: first request (166-token prefill + 7 decode
  forwards) **63.94 s**, cached deterministic rerun **2.89 s**, reported
  **3.167 tok/s** decode; generated tokens
  `[328, 19669, 200023, 2991, 1657, 328, 3168, 38]` (decoded with specials
  skipped: `" to=selfWe need to answer:"`; the model starts a reasoning turn
  `to=self<|message|>We need to answer:` and stops on the token budget in the
  engine/CLI raw path; `loki serve` parses that ATEM turn into reasoning, content
  and tool-call events). Short 4-token token-by-token vs
  `prefill_batch` logits are bitwise identical. No independent full-model logit
  oracle exists locally, so this is a load/tokenizer/template/greedy sanity
  check rather than a numerical parity claim; tokenizer and chat-template
  goldens are exact against offline reference oracles. Latest audit-fix
  release test single run (shared machine, 21/21 `muse_glimmer` tests):
  CPU load 0.38 s, raw France 15-token prompt 6.65 s (2.3 tok/s) + 8 greedy
  decode 2.46 s (2.85 tok/s), finish `Stop`; see
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md) for the same run's GPU numbers.
- Release CLI smoke on the complete artifact: `loki inspect --json` 1.37 s,
  `loki info` 1.66 s, `loki tokenize ... --json` 572 ms; `loki --device gpu
  --gpu-layers 4 --vram-budget-mib 12000 info <gguf>` keeps the CPU
  validation-probe path (`backend = "cpu (muse-glimmer)"`, `kv_type = "f32"`,
  `kv_cache_bytes = 386,793,472`, no `gpu` layout) while accepting the GPU
  flags; `loki run <gguf> --prompt "What is the capital of France? ..."
  --max-tokens 8 --temperature 0 --ctx-size 512` (CPU) reported 15-token
  prefill 5.89 s (2.5 tok/s) and 7-token decode 1.85 s (3.78 tok/s), finished
  on stop, and printed `Paris` after the raw ATEM prefix
  `<|eom|><|start|>assistant to=user<|message|>` (special tokens still appear
  in raw CLI/engine output; `loki serve` strips the ATEM envelope). The
  same CLI with `--device gpu --gpu-layers auto --ctx-size 512` loaded the
  hybrid runner (50/52 layers) in 11.28 s and reported prompt 15 tok in 3.04 s
  (4.9 tok/s) / 7 decode tokens in 0.529 s (13.25 tok/s), stdout
  `<|eom|><|start|>assistant to=user<|message|>Paris`. See
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md) for GPU coverage and measured
  ranges.

## Deferred / limits

- DFlash2 drafter/speculative execution,
  adapter/LoRA files, MTP, batched prompt prefill/GEMM. CPU prompt-lookup/draft-GGUF
  speculative decoding is supported; GPU/hybrid falls back to standard decode.
- GPU/hybrid execution is implemented in
  [`MUSE_GLIMMER_GPU.md`](MUSE_GLIMMER_GPU.md); the CPU path described here is
  unchanged. F16/int8 KV, paged KV, slot snapshots and persistent prompt caches
  remain deferred.
- The CPU token loop is sequential; each token streams the full ~14.2 GiB
  weights from the mmap/OS cache. Full-model logit reference is not available
  locally; synthetic HF oracle parity, tokenizer and chat goldens are exact.
- Engine/CLI-layer ATEM output parsing (raw decoded markup remains in `loki
  run`/`loki chat` and `/completion`); `loki serve` OpenAI/Anthropic endpoints
  parse ATEM output, reasoning content and tool calls. Also deferred:
  `ThinkParser`-style raw-prompt splitting for ATEM on the engine stream path.
- Hugging Face SafeTensors / PyTorch `.bin` directory loading or conversion for
  `muse_glimmer`; only GGUF is supported.
- Real-model numbers in `docs/MUSE_GLIMMER_CPU.md` are from single measured
  CPU runs on the complete IQ4_XS artifact under variable shared-machine load.
