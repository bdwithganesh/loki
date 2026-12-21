# DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) CPU backend

Status: **CPU-first text path implemented** in `loki-formats`, `loki-tokenizer`,
`loki-engine` and the CLI. DeepSeek-V4.1-Flash-1214 is distributed as two
legacy v3 containers (`.ninfer`): a main container with the 40-layer text model
(plus a 3-stage DSpark drafter and an optional vision tower) and a separate
Engram table companion (~138 GiB + ~103 GiB, ~241 GiB total). Both containers
are mapped into one read-only virtual GGUF with **zero materialized bytes**.

DSpark tensors are mapped, validated and reported as inert; the vision tower is
ignored with a warning; GPU/hybrid execution, speculative decoding, paged KV,
snapshots and persistent prompt caches are deferred and rejected cleanly.

## Geometry and schedule

The adapter validates the canonical DeepSeek-V4.1-Flash geometry (a mismatch
names the offending config field):

| Field | Value |
|---|---|
| layers / hidden / vocab / context | 40 / 5120 / 129280 / 1,048,576 |
| attention | 64 heads x 512 (rope tail 64), 1 shared latent KV |
| LoRA ranks / output groups | q 1280, o 1024, 8 groups (per-group 4096) |
| sliding window | 128 |
| compression ratios | `[0, 0, 2x18, 1x20]` |
| KV source layers | `[2, 8, 14, 20]` |
| index source layers | `[2, 8, 14, 20, 24, 28, 32, 36]` |
| candidate prefilter | source layer 20, blocks of 8, top 2048 blocks |
| indexer | 32 heads x 128, top-k 512 |
| MoE | 384 routed experts top-6 + 1 shared expert, intermediate 2304 |
| routing | sqrt-softplus, bias only for selection, renorm, scale 1.5 |
| SwiGLU clamps | expansion 10.0 (`up` both sides, `gate` upper only) |
| mHC | 4 streams, 20 Sinkhorn iterations, eps 1e-6, norm eps 1e-20 |
| RoPE | theta 10000 plain on window-only layers; theta 160000 with YaRN (factor 16, orig 65536, beta 32/1) on compressed layers |
| Engram | layers 1 and 14, n-gram 4, 8 heads x 256, compressed vocab 99092, pad id 2; per-layer rows 384,006,168 + 384,016,682 = 768,022,850 |
| DSpark (inert) | 3 stages, block 5, markov rank 256, 128 experts top-3, noise id 128799, target layers 37/38/39 |

Engram hash constants are validated rather than trusted: per layer the 24 primes
sum exactly to `engram_num_embeddings`, offsets are the cumulative prime sums,
`offset + prime <= layer_rows`, every multiplier is odd/bounded so
`token_id * multiplier` fits `i64`, and `engram.pad_id == engram_pad_token_id == 2`.
The engine config additionally rejects unknown `deepseek_v41.*` metadata keys,
requires every KV source to also be an index source, requires every non-zero
compression layer to match its preceding KV source's ratio, and requires
`candidate_source_layer_id` to be both a KV and index source.

## Tensor map and stored layout conventions

Container tensor objects are already in canonical GGUF block layouts (no
permutations; BF16 vectors were widened to F32 at export time), so every tensor
is a zero-copy range over one of two mmaps.

| Binding(s) | GGUF tensor(s) |
|---|---|
| `text/token_embedding`, `text/output_head` | `token_embd.weight`, `output.weight` `[5120, 129280]` Q5_K |
| `text/final_norm` | `output_norm.weight` `[5120]` F32 |
| `layers/L/attention_norm`, `ffn_norm` | `blk.L.attn_norm.weight`, `blk.L.ffn_norm.weight` |
| `hc_attention/{fn,base,scale}`, `hc_ffn/*` | `blk.L.hc_attn_{fn,base,scale}.weight`, `blk.L.hc_ffn_{fn,base,scale}.weight` |
| `attention/query_a` + `attention/kv` (fused `[1792, 5120]` Q8_0) | `blk.L.attn_q_a.weight` `[5120, 1280]`, `blk.L.attn_kv.weight` `[5120, 512]` (two row-slice ranges) |
| `attention/query_a_norm`, `kv_norm` | `blk.L.attn_q_a_norm.weight`, `blk.L.attn_kv_a_norm.weight` |
| `attention/query_b` | `blk.L.attn_q_b.weight` `[1280, 32768]` Q5_K |
| `attention/output_a` | `blk.L.attn_output_a.weight` `[4096, 8192]` Q5_K |
| `attention/output_b` | `blk.L.attn_output_b.weight` `[8192, 5120]` Q8_0 for L<32, Q5_K for L>=32 |
| `attention/sinks` | `blk.L.attn_sinks.weight` `[64]` F32 |
| `compressor/{kv,gate,norm}` | `blk.L.attn_compressor_{kv,gate,norm}.weight` (F32; `gate` only for ratio > 1) |
| `indexer/{key,key_norm,query,weights}` | `blk.L.indexer.attn_k.weight` `[512, 128]`, `k_norm.weight` `[128]`, `attn_q_b.weight` `[1280, 4096]`, `proj.weight` `[5120, 32]` F32 |
| `moe/router`, `router_bias` | `blk.L.ffn_gate_inp.weight` `[5120, 384]`, `blk.L.exp_probs_b.bias` `[384]` F32 |
| `moe/gate_up` | `blk.L.ffn_gate_up_exps.weight` `[5120, 4608, 384]` IQ1_M/IQ2_XXS/IQ2_XS (whole object; expert `e` rows `[e*4608, (e+1)*4608)`) |
| `moe/down` | `blk.L.ffn_down_exps.weight` `[2304, 5120, 384]` IQ1_M/IQ2_XXS/IQ2_XS (expert `e` rows `[e*5120, (e+1)*5120)`) |
| `moe/shared_gate` + `shared_up` (fused `[4608, 5120]` Q5_K) | `blk.L.ffn_gate_shexp.weight`, `blk.L.ffn_up_shexp.weight` `[5120, 2304]` Q5_K (row-slice ranges) |
| `moe/shared_down` | `blk.L.ffn_down_shexp.weight` `[2304, 5120]` Q5_K for L<10, Q8_0 for L>=10 |
| `engram/projection`, `engram/gate` (L=1,14) | `blk.L.engram_kv.weight` `[6144, 25600]` Q5_K, `blk.L.engram_gate.weight` `[5120, 4]` F32 |
| `text:engram_token_map` resource | virtual `engram_token_map` I32 `[129280]` |
| `engram/table` companion binding | virtual `engram_table.weight` `[256, 768022850]` IQ4_NL over the companion mmap |
| `dspark/*` (75 bindings) | 75 `dspark.*` tensors (`dspark.fc.weight` `[15360, 5120]` Q8_0, `tap_norm`, `final_norm`, `confidence` `[5376]`, `markov_embed`/`markov_head` `[256, 129280]` BF16, and `dspark.blk.{0,1,2}.*` with the same 23-name block set using Q8_0/MXFP4) |

Counts for the real main container: **1037 consumed bindings** (962 text + 75
DSpark) plus 2 virtual tensors (`engram_token_map`, `engram_table.weight`) =
**1039 GGUF tensors**; **299 vision bindings ignored** with a warning; **0 bytes
materialized**. `source_bytes` is `main.len + engram.len`.

Synthesized `deepseek_v41.*` metadata mirrors the validated geometry
(`block_count`, `context_length`, `embedding_length`, `vocab_size`,
`attention.*`, `rope.*`, `expert_*`, `swiglu_clamp_*`, `hyper_connection.*`,
`engram_*`, `engram.{multipliers[8],primes[48],offsets[48],table_rows,hot_profile}`,
`table_attached`, and `dspark.*` scalars when present). Auxiliary non-architecture
keys are ignored; unknown `deepseek_v41.*` keys are rejected.

The tokenizer metadata is synthesized from the embedded `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja` resources:
`tokenizer.ggml.model="gpt2"`, `pre="deepseek-v41"`, 129,280 tokens
(128,000 BPE + 1,283 added), 127,741 merges, BOS 0, EOS 1, PAD 2
(`tokenizer_config.json` names the EOS text as pad, so the explicit pad id 2 is
enforced), `add_bos/add_eos=false`, `clean_spaces=false`. Added tokens with
`special=true` become CONTROL, others USER_DEFINED (`<｜System｜>` 128799,
`<｜User｜>` 128803, `<｜Assistant｜>` 128804, `<think>` 128821, `</think>`
128822, `<｜deepseek_image｜>` 129264). The embedded `engram_token_map` resource
(129,280 LE u32 values) is validated to be `< 99092`.

### Engram companion container

The companion `.ninfer` holds only an `engram` component
(`DeepseekV41EngramTable` / `deepseek_v41_engram`) with one `engram/table`
binding `[768022850, 256]` IQ4_NL (110,595,290,400 bytes) and a `hot_profile`
resource. The adapter validates component/config agreement (layers, per-layer
rows, total rows, width 256, format `gguf_iq4_nl`, optional `table_sha256`),
the tensor binding/shape/type/byte length, absence of other bindings, and the
`NFNGHOT1` profile:

```
offset 0   magic[8] = "NFNGHOT1"
offset 8   u64 table_rows        (must equal the table's rows)
offset 16  u64 hash_fingerprint
offset 24  u64 corpus_tokens
offset 32  u64 count
offset 40  count x u32 row ids   (hottest first; resource bytes == 40 + count*4)
```

Every row id is range-checked (`max < rows`) in a parallel scan; the real
profile has 86,355,715 rows for 3,734,454 corpus tokens.

Resolution order: explicit `--engram-table` / `LOKI_ENGRAM_TABLE` /
`LOKI_DEEPSEEK_V41_ENGRAM` (strictly validated), otherwise sibling `.ninfer`
files whose names mention `engram` or share the main container's leading name
prefix are visited in sorted order and the first text-less container whose
Engram config matches (layers/rows/width/format/sha256) and whose table
validates is attached. `loki inspect` reports the companion (or its absence) and
whether the main container is loadable; `loki inspect` on the companion reports
it as an inspect-only component-only container. `loki convert` rejects
DeepSeek-V4.1 legacy v3 containers with an explicit two-container hint (direct
loading only in v1). `--no-engram` / `LOKI_NO_ENGRAM=1` loads the text model in
a degraded mode with zero Engram contributions and a loud warning.

## Forward semantics

All math is f32 on CPU with explicit deterministic tie-breaking (lowest index
first) and quant-dequant emulation where the reference does it:

* **Quant-dequant helpers** (in place): FP8 blocks of 32 (`amax = max(max|x|, 1e-4)`,
  `s = 2^ceil(log2(amax/448))`, E4M3 round-to-nearest-even saturating ±448);
  FP4 blocks of 32 with E8M0 scale (`amax = max(max|x|, 6*2^-126)`,
  `s = 2^ceil(log2(amax/6))`, E2M1 RNE saturating ±6); FP4 blocks of 16 with E4M3
  scale (`amax = max(max|x|, 6*2^-9)`, `s = E4M3(amax/6)`). Scale rounding uses
  the IEEE-754 bit trick `2^ceil(log2(x))`; E4M3/E2M1 tables implement exact
  round-to-nearest-even.
* **RoPE** rotates adjacent pairs of the last 64 elements of each head.
  Window-only layers (ratio 0) use base theta 10000 without YaRN; compressed
  layers (ratio > 0) use base 160000 with the YaRN low-frequency blend.
* **mHC block**: the 4-stream residual is flattened and RMS-normalized once per
  token; `hc_attn_fn`/`hc_ffn_fn` produce 24 mixes, split into pre (sigmoid+eps),
  post (`2*sigmoid`), and comb (row softmax+eps, column normalize, then 19
  Sinkhorn row/column iterations, eps 1e-6). Each block computes attention mixes
  from the current stack, collapses with the previous layer's `pre_mix`, runs
  the attention sub-block, expands via `hc_post`; FFN mixes come from the
  updated stack, FFN input collapses with this layer's `attn_pre`, and the next
  layer's `pre_mix` is the FFN `pre`. Initial `pre_mix = [1,0,0,0]`; final
  `hc_pre` uses the last FFN `pre_mix`.
* **Engram injection** happens at layers 1 and 14 before that layer's attention:
  24 hash rows (3 n-gram sizes x 8 heads) using signed 64-bit products, XOR and
  `rem_euclid` floor-mod, added to layer base 0 / 384,006,168; 24 rows of 256
  values (IQ4_NL row dequant) are concatenated and projected `[6144, 25600]` into
  four keys and one shared value; per stream the gate is
  `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))` where
  `dot = sum_d h*gate*key * rstd(h) * rstd(key) / sqrt(5120)`; `h += gate*value`.
* **Attention** (every layer): `qr = rms(wq_a . x)`; `q = wq_b . qr` (64x512)
  with forward RoPE on the tail. Window KV is `rms(wkv . x)`, forward RoPE, FP8
  qd, stored in a 128-slot ring; every query sees the last `min(pos+1, 128)`
  tokens. Layers with `compress_ratios > 0` read the compressed KV cache of the
  latest KV source at or before them. KV sources build groups of `r` tokens:
  ratio 1 is `rms(wkv_c . x)`; ratio > 1 pools `wkv_c . x` with a softmax over
  the group's `wgate_c . x` scores (partial groups persist across tokens),
  normalizes, rotates at `group_pos = pos + 1 - r`, and applies FP4 (blocks of
  16, E4M3 scales) before appending `[512]`.
* **Indexer** (index-source layers): key owners (KV source and index source = 2,
  8, 14, 20) build keys from the *unrotated* latent before attention RoPE/quant:
  `rms(wk . latent)`, RoPE at `group_pos`, FP4 (blocks of 32, E8M0); later
  index-source layers (24, 28, 32, 36) read the latest owner's key cache. Query:
  `wq_b_idx . qr` reshaped 32x128, RoPE at `pos`, FP4 (32, E8M0). Per-head
  weights `w = proj_w . x * (128^-0.5 * 32^-0.5)`; `score[t] =
  sum_h relu(q_h . k_t) * w[h]`. Layer 20 computes candidate blocks (block max
  with -inf padding, newest block pinned +inf, keep top min(2048, nblocks)
  blocks with score > -inf, expand to positions); later index-source layers mask
  scores by that candidate mask. Each index-source layer takes
  `topk = min(512, compress_len)` by score (ties lowest index), sorts indices
  ascending and converts them to `index + 128` (or -1). Non-index-source layers
  reuse the top-k list published by the last index-source layer.
* **Sparse attention**: per head 0..63, gather valid window ring rows and
  selected compressed rows (skipping -1), score `q_h . kv / sqrt(512)`, softmax
  over rows plus an extra sink logit `attn_sink[h]` with zero value (included in
  the denominator; a query with no valid rows yields zero). Apply inverse RoPE
  to each head, reshape into 8 contiguous groups of 4096 dims, FP8 qd each group,
  `wo_a` per group (`[1024, 4096]`), concatenate `[8192]`, `wo_b . concat`.
* **MoE**: `scores = sqrt(softplus(router . x))` (softplus threshold 20), top-6
  selected by `score + router_bias` (lowest index ties), weights from unbiased
  scores renormalized by `sum + 1e-20` and scaled by 1.5. Each selected expert:
  gate = first 2304 rows of its `gate_up` slice, up = next 2304 rows; clamps
  `up in [-10, 10]`, `gate <= 10`, `h = silu(gate)*up`, weighted `down . h`.
  Shared expert uses the same clamps and is added unweighted.
* **Head**: `hc_pre(stack, pre_mix)` -> RMSNorm -> `output.weight` (untied Q5_K).

## Tokenizer, chat and reasoning

`tokenizer.ggml.pre = "deepseek-v41"` selects a three-stage isolated regex
split sequence (digits `\p{N}{1,3}`, CJK class
`[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`, and the general word/punctuation
class with literal CR/LF bytes inside its character classes) followed by
`ByteLevel(use_regex=false)`. `loki-formats` accepts this shape only when the
three regexes match exactly and the trailing ByteLevel has `use_regex=false`;
single-regex classes and plain ByteLevel are unchanged. Every split stage keeps
both matches and gaps as pieces and runs the next stage on each piece.

Golden token ids verified against the official prompt encoder (plain / thinking
/ non-thinking on `"What is the capital of France?"`):

* plain: `3085 344 270 6102 294 8760 33`
* thinking chat: `0 128799 77666 288 9504 ... 128803 3085 344 270 6102 294 8760 33 128804 128821` (37 ids)
* chat (no thinking): `0 128803 3085 344 270 6102 294 8760 33 128804 128822` (11 ids)
* `"Hello, world! 12345 中文"`: `19923 14 2058 3 223 6895 1883 223 21134`
* multi-turn system + thinking example: 47 ids starting `0 128799 77666 288`.

The embedded chat template is rendered by the generic minijinja path with
`enable_thinking` from `--thinking`/`--no-thinking`/`ChatOptions.enable_thinking` and
`reasoning_effort` (`low|high|max` -> 50/75/100, default 75) and
`preserve_thinking` through `ChatOptions.extra`; default is thinking on. Because
minijinja exposes mapping iteration as a filter, `.items()` in the template is
rewritten to `|items` before rendering; Python-compatible `tojson` and
`raise_exception` are wired by the engine. Rendered prompts match the official
encoder byte-for-byte for system/reasoning-effort headers, multi-turn assistant
`</think>` handling, tool schemas and DSML tool calls (assistant
`function.arguments` should be a JSON object to render parameters; pass-through
of an OpenAI JSON-string argument is a documented template limitation).

`ThinkParser::with_initial_reasoning(enabled, in_think)` fixes streaming when a
rendered prompt ends with the open `<think>` tag (DeepSeek thinking-mode
assistant headers): generation starts in the reasoning channel and switches to
content at `</think>`, including tags split across streamed deltas. Prompt-aware
tokenization (same-named special tokens inside user text encoded as ordinary
text) is deferred; plain `Tokenizer::encode` treats literal control-token
spellings as special tokens.

## Slot state

One slot's state is f32 "latent" (quant-dequant values are applied at store
time): 40 window rings `[128, 512]` (10 MiB), compressed KV caches for sources
2/8/14 (ratio 2) and 20 (ratio 1) (40 MiB at 8192), index-key caches for owners
2/8/14/20 (10 MiB at 8192), compressor partial groups, mHC `pre_mix`, three
Engram compressed-token history slots, logits `[129280]` (0.5 MiB) and reusable
scratch buffers. `Engine::kv_cache_bytes_at(8192)` reports **64,287,212 bytes
(~61.3 MiB)** for the real model; capacity scales the compressed and index
caches only. `reset()` clears everything; `rewind(pos)` resets and replays the
retained token prefix through the same state machine (no separate snapshot of
the compressor/indexer state is needed). Prefill is processed in `--prefill-chunk`
sized chunks of the token-sequential core, so chunk sizes 1, 3 and 512 produce
bit-identical logits (tested on the synthetic fixture).

## Memory and streaming

The 241 GiB of weights cannot fit in RAM. v1 reads both containers through
read-only mmaps: dense projections, shared experts, routers and the head are
page-cache-backed; routed experts are read directly through the virtual GGUF
(`ExpertCache`/overlapped prefetch is deferred, and `--expert-cache-mib` /
`--expert-io-threads` are recorded and reported only). Engram rows come from the
companion mmap; the hot-row cache stores raw 144-byte rows in packed slots with
a hot-profile-seeded budget (`--engram-cache-mib`, default 2048 MiB => about
14.9M rows; `0` disables the cache). Eager seeding at load is capped at the
131,072 hottest rows from `hot_profile` (fetched in parallel; ~0.5-1 s) because
the hottest rows are spread uniformly over the 110 GB table and faulting
millions of pages at load would take minutes; the rest of the budget fills
lazily on lookups (FIFO eviction once full). `--no-engram` skips lookups
entirely. The default context capacity is `min(context_length, 8192)`.

## Engine and CLI integration

* `Engine::load_with_engram(path, options, &DeepSeekLoadExtras { engram_table,
  engram_cache_mib, expert_cache_mib, no_engram, prefill_chunk,
  expert_io_threads })`; `Engine::load` delegates with defaults. Existing
  `EngineOptions` literals are unchanged.
* `RunnerBackend::DeepSeekV41`, backend label **`cpu (deepseek_v41)`**,
  `ModelInfo.format = "legacy_v3"`, `kv_type = "f32"` (runner label
  `f32 (latent)`), and a `deepseek_v41` summary in `ModelInfo` (geometry,
  schedules, Engram table/cache state, DSpark mapped/inert, prefill chunk,
  expert execution mode). `loki info` prints the summary; `loki inspect`
  reports adapter counts/requirements without loading.
* `validate_deepseek_v41_options` rejects `--device gpu`, `--gpu-layers auto`
  or any positive count, speculative modes/draft models, `--prompt-cache-dir`,
  paged KV options, non-f16 KV requests (the backend always uses its f32 latent
  cache), GPU MoE cache options and VRAM/weight options with
  `deepseek_v41: ...` errors. Explicit `--gpu-layers` for `deepseek_v41` is also
  rejected at the CLI boundary.
* Global CLI flags: `--engram-table <PATH>` (env `LOKI_ENGRAM_TABLE`, plus
  `LOKI_DEEPSEEK_V41_ENGRAM` fallback), `--no-engram` (`LOKI_NO_ENGRAM=1`),
  `--engram-cache-mib <N>` (default 2048), `--expert-cache-mib <N>` (default
  57344, recorded), `--prefill-chunk <N>` (default 512), `--expert-io-threads
  <N>` (default 8, recorded). `loki inspect`, `info`, `tokenize`, `run`,
  `chat`, `bench` and `serve` all pass the extras through; `serve` exposes them
  on `ServerConfig.deepseek`.
* `loki convert` rejects DeepSeek-V4.1 `.ninfer` inputs (two containers, direct
  loading only).

## Verification

Default (self-contained) tests:

* `loki-formats`: synthetic-header geometry acceptance/rejection (missing and
  mutated dimensions, schedules, rope scaling, Engram primes/offsets/multipliers,
  wrong special fields), classification requiring both architecture markers,
  companion container classification/inspect hint, tokenizer pre-tokenizer
  allowlist accept/reject, 1039-tensor inventory count/type/name checks and
  unit mapping invariants (`tests/legacy_v3_deepseek.rs` +
  `legacy_v3_deepseek.rs` tests).
* `loki-tokenizer`: three-regex split pieces (`"Hello, world! 12345 中文"`,
  CJK runs, whitespace/punctuation), byte-level round trip, added token parsing
  with `pre_type = "deepseek-v41"`.
* `loki-engine` unit tests (`ops.rs`): activations/softplus threshold, RMSNorm,
  RoPE round trip and YaRN frequency blend vs independent f64 math, E4M3/E2M1
  RNE tables, all three quant-dequant helpers, Sinkhorn mHC vs explicit f64
  reference loop, hc_pre/hc_post, MoE selection/ties/renormalize/scale, top-k
  ordering, candidate blocks (pinned last block, -inf drops, empty), Engram
  hash golden vectors + negative-XOR floor-mod and signed-sqrt gate.
* `loki-engine` integration (`tests/deepseek_v41.rs`): tiny 4-layer synthetic
  GGUF + tiny Engram table; metadata parsing and unknown-key rejection;
  strict tensor inventory/type rejection; chunked prefill (chunks 1/3/512)
  bit-identical logits, greedy determinism, reset/rewind replay, invalid
  token/context errors, degraded no-Engram equivalence, state byte-size
  scaling/reset, Engram row cache hits/misses/range checks, deferred option
  rejection, and `ThinkParser` initial-reasoning streaming.

Env-gated real-artifact tests (never hardcode paths):

* `LOKI_DEEPSEEK_V41_MODEL` + `LOKI_DEEPSEEK_V41_ENGRAM` for
  `loki-formats/tests/legacy_v3_deepseek.rs`: inspect timing/loadability,
  1039 tensors, 0 materialized bytes, warnings (299 vision ignored, 75 DSpark
  inert, Engram attached), metadata keys, dims/types spot checks, sampled
  zero-copy byte equality against container binding offsets, tokenizer goldens,
  companion auto-discovery/hot-profile validation/prefix read, degraded open,
  convert rejection.
* Same env vars for `loki-engine/tests/deepseek_v41.rs`: full `Engine` load,
  `ModelInfo`/summary, warnings, tokenizer ids, chat template goldens
  (thinking/non-thinking/reasoning effort/tools/DSML tool call/multi-turn),
  rejected GPU option, and an optional 2-token greedy run when
  `LOKI_DEEPSEEK_V41_RUN_REAL=1`.

Measured on the real containers (release CLI, Windows 11, Ryzen 9 7950X,
93.6 GB DDR5, Gen5 NVMe; 64/128-token context, `--engram-cache-mib 0` unless
noted):

* `loki inspect <main>`: ~0.36 s warm (~1.5 s first cold, which includes the
  cold hot-profile scan); `inspect <engram>`: ~0.07 s.
* `loki info`: ~0.7 s warm with `--engram-cache-mib 0` (or ~0.7 s warm with
  the default 2048 MiB budget once the hottest rows are cached; the first cold
  default-budget run took ~4.6 s to fault the 131,072 eager-seeded rows);
  `kv_cache_bytes` at 8192 = 64,287,212 bytes (~61.3 MiB).
* `loki tokenize "What is the capital of France?"`: `3085 344 270 6102 294 8760 33`.
* `loki run <main> --prompt "The capital of France is" --greedy --max-tokens 4`:
  output ` Paris. The capital`; prefill 5 tokens ~5.6 s warm (~0.9 tok/s),
  decode ~1.1 tok/s warm; first cold run took ~10 s prefill / ~2 s per token.
  The env-gated release engine test with a 2-token greedy run returns tokens
  `[11111, 16]` -> `" Paris."` (prompt 5 tok in 5.53 s, decode 2 tok in
  0.70 s).
* Chat (`--prompt "What is the capital of France?" --system "Be concise."`):
  no-thinking rendered 15 prompt tokens (prefill 14.5 s) and generated
  `"Paris."` with finish `stop` in ~1.0 tok/s warm decode; default thinking
  rendered 40 prompt tokens (prefill 48.9 s) and streaming put the first three
  generated tokens (`"The user asks"`) on the reasoning channel and then
  content tokens, confirming the initial-reasoning `ThinkParser` path.
* This is honest demand-paging throughput (8.69 GB active weights per token,
  no expert cache/prefetch, no batched prefill, no GPU/hybrid path) — it is
  not advertised as a production-speed configuration.

## Limits and deferred work

* **DSpark** (3-stage drafter, 75 tensors) is mapped/validated but not
  executed; speculative decoding is rejected. Target-layer hidden taps are not
  produced.
* **Vision** (`vision/*`, 299 bindings, 267 objects, ~0.97 GiB) is ignored with
  a warning; image tokens are not processed.
* **GPU/hybrid execution** is deferred; the backend is CPU-only.
* **Execution batching/performance**: prefill chunks run through the same
  token-sequential state machine (no batched dense GEMMs or expert grouping),
  and routed experts use mmap demand paging rather than a bounded raw-expert
  LRU or overlapped IOCP reads; `--expert-cache-mib` and `--expert-io-threads`
  are recorded/reported only. The Engram direct-I/O prefetch path is deferred
  too (mmap row slices are used; the hot-row cache is implemented with eager
  seeding capped at the 131,072 hottest rows and lazy growth for the rest of
  the budget).
* **Engine features**: persistent prompt-cache directories, slot snapshots,
  paged KV, int8 KV, speculative decoding and GPU MoE options are rejected.
* **Chat/tools**: generic minijinja rendering + reasoning split are implemented;
  a native DSML streaming tool-call parser and prompt-aware special-token
  tokenization are deferred.
* **Parity scope**: tokenizer/chat goldens and a short greedy coherence run
  are verified; a full oracle perplexity/NLL parity sweep on the 2,145-token
  corpus was not run in this pass. Near-tie divergence from f32 CPU vs
  bf16/fp8/fp4 reference arithmetic is expected and accepted; quantized
  weights are read directly from the container's mixed IQ1_M/IQ2_XXS/IQ2_XS/
  MXFP4/Q5_K/Q8_0/IQ4_NL formats.
* `loki convert` for legacy v3 DeepSeek containers is deferred; other GGUF
  DeepSeek-V4.1 checkpoints outside this canonical two-container layout are
  rejected rather than guessed.
