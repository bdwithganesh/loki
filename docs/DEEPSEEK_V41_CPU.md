# DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) CPU backend

Status: **CPU and wgpu/hybrid GPU text paths implemented** in `loki-formats`,
`loki-tokenizer`, `loki-engine` and the CLI. DeepSeek-V4.1-Flash-1214 is distributed
as two legacy v3 containers (`.ninfer`): a main container with the 40-layer text
model (plus a 3-stage DSpark drafter and a vision tower) and a separate
Engram table companion (~138 GiB + ~103 GiB, ~241 GiB total). Both containers are
mapped into one read-only virtual GGUF with **zero materialized bytes**.

DSpark tensors are mapped, validated and reported as inert; the vision tower
serves [image input](#image-input); paged KV, snapshots and persistent prompt caches are deferred and
rejected cleanly. CPU speculative decoding (prompt-lookup / draft GGUF) is supported; the
GPU hybrid runner falls back to standard decode. The CPU runner is unchanged and
bit-compatible; the wgpu/hybrid GPU runner is documented separately in
[`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md).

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
**1039 GGUF tensors**; **0 bytes materialized**. The 299 vision bindings become a
second virtual file for [image input](#image-input). `source_bytes` is `main.len + engram.len`.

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
rows, total rows, width 256, format `gguf_iq4_nl`, `table_sha256`), the tensor
binding/shape/type/byte length, absence of other bindings, and the `NFNGHOT1`
profile:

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
prefix are visited in sorted order; every text-less container whose Engram
config matches (layers/rows/width/format/sha256) and whose `engram/table`
binding/shape/type/bytes and `NFNGHOT1` profile validate is collected. Exactly
one valid match is attached; more than one valid match is reported as an
ambiguous-companion error naming every candidate (pass `--engram-table` to
choose explicitly). Digest policy: when the main text container declares
`table_sha256` (the real main and companion containers declare the same digest
`7deeffdb...267407e`), the companion must declare that same digest; a missing
or mismatched digest is rejected for both sibling discovery and explicit paths.
A companion may omit `table_sha256` only when the main container declares none.
The companion is resolved and validated once while opening the main container;
`OpenedModel.engram_companion` carries the `EngramCompanionInfo` into the engine
so the 345 MB hot-profile scan is not repeated at load.

`--no-engram` / `LOKI_NO_ENGRAM=1` loads the text model in degraded mode with
zero Engram contributions and a loud warning, skipping companion resolution
entirely (no sibling discovery, no companion header open/mmap, no hot-profile
validation; even an explicit `--engram-table` is ignored). Ambient Engram
environment variables (`LOKI_ENGRAM_TABLE`, `LOKI_DEEPSEEK_V41_ENGRAM`,
`LOKI_NO_ENGRAM`) apply only when loading a `deepseek_v41` main container; for
GGUF/HF/Qwen4 and other architectures they are ignored silently, while an
explicit CLI `--engram-table` flag is still forwarded and rejected with a clear
error. `loki inspect` reports the companion (or its absence/ambiguity) and
whether the main container is loadable; inspect on a standalone companion
validates its table binding/shape/type/bytes and `NFNGHOT1` profile itself
(reporting `engram table validated`) while keeping `loadable: false`
inspect-only semantics. `loki convert` rejects DeepSeek-V4.1 legacy v3
containers with an explicit two-container hint (direct loading only in v1).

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
  the attention sub-block, expands via `hc_post`
  (`out[dst] = post[dst]*v + sum_src comb[src][dst]*residual[src]`: rows of
  `comb` are the streams read, columns the streams written); FFN mixes come from the
  updated stack, FFN input collapses with this layer's `attn_pre`, and the next
  layer's `pre_mix` is the FFN `pre`. Every token's forward starts from the
  identity pre-mix `[1,0,...]` at layer 0 (equivalent to the reference
  `make_identity_pre_mix`); it is never carried across tokens in slot state.
  The final `hc_pre` uses this token's last (layer-39) FFN `pre_mix`.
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
both matches and gaps as pieces and runs the next stage on each piece. After
merging master's multi-regex tokenizer, `deepseek-v41` maps to three entries in
the shared sequential `Vec<Regex>` `regex_split` table (no dedicated
pre-tokenizer enum); single-regex architecture patterns and the MiniMax-M2
two-stage + NFC path are unchanged.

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
minijinja exposes mapping iteration as a filter while Python-Jinja templates
call `.items()`, the renderer registers a generic unknown-method callback
providing mapping `.items()` (plus Python string methods) instead of textually
rewriting template source, so literal `.items()` text and string literals are
preserved. Python-compatible `tojson` (shared default `ensure_ascii=false`,
literal `<>&'`, `", "`/`": "` separators; explicit kwargs override) and
`raise_exception` are wired by the engine. Rendered prompts match the official
encoder byte-for-byte for system/reasoning-effort headers, multi-turn assistant
`</think>` handling, tool schemas and DSML tool calls (assistant
`function.arguments` may be a JSON object or, as OpenAI clients send it, the JSON
text of one). The JSON schema of `response_format` is written into the system
message in the words of the official encoder. `reasoning_effort` `minimal`, `medium`
and `xhigh` count as `low`, `high` and `max`; `none` turns thinking off.

`ThinkParser::with_initial_reasoning(enabled, in_think)` (and the combined
`with_options(enabled, minimax, in_think)` carrying master's MiniMax marker
handling) fixes streaming when a rendered chat prompt ends with the open
`<think>` tag (DeepSeek thinking-mode assistant headers): generation starts in
the reasoning channel and switches to content at `</think>`, including tags
split across streamed deltas. `Engine::render_chat_for_generation` returns
`RenderedChat { prompt, starts_in_reasoning }`; only chat callers propagate that
flag into `GenerateRequest.starts_in_reasoning`, and only with
`parse_reasoning` enabled. Raw completion prompts (CLI `--prompt` without chat,
`/v1/completions`, or any raw prompt string ending in literal `<think>`) never
start in reasoning. Prompt-aware tokenization (same-named special tokens inside
user text encoded as ordinary text) is deferred; plain `Tokenizer::encode`
treats literal control-token spellings as special tokens.

## Slot state

One slot's state is f32 "latent" (quant-dequant values are applied at store
time): 40 window rings `[128, 512]` (10 MiB), compressed KV caches for sources
2/8/14 (ratio 2) and 20 (ratio 1) (40 MiB at 8192), index-key caches for owners
2/8/14/20 (10 MiB at 8192), compressor partial groups, three Engram
compressed-token history slots, logits `[129280]` (0.5 MiB) and reusable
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
14.9M rows; `0` disables the cache). Capacity rows are clamped to the table row
count and `u32::MAX`; the raw-row buffer reserves exactly
`capacity_rows * row_bytes` with a fallible allocation (no `Vec` geometric
doubling / budget overshoot), and eviction reuses the evicted FIFO slot in
place (no unused free list). Eager seeding at load is capped at the
131,072 hottest rows from `hot_profile` (fetched in parallel; ~0.5-1 s) because
the hottest rows are spread uniformly over the 110 GB table and faulting
millions of pages at load would take minutes; the rest of the budget fills
lazily on lookups (FIFO eviction once full). `--no-engram` skips lookups
entirely. The default context is the full `context_length` (1M tokens): memory for
8192 positions is reserved, the rest is taken when a conversation needs it
([LONG_CONTEXT.md](LONG_CONTEXT.md)).

## Engine and CLI integration

* `Engine::load_with_engram(path, options, &DeepSeekLoadExtras { engram_table,
  engram_cache_mib, expert_cache_mib, no_engram, prefill_chunk,
  expert_io_threads })`; `Engine::load` delegates with defaults. Existing
  `EngineOptions` literals are unchanged.
* `RunnerBackend::DeepSeekV41`, backend label **`cpu (deepseek_v41)`**,
  `ModelInfo.format = "legacy_v3"`, `kv_type = "f32"` (`KvCacheType::F32`
  internally, runner label `f32 (latent)`), and a `deepseek_v41` summary in
  `ModelInfo` (geometry,
  schedules, Engram table/cache state, DSpark mapped/inert, prefill chunk,
  expert execution mode). `loki info` prints the summary; `loki inspect`
  reports adapter counts/requirements without loading.
* `validate_deepseek_v41_options` accepts speculative modes/draft-model options
  (CPU prompt-lookup/draft GGUF supported; GPU hybrid falls back to standard decode) and rejects
  `--prompt-cache-dir`, paged KV options and non-f16 KV requests (the default
  `--kv-type f16` is accepted while the backend always reports/uses its f32
  latent cache, matching the MiMo2/Qwen4 internal-F32 pattern; int8 is rejected).
  On the CPU path (`--device cpu` or `--gpu-layers 0`) GPU MoE cache/host-cache
  and VRAM/weight options are rejected and `--gpu-layers auto`/positive counts
  are rejected with `deepseek_v41: ...` errors. The GPU path accepts
  `--device gpu|auto` with `--gpu-layers all|auto|0|>=40`, `--host-expert-cache-mib`
  (RAM-aware default min(57,344 MiB, physical RAM/2), 8,192 MiB fallback) /
  `--expert-cache-mib` (explicit override; CPU default 57,344 MiB recorded) and
  `--vram-budget-mib`, and rejects partial offload `1..39`,
  `--moe-expert-cache-mib`, `--moe-fast-path off`, packed `--moe-expert-format`
  values and non-default `--gpu-weights`; explicit fullstack offload flags are
  rejected on this dedicated backend and `ModelInfo.offload` stays `None`
  (layout in `deepseek_v41_gpu`/the DeepSeek summary). Auto-to-CPU fallback
  validates the CPU-cloned options so GPU-only flags are not silently ignored.
  Explicit `--gpu-layers` for `deepseek_v41` is allowed at the CLI boundary and
  validated by the engine.
* Global CLI flags: `--engram-table <PATH>` (env `LOKI_ENGRAM_TABLE`, plus
  `LOKI_DEEPSEEK_V41_ENGRAM` fallback, both env vars only for DeepSeek-V4.1),
  `--no-engram` (`LOKI_NO_ENGRAM=1`), `--engram-cache-mib <N>` (default 2048),
  `--expert-cache-mib <N>` (CPU default 57344, recorded; optional GPU override of
  the RAM-aware host cache), `--prefill-chunk <N>` (default 512),
  `--expert-io-threads <N>` (default 8, recorded).
  `loki inspect`, `info`, `tokenize`, `run`, `chat`, `bench` and `serve` all
  pass the extras through; `serve` exposes them on `ServerConfig.deepseek`.
  Ambient env is ignored for non-DeepSeek architectures; an explicit
  `--engram-table` flag on GGUF/Qwen4 is still rejected by the loader.
* `loki convert` rejects DeepSeek-V4.1 `.ninfer` inputs (two containers, direct
  loading only).

## Verification

Default (self-contained) tests:

* `loki-formats`: synthetic-header geometry acceptance/rejection (missing and
  mutated dimensions, schedules, rope scaling, Engram primes/offsets/multipliers,
  wrong special fields), classification requiring both architecture markers,
  standalone companion classification/inspect validation (table binding, shape,
  format/bytes, hot profile, `loadable: false` semantics) and inspect hint,
  tokenizer pre-tokenizer allowlist accept/reject, 1039-tensor inventory
  count/type/name checks, 912-tensor Qwen4 inventory checks, and always-run
  negative companion coverage (`tests/legacy_v3_deepseek.rs`): malformed
  `NFNGHOT1` (bad magic, truncated header, count/byte mismatch, out-of-range
  row id, wrong table_rows), companion rows/format/shape/byte/binding/digest
  mismatches (missing and wrong `table_sha256` rejected when the main declares
  one), ambiguous valid siblings (and explicit selection), explicit
  `--engram-table` rejected for GGUF/Qwen4, and `require_engram=false` skipping
  sibling discovery/explicit validation entirely.
* `loki-tokenizer`: three-regex split pieces (`"Hello, world! 12345 中文"`,
  CJK runs, whitespace/punctuation), byte-level round trip, added token parsing
  with `pre_type = "deepseek-v41"`.
* `loki-engine` unit tests (`ops.rs`): activations/softplus threshold, RMSNorm,
  RoPE round trip and YaRN frequency blend vs independent f64 math, E4M3/E2M1
  RNE tables, all three quant-dequant helpers, Sinkhorn mHC vs explicit f64
  reference loop, hc_pre/hc_post, MoE selection/ties/renormalize/scale, top-k
  ordering, candidate blocks (pinned last block, -inf drops, empty), Engram
  hash golden vectors + negative-XOR floor-mod and signed-sqrt gate; Engram
  cache capacity clamping (`u32::MAX`/table rows) and exact-budget FIFO row
  cache eviction without a free list; raw-prompt `<think>` gating (tiny llama
  engine), runtime `tojson`/method-callback tests (literal `.items()` preserved,
  non-mapping `.items()` errors, chat-only initial-reasoning helper), and a
  forward trace regression asserting layer-0 mHC `pre_mix` is `[1, 0, ...]` on
  every token position (including token >= 2, rewind replay and reset) on the
  shared tiny fixture.
* `loki-engine` integration (`tests/deepseek_v41.rs`): tiny 4-layer synthetic
  GGUF + tiny Engram table; metadata parsing and unknown-key rejection; strict
  tensor inventory/type rejection; empty `engram_layer_ids` with
  `engram_max_ngram_size: 0` rejected and `ngram=1` safely sizing scratch with
  `engram_hash_cols() == 0`; chunked prefill (chunks 1/3/512) bit-identical
  logits, greedy determinism, reset/rewind replay, invalid token/context
  errors, degraded no-Engram equivalence, `KvCacheType::F32` reporting, state
  byte-size scaling/reset, Engram row cache hits/misses/range checks, exact
  two-row budget eviction and oversubscribed/zero budget clamping, deferred
  option rejection, a quant-typed tiny fixture that successfully loads through
  `Engine::load_with_engram` with `no_engram: true` (and fails when Engram is
  required without companion info), and `ThinkParser` initial-reasoning
  streaming.

Full workspace on the merged master `e1903d7` (GLM-5.3, MiniMax-M3, MiMo2, split GGUF,
CRLF fixture handling): `cargo test --workspace` = **922 passed, 0 failed, 2 ignored**
(920 unit/integration + 2 `loki-io` doctests; RTX 4080 default run with zero skip lines).
That is **45 DeepSeek tests** over the 877-test master baseline: `loki-cli` +2 (16 lib +
9 `formats_cli`), `loki-engine` 454 lib passed + 1 ignored (+16 tests over 438) and 14
`tests/deepseek_v41.rs`, `loki-formats` 100 (+11: 9 `legacy_v3_deepseek` + 2 lib), and
`loki-tokenizer` 13 (+2). `cargo fmt --all -- --check` is clean, `cargo check --workspace
--all-targets` and `cargo check -p loki-engine --features fixtures --all-targets` report zero
warnings, and release `loki-cli` + `loki-engine --features fixtures --examples` builds succeed.

Current branch (`feat/deepseek-gpu`, merged latest master `1e211d6` with Muse-Glimmer
GPU/offload plus the wgpu hybrid DeepSeek GPU backend and audit fixes):
`cargo test --workspace` = **1064 passed, 0 failed, 2 ignored**
(1062 unit/integration + 2 `loki-io` doctests; RTX 4080 default run with zero adapter
skips, and 162 GPU/env skip lines with `LOKI_GPU_ADAPTER=__no_such_adapter__` and
real-model env vars unset under `-- --nocapture`). That includes **11 DeepSeek GPU
tests** over the 1053-test master baseline: `loki-engine` lib 545 passed + 1 ignored
(+9: primitive WGSL-vs-CPU parity with indexer 2D-grid and direct Q8_0/Q5_K GEMV,
tiny F32 fixture parity + capacity-specific state accounting, quantized
Q5_K/Q8_0/IQ1_M/IQ2_XXS/IQ2_XS fixture parity + host-cache invariance, rollback /
concurrent slots / runner error-scope safety, budget preflight and geometry
validation, uniform-arena wrap wait, RAM-aware host-cache default, Auto→CPU fallback
option validation; plus the shared PRIMARY adapter-filter test) and
`tests/deepseek_v41.rs` 16 (+2: synthetic quantized GPU Engine load/generate/layout,
and the env-gated `real_deepseek_v41_gpu_greedy_and_speed`). The CPU path remains
bit-compatible (`real_deepseek_v41_engine_load_summary_tokenizer_and_chat_goldens`
and the `LOKI_DEEPSEEK_V41_RUN_REAL=1` greedy golden pass unchanged; release CLI CPU
smoke also prints `" Paris."`). `cargo fmt --all -- --check` is clean and
`cargo check --workspace --all-targets`, `-p loki-engine --features fixtures
--all-targets` and `-p loki-engine --no-default-features --all-targets` report zero
warnings.

Env-gated real-artifact tests (never hardcode paths):

* `LOKI_DEEPSEEK_V41_MODEL` + `LOKI_DEEPSEEK_V41_ENGRAM` for
  `loki-formats/tests/legacy_v3_deepseek.rs`: inspect timing/loadability, 1039
  tensors, 0 materialized bytes, warnings (299 vision bindings apart, 75 DSpark inert,
  Engram attached), metadata keys, dims/types spot checks, sampled zero-copy
  byte equality against container binding offsets, tokenizer goldens, companion
  sibling discovery/digest validation/hot-profile validation/prefix read,
  companion inspect validation warnings, degraded open (`require_engram=false`)
  skipping the companion (no `engram_companion`, nonexistent explicit table
  ignored, degraded warning), and convert rejection.
  * Same env vars for `loki-engine/tests/deepseek_v41.rs`: full `Engine` load
  (carrying the already-validated `OpenedModel.engram_companion`),
  `ModelInfo`/summary, warnings, tokenizer ids, chat template goldens
  (thinking/non-thinking/reasoning effort/tools/DSML tool call/multi-turn) and
  `render_chat_for_generation` initial-reasoning flags (true for thinking-mode
  chat renders, false for no-thinking), rejected GPU partial-offload option,
  degraded no-engram load with a nonexistent explicit table path ignored, and an
  optional 2-token greedy run when `LOKI_DEEPSEEK_V41_RUN_REAL=1` asserting pinned
  tokens `[11111, 16]` -> `" Paris."` (near-tie caveat documented in the test).
  The wgpu/hybrid GPU path has its own synthetic quantized fixture tests and
  env-gated real test `real_deepseek_v41_gpu_greedy_and_speed` (same env vars;
  skipped cleanly when unset or without an adapter) documented in
  [`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md).

Measured on the real containers after the audit fixes (release CLI, Windows 11,
Ryzen 9 7950X, 93.6 GB DDR5, Gen5 NVMe; 64/128-token context, `--engram-cache-mib 0`
unless noted; disk page-cache state varies between runs):

* `loki inspect <main>`: ~0.39 s warm (release test 301 ms); `loki inspect
  <engram>`: ~0.15 s (now validates the table binding/shape/bytes and scans the
  86.4M-row hot profile, not just the header). `loki info`: ~0.55 s warm with
  `--engram-cache-mib 0`; the default 2048 MiB budget eagerly seeds 131,072
  hottest rows (first cold run ~4.6 s in the earlier pass) with a lazy budget
  cap of 14,913,080 rows; `kv_cache_bytes` at 8192 = 64,287,212 bytes (~61.3 MiB).
* `loki tokenize "What is the capital of France?"`: `3085 344 270 6102 294 8760
  33` (~0.54 s warm).
* `loki run <main> --prompt "The capital of France is" --greedy --max-tokens 4`
  (post-C1 fix): output ` Paris. The capital`; warm run prefill 5 tokens
  15.43 s (0.3 tok/s), decode 4 tokens 6.39 s (0.63 tok/s); the first cold run
  after rebuilding took 39.8 s prefill / 13.1 s decode. The tokens/text for
  this short greedy prompt did not change after the C1 fix, but layer-0 mHC
  inputs are now correct for every token >= 2 (trace-tested; longer/other
  prompts are not guaranteed identical to the old buggy behavior).
* Env-gated release engine test with `LOKI_DEEPSEEK_V41_RUN_REAL=1` (post-C1):
  tokens `[11111, 16]` -> `" Paris."`; prompt 5 tokens in ~5.8-6.2 s, decode 2
  tokens in ~0.84-0.97 s across runs.
* Chat (`--prompt "What is the capital of France?" --system "Be concise."`):
  `--no-thinking` rendered 15 prompt tokens (prefill 19.5 s), generated
  `"Paris."` with finish `stop` (decode 2 tokens, 2.29 s); default thinking
  rendered 40 prompt tokens (prefill 42.6 s), put the first three generated
  tokens (`"The user asks"`) on the reasoning channel with empty stdout content
  (decode 3 tokens, 1.93 s), confirming the chat-gated initial-reasoning path.
* This CPU path is honest demand-paging throughput (8.69 GB active weights per
  token via mmap on the CPU, no expert cache/prefetch, no batched prefill, no
  GPU usage) and is preserved unchanged bit-for-bit; it is not advertised as a
  production-speed configuration. The optional wgpu/hybrid GPU path
  (`--device gpu|auto`) executes the full text forward on the RTX 4080 with
  routed-expert host staging; see [`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md)
  for its coverage table, measured cold/warm speed and honest limits.

## Image input

The container holds the vision tower (`vision/*`, 299 bindings, ~0.97 GiB: 32
blocks of width 1024). `loki-formats::legacy_v3_vision` opens it as a virtual
projector file over the same map, so `--image` and image content work without
`--mmproj`. [`VISION.md`](VISION.md) covers the tower, image sizes and usage.

In the text model a position of an image differs from a text token in three ways,
on the CPU and on the GPU:

* its embedding is a row of the tower: `start`, then per row of the image its
  tokens and `newline`, then `end`. All positions carry the token
  `<｜deepseek_image｜>` (129264);
* the router picks its experts with the bias of the vision component (`[40, 384]`)
  instead of `exp_probs_b`;
* it gets no Engram contribution, and no n-gram reaches over an image.

Attention treats all positions alike, so an image is read token by token like
text. `scripts/vision_reference.py` checks the tower; the tests
`image_rows_take_the_place_of_token_embeddings` and
`gpu_image_rows_match_the_cpu_runner` check the three points.

## Limits and deferred work

* **DSpark** (3-stage drafter, 75 tensors) is mapped/validated but not
  executed; CPU speculative decoding (prompt-lookup / draft GGUF) is supported while
  DSpark-based speculation is not. Target-layer hidden taps are not produced.
* **GPU/hybrid execution:** implemented as an explicit wgpu/WGSL hybrid runner in
  `deepseek_v41/gpu.rs` (`--device gpu|auto` with `--gpu-layers all|auto`;
  `--device cpu`/`--gpu-layers 0` stay on this unchanged CPU path). It executes the
  full 40-layer text forward (dense raw/F32 GEMVs, mHC, norms/RoPE, FP8/FP4
  quant-dequant, compressors, indexer scoring, sparse attention with sinks, raw
  IQ1_M/IQ2_XXS/IQ2_XS routed experts, shared expert, Engram projection/gate and
  output head) on the GPU, with host-canonical router/indexer selection readbacks,
  host Engram table gather, and host expert staging through an optional host-RAM
  LRU cache. See [`DEEPSEEK_V41_GPU.md`](DEEPSEEK_V41_GPU.md) for the coverage
  table, layout/budget, measured real-checkpoint speed and remaining limits
  (partial layer offload, VRAM expert cache, batched prefill, DSpark,
  paged KV/snapshots/int8 remain deferred).
* **Execution batching/performance**: prefill chunks run through the same
  token-sequential state machine (no batched dense GEMMs or expert grouping),
  and routed experts use mmap demand paging rather than a bounded raw-expert
  LRU or overlapped IOCP reads; `--expert-cache-mib` and `--expert-io-threads`
  are recorded/reported only. The Engram direct-I/O prefetch path is deferred
  too (mmap row slices are used; the hot-row cache is implemented with eager
  seeding capped at the 131,072 hottest rows and lazy growth for the rest of
  the budget).
* **Engine features**: persistent prompt-cache directories, slot snapshots,
  paged KV, int8 KV and GPU MoE options are rejected; CPU speculative decoding is
  supported and the GPU hybrid runner falls back to standard decode.
* **Chat/tools**: generic minijinja rendering + reasoning split are implemented;
  `loki serve` parses DeepSeek-V4.1 DSML tool-call blocks
  (`<｜DSML｜ calls>`/`invoke`/`parameter`) with streaming/non-streaming parity,
  XML-entity unescaping, typed parameters and malformed-block passthrough.
  Prompt-aware special-token tokenization is deferred.
* **Parity scope**: every step of the forward was compared with the published
  inference code, the container's 423 norm, bias, sink, gate, router-bias,
  indexer and mHC coefficient tensors are bit-identical to the published
  checkpoint, and the Engram token map, multipliers and primes equal the ones the
  published code derives. That comparison found `hc_post` using `comb` transposed
  on both backends, which kept answers fluent but broke tool-call markup and JSON;
  it is fixed. Tokenizer/chat goldens and a short greedy coherence run are
  verified; a full oracle perplexity/NLL parity sweep on the 2,145-token
  corpus was not run in this pass. Near-tie divergence from f32 CPU vs
  bf16/fp8/fp4 reference arithmetic is expected and accepted; quantized
  weights are read directly from the container's mixed IQ1_M/IQ2_XXS/IQ2_XS/
  MXFP4/Q5_K/Q8_0/IQ4_NL formats.
* `loki convert` for legacy v3 DeepSeek containers is deferred; other GGUF
  DeepSeek-V4.1 checkpoints outside this canonical two-container layout are
  rejected rather than guessed.
