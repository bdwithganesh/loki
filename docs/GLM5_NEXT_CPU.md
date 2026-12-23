# GLM-5.3-Flash (`glm5-next`) CPU backend

Status: **CPU text inference implemented** in `crates/loki-engine/src/glm5_next/`
(`--device cpu`, `--gpu-layers 0`, or the CPU fallback of `--device auto`); the wgpu/WGSL
GPU + prefix-hybrid backend is documented separately in [`docs/GLM5_GPU.md`](GLM5_GPU.md).
The CPU backend loads from split (or single-file) GGUF checkpoints with
`general.architecture = glm5-next`. The loader validates every metadata key and the exact
1,412-tensor inventory, then runs token-by-token text generation on the CPU quantization kernels
through the normal engine, sampling, chat, streaming and stop-token paths. CPU speculative
decoding (prompt-lookup / draft GGUF) is supported; NextN/MTP execution,
paged KV, slot snapshots, int8 KV and multimodal inputs are deferred; the
loader rejects those options explicitly instead of silently ignoring them. Block 45 (the
NextN/MTP block) is validated but never executed. GPU and expert-cache options remain rejected
on the CPU path. See [`SPECULATION.md`](SPECULATION.md).

## Geometry and schedule

| Item | Value |
|---|---|
| Checkpoint geometry | hidden 4,096, vocab 154,880, context 1,048,576, RMS epsilon 1e-5, LayerNorm epsilon 1e-6 |
| Blocks | 46 total in the reference checkpoint: 45 text layers (0..44) + optional NextN/MTP block 45 (29 tensors, validated, not executed); text-only conversions may omit block 45 (`block_count = 45`, `nextn_predict_layers = 0`) |
| Text mixer schedule | 34 KDA layers (layers `i % 4 != 3`) + 11 NoPE MLA/DSA layers at 3, 7, 11, ..., 43 |
| KDA | 64 heads x 128 dims (= 8,192 projection width), depthwise causal conv kernel 4, gate lower bound -5.0 |
| MLA | 64 query heads, `q_lora_rank` 1,536, `kv_lora_rank` 512, `qk_nope_head_dim` 256, `v_head_dim` 256, no positional rotation (`rope.dimension_count = 0`) |
| Indexer | 32 heads x 128 dims, key pool 4 tokens per group, `top_k` 2,048 tokens = 512 complete groups, unfinished tail always selected outside the budget |
| mHC hyper-connections | 4 residual streams (width 16,384), 24 projection outputs (4 pre + 4 post + 16 comb), Sinkhorn 20 iterations, epsilon 1e-6 |
| Dense MLP | layers 0..2, width 12,288, clamped SwiGLU (`swiglu_clamp_exp`) |
| MoE | layers 3..44 (and validated block 45): 288 routed experts, top-8, expert width 2,048, one shared expert width 2,048, sigmoid gating, unbiased-score weights normalized + scaled by 2.5, expert-group count 1, expert weight scale 2.5, clamp tables `swiglu_clamp_exp` / `swiglu_clamp_shexp` (`block_count` entries each: 46 reference / 45 text-only) |
| Tokenizer | GPT-2 byte-level BPE, `tokenizer.ggml.pre = glm4`, 154,880 tokens; eos/pad/unk 154,820, bos 154,822, eot 154,827, eom 154,829; chat template 10,648 bytes |
| Quantization observed | F32, Q8_0, Q6_K, Q4_K, Q3_K, IQ4_XS, IQ3_XXS for the text matrices; F32/Router/norm/conv tensors are F32-only |

### Metadata validation

`Glm5NextConfig::from_gguf` requires `general.architecture = glm5-next`, `general.type = model`,
all 41 `glm5-next.*` keys and 12 tokenizer keys. Optional `general.name`, `general.file_type`
and `general.quantization_version` (must be 2 when present) are validated; other non-architecture
namespaces (sampling/license/quantizer/split keys) are ignored. Any unknown `glm5-next.*` key is
rejected because it may affect geometry or semantics. Geometry checks include:

- `block_count = 45 + nextn_predict_layers` with `nextn_predict_layers` limited to `0` (45 text
  blocks, no MTP tensors) or `1` (46 blocks including MTP block 45), `embedding_length = 4096`,
  `feed_forward_length = 12288`, `vocab_size = 154880`, `context_length = 1048576`;
- `attention.head_count = 64`, `q_lora_rank = 1536`, `kv_lora_rank = 512`, `key_length = 512`,
  `value_length = 512`, `key_length_mla = 256`, `value_length_mla = 256`,
  `rope.dimension_count = 0` (NoPE);
- `attention.head_count_kv` (length `block_count`) must be exactly 1 at MLA slots (`3, 7, 11, 15,
  19, 23, 27, 31, 35, 39, 43`, plus block 45 when `nextn_predict_layers = 1`) and 0 at KDA slots
  (KDA = 0, MLA = 1);
- `layer_norm_rms_epsilon` 1e-5 and `layer_norm_epsilon` 1e-6 (within float tolerance);
- `kda.head_dim = 128`, `ssm.conv_kernel = 4`, `kda.gate_lower_bound` finite and negative;
- `attention.indexer.head_count = 32`, `key_length = 128`, `top_k = 2048`, `kpool = 4`,
  `index_share_mtp` boolean; `top_k` must be a positive multiple of `kpool` (512 groups);
- `hyper_connection.count = 4`, `sinkhorn_iterations = 20`, `epsilon = 1e-6`;
- `expert_count = 288`, `expert_used_count = 8`, `expert_feed_forward_length = 2048`,
  `expert_shared_feed_forward_length = 2048`, `expert_shared_count = 1`,
  `leading_dense_block_count = 3`, `expert_group_count = 1`, `expert_group_used_count = 1`,
  `expert_gating_func = 2` (sigmoid), `expert_weights_scale = 2.5`, `expert_weights_norm = true`,
  `swiglu_clamp_exp` / `swiglu_clamp_shexp` arrays of `block_count` (46) finite positive numbers
  (45 entries when `nextn_predict_layers = 0`);
- tokenizer `model = gpt2`, `pre = glm4`, tokens/token_type lengths 154,880, non-empty merges,
  the expected control tokens at ids 154,820..154,842 (including the open/close reasoning tags
  at 154,841/154,842), the expected special token ids, absent/false `add_bos_token`/`add_eos_token`/
  `clean_spaces`, and a non-empty chat template.

### Tensor inventory

The exact expected inventory has **1,412 tensors** for the 46-block checkpoint (the text-only
45-block conversion has **1,383**, dropping the 29 NextN/MTP tensors):

| Group | Count |
|---|---:|
| Global: `token_embd.weight`, `output_norm.weight`, `output.weight` | 3 |
| Dense KDA blocks 0, 1, 2 | 3 x 26 = 78 |
| KDA MoE blocks (31 blocks) | 31 x 31 = 961 |
| MLA MoE blocks 3, 7, ..., 43 (11 blocks) | 11 x 31 = 341 |
| NextN/MTP block 45 (MLA + indexer + MoE + `nextn.*`, no mHC tensors) | 29 |
| **Total** | **1,412** |

`validate_tensors` checks every name, exact dims, storage-type rules and byte range. 1D vectors,
convolution taps (`ssm_conv1d_q/k/v.weight` [4,1,8192]), router projections (`ffn_gate_inp.weight`
[4096,288]), indexer projection/ape and other auxiliary tensors must be F32; all 2D/3D weight
matrices accept any supported `GgmlType` whose block size divides the contiguous column dimension
(`cols % block_size == 0`). Per MoE block, routed expert gate and up tensors must share one
storage type (down may differ). Byte ranges are resolved through the backing store so split
GGUF shards are validated against their own shard-local offsets and bounds.

Global tensors: `token_embd.weight` [4096, 154880] Q8_0, `output_norm.weight` [4096] F32,
`output.weight` [4096, 154880] Q6_K (untied).

Common per text block: `attn_norm.weight`, `ffn_norm.weight` [4096] F32; `hc_attn_fn.weight` /
`hc_ffn_fn.weight` [16384, 24] Q8_0; `hc_attn_base.weight` / `hc_ffn_base.weight` [24] F32;
`hc_attn_scale.weight` / `hc_ffn_scale.weight` [3] F32.

KDA layers (34 blocks): `attn_q/k/v.weight` [4096, 8192], `attn_output.weight` [8192, 4096],
`ssm_conv1d_q/k/v.weight` [4, 1, 8192] F32 (per-channel four taps, oldest first),
`ssm_a` [64] F32 (strictly negative stored decay rate `-exp(A_log)`), `ssm_dt.bias` [8192] F32,
`ssm_norm.weight` [128] F32, `ssm_beta.weight` [4096, 64], `ssm_f_a.weight` [4096, 128],
`ssm_f_b.weight` [128, 8192], `ssm_g_a.weight` [4096, 128], `ssm_g_b.weight` [128, 8192].

Dense layers 0..2 add `ffn_gate.weight` / `ffn_up.weight` [4096, 12288] and
`ffn_down.weight` [12288, 4096].

MLA layers (11 blocks): `attn_q_a.weight` [4096, 1536], `attn_q_a_norm.weight` [1536] F32,
`attn_q_b.weight` [1536, 16384], `attn_kv_a_mqa.weight` [4096, 512], `attn_kv_a_norm.weight`
[512] F32, `attn_k_b.weight` [256, 512, 64] (per head `[kv_lora rows, nope cols]`, i.e. `nope`
contiguous for the absorbed query projection), `attn_v_b.weight` [512, 256, 64] (per head
`[v_head rows, kv_lora cols]`, i.e. `kv_lora` contiguous), `attn_output.weight` [16384, 4096].
Indexer tensors: `indexer.attn_q_b.weight` [1536, 4096], `indexer.attn_k.weight` [4096, 128],
`indexer.k_norm.weight` / `indexer.k_norm.bias` [128] F32, `indexer.proj.weight` [4096, 32] F32,
`indexer_compressor_gate.weight` [4096, 128], `indexer_compressor_ape.weight` [128, 4] F32.

MoE blocks (and block 45) add `ffn_gate_inp.weight` [4096, 288] F32, `exp_probs_b.bias` [288]
F32, shared `ffn_gate_shexp.weight` / `ffn_up_shexp.weight` [4096, 2048] and
`ffn_down_shexp.weight` [2048, 4096], routed `ffn_gate_exps.weight` / `ffn_up_exps.weight`
[4096, 2048, 288] and `ffn_down_exps.weight` [2048, 4096, 288] (expert-major; gate and up share
a storage type).

MTP block 45 additionally carries `nextn.eh_proj.weight` [8192, 4096], `nextn.enorm.weight` /
`nextn.hnorm.weight` / `nextn.shared_head_norm.weight` [4096] F32 and shares `output.weight`;
none of block 45 is executed.

Observed quantization histogram of the real split checkpoint (1,412 tensors):
F32 638, Q8_0 644, IQ3_XXS 82, IQ4_XS 41, Q6_K 4, Q3_K 2, Q4_K 1.

## Forward semantics

All activations, gates, recurrent/latent state and attention math are f32. Each token runs the
45 text blocks sequentially:

1. Look up the token embedding row (Q8_0) and copy it into all four residual streams.
2. For each text block:
   - **mHC attention read:** unweighted RMSNorm over the flattened 16,384 stream values with
     RMS epsilon; project with `hc_attn_fn` to 24 values (`pre[4] | post[4] | comb[4x4]`).
     `pre = sigmoid(pre_w*pre_scale + pre_b) + eps`, `post = 2*sigmoid(post_w*post_scale + post_b)`,
     `comb = softmax(comb_w*comb_scale + comb_b, dim=-1) + eps`. Sinkhorn-Knopp normalization does
     one column pass (`sum(dim=-2)+eps`) followed by 19 row/column pass pairs (`sum(dim=-1)+eps`,
     then `sum(dim=-2)+eps`). Collapse `collapsed = sum_s pre[s]*stack[s]`, then apply
     `attn_norm` RMSNorm.
   - **KDA mixer** (34 layers): `q|k|v` projections (8,192 each) are concatenated, passed through a
     causal depthwise convolution (kernel 4, three history samples per channel, oldest first) and
     SiLU. Per head: L2-normalize q and k with `eps = 1e-6` inside the square root, scale q by
     `1/sqrt(128)`; forget gate
     `g[h,d] = gate_lower_bound * sigmoid((-ssm_a[h]) * (f[h,d] + dt_bias[h,d]))` where
     `f = f_b(f_a(x))` and `ssm_a[h] < 0`; `beta[h] = sigmoid(b_proj(x)[h])`. State
     `S[64, 128, 128]` is key-dimension outer, value-dimension contiguous:
     `S *= exp(g)`, `mem = k^T S`, `delta = beta * (v - mem)`, `S += k outer delta`,
     `out = q^T S`. Output gate `z = g_b(g_a(x))`; per-head RMSNorm over 128 dims (RMS epsilon)
     times `ssm_norm.weight` times `sigmoid(z)`; then the `attn_output` projection.
   - **MLA/DSA mixer** (11 layers, NoPE): `q_resid = rms_norm(q_a(x), q_a_norm)`,
     `q = q_b(q_resid)` -> `[64,256]`; `kv_a(x)` normed by `kv_a_norm` gives the 512-dim latent,
     appended to the layer cache (no positional rotation). Indexer: LayerNorm (`eps = 1e-6`)
     of `attn_k(x)`; `gates = compressor_gate(x)`; `q_idx = attn_q_b(q_resid)` -> `[32,128]`;
     `weights = proj(x) * 32^-0.5`. Tokens are grouped in consecutive groups of 4; on every
     fourth token the compressed key is `sum_j softmax_j(gates[j] + ape[j]) * k[j]` per
     dimension, appended to the complete group keys (unfinished tail tokens are never scored).
     Group score `sum_h weights[h] * relu((q_idx[h] . group_key)/sqrt(128))`; take the top
     `min(512, complete_groups)` groups (ties prefer lower group index; all groups when
     `complete_groups <= 512`, so attention is dense through 2,048 tokens), expand to all tokens
     of the selected groups, and append the unfinished tail positions (outside the budget).
     Attention uses exact absorption: `q_abs[h,r] = sum_d k_b[h,r,d]*q[h,d]`,
     `score[h,j] = (q_abs[h] . latent[j]) / sqrt(256)`, softmax per head over the selected
     positions (ascending order), `agg[h] = sum_j p[h,j]*latent[j]`, and
     `out[h,d] = sum_r v_b[h,d,r]*agg[h,r]`; the flattened `[64,256]` output goes through
     `attn_output`. This is algebraically identical to expanding keys/values per selected token
     but avoids the expansion cost.
   - **mHC attention combine:** `stack[s] = post[s]*attn_out + sum_j comb[j][s]*old_stack[j]`.
   - **mHC FFN read** with `hc_ffn_*` and `ffn_norm`, identical to the attention read.
   - **Dense MLP** (layers 0..2): `down(silu(min(gate, L)) * clamp(up, -L, L))`, `L =
     swiglu_clamp_exp[layer]` (gate is clamped only above, up on both sides).
   - **MoE** (layers 3..44): `logits = ffn_gate_inp(x)` in f32; `scores = sigmoid(logits)`;
     `choice = scores + exp_probs_b.bias`; top-8 by choice (ties lower expert index), routing
     weights are the unbiased `scores` divided by `(sum + 1e-20)` and multiplied by 2.5. The
     shared expert (clamp `swiglu_clamp_shexp[layer]`) is added unweighted; routed experts are
     evaluated in rank order with `swiglu_clamp_exp[layer]` and accumulated weighted into the
     output.
   - **mHC FFN combine**, identical to the attention combine.
3. Final collapse is the unweighted mean of the four streams, followed by `output_norm` RMSNorm
   and the untied `output.weight` projection producing 154,880 f32 logits.

## Tokenizer and chat rendering

`loki-tokenizer` adds the `glm4` pre-tokenizer pattern (letters without combining marks, digits
grouped up to three per token, case-insensitive English contractions, punctuation/whitespace runs)
and selects it when `tokenizer.ggml.pre` contains `glm4`. Special/control and user-defined tokens
(`[gMASK]`, `<sop>`, channel tags, `<think>`/`</think>`) are atomic. For the reference prompt
`[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hi, 2+2?<|assistant|><think>`, the tokenizer
produces the golden ids `[154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827,
13041, 11, 220, 17, 10, 17, 30, 154828, 154841]`, matching an independent reference GPT-2 BPE +
`glm4` regex oracle.

The embedded 10,648-byte chat template calls Python string/dict methods
(`str.strip`, `dict.items`, `tojson(ensure_ascii=False)`) that minijinja's value model does not
provide, so `loki-engine` renders the GLM layout natively when the template markers are present.
(`loop_controls` is enabled and supplies `{% break %}`; it is not a blocker for generic templates.)
It supports
`reasoning_effort` (`low`, `high`, default `max`, capitalized in the reasoning-effort system
header), `clear_thinking`, system/user/assistant/tool messages, `<think>`/`</think>` assistant
reasoning, tool definitions (omitting `defer_loading`/`strict` keys, skipping deferred tools),
`<tool_call>` arguments with JSON values, grouped `<|observation|>` tool results and
deterministic reordering of tool results to the preceding assistant tool-call order when ids
match uniquely. The generation prompt ends with `<|assistant|><think>`; a 15-case golden suite
matches Python Jinja (+ `loopcontrols`, `json.dumps`-based `tojson`) byte-for-byte. For generic
templates, `render_chat_template` now enables minijinja `loop_controls` and installs a
Python-`json.dumps`-compatible `tojson` filter (`ensure_ascii`, `sort_keys`, `separators`,
`indent`).

Stop tokens registered at engine load: eos 154,820 (`<|endoftext|>`), eot 154,827 (`<|user|>`)
and eom 154,829 (`<|observation|>`). Because generated chat streams start inside the open
reasoning block, the engine initializes `ThinkParser` in reasoning mode when a `glm5-next` chat
prompt ends with tokens `[154828, 154841]` (`<|assistant|><think>`), so the first `</think>` token
switches to content without emitting an opening marker. A small permissive extension accepts
OpenAI-style tool-call `arguments` encoded as a JSON object string (or missing/null) in the
native renderer; the reference template would raise on those inputs.

## Engine and CLI integration

- `Engine::load` probes `general.architecture = glm5-next`, validates options, metadata and
  tensors, registers the extra stop tokens, and creates `Glm5NextRunner` slots with backend label
  `cpu (glm5-next)` on the CPU path (`cpu (glm5-next; auto: GPU unavailable: ...)` when
  `--device auto` finds no adapter) and `ModelInfo.kv_type = "f32"` (`Glm5NextRunner::kv_type()`
  returns `KvCacheType::F32`). `ModelInfo.glm5_next` carries the summary
  (hidden/vocab, text layers, KDA/MLA/dense/MoE layer counts, nextn blocks, experts/top-k/shared,
  KDA heads/dims, MLA heads/LoRA/head dims, indexer heads/top-k/kpool, mHC streams, context
  length); the GPU/hybrid backend adds `ModelInfo.glm5_next.gpu` (see
  [`docs/GLM5_GPU.md`](GLM5_GPU.md)). `ModelInfo.warnings` notes that the validated NextN/MTP
  block is skipped.
- `loki inspect <shard|dir>` reports `glm5-next` as loadable (`gguf-sharded`, 4 shards, 1,412
  tensors, dtype histogram and per-shard counts/bytes).
- `loki run|chat|serve|bench|info|tokenize` accept a shard path or the split directory through the
  split-aware `GgufFile` loader. `loki info`/`tokenize` keep the CPU validation path and clear
  GPU-only budget/cache flags, so `loki --vram-budget-mib N info` still reports the CPU-probe
  summary; `run`/`chat`/`serve`/`bench` report the loaded GPU/hybrid backend and layout.
- On the CPU path (`--device cpu` or `--gpu-layers 0`), deferred features fail fast with
  `EngineError::UnsupportedFeature` prefixed `glm5-next:`: `--gpu-layers N` with `N > 0`,
  `--gpu-layers auto`, `--kv-type int8`, `--kv-page-dir`/`--kv-pool-mib`/`--kv-page-kib`,
  `--prompt-cache-dir`, MoE
  cache/format/fast-path options, `--vram-budget-mib`, non-default GPU weight formats and
  `--host-expert-cache-mib`/`--mimo2-prefill-chunk`. CPU speculative decoding
  (`--speculative auto|prompt|draft` + `--draft-model`) is supported; GPU/hybrid accepts the
  options and falls back to standard decode. `--gpu-layers all|auto|N` (1..=45),
  `--device gpu`, `--vram-budget-mib`, `--moe-expert-cache-mib`, `--host-expert-cache-mib` /
  `--moe-host-cache-mib`, `--moe-expert-format auto|raw` and `--moe-fast-path auto|off` are
  accepted by the GPU/hybrid path. The CLI `--gpu-layers` guard no longer rejects `glm5-next`
  (explicit GPU-layer requests reach engine validation). Slot snapshot APIs and paged KV
  return clear unsupported errors on both paths; speculative verification uses the CPU or
  falls back on GPU/hybrid.

## Slot state

| Component | Per slot |
|---|---|
| KDA layers (34) | per layer: conv history `3*8192*3` f32 (294,912 B) + delta state `64*128*128` f32 (4,194,304 B) = 4,489,216 B/layer; **152,633,344 B (145.56 MiB)** total |
| MLA latent cache (11 layers) | 512 f32 (2,048 B) per token per layer = 22,528 B/token; grown lazily |
| Indexer keys (11 layers) | 1 group key of 128 f32 per 4 tokens per layer = 128 B/token/layer average (1408 B/token); tail `2*4*128` f32 (4,096 B) per layer fixed = 45,056 B; lazy group vector |
| State estimate (`state_bytes_at`) | 153,444,352 B (146.34 MiB) at 32 positions; 348,762,112 B (332.6 MiB) at 8,192; 3,290,017,792 B (~3.06 GiB) at 131,072; 25,251,393,536 B (~23.5 GiB) at 1,048,576 |
| Logits/scratch | 154,880 f32 logits (~605 KiB) plus per-call scratch; token history up to 4 B/position is not included in the estimate |

`state_bytes_at` / `kv_cache_bytes_at` report the KDA + latent + indexer estimate above; latent
and indexer group vectors grow on push and are never preallocated to the configured capacity.
`reset()` clears all recurrent, convolution, latent, indexer, tail and token-history state;
`rewind(pos)` replays the retained token prefix sequentially (O(pos)).

## Verification

Workspace totals on the merged master `41d779b` tree (including MiniMax-M3 `minimaxm31_sakura`,
MiMo2, split GGUF and CRLF `.jinja` LF normalization): `cargo test --workspace` = **877 passed, 0
failed, 2 ignored** (875 unit/integration + 2 `loki-io` doctests; RTX 4080 zero skips), and the
no-adapter run passes the same 877 tests with **114 skip lines** (108 master baseline GPU/env +
6 GLM env-gated skips: 5 `tests/glm5_next_real.rs` tests + 1 `glm5_real_weight_parity` lib unit
test). Breakdown: `loki-formats` 89, `loki-cli` 23 (14 lib + 9 `formats_cli`), `loki-engine` 511
passed + 1 ignored (438 lib + 1 ignored helper, 15 `formats`, 15 `mimo2`, 10 `minimaxm3`, 7
`qwen4exp`, 6 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 5 `glm5_next_real`),
`loki-gguf` 101 passed + 1 ignored helper (89 lib + 1 `simd_env` + 11 `split`), `loki-tokenizer`
11, `loki-registry` 4, `loki-serve` 62, `loki-io` 74 + 2 doctests. `cargo fmt --all -- --check` is
clean, `cargo check --workspace --all-targets` / `cargo check -p loki-engine --features fixtures
--all-targets` report zero warnings, and release `loki-cli` + `loki-engine --features fixtures
--examples` builds succeed. Merge/CRLF notes: master's arch-aware shared `template_tojson`
(MiniMax bare default `ensure_ascii=false`, all other templates Python `ensure_ascii=true`,
explicit kwargs win), MiniMax XML/tool/thinking handling and all MIMO2/GLM APIs coexist;
`.gitattributes` pins `*.jinja text eol=lf`, and GLM tests/golden generator normalize
`\r\n`?`\n` defensively (simulated CRLF working-copy template passed 6/6 GLM tests and the
real tokenizer/template test).

On the later `feat/muse-glimmer-cpu` merges (`e1903d7`, then `bafca31` adding DeepSeek-V4.1),
the workspace totals are: `cargo test --workspace` (with `LOKI_MUSE_GLIMMER_MODEL` set) = **953
passed, 0 failed, 2 ignored** (951 unit/integration + 2 `loki-io` doctests; RTX 4080 zero GPU
skips); `loki-engine` 566 passed + 1 ignored (467 lib + 1 ignored helper, 14 `deepseek_v41`, 15
`formats`, 6 `glm5_next`, 6 `glm5_next_config`, 9 `glm5_next_ops`, 5 `glm5_next_real`, 15
`mimo2`, 10 `minimaxm3`, 12 `muse_glimmer`, 7 `qwen4exp`), `loki-formats` 101, `loki-gguf` 101
+ 1 ignored, `loki-io` 74 + 2 doctests, `loki-serve` 64, `loki-cli` 25, `loki-tokenizer` 16,
`loki-registry` 4; no-adapter (`LOKI_GPU_ADAPTER=__no_such_adapter__`, env unset, `-- --nocapture`)
passes the same 953 tests with **118 skip lines** (96 GPU + 22 env-gated, 20 with
`LOKI_MUSE_GLIMMER_MODEL` set). See `docs/MUSE_GLIMMER_CPU.md` and `docs/PORTING.md`.

Synthetic tests (always run; GPU tests skip cleanly without an adapter):

- `tests/glm5_next_config.rs` (6 tests): accepts real-shaped metadata and checks all summary /
  `ModelConfig` values plus the 1,412-tensor count formula; accepts a text-only 45-block
  conversion (`block_count = 45`, `nextn_predict_layers = 0`, 45-entry KV/clamp tables, 1,383
  expected tensors) and rejects inconsistent combinations; rejects missing required keys, unknown
  `glm5-next.*` keys, geometry/schedule/clamp/expert/tokenizer mutations and wrong layer mixer
  schedules; validates the 117-tensor tiny inventory and rejects missing/extra/wrong-shape
  tensors, F32-rule violations (norm, convolution, router), block-size-incompatible matrix
  quantization, expert gate/up type mismatch (down may differ) and inconsistent direct configs.
- `tests/glm5_next_ops.rs` (9 tests): operator goldens generated from reference PyTorch formulas
  (`tests/fixtures/glm5_next/gen_ops_goldens.py`, 19.5 KB `ops_goldens.json`) for mHC
  plan/collapse/combine (3 and 20 Sinkhorn iterations), KDA forget gate, recurrence with
  per-token L2 normalization, gated norm, indexer LayerNorm/compression/scores/selection, MoE
  routing (biased choice, unbiased normalized weights, ties), clamped SwiGLU, and MLA absorption
  against explicit expansion in float64; boundary tests cover dense-to-sparse indexer selection
  at 512 groups / 2,048 tokens, tail inclusion, tie-breaking, asymmetric clamp, KDA helpers, and
  per-slot state layout/lazy growth/exact byte-size formulas.
- `tests/glm5_next.rs` (12 tests): a 4-layer tiny model (dense KDA, KDA MoE, MLA+indexer MoE;
  hidden 16, 2 KDA/2 MLA heads, 4 experts top-2, kpool 2, top_k 4 so 10 tokens exercise dense,
  sparse and tail selection) generated by `tests/fixtures/glm5_next/gen_tiny_oracle.py` with the
  reference PyTorch model class in float32 (`tiny_oracle.json`, 117 tensors): per-position logits
  for all 10 tokens, 4 autoregressive greedy steps, batch prefill, reset/rewind replay, position
  and capacity errors, and identical results when opened from the model directory, shard 1 or
  shard 2 of a synthetic 2-shard split GGUF (shard 1 metadata-only). Logits match within `1e-4`.
  Also includes the 15-case chat-template golden suite matching Python Jinja renders byte-for-byte
  and the `ThinkParser` initial-reasoning test, plus the 3 GPU tests documented in
  [`docs/GLM5_GPU.md`](GLM5_GPU.md) (tiny F32 full GPU + hybrid smoke, quantized
  6-layer/4-MoE-layer GPU/hybrid parity including Q6_K/Q8_0/F32 routed experts,
  eviction/host-cache/multi-slot/prefetch/rewind/hybrid-prefill, concurrent
  arena-wrap and error-scope recovery, budget/capacity/error-rollback/planner
  structural errors and GPU option validation).
- `loki-tokenizer` adds `glm4` pre-tokenizer tests (digit groups of at most three, combining
  marks separated, atomic template/special tokens).
- `loki-cli` guard test now accepts explicit GPU layer requests for `glm5-next`
  and the other GPU-capable backends (they are validated by `Engine::load`) and
  rejects only `minimaxm31_sakura`; `cpu_validation_runtime` clears GPU-only
  budget/cache flags for `info`/`tokenize`. `ModelInfo.offload` is `None` for the
  dedicated `glm5-next` backend (matching Muse/DeepSeek); placement is reported
  in `glm5_next.gpu`.
- **Real-weight parity (`glm5_real_weight_parity` unit test in
  `src/glm5_next/runner.rs`, env-gated by `LOKI_GLM5_MODEL`; pinned
  `tests/fixtures/glm5_next/real_weight_parity.json`, 756 KB)**: independent PyTorch/transformers
  5.27.1 reference math on real dequantized UD-Q3_K_XL weights (tolerance `5e-5 *
  max(1, |expected|)`):
  - mHC layer-0 attention and layer-3 FFN: post/comb/input RMSNorm max abs `8.94e-8` /
    `2.10e-9` (layer 0) and `1.79e-7` / `9.31e-10` (layer 3), normalized collapsed input max abs
    `7.45e-8` / `3.58e-7`, rel L2 `2.37e-7` / `3.11e-7`.
  - KDA layer 0 (4 tokens, real `attn_q/k/v`, conv `q|k|v` tap layout, `ssm_a`, `f/g` projections,
    deltas, gated norm): t0 max abs `5.36e-9`, t3 max abs `6.52e-9`, rel L2 `7.04e-7`.
  - NoPE MLA layer 3 (6 tokens, q/kv LoRA norms, `attn_k_b`/`attn_v_b` head transposes,
    absorption vs reference expansion): t3 max abs `1.03e-6`, t5 max abs `1.88e-6`, rel L2
    `1.31e-6`.
  - Sparse indexer on real layer-3 weights with runtime `index_topk` lowered to 8 (2-group
    budget) over 12 tokens: all 12 attended-position sets match the reference; at position 11
    (three complete groups) the top two groups are selected, positions `[0..7]`, dropping tokens
    8-11 and matching sparse-attention output (max abs `5.07e-7`, rel L2 `6.80e-7`).
  - MoE layer 3: real router logits max abs `1.61e-6`; top-8 expert ids/weights identical (all 8
    weight diffs <= `5.96e-8`); full routed+shared MoE output using the 8 selected real expert
    rows max abs `2.57e-7`, rel L2 `8.67e-7`. Dense layer-0 clamped MLP max abs `8.35e-7`.
  - Final RMSNorm max abs `4.77e-7`; full 154,880-vocab output head logits max abs `8.58e-6`,
    mean abs `8.37e-7`, rel L2 `5.29e-7`; top-20 token ids identical; sampled logits max abs
    `1.91e-6`.
  - All blueprint layout unknowns (`conv q|k|v` concatenation/tap order, `ssm_a` sign,
    `attn_k_b`/`attn_v_b` transposes/absorption, expert-major rows, mHC `fn/base/scale` split)
    were confirmed against real weights; no runner layout correction was required.

Real-checkpoint tests in `tests/glm5_next_real.rs` run only when `LOKI_GLM5_MODEL` points to a
split shard or the split directory (otherwise they print skip lines and return; the default
workspace run stays self-contained):

- `loki_formats::inspect` from the shard, directory and sibling parts: 4 shards
  [0, 496, 469, 447] tensors, 1,412 total, 147,526,401,400 tensor bytes, exact dtype histogram,
  `loadable: true`, no hint; the `formats` split test (`LOKI_GLM_SPLIT_PART1`/`LOKI_GLM_SPLIT_DIR`)
  checks the same merged view.
- Metadata/tensor validation on the real split checkpoint, block counts (3 global, 26/26/26,
  31/31/31, 29 for MTP block 45 with no mHC tensors), storage-type spot checks, and state byte
  estimates.
- Real tokenizer goldens (R1 prompt ids, digit grouping, Unicode text round-trips), all 15 chat
  golden renders with the embedded 10,648-byte template, stop-token registration
  `[154820, 154827, 154829]`, `Engine::load` `ModelInfo` fields, summary equality, `kv_type =
  "f32"`, `kv_cache_bytes` 153,444,352 at capacity 32 and 348,762,112 at 8,192, and the MTP
  warning.
- Deferred-option rejection for the CPU-only variants plus acceptance of `GpuLayers::Fixed(0)`;
  `Device::Auto` + default `GpuLayers::All` dispatches to the GPU/hybrid backend when an adapter
  is available (`ModelInfo.glm5_next.gpu` populated, `kv_cache_bytes_at` consistent) or to
  `cpu (glm5-next; auto: GPU unavailable: ...)` otherwise; slot snapshot save via
  `Engine::save_slot_to` returns `UnsupportedFeature("glm5-next slot snapshots are not
  implemented on the CPU backend")` on the CPU path (`... on the GPU/hybrid backend` on the GPU
  path) and leaves no snapshot file behind.
- Env-gated real GPU parity/speed test `glm5_real_gpu_greedy_parity_and_speed` (requires
  `LOKI_GLM5_MODEL` + a non-CPU adapter; see [`docs/GLM5_GPU.md`](GLM5_GPU.md)).
- Heavy real forward smoke (`LOKI_GLM5_RUN_SMOKE=1`): loads the model, runs raw prompt `Hi`
  (one token, 13041) with top-3 logprobs, asserts the verified greedy output `[154822]` =
  `"[gMASK]"`, finish-by-length, top-3 token ids `[154822, 315, 304]` (`[gMASK]`, ` of`, ` in`)
  and top-1 logprob > -0.01 (measured `-0.000108`).
- `[gMASK]` diagnosis: raw `Hi` lacks the `[gMASK]<sop>` chat prefix, so the model's top-1
  prediction is the start marker `[gMASK]` at p=0.999892 with the runner-up `" of"` at logprob
  -15.709. Prefixing `[gMASK]` (tokens `[154822, 13041]`) gives top-1 `","` (11, logprob
  -2.117); the proper R1 chat-template prompt (`Hi, 2+2?`, 19 ids ending `[154828,154841]`)
  generates greedy tokens `[785, 1196, 374, 10156]` = `"The user is asking"` (first-token
  logprob -0.0535; alternatives `</think>` -3.054, `"This"` -6.177), and a 24-token France chat
  prompt (`What is the capital of France? Answer in one word.`) produces the same four-token
  prefix (first-token logprob -0.0159). Raw `[gMASK]` output is therefore genuine model behavior
  for a prompt format mismatch, not a layout/norm/tokenizer bug. Raw CLI/API prompts should
  include the model's markers or use chat mode.

The full 137.4 GiB checkpoint cannot be materialized in float32 on the test machine, so full-model
reference logits are not computed; numerical parity is covered by the independent real-weight
layer/head probes above, the reference tiny-model full-forward oracle and operator goldens.
The real-checkpoint integration tests cover structural metadata/inventory/tokenizer/template/
state/option paths plus the strengthened raw smoke; the pinned real-weight probe runs as an
env-gated library unit test.

## Measured CPU performance

Measured on the development machine (Windows 11, Ryzen 9 7950X, 96 GiB DDR5, NVMe Gen5, release
`loki-cli`, one slot, sequential token-by-token prefill):

| Run | Result |
|---|---|
| `loki inspect <part1>` (warm header-only) | ~0.15 s; `loki tokenize` (includes `Engine::load` config/tensor validation and runner weight-vector load) ~1.6 s in a debug test run / 0.28 s load in release |
| Release `loki run --device cpu --gpu-layers 0 --ctx-size 32 --max-tokens 1 --prompt "Hi"` | 10.9 s wall total: 0.28 s load + 7,292 ms for one prompt token (7.29 s/token); generated token is `[gMASK]` (154,822); finish length (diagnostic repeats measured 23.8 s cold-ish raw prefill, 16.3 s for `[gMASK]` + `Hi`) |
| Release chat run (system + user prompt, 17 prompt tokens, 2 generated tokens, ctx 32) | 60.6 s wall total: 53,399 ms prefill (3.14 s/token average; page cache warms as experts repeat) + 1,377 ms decode for 2 tokens (one forward + sampling) |
| Diagnostic chat-template runs (release, ctx 64, thinking on, 4 greedy tokens) | R1 19-token prompt `Hi, 2+2?`: 81.9 s prefill in one run and 36.3 s in a warm repeat; France 24-token prompt (`What is the capital of France? Answer in one word.`): 18.4 s prefill; both generated `[785,1196,374,10156]` = `The user is asking` (reasoning prefix, truncated at 4 tokens) |

The checkpoint is 137.4 GiB and reads are demand-paged from the mmap; each token touches several
GB of routed expert weights, so timings depend strongly on OS page cache and storage speed. The
first token after a cold cache is slower than warm-cache tokens; these are single run
measurements, not a benchmark suite. Prefill is deliberately sequential in this phase (no chunked
KDA prefill or grouped expert batching yet). `[gMASK]` on raw `Hi` is expected model behavior
for a prompt without the `[gMASK]<sop>` chat prefix (see the diagnosis in Verification), not a
load/forward defect.

## Limits and deviations

- MTP block 45 is validated (29 tensors) but skipped; `ModelInfo.warnings` reports this.
  CPU speculative decoding (prompt-lookup / draft GGUF) is supported; GPU/hybrid falls back
  to standard decode; MTP block-45 execution/drafting is not implemented.
- No paged KV, no slot snapshots, no int8 KV, no multimodal projector path on the CPU backend.
  Only the text stack is run. For the wgpu GPU/prefix-hybrid backend (dense/state compute and
  GPU routing on the GPU, bounded VRAM + host-RAM expert LRU caches, `--gpu-layers all|auto|N`),
  see [`docs/GLM5_GPU.md`](GLM5_GPU.md); it is bandwidth/expert-streaming-bound and does not
  change the CPU path.
- At 1M-token context the f32 latent + indexer state is ~23.5 GiB per slot; the estimate and
  lazy growth are documented above. Indexer scoring is linear in the number of complete groups
  per query token.
- `SlotState` has no placeholder MTP state field (unused because block 45 is never executed), and
  `kda_decay` accepts the configured gate lower bound explicitly instead of hardcoding -5.0.
- The native chat renderer is selected by embedded-template markers and supports the template's
  message/tool/reasoning features; generic templates still go through minijinja. Tool-call ids
  are compared as Jinja-rendered strings (`id: 1` matches tool result id `"1"`); a truthy
  non-object `function` or missing/non-string tool-call `name` is rejected like the reference
  template. The renderer keeps two documented permissive extensions for OpenAI-style history:
  `arguments` may be a JSON-object string (parsed), and missing/null `arguments` renders as no
  arguments. JSON number formatting uses serde_json, so Python exponent spellings may differ
  (`1e-7` vs Python's `1e-07`) while values are numerically equivalent.
