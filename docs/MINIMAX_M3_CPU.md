# MiniMax-M3.1-Flash (`minimaxm31_sakura`) CPU backend and GPU hybrid

Loki implements a text-only backend for **MiniMax-M3.1-Flash** GGUF
checkpoints with `general.architecture = "minimaxm31_sakura"`, including split
GGUF shard sets (`<prefix>-NNNNN-of-MMMMM.gguf`). The implementation follows the
PyTorch `MiniMaxM3VLForCausalLM` reference and is validated against it on a tiny
synthetic fixture plus the real 5-shard Q3_K_M checkpoint.

Scope: **text inference on the CPU, or with the dense weights on the GPU** (see
"GPU hybrid"). DSpark drafting, the vision `mmproj` projector, paged KV, int8 KV, slot snapshots, persistent
prompt-cache snapshots and speculative verification are deferred and rejected
with explicit errors.

## Usage

```powershell
$part1 = "<model-dir>\Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001-of-00005.gguf"
.\target\release\loki.exe inspect $part1 --json     # 5 shards, 1188 tensors, gguf-sharded, loadable true
.\target\release\loki.exe info $part1               # minimaxm3 summary, kv_cache_bytes 1,258,291,200 at ctx 8192
.\target\release\loki.exe tokenize $part1 "Hello, world!"
.\target\release\loki.exe run $part1 --device cpu --ctx-size 2048 --max-tokens 16 --temperature 0 --prompt "The capital of France is"
.\target\release\loki.exe run $part1 --device cpu --ctx-size 2048 --moe-expert-cache-mib 32768 --prompt "..."
```

The model directory itself is also accepted (first shard auto-discovery). Options:
`--device auto` (default: GPU hybrid when the dense weights fit, otherwise the CPU),
`--device cpu` or `--gpu-layers 0` (CPU backend), `--device gpu` (hybrid or an error),
`--vram-budget-mib`, `--kv-type f16` (default), `--moe-expert-cache-mib N` (RAM for
routed experts; automatic by default, `0` reads them from the mapped files) and
`--ctx-size` up to 32768. A partial `--gpu-layers N` is rejected.

## GPU hybrid

`minimaxm3/gpu.rs` keeps the projections, norms, routers, shared experts, dense MLPs
and the output head in VRAM (6.70 GiB). MSA block selection, attention, the K/V state
and the routed experts stay on the CPU, so every layer takes two round trips: the
attention inputs, then the expert inputs with the router scores. The residual stream
stays on the GPU. State, limits and rewind are those of the CPU backend.

CPU and GPU logits agree to about 1e-5 on the fixtures. On the real checkpoint a
rounding difference can flip two experts with nearly equal scores, after which the
logits move visibly; [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md) has the analysis.

## Real checkpoint inventory (verified header-only and by load probe)

`Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001..00005-of-00005.gguf` (GGUF v3, 5
shards, 1188 unique tensors, ~203.53 GB tensor payload) loads through the
normal split-GGUF path from part 1, any shard, or the model directory:

| Category | Tensors | Shape (`ne`/GGUF rows x cols) | Type |
|---|---:|---|---|
| `token_embd.weight` | 1 | 200064 x 6144 | Q3_K |
| `output.weight` (untied) | 1 | 200064 x 6144 | Q6_K |
| `output_norm.weight` | 1 | 6144 | F32 |
| `attn_norm` / `ffn_norm` | 120 | 6144 | F32 |
| `attn_q` | 60 | 8192 x 6144 | Q3_K |
| `attn_k` | 60 | 512 x 6144 | Q3_K |
| `attn_v` | 60 | 512 x 6144 | Q5_K layers 0–1, Q4_K layers 2–59 |
| `attn_output` | 60 | 6144 x 8192 | Q4_K |
| `attn_q_norm` / `attn_k_norm` | 120 | 128 | F32 |
| `indexer.q_proj` | 60 | 512 x 6144 | F32 |
| `indexer.k_proj` | 60 | 128 x 6144 | F32 |
| `indexer.q_norm` / `indexer.k_norm` | 120 | 128 | F32 |
| dense `ffn_gate`/`ffn_up`/`ffn_down` (layers 0–2) | 9 | 12288 x 6144 / 6144 x 12288 | Q3_K/Q3_K/Q5_K |
| `ffn_gate_inp.weight` (layers 3–59) | 57 | 128 x 6144 | F32 |
| `exp_probs_b.bias` (layers 3–59) | 57 | 128 | F32 |
| `ffn_gate_exps` / `ffn_up_exps` | 114 | 128 x 3072 x 6144 | Q3_K |
| `ffn_down_exps` | 57 | 128 x 6144 x 3072 | Q4_K |
| `ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp` | 171 | 3072 x 6144 / 6144 x 3072 | Q3_K/Q3_K/Q4_K |

Type histogram: **F32 595, Q3_K 355, Q4_K 232, Q5_K 5, Q6_K 1**. Per-expert
bytes are 8,110,080 (gate) + 8,110,080 (up) + 10,616,832 (down) =
**26,836,992 bytes (25.59 MiB)**; each expert slice is contiguous and wholly
inside one shard. Layers 0–2 carry 15 tensors each (dense MLP + attention +
indexer); layers 3–59 carry 20 tensors each (128-expert MoE + shared expert +
attention + indexer); `3 + 3*15 + 57*20 = 1188`.

## Metadata validation (`MinimaxM3Config::from_gguf`)

Required: `general.architecture == "minimaxm31_sakura"`, `general.type ==
"model"`, and all 25 `minimax-m3.*` keys; unknown `minimax-m3.*` keys are
rejected (so future/deferred architecture options fail clearly). Real values:

- `block_count=60`, `embedding_length=6144`, `feed_forward_length=12288`,
  `context_length=1048576`
- `attention.head_count=64`, `head_count_kv=4`, `key_length=value_length=128`,
  `layer_norm_rms_epsilon≈1e-6`, `rope.freq_base=1e7`,
  `rope.dimension_count=64`
- `expert_count=128`, `expert_used_count=4`, `expert_gating_func=2` (sigmoid),
  `expert_feed_forward_length=3072`, `expert_shared_count=1`,
  `expert_weights_scale=2.0`, `expert_weights_norm=true`,
  `leading_dense_block_count=3`
- `attention.indexer.head_count=4`, `key_length=128`, `top_k=16`,
  `block_size=128`, `local_blocks=1`, `first_layer=0`

Semantic invariants enforced: `head_count % head_count_kv == 0`,
`indexer_heads == head_count_kv`, `key_length == value_length`, even
`0 < rope_dim <= min(key_length, indexer_head_dim)`, `expert_used_count <=
expert_count`, positive counts, `gating_func == 2`, `weights_norm == true`,
`shared_count == 1`, `local_blocks <= top_k`, `indexer_first_layer == 0`
(all 60 layers use MSA indexed attention). Geometry is parameterized so small
synthetic fixtures use the same code path. Tensor validation checks the exact
name set, dims, storage rules (norms, router weight/bias and indexer
projections must be F32; attention/MLP/expert matrices must use a supported
GGML type), column alignment to the quant block size, byte-length consistency,
even expert slicing (`byte_len % n_expert == 0`), and missing/extra tensors.

Tokenizer metadata: `tokenizer.ggml.model=gpt2`, `pre=minimax-m2`,
`normalizer.nfc=true`, `clean_spaces=false`, 200064 tokens, 199744 merges,
bos 200019 (`]~b]`), eos/unk 200020 (`[e~[`), pad 200000 (`]!p~[`), and a
non-empty chat template (11,629 bytes in the real file).

## Exact math

All arithmetic is f32 unless stated.

1. **RMSNorm**: `y = x * rsqrt(mean(x^2) + eps) * w`, `eps=1e-6`.
   Hidden-wise norms (`attn_norm`, `ffn_norm`, `output_norm`, width 6144) and
   per-head norms (`attn_q_norm`, `attn_k_norm`, `indexer.q_norm`,
   `indexer.k_norm`, one 128-wide vector broadcast to every head). GGUF norm
   weights already include the `+1` gain convention; Loki never adds `+1` again.
2. **Partial NeoX RoPE**: rotary dim 64 of head dim 128, `theta=1e7`, unscaled.
   For `j in 0..32`: `inv_freq[j] = theta^(-2j/64)`, `angle = pos*inv_freq[j]`;
   `(x[j], x[j+32]) -> (x[j]cos - x[j+32]sin, x[j+32]cos + x[j]sin)`; dims
   64..127 unchanged. Applied per head after Q/K RMSNorm and to 128-d indexer
   q/k vectors (first 64 dims rotated).
3. **MSA indexed attention (all 60 layers)**:
   - `q = hn @ Wq^T` (`6144 -> 8192`, 64 heads x 128), `k/v = hn @ Wk/v^T`
     (`6144 -> 512`, 4 KV heads x 128), `o = attn @ Wo^T` (`8192 -> 6144`);
     no biases. GQA: Q head `m` uses KV head `m / 16`; scale `1/sqrt(128)`.
   - Indexer input is the same `hn = attn_norm(x)`: `iq = hn @ Wq_idx^T`
     (4 heads x 128), `ik = hn @ Wk_idx^T` (128). RMSNorm each 128-d vector,
     apply partial RoPE 64, and store `ik` per token (one shared key per
     layer/token, f32, never compressed).
   - For query position `p` and indexer/KV head `h`: `s_h(t) = dot(iq[h],
     ik[t])` (unscaled, no softmax) for `t <= p`. Blocks are absolute chunks of
     `block_size=128`; `block_score_h(b) = max s_h(t)` over visible tokens.
   - Local priority: set existing blocks `p/128 - l` (`l in 0..1`) to `+inf`
     (the current block is always selected). Select `K=min(16, p/128+1)`
     blocks per `(p,h)` by descending score; ties break toward the higher block
     index. For `p < 2048` every existing block is selected (dense causal);
     beyond that each KV head attends to at most `16*128 = 2048` keys.
   - K/V rows are stored as f16; softmax and accumulation are f32. Non-finite
     scores are handled deterministically (NaN treated as zero weight; all
     non-finite rows produce zero output).
4. **SwiGLU-OAI MLP / shared expert** (no biases): `gate = x@Wg^T`,
   `up = x@Wu^T`, `g = min(gate, 7.0)`, `u = clamp(up, -7.0, 7.0)`,
   `act = (u + 1.0) * g * sigmoid(1.702 * g)`, `out = act@Wd^T`. Dense layers
   0–2 use intermediate 12288; the shared expert uses 3072 and is added
   unscaled.
5. **MoE (layers 3–59)**: `logits = h2 @ W_inp^T` (`[128]`, F32,
   `h2 = ffn_norm(x)`); `probs = sigmoid(logits)`; select top-4 by
   `probs + exp_probs_b.bias` (selection only; deterministic tie toward lower
   expert id); weights are the unbiased `probs[selected]`, normalized by their
   sum clamped to at least `2^-14` (`6.103515625e-5`), multiplied by
   `expert_weights_scale=2.0`. Each selected expert runs SwiGLU-OAI (3072) and
   weighted outputs are summed in ascending expert order; the shared expert
   output is added unscaled; then the residual is added. Router bias is never
   added to the gathered weights.
6. **Output**: `output_norm(x)` then untied `output.weight^T` (200064 logits,
   Q6_K). No logit softcap or scale.

Norm placement: `x += attn(rms_norm(x, attn_norm))` then
`x += mlp(rms_norm(x, ffn_norm))` for every layer.

## State, limits and rewind

Per layer and token: K f16 (4*128*2 = 1024 B) + V f16 (1024 B) + indexer key
f32 (128*4 = 512 B) = **2,560 B/token/layer**; 60 layers = **153,600 B/token**.
At the default context capacity 8192 this is **1,258,291,200 bytes (~1.17 GiB)
per slot**; 32768 positions need 5,033,164,800 bytes (~4.69 GiB) per slot.
State is preallocated per slot with checked arithmetic and fallible
allocation. Guards: a per-slot capacity limit of **32,768 tokens** and a
**64 GiB per-slot state cap** (so the advertised 1,048,576-token training
context is rejected clearly, as are zero capacities and overflow). `rewind(pos)`
only moves the position because state is purely position-indexed (no token
replay needed; forward passes overwrite positions before reading them);
`reset()` sets position 0. `prefill_batch` processes 32-token chunks and
restores the starting position on any error so partial state is never
observed.

## Routed-expert RAM tier

Routed experts are the largest read per token (6.12 GB over 57 layers x 4 experts).
They are kept in a RAM tier shared by all sequence slots (`host_experts.rs`, described
in [`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md)). `--moe-expert-cache-mib`
(Engine `moe_expert_cache_mib`) sets its budget. By default it is the available RAM
minus one sixth of the installed RAM (at least 8 GiB) and minus the dense weights that
stay in RAM. `0` disables the tier and evaluates the experts from the mapped files; a
positive budget that is too small for the model is an error.

Missing experts are read with parallel unbuffered reads while resident ones are
evaluated. The next layer's router is applied to the current hidden state to predict
that layer's experts and start loading them early. An expert result never depends on residency, so on the CPU backend runs
with and without the tier are **bit-identical** (covered by tiny F32 and synthetic
K-quant tests). `ExpertCacheStats` / `MinimaxM3Runner::expert_cache_stats()` expose the
counters.

## Tokenizer, chat template and tool parsing

- **Tokenizer (`loki-tokenizer`)**: GPT-2 byte-level BPE with the
  `minimax-m2` pre-tokenizer implemented as **two sequential regex split
  stages** (the original GPT-4o-style Unicode pattern followed by the
  ASCII-optimized equivalent), matching the reference runtime semantics.
  Segments between literal specials are NFC-normalized when
  `tokenizer.ggml.normalizer.nfc=true` (before pre-tokenization, after special
  token scanning). No BOS/EOS is added automatically (`add_bos_token` defaults
  false). Specials include `]~b]` (200019), `[e~[` (200020), `]!p~[` (200000),
  `]~!b[` (200034), `<think>`/`<tool_call>` user-defined tokens,
  `]<]minimax[>[` (200058), `<mm:think>` (200059) and `</mm:think>` (200060).
  Verified against an independent Python oracle (NFC, CJK, code, emoji,
  whitespace, contractions, XML tool markup, specials) on 14 sample strings.
- **Chat template (`chat.rs`)**: the embedded MiniMax template is rendered by
  minijinja with `preserve_order`, the shared Python-`json.dumps`-compatible
  `tojson` filter (supporting `ensure_ascii`, `indent`, `separators`,
  `sort_keys`, insertion-order keys, default `", "`/`": "` separators and no
  HTML escaping), an unknown-method callback for Python
  `str.split/strip/lstrip/rstrip/replace/startswith/endswith/lower/upper` and
  mapping `.items()`, and tool-call normalization (JSON-string `arguments`
  parsed into mappings/arrays; null-valued argument keys dropped recursively).
  The template is left untouched: its explicit `tojson(ensure_ascii=False)`
  calls work through the shared kwargs filter, and for MiniMax templates bare
  `| tojson` uses the reference default `ensure_ascii=False` (the filter is
  arch-aware: every other architecture keeps Python's bare default
  `ensure_ascii=True`; explicit kwargs win for both). `reasoning_effort`,
  `effort` and `model_identity` pass through `ChatOptions.extra`. Golden renders
  match the Python/Jinja2 reference byte-for-byte for
  system/developer/tools/tool-call/tool-result/inline-think/effort/
  model-identity cases.
- **ThinkParser**: recognizes both `<think>`/`</think>` (including the Qwen
  newline-style markers) and exact `<mm:think>`/`</mm:think>`, and buffers
  partial tags across streaming deltas. Stray `</mm:think>` closing markers
  outside a reasoning span are dropped **only** for MiniMax models
  (`ThinkParser::with_minimax`, selected from `ModelInfo.architecture` in the
  engine generation sink); for all other architectures stray `</think>` or
  `</mm:think>` text in content (for example documentation/code answers) is
  emitted literally.
- **XML tool calls (`loki-serve`)**: for `minimaxm31_sakura`, OpenAI/Anthropic
  handlers dispatch to a MiniMax parser for
  `]<]minimax[>[<tool_call> ... <invoke name="fn"><key>value</key></invoke>
  ... </tool_call>` blocks with namespace tokens between tags. It parses
  recursive XML into arguments (nested objects, arrays via repeated `<item>`,
  leaf strings preserved verbatim), supports multiple invokes per block and
  multiple blocks, strips namespace tokens from content, and passes malformed
  blocks through literally. XML nesting is capped at 64 levels; deeper input
  is rejected as malformed (literal passthrough) without recursive stack
  growth. Both non-streaming and incremental streaming parsers exist and agree
  across arbitrary chunk boundaries (including partial `<tool_call>` tags
  preceded by a namespace token and trailing stray namespace tokens); the JSON
  `<tool_call>` parser is unchanged for all other architectures.

## Engine / CLI / serve integration

- `Engine::load` dispatches `minimaxm31_sakura` to `cpu (minimaxm3)`; `ModelInfo`
  reports `kv_type="f16"`, `n_ff=12288`, `n_ff_expert=3072`, `is_moe=true`,
  `kv_cache_bytes = 153600 * capacity`, and an optional `minimaxm3` summary
  (`dense_layers`, `sparse_layers`, `hidden`, `vocab`, `experts`,
  `experts_per_token`, `shared_expert`, indexer geometry, `rope_dim`,
  `context_length`, `kv_state_bytes_per_token`, `expert_cache_mib`,
  `sharded`). Serve `/props` includes `minimaxm3` when present; `/props`,
  `info`, `run`, `chat`, `bench`, `serve`, `tokenize`, `inspect` and `convert`
  all work through the standard paths; `loki inspect` adds `minimaxm31_sakura`
  to its supported GGUF architectures and reports `container: "gguf-sharded"`
  with 5 shard entries for the real model (the `mmproj` clip GGUF and DSpark
  safetensors remain `loadable: false` with hints).
- Rejected options (clear `minimaxm31_sakura:` errors): partial GPU layer offload,
  speculative/DSpark drafting, persistent prompt-cache
  snapshots (`--prompt-cache-dir`), paged KV options, int8 KV, GPU MoE
  format/fast-path overrides, non-f16 GPU weights, and
  oversized expert-cache budgets. In-memory prompt cache/rewind works; slot
  snapshot save/restore reports `minimaxm3 slot snapshots are not implemented
  on the CPU backend`.

## Performance and memory

Active decode weight reads are ~13.32 GB/token: routed experts
57*4*26.837 MB = 6.119 GB + shared experts 1.530 GB + attention 3.186 GB +
indexer 0.944 GB + router 0.179 GB + dense MLP 0.352 GB + output head 1.008 GB
(embedding reads one row). Mandatory resident weights besides routed experts
are ~7.73 GB. The full checkpoint is 203.5 GB, larger than the 96 GB test host,
so cold routed-expert misses are disk-bound; prefill with 32-token chunks
touches a large fraction of the 128 experts per layer. Projections,
expert rows, indexer scoring and attention all use the SIMD kernels and the shared
decode pool.

**Current (2026-12-23), default settings, greedy, 48 tokens after a 204-token chat
prompt:** GPU hybrid 8.3 tok/s prompt and 5.0 tok/s decode, `--device cpu` 6.0–6.1
tok/s prompt and 3.6 tok/s decode, identical text. See
[`DECODE_PERFORMANCE.md`](DECODE_PERFORMANCE.md) for the comparison with
older versions and for the bandwidth bound of about 8 tok/s.

### Earlier CPU runs (before the RAM tier and the SIMD attention)

Model: `Sakura-MiniMax-M3.1-Flash-Q3_K_M-00001..00005-of-00005.gguf` on the
development Windows 11 host (Ryzen 9 7950X, 96 GiB DDR5, NVMe, shared
desktop), release build, `--device cpu --ctx-size 2048
--temperature 0 --moe-expert-cache-mib 0` (expert cache disabled so the runner
reads directly from the sharded mmap):

| Prompt | Tokens | Wall time | Prompt | Decode | Output |
|---|---:|---:|---:|---:|---|
| `The capital of France is` (first cold-ish run) | 5 prompt + 2 gen | 60.1 s | 48.9 s (~0.1 tok/s) | 5.6 s (~0.36 tok/s) | ` a ___` |
| `The capital of France is` (warm OS page cache after prior runs) | 5 prompt + 3 gen | 13.7 s | 7.7 s (~0.65 tok/s) | 2.4 s (~1.23 tok/s) | ` a ___ of` |
| `1, 2, 3, 4, 5,` (cold-ish run) | 14 prompt + 3 gen | 61.9 s | 48.2 s | 5.9 s | ` \n   ` (tokens 32, 10, 326) |

These numbers are honest single-slot observations on a shared host, not a
benchmark claim: the first prompt touches ~25 GB of routed experts across 57
layers (5 tokens x 4 experts), so cold reads dominate; once the OS page cache
holds those pages decode reaches ~1.2 tok/s. Enabling the RAM-aware default raw
expert cache (the available RAM minus a reserve; 1 GiB on 12 GB systems) copies missed slices into host RAM (`26.8 MiB` each); it is
correctness-verified bit-exact on synthetic and fixture models, not benchmarked
on the 203.5 GB model here.

**Greedy parity against the pinned patched reference runtime (same GGUF, CPU
`-ngl 0 -c 2048 -fa on --temp 0`):**

- Prompt `The capital of France is`: both produce the identical first three
  greedy tokens ` a ___ of` (runtime logprobs for the first token: `" a"`
  -1.417, `" the"` -1.793, `" France"` -2.870, `" not"` -2.870 — the same
  top-4 order as Loki).
- Prompt `1, 2, 3, 4, 5,`: tokenization (14 tokens) and the first greedy token
  (`" "`, id 32) match; runtime picks `" "` again as token 2 (top logprob
  -2.157 vs `"\n"` -2.533), while Loki picks `"\n"` (its logits rank `"\n"`
  above `" "`). This is a documented near-tie divergence: the reference
  runtime's CPU quantized matmuls quantize activations (e.g. Q8) while Loki
  dequantizes Q3_K/Q4_K/Q5_K/Q6_K weights and accumulates in f32, and the
  reference uses f16 K/V flash-attention kernels; over 60 layers these cause
  ~0.2–1 logit shifts, which occasionally flip near-tied greedy choices. Loki's
  math is validated independently against the PyTorch reference on the tiny
  fixture (7.02e-4 max abs). No real-model quality claims beyond this parity
  check are made; Q3_K_M without an importance matrix is a lossy requantization
  of the official hybrid checkpoint.

## Validation

- `cargo test -p loki-engine --lib minimaxm3` (17 tests): config/state bytes
  for synthetic and real geometry, capacity guards, f16 saturation,
  RMSNorm/partial RoPE/SwiGLU-OAI clamp edges, router bias/tie/unbiased weights/
  scale/clamp, indexer dense/sparse/local/tie-break selection, dense-equivalent
  GQA attention and head mapping,
  derived-dimension overflow rejection (GGUF metadata and manual config),
  fallible expert-slice allocation.
- `cargo test -p loki-engine --test minimaxm3` (11 tests): tiny fixture config
  and inventory, negative tensor validation (missing/extra/wrong shape/wrong
  type), golden logits for all 12 positions against PyTorch
  `MiniMaxM3VLForCausalLM` (max abs diff **7.019e-4**; reference uses f32 K/V
  while the runner stores f16 K/V; blueprint tolerance for F16-KV fixtures was
  ≤5e-3), chunked prefill/rewind/reset determinism, 70-token multi-chunk
  (32+32+6) and 35+35 split prefill bit-exact vs sequential, cross-chunk
  failure rollback after a successful first chunk (state position restored to
  pre-call position and retry logits bit-identical to a fresh runner),
  expert-cache bit-exact invariance, synthetic quantized fixture exercising
  Q3_K/Q4_K/Q5_K/Q6_K (F32 vs quantized max abs diff 2.64e-2 on reference max
  10.02) with cache invariance, GPU hybrid against CPU logits, and engine load/generation/chat/options/snapshot
  checks.
- `cargo test -p loki-engine --lib chat::tests`: MiniMax template goldens
  (A: simple, B: full tools/tool-call with JSON-string arguments + null keys,
  C: inline `<mm:think>` split/strip, D: effort/model_identity, orphan tool
  error), arch-aware `tojson` default tests (MiniMax bare `| tojson` literal
  UTF-8 vs Python default `ensure_ascii=True` for other templates; explicit
  kwargs override both), and ThinkParser `<mm:think>`/stray-closing streaming
  tests plus non-MiniMax literal preservation of stray `</think>` / `</mm:think>`.
- `cargo test -p loki-tokenizer`: NFC + two-stage `minimax-m2` pre-tokenizer +
  special token tests. Fixture provenance: `tests/fixtures/README.md` documents
  the committed deterministic generator `tests/fixtures/gen_minimaxm3_tiny.py`
  (byte-identical tiny GGUF and logits JSON regeneration with torch 2.13.0 and
  transformers 5.27.1, seed 1234) plus tokenizer/chat golden oracle versions.
  Env-gated real test (`LOKI_MINIMAX_M3_MODEL=<part1 or dir>`) verifies 1188
  tensors, 5 shards, type histogram, config summary, tokenizer goldens and chat
  golden; the heavy CPU generation test additionally requires
  `LOKI_MINIMAX_M3_RUN=1` and asserts the 3-token greedy parity prefix
  `[258, 92517, 300]` (`" a ___ of"`).
- `cargo test -p loki-serve`: MiniMax XML parser (nested args, arrays, multiple
  invokes/blocks, malformed passthrough, streaming parity at chunk sizes
  1/2/3/5/8/13/64/1024, namespace-token chunk-boundary parity for malformed
  blocks and trailing stray tokens, 64-level XML nesting cap rejecting
  10,000-deep input as malformed passthrough) and architecture dispatch.
- Full verification: `cargo fmt --all -- --check` clean;
  `cargo check --workspace --all-targets` and
  `cargo check -p loki-engine --features fixtures --all-targets` zero warnings;
  `cargo test --workspace` = **848 passed, 0 failed, 2 ignored** (846
  unit/integration + 2 `loki-io` doctests; RTX 4080 zero skip lines;
  `LOKI_GPU_ADAPTER=__no_such_adapter__ cargo test --workspace -- --nocapture`
  passes the same 848 tests with 108 skip lines). Env-gated real test
  (`LOKI_MINIMAX_M3_MODEL=<dir or part 1>`, `LOKI_MINIMAX_M3_RUN=1`) passes
  **10/10** including the short CPU run asserting greedy tokens
  `[258, 92517, 300]` (`" a ___ of"`, 142.9 s in the unoptimized debug test
  build). Release `loki-cli` and `loki-engine --features fixtures --examples`
  builds succeed; dense/paged RTX 4080 regression tests (recorded baseline
  hashes) pass unchanged.

Deviations from the original design notes:
- The golden tiny fixture uses f16 K/V state (as specified for the real
  backend), so its maximum absolute logit error vs the f32 PyTorch reference is
  7.02e-4 rather than 2e-4; this is well inside the 5e-3 F16-KV tolerance.
- Minijinja's built-in `tojson` HTML-escapes strings and sorts keys without
  `preserve_order`; the implementation enables `preserve_order` and uses the
  shared Python-`json.dumps`-compatible `tojson` filter for all templates with
  an arch-aware bare default: MiniMax templates default to
  `ensure_ascii=False` (literal UTF-8), while MiMo2 and every other template
  keep Python's `ensure_ascii=True`; explicit kwargs override both and the
  MiniMax template text is no longer rewritten.
- Per-slot context is capped at 32,768 tokens in addition to the 64 GiB state
  cap, so the 1M-token training context is rejected with a clear error.

## Deferred features

- **DSpark draft model** (`dspark/model-dspark-00001.safetensors`,
  `DSparkMiniMaxDraftModel`, 5 layers, sliding window 4096, target layers
  `[3,17,31,45,59]`, block size 7, rank 256, noise token 200058, confidence and
  Markov heads, F8_E4M3/U8 MXFP8 blocks and BF16): safetensors stays inspect-only
  not-loadable; the draft forward/noise schedule is not wired, and
  `--draft-model` is rejected for MiniMax.
- **Vision `mmproj`** (`clip.projector_type=minimax_m3`, ViT 32 blocks, hidden
  1280, heads 16, FF 5120, patch 14, spatial merge 2, projection dim 6144, 524
  tensors F16/F32, image/video token ids 200025/200026): text-only ignores it;
  inspect marks the projector GGUF not-loadable.
- **Attention and routed experts on the GPU, paged KV, int8 KV, snapshots, speculative verification** and
  quantized indexer caching are deferred (see rejected options above).
