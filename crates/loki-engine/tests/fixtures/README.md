# Compatibility fixtures

Tiny synthetic fixtures for the cross-architecture compatibility gate live in
`crates/loki-engine/src/fixtures.rs` behind the `fixtures` feature (`loki_engine::fixtures`):

- Dense (`llama`, `mistral`, `qwen2`, `qwen3`) and MoE (`qwen3moe`, `mixtral`) GGUFs built in
  memory at test time.
- Muse-Glimmer tiny F32 GGUF built from the same deterministic synthetic spec as
  `muse_glimmer_tiny_goldens.json`.
- Header-only GGUF bytes for every architecture that `loki inspect` knows (valid tiny tokenizer
  plus one F32 tensor), also those of loki-big-moe, for inspection and option validation tests.

`qwen4exp` has a fixed real geometry. The matrix covers it with header-only inspection,
option-rejection and clear-error tests; execution with a real checkpoint is env-gated. See
`docs/COMPATIBILITY.md` for the complete capability registry.

# Chat templates of shared code

`chat.rs` renders the templates of all models that Loki or loki-big-moe run, so these stay here:

- `mimo2_chat_template.jinja` and `../data/minimaxm3_chat_template.jinja` — copies of the chat
  templates embedded in the checkpoints.
- `../data/minimaxm3_chat_goldens.json` — four rendered golden conversations, produced with Jinja2
  3.1.6 and the transformers 5.27.1 `tojson` override (`json.dumps(..., ensure_ascii=False)`).
- `../data/vision_tiny_*.json` — reference values of tiny vision towers, written by
  `scripts/vision_reference.py` and `scripts/vision_parity.py`.

# Muse-Glimmer (`muse-glimmer`) test fixtures

- `muse_glimmer_tiny_goldens.json` - deterministic tiny-model reference logits
  and greedy tokens from an offline PyTorch/transformers
  `MuseGlimmerTextModel` oracle (transformers 5.27.1, torch 2.13) plus an untied
  output head, converted with the GGUF conventions (Q/K row un-permute, `+1`
  centered norm gains, synthesized Q/K norm weights) and the same FNV-1a
  name-seeded LCG weights built by `crates/loki-engine/tests/muse_glimmer.rs`.
  `main`: vocab 64, hidden 32, FFN 48, 8 layers (sliding window 4, RoPE theta
  500,000, full-attention NoPE layers 3 and 7, 4 query / 2 KV heads x 8) with
  a short prompt and an 80-token long prompt crossing the sliding-ring wrap;
  `edge`: 6 layers, FFN 40, window 3, full layers 1 and 5. Observed max abs
  logit difference (test tolerance 1e-4); greedy sequences and
  prefill/rewind parity are checked.
- GPU/hybrid synthetic tests (`crates/loki-engine/tests/muse_glimmer.rs`,
  feature-gated with clean skip lines when no adapter is present) reuse the
  same deterministic weights and also build an in-memory quantized tiny model
  (hidden 256, FFN 512, 2 query / 1 KV head x 128, 4 layers, 64 vocab; layer
  matrices cycling IQ4_XS/Q5_K/Q6_K/F32 plus a mixed-type layer and
  embedding/head matrix over all four types), odd-row F32 (vocab 65, FFN 49)
  and multi-block quantized odd-row embed/head (hidden 512, vocab 65, IQ4_XS/
  Q5_K/Q6_K embeddings, Q6_K head). These need no golden JSON file: they
  compare GPU/hybrid logits against the CPU runner with `< 1e-4` assertions
  (measured ~5.9e-7 F32, ~2.2e-6 quantized, ~1.7e-7 F32 odd-row, ~0.9-1.0e-6
  multi-block quantized odd-row; identical argmax), check hybrid splits/KV ring
  wrap/rewind/multi-slot/budget validation, planner matrix/head buffer limits
  (2048-vocab head-too-large falls back to 3/4 layers), `GpuLayers::All` with a
  3 MiB budget planning a 1-layer hybrid with `ModelInfo.offload = None`, and
  the env-gated real-checkpoint GPU/CPU test compares against the recorded CPU
  greedy tokens. See `docs/MUSE_GLIMMER_GPU.md`.
- `muse_glimmer_chat_goldens.json` - 34 cases (messages, options, expected
  rendered text or template error) rendered offline with Jinja2 3.1.6 from the
  checkpoint's 290-line chat template (generation tags stripped, fixed dates
  supplied, `tojson` as literal-UTF-8 Python JSON). Covers system preamble and
  instruction rewrite, reasoning efforts, the Loki no-thinking extension (the
  oracle pre-applies the same effort mapping), assistant history, ATEM tool
  calls, tool results by name/id, tool/namespace definitions and deferral
  modes, `response_format`, timestamps/escaping and template errors.
- `crates/loki-tokenizer/tests/fixtures/llama4_tiny.json` - tiny tokenizer
  fixture generated with Python `tokenizers` for the `llama4` (GPT-4o/o200k)
  byte-level BPE pre-tokenizer: token strings/types, merges, special ids and
  expected ids for ASCII, contractions, digit runs, punctuation, newlines,
  slashes, accented/Latin, CJK, Cyrillic/Greek/Arabic, combining marks, emoji
  and special tokens (`llama4_pre.rs`).
