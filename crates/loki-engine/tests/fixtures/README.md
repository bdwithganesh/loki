# `mimo2` test fixtures

These fixtures are reference data for the CPU `mimo2` backend tests; they contain
no production code.

- `mimo2_tiny_golden.json` — tiny synthetic two-block fp32 reference checkpoint
  (fixed seed 20261221): block 0 full attention + dense FFN, block 1 sliding
  attention (with attention sinks) + routed MoE (4 experts, top-2, non-zero
  selection bias), hidden 16, vocab 48, 2 heads, key/query head dim 16, value
  head dim 8, 8 rotary dims (theta 1e7 full / 1e4 sliding), value scale 0.707,
  sliding window 5 (= 4 previous positions + query), 8 input tokens that cross
  the 5-row sliding ring boundary. Contains all tensor values and the per-position
  output logits produced by an independent fp32 reference implementation.
- `mimo2_chat_template.jinja` — copy of the chat template embedded in the
  checkpoint metadata.
- `mimo2_chat_goldens.json` — rendered prompt texts and token ids for four chat
  scenarios (France default, France thinking-off, tool definitions, assistant
  history with reasoning and tool call) produced with the embedded template and
  the checkpoint tokenizer.
- `mimo2_tokenizer_sparse.json` - sparse subset of the checkpoint vocabulary
  (token strings for the 227 token ids and 177 merges in original rank order that
  are sufficient to reproduce the four golden prompts with the `qwen2`
  pre-tokenizer). Token ids, strings and merge order match the full vocabulary.

# GLM-5.3-Flash (`glm5_next`) fixtures

Reference data for the CPU `glm5-next` backend tests; no production code or real
checkpoint weights are stored here.

- `glm5_next_chat_template.jinja` - copy of the 10,648-byte chat template embedded
  in the checkpoint metadata.
- `glm5_next/tiny_oracle.json` - 4-layer synthetic reference model (`gen_tiny_oracle.py`,
  transformers `Glm5NextTextModel` in f32) with per-position logits, greedy ids and
  logits for 10 input tokens.
- `glm5_next/ops_goldens.json` - operator golden vectors (`gen_ops_goldens.py`) for
  mHC plan/collapse/combine, KDA decay/step/norm, MLA absorption, indexer
  norm/compress/scores/selection, MoE routing, clamped SwiGLU and the dense/sparse/tail
  indexer boundaries.
- `glm5_next/chat_goldens.json` - 15 rendered prompt texts (`gen_chat_goldens.py`,
  Python Jinja loopcontrols + Python `json.dumps` `tojson`) including reasoning
  effort, `clear_thinking`, tools/tool-call sorting and tool-call-id edge cases.
- `glm5_next/real_weight_parity.json` - pinned outputs from independent
  PyTorch/transformers 5.27.1 reference math on real dequantized GLM-5.3-Flash
  UD-Q3_K_XL layer weights: mHC layer 0 attention and layer 3 FFN, KDA layer 0,
  NoPE MLA layer 3, sparse indexer (real layer 3 weights with `top_k = 8` over three
  complete groups), MoE layer 3 (router + 8 real routed experts + shared expert),
  dense layer 0 MLP, final RMSNorm and the 154,880-vocab output head. Consumed by the
  env-gated `LOKI_GLM5_MODEL` test `glm5_real_weight_parity` in
  `src/glm5_next/runner.rs`; it includes measured max-abs/rel-L2 deviations and uses
  tolerance `5e-5 * max(1, |expected|)`.
