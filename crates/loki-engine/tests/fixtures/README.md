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
- `mimo2_tokenizer_sparse.json` — sparse subset of the checkpoint vocabulary
  (token strings for the 227 token ids and 177 merges in original rank order that
  are sufficient to reproduce the four golden prompts with the `qwen2`
  pre-tokenizer). Token ids, strings and merge order match the full vocabulary.
