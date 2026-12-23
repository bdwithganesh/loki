# Multimodal vision (`mmproj`)

Loki supports image input for the MiniMax-M3.1-Flash (`minimaxm31_sakura`) text
adapter through a sidecar multimodal-projection GGUF (`mmproj`). The vision
tower executes in pure Rust on the CPU, reading the memory-mapped `mmproj`
tensors directly through the shared GGML quantized dot kernels — no Python
runtime, no full weight materialization, and bounded allocations suitable for
a 12 GB host. The text model remains unchanged; projected image embeddings are
injected in place of the token embedding rows at the prompt's image-token
positions.

## Usage

```powershell
# Text + image (raw prompt or chat); placeholders are prepended when omitted
loki run model.gguf --mmproj mmproj.gguf --image photo.png --prompt "Describe this image" --max-tokens 64
loki run model.gguf --mmproj mmproj.gguf --image photo.jpg --messages '[{"role":"user","content":"\uFFFCWhat is shown?"}]'

# Environment variable equivalent for the projector path
$env:LOKI_MMPROJ = "mmproj.gguf"

# Server: image_url / input_image (OpenAI) or image blocks (Anthropic)
loki serve model.gguf --mmproj mmproj.gguf
```

* `--mmproj PATH` / `LOKI_MMPROJ`: sidecar `clip` GGUF projector loaded and
  validated at model load. Supplying it with an architecture other than
  `minimaxm31_sakura`, an unsupported `clip.projector_type`, or a projection
  width that does not match the text model hidden size fails with a clear
  error. Omitting it keeps the text-only path byte-identical.
* `--image PATH` (CLI, repeatable): PNG or JPEG file read and validated before
  generation. Each image needs one `U+FFFC` placeholder in the rendered prompt
  (the CLI prepends placeholders when the prompt has none).
* HTTP API: OpenAI chat content parts `image_url` / `input_image` / `image`
  with `image_url.url` (or string URL), and Anthropic content blocks
  `{"type":"image","source":{...}}` (base64 `media_type` + `data`, or `url`).
  Accepted sources are `data:image/png|jpeg;base64,...` URLs and local image
  file paths (`file://` accepted). Remote `http(s)` URLs are rejected (no
  outbound fetch), video/audio parts are rejected, and invalid sources return
  a 400 with a clear message.
* `ModelInfo.vision` / `/props` `vision` + `modalities.vision`: structured
  summary of the loaded tower (projector type, geometry, tensor count/bytes,
  path).
* `loki inspect mmproj.gguf`: recognizes `clip`/`mmproj` GGUFs, validates the
  tower inventory and reports the `vision` summary, support status and hint
  (`loadable: false` because an `mmproj` is not a standalone text model).

## Architecture

`loki-formats::vision` owns the reusable format/preprocessing contract:

* **mmproj parsing/validation**: `clip` architecture, `general.type=mmproj`,
  `clip.projector_type`, vision geometry (`image_size`, `patch_size`,
  `temporal_patch_size`, `embedding_length`, `feed_forward_length`,
  `block_count`, `attention.head_count`, `projection_dim`,
  `spatial_merge_size`, LayerNorm eps, RoPE theta, image mean/std, pixel
  bounds). Unknown `clip.vision.*` keys are rejected. For the supported
  projector the exact tensor inventory, shapes, quantized type support and
  mapped byte ranges are validated (bounded tensor count/bytes, checked
  arithmetic, no overflow).
* **Image decoding**: pure-Rust PNG (8-bit RGB/RGBA/grayscale/gray+alpha/palette,
  non-interlaced, zlib via `flate2`, exact decompressed-size bound) and JPEG
  (`zune-jpeg`, strict mode, RGB output). Data-URL base64 decoding is built in.
* **MiniMax-M3 preprocessing**: `smart_resize` (factor `patch_size *
  spatial_merge_size`, aspect-preserving pixel bounds), bicubic resize (Keys
  `a=-0.75`, antialiased when downscaling, half-pixel centers), rescale
  `1/255`, normalize by `image_mean`/`image_std`, and patchify in merge-block
  token order with layout `[C, T, patch, patch]` (the temporal slice
  duplicates a still image, matching the reference Conv3d kernel).

`loki-engine::vision` owns execution:

* **Tower forward (CPU)**: Conv3d patch embedding over the two split temporal
  weights (`v.patch_embd.weight` and `.1`), pre-LayerNorm, 32-style
  LayerNorm Transformer blocks with biased Q/K/V/out projections, 3-axis
  partial axial RoPE (T/H/W bands over `2*((head_dim/3)/2)` dimensions),
  non-causal image attention with softmax scale `1/sqrt(head_dim)`, exact
  GELU MLP, then the two-stage projector (`mm.1` → GELU → `mm.2`, spatial merge
  of `merge_size^2` consecutive patch rows, `mm.merger.fc1` → GELU →
  `mm.merger.fc2`). Projection returns `[merged_tokens, text_hidden]`.
* **Memory model**: `mmproj` weights stay in the read-only mmap and are
  consumed row-wise by `loki-gguf` dot kernels (F32/F16/BF16/K-quants as
  supported by the format); only norm/bias vectors are preloaded (a few MB).
  Attention streams one query row at a time per head (`O(n)` score scratch
  instead of an `n × n` matrix); per-layer activations are freed each layer.
* **Injection**: each image is expanded to
  `]<]start of image[>[` + `]<]image[>[` × merged_tokens +
  `]<]end of image[>[` special tokens. The engine maps prompt image-token
  positions to projected rows and passes them to
  `MinimaxM3Runner::prefill_batch_with_embeddings`, which replaces the token
  embedding row at those absolute positions during prompt prefill. Image-
  conditioned KV state is never reused by token-id prompt-cache matching (the
  slot cache entry is cleared on release).

## Coverage table

| Model / tower | Projector type (`clip.projector_type`) | Status |
|---|---|---|
| MiniMax-M3.1-Flash vision tower (`minimax_m3`: 32 blocks, hidden 1280, heads 16×80, patch 14×2, merge 2, text 6144) | `minimax_m3` | **Supported end-to-end**: mmproj validation, PNG/JPEG preprocessing, CPU tower + projector, text embedding injection, CLI `--mmproj`/`--image`, OpenAI/Anthropic image content, synthetic tiny tower + text end-to-end parity, env-gated real `mmproj` projection parity |
| Qwen4 / Qwen3-VL vision tower | `qwen3vl_merger` | **Deferred**: `mmproj` metadata and tensor inventory are inspectable (`loki inspect` reports the summary and unsupported hint); tower execution and embedding injection are rejected with a clear error |
| GLM-5 vision tower | `glm5v` | **Deferred**: inspect metadata only; execution rejected |
| Muse-Glimmer / other vision towers (e.g. `muse_glimmer`, `gemma3`, custom) | any other | **Deferred**: parse/validation rejects unknown or unsupported projectors with a clear error; inspect reports `loadable: false` |
| Vision inside legacy v3 / HP `.ninfer` containers (Qwen4, DeepSeek-V4.1) | n/a | Deferred: existing container adapters continue to ignore vision bindings with warnings; `--mmproj` sidecar loading is the supported path |
| Video / audio / multi-frame temporal grids | n/a | Deferred: image inputs only (`t=1`); video/audio content parts rejected |

## Limits (12 GB-safe defaults)

| Limit | Value | Enforcement |
|---|---|---|
| Encoded image file bytes | 32 MiB | decoder / data URL / local file load |
| Source image pixels | 16,777,216 (16 MP) | checked before allocation in PNG/JPEG decode |
| Vision-resized pixels | min(200,704, `clip.vision.image_max_pixels`) | preprocessor cap (at patch 14: ≤1024 patches / ≤256 merged tokens) |
| Vision patches per forward | 4,096 | tower input validation |
| Activation elements (`patches × hidden`) | 16,777,216 (64 MiB f32 per buffer) | tower input validation |
| `mmproj` tensors / tensor bytes | 4,096 / 8 GiB | validation |
| Images per HTTP request | 8 | request parsing |
| Combined encoded image bytes per HTTP request | 64 MiB | request parsing |
| Image placeholder | one `U+FFFC` per image | engine prompt expansion |

An `mmproj` file is opened with a read-only mmap; mapping does not commit
physical RAM, and the tower never copies full matrices. Peak working memory is
dominated by the mapped file's page cache plus `O(patches × hidden)` f32
activations and the single-image score scratch (tens of MB for capped images;
the preprocessor default cap keeps images at ≤1024 patches). Larger images are
rejected or resized within the cap rather than allocating unbounded buffers;
set `clip.vision.image_max_pixels` lower in a synthetic/fixture projector for
even tighter bounds.

## Preprocessing notes and known approximations

* `smart_resize` matches the reference formula (round to factor, aspect ratio
  ≤ 200, min/max pixel bounds preserving aspect).
* Rescaling, normalization and patchify ordering are exact for the supported
  layout; the resize kernel is a pure-Rust bicubic approximation of the
  reference image processor's antialiased bicubic (identity-size inputs are
  exact; general resampling can differ by small per-pixel rounding amounts).
* PNG is limited to 8-bit non-interlaced images (the common case); 16-bit,
  1/2/4-bit and Adam7 interlaced PNGs return a clear unsupported error. JPEG
  uses a strict baseline/progressive-capable decoder from `zune-jpeg`.

## Tests and measurements

* `crates/loki-formats` unit tests: PNG decode + data URL round-trip, oversize
  / malformed rejection, `smart_resize` formula checks, normalization and
  patchify ordering (merge-block token order, temporal duplication), resize
  identity/shape checks.
* `crates/loki-engine/tests/vision.rs`:
  * **Synthetic tiny tower parity**: a deterministic 2-layer MiniMax-M3 tower
    (`hidden=24, heads=2×12, inter=32, patch=4×2, merge=2, text=12`) built as
    an F32 GGUF is compared against the Hugging Face `transformers` reference
    (`scripts/vision_parity.py synthetic`); max relative error stays within
    `1e-4`. An F16-weight variant stays within `5e-3`.
  * **Validation negatives**: unsupported projector (`qwen3vl_merger`),
    missing tensor, wrong shape, unsupported bias type; each returns a
    specific `VisionError`.
  * **Synthetic end-to-end**: a tiny MiniMax-M3.1 text fixture with added
    vision special tokens plus a tiny `mmproj` GGUF and an 8×8 PNG is rendered
    through the MiniMax chat template with a `U+FFFC` placeholder, then
    generated end-to-end; generated tokens match a manual runner prefill with
    the same tower embeddings injected at the image-token position. A text
    request after the vision request verifies image-conditioned KV state is
    not reused.
  * **Clear errors**: images without `--mmproj`, missing/mismatched
    placeholders, malformed image bytes, and a projector whose projection
    width does not match the text hidden size.
  * **Inspect**: `loki_formats::inspect` on a tiny `mmproj` reports the
    `vision` summary and `--mmproj` hint.
  * **Env-gated real parity**: with `LOKI_VISION_MMPROJ` and
    `LOKI_VISION_PARITY_JSON` set (the latter produced by
    `scripts/vision_parity.py real --mmproj PATH --out JSON --grid 1 2 2`),
    the real 32-layer MiniMax `mmproj` tower projection is compared to the
    float32 `transformers` reference. Measured run on the local F16 `mmproj`
    (4 patches, 1 merged token, 6144 text width, release build): max abs
    difference `2.1e-3` against max reference magnitude `2.9e2`
    (relative `~7e-6`), cosine `1.000000`, tower evaluation well under a
    second; the test is skipped silently when the env vars are unset and no
    local paths are hardcoded.
* `crates/loki-serve` multimodal tests: data URL/local file loading, remote
  URL/oversize/invalid rejection, OpenAI `image_url`/`input_image` ordering,
  Anthropic base64/url image blocks, and OpenAI chat message placeholder +
  image extraction.

## Environment variables used by tests

| Variable | Purpose |
|---|---|
| `LOKI_VISION_MMPROJ` | Path to a real MiniMax-M3 `mmproj` GGUF (optional; skips the real parity test when unset) |
| `LOKI_VISION_PARITY_JSON` | Path to the reference JSON written by `scripts/vision_parity.py real` |

## Remaining work / TODOs

* Implement the Qwen4 `qwen3vl_merger` tower (learned interpolated position
  table, 2D axial RoPE, fused QKV, GELU merger) and GLM `glm5v` tower; both
  remain inspect-only and are rejected clearly for image input.
* GPU/hybrid execution for the vision tower (CPU-first is implemented; the
  tower is small relative to text decode but can be moved to wgpu later).
* Batched multi-image attention / tiled attention and SIMD specialization for
  the vision MLP/attention if larger images are needed beyond the bounded
  defaults.
* Optional exact torchvision resampler parity for arbitrary downscaled sizes.
* Vision in `loki-serve` `/v1/completions` / llama-compatible `/completion`
  endpoints and `count_tokens` with images (currently `/v1/chat/completions`
  and `/v1/messages` accept images; count_tokens stays text-only).
