# Image input (`mmproj`)

Loki reads images with Qwen4, GLM-5.3-Flash, MiniMax-M3.1-Flash, MiMo-V2.6-Flash,
Muse-Glimmer and DeepSeek-V4.1-Flash. The vision tower comes from a separate multimodal projector
file (`mmproj` GGUF), or for DeepSeek from the container of the model, and runs in Rust on the CPU; the text model runs where it always does (GPU, hybrid or
CPU). The projected image rows replace the token embeddings at the image
positions of the prompt.

| Text model | Projector type | Tower | Image input |
|---|---|---|---|
| Qwen4 (`qwen4exp`) | `qwen3vl_merger` | learned position table + 2D rotary, LayerNorm, GELU, merger | CPU and GPU |
| GLM-5.3-Flash (`glm5-next`) | `glm5v` | 2D rotary, RMSNorm, Q/K norm, clamped SwiGLU, convolution merger | CPU, GPU and hybrid |
| MiniMax-M3.1-Flash (`minimaxm31_sakura`) | `minimax_m3` | 3-axis rotary, LayerNorm, GELU, two-stage projector | CPU and hybrid |
| MiMo-V2.6-Flash (`mimo2`) | `mimovl` | 2D rotary, RMSNorm, 4 query heads per key head, bands of patches by row or column with attention sinks, merger | CPU, GPU and hybrid |
| Muse-Glimmer (`muse-glimmer`) | `muse-glimmer`, `muse-glimmer-1.5` | learned position table + 2D rotary, LayerNorm, GELU, 32×32 windows, three-layer projector | CPU, GPU and hybrid |
| DeepSeek-V4.1-Flash (`deepseek_v41`) | `deepseek_v41`, inside the `.ninfer` file | 2D rotary, RMSNorm, SwiGLU, 3×3 merger with learned rows around the image | CPU and GPU |
| Video and audio | – | rejected with an error | no |

## Usage

```powershell
loki run model.gguf --mmproj mmproj.gguf --image photo.png --system "Be brief." --prompt "Describe this image"
loki run model.gguf --mmproj mmproj.gguf --image photo.jpg --messages '[{"role":"user","content":"\uFFFCWhat is shown?"}]'
loki serve model.gguf --mmproj mmproj.gguf
loki run DeepSeek-V4.1-Flash-1214.ninfer --image photo.png --prompt "Describe this image"
```

* `--mmproj PATH` / `LOKI_MMPROJ`: the projector is validated when the model
  loads. A projector of another model, an unknown projector type or a width that
  differs from the text model is an error. Without the option nothing changes for
  text. The audio tower that MiMo files also contain is ignored. DeepSeek needs no
  option: its tower is loaded with the model.
* `--image PATH` (`loki run`, repeatable): PNG or JPEG. Every image needs one
  `U+FFFC` in the prompt; they are added in front when the prompt has none.
* `--image-max-pixels N` / `LOKI_IMAGE_MAX_PIXELS`: larger images are scaled down
  to at most `N` pixels. More pixels keep small text legible and cost more prompt
  tokens and tower time; see [Image size](#image-size).
* HTTP: OpenAI content parts `image_url`, `input_image` and `image`, and Anthropic
  `image` blocks (`base64` or `url`). The source is a `data:image/png|jpeg;base64,`
  URL or a path on the machine of the server. `http(s)` URLs are rejected: the
  server never fetches anything. An invalid source is a 400 error.
  `/v1/completions`, `/completion` and `count_tokens` are text-only.
* `/props` reports `modalities.vision` and a `vision` summary of the tower.
* `loki inspect mmproj.gguf` validates the file and says whether it is supported.

## Image size

An image costs one prompt token per 28×28 pixels (32×32 for Qwen4 and MiMo, 42×42 for
DeepSeek), after it is scaled to the limit of its model:

| Projector | Default limit | Tokens at the limit |
|---|---|---|
| `qwen3vl_merger` | 1,003,520 pixels | 980 |
| `glm5v`, `minimax_m3`, `muse-glimmer` | 200,704 pixels | 256 |
| `mimovl` | 200,704 pixels | 196 |
| `deepseek_v41` | 602,112 pixels | 341 |

Qwen4 reads prompts fast, so it gets enough pixels for a screenshot. The other
models take much longer per prompt token, most of them because they stream their
experts from RAM; use `--image-max-pixels` when an image has small text. `clip.vision.image_max_pixels`
of the file and 9,216 patches per image are upper bounds for every value.

DeepSeek adds a token after every row of the image, one before it and one after it;
its limit counts them. It enlarges smaller images to 295,936 pixels, so an image costs
at least about 184 tokens unless the limit is lower, and never more than 1,024.

| Limit | Value |
|---|---|
| Encoded image | 32 MiB |
| Source image | 16,777,216 pixels |
| Patches per image | 9,216 |
| Activation values (patches × hidden) | 16,777,216 |
| `mmproj` | 4,096 tensors, 8 GiB |
| Images per request | 8, together 64 MiB encoded |

PNG must be 8-bit and non-interlaced (RGB, RGBA, gray, gray + alpha or palette).

## How it works

`loki-formats::vision` validates the `mmproj` (metadata, the exact tensor list,
shapes, types and byte ranges), decodes images and prepares them:

* Qwen4, MiniMax and MiMo resize to a multiple of the merged patch size and keep the
  aspect ratio. GLM keeps the size of an image that fits, puts it at the top left
  of a canvas aligned to 28 pixels, and fills the rest with black. Muse stretches
  an image to the grid of 28-pixel tokens that is closest to its shape. DeepSeek
  rounds the sides up to patches of 14 pixels, centres the image and fills the rest
  with gray.
* The resize is bicubic (a = -0.5; Lanczos for Muse), widened when downscaling,
  with the fixed-point arithmetic of Pillow, which the original image processors use.
* Pixels are normalized with the mean and deviation of the file and cut into
  patches in merge-block order (row by row for DeepSeek, which merges them after the
  blocks). A still image fills both temporal slices.

`loki-engine::vision` runs one generic tower. Weights stay in the memory map; each
block of rows is decoded, multiplied with an AVX-512, AVX2 or plain kernel
(`matmul.rs`) and dropped, so memory grows with the image and not with the file.
Activation buffers are reused between layers. Towers that restrict attention
(MiMo, Muse) describe it as an order of the patches and a range of places per
patch, so only scores that can be reached are computed.

`loki-engine::prompt_images` keeps the image rows of a prompt with their
positions. Qwen4 numbers image tokens by time, row and column, and text after an
image continues from the largest position; the other models count them like text.
DeepSeek routes image tokens with a bias of their own and leaves them out of its Engram
n-grams; see [`DEEPSEEK_V41_CPU.md`](DEEPSEEK_V41_CPU.md#image-input).
Cached prompt state that depends on an image is never reused for another request.

## Accuracy

* `scripts/vision_reference.py` computes tiny Qwen4, GLM, MiMo, Muse and DeepSeek towers in
  float64, independently of the engine; Loki matches them within 2e-5 of the
  largest value. The tiny
  MiniMax tower matches the original PyTorch code within 1e-4
  (`scripts/vision_parity.py`).
* On the real files the output of a second implementation was compared for the same
  picture. Cosine similarity per image token (mean): Qwen4 0.99994, GLM 0.999997,
  MiniMax 0.999999. The rest of the Qwen4 difference is the merger's GELU, which is
  exact here as in the original model and approximated there.
* On some images that implementation differs more (GLM 0.993, Muse 0.997) because it
  rounds the pixels to 16-bit floats, and with 8-bit weights also the activations
  (MiMo 0.997). Float64 calculations of the real GLM, MiMo and Muse towers settle it:
  Loki matches them with 1.000000, and the other output matches them only after the
  same rounding is added.
* The real DeepSeek tower matches a float64 calculation of the published formulas with
  1.000000 (worst token 0.999999) on three pictures, and its image sizes match the
  published image processor on 20,000 random sizes and limits.

## Speed

Ryzen 9 7950X, 32 threads, release build, tower only:

| Projector | Image tokens | Time |
|---|---|---|
| `qwen3vl_merger` | 98 | 0.77 s |
| `qwen3vl_merger` | 504 | 2.9 s |
| `qwen3vl_merger` | 880 | 5.8 s |
| `glm5v` | 128 | 1.1 s |
| `minimax_m3` | 128 | 1.4 s |
| `mimovl` | 98 | 1.1 s |
| `mimovl` | 504 | 4.1 s |
| `muse-glimmer` | 128 | 2.6 s |
| `muse-glimmer` | 640 | 11.7 s |
| `deepseek_v41` | 202 | 2.8 s |
| `deepseek_v41` | 314 | 5.3 s |

A 1280×720 invoice with 16-pixel text sent to Qwen4 through the server took
11.7 s including 185 answer tokens; every item, number, the address, the date and
the button label were read correctly. MiMo, Muse and DeepSeek also read all of it at
their default limits; DeepSeek took 64 s including 285 answer tokens.

## Tests

`cargo test -p loki-formats vision` and `cargo test -p loki-engine --test vision`
cover decoding, resizing, patch order, validation errors, the tiny towers, prompt
injection (CPU, GPU and hybrid) and that no image state leaks into a later text
request. Tests on real
files run only with these variables:

| Variable | Purpose |
|---|---|
| `LOKI_VISION_MMPROJ` | a real `mmproj` GGUF, or the DeepSeek container |
| `LOKI_VISION_PARITY_JSON` | reference of `scripts/vision_parity.py real` (MiniMax) |
| `LOKI_VISION_IMAGE` | an image for the tower |
| `LOKI_VISION_EMBEDDINGS` | reference rows of that image: tokens and width as `i32`, then `f32` values |
| `LOKI_IMAGE_MAX_PIXELS` | pixel limit of that image |

## Not done

* The tower on the GPU.
* Video, audio, and images in the completion endpoints and `count_tokens`.
