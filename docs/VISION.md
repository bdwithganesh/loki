# Image input (`mmproj`)

Loki reads images with Qwen4 and Muse-Glimmer. The vision tower comes from a separate multimodal
projector file (`mmproj` GGUF). It runs on the GPU if the text model uses one, and otherwise on the
CPU. The projected image rows replace the token embeddings at the image positions of the prompt.

| Text model | Projector type | Tower | Image input |
|---|---|---|---|
| Qwen4 (`qwen4exp`) | `qwen3vl_merger` | learned position table + 2D rotary, LayerNorm, GELU, merger | CPU and GPU |
| Muse-Glimmer (`muse-glimmer`) | `muse-glimmer`, `muse-glimmer-1.5` | learned position table + 2D rotary, LayerNorm, GELU, 32×32 windows, three-layer projector | CPU, GPU and hybrid |
| Video and audio | – | rejected with an error | no |

## Usage

```powershell
loki run model.gguf --image photo.png --system "Be brief." --prompt "Describe this image"
loki run model.gguf --mmproj other/mmproj.gguf --image photo.jpg --messages '[{"role":"user","content":"\uFFFCWhat is shown?"}]'
loki serve model.gguf
```

* A projector (`*mmproj*.gguf`) in the folder of the model is found by itself, if the
  folder holds files of one model only. `loki run` loads it when there is an image.
* `--mmproj PATH` / `LOKI_MMPROJ`: another projector, or `none` to load the model
  without one, which leaves about 1 GB more of the graphics memory to the text. The
  projector is validated when the model loads. A projector of another model, an unknown
  projector type or a width that differs from the text model is an error.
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

An image costs one prompt token per 28×28 pixels (32×32 for Qwen4), after it is scaled to the limit of its model:

| Projector | Default limit | Tokens at the limit |
|---|---|---|
| `qwen3vl_merger` | 1,003,520 pixels | 980 |
| `muse-glimmer` | 200,704 pixels | 256 |

Qwen4 reads prompts fast, so it gets enough pixels for a screenshot. Muse-Glimmer
takes longer per prompt token; use `--image-max-pixels` when an image has small text. `clip.vision.image_max_pixels`
of the file and 9,216 patches per image are upper bounds for every value.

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

* Qwen4 resizes to a multiple of the merged patch size and keeps the aspect ratio. Muse
  stretches an image to the grid of 28-pixel tokens that is closest to its shape.
* The resize is bicubic (a = -0.5; Lanczos for Muse), widened when downscaling,
  with the fixed-point arithmetic of Pillow, which the original image processors use.
* Pixels are normalized with the mean and deviation of the file and cut into
  patches in merge-block order. A still image fills both temporal slices.

`loki-engine::vision` runs one generic tower. Weights stay in the memory map; each
block of rows is decoded, multiplied with an AVX-512, AVX2 or plain kernel
(`matmul.rs`) and dropped, so memory grows with the image and not with the file.
Activation buffers are reused between layers. Towers that restrict attention
(Muse) describe it as an order of the patches and a range of places per
patch, so only scores that can be reached are computed.

`loki-engine::prompt_images` keeps the image rows of a prompt with their
positions. Qwen4 numbers image tokens by time, row and column, and text after an
image continues from the largest position; Muse-Glimmer counts them like text.
Cached prompt state that depends on an image is never reused for another request.

## Accuracy

* `scripts/vision_reference.py` computes tiny Qwen4 and Muse towers in float64, independently of the
  engine; Loki matches them within 2e-5 of the largest value.
* On the real files the output of a second implementation was compared for the same
  picture. Cosine similarity per image token (mean): Qwen4 0.99994. The rest of the difference is the
  merger's GELU, which is exact here as in the original model and approximated there.
* On some images that implementation differs more (Muse 0.997) because it rounds the pixels to 16-bit
  floats. A float64 calculation of the real Muse tower settles it: Loki matches it with 1.000000, and
  the other output matches it only after the same rounding is added.
* On the GPU, the towers match the same references within the same limits. For the real files the
  rows of the GPU and the CPU have a cosine similarity of 0.9999998 or more on average.

The code of the towers of GLM-5.3-Flash, MiniMax-M3.1-Flash, MiMo-V2.6-Flash and DeepSeek-V4.1-Flash is
shared with [loki-big-moe](https://github.com/bdwithganesh/loki-big-moe), which runs these models, and tested here too.

## Speed

Tower only, on a Ryzen 9 7950X with 32 threads and on an RTX 4080:

| Projector | Image tokens | CPU | GPU |
|---|---|---|---|
| `qwen3vl_merger` | 98 | 0.64 s | 0.09 s |
| `qwen3vl_merger` | 880 | 5.0 s | 0.59 s |
| `muse-glimmer` | 128 | 2.2 s | 0.26 s |
| `muse-glimmer` | 640 | 10.5 s | 0.97 s |

The first image of a server takes up to 0.3 s more. With Qwen4 on the same card, the first token
after a new 1280×720 picture came after 2.3 s (8.3 s when the tower still ran on the CPU). Most of the rest is
the text model reading 920 tokens.

The GPU computes the blocks of the tower; the patches before and the projector after them take the
CPU less than 0.2 s. The weights stay in the file and go to the GPU block by block for every image,
which takes 0.05 to 0.1 s of the times above. So the tower needs 150 to 400 MiB of video memory, and
that only while it works. The default memory budget of the text model leaves this much free: when it
did not, the driver moved parts of the model out of the video memory, and some prompts were read
at a third of the speed. Leaving it free costs Qwen4 123 of 6,314 experts in the cache and no speed that
could be measured. A budget set with `--vram-budget-mib` is taken as it is.

If the GPU cannot compute a tower, the CPU does it, and the log says so.

A 1280×720 invoice with 16-pixel text sent to Qwen4 through the server took
11.7 s including 185 answer tokens when the tower still ran on the CPU; every item, number, the address, the date and
the button label were read correctly. Muse also read all of it at its default limit.

## Tests

`cargo test -p loki-formats vision` and `cargo test -p loki-engine --test vision`
cover decoding, resizing, patch order, validation errors, the tiny towers, prompt
injection (CPU, GPU and hybrid) and that no image state leaks into a later text
request. Tests on real
files run only with these variables:

| Variable | Purpose |
|---|---|
| `LOKI_VISION_MMPROJ` | a real `mmproj` GGUF |
| `LOKI_VISION_IMAGE` | an image for the tower |
| `LOKI_VISION_EMBEDDINGS` | reference rows of that image: tokens and width as `i32`, then `f32` values |
| `LOKI_IMAGE_MAX_PIXELS` | pixel limit of that image |

## Not done

* Video, audio, and images in the completion endpoints and `count_tokens`.
