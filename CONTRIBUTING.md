# Taking part in Loki

Thank you for your interest. These help most:

- **Measurements from your hardware.** Run `loki doctor` and
  `loki bench MODEL --prompt-tokens 1500 --max-tokens 200 --runs 7` and open a
  [performance report](https://github.com/bdwithganesh/loki/issues/new/choose). AMD, Intel and
  Apple GPUs, ARM processors and small cards are the most interesting.
- **Bugs**, with the command, the model and the complete output.
- **Pull requests.** For anything larger than a fix, please open an issue first, so that nobody
  works for nothing.

## Build and test

You need Rust 1.89 or newer. On Linux, `libvulkan` is only needed to use a GPU.

```sh
cargo build --release -p loki-cli          # target/release/loki
bash scripts/check.sh                      # format, pages and all tests, about five minutes
bash scripts/check.sh quick                # the same without tests that compute on a GPU
cargo check -p loki-engine --no-default-features   # without the GPU code
```

With several GPUs name the one for the tests in `LOKI_GPU_ADAPTER`, best not the one that draws the
screen. On Windows the script stops at the first error of a display driver.

The tests use tiny models that they make themselves, so nothing is downloaded. GPU tests run on
the best GPU they find and are skipped without one. Tests with real models only run if you name
one, for example with `LOKI_MUSE_GLIMMER_MODEL`.

Useful while testing:

| Variable | Effect |
|---|---|
| `LOKI_GPU_ADAPTER=name` | use the GPU whose name contains this; a name that does not exist hides all of them |
| `LOKI_GPU_BACKEND=vulkan\|dx12\|metal` | use this graphics interface |
| `LOKI_SIMD=avx512\|avx2\|scalar` | use these processor kernels |
| `LOKI_THREADS=N` | threads for generation |

Always measure release builds, and compare two versions in turns on an idle computer:
`loki bench` prints a median.

## What a change should look like

- Results stay correct: a faster kernel comes with a test that compares it with the plain one.
- `vendor/wgpu-hal` is the library of that name with a fix for waiting. Its README says what
  changed; leave the rest of it as it is.
- Shaders are WGSL for wgpu 0.20. Write whole `vec4`s to buffers: Metal may overwrite the other
  components. One test checks this for all shaders.
- Do not queue a lot of GPU work at once. Windows resets a GPU that has more than two seconds of
  work waiting. `InFlight` in `gpu_context.rs` limits it.
- An option that cannot be honored is an error with a sentence that says what to do.
- Claims about speed in the docs name the model, the hardware and the command.

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) shows where to find things. By contributing you
agree that your work is published under the [MIT license](LICENSE).
