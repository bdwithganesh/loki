# Planned Model Targets (remember for later)

User note (recorded): the following models are being downloaded in the background or already
downloaded; the goal is to **highly optimize them on the Loki stack** (pure-Rust CPU + wgpu GPU,
MoE hybrid GPU/expert cache tiering, paged KV disk tier, quantized ggml formats) once the files
are available. This file is a reminder/roadmap note — no work started until the actual model
files/format/architectures are inspected.

**All target models are MoE-based** (mixture-of-experts — sparse expert FFN, likely with shared
experts/MLA or GQA attention; verify per-file metadata). Implication: the critical path for
these models is full **MoE support in Loki**, especially GPU MoE + expert cache tiering (host
RAM + `loki-io` disk tier). Phase 1 GPU MoE, Phase 2A raw expert storage, and grouped/batched CPU
MoE are merged at `9bc5e3f`; real target checkpoints are still not downloaded or benchmarked.

**Update - Phase 1 merged at `9bc5e3f` (from `40ccd0c`; see `docs/MOE_GPU.md`):** GPU MoE execution
for `qwen3moe`/`mixtral` plus a host-authoritative LRU GPU expert cache (`--moe-expert-cache-mib`,
sharded pool, wave pinning, pack-from-mmap on misses, `/props` `moe_cache`), verified bit-exactly
on synthetic tiny MoE fixtures for f16/f32/q8_0 GPU formats (F32/Q8_0/Q4_K sources), f16/int8 KV,
solo decode, chunked batch prefill, speculative verify rows, hybrid suffix, multi-slot + prompt
cache/snapshot. Still deferred for real targets after Phase 2A below: raw WGSL expert kernels for
other GGML types, device-side routing/resident fast path, prefetch/prediction, disk expert tier,
real-model CPU MoE benchmarks, and real-arch adapters (shared experts, sigmoid/group routing, MLA,
dense lead layers, per-layer expert widths). MoE + paged KV is rejected in Phase 1/2A. The model
files are still not downloaded, so format/arch inspection remains the first step below.
Attention/KV, tokenizer and quant-type support for each specific arch follow once the real files
are inspected.

**Update - CPU MoE optimizations merged at `9bc5e3f` (from `b8ab804`; see
`docs/MOE_CPU.md`):** CPU MoE (the semantic oracle/fallback) now batches `prefill_batch`,
`verify_batch` and `forward_prefix_hidden_batch` in 32-token chunks with exact per-row batched
projections, shared `plan_layer_routes`, grouped-by-expert FFN in two fused row-parallel phases
(gate+up+SiLU, down) and ranked top-k combine order; single-token decode fuses gate+up+SiLU/down
across all routed experts with reusable scratch. Bit-exact (`f32::to_bits`) vs the historical
per-token path on synthetic fixtures across `qwen3moe`/`mixtral`, F32/Q8_0/Q4_K sources, f16/int8
KV, chunks/tails, speculative verify, prompt cache and snapshots. Synthetic Q4_K MoE fixture
(4 layers, 8 experts top-2, 256/768, 147-token prompt): prefill 165.30 -> 45.34 ms (3.65x), decode
74.39 -> 27.66 ms (2.69x), 16 greedy tokens identical; dense Qwen2.5-0.5B CPU/GPU outputs unchanged
(CPU decode within noise). Still deferred: real 35B-class checkpoints/benchmarks, real-arch
adapters, exact multi-token quant row-reuse for MoE prefill, raw K-quant WGSL GPU expert kernels
for types beyond Phase 2A below, device-side routing, disk expert tier.

**Update - Phase 2A raw GGML expert storage merged at `9bc5e3f` (see
`docs/MOE_GPU.md`):** `--moe-expert-format auto|raw|f16|f32|q8_0` selects raw GGML expert pool slots
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`; gate/up same type, down any supported raw type,
e.g. Q4_K_M gate/up `Q4_K` + down `Q6_K`) copied verbatim from the GGUF mmap and decoded by
`moe_raw_*` WGSL `gate_up`/`down` kernels. Planner/cache budgets use raw slot bytes (planner
e=ffe=256 mixed Q4_K/Q6_K fixture: 128000 B vs 393216 B packed f16, 3.07x smaller; multi-block
e=512/ffe=768 fixture: 765952 B vs 2359296 B, 3.08x; Q4_K 3.56x, Q6_K 2.44x, Q8_0 1.85x, Q4_0
3.43x, Q5_0 2.82x at multi-block/padded-row fixture dims); labels/breakdown and `/props`
`moe_cache` (`storage`, `expert_format`, `gate_type`, `down_type`, `slot_bytes`) report the mode;
0-GPU-layer Auto plans carry no raw storage. `auto` falls back to packed `--gpu-weights` for
unsupported/misaligned/mixed-layout experts; explicit `raw` errors clearly. Verified on synthetic
fixtures (all six raw types + mixed Q4_K/Q6_K with multi-block and padded rows: bit-exact cache
invariance full vs tiny/topk, batch prefill/verify with f16/int8 KV + CPU verify-row/chunked
parity, forced multi-wave and `[2,2,1]` multi-shard, int8 KV snapshot, hybrid suffix, real
raw-copy-failure poison/fail-stop (hit-only waves leave the copy hook armed), Q6_K negative scales
and handcrafted edge blocks vs `quant.rs` dequant (measured prefill 0.000882-0.002981, decode
max 0.001209-0.005166; bounds 8e-3/1.5e-2; argmax 7/7, floor >=6/7), non-finite-rejecting
parity diffs, multi-slot interleaved decode/sibling poison, tightened CPU parity; engine
Auto raw vs explicit packed labels/stats; serve `/props` raw stats). Still deferred:
raw kernels for other GGML types (Q2_K/Q3_K/Q4_1/Q5_1/IQ*/etc.), real model downloads/benchmarks,
device-side routing/resident fast path, expert prefetch/disk tier, real-arch adapters (shared
experts, sigmoid/group routing, MLA, dense lead layers, per-layer expert widths). MoE + paged KV
remains rejected.

## Target list

| Model | Status | Notes |
|---|---|---|
| **DeepSeek** (already downloaded) | inspect when ready | Earlier known blocker: DeepSeek-V4.1 / `.ninfer` custom format needs inspection; do not claim support until metadata/format confirmed. |
| **MiMo-V2.6-Flash** | downloading | Inspect arch, quant types, MoE layout, tokenizer, context length; GPU MoE Phase 1 + bit-exact grouped/batched CPU MoE exist (synthetic-verified only). |
| **MiniMax-M3.1-Flash** | downloading | Inspect arch, quant types, tokenizer, context length. |
| **GLM-5.3-Flash** | downloading | Inspect arch, quant types, MoE layout, tokenizer, context length. |
| **Qwen4-35B-A3B** | target | MoE (35B total / A3B active likely); optimize with GPU MoE + expert cache tiering + paged KV. |

## First steps when files arrive
1. Locate files (e.g. `E:\loki\models` currently has only Qwen2.5-0.5B, Qwen3-0.6B, SmolLM2-135M;
   downloads may land in `%USERPROFILE%\Downloads`, HF cache, or another drive).
2. Inspect actual format: GGUF vs safetensors vs custom (`.ninfer`, etc.); read GGUF metadata
   (architecture, layers, experts, n_expert_used/top-k, shared experts, expert intermediate
   sizes, head dims, quant types, tokenizer, context).
3. Map gaps against Loki's supported archs (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3moe`,
   `mixtral`) and quant types; plan new arch/quant/loader work only for actual observed formats.
4. Optimization priorities (all-MoE target set): **MoE hybrid GPU + expert cache tiering**
   (GPU-resident attention/router + expert weights in host RAM/`loki-io` disk pages, LRU/pinned
   hot experts, batched expert matmuls, prefetch overlapped with compute), paged KV cache,
   quant kernels (AVX2 + WGSL) for expert/attention quant types, continuous batching,
   speculative decode, low-bit MoE/attention kernels where applicable, runtime planning for
   16 GB VRAM (RTX 4080) with 100 GB host RAM + NVMe disk tier. CPU MoE already has bit-exact
   grouped batch prefill/verify/hybrid-prefix and fused decode (`docs/MOE_CPU.md`); real-model
   CPU benchmark + exact multi-token quant row-reuse kernels are follow-ups.
5. Verify honestly with real greedy parity + benchmark numbers; never claim support before
   loading and running the actual files.

## Future roadmap: native installers (Windows, Linux, macOS) — remember for later

User note (recorded): after the core engine/model work, the plan is to **compile native
installers for Windows, Linux, and macOS**. Keep this in mind while changing the codebase
(avoid OS-locked assumptions, keep pure-Rust/no-FFI portability where practical).

Planned packaging targets (to refine when we get there):

| OS | Native installer / artifact ideas | Portability notes |
|---|---|---|
| **Windows** | `.msi` (WiX) and/or NSIS `.exe`, portable zip; optional winget manifest | Primary dev machine (x86_64-pc-windows-gnu/MSVC); `loki-io` uses Windows `FILE_FLAG_NO_BUFFERING` + handle pool; wgpu Vulkan/DX12. |
| **Linux** | `.deb`, `.rpm`, `.tar.gz`, optional AppImage | `loki-io` falls back to std positional I/O on Unix (no `O_DIRECT` without libc/FFI); wgpu Vulkan. |
| **macOS** | `.pkg` and/or `.dmg` (universal or separate arm64/x86_64), optional Homebrew formula | wgpu Metal backend; Apple Silicon needs aarch64 CPU path (AVX2 kernels are x86_64-only — add NEON/scalar fallback); `loki-io` buffered/positional fallback. |

Also needed for installers: release build/signing/notarization steps (Windows Authenticode,
Apple codesign/notarize, Linux package signing), CI matrix builds, version metadata, `loki`
binary + bundled docs/licenses, and install-path smoke tests on each OS.

**Update - packaging scaffolding committed (branch `feat/installers`; see `docs/PACKAGING.md`):**
cross-platform CLI + docs packaging scaffolding now exists: `packaging/windows/`
(`build-windows.ps1`, `loki.wxs`, `loki.nsi`), `packaging/linux/` (`build-linux.sh`, `loki.spec`,
`deb-control`), `packaging/macos/` (`build-macos.sh`) and `.github/workflows/release.yml`
(Windows x64, Linux x86_64, macOS arm64/x86_64; artifacts + SHA256, no release publishing).
Verified locally on Windows 11 x86_64 GNU: the portable ZIP + SHA256 is built and smoke-tested
(zip listing/extraction, `loki --version`/`--help`), the script skips missing MSI/NSIS tools
cleanly, and the PowerShell script parses with 0 errors; the Linux/macOS shell scripts pass
`bash -n`; the workflow YAML parses. **Not yet built or tested:** MSI (WiX not installed), NSIS
(`makensis` not installed), `.deb`/`.rpm` (no `dpkg-deb`/`rpmbuild`, no Linux host), `.pkg`/`.dmg`
(no macOS host), and the CI workflow has not run. Deferred: winget manifest, Homebrew formula,
AppImage, Inno Setup, Authenticode signing, Apple Developer ID signing/notarization (hooks exposed
via env vars) and Linux GPG/debsign/rpm-sign, plus install/uninstall tests on real Linux/macOS
runners.
