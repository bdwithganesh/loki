#!/usr/bin/env python3
"""Vision tower parity reference for the MiniMax-M3.1 `minimax_m3` projector.

This developer script produces reference JSON consumed by the env-gated Rust
tests in `crates/loki-engine/tests/vision.rs`. It is not required to build or
run Loki.

Modes:

  synthetic --out golden.json
      Build a tiny deterministic MiniMax-M3 vision tower + projector with the
      same FNV/LCG weight generator as the Rust test, run the Hugging Face
      transformers reference in float32, and write the golden output.

  real --mmproj PATH --out reference.json [--grid 2 2]
      Load a real `mmproj` GGUF (F32/F16/BF16 tensors), map it into the
      transformers MiniMax-M3 vision tower + projector in float32, run a
      deterministic normalized patch input and write the reference output.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")


def fnv1a(name: str) -> int:
    h = 2166136261
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def gen_values(name: str, dims: list[int]) -> np.ndarray:
    total = 1
    for d in dims:
        total *= d
    cols = 1
    for d in dims[:-1]:
        cols *= d
    is_matrix = (len(dims) == 2 and name.endswith(".weight")) or (
        len(dims) == 4 and name.startswith("v.patch_embd.weight")
    )
    is_norm = name.endswith(("ln1.weight", "ln2.weight", "pre_ln.weight"))
    state = fnv1a(name)
    out = np.empty(total, dtype=np.float32)
    scale = (0.5 / math.sqrt(cols)) if is_matrix else 0.0
    for i in range(total):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        raw = state / 2147483648.0 - 1.0
        if is_norm:
            out[i] = 1.0 + 0.1 * raw
        elif is_matrix:
            out[i] = scale * raw
        else:
            out[i] = 0.05 * raw
    return out


def gen_pixels(name: str, count: int) -> np.ndarray:
    state = fnv1a(name)
    out = np.empty(count, dtype=np.float32)
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = state / 2147483648.0 - 1.0
    return out


def minimax_layout(cfg: dict) -> list[tuple[str, list[int]]]:
    hidden = cfg["hidden"]
    inner = cfg["inter"]
    ps = cfg["patch"]
    proj = cfg["proj_hidden"]
    text = cfg["text_hidden"]
    merge = cfg["merge"]
    layers = cfg["layers"]
    merged = text * merge * merge
    layout = [
        ("v.patch_embd.weight", [ps, ps, 3, hidden]),
        ("v.patch_embd.weight.1", [ps, ps, 3, hidden]),
        ("v.pre_ln.weight", [hidden]),
        ("v.pre_ln.bias", [hidden]),
    ]
    for layer in range(layers):
        b = f"v.blk.{layer}."
        layout += [
            (b + "ln1.weight", [hidden]),
            (b + "ln1.bias", [hidden]),
            (b + "ln2.weight", [hidden]),
            (b + "ln2.bias", [hidden]),
            (b + "attn_q.weight", [hidden, hidden]),
            (b + "attn_q.bias", [hidden]),
            (b + "attn_k.weight", [hidden, hidden]),
            (b + "attn_k.bias", [hidden]),
            (b + "attn_v.weight", [hidden, hidden]),
            (b + "attn_v.bias", [hidden]),
            (b + "attn_out.weight", [hidden, hidden]),
            (b + "attn_out.bias", [hidden]),
            (b + "ffn_up.weight", [hidden, inner]),
            (b + "ffn_up.bias", [inner]),
            (b + "ffn_down.weight", [inner, hidden]),
            (b + "ffn_down.bias", [hidden]),
        ]
    layout += [
        ("mm.1.weight", [hidden, proj]),
        ("mm.1.bias", [proj]),
        ("mm.2.weight", [proj, text]),
        ("mm.2.bias", [text]),
        ("mm.merger.fc1.weight", [merged, proj]),
        ("mm.merger.fc1.bias", [proj]),
        ("mm.merger.fc2.weight", [proj, text]),
        ("mm.merger.fc2.bias", [text]),
    ]
    return layout


def build_model(cfg: dict, tensors: dict[str, np.ndarray], torch_mod):
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
        MiniMaxM3VLVisionConfig,
    )
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3VLVisionModel,
    )

    vcfg = MiniMaxM3VLVisionConfig(
        hidden_size=cfg["hidden"],
        intermediate_size=cfg["inter"],
        num_hidden_layers=cfg["layers"],
        num_attention_heads=cfg["heads"],
        num_channels=3,
        image_size=cfg["image_size"],
        patch_size=cfg["patch"],
        temporal_patch_size=2,
        spatial_merge_size=cfg["merge"],
        hidden_act="gelu",
        layer_norm_eps=cfg["eps"],
        rope_parameters={"rope_type": "axial", "rope_theta": cfg["theta"]},
    )
    vcfg._attn_implementation = "eager"
    vision = MiniMaxM3VLVisionModel(vcfg).float().eval()

    def arr(name: str, shape_gguf: list[int]) -> torch.Tensor:
        data = tensors[name].reshape(shape_gguf[::-1])
        return torch.from_numpy(np.ascontiguousarray(data)).float()

    sd = {}
    w = torch.empty(cfg["hidden"], 3, 2, cfg["patch"], cfg["patch"])
    w[:, :, 0] = arr(
        "v.patch_embd.weight", [cfg["patch"], cfg["patch"], 3, cfg["hidden"]]
    )
    w[:, :, 1] = arr(
        "v.patch_embd.weight.1", [cfg["patch"], cfg["patch"], 3, cfg["hidden"]]
    )
    sd["embeddings.proj.weight"] = w
    sd["pre_layrnorm.weight"] = arr("v.pre_ln.weight", [cfg["hidden"]])
    sd["pre_layrnorm.bias"] = arr("v.pre_ln.bias", [cfg["hidden"]])
    for layer in range(cfg["layers"]):
        b = f"v.blk.{layer}."
        p = f"layers.{layer}."
        h = cfg["hidden"]
        inner = cfg["inter"]
        sd[p + "layer_norm1.weight"] = arr(b + "ln1.weight", [h])
        sd[p + "layer_norm1.bias"] = arr(b + "ln1.bias", [h])
        sd[p + "layer_norm2.weight"] = arr(b + "ln2.weight", [h])
        sd[p + "layer_norm2.bias"] = arr(b + "ln2.bias", [h])
        for src, dst in (
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_out", "self_attn.out_proj"),
        ):
            sd[p + dst + ".weight"] = arr(b + src + ".weight", [h, h])
            sd[p + dst + ".bias"] = arr(b + src + ".bias", [h])
        sd[p + "mlp.fc1.weight"] = arr(b + "ffn_up.weight", [h, inner])
        sd[p + "mlp.fc1.bias"] = arr(b + "ffn_up.bias", [inner])
        sd[p + "mlp.fc2.weight"] = arr(b + "ffn_down.weight", [inner, h])
        sd[p + "mlp.fc2.bias"] = arr(b + "ffn_down.bias", [h])
    missing, unexpected = vision.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"vision state dict mismatch: missing={missing} unexpected={unexpected}"
        )

    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3VLMultiModalProjector,
    )

    text = cfg["text_hidden"]
    merge = cfg["merge"]
    proj = cfg["proj_hidden"]
    pcfg = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=text),
        vision_config=SimpleNamespace(
            hidden_size=cfg["hidden"], spatial_merge_size=merge
        ),
        projector_hidden_size=proj,
        merged_hidden_size=text * merge * merge,
    )
    projector = MiniMaxM3VLMultiModalProjector(pcfg).float().eval()
    psd = {
        "linear_1.weight": arr("mm.1.weight", [cfg["hidden"], proj]),
        "linear_1.bias": arr("mm.1.bias", [proj]),
        "linear_2.weight": arr("mm.2.weight", [proj, text]),
        "linear_2.bias": arr("mm.2.bias", [text]),
        "merge_linear_1.weight": arr(
            "mm.merger.fc1.weight", [text * merge * merge, proj]
        ),
        "merge_linear_1.bias": arr("mm.merger.fc1.bias", [proj]),
        "merge_linear_2.weight": arr("mm.merger.fc2.weight", [proj, text]),
        "merge_linear_2.bias": arr("mm.merger.fc2.bias", [text]),
    }
    missing, unexpected = projector.load_state_dict(psd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"projector state dict mismatch: missing={missing} unexpected={unexpected}"
        )
    return vision, projector


def run_tower(vision, projector, cfg: dict, pixels: np.ndarray, grid: list[int]):
    gh, gw = grid[1], grid[2]
    n = gh * gw
    x = torch.from_numpy(pixels.reshape(n, -1)).float()
    grid_t = torch.tensor([[grid[0], gh, gw]], dtype=torch.long)
    with torch.no_grad():
        out = vision(pixel_values=x, grid_thw=grid_t).last_hidden_state.squeeze(0)
        projected = projector(out)
    return out.numpy(), projected.numpy()


def parse_gguf(path: str):
    def rs(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rv(f, t):
        if t == 0:
            return struct.unpack("<B", f.read(1))[0]
        if t == 1:
            return struct.unpack("<b", f.read(1))[0]
        if t == 2:
            return struct.unpack("<H", f.read(2))[0]
        if t == 3:
            return struct.unpack("<h", f.read(2))[0]
        if t == 4:
            return struct.unpack("<I", f.read(4))[0]
        if t == 5:
            return struct.unpack("<i", f.read(4))[0]
        if t == 6:
            return struct.unpack("<f", f.read(4))[0]
        if t == 7:
            return struct.unpack("<?", f.read(1))[0]
        if t == 8:
            return rs(f)
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            return [rv(f, et) for _ in range(ln)]
        if t == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if t == 11:
            return struct.unpack("<q", f.read(8))[0]
        if t == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"bad gguf type {t}")

    with open(path, "rb") as f:
        raw = f.read()
    f = __import__("io").BytesIO(raw)
    magic = f.read(4)
    if magic != b"GGUF":
        raise RuntimeError("not a GGUF file")
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    meta = {}
    for _ in range(n_kv):
        k = rs(f)
        t = struct.unpack("<I", f.read(4))[0]
        meta[k] = rv(f, t)
    infos = []
    for _ in range(n_tensors):
        name = rs(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
        tt = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos.append((name, dims, tt, off))
    align = int(meta.get("general.alignment", 32))
    data_start = (f.tell() + align - 1) // align * align
    tensors = {}
    for name, dims, tt, off in infos:
        numel = 1
        for d in dims:
            numel *= d
        start = data_start + off
        if tt == 0:
            vals = np.frombuffer(raw, dtype="<f4", count=numel, offset=start).astype(
                np.float32
            )
        elif tt == 1:
            vals = np.frombuffer(raw, dtype="<f2", count=numel, offset=start).astype(
                np.float32
            )
        elif tt == 30:
            bf = np.frombuffer(raw, dtype="<u2", count=numel, offset=start).astype(
                np.uint32
            )
            vals = (bf << 16).view(np.float32)
        else:
            raise RuntimeError(
                f"Python reference only supports F32/F16/BF16 mmproj tensors (got type {tt} for {name})"
            )
        tensors[name] = vals
    return meta, tensors


def config_from_meta(meta: dict, tensors: dict[str, np.ndarray]) -> dict:
    if meta.get("clip.projector_type") != "minimax_m3":
        raise RuntimeError(
            f"unsupported projector {meta.get('clip.projector_type')!r} (expected minimax_m3)"
        )
    hidden = int(meta["clip.vision.embedding_length"])
    text = int(meta["clip.vision.projection_dim"])
    merge = int(meta.get("clip.vision.spatial_merge_size", 2))
    proj_hidden = int(tensors["mm.1.weight"].size // hidden)
    return {
        "hidden": hidden,
        "inter": int(meta["clip.vision.feed_forward_length"]),
        "layers": int(meta["clip.vision.block_count"]),
        "heads": int(meta["clip.vision.attention.head_count"]),
        "image_size": int(meta["clip.vision.image_size"]),
        "patch": int(meta["clip.vision.patch_size"]),
        "merge": merge,
        "text_hidden": text,
        "proj_hidden": proj_hidden,
        "eps": float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-5)),
        "theta": float(meta.get("clip.vision.rope.freq_base", 10000.0)),
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--out", required=True)
    real = sub.add_parser("real")
    real.add_argument("--mmproj", required=True)
    real.add_argument("--out", required=True)
    real.add_argument("--grid", nargs=3, type=int, default=[1, 2, 2])
    args = ap.parse_args()

    if args.mode == "synthetic":
        cfg = {
            "hidden": 24,
            "inter": 32,
            "layers": 2,
            "heads": 2,
            "image_size": 16,
            "patch": 4,
            "merge": 2,
            "text_hidden": 12,
            "proj_hidden": 10,
            "eps": 1e-5,
            "theta": 10000.0,
        }
        grid = [1, 4, 4]
        gh, gw = grid[1], grid[2]
        n = gh * gw
        patch_dim = 3 * 2 * cfg["patch"] * cfg["patch"]
        tensors = {}
        for name, dims in minimax_layout(cfg):
            tensors[name] = gen_values(name, dims)
        pixels = gen_pixels("input.pixels", n * patch_dim)
    else:
        meta, tensors = parse_gguf(args.mmproj)
        cfg = config_from_meta(meta, tensors)
        grid = args.grid
        gh, gw = grid[1], grid[2]
        n = gh * gw
        patch_dim = 3 * 2 * cfg["patch"] * cfg["patch"]
        pixels = gen_pixels("input.pixels", n * patch_dim)

    vision, projector = build_model(cfg, tensors, torch)
    _, projected = run_tower(vision, projector, cfg, pixels, grid)
    out = {
        "config": cfg,
        "grid": grid,
        "pixels": [float(v) for v in pixels],
        "projected": [float(v) for v in projected.reshape(-1)],
        "rows": int(projected.shape[0]),
        "text_hidden": int(projected.shape[1]),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"wrote {args.out}: grid={grid} projected={tuple(projected.shape)}")


if __name__ == "__main__":
    main()
