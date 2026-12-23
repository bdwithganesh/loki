#!/usr/bin/env python3
"""Reference rows for the tiny Qwen4 and GLM-5 vision towers of the tests.

Computes both towers in float64 with NumPy, independently of the engine, on the
weights that `crates/loki-engine/tests/vision.rs` generates:

  python scripts/vision_reference.py crates/loki-engine/tests/data/vision_tiny_reference.json

It is not required to build or run Loki.
"""

import json
import math
import sys

import numpy as np

HIDDEN, HEADS, INNER, LAYERS, PATCH, TEXT, PROJ = 16, 2, 24, 2, 4, 12, 10
TABLE = 5  # side of the learned position table
GRID = (4, 6)
EPS, THETA, CLAMP = 1e-5, 10000.0, 0.25


def random(name):
    state = 2166136261
    for byte in name.encode():
        state = ((state ^ byte) * 16777619) & 0xFFFFFFFF
    while True:
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        yield state / 2147483648.0 - 1.0


def tensor(name, *dims):
    """The generated tensor with GGUF `dims`, as an array of reversed shape."""
    raw = random(name)
    values = np.array([next(raw) for _ in range(math.prod(dims))])
    if name.endswith((".bias",)):
        values = 0.05 * values
    elif len(dims) == 1:
        values = 1.0 + 0.1 * values
    elif len(dims) == 2 or name.startswith("v.patch_embd.weight"):
        values = 0.5 / math.sqrt(math.prod(dims[:-1])) * values
    else:
        values = 0.05 * values
    return values.astype(np.float32).astype(np.float64).reshape(dims[::-1])


def linear(x, name, cols, rows, bias=True):
    y = x @ tensor(f"{name}.weight", cols, rows).T
    return y + tensor(f"{name}.bias", rows) if bias else y


def layer_norm(x, name, eps=EPS):
    y = x - x.mean(-1, keepdims=True)
    y /= np.sqrt((y * y).mean(-1, keepdims=True) + eps)
    n = x.shape[-1]
    return y * tensor(f"{name}.weight", n) + tensor(f"{name}.bias", n)


def rms_norm(x, name):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * tensor(f"{name}.weight", x.shape[-1])


def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def swiglu(x, prefix, cols, inner, rows, bias):
    gate = np.minimum(linear(x, f"{prefix}gate", cols, inner, bias), CLAMP)
    up = np.clip(linear(x, f"{prefix}up", cols, inner, bias), -CLAMP, CLAMP)
    return linear(gate / (1 + np.exp(-gate)) * up, f"{prefix}down", inner, rows, bias)


def learned_positions(coords):
    table = tensor("v.position_embd.weight", HIDDEN, TABLE * TABLE)
    table = table.reshape(TABLE, TABLE, HIDDEN)
    out = []
    for row, col in coords:
        y, x = row * (TABLE - 1) / (GRID[0] - 1), col * (TABLE - 1) / (GRID[1] - 1)
        y0, x0 = int(y), int(x)
        y1, x1 = min(y0 + 1, TABLE - 1), min(x0 + 1, TABLE - 1)
        top = table[y0, x0] * (1 - (x - x0)) + table[y0, x1] * (x - x0)
        bottom = table[y1, x0] * (1 - (x - x0)) + table[y1, x1] * (x - x0)
        out.append(top * (1 - (y - y0)) + bottom * (y - y0))
    return np.array(out)


def tower(glm):
    rows, cols = GRID
    coords = [
        (r + a, c + b)
        for r in range(0, rows, 2)
        for c in range(0, cols, 2)
        for a in (0, 1)
        for b in (0, 1)
    ]
    n, head = len(coords), HIDDEN // HEADS
    raw = random("pixels")
    pixels = [next(raw) for _ in range(n * 3 * 2 * PATCH * PATCH)]
    pixels = np.array(pixels, np.float32).astype(np.float64)
    pixels = pixels.reshape(n, 3, 2, PATCH * PATCH)

    x = tensor("v.patch_embd.bias", HIDDEN)
    for time, name in enumerate(("v.patch_embd.weight", "v.patch_embd.weight.1")):
        kernel = tensor(name, PATCH, PATCH, 3, HIDDEN).reshape(HIDDEN, -1)
        x = x + pixels[:, :, time].reshape(n, -1) @ kernel.T
    if not glm:
        x = x + learned_positions(coords)

    freqs = THETA ** (-np.arange(head // 4) / (head // 4))
    angles = np.array([np.concatenate([r * freqs, c * freqs]) for r, c in coords])
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]

    def rotate(v):
        low, high = v[..., : head // 2], v[..., head // 2 :]
        return np.concatenate([low * cos - high * sin, high * cos + low * sin], -1)

    norm = rms_norm if glm else layer_norm
    for layer in range(LAYERS):
        block = f"v.blk.{layer}."
        qkv = linear(norm(x, f"{block}ln1"), f"{block}attn_qkv", HIDDEN, 3 * HIDDEN)
        q, k, v = (part.reshape(n, HEADS, head) for part in np.split(qkv, 3, -1))
        if glm:
            q, k = rms_norm(q, f"{block}attn_q_norm"), rms_norm(k, f"{block}attn_k_norm")
        q, k = rotate(q), rotate(k)
        scores = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(head)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        mixed = np.einsum("hqk,khd->qhd", scores, v).reshape(n, HIDDEN)
        x = x + linear(mixed, f"{block}attn_out", HIDDEN, HIDDEN)
        h = norm(x, f"{block}ln2")
        if glm:
            x = x + swiglu(h, f"{block}ffn_", HIDDEN, INNER, HIDDEN, True)
        else:
            h = gelu_tanh(linear(h, f"{block}ffn_up", HIDDEN, INNER))
            x = x + linear(h, f"{block}ffn_down", INNER, HIDDEN)

    x = norm(x, "v.post_ln").reshape(n // 4, 4, HIDDEN)
    if not glm:
        x = gelu(linear(x.reshape(n // 4, -1), "mm.0", 4 * HIDDEN, PROJ))
        return linear(x, "mm.2", PROJ, TEXT)
    kernel = tensor("mm.patch_merger.weight", 2, 2, HIDDEN, TEXT).reshape(TEXT, -1)
    x = x.transpose(0, 2, 1).reshape(n // 4, -1) @ kernel.T
    x = linear(x + tensor("mm.patch_merger.bias", TEXT), "mm.model.fc", TEXT, TEXT, False)
    x = gelu(layer_norm(x, "mm.post_norm"))
    return swiglu(x, "mm.", TEXT, PROJ, TEXT, False)


if __name__ == "__main__":
    golden = {
        name: [float(f"{v:.9g}") for v in tower(glm).ravel()]
        for name, glm in (("qwen3vl_merger", False), ("glm5v", True))
    }
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
        json.dump(golden, out)
        out.write("\n")
