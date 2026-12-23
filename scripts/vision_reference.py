#!/usr/bin/env python3
"""Reference rows for the tiny vision towers of the tests: Qwen4, GLM-5, MiMo, Muse,
DeepSeek.

Computes the towers in float64 with NumPy, independently of the engine, on the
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
    if name.endswith((".bias", ".attn_sinks")) or name.startswith("mm.image_"):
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


def resized_positions(coords, side):
    """The position table of Muse, whose edges are those of the image."""
    table = tensor("v.position_embd.weight", HIDDEN, side * side)
    table = table.reshape(side, side, HIDDEN)

    def axis(size):
        weights = np.zeros((size, side))
        for i in range(size):
            at = max((i + 0.5) * side / size - 0.5, 0.0)
            low = int(at)
            weights[i, low] += 1 - (at - low)
            weights[i, min(low + 1, side - 1)] += at - low
        return weights

    full = np.einsum("ry,cx,yxh->rch", axis(GRID[0]), axis(GRID[1]), table)
    return np.array([full[row, col] for row, col in coords])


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


def patches():
    """Grid position and pixels of every patch, in the order of merged tokens."""
    rows, cols = GRID
    coords = [
        (r + a, c + b)
        for r in range(0, rows, 2)
        for c in range(0, cols, 2)
        for a in (0, 1)
        for b in (0, 1)
    ]
    raw = random("pixels")
    pixels = [next(raw) for _ in range(len(coords) * 3 * 2 * PATCH * PATCH)]
    pixels = np.array(pixels, np.float32).astype(np.float64)
    x = 0
    for time, name in enumerate(("v.patch_embd.weight", "v.patch_embd.weight.1")):
        kernel = tensor(name, PATCH, PATCH, 3, HIDDEN).reshape(HIDDEN, -1)
        part = pixels.reshape(len(coords), 3, 2, -1)[:, :, time]
        x = x + part.reshape(len(coords), -1) @ kernel.T
    return coords, x


def masked_attention(q, k, v, allowed, sinks=None):
    """Attention `[patch, head, dim]` with `allowed[query, key]`; a sink is the
    score of one more key, whose value is 0."""
    scores = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    scores = np.where(allowed, scores, -np.inf)
    if sinks is not None:
        column = np.broadcast_to(sinks[:, None, None], scores.shape[:2] + (1,))
        scores = np.concatenate([scores, column], -1)
        v = np.concatenate([v, np.zeros_like(v[:1])])
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", scores, v).reshape(len(q), -1)


def mimo(window=5, head=8, heads=4, kv_heads=2):
    coords, x = patches()
    n = len(coords)
    freqs = THETA ** (-np.arange(head // 4) / (head // 4))
    angles = np.array([np.concatenate([r * freqs, c * freqs]) for r, c in coords])
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]

    def rotate(v):
        low, high = v[..., : head // 2], v[..., head // 2 :]
        return np.concatenate([low * cos - high * sin, high * cos + low * sin], -1)

    # Place of every patch with the merged tokens column by column.
    order = sorted(range(n), key=lambda p: (coords[p][1] // 2, coords[p][0] // 2, p))
    column = np.argsort(order)
    near = {
        -1: np.ones((n, n), bool),
        0: np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= window,
        1: np.abs(np.subtract.outer(column, column)) <= window,
    }
    for layer, mode in enumerate((-1, 0, 1)):
        block = f"v.blk.{layer}."
        width = (heads + 2 * kv_heads) * head
        qkv = linear(rms_norm(x, f"{block}ln1"), f"{block}attn_qkv", HIDDEN, width)
        qkv = qkv.reshape(n, -1, head)
        q, k, v = np.split(qkv, [heads, heads + kv_heads], 1)
        k, v = (np.repeat(part, heads // kv_heads, 1) for part in (rotate(k), v))
        sinks = None if mode == -1 else tensor(f"{block}attn_sinks", heads)
        mixed = masked_attention(rotate(q), k, v, near[mode], sinks)
        x = x + linear(mixed, f"{block}attn_out", heads * head, HIDDEN)
        h = rms_norm(x, f"{block}ln2")
        gate = linear(h, f"{block}ffn_gate", HIDDEN, INNER)
        up = linear(h, f"{block}ffn_up", HIDDEN, INNER)
        x = x + linear(gate / (1 + np.exp(-gate)) * up, f"{block}ffn_down", INNER, HIDDEN)
    x = x - x.mean(-1, keepdims=True)
    x /= np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    x = (x * tensor("v.post_ln.weight", HIDDEN)).reshape(n // 4, -1)
    x = gelu(linear(x, "mm.0", 4 * HIDDEN, PROJ, False))
    return linear(x, "mm.2", PROJ, TEXT, False)


def muse(side=3):
    coords, x = patches()
    n, head = len(coords), HIDDEN // HEADS
    x = layer_norm(x + resized_positions(coords, side), "v.pre_ln")
    # Pairs of neighbours turn by the column in the first half of a head and by
    # the row in the second, both counted from 1.
    freqs = THETA ** (-np.arange(head // 4) / (head // 4))
    at = np.array([np.concatenate([(c + 1) * freqs, (r + 1) * freqs]) for r, c in coords])
    turn = np.exp(1j * at)[:, None]

    def rotate(v):
        pairs = (v[..., ::2] + 1j * v[..., 1::2]) * turn
        return np.stack([pairs.real, pairs.imag], -1).reshape(v.shape)

    window = [(r // side, c // side) for r, c in coords]
    same = np.array([[a == b for b in window] for a in window])
    for layer in range(5):
        block = f"v.blk.{layer}."
        h = layer_norm(x, f"{block}ln1")
        q, k, v = (
            linear(h, f"{block}attn_{part}", HIDDEN, HIDDEN).reshape(n, HEADS, head)
            for part in "qkv"
        )
        allowed = np.ones_like(same) if layer in (3, 4) else same
        mixed = masked_attention(rotate(q), rotate(k), v, allowed)
        x = x + linear(mixed, f"{block}attn_out", HIDDEN, HIDDEN)
        h = gelu(linear(layer_norm(x, f"{block}ln2"), f"{block}ffn_up", HIDDEN, INNER))
        x = x + linear(h, f"{block}ffn_down", INNER, HIDDEN)
    x = layer_norm(x, "v.post_ln").reshape(n // 4, 4, HIDDEN)
    x = x.transpose(0, 2, 1).reshape(n // 4, -1)
    x = gelu(linear(x, "mm.0", 4 * HIDDEN, PROJ, False))
    x = gelu(linear(x, "mm.1", PROJ, PROJ, False))
    return linear(x, "mm.2", PROJ, TEXT, False)


def deepseek(rows=4, cols=5, side=3):
    """Patches row by row, in a grid that squares of 3x3 patches do not fill."""
    coords = [(r, c) for r in range(rows) for c in range(cols)]
    n, head = len(coords), HIDDEN // HEADS
    raw = random("pixels")
    pixels = [next(raw) for _ in range(n * 3 * PATCH * PATCH)]
    pixels = np.array(pixels, np.float32).astype(np.float64).reshape(n, -1)
    kernel = tensor("v.patch_embd.weight", PATCH, PATCH, 3, HIDDEN).reshape(HIDDEN, -1)
    x = pixels @ kernel.T + tensor("v.patch_embd.bias", HIDDEN)

    freqs = THETA ** (-np.arange(head // 4) / (head // 4))
    turn = np.array([np.concatenate([r * freqs, c * freqs]) for r, c in coords])
    turn = np.exp(1j * turn)[:, None]

    def rotate(v):
        pairs = (v[..., : head // 2] + 1j * v[..., head // 2 :]) * turn
        return np.concatenate([pairs.real, pairs.imag], -1)

    for layer in range(LAYERS):
        block = f"v.blk.{layer}."
        qkv = linear(rms_norm(x, f"{block}ln1"), f"{block}attn_qkv", HIDDEN, 3 * HIDDEN)
        q, k, v = (part.reshape(n, HEADS, head) for part in np.split(qkv, 3, -1))
        mixed = masked_attention(rotate(q), rotate(k), v, np.ones((n, n), bool))
        x = x + linear(mixed, f"{block}attn_out", HIDDEN, HIDDEN)
        h = rms_norm(x, f"{block}ln2")
        gate = linear(h, f"{block}ffn_gate", HIDDEN, INNER, False)
        up = linear(h, f"{block}ffn_up", HIDDEN, INNER, False)
        h = gate / (1 + np.exp(-gate)) * up
        x = x + linear(h, f"{block}ffn_down", INNER, HIDDEN, False)
    x = rms_norm(x, "v.post_ln").reshape(rows, cols, HIDDEN)
    x = np.pad(x, ((0, -rows % side), (0, -cols % side), (0, 0)))
    out = [tensor("mm.image_start", TEXT)]
    for r in range(0, len(x), side):
        for c in range(0, x.shape[1], side):
            token = x[r : r + side, c : c + side].transpose(2, 0, 1).reshape(1, -1)
            token = gelu(linear(token, "mm.0", side * side * HIDDEN, PROJ))
            out.append(linear(token, "mm.2", PROJ, TEXT)[0])
        out.append(tensor("mm.image_newline", TEXT))
    return np.array(out + [tensor("mm.image_end", TEXT)])


if __name__ == "__main__":
    towers = {
        "qwen3vl_merger": tower(False),
        "glm5v": tower(True),
        "mimovl": mimo(),
        "muse-glimmer": muse(),
        "deepseek_v41": deepseek(),
    }
    golden = {
        name: [float(f"{v:.9g}") for v in rows.ravel()] for name, rows in towers.items()
    }
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
        json.dump(golden, out)
        out.write("\n")
