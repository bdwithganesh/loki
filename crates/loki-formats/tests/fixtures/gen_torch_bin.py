#!/usr/bin/env python3
"""Generate a tiny self-contained Hugging Face qwen2 directory with a real
PyTorch `torch.save` zip checkpoint (`pytorch_model.bin`) for manual validation.

Not used by CI and no weights are committed; run from any directory with a
Python environment that has `torch` installed:

    python gen_torch_bin.py <output-dir>

The committed Rust tests build synthetic ZIP/pickle archives byte-by-byte
(`tests/common/mod.rs`) so they do not require Python or torch.
"""

import json
import os
import sys

import torch

E = 32
N_LAYER = 1
N_HEAD = 2
N_KV = 1
HEAD_DIM = 16
FF = 64
VOCAB = 259
EOS = 256


def seeded(n, seed):
    return [
        (((i * 2654435761 + seed * 40503 + 17) % 1009) / 1009.0 - 0.5) * 0.16
        for i in range(n)
    ]


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "tiny-torch-hf"
    os.makedirs(out, exist_ok=True)
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "_name_or_path": "tiny-torch-real",
        "hidden_size": E,
        "intermediate_size": FF,
        "num_hidden_layers": N_LAYER,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_KV,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "bos_token_id": None,
        "eos_token_id": EOS,
        "pad_token_id": None,
    }
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    for tid, tok in [(256, "</s>"), (257, "<|im_start|>"), (258, "<|im_end|>")]:
        vocab[tok] = tid
    tokenizer = {
        "version": "1.0",
        "added_tokens": [
            {"id": tid, "content": tok, "special": True}
            for tid, tok in [(256, "</s>"), (257, "<|im_start|>"), (258, "<|im_end|>")]
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer, f)
    with open(os.path.join(out, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "eos_token": "</s>",
                "bos_token": None,
                "pad_token": None,
                "unk_token": None,
                "add_bos_token": False,
                "add_eos_token": False,
            },
            f,
        )

    q_dim = N_HEAD * HEAD_DIM
    kv_dim = N_KV * HEAD_DIM
    sd = {}
    seed = 1

    def add(name, shape, norm=False):
        nonlocal seed
        vals = seeded(int(torch.tensor(shape).prod().item()), seed)
        seed += 1
        if norm:
            vals = [1.0 + v for v in vals]
        sd[name] = torch.tensor(vals, dtype=torch.float32).reshape(shape)

    add("model.embed_tokens.weight", [VOCAB, E])
    add("model.norm.weight", [E], norm=True)
    add("lm_head.weight", [VOCAB, E])
    for l in range(N_LAYER):
        p = f"model.layers.{l}."
        add(p + "input_layernorm.weight", [E], norm=True)
        add(p + "post_attention_layernorm.weight", [E], norm=True)
        add(p + "self_attn.q_proj.weight", [q_dim, E])
        add(p + "self_attn.k_proj.weight", [kv_dim, E])
        add(p + "self_attn.v_proj.weight", [kv_dim, E])
        add(p + "self_attn.o_proj.weight", [E, q_dim])
        add(p + "self_attn.q_proj.bias", [q_dim])
        add(p + "self_attn.k_proj.bias", [kv_dim])
        add(p + "self_attn.v_proj.bias", [kv_dim])
        add(p + "mlp.gate_proj.weight", [FF, E])
        add(p + "mlp.up_proj.weight", [FF, E])
        add(p + "mlp.down_proj.weight", [E, FF])

    torch.save(sd, os.path.join(out, "pytorch_model.bin"))
    print(f"wrote {out} ({len(sd)} tensors, torch {torch.__version__})")


if __name__ == "__main__":
    main()
