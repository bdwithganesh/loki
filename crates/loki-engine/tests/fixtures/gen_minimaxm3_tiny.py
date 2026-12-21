#!/usr/bin/env python3
"""Deterministic regenerator for the MiniMax-M3 tiny reference fixture.

Builds the tiny synthetic `MiniMaxM3VLForCausalLM` (seed 1234, transformers
reference implementation), exports it as an F32 `minimaxm31_sakura` GGUF in the
runtime tensor layout, and writes the reference logits JSON.

Verified environment: torch 2.13.0+cu132, transformers 5.27.1, Python 3.12+.
Usage:
  python gen_minimaxm3_tiny.py [--out-dir DIR] [--logits-out PATH] [--template PATH]
Defaults write `minimaxm3_tiny.gguf` next to this script and
`../data/minimaxm3_tiny_logits.json` relative to it.
"""

import argparse
import json
import os
import struct
import sys

import torch

from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
    MiniMaxM3VLTextConfig,
)
from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
    MiniMaxM3VLForCausalLM,
)


def build_reference():
    torch.manual_seed(1234)
    cfg = MiniMaxM3VLTextConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=16,
        dense_intermediate_size=48,
        shared_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        num_local_experts=4,
        num_experts_per_tok=2,
        routed_scaling_factor=2.0,
        rotary_dim=8,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["indexed_attention", "indexed_attention"],
        index_n_heads=2,
        index_head_dim=16,
        index_block_size=4,
        index_topk_blocks=2,
        index_local_blocks=1,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_theta": 10000000.0,
            "rope_type": "default",
            "partial_rotary_factor": 0.5,
        },
    )
    cfg._attn_implementation = "eager"
    model = MiniMaxM3VLForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.08)
        for _, m in model.named_modules():
            if m.__class__.__name__ == "MiniMaxM3VLRMSNorm":
                m.weight.zero_()
        # Non-trivial router selection bias, matching gen_tiny_ref.py.
        model.model.layers[1].mlp.gate.e_score_correction_bias.copy_(
            torch.linspace(-0.05, 0.05, 4)
        )
    ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, logits_to_keep=0)
        out1 = model(input_ids=ids, use_cache=False, logits_to_keep=1)

    weights = {}

    def add(name, t):
        weights[name] = t.detach().float().contiguous()

    def add_norm(name, w):
        # GGUF stores Gemma-style (1 + w) RMSNorm gains.
        add(name, w + 1.0)

    add("token_embd.weight", model.model.embed_tokens.weight)
    add_norm("output_norm.weight", model.model.norm.weight)
    add("output.weight", model.lm_head.weight)
    for i, layer in enumerate(model.model.layers):
        p = f"blk.{i}."
        add_norm(p + "attn_norm.weight", layer.input_layernorm.weight)
        add_norm(p + "ffn_norm.weight", layer.post_attention_layernorm.weight)
        sa = layer.self_attn
        add(p + "attn_q.weight", sa.q_proj.weight)
        add(p + "attn_k.weight", sa.k_proj.weight)
        add(p + "attn_v.weight", sa.v_proj.weight)
        add(p + "attn_output.weight", sa.o_proj.weight)
        add_norm(p + "attn_q_norm.weight", sa.q_norm.weight)
        add_norm(p + "attn_k_norm.weight", sa.k_norm.weight)
        idx = sa.indexer
        add(p + "indexer.q_proj.weight", idx.q_proj.weight)
        add(p + "indexer.k_proj.weight", idx.k_proj.weight)
        add_norm(p + "indexer.q_norm.weight", idx.q_norm.weight)
        add_norm(p + "indexer.k_norm.weight", idx.k_norm.weight)
        mlp = layer.mlp
        if i == 0:
            gu = mlp.gate_up_proj.weight
            add(p + "ffn_gate.weight", gu[: cfg.dense_intermediate_size])
            add(p + "ffn_up.weight", gu[cfg.dense_intermediate_size :])
            add(p + "ffn_down.weight", mlp.down_proj.weight)
        else:
            add(p + "ffn_gate_inp.weight", mlp.gate.weight)
            add(p + "exp_probs_b.bias", mlp.gate.e_score_correction_bias)
            gu = mlp.experts.gate_up_proj
            ff = cfg.intermediate_size
            add(p + "ffn_gate_exps.weight", gu[:, :ff, :])
            add(p + "ffn_up_exps.weight", gu[:, ff:, :])
            add(p + "ffn_down_exps.weight", mlp.experts.down_proj)
            sgu = mlp.shared_experts.gate_up_proj.weight
            si = cfg.shared_intermediate_size
            add(p + "ffn_gate_shexp.weight", sgu[:si])
            add(p + "ffn_up_shexp.weight", sgu[si:])
            add(p + "ffn_down_shexp.weight", mlp.shared_experts.down_proj.weight)
    return weights, ids[0].tolist(), out.logits[0].float(), out1.logits[0, 0].float()


# GGUF writer (v3, little-endian).
def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_val(v, ty):
    if ty == "u32":
        return struct.pack("<I", v)
    if ty == "i32":
        return struct.pack("<i", v)
    if ty == "f32":
        return struct.pack("<f", v)
    if ty == "bool":
        return struct.pack("<B", 1 if v else 0)
    if ty == "str":
        return enc_str(v)
    if ty == "strs":
        return struct.pack("<IQ", 8, len(v)) + b"".join(enc_str(x) for x in v)
    if ty == "i32s":
        return struct.pack("<IQ", 5, len(v)) + b"".join(struct.pack("<i", x) for x in v)
    raise ValueError(ty)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=here)
    parser.add_argument(
        "--logits-out",
        default=os.path.join(here, "..", "data", "minimaxm3_tiny_logits.json"),
    )
    parser.add_argument(
        "--template",
        default=os.path.join(here, "..", "data", "minimaxm3_chat_template.jinja"),
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    template = open(args.template, encoding="utf-8").read()
    weights, ids, logits_t, last_t = build_reference()
    logits = logits_t.tolist()
    last_logits = last_t.tolist()

    kv = []

    def add_meta(key, ty, val):
        kv.append((key, ty, val))

    add_meta("general.architecture", "str", "minimaxm31_sakura")
    add_meta("general.type", "str", "model")
    add_meta("general.name", "str", "Tiny-MiniMax-M3.1")
    add_meta("minimax-m3.block_count", "u32", 2)
    add_meta("minimax-m3.context_length", "u32", 256)
    add_meta("minimax-m3.embedding_length", "u32", 64)
    add_meta("minimax-m3.feed_forward_length", "u32", 48)
    add_meta("minimax-m3.attention.head_count", "u32", 4)
    add_meta("minimax-m3.attention.head_count_kv", "u32", 2)
    add_meta("minimax-m3.attention.key_length", "u32", 16)
    add_meta("minimax-m3.attention.value_length", "u32", 16)
    add_meta("minimax-m3.attention.layer_norm_rms_epsilon", "f32", 1e-6)
    add_meta("minimax-m3.rope.freq_base", "f32", 1e7)
    add_meta("minimax-m3.rope.dimension_count", "u32", 8)
    add_meta("minimax-m3.expert_count", "u32", 4)
    add_meta("minimax-m3.expert_used_count", "u32", 2)
    add_meta("minimax-m3.expert_gating_func", "u32", 2)
    add_meta("minimax-m3.expert_feed_forward_length", "u32", 16)
    add_meta("minimax-m3.expert_shared_count", "u32", 1)
    add_meta("minimax-m3.expert_weights_scale", "f32", 2.0)
    add_meta("minimax-m3.expert_weights_norm", "bool", True)
    add_meta("minimax-m3.leading_dense_block_count", "u32", 1)
    add_meta("minimax-m3.attention.indexer.head_count", "u32", 2)
    add_meta("minimax-m3.attention.indexer.key_length", "u32", 16)
    add_meta("minimax-m3.attention.indexer.top_k", "u32", 2)
    add_meta("minimax-m3.attention.indexer.block_size", "u32", 4)
    add_meta("minimax-m3.attention.indexer.local_blocks", "u32", 1)
    add_meta("minimax-m3.attention.indexer.first_layer", "u32", 0)
    tokens = [chr(ord("a") + i) for i in range(26)] + [
        " ",
        "?",
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
    ]
    types = [1] * 28 + [3, 3, 3, 3]
    add_meta("tokenizer.ggml.model", "str", "gpt2")
    add_meta("tokenizer.ggml.pre", "str", "minimax-m2")
    add_meta("tokenizer.ggml.tokens", "strs", tokens)
    add_meta("tokenizer.ggml.token_type", "i32s", types)
    add_meta("tokenizer.ggml.merges", "strs", [])
    add_meta("tokenizer.ggml.bos_token_id", "u32", 29)
    add_meta("tokenizer.ggml.eos_token_id", "u32", 30)
    add_meta("tokenizer.ggml.unknown_token_id", "u32", 31)
    add_meta("tokenizer.ggml.padding_token_id", "u32", 31)
    add_meta("tokenizer.ggml.normalizer.nfc", "bool", True)
    add_meta("tokenizer.ggml.clean_spaces", "bool", False)
    add_meta("tokenizer.chat_template", "str", template)

    names = sorted(weights.keys())
    assert len(names) == 38, len(names)
    align = 32
    header_kv = bytearray()
    for key, ty, val in kv:
        header_kv += enc_str(key)
        tid = {
            "u32": 4,
            "i32": 5,
            "f32": 6,
            "bool": 7,
            "str": 8,
            "strs": 9,
            "i32s": 9,
        }[ty]
        header_kv += struct.pack("<I", tid) + enc_val(val, ty)
    tensor_infos = bytearray()
    payload = bytearray()
    for name in names:
        t = weights[name].detach().float().contiguous()
        data = t.numpy().tobytes()
        dims = list(reversed(t.shape))
        offset = len(payload)
        assert offset % align == 0
        tensor_infos += enc_str(name) + struct.pack("<I", len(dims))
        for dm in dims:
            tensor_infos += struct.pack("<Q", dm)
        tensor_infos += struct.pack("<IQ", 0, offset)  # F32 = 0
        payload += data
        pad = (-len(payload)) % align
        payload += b"\x00" * pad
    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(names), len(kv))
        + bytes(header_kv)
        + bytes(tensor_infos)
    )
    header += b"\x00" * ((-len(header)) % align)
    gguf_path = os.path.join(args.out_dir, "minimaxm3_tiny.gguf")
    with open(gguf_path, "wb") as f:
        f.write(header)
        f.write(payload)
    logits_path = os.path.abspath(args.logits_out)
    os.makedirs(os.path.dirname(logits_path), exist_ok=True)
    json.dump(
        {"input_ids": ids, "logits": logits, "last_logits": last_logits},
        open(logits_path, "w", encoding="utf-8"),
    )
    print(
        f"wrote {gguf_path} ({os.path.getsize(gguf_path)} bytes, {len(names)} tensors)"
    )
    print(f"wrote {logits_path} ({os.path.getsize(logits_path)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
