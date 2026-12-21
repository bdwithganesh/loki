"""Tiny GLM-5.3-Flash (`glm5-next`) reference oracle.

Builds a minimal 4-layer model (KDA dense, KDA dense, KDA MoE, MLA+indexer
MoE) with `transformers`' `Glm5NextTextModel` in float32, deterministic
weights, and records per-position logits for a 10-token sequence that
exercises dense indexer selection, sparse top-k group selection and tail
selection (kpool=2, top_k=4 => 2 groups budget; 10 tokens => 5 groups).

The weights are described by a manifest of (name, dims, seed, scale, bias)
entries; the Rust test regenerates identical f32 values with the same
64-bit SplitMix64 finalizer and packs them into a tiny F32 GGUF.

Run with C:\\project-hero\\.venv\\Scripts\\python.exe.
"""

import json
import math
import os
import struct

import torch
import torch.nn.functional as F

from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

MASK64 = (1 << 64) - 1


def splitmix(x: int) -> int:
    x &= MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & MASK64
    x ^= x >> 31
    return x


def tensor_values(n: int, seed: int, scale: float, bias: float):
    out = []
    for i in range(n):
        h = splitmix((seed * 0x9E3779B97F4A7C15 + i) & MASK64)
        u = float(h >> 40) / 16777216.0
        val = (u * 2.0 - 1.0) * scale + bias
        out.append(struct.unpack("<f", struct.pack("<f", val))[0])
    return out


HIDDEN = 16
VOCAB = 32
TEXT_LAYERS = 4
DENSE_LAYERS = 2
DENSE_FF = 8
KDA_HEADS = 2
KDA_HD = 4
QKV = KDA_HEADS * KDA_HD
KDA_KERNEL = 4
ML_HEADS = 2
Q_LORA = 4
KV_LORA = 4
NOPE = 4
V_DIM = 4
IDX_HEADS = 2
IDX_DIM = 4
IDX_TOP_K = 4
KPOOL = 2
EXPERTS = 4
USED = 2
EFF = 4
SHARED_FF = 4
HC_ITERS = 3

LAYER_TYPES = ["kda", "kda", "kda", "mla"]


def plan_tensors():
    entries = []

    def add(name, dims, scale=0.2, bias=0.0):
        entries.append({"name": name, "dims": list(dims), "scale": scale, "bias": bias})

    add("token_embd.weight", [HIDDEN, VOCAB], scale=0.5)
    add("output_norm.weight", [HIDDEN], scale=0.2, bias=1.0)
    add("output.weight", [HIDDEN, VOCAB], scale=0.3)
    for layer in range(TEXT_LAYERS):
        p = f"blk.{layer}."
        add(p + "attn_norm.weight", [HIDDEN], scale=0.2, bias=1.0)
        add(p + "ffn_norm.weight", [HIDDEN], scale=0.2, bias=1.0)
        add(p + "hc_attn_fn.weight", [4 * HIDDEN, 24], scale=0.05)
        add(p + "hc_attn_base.weight", [24], scale=0.2)
        add(p + "hc_attn_scale.weight", [3], scale=0.2, bias=1.0)
        add(p + "hc_ffn_fn.weight", [4 * HIDDEN, 24], scale=0.05)
        add(p + "hc_ffn_base.weight", [24], scale=0.2)
        add(p + "hc_ffn_scale.weight", [3], scale=0.2, bias=1.0)
        if LAYER_TYPES[layer] == "kda":
            add(p + "attn_q.weight", [HIDDEN, QKV], scale=0.15)
            add(p + "attn_k.weight", [HIDDEN, QKV], scale=0.15)
            add(p + "attn_v.weight", [HIDDEN, QKV], scale=0.15)
            add(p + "attn_output.weight", [QKV, HIDDEN], scale=0.15)
            for part in "qkv":
                add(p + f"ssm_conv1d_{part}.weight", [KDA_KERNEL, 1, QKV], scale=0.2)
            add(p + "ssm_a", [KDA_HEADS], scale=0.4, bias=-1.2)
            add(p + "ssm_dt.bias", [QKV], scale=0.5)
            add(p + "ssm_norm.weight", [KDA_HD], scale=0.2, bias=1.0)
            add(p + "ssm_beta.weight", [HIDDEN, KDA_HEADS], scale=0.3)
            add(p + "ssm_f_a.weight", [HIDDEN, KDA_HD], scale=0.15)
            add(p + "ssm_f_b.weight", [KDA_HD, QKV], scale=0.15)
            add(p + "ssm_g_a.weight", [HIDDEN, KDA_HD], scale=0.15)
            add(p + "ssm_g_b.weight", [KDA_HD, QKV], scale=0.15)
        else:
            add(p + "attn_q_a.weight", [HIDDEN, Q_LORA], scale=0.2)
            add(p + "attn_q_a_norm.weight", [Q_LORA], scale=0.2, bias=1.0)
            add(p + "attn_q_b.weight", [Q_LORA, ML_HEADS * NOPE], scale=0.2)
            add(p + "attn_kv_a_mqa.weight", [HIDDEN, KV_LORA], scale=0.2)
            add(p + "attn_kv_a_norm.weight", [KV_LORA], scale=0.2, bias=1.0)
            add(p + "attn_k_b.weight", [NOPE, KV_LORA, ML_HEADS], scale=0.2)
            add(p + "attn_v_b.weight", [KV_LORA, V_DIM, ML_HEADS], scale=0.2)
            add(p + "attn_output.weight", [ML_HEADS * V_DIM, HIDDEN], scale=0.2)
            add(p + "indexer.attn_q_b.weight", [Q_LORA, IDX_HEADS * IDX_DIM], scale=0.2)
            add(p + "indexer.attn_k.weight", [HIDDEN, IDX_DIM], scale=0.2)
            add(p + "indexer.k_norm.weight", [IDX_DIM], scale=0.2, bias=1.0)
            add(p + "indexer.k_norm.bias", [IDX_DIM], scale=0.2)
            add(p + "indexer.proj.weight", [HIDDEN, IDX_HEADS], scale=0.3)
            add(p + "indexer_compressor_gate.weight", [HIDDEN, IDX_DIM], scale=0.3)
            add(p + "indexer_compressor_ape.weight", [IDX_DIM, KPOOL], scale=0.3)
        if layer < DENSE_LAYERS:
            add(p + "ffn_gate.weight", [HIDDEN, DENSE_FF], scale=0.15)
            add(p + "ffn_up.weight", [HIDDEN, DENSE_FF], scale=0.15)
            add(p + "ffn_down.weight", [DENSE_FF, HIDDEN], scale=0.15)
        else:
            add(p + "ffn_gate_inp.weight", [HIDDEN, EXPERTS], scale=0.5)
            add(p + "exp_probs_b.bias", [EXPERTS], scale=1.0)
            add(p + "ffn_gate_shexp.weight", [HIDDEN, SHARED_FF], scale=0.15)
            add(p + "ffn_up_shexp.weight", [HIDDEN, SHARED_FF], scale=0.15)
            add(p + "ffn_down_shexp.weight", [SHARED_FF, HIDDEN], scale=0.15)
            add(p + "ffn_gate_exps.weight", [HIDDEN, EFF, EXPERTS], scale=0.15)
            add(p + "ffn_up_exps.weight", [HIDDEN, EFF, EXPERTS], scale=0.15)
            add(p + "ffn_down_exps.weight", [EFF, HIDDEN, EXPERTS], scale=0.15)
    for seed, entry in enumerate(entries, start=1):
        entry["seed"] = seed
    return entries


def torch_tensor(entry):
    n = math.prod(entry["dims"])
    vals = tensor_values(n, entry["seed"], entry["scale"], entry["bias"])
    return torch.tensor(vals, dtype=torch.float32).view(*reversed(entry["dims"]))


def load_reference(entries):
    config = Glm5NextTextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=DENSE_FF,
        moe_intermediate_size=EFF,
        num_hidden_layers=TEXT_LAYERS,
        num_attention_heads=ML_HEADS,
        num_key_value_heads=ML_HEADS,
        n_shared_experts=1,
        n_routed_experts=EXPERTS,
        routed_scaling_factor=2.5,
        kv_lora_rank=KV_LORA,
        q_lora_rank=Q_LORA,
        qk_rope_head_dim=0,
        v_head_dim=V_DIM,
        qk_nope_head_dim=NOPE,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=USED,
        norm_topk_prob=True,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        index_topk=IDX_TOP_K,
        index_head_dim=IDX_DIM,
        index_n_heads=IDX_HEADS,
        swiglu_limit=10.0,
        linear_head_dim=KDA_HD,
        linear_num_heads=KDA_HEADS,
        linear_conv_kernel_dim=KDA_KERNEL,
        linear_lower_bound=-5.0,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=HC_ITERS,
        index_kpool=KPOOL,
        index_kpool_always_select_tail=True,
        mlp_layer_types=["dense"] * DENSE_LAYERS
        + ["sparse"] * (TEXT_LAYERS - DENSE_LAYERS),
        layer_types=[
            "linear_attention" if t == "kda" else "indexed_attention"
            for t in LAYER_TYPES
        ],
        pad_token_id=None,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    model = Glm5NextTextModel(config)
    model.eval()
    tensors = {e["name"]: torch_tensor(e) for e in entries}
    state = {}
    state["embed_tokens.weight"] = tensors["token_embd.weight"]
    state["norm.weight"] = tensors["output_norm.weight"]
    for layer in range(TEXT_LAYERS):
        p = f"blk.{layer}."
        q = f"layers.{layer}."
        state[q + "input_layernorm.weight"] = tensors[p + "attn_norm.weight"]
        state[q + "post_attention_layernorm.weight"] = tensors[p + "ffn_norm.weight"]
        state[q + "attn_hc.fn"] = tensors[p + "hc_attn_fn.weight"]
        state[q + "attn_hc.base"] = tensors[p + "hc_attn_base.weight"]
        state[q + "attn_hc.scale"] = tensors[p + "hc_attn_scale.weight"]
        state[q + "ffn_hc.fn"] = tensors[p + "hc_ffn_fn.weight"]
        state[q + "ffn_hc.base"] = tensors[p + "hc_ffn_base.weight"]
        state[q + "ffn_hc.scale"] = tensors[p + "hc_ffn_scale.weight"]
        if LAYER_TYPES[layer] == "kda":
            a = q + "self_attn."
            state[a + "q_proj.weight"] = tensors[p + "attn_q.weight"]
            state[a + "k_proj.weight"] = tensors[p + "attn_k.weight"]
            state[a + "v_proj.weight"] = tensors[p + "attn_v.weight"]
            state[a + "o_proj.weight"] = tensors[p + "attn_output.weight"]
            for part in "qkv":
                state[a + f"conv1d.weight"] = tensors[p + "ssm_conv1d_q.weight"]
            # conv1d is a single 3*qkv channel convolution in the reference:
            # concatenate q, k, v channel blocks.
            state[a + "conv1d.weight"] = torch.cat(
                [tensors[p + f"ssm_conv1d_{part}.weight"] for part in "qkv"], dim=0
            ).contiguous()
            state[a + "forget_gate.A_log"] = torch.log(-tensors[p + "ssm_a"])
            state[a + "forget_gate.dt_bias"] = tensors[p + "ssm_dt.bias"]
            state[a + "forget_gate.f_a_proj.weight"] = tensors[p + "ssm_f_a.weight"]
            state[a + "forget_gate.f_b_proj.weight"] = tensors[p + "ssm_f_b.weight"]
            state[a + "o_norm.weight"] = tensors[p + "ssm_norm.weight"]
            state[a + "b_proj.weight"] = tensors[p + "ssm_beta.weight"]
            state[a + "g_a_proj.weight"] = tensors[p + "ssm_g_a.weight"]
            state[a + "g_b_proj.weight"] = tensors[p + "ssm_g_b.weight"]
        else:
            a = q + "self_attn."
            state[a + "q_a_proj.weight"] = tensors[p + "attn_q_a.weight"]
            state[a + "q_a_layernorm.weight"] = tensors[p + "attn_q_a_norm.weight"]
            state[a + "q_b_proj.weight"] = tensors[p + "attn_q_b.weight"]
            state[a + "kv_a_proj_with_mqa.weight"] = tensors[p + "attn_kv_a_mqa.weight"]
            state[a + "kv_a_layernorm.weight"] = tensors[p + "attn_kv_a_norm.weight"]
            kb = tensors[p + "attn_k_b.weight"]  # [heads, kv_lora, nope]
            vb = tensors[p + "attn_v_b.weight"]  # [heads, v_dim, kv_lora]
            kv_b = torch.empty(ML_HEADS * (NOPE + V_DIM), KV_LORA, dtype=torch.float32)
            for h in range(ML_HEADS):
                kv_b[h * (NOPE + V_DIM) : h * (NOPE + V_DIM) + NOPE, :] = kb[
                    h
                ].transpose(0, 1)
                kv_b[h * (NOPE + V_DIM) + NOPE : (h + 1) * (NOPE + V_DIM), :] = vb[h]
            state[a + "kv_b_proj.weight"] = kv_b
            state[a + "o_proj.weight"] = tensors[p + "attn_output.weight"]
            idx = a + "indexer."
            state[idx + "wq_b.weight"] = tensors[p + "indexer.attn_q_b.weight"]
            state[idx + "wk.weight"] = tensors[p + "indexer.attn_k.weight"]
            state[idx + "k_norm.weight"] = tensors[p + "indexer.k_norm.weight"]
            state[idx + "k_norm.bias"] = tensors[p + "indexer.k_norm.bias"]
            state[idx + "weights_proj.weight"] = tensors[p + "indexer.proj.weight"]
            state[idx + "index_kpool_compress_gate"] = tensors[
                p + "indexer_compressor_gate.weight"
            ]
            state[idx + "index_kpool_compress_ape"] = tensors[
                p + "indexer_compressor_ape.weight"
            ]
        if layer < DENSE_LAYERS:
            m = q + "mlp."
            state[m + "gate_proj.weight"] = tensors[p + "ffn_gate.weight"]
            state[m + "up_proj.weight"] = tensors[p + "ffn_up.weight"]
            state[m + "down_proj.weight"] = tensors[p + "ffn_down.weight"]
        else:
            m = q + "mlp."
            state[m + "gate.weight"] = tensors[p + "ffn_gate_inp.weight"]
            state[m + "gate.e_score_correction_bias"] = tensors[p + "exp_probs_b.bias"]
            state[m + "shared_experts.gate_proj.weight"] = tensors[
                p + "ffn_gate_shexp.weight"
            ]
            state[m + "shared_experts.up_proj.weight"] = tensors[
                p + "ffn_up_shexp.weight"
            ]
            state[m + "shared_experts.down_proj.weight"] = tensors[
                p + "ffn_down_shexp.weight"
            ]
            gate_up = torch.empty(EXPERTS, 2 * EFF, HIDDEN, dtype=torch.float32)
            down = torch.empty(EXPERTS, HIDDEN, EFF, dtype=torch.float32)
            for e in range(EXPERTS):
                gate_up[e, :EFF, :] = tensors[p + "ffn_gate_exps.weight"][e]
                gate_up[e, EFF:, :] = tensors[p + "ffn_up_exps.weight"][e]
                down[e] = tensors[p + "ffn_down_exps.weight"][e]
            state[m + "experts.gate_up_proj"] = gate_up
            state[m + "experts.down_proj"] = down
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise AssertionError(
            f"state mapping mismatch: missing={missing} unexpected={unexpected}"
        )
    return model, tensors["output.weight"]


def main():
    torch.manual_seed(0)
    entries = plan_tensors()
    model, lm_head = load_reference(entries)
    input_ids = torch.tensor([[1, 5, 11, 3, 27, 8, 19, 2, 30, 14]], dtype=torch.long)
    with torch.no_grad():
        hidden = model(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = F.linear(hidden, lm_head)  # [1, 10, 32]
    assert logits.shape == (1, len(input_ids[0]), VOCAB)
    # Deterministic autoregressive greedy decode from a 6-token prompt for 4
    # steps (the generated tokens diverge from the fixed 10-token oracle
    # sequence, so capture the reference logits at every step).
    prompt = input_ids[0, :6].tolist()
    seq = list(prompt)
    greedy_ids = []
    greedy_logits = []
    with torch.no_grad():
        for _ in range(4):
            t = torch.tensor([seq], dtype=torch.long)
            h = model(input_ids=t, use_cache=False).last_hidden_state
            step_logits = F.linear(h[:, -1, :], lm_head)[0]
            next_id = int(torch.argmax(step_logits, dim=-1).item())
            greedy_logits.append(step_logits.tolist())
            greedy_ids.append(next_id)
            seq.append(next_id)
    full_logits = [logits[0, i].tolist() for i in range(len(input_ids[0]))]
    manifest = {
        "config": {
            "n_vocab": VOCAB,
            "n_embd": HIDDEN,
            "block_count": TEXT_LAYERS,
            "text_layers": TEXT_LAYERS,
            "nextn_layers": 0,
            "context_length": 64,
            "rms_eps": 1e-5,
            "layer_norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "hc_iters": HC_ITERS,
            "gate_lower_bound": -5.0,
            "layer_types": LAYER_TYPES,
            "dense_layers": DENSE_LAYERS,
            "dense_ff": DENSE_FF,
            "kda": {
                "heads": KDA_HEADS,
                "head_dim": KDA_HD,
                "conv_kernel": KDA_KERNEL,
                "qkv_dim": QKV,
            },
            "mla": {
                "heads": ML_HEADS,
                "q_lora": Q_LORA,
                "kv_lora": KV_LORA,
                "nope_dim": NOPE,
                "v_head_dim": V_DIM,
            },
            "indexer": {
                "heads": IDX_HEADS,
                "dim": IDX_DIM,
                "top_k": IDX_TOP_K,
                "kpool": KPOOL,
            },
            "moe": {
                "experts": EXPERTS,
                "used": USED,
                "ff": EFF,
                "shared_ff": SHARED_FF,
                "shared_count": 1,
                "group_count": 1,
                "group_used": 1,
                "gating_func": 2,
                "scale": 2.5,
                "weights_norm": True,
            },
            "clamp_exp": [10.0] * TEXT_LAYERS,
            "clamp_shexp": [10.0] * TEXT_LAYERS,
        },
        "tensors": entries,
        "input_ids": input_ids[0].tolist(),
        "expected_logits": full_logits,
        "greedy_prompt": prompt,
        "greedy_logits": greedy_logits,
        "greedy_ids": greedy_ids,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(here, "tiny_oracle.json")
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(
        "wrote",
        dest,
        "tensors",
        len(entries),
        "logits max",
        max(max(r) for r in greedy_logits),
    )
    print("greedy prompt", prompt, "ids", greedy_ids)


if __name__ == "__main__":
    main()
