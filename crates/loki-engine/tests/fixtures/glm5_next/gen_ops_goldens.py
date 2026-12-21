"""Generate operator-level golden vectors for the `glm5-next` CPU kernels.

The expected values come from independent PyTorch implementations of the
reference equations in modeling_glm5_next.py (float32 where the kernels are
float32, float64 for the MLA absorption identity check). The output
`ops_goldens.json` is consumed by crates/loki-engine/tests/glm5_next.rs.
"""

import json
import math
import os

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
G = torch.Generator().manual_seed(20261221)


def randn(*shape, scale=1.0, bias=0.0):
    return (torch.randn(*shape, generator=G) * scale + bias).tolist()


def flatten(x):
    if isinstance(x, torch.Tensor):
        return x.reshape(-1).tolist()
    return [v for row in x for v in flatten(row)]


def make():
    out = {}

    # ---- mHC hyper-connections (modeling Glm5NextTextHyperConnection) ----
    hc_cases = []
    hidden = 3
    for iters in (3, 20):
        stack = torch.tensor(randn(4, hidden, scale=1.4), dtype=torch.float32)
        fn = torch.tensor(randn(24, 4 * hidden, scale=0.4), dtype=torch.float32)
        base = torch.tensor(randn(24, scale=0.5), dtype=torch.float32)
        scale = torch.tensor(randn(3, scale=0.3, bias=1.0), dtype=torch.float32)
        eps = 1e-6
        rms_eps = 1e-5
        flat = stack.reshape(1, -1).float()
        flattened = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + rms_eps)
        proj = F.linear(flattened, fn.float())
        pre_w, post_w, comb_w = proj.split([4, 4, 16], dim=-1)
        pre_b, post_b, comb_b = base.split([4, 4, 16])
        pre_scale, post_scale, comb_scale = scale.unbind(0)
        comb_w = comb_w.view(-1, 4, 4)
        comb_b = comb_b.view(4, 4)
        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + eps
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb = torch.softmax(comb_w * comb_scale + comb_b, dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        collapsed = (pre.unsqueeze(-1) * stack.unsqueeze(0)).sum(dim=1)
        block_out = torch.tensor(randn(hidden, scale=0.8), dtype=torch.float32)
        combined = post.to(torch.float32).unsqueeze(-1).unsqueeze(0) * block_out.view(
            1, hidden
        ).unsqueeze(1) + torch.matmul(
            comb.to(torch.float32).transpose(-1, -2), stack.unsqueeze(0)
        )
        hc_cases.append(
            {
                "iters": iters,
                "eps": eps,
                "rms_eps": rms_eps,
                "stack": flatten(stack),
                "hidden": hidden,
                "proj": flatten(proj[0]),
                "base": flatten(base),
                "scale": flatten(scale),
                "pre": flatten(pre[0]),
                "post": flatten(post[0]),
                "comb": flatten(comb[0]),
                "collapsed": flatten(collapsed[0]),
                "block_out": flatten(block_out),
                "combined": flatten(combined[0]),
            }
        )
    out["hc"] = hc_cases

    # ---- KDA forget gate ----
    heads, dim, hidden = 3, 4, 5
    qkv = heads * dim
    x = torch.tensor(randn(1, 1, hidden), dtype=torch.float32)
    f_a_w = torch.tensor(randn(dim, hidden, scale=0.4), dtype=torch.float32)
    f_b_w = torch.tensor(randn(qkv, dim, scale=0.4), dtype=torch.float32)
    dt_bias = torch.tensor(randn(qkv, scale=0.7), dtype=torch.float32)
    A_log = torch.tensor(randn(heads, scale=0.5, bias=-0.3), dtype=torch.float32)
    lower = -5.0
    forget = F.linear(F.linear(x, f_a_w), f_b_w)
    g_ref = (forget + dt_bias.view(1, 1, -1)).view(1, 1, heads, dim)
    decay_rate = torch.exp(A_log).view(1, 1, heads, 1)
    expected_g = lower * torch.sigmoid(decay_rate * g_ref)
    out["kda_decay"] = {
        "heads": heads,
        "dim": dim,
        "lower_bound": lower,
        "x": flatten(x),
        "f_a_w": flatten(f_a_w),
        "f_b_w": flatten(f_b_w),
        "dt_bias": flatten(dt_bias),
        "ssm_a": flatten(-torch.exp(A_log)),
        "expected": flatten(expected_g),
    }

    # ---- KDA recurrence ----
    heads, dim, seq = 2, 3, 4
    raw_q = torch.tensor(randn(seq, heads * dim, scale=0.8), dtype=torch.float32)
    raw_k = torch.tensor(randn(seq, heads * dim, scale=0.8), dtype=torch.float32)
    v = torch.tensor(randn(seq, heads * dim, scale=0.8), dtype=torch.float32)
    g = torch.tensor(randn(seq, heads * dim, scale=0.8, bias=-0.5), dtype=torch.float32)
    beta = torch.tensor(randn(seq, heads, scale=0.3), dtype=torch.float32) + 0.5
    init_state = torch.tensor(randn(heads, dim, dim, scale=0.5), dtype=torch.float32)

    def l2norm(t):
        inv = torch.sqrt((t * t).sum(dim=-1, keepdim=True) + 1e-6)
        return t / inv

    qn = l2norm(raw_q.view(seq, heads, dim)) * (dim**-0.5)
    kn = l2norm(raw_k.view(seq, heads, dim))
    vv = v.view(seq, heads, dim)
    gg = g.view(seq, heads, dim)
    state = init_state.clone()
    outs = []
    for t in range(seq):
        q_t = qn[t]
        k_t = kn[t]
        v_t = vv[t]
        g_t = gg[t].exp()
        b_t = beta[t].unsqueeze(-1)
        state = state * g_t.unsqueeze(-1)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * b_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
    out["kda_step"] = {
        "heads": heads,
        "dim": dim,
        "seq": seq,
        "raw_q": flatten(raw_q),
        "raw_k": flatten(raw_k),
        "v": flatten(v),
        "g": flatten(g),
        "beta": flatten(beta),
        "init_state": flatten(init_state),
        "expected_out": [flatten(o) for o in outs],
        "expected_state": flatten(state),
    }

    # ---- KDA gated norm ----
    heads, dim = 2, 4
    core = torch.tensor(randn(heads, dim, scale=1.2), dtype=torch.float32)
    gate = torch.tensor(randn(heads, dim, scale=1.1), dtype=torch.float32)
    weight = torch.tensor(randn(dim, scale=0.3, bias=1.0), dtype=torch.float32)
    eps = 1e-5
    var = core.pow(2).mean(-1, keepdim=True)
    normed = core * torch.rsqrt(var + eps) * weight * torch.sigmoid(gate)
    out["kda_gated_norm"] = {
        "heads": heads,
        "dim": dim,
        "eps": eps,
        "core": flatten(core),
        "gate": flatten(gate),
        "weight": flatten(weight),
        "expected": flatten(normed),
    }

    # ---- Indexer LayerNorm ----
    dim = 5
    x = torch.tensor(randn(3, dim, scale=1.3), dtype=torch.float32)
    w = torch.tensor(randn(dim, scale=0.3, bias=1.0), dtype=torch.float32)
    b = torch.tensor(randn(dim, scale=0.2), dtype=torch.float32)
    ln = torch.nn.LayerNorm(dim, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(w)
        ln.bias.copy_(b)
    out["layer_norm"] = {
        "dim": dim,
        "eps": 1e-6,
        "rows": 3,
        "x": flatten(x),
        "weight": flatten(w),
        "bias": flatten(b),
        "expected": flatten(ln(x)),
    }

    # ---- Indexer compression ----
    kpool, dim = 4, 5
    keys = torch.tensor(randn(kpool, dim, scale=0.9), dtype=torch.float32)
    gates = torch.tensor(randn(kpool, dim, scale=0.7), dtype=torch.float32)
    ape = torch.tensor(randn(kpool, dim, scale=0.5), dtype=torch.float32)
    weights = (gates.float() + ape.float()).softmax(dim=0)
    compressed = (weights * keys).sum(dim=0)
    out["indexer_compress"] = {
        "kpool": kpool,
        "dim": dim,
        "keys": flatten(keys),
        "gates": flatten(gates),
        "ape": flatten(ape),
        "expected": flatten(compressed),
    }

    # ---- Indexer group scores + selection ----
    iheads, dim, groups = 3, 4, 6
    q = torch.tensor(randn(iheads, dim, scale=0.8), dtype=torch.float32)
    keys = torch.tensor(randn(groups, dim, scale=0.8), dtype=torch.float32)
    raw_weights = torch.tensor(randn(iheads, scale=0.6), dtype=torch.float32)
    softmax_scale = dim**-0.5
    w_scaled = raw_weights.float() * (iheads**-0.5)
    scores_mat = torch.matmul(q.float(), keys.transpose(-1, -2).float())
    hl = F.relu(scores_mat * softmax_scale)
    scores = torch.matmul(w_scaled.unsqueeze(-2), hl).squeeze(-2)

    def stable_select(values, budget):
        if len(values) <= budget:
            return list(range(len(values)))
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        return sorted(order[:budget])

    tie_scores = [1.0, 3.0, 3.0, 2.0, 3.0, 0.5]
    out["indexer_scores"] = {
        "heads": iheads,
        "dim": dim,
        "groups": groups,
        "q": flatten(q),
        "keys": flatten(keys),
        "raw_weights": flatten(raw_weights),
        "scaled_weights": flatten(w_scaled),
        "expected": flatten(scores),
        "selection_expectations": [
            {
                "budget": b,
                "scores": flatten(scores),
                "selected": stable_select(flatten(scores), b),
            }
            for b in (1, 2, 3, 6, 9)
        ]
        + [
            {
                "budget": b,
                "scores": tie_scores,
                "selected": stable_select(tie_scores, b),
            }
            for b in (1, 2, 3, 4)
        ],
    }

    # ---- MoE routing ----
    experts, used, hidden = 6, 2, 4
    logits = torch.tensor(randn(experts, scale=1.1), dtype=torch.float32)
    bias = torch.tensor(randn(experts, scale=0.8), dtype=torch.float32)
    scores = logits.sigmoid()
    choice = scores + bias
    idx = torch.topk(choice, used).indices.tolist()
    w = scores[idx]
    w = w / (w.sum() + 1e-20) * 2.5
    out["moe_route"] = {
        "experts": experts,
        "used": used,
        "scale": 2.5,
        "logits": flatten(logits),
        "bias": flatten(bias),
        "expected_sorted": sorted(
            [[int(i), float(v)] for i, v in zip(idx, w.tolist())]
        ),
    }

    # ---- Clamped SwiGLU ----
    limit = 1.5
    gate = torch.tensor(
        [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 0.2], dtype=torch.float32
    )
    up = torch.tensor([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 0.2], dtype=torch.float32)
    g_clamped = gate.clamp(min=None, max=limit)
    u_clamped = up.clamp(min=-limit, max=limit)
    expect = F.silu(g_clamped) * u_clamped
    out["swiglu"] = {
        "limit": limit,
        "gate": flatten(gate),
        "up": flatten(up),
        "expected": flatten(expect),
    }

    # ---- MLA absorption vs explicit expansion (float64) ----
    heads, nope, kv_lora, v_dim, positions = 3, 4, 5, 3, 6
    q = torch.tensor(randn(heads, nope, scale=0.8), dtype=torch.float64)
    kb = torch.tensor(randn(heads, kv_lora, nope, scale=0.6), dtype=torch.float64)
    vb = torch.tensor(randn(heads, v_dim, kv_lora, scale=0.6), dtype=torch.float64)
    latents = torch.tensor(randn(positions, kv_lora, scale=0.8), dtype=torch.float64)
    scale = nope**-0.5
    mla_cases = []
    for attended in ([0, 2, 5], [0, 1, 2, 3, 4, 5], [4], [0, 1]):
        expected = []
        for h in range(heads):
            # Explicit expansion: k_j = k_b_h^T latent_j, v_j = v_b_h^T latent_j
            k_exp = latents @ kb[h]  # [positions, nope]
            v_exp = latents @ vb[h].T  # [positions, v_dim]
            qh = q[h]
            scores = torch.stack([(qh * k_exp[j]).sum() for j in attended]) * scale
            probs = torch.softmax(scores, dim=0)
            out_h = sum(probs[j] * v_exp[pos] for j, pos in enumerate(attended))
            expected.append(out_h)
        # Absorbed computation in float64 must match explicit expansion.
        absorbed = []
        for h in range(heads):
            q_abs = kb[h] @ q[h]  # [kv_lora]
            scores = (
                torch.stack([(q_abs * latents[pos]).sum() for pos in attended]) * scale
            )
            probs = torch.softmax(scores, dim=0)
            agg = sum(probs[j] * latents[pos] for j, pos in enumerate(attended))
            absorbed.append(vb[h] @ agg)
        for h in range(heads):
            assert torch.allclose(expected[h], absorbed[h], atol=1e-10, rtol=1e-10)
        mla_cases.append(
            {
                "attended": attended,
                "expected": [flatten(e) for e in expected],
            }
        )
    out["mla_absorption"] = {
        "heads": heads,
        "nope": nope,
        "kv_lora": kv_lora,
        "v_dim": v_dim,
        "positions": positions,
        "scale": scale,
        "q": flatten(q),
        "k_b": flatten(kb),
        "v_b": flatten(vb),
        "latents": flatten(latents),
        "cases": mla_cases,
    }
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data = make()
    dest = os.path.join(here, "ops_goldens.json")
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("wrote", dest, "bytes", os.path.getsize(dest))


if __name__ == "__main__":
    main()
