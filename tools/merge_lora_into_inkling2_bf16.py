"""Merge the Unsloth/PEFT Scope LoRA adapter (attention + 128 routed experts) into a BF16 Inkling-2-Mini checkpoint.

The BF16 base comes from tools/convert_inkling2_to_bf16.py. This is the BF16 counterpart of
workspace/inkling_bundle/inkling_vllm_bundle/merged_model/merge_lora_into_inkling.py, which merges into the
NVFP4/MXFP8 release. The delta math, name map and gate/up row order are copied from that script (verified there
against the trained PEFT forward with check_expert_orientation.py):

  linear:   dW = (alpha/r) * B @ A
  expert e: dW_e = (alpha/r) * B[:, :, e] @ A[e]   with A=(E,r,in), B=(out,r,E) reshapes (PEFT rank_major),
            HF layout [E, out, in]; HF gate_up rows = [gate; up], checkpoint w13 rows interleave gate/up.

Every merged tensor is BF16 here (experts included), so W_new = stochastic_round_bf16(W + dW). Round-to-nearest would
drop most of the adapter: dW is ~0.3% of |W|, below one bf16 step for most weights. Stochastic rounding keeps
E[W_new] = W + dW. The seed is fixed (0), so reruns give identical bytes.

Usage (from the prime-rl repo):
    uv run python tools/merge_lora_into_inkling2_bf16.py \\
        --base /workspace/models/Inkling-2-Mini-BF16 \\
        --adapter /workspace/scope_train/outputs/lora_inkling2mini_scope_narrated_v1 \\
        --out /workspace/models/Inkling-2-Mini-scope-bf16

Writes the merged model-00001-of-00001.safetensors and merge_report.json; every other base file is copied.
"""

import argparse
import json
import os
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WEIGHTS = "model-00001-of-00001.safetensors"
ATTN = {
    "wq_du": "self_attn.q_proj.linear",
    "wk_dv": "self_attn.k_proj.linear",
    "wv_dv": "self_attn.v_proj.linear",
    "wo_ud": "self_attn.o_proj.linear",
    "gate_attn": "self_attn.o_proj.gate_proj",
}


def load_adapter(path):
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora")
    assert cfg["lora_B_layout"] == "rank_major"
    assert cfg["unsloth_fused_expert_lora"]["lora_A_layout"] == "grouped_by_expert"
    assert not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    pre = "base_model.model.model.language_model.layers."
    assert all(k.startswith(pre) for k in sd), [k for k in sd if not k.startswith(pre)][:3]
    return sd, cfg["lora_alpha"] / cfg["r"], cfg["r"], pre


def lin_delta(sd, key, scale, dev):
    A = sd[key + ".lora_A.weight"].to(dev, torch.float32)
    B = sd[key + ".lora_B.weight"].to(dev, torch.float32)
    return scale * (B @ A)


def expert_delta(sd, key, scale, r, dev, E=128):
    A = sd[key + ".lora_A.weight"].to(dev, torch.float32)
    B = sd[key + ".lora_B.weight"].to(dev, torch.float32)
    A3, B3 = A.reshape(E, r, A.shape[-1]), B.reshape(B.shape[0], r, E)
    return scale * torch.einsum("o r e, e r i -> e o i", B3, A3)  # [E, out, in]


def hf_gate_up_to_ckpt(D):  # [E, 2I, H] (gate;up) -> checkpoint interleaved rows
    E_, N, H = D.shape
    return D.view(E_, 2, N // 2, H).transpose(1, 2).reshape(E_, N, H)


def bf16_sr(x, gen):  # fp32 -> bf16, unbiased (add random low 16 bits, truncate)
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, device=x.device, generator=gen, dtype=torch.int32)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def merge_one(W, D, gen, dev):
    """Return (merged bf16 tensor on cpu, stats)."""
    assert W.dtype == torch.bfloat16, W.dtype
    assert D.shape == W.shape, (D.shape, W.shape)
    W32 = W.to(dev, torch.float32)
    Wn = bf16_sr(W32 + D, gen)
    applied = (Wn.float() - W32).flatten()
    d = D.flatten()
    st = dict(
        delta_rel=round((D.norm() / W32.norm()).item(), 6),
        cos_applied_vs_intended=round(torch.nn.functional.cosine_similarity(applied, d, 0).item(), 4),
        applied_proj=round((applied @ d / d.norm() ** 2).item(), 4),
        changed=round((applied != 0).float().mean().item(), 4),
    )
    return Wn.cpu(), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/workspace/models/Inkling-2-Mini-BF16")
    ap.add_argument("--adapter", default="/workspace/scope_train/outputs/lora_inkling2mini_scope_narrated_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = a.device
    assert os.path.abspath(a.out) != os.path.abspath(a.base), "--out must differ from --base"
    assert not os.path.exists(os.path.join(a.base, "hf_quant_config.json")), "--base must be the BF16 conversion"

    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    f = safe_open(os.path.join(a.base, WEIGHTS), "pt", device="cpu")
    keys = list(f.keys())
    nl = 1 + max(int(k.split("model.llm.layers.")[1].split(".")[0]) for k in keys if k.startswith("model.llm.layers."))
    sd, scale, r, pre = load_adapter(a.adapter)
    print(f"base {a.base}: {len(keys)} tensors, {nl} layers | adapter {a.adapter}: {len(sd)} tensors, scale {scale}")

    t0 = time.time()
    out = {k: f.get_tensor(k) for k in keys}
    used, touched, stats = set(), set(), {}
    for L in range(nl):
        ap_, cp, st = f"{pre}{L}.", f"model.llm.layers.{L}.", {}
        for ck, hk in ATTN.items():
            key, name = ap_ + hk, cp + f"attn.{ck}.weight"
            out[name], st[ck] = merge_one(out[name], lin_delta(sd, key, scale, dev), gen, dev)
            used |= {key + ".lora_A.weight", key + ".lora_B.weight"}
            touched.add(name)
        ep = cp + "mlp.experts."
        for n, hk, conv in (
            ("w13", ap_ + "mlp.experts.base_layer", hf_gate_up_to_ckpt),
            ("w2", ap_ + "mlp.experts", lambda d: d),
        ):
            name = ep + f"{n}_weight"
            out[name], st[n] = merge_one(out[name], conv(expert_delta(sd, hk, scale, r, dev)), gen, dev)
            used |= {hk + ".lora_A.weight", hk + ".lora_B.weight"}
            touched.add(name)
        stats[L] = st
        print(L, json.dumps(st), f"{time.time() - t0:.0f}s", flush=True)
    missing = set(sd) - used
    assert not missing, f"adapter tensors not merged: {sorted(missing)[:5]}"
    assert len(touched) == nl * (len(ATTN) + 2)

    os.makedirs(a.out, exist_ok=True)
    for fn in os.listdir(a.base):  # copy everything except the main weights (small files + mtp.safetensors)
        if fn == WEIGHTS:
            continue
        src, dst = os.path.join(a.base, fn), os.path.join(a.out, fn)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    save_file(out, os.path.join(a.out, WEIGHTS), metadata={"format": "pt"})
    json.dump(
        {
            "base": a.base,
            "adapter": a.adapter,
            "lora_scale": scale,
            "rounding": "stochastic bf16",
            "seed": 0,
            "per_layer": stats,
        },
        open(os.path.join(a.out, "merge_report.json"), "w"),
        indent=1,
    )
    print("wrote", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
