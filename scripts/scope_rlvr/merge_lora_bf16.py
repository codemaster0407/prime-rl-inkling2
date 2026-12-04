"""Merge an Unsloth/PEFT LoRA adapter for Inkling 2 Mini (attention + 128 routed experts) into a BF16 export of
the release, giving a plain BF16 HF checkpoint that prime-rl can train (RL) and its vLLM plugin can serve.

Steps (from the prime-rl repo):
    uv run python tools/convert_inkling2_to_bf16.py <Inkling-2-Mini release dir> <base BF16 dir>
    uv run python scripts/scope_rlvr/merge_lora_bf16.py --base <base BF16 dir> --adapter <adapter dir> --out <out dir>

This builds the RL start model /workspace/models/Inkling-2-Mini-scope-narrated-v1 (base + the Scope SFT adapter
scope_train/outputs/lora_inkling2mini_scope_narrated_v1). The script of that name used for scope-all-lora-v1 was
never committed; this one was rebuilt on 2026-12-04 from its docstring in the session transcript
(scope_rl_v1_deliverable/claude_history/02) and from the bundle script it was based on.

Delta math and names are the ones from inkling_bundle/inkling_vllm_bundle/merged_model/merge_lora_into_inkling.py
(verified there against the trained PEFT forward with check_expert_orientation.py):
  linear:  dW = (alpha/r) * B @ A
  expert:  dW_e = (alpha/r) * B[:, :, e] @ A[e], A = (E, r, in), B = (out, r, E)   (PEFT rank-major)
  HF gate_up rows are [gate; up]; the checkpoint's w13 interleaves them (row 2i gate, 2i+1 up).
  wq_du <- q_proj.linear, wk_dv <- k_proj.linear, wv_dv <- v_proj.linear, wo_ud <- o_proj.linear,
  gate_attn <- o_proj.gate_proj, experts.w13 <- gate_up_proj (base_layer), experts.w2 <- down_proj.

Rounding: W + dW is computed in fp32 and rounded to BF16 stochastically (seed 0). The delta is ~0.3% of |W|, under
one BF16 step for many weights, so round-to-nearest would drop a large part of it; stochastic rounding keeps it
in expectation. The report gives, per tensor, the fraction applied (projection of the applied change on dW).
The original run merged 168 tensors (24 layers x 5 attention + 2 expert tensors), applied fraction min 0.9998.
"""

import argparse
import json
import os
import shutil
import time
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ATTN = {
    "wq_du": "self_attn.q_proj.linear",
    "wk_dv": "self_attn.k_proj.linear",
    "wv_dv": "self_attn.v_proj.linear",
    "wo_ud": "self_attn.o_proj.linear",
    "gate_attn": "self_attn.o_proj.gate_proj",
}
PRE = "base_model.model.model.language_model.layers."


def load_adapter(adapter_dir: str):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora"), cfg
    assert cfg["lora_B_layout"] == "rank_major", cfg.get("lora_B_layout")
    assert cfg["unsloth_fused_expert_lora"]["lora_A_layout"] == "grouped_by_expert"
    assert not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    assert all(k.startswith(PRE) for k in sd), [k for k in sd if not k.startswith(PRE)][:3]
    return sd, cfg["lora_alpha"] / cfg["r"], cfg["r"], cfg


def plan(sd: dict, num_layers: int) -> dict:
    """checkpoint tensor name -> (kind, adapter key stem)."""
    out = {}
    for layer in range(num_layers):
        a, c = f"{PRE}{layer}.", f"model.llm.layers.{layer}."
        for ck, hk in ATTN.items():
            out[f"{c}attn.{ck}.weight"] = ("linear", a + hk)
        out[f"{c}mlp.experts.w13_weight"] = ("gate_up", a + "mlp.experts.base_layer")
        out[f"{c}mlp.experts.w2_weight"] = ("down", a + "mlp.experts")
    used = {f"{stem}.lora_{ab}.weight" for _, stem in out.values() for ab in "AB"}
    missing_in_adapter = sorted(used - set(sd))
    assert not missing_in_adapter, f"expected adapter tensors not found: {missing_in_adapter[:5]}"
    unmerged = sorted(set(sd) - used)
    assert not unmerged, f"adapter tensors this script would not merge: {unmerged[:5]}"
    return out


def delta(sd: dict, kind: str, stem: str, scale: float, rank: int, device: str) -> torch.Tensor:
    A = sd[f"{stem}.lora_A.weight"].to(device, torch.float32)
    B = sd[f"{stem}.lora_B.weight"].to(device, torch.float32)
    if kind == "linear":
        return scale * (B @ A)
    num_experts = A.shape[0] // rank
    A3, B3 = A.reshape(num_experts, rank, A.shape[-1]), B.reshape(B.shape[0], rank, num_experts)
    d = scale * torch.einsum("o r e, e r i -> e o i", B3, A3)  # [E, out, in], HF layout
    if kind == "gate_up":  # HF rows [gate; up] -> checkpoint rows interleaved (2i gate, 2i+1 up)
        e, n, h = d.shape
        d = d.view(e, 2, n // 2, h).transpose(1, 2).reshape(e, n, h)
    return d


def round_bf16_stochastic(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device, generator=gen)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="BF16 export of the release (tools/convert_inkling2_to_bf16.py)")
    ap.add_argument("--adapter", required=True, help="Unsloth/PEFT adapter dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    sd, scale, rank, cfg = load_adapter(a.adapter)
    index = json.load(open(os.path.join(a.base, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    num_layers = 1 + max(int(k.split(".")[3]) for k in weight_map if k.startswith("model.llm.layers."))
    targets = plan(sd, num_layers)
    missing = sorted(set(targets) - set(weight_map))
    assert not missing, f"target tensors not in the base checkpoint: {missing[:5]}"
    print(f"adapter r={rank} alpha={cfg['lora_alpha']} scale={scale}; {len(targets)} tensors to merge over "
          f"{num_layers} layers", flush=True)
    gen = torch.Generator(device=a.device).manual_seed(a.seed)

    os.makedirs(a.out, exist_ok=False)
    by_shard = defaultdict(list)
    for name, shard in weight_map.items():
        by_shard[shard].append(name)
    report = {}
    for shard, names in sorted(by_shard.items()):
        out = {}
        with safe_open(os.path.join(a.base, shard), "pt") as f:
            meta = f.metadata() or {"format": "pt"}
            for name in names:
                w = f.get_tensor(name)
                if name in targets:
                    assert w.dtype == torch.bfloat16, (name, w.dtype)
                    kind, stem = targets[name]
                    d = delta(sd, kind, stem, scale, rank, a.device)
                    assert d.shape == w.shape, (name, tuple(d.shape), tuple(w.shape))
                    w32 = w.to(a.device, torch.float32)
                    new = round_bf16_stochastic(w32 + d, gen)
                    applied = (new.float() - w32).flatten() @ d.flatten() / d.flatten().norm() ** 2
                    report[name] = {
                        "delta_rel": round((d.norm() / w32.norm()).item(), 6),
                        "applied_frac": round(applied.item(), 4),
                    }
                    w = new.cpu()
                    del w32, d, new
                out[name] = w.contiguous()
        save_file(out, os.path.join(a.out, shard), metadata=meta)
        print(f"[merge] {shard}: {len(names)} tensors, {len(report)} merged so far, {time.time() - t0:.0f}s", flush=True)
        del out

    for item in os.listdir(a.base):  # side files: config, tokenizer, chat template, mtp.safetensors, index, ...
        if item in by_shard or item == "merge_report.json":
            continue
        src = os.path.join(a.base, item)
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, os.path.join(a.out, item))

    assert len(report) == len(targets), (len(report), len(targets))
    fracs = [r["applied_frac"] for r in report.values()]
    json.dump(
        {
            "base": os.path.abspath(a.base),
            "adapter": os.path.abspath(a.adapter),
            "lora_scale": scale,
            "rank": rank,
            "rounding": "fp32 add, stochastic round to bf16",
            "seed": a.seed,
            "tensors_merged": len(report),
            "applied_frac_mean": sum(fracs) / len(fracs),
            "applied_frac_min": min(fracs),
            "per_tensor": report,
        },
        open(os.path.join(a.out, "merge_report.json"), "w"),
        indent=1,
    )
    print(f"[done] {len(report)} tensors merged, applied_frac mean {sum(fracs) / len(fracs):.4f} min {min(fracs):.4f}"
          f" -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
