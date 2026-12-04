"""Turn a pass-rate sweep (dev/examples/scope-harness/sweep/eval.toml) into the ids_file rl.toml trains on.

Reads every episode of the sweep's trace stream, groups them by case ("<app>#<case>"), and keeps the cases that can give
GRPO a learning signal. GRPO's advantage is reward - group mean, so a case teaches nothing only when its rollouts all
get the same reward. --criterion reward (default) keeps every case whose rewards spread by more than --min-reward-range
(max - min), which includes always-pass cases with imperfect scores and always-fail cases with partial credit;
--criterion pass keeps only 0 < pass rate < 1 (a smaller set).
Errored episodes (provider/env errors) are not counted as fails; a case needs --min-rollouts clean ones to be judged.

    uv run python dev/examples/scope-harness/sweep/keep_ids.py outputs/scope-harness-sweep-train \
        --out dev/examples/scope-harness/sweep/harness_keep.json
"""

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import zstandard


def episodes(run_dir: Path):
    stream = run_dir / "monitors/file/traces/stream"
    for chunk in sorted(stream.iterdir()):
        if chunk.suffix == ".zst":
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(chunk.open("rb")), encoding="utf-8")
        elif chunk.suffix == ".jsonl":
            reader = chunk.open(encoding="utf-8")
        else:
            continue
        with reader:
            for line in reader:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-rollouts", type=int, default=6, help="clean rollouts a case needs to be judged")
    ap.add_argument("--criterion", choices=["reward", "pass"], default="reward")
    ap.add_argument("--min-reward-range", type=float, default=0.02,
                    help="criterion reward: keep a case when max - min of its rewards exceeds this (0..1 scale)")
    a = ap.parse_args()

    passes: dict[str, list[float]] = defaultdict(list)
    rewards: dict[str, list[float]] = defaultdict(list)
    errored: dict[str, int] = defaultdict(int)
    for ep in episodes(a.run_dir):
        for trace in ep["traces"]:
            cid = trace["task"]["data"]["id"]
            if trace.get("has_error") or not trace.get("ok", True) or "pass" not in (trace.get("metrics") or {}):
                errored[cid] += 1
                continue
            passes[cid].append(float(trace["metrics"]["pass"]))
            rewards[cid].append(float(trace["reward"]))

    stats = {}
    for cid in sorted(set(passes) | set(errored)):
        p = passes.get(cid, [])
        stats[cid] = {
            "n": len(p),
            "errored": errored.get(cid, 0),
            "pass_rate": sum(p) / len(p) if p else None,
            "reward_mean": sum(rewards[cid]) / len(p) if p else None,
            "reward_range": max(rewards[cid]) - min(rewards[cid]) if p else None,
        }
    judged = {c: s for c, s in stats.items() if s["n"] >= a.min_rollouts}
    pass_mixed = {c for c, s in judged.items() if 0 < s["pass_rate"] < 1}
    spread = {c for c, s in judged.items() if s["reward_range"] > a.min_reward_range}
    keep = sorted(spread if a.criterion == "reward" else pass_mixed)
    all_pass = sum(1 for s in judged.values() if s["pass_rate"] == 1)
    all_fail = sum(1 for s in judged.values() if s["pass_rate"] == 0)

    per_app: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for c in judged:
        per_app[c.split("#")[0]][1] += 1
    for c in keep:
        per_app[c.split("#")[0]][0] += 1

    a.out.write_text(json.dumps(keep, indent=1) + "\n")
    a.out.with_suffix(".stats.json").write_text(json.dumps(
        {"run_dir": str(a.run_dir), "min_rollouts": a.min_rollouts, "criterion": a.criterion,
         "min_reward_range": a.min_reward_range, "cases": stats}, indent=1) + "\n")

    rollouts = sum(s["n"] for s in stats.values())
    print(f"cases seen {len(stats)}, judged {len(judged)} (>= {a.min_rollouts} clean rollouts), "
          f"rollouts {rollouts}, errored {sum(errored.values())}")
    print(f"overall rollout pass rate {sum(sum(p) for p in passes.values()) / max(rollouts, 1):.3f}")
    print(f"0 < pass < 1: {len(pass_mixed)} | reward range > {a.min_reward_range}: {len(spread)} | "
          f"all pass: {all_pass} (of which spread: {sum(1 for c in spread if judged[c]['pass_rate'] == 1)}) | "
          f"all fail: {all_fail} (of which spread: {sum(1 for c in spread if judged[c]['pass_rate'] == 0)}) | "
          f"not judged: {len(stats) - len(judged)}")
    print(f"KEEP ({a.criterion}): {len(keep)} cases -> at 16 cases/step one epoch is {len(keep) / 16:.0f} steps")
    print("per app (kept / judged):")
    for app, (k, n) in sorted(per_app.items()):
        print(f"  {app:34s} {k:4d} / {n:4d}")
    print(f"-> {a.out} (+ {a.out.with_suffix('.stats.json').name})")


if __name__ == "__main__":
    main()
