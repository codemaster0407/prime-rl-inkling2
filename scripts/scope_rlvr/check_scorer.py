"""Sanity-check an app's reward before training on it. No model or GPU needed.

  python scripts/scope_rlvr/check_scorer.py --app ag-intake-classifier [--workspace /workspace]

Checks, over every climb + holdout case:
  1. gold scored against itself: score 1.0, pass, not critical
  2. empty prediction {}: score near 0, no pass (prints any field that still gets credit)
  3. broken replies ("" / prose / truncated): reward 0 (raw = failure_reward)
  4. the SFT teacher's final JSON answers (passing runs, climb cases), run through the full parse -> finalize ->
     score path: should pass (checks the whole reward end to end)
  5. hacking probe on recall-only apps: the teacher answer plus citations of every line of every document.
     Recall credit stays the same; the extra-citation penalty should lower the reward.
  6. teacher answers get no extra-citation penalty (the allowance covers legitimate citing)
Exit code 1 if a check that must hold fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scope_rlvr import system_deps
from scope_rlvr.apps import DEFAULT_WORKSPACE, Paths, load_app
from scope_rlvr.reward import RECALL_ONLY_EVIDENCE, RewardWeights, evaluate_reply
from scope_rlvr.splits import case_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    a = ap.parse_args()
    system_deps.check()
    paths = Paths(Path(a.workspace))
    app = load_app(a.app, str(paths.apps_root))
    w = RewardWeights()
    w.check()
    climb = case_ids(app.dir, "climb", paths.splits_dir, paths.sft_val)
    held = case_ids(app.dir, "holdout", paths.splits_dir, paths.sft_val)
    dev = case_ids(app.dir, "dev", paths.splits_dir, paths.sft_val)
    print(f"{a.app}: climb {len(climb)} (train {len(climb) - len(dev)}, dev {len(dev)}), holdout {len(held)}")
    ok = True

    # 1 + 2
    bad_gold, empty_credit, empty_pass = [], {}, 0
    for cid in climb + held:
        gold = app.gold(cid)
        s = app.score(gold, gold)
        if not (s["score"] == 1.0 and s["pass"] and not s["critical"]):
            bad_gold.append((cid, s["score"], s["pass"], s["critical"]))
        e = app.score({}, gold)
        empty_pass += bool(e["pass"])
        for name, f in e["fields"].items():
            if isinstance(f, dict) and f.get("match"):
                empty_credit[name] = empty_credit.get(name, 0) + 1
    n = len(climb + held)
    print(f"[1] gold vs gold: {n - len(bad_gold)}/{n} perfect" + (f"  NOT perfect: {bad_gold[:5]}" if bad_gold else ""))
    ok &= not bad_gold
    print(f"[2] empty prediction: passes {empty_pass}/{n}; fields still credited: {empty_credit or 'none'}")
    ok &= empty_pass == 0

    # 3
    cid = climb[0]
    broken = {
        "empty": evaluate_reply(app, cid, "", False, w),
        "prose": evaluate_reply(app, cid, "I think this is an appeal.", False, w),
        "truncated": evaluate_reply(app, cid, '{"request_type": "L1 Ap', True, w),
    }
    for k, r in broken.items():
        print(f"[3] {k:9s} -> reward {r.reward} failure={r.failure}")
        ok &= r.reward == 0.0 and r.raw_reward == w.failure_reward

    # 4 + 5
    rows = []
    for split_file in ("train.jsonl", "val.jsonl"):
        for line in (paths.sft_val.parent / split_file).read_text().splitlines():
            row = json.loads(line)
            if row["task"] == f"scope/{a.app}":
                rows.append((row["meta"]["case"], row["messages"][-1]["content"]))
    results = [(c, evaluate_reply(app, c, reply, False, w)) for c, reply in rows]
    passed = sum(r.passed for _, r in results)
    fails = [(c, r.failure, r.error) for c, r in results if r.failure]
    print(f"[4] teacher answers: {passed}/{len(results)} pass, mean reward "
          f"{sum(r.reward for _, r in results) / max(1, len(results)):.3f}, failures {len(fails)}")
    for f in fails[:5]:
        print("    ", f)
    ok &= passed >= 0.9 * len(results) and not fails
    penalised = [(c, r.extra_cites) for c, r in results if r.extra_cite_penalty > 0]
    print(f"[6] teacher answers with an extra-citation penalty: {len(penalised)}/{len(results)} {penalised[:5]}")
    ok &= not penalised

    if a.app in RECALL_ONLY_EVIDENCE and rows:
        c, reply = rows[0]
        obj = json.loads(reply)
        # Cite every line of every document, under the names the model sees (faxes are document_1.pdf ...).
        from importlib import import_module

        names = import_module(f"{app.pkg}.documents").DocumentNames(app.cases[c])
        docs = app.cases[c].documents()
        lines = [
            {"document": shown, "start_line": key, "end_line": key}
            for shown, real in names.shown().items()
            for raw in docs[real].read_text().splitlines()
            if "\t" in raw
            for key in [raw.split("\t", 1)[0]]
        ]
        obj["evidence_cites"] = obj["evidence_cites"] + lines
        base = evaluate_reply(app, c, reply, False, w)
        hack = evaluate_reply(app, c, json.dumps(obj), False, w)
        print(f"[5] cite-everything probe on {c}: +{len(lines)} cites | reward {base.reward:.3f} -> {hack.reward:.3f} "
              f"(score {base.score} -> {hack.score}, unmatched {base.extra_cites} -> {hack.extra_cites}, penalty {hack.extra_cite_penalty:.2f}, failure={hack.failure})")
        ok &= hack.failure is not None or hack.reward < base.reward

    print("OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
