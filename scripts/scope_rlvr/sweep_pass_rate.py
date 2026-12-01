"""Pass-rate sweep (difficulty filter): sample each climb case N times at temperature 1 with the SFT model and keep
the cases it sometimes passes and sometimes fails. Cases it always passes (likely, since SFT trained on climb) or
always fails give GRPO groups with zero advantage.

Needs an OpenAI-compatible server with the merged Scope model, e.g. on the GPU machine:
  MERGED=/workspace/models/Inkling-2-Mini-scope-narrated-v1 bash start_server_merged.sh

  python scripts/scope_rlvr/sweep_pass_rate.py --app ag-intake-classifier --n 8 --out sweeps/ag-intake-classifier
  python scripts/scope_rlvr/sweep_pass_rate.py --app ag-intake-classifier --dry-run    # print one prompt, no server

Writes <out>/samples.jsonl (one line per sample: case, reward, pass, failure; no answer key) and <out>/keep.json
({"keep": [...ids with 0 < pass rate < 1], "pass_rate": {id: rate}}). Point the taskset at it with
  env.taskset.ids_file = "<out>/keep.json"
Reruns skip samples already in samples.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path

from scope_rlvr import prompts, system_deps
from scope_rlvr.apps import DEFAULT_WORKSPACE, Paths, load_app
from scope_rlvr.reward import RewardWeights, evaluate_reply
from scope_rlvr.splits import case_ids


def build_messages(app, paths: Paths, cid: str) -> list[dict]:
    bundle = prompts.load_bundle(paths.climb_bundles, app.name, cid)
    return [
        {"role": "system", "content": prompts.system_prompt(app.instructions)},
        {"role": "user", "content": prompts.user_prompt(app.user_prompt(app.cases[cid]), bundle)},
    ]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--split", default="train", choices=("train", "dev", "climb"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL", "Inkling-2-Mini"))
    ap.add_argument(
        "--key-file", default=None, help="default: <workspace>/inkling_bundle/inkling_vllm_bundle/vllm_api_key.txt"
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="decode under the app's answer schema (structured_outputs), as the held-out runs and the RL overlays "
        "do (default: on). --no-schema measures free-form output.",
    )
    a = ap.parse_args()
    system_deps.check()

    paths = Paths(Path(a.workspace))
    app = load_app(a.app, str(paths.apps_root))
    ids = case_ids(app.dir, a.split, paths.splits_dir, paths.sft_val)
    if a.dry_run:
        msgs = build_messages(app, paths, ids[0])
        print(f"{len(ids)} cases in {a.split}. First case {ids[0]}:\n")
        for m in msgs:
            print(f"----- {m['role']} ({len(m['content'])} chars) -----\n{m['content']}\n")
        return
    if a.out is None:
        ap.error("--out is required unless --dry-run")

    from openai import AsyncOpenAI

    key_file = Path(a.key_file or paths.workspace / "inkling_bundle/inkling_vllm_bundle/vllm_api_key.txt")
    client = AsyncOpenAI(
        base_url=a.base_url, api_key=key_file.read_text().strip() or "EMPTY", timeout=900
    )  # empty: keyless server
    w = RewardWeights()
    a.out.mkdir(parents=True, exist_ok=True)
    samples_path = a.out / "samples.jsonl"
    done = defaultdict(int)
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            done[json.loads(line)["case"]] += 1
    jobs = [(cid, k) for cid in ids for k in range(done[cid], a.n)]
    print(f"{a.app}: {len(ids)} cases x {a.n} samples, {len(jobs)} to run")
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    extra_body = {"chat_template_kwargs": {"reasoning_effort": "none"}}
    if a.schema:
        from scope_rlvr.schema import structured_outputs

        extra_body["structured_outputs"] = structured_outputs(app)
    print(f"schema-constrained decoding: {'on' if a.schema else 'off'}")

    async def one(cid: str, k: int) -> None:
        async with sem:
            resp = await client.chat.completions.create(
                model=a.model,
                messages=build_messages(app, paths, cid),
                temperature=a.temperature,
                max_tokens=a.max_tokens,
                extra_body=extra_body,
            )
        choice = resp.choices[0]
        r = evaluate_reply(app, cid, choice.message.content, choice.finish_reason == "length", w)
        rec = {
            "case": cid,
            "k": k,
            "reward": r.reward,
            "pass": r.passed,
            "score": r.score,
            "critical": r.critical,
            "failure": r.failure,
            "error": r.error,
            "completion_tokens": resp.usage.completion_tokens,
        }
        async with lock:
            with samples_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    await asyncio.gather(*(one(c, k) for c, k in jobs))

    by_case = defaultdict(list)
    for line in samples_path.read_text().splitlines():
        rec = json.loads(line)
        by_case[rec["case"]].append(rec)
    rate = {c: sum(r["pass"] for r in v) / len(v) for c, v in sorted(by_case.items())}
    keep = [c for c, p in rate.items() if 0 < p < 1]
    fail_rate = sum(r["failure"] is not None for v in by_case.values() for r in v) / max(
        1, sum(map(len, by_case.values()))
    )
    (a.out / "keep.json").write_text(
        json.dumps(
            {"app": a.app, "split": a.split, "n": a.n, "schema": a.schema, "keep": keep, "pass_rate": rate}, indent=1
        )
    )
    print(
        f"always pass {sum(p == 1 for p in rate.values())}, always fail {sum(p == 0 for p in rate.values())}, "
        f"mixed (kept) {len(keep)} / {len(rate)}; failed-run rate {fail_rate:.1%} -> {a.out / 'keep.json'}"
    )


if __name__ == "__main__":
    asyncio.run(main())
