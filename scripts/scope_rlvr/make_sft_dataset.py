"""Convert the Scope SFT rows into a folder prime-rl's SFT loader (datasets.load_dataset) can read.

The original rows (workspace/scope_sft/data_inkling_narrated/{train,val}.jsonl) mix 28 apps whose tool schemas and
tool-call arguments have different shapes, so pyarrow cannot build one table from them (it fails partway through).
prime-rl accepts both as JSON strings (trainer/sft/data.py: `tools` may be a JSON string; tool-call arguments are
deserialized), so they are written as strings. `meta` and `chat_template_kwargs` are dropped: thinking-off comes from
[renderer] reasoning_effort = "none" in sft.toml.

  python scripts/scope_rlvr/make_sft_dataset.py            # -> <workspace>/scope_rl/sft_prime/{train,validation}.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scope_rlvr.apps import DEFAULT_WORKSPACE


def convert(row: dict) -> dict:
    messages = []
    for m in row["messages"]:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = {**c, "function": dict(c["function"])}
                if not isinstance(c["function"].get("arguments"), str):
                    c["function"]["arguments"] = json.dumps(c["function"].get("arguments") or {})
                calls.append(c)
            m["tool_calls"] = calls
        if m.get("content") is not None and not isinstance(m["content"], str):
            m["content"] = json.dumps(m["content"])
        messages.append(m)
    return {"id": row["id"], "task": row["task"], "messages": messages, "tools": json.dumps(row.get("tools") or [])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    a = ap.parse_args()
    ws = Path(a.workspace)
    src, out = ws / "scope_sft/data_inkling_narrated", ws / "scope_rl/sft_prime"
    out.mkdir(parents=True, exist_ok=True)
    for name, dest in (("train", "train"), ("val", "validation")):
        rows = [convert(json.loads(line)) for line in (src / f"{name}.jsonl").read_text().splitlines()]
        (out / f"{dest}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{dest}: {len(rows)} rows -> {out / f'{dest}.jsonl'}")


if __name__ == "__main__":
    main()
