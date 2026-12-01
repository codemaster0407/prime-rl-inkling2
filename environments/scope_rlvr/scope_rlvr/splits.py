"""Which case ids go into which split.

  train    climb ids minus dropped/excluded/set-aside ids (disputed labels) minus the dev ids
  dev      the climb ids that were the Scope adapter's SFT validation rows (~8% per app). The adapter never trained
           on them, so dev reward measures generalisation, not memorisation.
  climb    train + dev (for the pass-rate sweep)
  holdout  the current held-out ids: the final test. Never train on these.

The climb/holdout reading of split.json is the holdout package's own tools/splits.py (some apps have nested or
renamed keys), imported from its file rather than copied.
"""

from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path

SPLITS = ("train", "dev", "climb", "holdout")

# Apps not to train on, with the reason.
EXCLUDED_APPS = {"pos-rate-mismatch": "its answer key is wrong"}
# Apps already at 100% strict pass on holdout: little to learn, the groups would be all-pass.
SATURATED_APPS = {"claim-validation", "hitl-guardian", "primary-dx-check", "timely-filing"}


@lru_cache(maxsize=None)
def _upstream(splits_dir: str):
    spec = importlib.util.spec_from_file_location("scope_upstream_splits", Path(splits_dir) / "splits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def _sft_val_ids(sft_val: str, app: str) -> frozenset[str]:
    ids = set()
    for line in Path(sft_val).read_text().splitlines():
        row = json.loads(line)
        if row["task"] == f"scope/{app}":
            ids.add(row["meta"]["case"])
    return frozenset(ids)


def case_ids(app_dir: Path, split: str, splits_dir: Path, sft_val: Path) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    up = _upstream(str(splits_dir))
    if split == "holdout":
        return list(up.holdout_ids(app_dir))
    climb, held = up.climb_and_held(app_dir)
    assert not set(climb) & set(held), "climb and holdout overlap"
    if split == "climb":
        return list(climb)
    dev = _sft_val_ids(str(sft_val), app_dir.name)
    if split == "dev":
        return [i for i in climb if i in dev]
    return [i for i in climb if i not in dev]
