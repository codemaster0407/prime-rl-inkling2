"""Paths and in-process loading of one locked Scope-a-thon app.

Every app under <apps_root>/<app>/ is a Python package (<pkg>/ with __main__.py) with the same layout:
  <pkg>/agent.py     INSTRUCTIONS (system prompt) and user_prompt(case)
  <pkg>/schema.py    OutputModel: the JSON the model must return
  <pkg>/finalize.py  finalize(output, case) -> the answer form (deadlines etc. are computed here by code)
  <pkg>/evaluate.py  score(pred, gold) -> {score, pass, critical, fields}
  <pkg>/data.py      load_cases / load_gold
The app code is used unchanged, so the reward is exactly the app's own scoring.
Verified for ag-intake-classifier only; check another app with scripts/scope_rlvr/check_scorer.py before training on it.
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# The bundle lives at /workspace on the GPU machine. Set SCOPE_WORKSPACE to run elsewhere (e.g. a local copy).
DEFAULT_WORKSPACE = os.environ.get("SCOPE_WORKSPACE", "/workspace")


EXCLUDED_APPS = {"pos-rate-mismatch": "its answer key is wrong"}
# Apps already at 100% strict pass on holdout: little to learn, the groups would be all-pass.
SATURATED_APPS = {"claim-validation", "hitl-guardian", "primary-dx-check", "timely-filing"}



@dataclass(frozen=True)
class Paths:
    workspace: Path

    @property
    def apps_root(self) -> Path:
        return self.workspace / "drive_download3/extracted/scope-a-thon-sft-gpt61sol/apps"

    @property
    def climb_bundles(self) -> Path:
        # Built by scripts/scope_rlvr/build_climb_bundles.sh (same builder as the official holdout bundles).
        return self.workspace / "scope_rl/no_tools_bundles/climb"

    @property
    def holdout_bundles(self) -> Path:
        return self.workspace / "data_download4/extracted/scope-a-thon-holdout-eval/inputs/no_tools_bundles"

    @property
    def splits_dir(self) -> Path:
        # tools/splits.py of the holdout package: the reference reading of each app's split.json.
        return self.workspace / "data_download4/extracted/scope-a-thon-holdout-eval/tools"

    @property
    def sft_val(self) -> Path:
        # The Scope adapter's SFT validation rows: climb cases the adapter never trained on.
        return self.workspace / "scope_sft/data_inkling_narrated/val.jsonl"

    def bundles_for(self, split: str) -> Path:
        return self.holdout_bundles if split == "holdout" else self.climb_bundles

class App:
    def __init__(self, name: str, apps_root: Path):


        '''
        apps_root : Path = Path("/workspace/drive_download3/extracted/scope-a-thon-sft-gpt61sol/apps")
        '''

        self.name = name
        self.dir = apps_root / name
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no app folder {self.dir}")
        self.pkg = next(p.name for p in self.dir.iterdir() if (p / "__main__.py").exists())
        if str(self.dir) not in sys.path:
            sys.path.insert(0, str(self.dir))

        def mod(sub: str):
            return importlib.import_module(f"{self.pkg}.{sub}")

        agent, data = mod("agent"), mod("data")
        self.evaluate = mod("evaluate")


        # Where the system prompt and user prompt live differs by app: INSTRUCTIONS or load_instructions()
        # (appeal-letter-composer, cdi-gaps, p2p-review-router); agent.user_prompt or finalize.user_prompt
        # (primary-dx-check, records-request-packet, um-denial-precheck). Checked against the SFT rows' system/user
        # messages for all 27 apps that have teacher rows: identical.
        self.instructions: str = (
            agent.INSTRUCTIONS if hasattr(agent, "INSTRUCTIONS") else agent.load_instructions()
        )
        self.user_prompt = getattr(agent, "user_prompt", None) or mod("finalize").user_prompt

        self.output_model = mod("schema").OutputModel
        self.finalize = mod("finalize").finalize
        self.cases = data.load_cases(self.dir / "data")
        self._gold = data.load_gold(self.dir / "data")

    def gold(self, case_id: str) -> dict:
        """The answer key. Used only inside the reward; never put into a prompt or TaskData."""
        return self._gold[case_id]

    def score(self, pred: dict, gold: dict) -> dict:
        return self.evaluate.score(pred, gold)


@lru_cache(maxsize=None)
def load_app(name: str, apps_root: str) -> App:
    return App(name, Path(apps_root))
