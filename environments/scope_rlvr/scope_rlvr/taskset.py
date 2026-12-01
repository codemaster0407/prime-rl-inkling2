"""scope-rlvr: single-turn RLVR on one Scope-a-thon app (no tools; the case documents are in the prompt).

Each task is one case. The prompt is the app's system prompt + the case documents (prompts.py); the model answers
once with the app's JSON; the reward runs the app's own finalize() and scorer against the answer key (reward.py).
The answer key is NOT stored in TaskData (which is written to traces.jsonl): the reward looks it up by case id.

TOML (see dev/examples/scope-rlvr/rl.toml):
  env.taskset.id = "scope-rlvr"
  env.taskset.app = "ag-intake-classifier"
  env.taskset.split = "train"            # train | dev | climb | holdout (holdout needs allow_holdout = true)
  env.taskset.ids_file = "keep.json"     # optional: only these ids (e.g. the pass-rate sweep's keep list)
  env.taskset.task.weights.pass_bonus = 0.5
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from scope_rlvr import prompts, system_deps
from scope_rlvr.apps import DEFAULT_WORKSPACE, Paths, load_app
from scope_rlvr.reward import RewardWeights, evaluate_reply
from scope_rlvr.splits import EXCLUDED_APPS, SATURATED_APPS, case_ids

logger = logging.getLogger(__name__)


class ScopeTaskConfig(vf.TaskConfig):
    weights: RewardWeights = RewardWeights()
    workspace: str = DEFAULT_WORKSPACE
    """Where the training bundle lives (needed again at scoring time to load the app and its answer key)."""


class ScopeTasksetConfig(vf.TasksetConfig):
    app: str = "ag-intake-classifier"
    """The app folder name under apps/."""
    split: Literal["train", "dev", "climb", "holdout"] = "train"
    ids_file: str | None = None
    """JSON list of case ids (or {"keep": [...]}) to restrict to, e.g. the pass-rate sweep's output."""
    exclude_ids: list[str] = []
    allow_holdout: bool = False
    """Must be true to load split = "holdout". Use it only in [[orchestrator.eval.source]]."""
    allow_saturated: bool = False
    """Allow apps already at 100% on holdout (their groups are nearly all-pass: no learning signal)."""
    skip_system_check: bool = False
    """Skip the check for pdftotext/pdfinfo/pdftoppm/tesseract (see scripts/scope_rlvr/install_system_deps.sh)."""
    task: ScopeTaskConfig = ScopeTaskConfig()


class ScopeTaskData(vf.TaskData):
    app: str
    case_id: str


class ScopeTask(vf.Task[ScopeTaskData, vf.State, ScopeTaskConfig]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    def _result(self, trace: vf.Trace):
        app = load_app(self.data.app, str(Paths(Path(self.config.workspace)).apps_root))
        return evaluate_reply(app, self.data.case_id, trace.last_reply, trace.is_truncated, self.config.weights)

    @vf.metric
    async def scope(self, trace: vf.Trace) -> dict[str, float]:
        return self._result(trace).metrics()

    @vf.reward(weight=1.0)
    async def scope_reward(self, trace: vf.Trace) -> float:
        return self._result(trace).reward


class ScopeTaskset(vf.Taskset[ScopeTask, ScopeTasksetConfig]):
    def load(self) -> list[ScopeTask]:
        c = self.config
        if not c.skip_system_check:
            system_deps.check()
        c.task.weights.check()
        if c.app in EXCLUDED_APPS:
            raise ValueError(f"{c.app} is excluded: {EXCLUDED_APPS[c.app]}")
        if c.app in SATURATED_APPS and not c.allow_saturated:
            raise ValueError(f"{c.app} is already at 100% on holdout; set allow_saturated = true to use it anyway")
        if c.split == "holdout" and not c.allow_holdout:
            raise ValueError('split = "holdout" is the final test; set allow_holdout = true, in an eval source only')

        paths = Paths(Path(c.task.workspace))
        app = load_app(c.app, str(paths.apps_root))
        ids = case_ids(app.dir, c.split, paths.splits_dir, paths.sft_val)
        if c.ids_file:
            wanted = json.loads(Path(c.ids_file).read_text())
            wanted = set(wanted["keep"] if isinstance(wanted, dict) else wanted)
            unknown = wanted - set(ids)
            if unknown:
                raise ValueError(f"ids_file has ids outside split {c.split!r}: {sorted(unknown)[:10]}")
            ids = [i for i in ids if i in wanted]
        ids = [i for i in ids if i not in set(c.exclude_ids)]
        if not ids:
            raise ValueError(f"no cases for {c.app} split {c.split!r}")

        system = prompts.system_prompt(app.instructions)
        bundles = paths.bundles_for(c.split)
        tasks = []
        for cid in ids:
            bundle = prompts.load_bundle(bundles, c.app, cid)
            tasks.append(
                ScopeTask(
                    ScopeTaskData(
                        id=f"{c.app}#{cid}",
                        name=f"{c.app}#{cid}",
                        prompt=prompts.user_prompt(app.user_prompt(app.cases[cid]), bundle),
                        system_prompt=system,
                        app=c.app,
                        case_id=cid,
                    ),
                    c.task,
                )
            )
        logger.info("scope-rlvr: %s split=%s -> %d cases", c.app, c.split, len(tasks))
        return tasks
