"""scope-harness: multi-turn RL on the Scope-a-thon apps with their locked tools.

One task is one case, set up the way the apps are evaluated (workspace/scope_sft/eval/run_app.py, NARRATE=1, tools on):

  system  NARRATION + the app's INSTRUCTIONS            (no "No tools are available" line, no schema in the prompt)
  user    the app's user_prompt(case)                    (no documents pasted: the model reads them with its tools)
  tools   the app's build_tools(case), served unchanged by scope_harness.toolset (one MCP server per rollout)
  loop    the null harness: model turn -> tool calls -> tool results -> ... until a reply without tool calls
  reward  that final reply, scored by scope_rlvr.reward.evaluate_reply (the app's finalize() + evaluate.score())

This is the same prompt, tool set and message shape as the SFT rows (scope_sft/data_inkling_narrated), so RL improves
the policy the model is actually deployed with, not the single-turn no-tools task of scope-rlvr.

The answer key is never put in TaskData (written to traces): the reward looks it up by case id.

TOML (see dev/examples/scope-harness/rl.toml):
  env.taskset.id = "scope-harness"
  env.taskset.app = "all"                 # one app, a list of apps, or "all" (every trainable app)
  env.taskset.split = "train"             # train | dev | climb | holdout (holdout needs allow_holdout = true)
  env.taskset.task.max_turns = 16
  env.agent.harness.id = "null"           # the plain chat loop; it supports MCP tools
"""

from __future__ import annotations

import json
import logging
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from scope_harness.toolset import ScopeToolset
from scope_rlvr import system_deps
from scope_rlvr.apps import DEFAULT_WORKSPACE, Paths, load_app
from scope_rlvr.prompts import NARRATION
from scope_rlvr.reward import Result, RewardWeights, evaluate_reply
from scope_rlvr.splits import EXCLUDED_APPS, SATURATED_APPS, case_ids

logger = logging.getLogger(__name__)

# Tool results that report a failed call: the Agents SDK's default failure text (a tool raised, or its arguments
# failed the schema) and the chat loop's own errors (unknown tool, arguments that are not a JSON object).
TOOL_ERROR_PREFIXES = ("An error occurred while running the tool", "error: ")
TRUNCATED_TOOL_OUTPUT = "Warning: truncated output"  # the harness cuts tool results over 20,000 bytes


class ScopeHarnessTaskConfig(vf.TaskConfig):
    weights: RewardWeights = RewardWeights()
    max_turns: int = 16
    """Model turns per episode. The teacher transcripts use at most 7 (median 4); a rollout that is still calling tools
    when the cap is hit has no final answer and scores as a failed run (no_final_answer)."""
    tools: vf.ToolsetConfig = vf.ToolsetConfig()
    """Where each rollout's tool server runs (default: a subprocess next to the environment worker)."""


class ScopeHarnessTaskData(vf.TaskData):
    app: str
    case_id: str
    workspace: str
    """Where the bundle lives: read by the tool server (case files) and by the reward (answer key)."""


class ScopeHarnessTask(vf.Task[ScopeHarnessTaskData, vf.State, ScopeHarnessTaskConfig]):
    @classmethod
    def toolsets(cls, config: ScopeHarnessTaskConfig) -> list[vf.Toolset]:
        return [ScopeToolset(config.tools)]

    @vf.stop
    async def turn_cap(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= self.config.max_turns

    def _result(self, trace: vf.Trace) -> Result:
        w = self.config.weights
        msgs = trace.assistant_messages
        if not msgs or msgs[-1].tool_calls:
            # Ended while still calling tools (turn cap, context full, harness stop): there is no answer to score.
            return Result(
                reward=w.scale(w.failure_reward),
                failure="no_final_answer",
                raw_reward=w.failure_reward,
                reply_chars=len(trace.last_reply or ""),
            )
        app = load_app(self.data.app, str(Paths(Path(self.data.workspace)).apps_root))
        return evaluate_reply(app, self.data.case_id, trace.last_reply, trace.is_truncated, w)

    @vf.metric
    async def scope(self, trace: vf.Trace) -> dict[str, float]:
        r = self._result(trace)
        m = r.metrics()
        m["fail_no_final_answer"] = float(r.failure == "no_final_answer")
        results = [str(t.content) for t in trace.tool_messages]
        m["turns"] = float(trace.num_turns)
        m["tool_calls"] = float(sum(len(a.tool_calls or []) for a in trace.assistant_messages))
        m["tool_errors"] = float(sum(c.startswith(TOOL_ERROR_PREFIXES) for c in results))
        m["tool_outputs_truncated"] = float(sum(c.startswith(TRUNCATED_TOOL_OUTPUT) for c in results))
        return m

    @vf.reward(weight=1.0)
    async def scope_reward(self, trace: vf.Trace) -> float:
        return self._result(trace).reward


class ScopeHarnessTasksetConfig(vf.TasksetConfig):
    app: str | list[str] = "all"
    """One app folder name, a list of them, or "all": every app except the excluded and (unless allow_saturated)
    the saturated ones."""
    exclude_apps: list[str] = []
    split: Literal["train", "dev", "climb", "holdout"] = "train"
    ids_file: str | None = None
    """JSON: a list of "<app>#<case>" ids, or {"<app>": [case ids]} (e.g. a pass-rate sweep's keep list)."""
    exclude_ids: list[str] = []
    """"<app>#<case>" ids to leave out."""
    allow_holdout: bool = False
    """Must be true to load split = "holdout". Use it only in [[orchestrator.eval.source]]."""
    allow_saturated: bool = False
    skip_system_check: bool = False
    workspace: str = DEFAULT_WORKSPACE
    task: ScopeHarnessTaskConfig = ScopeHarnessTaskConfig()


def _wanted_ids(path: str) -> set[str]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        return {f"{app}#{cid}" for app, ids in data.items() for cid in ids}
    return set(data)


class ScopeHarnessTaskset(vf.Taskset[ScopeHarnessTask, ScopeHarnessTasksetConfig]):
    def _apps(self, paths: Paths) -> list[str]:
        c = self.config
        if c.app == "all":
            names = sorted(p.name for p in paths.apps_root.iterdir() if p.is_dir() and not p.name.startswith("."))
            names = [n for n in names if n not in EXCLUDED_APPS and (c.allow_saturated or n not in SATURATED_APPS)]
        else:
            names = [c.app] if isinstance(c.app, str) else list(c.app)
            for n in names:
                if n in EXCLUDED_APPS:
                    raise ValueError(f"{n} is excluded: {EXCLUDED_APPS[n]}")
                if n in SATURATED_APPS and not c.allow_saturated:
                    raise ValueError(f"{n} is already at 100% on holdout; set allow_saturated = true to use it")
        return [n for n in names if n not in set(c.exclude_apps)]

    def load(self) -> list[ScopeHarnessTask]:
        c = self.config
        if not c.skip_system_check:
            system_deps.check()
        c.task.weights.check()
        if c.split == "holdout" and not c.allow_holdout:
            raise ValueError('split = "holdout" is the final test; set allow_holdout = true, in an eval source only')

        paths = Paths(Path(c.workspace))
        wanted = _wanted_ids(c.ids_file) if c.ids_file else None
        skip = set(c.exclude_ids)
        per_app: list[list[ScopeHarnessTask]] = []
        for name in self._apps(paths):
            app = load_app(name, str(paths.apps_root))
            system = NARRATION + app.instructions
            tasks = []
            for cid in case_ids(app.dir, c.split, paths.splits_dir, paths.sft_val):
                key = f"{name}#{cid}"
                if key in skip or (wanted is not None and key not in wanted):
                    continue
                prompt = app.user_prompt(app.cases[cid])
                if not isinstance(prompt, str):
                    raise TypeError(f"{key}: user_prompt returned {type(prompt).__name__}, expected str")
                tasks.append(
                    ScopeHarnessTask(
                        ScopeHarnessTaskData(
                            id=key,
                            name=key,
                            prompt=prompt,
                            system_prompt=system,
                            app=name,
                            case_id=cid,
                            workspace=c.workspace,
                        ),
                        c.task,
                    )
                )
            if tasks:
                per_app.append(tasks)
            logger.info("scope-harness: %s split=%s -> %d cases", name, c.split, len(tasks))
        # Interleave the apps so every batch mixes many apps (an app-by-app order would train on one app per step).
        tasks = [t for group in zip_longest(*per_app) for t in group if t is not None]
        if not tasks:
            raise ValueError(f"no cases for app={c.app!r} split={c.split!r}")
        if wanted is not None:
            unknown = wanted - {t.data.id for t in tasks}
            if unknown:
                raise ValueError(f"ids_file has ids outside the selected apps/split: {sorted(unknown)[:10]}")
        return tasks
