"""Reward for one reply: parse JSON -> the app's OutputModel -> the app's finalize() -> the app's evaluate.score().

  failed run (truncated, no JSON, wrong schema, citation of a line that does not exist, other harness error)
      raw = failure_reward
  otherwise
      raw = score + pass_bonus * pass - critical_penalty * critical - extra-citation penalty - length penalty

  reward = (raw - failure_reward) / (1 + pass_bonus - failure_reward)      in [0, 1]

failure_reward must be BELOW every raw reward a valid answer can get. If it were 0, a valid answer with a critical
error (score - 1.0 < 0) would earn less than broken JSON, and the policy would learn to break its JSON when unsure.

The scaling is a fixed straight line set by the weights (lowest possible raw value -> 0, highest -> 1), not fitted
to data: the same answer always gets the same reward, the order of answers is unchanged, and every gap between two
answers shrinks by the same factor. With the defaults: failed 0, critical error with score 0 about 0.17, score 0
without a critical error 0.5, perfect pass 1.

Pure functions with no verifiers import, so scripts (check_scorer.py, sweep_pass_rate.py) use the same code.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from pydantic import BaseModel, ValidationError

from scope_rlvr.apps import App

FAILURES = ("truncated", "invalid_json", "schema_error", "bad_citation", "harness_error")

# Apps whose scorer gives evidence credit by recall only (extra citations cost nothing), and the answer-form field.
# The extra-citation penalty applies to these. transition-flag also scores by recall: not checked yet, so not listed.
RECALL_ONLY_EVIDENCE = {"ag-intake-classifier": "evidence"}


class RewardWeights(BaseModel):
    pass_bonus: float = 0.5
    critical_penalty: float = 1.0
    extra_cite_free: int = 4
    """Recall-only apps: quoted citations overlapping no gold citation that cost nothing. Passing teacher answers
    have 0-4 (gold lists only 1-2 quotes; the teacher also cites signatures, chart notes, the export row)."""
    extra_cite_penalty: float = 0.25
    """Linear from extra_cite_free unmatched citations to the full penalty at 2 * extra_cite_free."""
    length_penalty: float = 0.1
    """Reached in full at 2 * length_soft_chars; linear from length_soft_chars."""
    length_soft_chars: int = 6000
    failure_reward: float = -1.5

    def bounds(self) -> tuple[float, float]:
        """The lowest and highest raw reward: a failed run, and a passing answer with score 1 and no penalties."""
        return self.failure_reward, 1.0 + self.pass_bonus

    def scale(self, raw: float) -> float:
        """Raw reward -> [0, 1]. Clamped in case an app's scorer returns a score outside 0-1."""
        lo, hi = self.bounds()
        return min(1.0, max(0.0, (raw - lo) / (hi - lo)))

    def check(self) -> None:
        lowest_valid = -self.critical_penalty - self.extra_cite_penalty - self.length_penalty
        if self.failure_reward >= lowest_valid:
            raise ValueError(
                f"failure_reward {self.failure_reward} must be below the lowest valid reward {lowest_valid}"
            )


@dataclass
class Result:
    reward: float
    """Scaled to [0, 1]: what the trainer sees."""
    failure: str | None
    raw_reward: float = 0.0
    """Before scaling (failure_reward for a failed run)."""
    score: float = 0.0
    passed: bool = False
    critical: bool = False
    extra_cites: int = 0
    extra_cite_penalty: float = 0.0
    length_penalty: float = 0.0
    reply_chars: int = 0
    fields: dict | None = None
    error: str | None = None

    def metrics(self) -> dict[str, float]:
        """Flat floats for trace metrics: averaged by the orchestrator into rates / per-field accuracy."""
        m = {
            "raw_reward": self.raw_reward,
            "score": self.score,
            "pass": float(self.passed),
            "critical": float(self.critical),
            "failed": float(self.failure is not None),
            "extra_cites": float(self.extra_cites),
            "extra_cite_penalty": self.extra_cite_penalty,
            "length_penalty": self.length_penalty,
            "reply_chars": float(self.reply_chars),
        }
        m.update({f"fail_{f}": float(self.failure == f) for f in FAILURES})
        for name, f in (self.fields or {}).items():
            if isinstance(f, dict) and "match" in f:
                m[f"field_{name}"] = float(f["match"])
        return m

    def as_dict(self) -> dict:
        return asdict(self)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_reply(text: str | None) -> dict | None:
    """The JSON object in the reply: the whole reply, or else the first complete {...} in it (the narration line
    asks for a short update before tool calls; with no tools a model may still write a sentence first)."""
    text = _FENCE.sub("", _THINK.sub("", text or "").strip()).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _overlaps(app: App, pred_item: dict, gold_items: list[dict]) -> bool:
    match = app.evaluate._quote_matches  # the scorer's own quote matcher: covers >= 85% of its second argument
    return any(
        g.get("page") == pred_item.get("page")
        and (match(pred_item.get("quote", ""), g["quote"]) or match(g["quote"], pred_item.get("quote", "")))
        for g in gold_items
    )


def unmatched_cites(app: App, pred: dict, gold: dict) -> int:
    """Number of the model's quoted citations that overlap no gold quote (neither covers the other). Rows that
    finalize() adds by code (no 'page') are not counted. 0 for apps not in RECALL_ONLY_EVIDENCE."""
    field = RECALL_ONLY_EVIDENCE.get(app.name)
    if field is None:
        return 0
    mine = [p for p in pred.get(field) or [] if isinstance(p, dict) and "page" in p]
    gold_quotes = [g for g in gold.get(field) or [] if isinstance(g, dict) and "page" in g]
    return sum(not _overlaps(app, p, gold_quotes) for p in mine)


def evaluate_reply(app: App, case_id: str, reply: str | None, truncated: bool, w: RewardWeights) -> Result:
    chars = len(reply or "")
    fail = Result(reward=w.scale(w.failure_reward), failure=None, raw_reward=w.failure_reward, reply_chars=chars)
    if truncated:
        fail.failure = "truncated"
        return fail
    obj = parse_reply(reply)
    if obj is None:
        fail.failure = "invalid_json"
        return fail
    try:
        output = app.output_model.model_validate(obj)
    except ValidationError as err:
        fail.failure, fail.error = "schema_error", str(err)[:500]
        return fail
    try:
        pred = app.finalize(output, app.cases[case_id])
    except Exception as err:  # noqa: BLE001 - any finalize failure is a failed run, as in the app's own harness
        fail.failure = "bad_citation" if type(err).__name__ == "CitationError" else "harness_error"
        fail.error = f"{type(err).__name__}: {err}"[:500]
        return fail
    gold = app.gold(case_id)
    s = app.score(pred, gold)
    extra = unmatched_cites(app, pred, gold)
    free = max(1, w.extra_cite_free)
    extra_pen = w.extra_cite_penalty * min(1.0, max(0, extra - free) / free)
    over = max(0, chars - w.length_soft_chars) / max(1, w.length_soft_chars)
    length_pen = w.length_penalty * min(1.0, over)
    raw = (
        s["score"]
        + w.pass_bonus * bool(s["pass"])
        - w.critical_penalty * bool(s["critical"])
        - extra_pen
        - length_pen
    )
    return Result(
        reward=w.scale(raw),
        failure=None,
        raw_reward=raw,
        score=s["score"],
        passed=bool(s["pass"]),
        critical=bool(s["critical"]),
        extra_cites=extra,
        extra_cite_penalty=extra_pen,
        length_penalty=length_pen,
        reply_chars=chars,
        fields=s["fields"],
    )
