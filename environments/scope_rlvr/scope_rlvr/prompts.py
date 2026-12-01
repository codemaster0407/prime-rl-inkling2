"""The single-turn, no-tools prompt for one case, built exactly as workspace/scope_sft/eval/run_app.py builds it
with NARRATE=1 NO_TOOLS=1 (the setting the held-out no-tools runs used):

  system = NARRATION + the app's INSTRUCTIONS + "\\n\\n" + NO_TOOLS_LINE
  user   = the app's user_prompt(case)
           + "\\n\\nCase documents (complete):" + one "=== DOCUMENT: <name> (pages=N) ===\\n<text>" block per document
           + per page image: "Page image: <name>, page <n>" and NOTICE (the server is text-only)

The run_app.py user message is a list of text parts; vLLM's chat template joins text parts with "\\n", so they are
joined with "\\n" here. Document text comes from a no-tools bundle (<bundles>/<app>/<case>.json), produced by the
app's own read_document tool, so line ids (L<page>.<line>) are the ones the model must cite.
"""

from __future__ import annotations

import json
from pathlib import Path

# Copied verbatim from workspace/scope_sft/eval/run_app.py.
NARRATION = (
    "Before every tool call, write a short user-visible update (one or two sentences): what you just learned and "
    "what you will check next and why. Then make the call.\n\n"
)
NO_TOOLS_LINE = (
    "No tools are available in this run: the case documents (full text with line numbers) and their "
    "page images are included in the user message."
)
NOTICE = "[page image not available: this model reads text only. Use the read_document text for this page.]"


def load_bundle(bundles_dir: Path, app: str, case_id: str) -> dict:
    path = bundles_dir / app / f"{case_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no no-tools bundle {path}; build climb bundles with scripts/scope_rlvr/build_climb_bundles.sh"
        )
    return json.loads(path.read_text())


def _image_pages(bundle: dict) -> list[tuple[str, int]]:
    if bundle["images"]:
        return [(im["name"], im["page"]) for im in bundle["images"]]
    # Bundles built without pdftoppm have no images. The official bundles have one image per page of every .pdf
    # document (checked on all 48 ag-intake-classifier holdout cases), so the same lines are rebuilt from that rule.
    return [
        (d["name"], p) for d in bundle["documents"] if d["name"].endswith(".pdf") for p in range(1, (d["pages"] or 0) + 1)
    ]


def system_prompt(instructions: str) -> str:
    return NARRATION + instructions + "\n\n" + NO_TOOLS_LINE


def user_prompt(base: str, bundle: dict) -> str:
    if not bundle["documents"] and not bundle["images"]:
        return base
    parts = [base]
    if bundle["documents"]:
        parts.append("\n\nCase documents (complete):")
        for d in bundle["documents"]:
            pg = f" (pages={d['pages']})" if d.get("pages") else ""
            parts.append(f"\n=== DOCUMENT: {d['name']}{pg} ===\n{d['text']}")
    texts = ["".join(parts)]
    for name, page in _image_pages(bundle):
        texts += [f"Page image: {name}, page {page}", NOTICE]
    return "\n".join(texts)
