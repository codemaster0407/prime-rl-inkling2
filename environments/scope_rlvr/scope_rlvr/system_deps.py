"""Fail fast when the system tools the apps call are missing.

Without them nothing errors at startup: every rollout of the PDF/OCR apps would just score as a failed run
(harness_error, reward = failure_reward) and the run would train on that. uv cannot install them (they are not Python
packages), so they come from apt/brew via scripts/scope_rlvr/install_system_deps.sh.
"""

from __future__ import annotations

import shutil

REQUIRED = ("pdftotext", "pdfinfo", "pdftoppm", "tesseract")


def missing() -> list[str]:
    return [tool for tool in REQUIRED if shutil.which(tool) is None]


def check() -> None:
    gone = missing()
    if gone:
        raise RuntimeError(
            f"missing system tools: {', '.join(gone)}. Run scripts/scope_rlvr/install_system_deps.sh "
            "(Linux: apt-get install poppler-utils tesseract-ocr; macOS: brew install poppler tesseract)."
        )
