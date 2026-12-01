#!/usr/bin/env bash
# Build the no-tools bundles (full document text with line ids) for climb cases, with the same builder that made the
# official holdout bundles (scope-a-thon-holdout-eval/tools/build_bundles.py, which calls each app's own tools).
#   bash scripts/scope_rlvr/build_climb_bundles.sh ag-intake-classifier[,denial-triage,...]
# Needs a Python with openai-agents + pydantic (e.g. /workspace/venv-scope/bin/python): set PY.
# Without pdftoppm the bundles have no page images; prompts.py rebuilds the image lines (they are text notices anyway).
set -euo pipefail
WS="${SCOPE_WORKSPACE:-/workspace}"
PY="${PY:-$WS/venv-scope/bin/python}"
APPS="${1:?usage: build_climb_bundles.sh app[,app...]}"
cd "$(mktemp -d)"   # keep the cwd out of sys.path lookups
"$PY" "$WS/data_download4/extracted/scope-a-thon-holdout-eval/tools/build_bundles.py" \
  "$WS/drive_download3/extracted/scope-a-thon-sft-gpt61sol/apps" \
  --apps "$APPS" --split climb --out "$WS/scope_rl/no_tools_bundles/climb"
