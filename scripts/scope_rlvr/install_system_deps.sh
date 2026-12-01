#!/usr/bin/env bash
# System (non-Python) tools the Scope-a-thon apps call inside finalize(), i.e. on every scored rollout:
#   poppler    -> pdftotext, pdfinfo, pdftoppm
#   tesseract  -> tesseract (OCR; English data is included, no app asks for another language)
# uv cannot install these (it only installs Python packages), so run this once per machine that runs the
# orchestrator (scoring happens there):
#   bash scripts/scope_rlvr/install_system_deps.sh
# Safe to rerun: does nothing when everything is present. Same logic as workspace/env/setup_scope_eval.sh.
set -euo pipefail
TOOLS=(pdftotext pdfinfo pdftoppm tesseract)

missing() { for t in "${TOOLS[@]}"; do command -v "$t" >/dev/null 2>&1 || echo "$t"; done; }

if [ -z "$(missing)" ]; then
  echo "== already installed"
else
  echo "== missing: $(missing | tr '\n' ' ')"
  case "$(uname -s)" in
    Linux)
      command -v apt-get >/dev/null || { echo "apt-get not found: install poppler-utils and tesseract-ocr with your package manager" >&2; exit 1; }
      SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
      export DEBIAN_FRONTEND=noninteractive
      $SUDO apt-get -o Acquire::Retries=3 update -qq
      $SUDO apt-get -o Acquire::Retries=3 install -y -qq --no-install-recommends poppler-utils tesseract-ocr
      ;;
    Darwin)
      command -v brew >/dev/null || { echo "Homebrew not found: https://brew.sh" >&2; exit 1; }
      brew install poppler tesseract
      ;;
    *) echo "unsupported OS $(uname -s)" >&2; exit 1 ;;
  esac
fi

[ -z "$(missing)" ] || { echo "still missing: $(missing | tr '\n' ' ')" >&2; exit 1; }
echo "pdftotext  $(command -v pdftotext)  $(pdftotext -v 2>&1 | head -1)"
echo "pdfinfo    $(command -v pdfinfo)"
echo "pdftoppm   $(command -v pdftoppm)"
echo "tesseract  $(command -v tesseract)  $(tesseract --version 2>&1 | head -1)"
