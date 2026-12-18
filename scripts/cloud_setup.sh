#!/usr/bin/env bash
# Idempotent environment setup for a Claude Code cloud session (Linux, CPU, no GPU).
# Usage (from anywhere):  bash scripts/cloud_setup.sh        then:  .venv/bin/python -B scripts/cloud_check.py
# Network: PyPI is allowed by default; the CPU torch wheel needs download.pytorch.org and download-r2.pytorch.org added under the cloud
# environment's Custom network access. Override the interpreter with PYTHON=/path/to/python3.12, the venv with VENV=dir.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-.venv}"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"

is312() { "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' >/dev/null 2>&1; }

if [ ! -x "$VENV/bin/python" ] || ! is312 "$VENV/bin/python"; then
  PY="${PYTHON:-}"
  if [ -z "$PY" ]; then
    for c in python3.12 python3 python; do
      if command -v "$c" >/dev/null 2>&1 && is312 "$c"; then PY="$c"; break; fi
    done
  fi
  if [ -n "$PY" ]; then
    rm -rf "$VENV"
    "$PY" -m venv "$VENV"
  elif command -v uv >/dev/null 2>&1; then
    rm -rf "$VENV"
    uv venv --python 3.12 "$VENV"
    "$VENV/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
  else
    echo "ERROR: Python 3.12 not found. Install it or set PYTHON=/path/to/python3.12 and rerun." >&2
    exit 1
  fi
fi

PYV="$VENV/bin/python"
"$PYV" -m pip install --quiet --upgrade pip

if "$PYV" -c 'import sys, torch; sys.exit(0 if torch.__version__ == "2.8.0+cpu" else 1)' >/dev/null 2>&1; then
  echo "torch 2.8.0+cpu already installed"
else
  if ! "$PYV" -m pip install --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple "torch==2.8.0+cpu"; then
    echo "ERROR: could not install torch 2.8.0+cpu from $TORCH_INDEX." >&2
    echo "Add 'download.pytorch.org' AND 'download-r2.pytorch.org' (the wheel download redirects there) to the cloud" >&2
    echo "environment's network access (allowed domains) and rerun." >&2
    exit 1
  fi
fi

"$PYV" -m pip install --quiet -r requirements-cloud.txt
"$PYV" -c 'import sys, torch, numpy, pandas; print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)'
echo "Setup complete. Next: $PYV -B scripts/cloud_check.py"
