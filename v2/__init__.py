"""SYNTH V2: a separate model built from scratch. See v2/AUDIT.md and v2/DECISIONS.md.

Run everything with `.venv-v2/bin/python -B` from the repository root. V1 imports are limited to devdata,
confirmation.metric and confirmation.bootstrap (tests may import frozen V1 builders only to check equivalence).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "synth")):
    if _p not in sys.path:
        sys.path.append(_p)
