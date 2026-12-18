"""SYNTH V3: the complete V2 spec model trained end to end (see v3/DECISIONS.md, v3/protocols/V3.md).

Run everything with `.venv-v2/bin/python -B` from the repository root. V2 code (v2.models, v2.data, v2.stage_ri.frame,
v2.stage_t.stats) and devdata / confirmation.metric / confirmation.bootstrap are imported read-only.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "synth")):
    if _p not in sys.path:
        sys.path.append(_p)
