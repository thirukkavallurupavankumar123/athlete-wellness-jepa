import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "synth")):
    if p not in sys.path:
        sys.path.insert(0, p)

import v3  # noqa: E402,F401
import v2  # noqa: E402,F401
