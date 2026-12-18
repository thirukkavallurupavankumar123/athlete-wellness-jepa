import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "synth")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402

import v2  # noqa: E402,F401


@pytest.fixture(scope="session")
def real_day():
    from v2 import data
    return data.load()
