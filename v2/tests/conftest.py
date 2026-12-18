import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "synth")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import v2  # noqa: E402,F401
from v2.data.calendar import MASKS, VALUES, prepare  # noqa: E402


@pytest.fixture(scope="session")
def real_day():
    from v2 import data
    return data.load()


def make_calendar(spec):
    """spec: {athlete: list of day dicts} starting 2021-01-01. Day dict keys: 'train' (3-tuple or None),
    'well' (7-tuple, entries may be None, or None for no report). Returns a prepared calendar."""
    rows = []
    for aid, days in spec.items():
        for i, d in enumerate(days):
            r = {"athlete_id": aid, "team": aid.split("-")[0], "date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=i)}
            tr, we = d.get("train"), d.get("well")
            for k, c in enumerate(VALUES[:3]):
                r[c] = np.nan if tr is None else float(tr[k])
            for k, c in enumerate(VALUES[3:]):
                r[c] = np.nan if (we is None or we[k] is None) else float(we[k])
            for c, v in zip(MASKS, VALUES):
                r[c] = bool(np.isfinite(r[v]))
            r["training_observed"] = tr is not None
            r["wellness_observed"] = any(np.isfinite(r[v]) for v in VALUES[3:])
            rows.append(r)
    return prepare(pd.DataFrame(rows))
