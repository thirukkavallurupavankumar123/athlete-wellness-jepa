"""Hash-verified import of the frozen V0/V1 code. Frozen files are imported, never copied or modified.

Bytecode writing is disabled before import so no __pycache__ is created inside the frozen tree.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "synth"
MANIFEST = ROOT / "confirmation_prep" / "frozen_manifest.json"
NORMALIZER = ROOT / "analysis" / "jepa_attention_h7" / "normalization.json"

# Frozen files this harness imports or reads, and the manifest slot that pins each one.
PINNED = {
    "synth/synth_v0/calendar_pipeline.py": "window_builder_source",
    "synth/synth_v0/calendar_metrics.py": "metric_source",
    "synth/synth_v1/stage1_metrics.py": "metric_source",
    "synth/synth_v0/soccermon.py": "missingness_rules",
    "analysis/jepa_attention_h7/normalization.json": "target_sds",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pins():
    slots = json.loads(MANIFEST.read_text())["slots"]
    for rel, slot in PINNED.items():
        expected = {e["path"]: e["sha256"] for e in slots[slot]}
        if rel not in expected:
            raise RuntimeError(f"{rel} is not pinned in manifest slot {slot}")
        if sha256(ROOT / rel) != expected[rel]:
            raise RuntimeError(f"Frozen file changed since manifest: {rel}")


verify_pins()
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from synth_v0 import calendar_pipeline, calendar_metrics, soccermon  # noqa: E402
from synth_v1 import stage1_metrics  # noqa: E402

WELLNESS = list(soccermon.WELLNESS)


def frozen_target_sd():
    """Frozen training-period SDs (DayStandardizer.wellness_scale), in WELLNESS order."""
    import numpy as np
    feats = json.loads(NORMALIZER.read_text())["features"]
    return np.array([feats[v]["scale"] for v in WELLNESS], dtype=float)


def frozen_population_mean():
    """D8 population fallback: the normalizer's training-period means."""
    import numpy as np
    feats = json.loads(NORMALIZER.read_text())["features"]
    return np.array([feats[v]["mean"] for v in WELLNESS], dtype=float)
