"""Independent saved-artifact checks using pandas groupby metric calculation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
BASE = CODE.parent
W = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]


def check(root):
    verification = json.loads((root / "verification.json").read_text())
    for name, digest in verification["artifact_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    for name, digest in verification["code_sha256"].items():
        assert hashlib.sha256((CODE / name).read_bytes()).hexdigest() == digest, name
    normalizer = json.loads((root / "normalization.json").read_text())
    scale = np.array([normalizer["features"][v]["scale"] for v in W])
    protocol = json.loads((root / "baseline_protocol.json").read_text())
    assert not protocol["test_evaluation_performed"]
    assert not protocol["test_predictions_or_tensors_written"]
    ids = {}
    for split in ["train", "validation"]:
        manifest = pd.read_csv(root / f"{split}_window_manifest.csv")
        with np.load(root / f"{split}_tensors.npz", allow_pickle=False) as pack:
            assert list(pack["window_id"]) == list(manifest.window_id)
            assert np.array_equal(pack["athlete_id"], manifest.athlete_id)
            dates = pack["target_date"].astype(str)
            assert np.all(dates <= ("2021-06-30" if split == "train" else "2021-09-30"))
            if split == "validation":
                assert np.all(dates >= "2021-07-08")
            ids[split] = set(pack["athlete_id"])
    if protocol["fold"] is not None:
        assert not ids["train"] & ids["validation"]
        assert not set(normalizer["fit_athlete_ids"]) & ids["validation"]
    predictions = pd.read_csv(root / "validation_predictions.csv")
    expected = set(pd.read_csv(root / "validation_window_manifest.csv").window_id)
    metrics = pd.read_csv(root / "validation_metrics.csv")
    maximum_difference = 0.
    for model, table in predictions.groupby("model"):
        assert set(table.window_id) == expected and table.window_id.is_unique
        for cohort in ["inclusive", "training_present", "no_training_history"]:
            mask = np.ones(len(table), dtype=bool) if cohort == "inclusive" else table.training_present_cohort.to_numpy(bool)
            if cohort == "no_training_history":
                mask = ~mask
            selected = table.loc[mask]
            if selected.empty:
                continue
            error = selected[[f"prediction_{v}" for v in W]].to_numpy() - selected[[f"truth_{v}" for v in W]].to_numpy()
            # Independent from the metric module: dataframe groups and means.
            per_athlete = pd.DataFrame(np.abs(error), columns=W).groupby(selected.athlete_id.to_numpy()).mean()
            score = (per_athlete.mean().to_numpy()/scale).mean()
            row = metrics.loc[metrics.model.eq(model) & metrics.cohort.eq(cohort) & metrics.variable.eq("ALL")].iloc[0]
            difference = abs(score - row.equal_athlete_MAE_std)
            assert difference < 1e-12
            maximum_difference = max(maximum_difference, difference)
    return {"protocol": protocol["fold"], "hashes_and_target_keys": "passed",
            "test_not_evaluated": True, "independent_saved_prediction_MAE": "passed",
            "maximum_score_difference": maximum_difference,
            "train_windows": protocol["train_windows"], "validation_windows": protocol["validation_windows"]}


if __name__ == "__main__":
    results = [check(BASE / "analysis" / name) for name in ["baselines_h7", "baselines_h7_fold00"]]
    (BASE / "analysis/baseline_artifact_verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
