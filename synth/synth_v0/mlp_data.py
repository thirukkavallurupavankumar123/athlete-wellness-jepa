"""Read only verified train/validation baseline packs for MLP development."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar_features import CalendarWindows, DayStandardizer
from .calendar_pipeline import CalendarConfig


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_artifact_hashes(root, names=None):
    root = Path(root)
    verification = read_json(root / "verification.json")
    hashes = verification["artifact_sha256"]
    selected = list(hashes) if names is None else names
    for name in selected:
        if Path(name).name != name or name not in hashes:
            raise ValueError("Unverified or unsafe artifact name")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Artifact changed after verification: {name}")
    return verification


def load_development_windows(baseline_root, pipeline_root, split):
    # Reject before reading ANY requested file. No arbitrary filename or test API.
    if split not in ["train", "validation"]:
        raise ValueError("MLP data loader allows train/validation only; test keys are prohibited")
    baseline_root, pipeline_root = Path(baseline_root), Path(pipeline_root)
    label = "train" if split == "train" else "val"
    config = CalendarConfig()
    protocol = read_json(baseline_root / "baseline_protocol.json")
    if protocol["version"] != "calendar-h7-baselines-v1" or protocol["fold"] is not None:
        raise ValueError("MLP requires the fixed primary temporal baseline protocol")
    if protocol["test_evaluation_performed"] or protocol["test_predictions_or_tensors_written"]:
        raise ValueError("Baseline stage must exclude final test evaluation")
    fingerprint = hashlib.sha256((pipeline_root / "verification.json").read_bytes()).hexdigest()
    if protocol["raw_pipeline_sha256"] != fingerprint:
        raise ValueError("Baseline normalization/packs belong to a different raw pipeline")
    contract = read_json(pipeline_root / "pipeline_contract.json")
    if contract["version"] != "calendar-h7-v1" or contract["config"] != config.to_dict():
        raise ValueError("H7/date/purge configuration differs from the approved primary protocol")
    check_artifact_hashes(pipeline_root, ["window_manifest.csv", "pipeline_contract.json"])
    check_artifact_hashes(baseline_root, ["normalization.json", "baseline_protocol.json",
        f"{split}_tensors.npz", f"{split}_window_manifest.csv"])
    # The raw manifest is used for eligibility/key checks, never to load test
    # physiological values or model inputs. Only the allowed label is selected.
    original = pd.read_csv(pipeline_root / "window_manifest.csv")
    expected = original.loc[original.split.eq(label) & original.cohort_inclusive].reset_index(drop=True)
    saved = pd.read_csv(baseline_root / f"{split}_window_manifest.csv")
    common = list(original.columns)
    if not saved[common].equals(expected[common]):
        raise ValueError("Development manifest differs from the existing target keys or history")
    if saved.window_id.duplicated().any() or not saved.split.eq(label).all():
        raise ValueError("Duplicate or forbidden development split keys")
    dates = pd.to_datetime(saved.target_date, format="%Y-%m-%d")
    bounds = [config.train_start, config.train_end] if split == "train" else ["2021-07-08", config.val_end]
    if not dates.between(*bounds).all():
        raise ValueError("Forbidden dates in development manifest")
    with np.load(baseline_root / f"{split}_tensors.npz", allow_pickle=False) as file:
        pack = {name: file[name].copy() for name in CalendarWindows.__dataclass_fields__}
    windows = CalendarWindows(**pack)
    n = len(saved)
    if not np.array_equal(windows.window_id, saved.window_id.to_numpy(str)) or not np.array_equal(windows.athlete_id, saved.athlete_id.to_numpy(str)):
        raise ValueError("Tensor forecast keys differ from manifest")
    if not np.array_equal(windows.team, saved.team.to_numpy(str)) or not np.array_equal(windows.target_date, dates.to_numpy(dtype="datetime64[D]")):
        raise ValueError("Tensor dates/team differ from manifest")
    if not np.array_equal(windows.training_present_cohort, saved.cohort_training_present.to_numpy(bool)):
        raise ValueError("Tensor cohort labels differ from manifest")
    shapes = {"training": (n, 7, 6), "wellness": (n, 7, 14), "metadata": (n, 7, 6),
              "y_raw": (n, 7), "y_standardized": (n, 7), "target_wellness": (n, 14),
              "history_raw": (n, 7, 7), "training_present": (n, 7), "wellness_present": (n, 7)}
    for name, shape in shapes.items():
        if getattr(windows, name).shape != shape:
            raise ValueError(f"Invalid tensor shape: {name}")
    for name in ["training", "wellness", "metadata", "y_raw", "y_standardized", "target_wellness"]:
        if not np.isfinite(getattr(windows, name)).all():
            raise ValueError(f"Nonfinite tensor: {name}")
    scaler = DayStandardizer.from_dict(read_json(baseline_root / "normalization.json"))
    if scaler.provenance["fold"] is not None or scaler.provenance["permitted_date_range"] != [config.train_start, config.train_end]:
        raise ValueError("Normalizer is not the primary train-only fit")
    if not np.allclose((windows.y_raw-scaler.wellness_mean)/scaler.wellness_scale, windows.y_standardized, rtol=0, atol=1e-12):
        raise ValueError("Targets do not use the verified normalization")
    if not np.array_equal(windows.target_wellness[:, :7], windows.y_standardized) or not np.all(windows.target_wellness[:, 7:] == 1):
        raise ValueError("Future target contract differs from the complete seven-variable target")
    return windows, scaler, saved
