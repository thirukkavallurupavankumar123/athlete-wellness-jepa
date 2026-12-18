"""Build and validate steps1–4 only. No scaling, baselines, or model training.

python prepare_soccermon.py --data-root ../data/subjective/subjective --out ../analysis/pipeline_h7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from synth_v0.calendar_pipeline import (
    CalendarConfig, METADATA, TRAINING_MASKS, TRAINING_VALUES, WELLNESS_MASKS,
    athlete_folds, build_calendar_days, build_window_manifest, cohort_counts,
    intersect_athlete_fold,
    validate_window_manifest,
)
from synth_v0.soccermon import load_native_subjective, WELLNESS


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")


def prepare(data_root, out, audit_counts=None):
    cfg = CalendarConfig()  # Freeze H7 and its reviewed temporal protocol.
    source = load_native_subjective(data_root)
    day, quality, discrepancies = build_calendar_days(source, cfg)
    windows = build_window_manifest(day, cfg)
    folds = athlete_folds(source.athletes)
    fold_rows = []
    for fold in folds:
        col = f"athlete_fold_{fold['fold']:02d}_split"
        windows[col] = intersect_athlete_fold(windows, fold)
        selected = windows.copy()
        selected["split"] = windows[col]
        counts = cohort_counts(selected)
        counts.insert(0, "fold", fold["fold"])
        fold_rows.append(counts)
    counts = cohort_counts(windows)
    comparison = None
    if audit_counts is not None:
        expected = pd.read_csv(audit_counts)
        expected = expected.loc[expected.history_days.eq(7) & expected.cohort.isin(["any_wellness", "training_and_wellness"])]
        expected = expected.assign(cohort=expected.cohort.map({"any_wellness": "inclusive", "training_and_wellness": "training_present"}))
        actual = counts.loc[counts.split.isin(["train", "val", "test"]) & counts.cohort.isin(["inclusive", "training_present"])]
        comparison = expected.merge(actual, on=["split", "cohort"], validate="one_to_one")
        if len(comparison) != 6 or not comparison.targets.eq(comparison.windows).all() or not comparison.athletes_x.eq(comparison.athletes_y).all():
            raise ValueError("Fresh pipeline differs from independent audit split/cohort counts")
    # Only write after all schema, calendar, cohort and split assertions pass.
    out = Path(out).resolve()
    if out == Path(data_root).resolve() or Path(data_root).resolve() in out.parents:
        raise ValueError("Output must not be inside the raw source directory")
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "athletes.csv": source.athletes,
        "sessions.csv": source.sessions,
        "wellness.csv": source.wellness,
        "athlete_days.csv": day,
        "window_manifest.csv": windows,
        "cohort_counts.csv": counts,
        "athlete_fold_counts.csv": pd.concat(fold_rows, ignore_index=True),
        "quarantined_values.csv": source.quarantine,
        "supplied_load_discrepancies.csv": discrepancies,
    }
    for name, frame in artifacts.items():
        frame.to_csv(out / name, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    _json(out / "source_manifest.json", source.provenance)
    _json(out / "data_quality.json", quality)
    _json(out / "athlete_folds.json", folds)
    contract = {"version": "calendar-h7-v1", "config": cfg.to_dict(),
                "training_raw_columns": TRAINING_VALUES, "training_validity_columns": TRAINING_MASKS,
                "wellness_raw_columns": WELLNESS, "wellness_validity_columns": WELLNESS_MASKS,
                "daily_metadata_columns": METADATA, "target": "complete seven-variable next-calendar-day wellness",
                "primary_cohort": "some usable past wellness; training may be absent",
                "training_present_cohort": "primary cohort and >=1 source session-record day",
                "wellness_only_ablation": "SAME target keys; remove training tokens AND neutralize training-derived observed/seen/gap metadata; not a cohort filter",
                "scaling": "NOT FITTED; raw unknown values remain NaN",
                "legacy_runner_compatible": False,
                "architecture_frozen": {"d_model": 16, "encoder_hidden": 16, "attention_heads": 2,
                                        "training_encoder": [6,16,16], "wellness_encoder": [14,16,16],
                                        "daily_metadata_dim": 6, "attention_blocks": 1, "ffn_hidden": 32,
                                        "gru_hidden": 16, "gru_layers": 1, "predictor": [16,16,16]},
                "acceptance_rules": "engineering continuation rules; effect sizes and uncertainty take priority"}
    _json(out / "pipeline_contract.json", contract)
    saved_day = pd.read_csv(out / "athlete_days.csv", parse_dates=["date"])
    date_columns = ["target_date", "history_start", "history_end"] + [c for c in windows if c.startswith("history_") and c.endswith("_date")]
    saved_windows = pd.read_csv(out / "window_manifest.csv", parse_dates=date_columns)
    validate_window_manifest(saved_day, saved_windows, cfg)
    code_files = [Path(__file__), Path(__file__).parent / "synth_v0/soccermon.py",
                  Path(__file__).parent / "synth_v0/calendar_pipeline.py", Path(__file__).parent / "synth_v0/config.py",
                  Path(__file__).parent / "synth_v0/data.py", Path(__file__).parent / "tests/test_calendar_pipeline.py"]
    output_names = [*artifacts, "source_manifest.json", "data_quality.json", "athlete_folds.json", "pipeline_contract.json"]
    verification = {"schema_calendar_target_cohort_purge_checks": "passed",
                    "serialized_manifest_checks": "passed",
                    "independent_audit_counts": "passed" if comparison is not None else "not requested",
                    "training_or_normalization_performed": False,
                    "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
                    "code_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                    "artifact_sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in output_names}}
    _json(out / "verification.json", verification)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--audit-counts", type=Path, help="Optional independent audit splits.csv for regression verification")
    args = parser.parse_args()
    counts = prepare(args.data_root, args.out, args.audit_counts)
    print(counts.loc[counts.split.isin(["train", "val", "test"])].to_string(index=False))
    print(f"Verified raw pipeline artifacts: {args.out.resolve()}")


if __name__ == "__main__":
    main()
