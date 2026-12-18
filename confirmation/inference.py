"""Frozen-model inference layer (PREREGISTRATION_v1.1 section 16; stage approval B1-B3).

Produces the confirmation/io.py predictions table for all 6 Ridge fits, all 18 MLP fits, the frozen
7-day rolling mean and persistence. Every model component is the FROZEN code, imported, never copied:

  window/metadata builder  synth_v0.calendar_pipeline (build_calendar_days, build_window_manifest)
  normalizer + gather      synth_v0.calendar_features (DayStandardizer.from_dict, gather_windows)
  inputs                   synth_v0.supervised_attention.prepare_inputs
  16D encoders             synth_v0.jepa_training.reload_checkpoint + synth_v0.jepa_attention.extract_representations
  64D encoders             synth_v1.stage2.training.reload_checkpoint + synth_v1.stage2.losses.extract_representations
  Ridge readouts           synth_v1.stage2.probes.FrozenProbe
  MLP readouts             synth_v1.stage2.probes.CapacityMLP + predict_probe
  baselines                synth_v0.calendar_baselines.MeanReference + history_predictions (saved state, D8;
                           same construction as the frozen synth_v0/locked_test.py:240-245)

Eval only: model.eval(), torch.no_grad(), no optimizer objects, gradients checked to stay None. All
artifacts are hashed before and after each run; any change aborts. An audit hook refuses writes
anywhere in the project except this run's output directory, and refuses reads of consumed-test
material, raw SoccerMon files and saved prediction/representation files.

Modes
  dev-reproduction  Development VALIDATION targets only (2021-07-08..2021-09-30). Reads the frozen
                    pipeline calendar analysis/pipeline_h7/athlete_days.csv (the frozen metadata
                    builder's own output, hash-pinned) with a READ-TIME date filter: rows dated after
                    2021-09-30 are discarded as text before any field is parsed. The frozen raw loader
                    (soccermon.load_native_subjective) cannot filter by date at read time, so the raw
                    files are never opened in this mode.
  confirmation      Refuses to run unless an approved source-annex file exists whose SHA-256 is listed
                    under "source_annexes" in a confirmation_prep/FREEZE_*.json file AND --unseal is given.

Usage: .venv-mlp/Scripts/python.exe -B -s -m confirmation.inference dev-reproduction --out <dir under confirmation_prep/inference_runs>
"""
import argparse
import csv
import datetime
import gc
import hashlib
import io as _io
import json
import os
import platform
import sys
from pathlib import Path

from ._frozen import ROOT, SRC, WELLNESS  # hash-verifies pinned frozen files and sets sys.path

RUN = ROOT / "analysis" / "v1" / "stage2_capacity" / "run_002"
PIPELINE = ROOT / "analysis" / "pipeline_h7"
NORMALIZER = ROOT / "analysis" / "jepa_attention_h7" / "normalization.json"
ATHLETE_MEANS = ROOT / "analysis" / "baselines_h7" / "athlete_training_means.csv"
DEV_TENSORS = ROOT / "analysis" / "baselines_h7" / "validation_tensors.npz"
DEV_MANIFEST = ROOT / "analysis" / "jepa_attention_h7" / "validation_window_manifest.csv"
OUTPUT_ROOT = ROOT / "confirmation_prep" / "inference_runs"
VAL_START, VAL_END = "2021-07-08", "2021-09-30"
LOCKED_ENV = {"python": "3.12.14", "torch": "2.8.0+cpu", "numpy": "2.3.5", "pandas": "3.0.1"}
DENY_READ_PARTS = ("final_test", "predictions_validation", "validation_predictions", "representations_", "predictions_test")


class Refused(RuntimeError):
    pass


# ---------------------------------------------------------------- artifacts and guards
def model_artifacts():
    files = []
    for d in (16, 64):
        for e in (0, 1, 2):
            base = RUN / f"d{d}" / "both" / f"encoder_seed_{e}"
            files += [base / "best_checkpoint.pt", base / "selected_prediction_probe.npz"]
            files += [base / f"probe_seed_{p}" / "selected_mlp.pt" for p in (0, 1, 2)]
    return files


def artifact_set(mode):
    files = model_artifacts() + [NORMALIZER, ATHLETE_MEANS, RUN / "checkpoint_manifest.json"]
    files += sorted(SRC.glob("synth_v0/*.py")) + sorted(SRC.glob("synth_v1/**/*.py")) + sorted(SRC.glob("configs/v1/*.json"))
    if mode == "dev-reproduction":
        files += [PIPELINE / "athlete_days.csv", PIPELINE / "verification.json", PIPELINE / "pipeline_contract.json",
                  DEV_TENSORS, DEV_MANIFEST]
    return files


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_all(files):
    return {str(Path(f).relative_to(ROOT)).replace("\\", "/"): sha256(f) for f in files}


def check_manifest_pins(hashes):
    """Every hashed file that is pinned in the frozen manifest must match it."""
    slots = json.loads((ROOT / "confirmation_prep" / "frozen_manifest.json").read_text())["slots"]
    pinned = {e["path"]: e["sha256"] for entries in slots.values() for e in entries}
    bad = {p: (h, pinned[p]) for p, h in hashes.items() if p in pinned and pinned[p] != h}
    if bad:
        raise Refused(f"Artifacts differ from the frozen manifest: {sorted(bad)}")
    return sorted(p for p in hashes if p in pinned)


def install_guard(out_dir, mode):
    root, out = ROOT.resolve(), Path(out_dir).resolve()
    raw = (ROOT / "data").resolve()
    counters = {"denied": 0}

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            p = Path(os.fsdecode(args[0])).resolve()
        except Exception:
            return
        if not p.is_relative_to(root):
            return
        mode_, flags = args[1], args[2]
        writing = (isinstance(mode_, str) and any(c in mode_ for c in "wax+")) or bool(
            (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        low = str(p).lower()
        if writing and not p.is_relative_to(out):
            counters["denied"] += 1
            raise PermissionError(f"inference guard: write outside run output refused: {p}")
        if any(part in low for part in DENY_READ_PARTS):
            counters["denied"] += 1
            raise PermissionError(f"inference guard: forbidden read: {p}")
        if mode == "dev-reproduction" and p.is_relative_to(raw):
            counters["denied"] += 1
            raise PermissionError(f"inference guard: raw SoccerMon files are not opened in dev mode: {p}")

    sys.addaudithook(hook)
    return counters


def runtime():
    import numpy as np
    import pandas as pd
    import torch
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    if env != LOCKED_ENV:
        raise Refused(f"Not the locked .venv-mlp environment: {env} != {LOCKED_ENV}")
    if Path(sys.prefix).resolve() != (ROOT / ".venv-mlp").resolve():
        raise Refused(f"Interpreter prefix {sys.prefix} is not the locked .venv-mlp")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {**env, "executable": sys.executable, "prefix": sys.prefix, "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "device": "cpu", "dont_write_bytecode": sys.dont_write_bytecode}


# ---------------------------------------------------------------- data
def dev_calendar():
    """Frozen calendar rows dated <= 2021-09-30 only; later rows are discarded as text, never parsed."""
    import numpy as np
    import pandas as pd
    kept, dropped = [], 0
    with open(PIPELINE / "athlete_days.csv", newline="", encoding="utf-8") as f:
        header = f.readline()
        di = next(csv.reader([header])).index("date")
        for line in f:
            date = line.split(",", di + 1)[di]          # first columns contain no quoted commas (checked below)
            if len(date) != 10 or date[4] != "-":
                raise Refused("Unexpected athlete_days.csv layout; refusing to parse")
            if date > VAL_END:
                dropped += 1
                continue
            kept.append(line)
    day = pd.read_csv(_io.StringIO(header + "".join(kept)), parse_dates=["date"])
    if day.date.max() > pd.Timestamp(VAL_END):
        raise Refused("Date filter failed")
    day["day_index"] = np.arange(len(day), dtype="int64")   # stable row index of THIS (truncated) table
    return day, {"rows_kept": len(day), "rows_after_2021_09_30_discarded_unparsed": dropped,
                 "max_date_loaded": str(day.date.max().date())}


def frozen_cfg():
    from synth_v0.calendar_pipeline import CalendarConfig
    contract = json.loads((PIPELINE / "pipeline_contract.json").read_text())
    cfg = CalendarConfig(**{k: v for k, v in contract["config"].items() if k != "effective_purge_days"})
    if cfg != CalendarConfig():
        raise Refused("Pipeline contract differs from the frozen CalendarConfig")
    return cfg


def dev_windows():
    import numpy as np
    import pandas as pd
    from synth_v0.calendar_features import CalendarWindows, DayStandardizer, gather_windows
    from synth_v0.calendar_pipeline import build_window_manifest
    day, read_info = dev_calendar()
    cfg = frozen_cfg()
    manifest = build_window_manifest(day, cfg)
    sel = manifest[manifest.cohort_inclusive & manifest.split.eq("val")]
    dates = pd.to_datetime(sel.target_date)
    if dates.min() < pd.Timestamp(VAL_START) or dates.max() > pd.Timestamp(VAL_END):
        raise Refused("dev-reproduction refuses targets outside 2021-07-08..2021-09-30")
    scaler = DayStandardizer.from_dict(json.loads(NORMALIZER.read_text()))
    windows = gather_windows(day, sel, scaler, cfg)
    # Input identity checks against the frozen development pack and manifest (checks only, not inputs).
    saved_ids = pd.read_csv(DEV_MANIFEST, usecols=["window_id"]).window_id.to_numpy(str)
    with np.load(DEV_TENSORS, allow_pickle=False) as z:
        identical = {k: bool(np.array_equal(getattr(windows, k), z[k], equal_nan=np.issubdtype(z[k].dtype, np.floating)))
                     for k in CalendarWindows.__dataclass_fields__}
    checks = {"windows": int(len(windows.window_id)), "athletes": int(len(np.unique(windows.athlete_id))),
              "window_ids_equal_frozen_validation_manifest": bool(np.array_equal(windows.window_id, saved_ids)),
              "tensor_fields_equal_frozen_validation_pack": identical, **read_info}
    if not checks["window_ids_equal_frozen_validation_manifest"] or not all(identical.values()):
        raise Refused(f"Rebuilt validation inputs differ from the frozen pack: {checks}")
    return windows, scaler, checks


# ---------------------------------------------------------------- models
def predict_all(windows, scaler):
    """All 24 frozen model fits + both baselines on one CalendarWindows pack. Eval only."""
    import numpy as np
    import pandas as pd
    import torch
    from synth_v0.supervised_attention import prepare_inputs
    from synth_v0 import jepa_training as v0_train, jepa_attention as v0_jepa
    from synth_v1.stage2 import training as s2_train, losses as s2_losses
    from synth_v1.stage2.probes import FrozenProbe, CapacityMLP, predict_probe
    from synth_v0.calendar_baselines import MeanReference, history_predictions

    x = prepare_inputs(windows, "both")
    preds, meta = {}, {}
    with torch.no_grad():
        for d in (16, 64):
            for e in (0, 1, 2):
                base = RUN / f"d{d}" / "both" / f"encoder_seed_{e}"
                if d == 16:
                    model, ckpt = v0_train.reload_checkpoint(base / "best_checkpoint.pt", "both")
                    reps = v0_jepa.extract_representations(model, x)
                else:
                    model, ckpt = s2_train.reload_checkpoint(base / "best_checkpoint.pt", "both")
                    reps = s2_losses.extract_representations(model, x)
                if model.training or any(p.grad is not None for p in model.parameters()):
                    raise Refused("Encoder not frozen/eval-only")
                z = reps["prediction"]
                ridge = FrozenProbe.load(base / "selected_prediction_probe.npz")
                preds[f"d{d}_ridge_e{e}"] = ridge.predict(z)
                zx = (z.astype(float) - ridge.feature_mean) / ridge.feature_scale
                meta[f"d{d}_e{e}"] = {"checkpoint_version": ckpt["version"], "selected_epoch": int(ckpt["epoch"]),
                                      "ridge_alphas": ridge.alphas.tolist()}
                for p in (0, 1, 2):
                    sel = torch.load(base / f"probe_seed_{p}" / "selected_mlp.pt", map_location="cpu", weights_only=True)
                    if not (np.array_equal(np.asarray(sel["feature_mean"]), ridge.feature_mean) and
                            np.array_equal(np.asarray(sel["feature_scale"]), ridge.feature_scale)):
                        raise Refused("MLP feature transform differs from the Ridge transform")
                    mlp = CapacityMLP(d)
                    mlp.load_state_dict(sel["model_state"], strict=True)
                    mlp.requires_grad_(False)
                    mlp.eval()
                    preds[f"d{d}_mlp_e{e}_p{p}"] = predict_probe(mlp, zx, scaler.wellness_mean, scaler.wellness_scale)
                    meta[f"d{d}_e{e}_p{p}"] = {"selected_epoch": int(sel["epoch"])}
                    del sel
                del model, ckpt
    table = pd.read_csv(ATHLETE_MEANS).set_index("athlete_id")[WELLNESS]
    means = MeanReference(table, scaler.wellness_mean.copy(), set(table.index))
    base_preds, _ = history_predictions(windows, means)
    preds["rolling_mean_7d"], preds["persistence"] = base_preds["rolling_mean_7d"], base_preds["persistence"]
    gc.collect()
    optimizers = sum(isinstance(o, torch.optim.Optimizer) for o in gc.get_objects())
    if optimizers:
        raise Refused(f"{optimizers} optimizer object(s) exist")
    meta["_eval_checks"] = {"torch_no_grad": True, "optimizer_objects": optimizers, "grad_enabled_after": torch.is_grad_enabled()}
    return preds, meta


def predictions_table(preds, windows, scaler):
    import numpy as np
    import pandas as pd
    from . import io as cio
    n = len(windows.window_id)
    dates = pd.to_datetime(windows.target_date).strftime("%Y-%m-%d").to_numpy()
    frames = []
    for fit, p in preds.items():
        p = np.asarray(p, float)
        if p.shape != (n, 7) or not np.isfinite(p).all():
            raise Refused(f"{fit}: malformed predictions")
        frames.append(pd.DataFrame({"fit_id": fit, "athlete": np.tile(windows.athlete_id, 7), "target_date": np.tile(dates, 7),
                                    "variable": np.repeat(WELLNESS, n), "y_true": windows.y_raw.T.ravel(),
                                    "y_pred": p.T.ravel(), "target_sd": np.repeat(scaler.wellness_scale, n)}))
    table = pd.concat(frames, ignore_index=True)[cio.PREDICTION_COLUMNS]
    cio.validate_predictions(table)
    return table


# ---------------------------------------------------------------- confirmation-mode gate
def annex_gate(annex, unseal, freeze_dir=None):
    """Raise Refused unless: annex file exists, its SHA-256 is listed under "source_annexes" in a
    FREEZE_*.json in freeze_dir, and unseal is True. Returns the matching freeze record."""
    freeze_dir = Path(freeze_dir) if freeze_dir else ROOT / "confirmation_prep"
    if annex is None:
        raise Refused("confirmation mode requires --annex <approved source-annex file>")
    annex = Path(annex)
    if not annex.is_file():
        raise Refused(f"source annex not found: {annex}")
    digest = sha256(annex)
    listed = None
    for f in sorted(freeze_dir.glob("FREEZE_*.json")):
        rec = json.loads(f.read_text())
        if digest in (rec.get("source_annexes") or {}).values():
            listed = f
    if listed is None:
        raise Refused(f"source annex sha256 {digest} is not listed under source_annexes in any FREEZE file")
    if unseal is not True:
        raise Refused("confirmation mode requires the explicit --unseal flag")
    return {"annex": str(annex), "annex_sha256": digest, "freeze_file": str(listed)}


def confirmation_windows(annex_record):  # pragma: no cover - cannot run before an approved annex exists
    """Fresh export -> frozen loader -> ingest checks -> eligibility -> frozen gather (val-labelled fresh window)."""
    import pandas as pd
    from synth_v0.calendar_features import DayStandardizer, gather_windows
    from synth_v0.calendar_pipeline import CalendarConfig, build_window_manifest
    from synth_v0.soccermon import load_native_subjective
    from . import eligibility as el
    from . import io as cio
    annex = json.loads(Path(annex_record["annex"]).read_text())
    if annex.get("adapter") != "soccermon_native":
        raise Refused("Only the frozen SoccerMon-native adapter is implemented; other sources need an approved adapter")
    source = load_native_subjective(annex["export_root"])
    cio.check_export_keys(source.wellness.loc[source.wellness.wellness_reported, ["athlete_id", "date"]],
                          source.sessions[["athlete_id", "date"]])
    roster = pd.read_csv(annex["roster_csv"], parse_dates=["membership_start", "membership_end"])
    elig, day, _ = el.build_eligibility(source, roster, annex["first_target_date"], annex["last_target_date"])
    first, last = pd.Timestamp(annex["first_target_date"]), pd.Timestamp(annex["last_target_date"])
    # The frozen gather accepts only train/val-labelled windows (calendar_features.py:143-151); the fresh
    # period is labelled "val" through CalendarConfig parameters only. H and G_cap stay frozen.
    cfg = CalendarConfig(val_start=str((first - pd.Timedelta(days=7)).date()), val_end=str(last.date()),
                         test_start=str((last + pd.Timedelta(days=1)).date()), test_end=str((last + pd.Timedelta(days=31)).date()))
    if (cfg.history_days, cfg.days_since_cap) != (7, 28):
        raise Refused("Frozen H/G_cap changed")
    manifest = build_window_manifest(day, cfg)
    keys = set(map(tuple, elig.loc[elig.code.isin(["", "X5"]), ["athlete", "target_date"]].itertuples(index=False)))
    sel = manifest[[(a, pd.Timestamp(d)) in keys for a, d in zip(manifest.athlete_id, manifest.target_date)]]
    scaler = DayStandardizer.from_dict(json.loads(NORMALIZER.read_text()))
    return gather_windows(day, sel, scaler, cfg), scaler, elig


# ---------------------------------------------------------------- entry point
def run(mode, out_dir, annex=None, unseal=False):
    out = Path(out_dir).resolve()
    if not out.is_relative_to(OUTPUT_ROOT.resolve()) or out == OUTPUT_ROOT.resolve():
        raise Refused(f"Output must be a new directory under {OUTPUT_ROOT}")
    if out.exists():
        raise Refused("Refusing to reuse an existing run directory")
    gate = None
    if mode == "confirmation":
        gate = annex_gate(annex, unseal)                 # refuses before anything is loaded
    elif mode != "dev-reproduction":
        raise Refused(f"Unknown mode {mode}")
    env = runtime()
    files = artifact_set(mode)
    before = hash_all(files)
    pinned = check_manifest_pins(before)
    out.mkdir(parents=True)
    counters = install_guard(out, mode)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if mode == "dev-reproduction":
        windows, scaler, checks = dev_windows()
        elig = None
    else:  # pragma: no cover
        windows, scaler, elig = confirmation_windows(gate)
        checks = {"windows": int(len(windows.window_id))}
    preds, model_meta = predict_all(windows, scaler)
    table = predictions_table(preds, windows, scaler)
    after = hash_all(files)
    changed = sorted(k for k in before if before[k] != after[k])
    if changed:
        raise Refused(f"ARTIFACTS CHANGED DURING INFERENCE: {changed}")
    table.to_csv(out / "predictions.csv", index=False, lineterminator="\n", float_format=None)
    if elig is not None:  # pragma: no cover
        elig.assign(target_date=elig.target_date.dt.strftime("%Y-%m-%d")).to_csv(out / "eligibility.csv", index=False, lineterminator="\n")
    meta = {"mode": mode, "started_utc": started, "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "runtime": env, "input_checks": checks, "models": model_meta, "fits": sorted(preds),
            "artifact_sha256_before": before, "artifact_sha256_after": after, "artifacts_unchanged": True,
            "manifest_pinned_artifacts_verified": len(pinned), "guard_denied_opens": counters["denied"],
            "confirmation_gate": gate, "predictions_sha256": sha256(out / "predictions.csv")}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["dev-reproduction", "confirmation"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--annex")
    ap.add_argument("--unseal", action="store_true")
    a = ap.parse_args(argv)
    try:
        meta = run(a.mode, a.out, a.annex, a.unseal)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: meta[k] for k in ("mode", "fits", "artifacts_unchanged", "input_checks")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
