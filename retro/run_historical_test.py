"""Phase-2 entry point of RETRO_PROTOCOL_v1.1: retrospective scoring on the PREVIOUSLY EXPOSED V0 test period.

Refuses to run unless ALL hold (checked before anything is loaded):
  - retro_prep/RETRO_FREEZE_v1.1.json exists;
  - SHA-256 of retro_prep/RETRO_PROTOCOL_v1.1.md (and of every file listed under code_sha256) matches it;
  - the flag --run-historical-test is given;
  - --first-target 2021-10-08 --last-target 2021-12-31 exactly;
  - the output is a NEW directory directly under retro_prep/runs/;
  - no earlier run folder holds a STAGE_2B_STARTED.json marker (Stage-2 models are scored on the test period
    at most once; a run that stopped in 2a never wrote the marker).

Order: 2a pipeline check (rebuild 1,671 / 45 test windows; re-score the KNOWN V0 models and baselines, and the
Stage-2 16D + Ridge fits from their run_002 paths; every metric within 1e-6 of the saved/listed V0 values) -> 2b Stage-2 scoring, once, only if 2a passed -> 2c report.
Frozen code is imported, never copied: synth_v0.locked_test (test window rebuild, V0 reload/predict, baselines),
run_calendar_baselines.load_verified_pipeline, confirmation.inference (predict_all, guard, runtime, hashing),
confirmation.metric / seeds / bootstrap (via retro.analysis).

Usage (only after a message beginning "PHASE 2 AUTHORIZED"):
  .venv-mlp/Scripts/python.exe -B -s -m retro.run_historical_test --run-historical-test \
      --first-target 2021-10-08 --last-target 2021-12-31
"""
import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
FREEZE_REL = "retro_prep/RETRO_FREEZE_v1.1.json"
PROTOCOL_REL = "retro_prep/RETRO_PROTOCOL_v1.1.md"
RUNS_REL = "retro_prep/runs"
LOCK_NAME = "STAGE_2B_STARTED.json"   # written inside a run folder immediately before 2b
TEST_START, TEST_END = "2021-10-08", "2021-12-31"
EXPECTED_WINDOWS, EXPECTED_ATHLETES = 1671, 45
TOL = 1e-6
V0_TEST_METRICS_SHA256 = "de3fd0e7ea2431fbc6dbacb705f81a0c77b3ec3502b256d37aff30e5664d7687"
V0_TEST_MANIFEST_SHA256 = "8d29b78b96ee118a01f23aa4bdf4599dd3abc289ef7caa6cf6a2941a9c3482b3"
V0_NEURAL = ("jepa_both", "concat_both", "attention_both", "gru_both", "mlp_both", "attention_wellness_only")
V0_LISTED = {"concat_both": 0.585765, "attention_both": 0.589111, "gru_both": 0.591781, "rolling_mean_7d": 0.598357,
             "mlp_both": 0.605899, "jepa_both": 0.615212, "persistence": 0.617890, "attention_wellness_only": 0.595419}
E_KINDS = ("concat", "attention", "gru")


class Refused(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")


# ------------------------------------------------------------------ gate (no data, no models)
def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-historical-test", action="store_true")
    ap.add_argument("--first-target")
    ap.add_argument("--last-target")
    ap.add_argument("--out", help="new directory directly under retro_prep/runs/ (default: timestamped)")
    return ap.parse_args(argv)


def gate(args, root=ROOT):
    """Raise Refused unless every precondition holds. Returns (freeze record, output dir)."""
    root = Path(root).resolve()
    freeze_p = root / FREEZE_REL
    if not freeze_p.is_file():
        raise Refused(f"{FREEZE_REL} does not exist")
    freeze = json.loads(freeze_p.read_text(encoding="utf-8"))
    proto = root / PROTOCOL_REL
    if not proto.is_file() or sha256(proto) != freeze.get("sha256", {}).get(PROTOCOL_REL):
        raise Refused("protocol SHA-256 does not match RETRO_FREEZE_v1.json")
    bad = [p for p, h in freeze.get("code_sha256", {}).items() if not (root / p).is_file() or sha256(root / p) != h]
    if bad:
        raise Refused(f"frozen retro files changed: {bad}")
    if args.run_historical_test is not True:
        raise Refused("the explicit flag --run-historical-test is required")
    if (args.first_target, args.last_target) != (TEST_START, TEST_END):
        raise Refused(f"requested dates must be exactly {TEST_START}..{TEST_END}, got {args.first_target}..{args.last_target}")
    runs = (root / RUNS_REL).resolve()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out).resolve() if args.out else runs / f"historical_{stamp}"
    if out.parent != runs:
        raise Refused(f"output must be a new directory directly under {runs}")
    if out.exists():
        raise Refused("refusing to reuse an existing run directory")
    if runs.is_dir() and any(runs.glob(f"*/{LOCK_NAME}")):
        raise Refused("Stage-2 models were already scored on the test period (2b marker exists); re-scoring is forbidden")
    return freeze, out


# ------------------------------------------------------------------ orchestration (injectable for tests)
def execute(out, stage_2a, stage_2b, stage_2c):
    """2a -> (abort | 2b -> 2c). Writes only inside out."""
    out = Path(out)
    a = stage_2a()
    write_json(out / "2a_pipeline_check.json", a["record"])
    if not a["record"]["passed"]:
        write_json(out / "STATUS.json", {"status": "ABORTED_2A_FAILED", "stage_2b_run": False})
        return {"status": "ABORTED_2A_FAILED", "stage_2b_run": False}
    with (out / LOCK_NAME).open("x", encoding="utf-8") as f:     # irreversible: 2b happens at most once
        json.dump({"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "no_rerun": True}, f)
    b = stage_2b(a)
    stage_2c(a, b)
    write_json(out / "STATUS.json", {"status": "COMPLETED", "stage_2b_run": True})
    return {"status": "COMPLETED", "stage_2b_run": True}


# ------------------------------------------------------------------ real stages
def read_v0_reference(root=ROOT):
    """Saved per-fit V0 test metrics (inclusive, ALL, equal_athlete_MAE_std) and the V0 test window keys.
    Read and hash-checked BEFORE the guard (which refuses any later read of final-test material)."""
    final = Path(root) / "analysis" / "final_test_h7"
    p, m = final / "test_metrics.csv", final / "test_window_manifest.csv"
    if sha256(p) != V0_TEST_METRICS_SHA256 or sha256(m) != V0_TEST_MANIFEST_SHA256:
        raise Refused("saved V0 test records differ from the preflight hashes")
    with open(m, newline="") as f:
        keys = [r["window_id"] for r in csv.DictReader(f)]
    ref = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["cohort"] == "inclusive" and r["variable"] == "ALL":
                ref[(r["model_name"], r["seed"])] = (float(r["equal_athlete_MAE_std"]), int(r["windows"]), int(r["athletes"]))
    return ref, keys


def build_test_windows(v0_keys):
    import json as _j
    import numpy as np
    from run_calendar_baselines import load_verified_pipeline
    from synth_v0 import locked_test as lt
    from synth_v0.calendar_features import DayStandardizer
    analysis = ROOT / "analysis"
    day, original, cfg, _, _ = load_verified_pipeline(analysis / "pipeline_h7")
    manifest = original.loc[original.split.eq("test") & original.cohort_inclusive].reset_index(drop=True)
    lt.check_test_manifest(manifest, original, cfg)
    scaler_bytes = (analysis / "baselines_h7" / "normalization.json").read_bytes()
    if scaler_bytes != (analysis / "jepa_attention_h7" / "normalization.json").read_bytes():
        raise Refused("baseline and JEPA normalizers differ")
    scaler = DayStandardizer.from_dict(_j.loads(scaler_bytes))
    windows = lt.gather_locked_windows(day, manifest, scaler, cfg)
    info = {"windows": int(len(windows.window_id)), "athletes": int(len(np.unique(windows.athlete_id))),
            "keys_equal_v0_manifest": bool(np.array_equal(windows.window_id, np.asarray(v0_keys, str))),
            "first_target": str(windows.target_date.min()), "last_target": str(windows.target_date.max())}
    return windows, scaler, day, original, info


def v0_predictions(windows, scaler):
    import random
    import numpy as np
    import torch
    from synth_v0 import locked_test as lt
    from synth_v0.mlp_data import read_json
    roots = {n: ROOT / "analysis" / d for n, d in lt.ROOT_NAMES.items()}
    protocols = {n: read_json(roots[n] / ("mlp_protocol.json" if n == "mlp" else "protocol.json")) for n in ("mlp", "gru", "attention", "jepa")}
    preds = {}
    for spec in lt.model_specs():
        if spec.name not in V0_NEURAL:
            continue
        random.seed(spec.seed); np.random.seed(spec.seed); torch.manual_seed(spec.seed)
        model, probe, _ = lt.load_selected(spec, roots, protocols)
        model._historical_requires_grad_flags = {n: p.requires_grad for n, p in model.named_parameters()}
        before = lt.state_digest(model)
        preds[(spec.name, str(spec.seed))] = lt.predict_selected(spec, model, probe, windows, scaler)
        if lt.state_digest(model) != before:
            raise Refused("V0 model tensor state changed during inference")
        del model
    means, ridges = lt.load_baselines(roots, scaler)
    base = lt.baseline_predictions(windows, means, ridges)
    preds[("rolling_mean_7d", "")], preds[("persistence", "")] = base["rolling_mean_7d"], base["persistence"]
    return preds


def stage2_d16_ridge(windows):
    """Stage-2 16D + Ridge fits from their own run_002 paths, with the same frozen calls as
    confirmation.inference.predict_all (16D branch). These are KNOWN (previously exposed) models."""
    import torch
    from confirmation import inference
    from synth_v0 import jepa_attention as v0_jepa, jepa_training as v0_train
    from synth_v0.supervised_attention import prepare_inputs
    from synth_v1.stage2.probes import FrozenProbe
    x = prepare_inputs(windows, "both")
    preds = {}
    with torch.no_grad():
        for e in (0, 1, 2):
            base = inference.RUN / "d16" / "both" / f"encoder_seed_{e}"
            model, _ = v0_train.reload_checkpoint(base / "best_checkpoint.pt", "both")
            if model.training or any(p.grad is not None for p in model.parameters()):
                raise Refused("Stage-2 16D encoder not frozen/eval-only")
            z = v0_jepa.extract_representations(model, x)["prediction"]
            preds[e] = FrozenProbe.load(base / "selected_prediction_probe.npz").predict(z)
            del model
    return preds


def pipeline_check(info, scores, reference, d16=None):
    """scores/reference keyed by (model_name, seed). Per-fit vs saved; seed means vs the protocol table.
    d16: {seed: Stage-2 16D + Ridge metric}; each vs saved jepa_both seed, seed mean vs 0.615212 (v1.1)."""
    import numpy as np
    rows = []
    if d16 is not None:
        for s, v in sorted(d16.items()):
            ref = reference.get(("jepa_both", str(s)))
            refv = ref[0] if ref else float("nan")
            rows.append({"name": f"stage2 d16_ridge_e{s} vs saved jepa_both/s{s}", "new": v, "reference": refv,
                         "abs_diff": abs(v - refv), "pass": bool(abs(v - refv) <= TOL)})
        mean = float(np.mean([d16[s] for s in (0, 1, 2)])) if set(d16) == {0, 1, 2} else float("nan")
        listed = V0_LISTED["jepa_both"]
        rows.append({"name": "stage2 d16_ridge seed mean (protocol 0.615212)", "new": mean, "reference": listed,
                     "abs_diff": abs(mean - listed), "pass": bool(abs(mean - listed) <= TOL)})
    for key, new in sorted(scores.items()):
        ref = reference.get(key)
        refv = ref[0] if ref else float("nan")
        diff = abs(new - refv)
        rows.append({"name": f"{key[0]}{'/s' + key[1] if key[1] else ''} (saved)", "new": new, "reference": refv,
                     "abs_diff": diff, "pass": bool(diff <= TOL)})
    for model, listed in V0_LISTED.items():
        vals = [v for (m, _), v in scores.items() if m == model]
        mean = float(np.mean(vals)) if vals else float("nan")
        diff = abs(mean - listed)
        rows.append({"name": f"{model} seed mean (protocol)", "new": mean, "reference": listed, "abs_diff": diff, "pass": bool(diff <= TOL)})
    passed = (info["windows"] == EXPECTED_WINDOWS and info["athletes"] == EXPECTED_ATHLETES and info["keys_equal_v0_manifest"]
              and info["first_target"] == TEST_START and info["last_target"] == TEST_END and all(r["pass"] for r in rows))
    return {**info, "tolerance": TOL, "rows": rows, "passed": bool(passed)}


def real_stage_2a(reference, v0_keys):
    def run():
        from confirmation import metric
        from confirmation._frozen import frozen_target_sd
        import numpy as np
        windows, scaler, day, original, info = build_test_windows(v0_keys)
        sd = frozen_target_sd()
        if not np.array_equal(sd, scaler.wellness_scale):
            raise Refused("frozen target SDs differ from the V0 scaler")
        preds = v0_predictions(windows, scaler)
        scores = {k: float(metric.score(windows.y_raw, p, windows.athlete_id, sd)) for k, p in preds.items()}
        d16 = {e: float(metric.score(windows.y_raw, p, windows.athlete_id, sd)) for e, p in stage2_d16_ridge(windows).items()}
        record = pipeline_check(info, scores, reference, d16)
        return {"record": record, "windows": windows, "day": day, "original": original, "v0_predictions": preds, "v0_scores": scores}
    return run


def real_stage_2b(out):
    def run(a):
        import numpy as np
        import pandas as pd
        from confirmation import inference, metric
        from confirmation._frozen import frozen_target_sd
        from synth_v0.calendar_features import DayStandardizer
        from . import analysis, preflight
        windows = a["windows"]
        scaler = DayStandardizer.from_dict(json.loads(inference.NORMALIZER.read_text()))
        preds, meta = inference.predict_all(windows, scaler)
        sd = frozen_target_sd()
        for b in ("rolling_mean_7d", "persistence"):
            if not np.array_equal(preds[b], a["v0_predictions"][(b, "")]):
                raise Refused(f"{b}: Stage-2 baseline predictions differ from the 2a V0 baseline predictions")
        cons = [abs(metric.score(windows.y_raw, preds[f"d16_ridge_e{s}"], windows.athlete_id, sd) - a["v0_scores"][("jepa_both", str(s))])
                for s in (0, 1, 2)]
        for kind in E_KINDS:
            for s in (0, 1, 2):
                preds[f"v0_{kind}_both_s{s}"] = a["v0_predictions"][(f"{kind}_both", str(s))]
        dates = np.asarray(windows.target_date).astype("datetime64[D]")
        results, athlete_level = analysis.analyse(windows.y_raw, preds, windows.athlete_id, dates, sd)
        # Athlete-level material stays in the run folder only (never committed).
        frames = [pd.DataFrame({"fit_id": f, "window_id": windows.window_id,
                                **{f"pred_{v}": np.asarray(p)[:, i] for i, v in enumerate(analysis.WELLNESS)}})
                  for f, p in preds.items()]
        pd.concat(frames, ignore_index=True).to_csv(out / "forecasts.csv", index=False, lineterminator="\n")
        write_json(out / "athlete_level.json", athlete_level)
        return {"populations": results, "model_meta": meta,
                "consistency": {"max_abs_diff": float(max(cons)), "pass": bool(max(cons) <= TOL)},
                "windows": preflight.exclusion_counts(a["day"], a["original"])}
    return run


def real_stage_2c(out):
    def run(a, b):
        from . import report
        results = {"pipeline_check": a["record"], "consistency": b["consistency"], "windows": b["windows"],
                   "populations": b["populations"]}
        write_json(out / "results.json", {**results, "model_meta": b["model_meta"]})
        (out / "RETRO_REPORT.md").write_text(report.render(results), encoding="utf-8")
    return run


def run(argv=None):
    args = parse(argv)
    freeze, out = gate(args)
    from confirmation import inference          # hash-verifies pinned frozen files
    env = inference.runtime()                   # locked .venv-mlp, 1 thread, deterministic
    files = inference.artifact_set("retrospective") + v0_artifacts()
    before = inference.hash_all(files)
    pinned = inference.check_manifest_pins(before)
    reference, v0_keys = read_v0_reference()
    out.mkdir(parents=True)
    write_json(out / "RUN_START.json", {"protocol": PROTOCOL_REL, "freeze_sha256": sha256(ROOT / FREEZE_REL),
                                        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    counters = inference.install_guard(out, "retrospective")
    status = execute(out, real_stage_2a(reference, v0_keys), real_stage_2b(out), real_stage_2c(out))
    after = inference.hash_all(files)
    changed = sorted(k for k in before if before[k] != after[k])
    write_json(out / "run_metadata.json", {"runtime": env, "status": status, "artifacts_hashed": len(before),
                                           "manifest_pinned_verified": len(pinned), "artifacts_changed": changed,
                                           "guard_denied_opens": counters["denied"],
                                           "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    if changed:
        raise Refused(f"ARTIFACTS CHANGED DURING THE RUN: {changed}")
    return status


def v0_artifacts():
    a = ROOT / "analysis"
    files = [a / "pipeline_h7" / n for n in ("athlete_days.csv", "window_manifest.csv", "verification.json", "pipeline_contract.json", "athlete_folds.json")]
    files += [a / "baselines_h7" / n for n in ("normalization.json", "athlete_training_means.csv", "ridge_both.npz",
                                               "ridge_wellness_only.npz", "ridge_validation_selection.csv")]
    roots = {"jepa": a / "jepa_attention_h7", "attention": a / "supervised_attention_h7", "gru": a / "supervised_gru_h7", "mlp": a / "supervised_mlp_h7"}
    dirs = [roots["jepa"] / "both", roots["attention"] / "concat_both", roots["attention"] / "attention_both",
            roots["attention"] / "attention_wellness_only", roots["gru"] / "both", roots["mlp"] / "both"]
    for d in dirs:
        for s in (0, 1, 2):
            files.append(d / f"seed_{s}" / "best_checkpoint.pt")
            if d.parent == roots["jepa"]:
                files.append(d / f"seed_{s}" / "selected_prediction_probe.npz")
    return files


def main(argv=None):
    try:
        status = run(argv)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(json.dumps(status))
    return 0 if status["status"] == "COMPLETED" else 3


if __name__ == "__main__":
    sys.exit(main())
