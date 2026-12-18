"""Development reproduction test (stage Part C). Compares an inference.py dev-reproduction run with the
SAVED Stage-2 validation predictions and saved baseline predictions. Read-only; no inference.

Pass criterion: every metric (per fit and seed mean) within 1e-6 of the saved value. Prediction
differences are reported in full (max and 99th percentile of |new - saved| per fit).

Usage: .venv-mlp/Scripts/python.exe -B -s confirmation_prep/reproduction_test.py <run_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from confirmation import metric, seeds  # noqa: E402
from confirmation import io as cio  # noqa: E402
from confirmation._frozen import WELLNESS, frozen_target_sd  # noqa: E402

RUN = ROOT / "analysis/v1/stage2_capacity/run_002"
SAVED_MEANS = {"d16_ridge": 0.589958, "d64_ridge": 0.572210, "d16_mlp": 0.581728, "d64_mlp": 0.561479}
TOL = 1e-6


def saved_frame(fit):
    if fit.startswith("d"):
        d, kind, e = fit[1:3], fit.split("_")[1], fit.split("_")[2][1]
        base = RUN / f"d{d}/both/encoder_seed_{e}"
        path = base / "predictions_validation_ridge.csv" if kind == "ridge" else base / f"probe_seed_{fit[-1]}/predictions_validation.csv"
        f = pd.read_csv(path, float_precision="round_trip")
    else:
        path = ROOT / "analysis/baselines_h7/validation_predictions.csv"
        f = pd.read_csv(path, float_precision="round_trip")
        f = f[f.model == fit]
    d = pd.to_datetime(f.target_date)
    if (d >= pd.Timestamp("2021-10-01")).any() or d.min() < pd.Timestamp("2021-07-08") or d.max() > pd.Timestamp("2021-09-30"):
        raise SystemExit(f"ABORT: non-validation date in {path}")
    return f.sort_values(["athlete_id", "target_date"]).reset_index(drop=True), path


def main(run_dir):
    run_dir = Path(run_dir).resolve()
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    if hashlib.sha256((run_dir / "predictions.csv").read_bytes()).hexdigest() != meta["predictions_sha256"]:
        raise SystemExit("predictions.csv differs from its recorded hash")
    new = cio.validate_predictions(pd.read_csv(run_dir / "predictions.csv", float_precision="round_trip"))
    sd = frozen_target_sd()
    fs = pd.read_csv(RUN / "fit_scores.csv")
    fs = fs[fs.variant == "both"]
    hist = {r["reference"]: r["mean_mae"] for r in json.loads((RUN / "historical_comparators.json").read_text())}
    rows, ok, new_scores, saved_scores = [], True, {}, {}
    for fit in sorted(new.fit_id.unique()):
        t, p, ids, dates = cio.wide(new, fit)
        s, path = saved_frame(fit)
        st = s[[f"truth_{v}" for v in WELLNESS]].to_numpy(float)
        sp = s[[f"prediction_{v}" for v in WELLNESS]].to_numpy(float)
        if not (np.array_equal(s.athlete_id.to_numpy(str), ids) and
                np.array_equal(pd.to_datetime(s.target_date).to_numpy("datetime64[D]"), dates) and np.array_equal(st, t)):
            raise SystemExit(f"{fit}: keys or truth differ from saved")
        diff = np.abs(p - sp)
        m_new, m_saved = metric.score(t, p, ids, sd), metric.score(st, sp, ids, sd)
        if fit.startswith("d"):
            dd, kind = int(fit[1:3]), fit.split("_")[1]
            e = int(fit.split("_")[2][1])
            q = fs[(fs.dimension == dd) & (fs.probe == kind) & (fs.encoder_seed == e)]
            if kind == "mlp":
                q = q[q.probe_seed == int(fit[-1])]
            reference = float(q.primary_mae.iloc[0])
            ref_src = "fit_scores.csv"
        else:
            reference, ref_src = float(hist[fit]), "historical_comparators.json"
        dm = abs(m_new - reference)
        ok &= dm <= TOL and abs(m_saved - reference) <= TOL
        new_scores[fit], saved_scores[fit] = m_new, reference
        rows.append({"fit": fit, "n_values": int(diff.size), "pred_abs_diff_max": float(diff.max()),
                     "pred_abs_diff_p99": float(np.quantile(diff, 0.99)), "pred_exactly_equal_fraction": float((diff == 0).mean()),
                     "metric_new": m_new, "metric_saved": reference, "metric_saved_source": ref_src,
                     "metric_abs_diff": dm, "pass": bool(dm <= TOL)})
    agg_new, means = seeds.aggregate(new_scores), []
    for m, saved in SAVED_MEANS.items():
        d = abs(float(agg_new[m]) - saved)
        ok &= d <= TOL
        means.append({"model": m, "new": float(agg_new[m]), "saved": saved, "abs_diff": d, "pass": bool(d <= TOL)})
    res = {"passed": bool(ok), "tolerance": TOL, "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
           "per_fit": rows, "seed_means": means, "runtime": meta["runtime"],
           "artifacts_unchanged": meta["artifacts_unchanged"],
           "artifact_sha256_before_after_identical": meta["artifact_sha256_before"] == meta["artifact_sha256_after"],
           "n_artifacts_hashed": len(meta["artifact_sha256_before"]), "input_checks": meta["input_checks"],
           "eval_checks": meta["models"]["_eval_checks"], "guard_denied_opens": meta["guard_denied_opens"]}
    out = ROOT / "confirmation_prep"
    json.dump(res, open(out / "reproduction_results.json", "w"), indent=1)
    L = ["# Development reproduction report", "",
         "> Frozen-model inference (`confirmation/inference.py`, mode dev-reproduction) on the development VALIDATION period "
         "(2021-07-08..2021-09-30) only, compared with the SAVED Stage-2 predictions and saved baseline predictions. "
         "Pipeline reproduction only; not confirmation evidence.", "",
         f"**Result: {'PASSED' if ok else 'FAILED'}** (metric tolerance {TOL}).", "",
         "## Run", "",
         f"- Run directory: `{res['run_dir']}`; predictions sha256 `{meta['predictions_sha256']}`",
         f"- Runtime: python {meta['runtime']['python']}, torch {meta['runtime']['torch']}, numpy {meta['runtime']['numpy']}, "
         f"pandas {meta['runtime']['pandas']}; threads {meta['runtime']['torch_num_threads']} (interop {meta['runtime']['torch_num_interop_threads']}); "
         f"deterministic algorithms {meta['runtime']['deterministic_algorithms']}; device cpu; `{meta['runtime']['executable']}`",
         f"- Inputs: {meta['input_checks']['windows']} windows, {meta['input_checks']['athletes']} athletes; calendar rows kept "
         f"{meta['input_checks']['rows_kept']}, rows after 2021-09-30 discarded unparsed {meta['input_checks']['rows_after_2021_09_30_discarded_unparsed']}, "
         f"max date loaded {meta['input_checks']['max_date_loaded']}",
         f"- Rebuilt windows equal the frozen validation manifest: {meta['input_checks']['window_ids_equal_frozen_validation_manifest']}; "
         f"all 14 tensor fields equal the frozen validation pack: {all(meta['input_checks']['tensor_fields_equal_frozen_validation_pack'].values())}",
         f"- Eval checks: no_grad {res['eval_checks']['torch_no_grad']}, optimizer objects {res['eval_checks']['optimizer_objects']}; "
         f"guard-denied opens {res['guard_denied_opens']}",
         f"- Artifacts hashed before and after: {res['n_artifacts_hashed']}; identical: {res['artifact_sha256_before_after_identical']}", "",
         "## Per fit", "", "| Fit | max abs pred diff | p99 abs pred diff | exactly equal | metric (new) | metric (saved) | abs diff | pass |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['fit']} | {r['pred_abs_diff_max']:.3e} | {r['pred_abs_diff_p99']:.3e} | {100*r['pred_exactly_equal_fraction']:.2f}% | "
                 f"{r['metric_new']:.10f} | {r['metric_saved']:.10f} | {r['metric_abs_diff']:.1e} | {'yes' if r['pass'] else 'NO'} |")
    L += ["", "## Seed means", "", "| Model | new | saved (handoff) | abs diff | pass |", "|---|---:|---:|---:|---|"]
    L += [f"| {m['model']} | {m['new']:.7f} | {m['saved']:.6f} | {m['abs_diff']:.1e} | {'yes' if m['pass'] else 'NO'} |" for m in means]
    L += ["", "Saved references: per fit `analysis/v1/stage2_capacity/run_002/fit_scores.csv`; baselines "
          "`analysis/v1/stage2_capacity/run_002/historical_comparators.json`; predictions from the saved per-fit CSVs and "
          "`analysis/baselines_h7/validation_predictions.csv`.", ""]
    (out / "REPRODUCTION_REPORT.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("PASSED" if ok else "FAILED")
    for r in rows:
        print(f"{r['fit']:16s} max {r['pred_abs_diff_max']:.3e} p99 {r['pred_abs_diff_p99']:.3e} eq {100*r['pred_exactly_equal_fraction']:6.2f}% dmetric {r['metric_abs_diff']:.1e}")
    for m in means:
        print(m)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
