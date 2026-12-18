"""DEVELOPMENT DRY RUN (pipeline test only; NOT confirmation evidence). PREREGISTRATION_v1 Step 4.

Runs the confirmation harness on SAVED Stage-2 validation predictions only (no inference):
  Ridge  analysis/v1/stage2_capacity/run_002/d{16,64}/both/encoder_seed_{e}/predictions_validation_ridge.csv
  MLP    .../probe_seed_{p}/predictions_validation.csv
  Base   analysis/baselines_h7/validation_predictions.csv  (persistence, rolling_mean_7d)
  V0     analysis/supervised_attention_h7/predictions_validation.csv (concat_both, attention_both)
Guard: every target date in 2021-07-08..2021-09-30; aborts on any date >= 2021-10-01.
Reproduction gate: per-seed and seed-mean metrics must match the saved values within 1e-6.

Usage (from the repo root): .venv-mlp/Scripts/python.exe -B -s confirmation_prep/dev_dry_run.py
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

from confirmation import analysis, report  # noqa: E402
from confirmation import io as cio  # noqa: E402
from confirmation._frozen import WELLNESS, frozen_target_sd  # noqa: E402

RUN = ROOT / "analysis/v1/stage2_capacity/run_002"
VAL_START, VAL_END, TEST_START = pd.Timestamp("2021-07-08"), pd.Timestamp("2021-09-30"), pd.Timestamp("2021-10-01")
SAVED_MEANS = {"d16_ridge": 0.589958, "d64_ridge": 0.572210, "d16_mlp": 0.581728, "d64_mlp": 0.561479}


def guard(frame, src):
    d = pd.to_datetime(frame.target_date)
    if (d >= TEST_START).any():
        raise SystemExit(f"ABORT: target_date >= 2021-10-01 in {src}")
    if not ((d >= VAL_START) & (d <= VAL_END)).all():
        raise SystemExit(f"ABORT: target_date outside validation in {src}")


def long(frame, fit_id, sd):
    out = []
    for i, v in enumerate(WELLNESS):
        out.append(pd.DataFrame({"fit_id": fit_id, "athlete": frame.athlete_id.astype(str).to_numpy(),
                                 "target_date": pd.to_datetime(frame.target_date).dt.strftime("%Y-%m-%d").to_numpy(),
                                 "variable": v, "y_true": frame[f"truth_{v}"].to_numpy(float),
                                 "y_pred": frame[f"prediction_{v}"].to_numpy(float), "target_sd": sd[i]}))
    return pd.concat(out, ignore_index=True)


def main(suffix=""):
    freeze = json.loads((ROOT / "confirmation_prep/FREEZE_v1.json").read_text())
    sd, frames, inputs = frozen_target_sd(), [], {}

    def read(path, **kw):
        inputs[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
        f = pd.read_csv(path, float_precision="round_trip", **kw)
        guard(f, path)
        return f

    for d in (16, 64):
        for e in (0, 1, 2):
            base = RUN / f"d{d}/both/encoder_seed_{e}"
            frames.append(long(read(base / "predictions_validation_ridge.csv"), f"d{d}_ridge_e{e}", sd))
            for p in (0, 1, 2):
                frames.append(long(read(base / f"probe_seed_{p}/predictions_validation.csv"), f"d{d}_mlp_e{e}_p{p}", sd))
    b = read(ROOT / "analysis/baselines_h7/validation_predictions.csv")
    for m in ("persistence", "rolling_mean_7d"):
        frames.append(long(b[b.model == m], m, sd))
    v = read(ROOT / "analysis/supervised_attention_h7/predictions_validation.csv")
    for kind in ("concat", "attention"):
        for s in (0, 1, 2):
            frames.append(long(v[(v.variant == f"{kind}_both") & (v.seed == s)], f"v0_{kind}_both_s{s}", sd))
    pred = pd.concat(frames, ignore_index=True)[cio.PREDICTION_COLUMNS]

    keys = pred[pred.fit_id == "d16_ridge_e0"][["athlete", "target_date"]].drop_duplicates()
    counts = keys.groupby("athlete").size()
    elig = keys.assign(code=np.where(keys.athlete.map(counts) < 14, "X5", "")).reset_index(drop=True)[cio.ELIGIBILITY_COLUMNS]

    res = analysis.run(pred, elig, identity={
        "run type": "DEVELOPMENT DRY RUN (saved Stage-2 validation predictions, 2021-07-08..2021-09-30)",
        "freeze": f"FREEZE_v1.json frozen_utc {freeze['frozen_utc']}",
        "eligibility": "saved Stage-2 validation windows; D9 X5 applied from key counts"},
        duplicate_report={"status": "not applicable (development keys are unique by construction)"})

    # --- reproduction gate (ge1 population = all 47 validation athletes, as in Stage 2) ---
    fs = pd.read_csv(RUN / "fit_scores.csv")
    fs = fs[fs.variant == "both"]
    g = res["populations"]["ge1"]
    rows, ok = [], True
    for r in fs.itertuples():
        fid = f"d{r.dimension}_ridge_e{r.encoder_seed}" if r.probe == "ridge" else f"d{r.dimension}_mlp_e{r.encoder_seed}_p{r.probe_seed}"
        diff = abs(g["per_fit"][fid] - r.primary_mae)
        ok &= diff <= 1e-6
        rows.append((fid, g["per_fit"][fid], float(r.primary_mae), diff))
    means = []
    for m, saved in SAVED_MEANS.items():
        diff = abs(g["models"][m] - saved)
        ok &= diff <= 1e-6
        means.append((m, g["models"][m], saved, diff))
    out = ROOT / "confirmation_prep"
    json.dump({"reproduction_passed": bool(ok), "per_fit": rows, "seed_means": means, "inputs_sha256": inputs},
              open(out / f"dev_dry_run_reproduction{suffix}.json", "w"), indent=1)
    if not ok:
        raise SystemExit("STOP: harness does not reproduce saved Stage-2 metrics within 1e-6")

    # frozen files untouched
    for f, h in freeze["sha256"].items():
        if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"STOP: frozen file changed: {f}")

    L = ["# DEVELOPMENT DRY RUN: NOT CONFIRMATION EVIDENCE", "",
         "> Pipeline check only. Inputs are the SAVED Stage-2 validation predictions (2021-07-08..2021-09-30), a period "
         "used repeatedly for model selection. Nothing here is evidence for or against the hypothesis, and nothing in " +
         ("PREREGISTRATION_v1 or the harness was changed because of these numbers." if not suffix else
          "PREREGISTRATION_v1.1 and the harness changed only the decision-label table (amendment 1), triggered by an "
          "unlabelled case, not by any metric; metrics and intervals are identical to the v1 dry run."), "",
         "## Reproduction gate (>= 1-target population = all 47 validation athletes, as in Stage 2)", "",
         "| Fit | Harness | Saved (fit_scores.csv) | abs diff |", "|---|---:|---:|---:|"]
    L += [f"| {a} | {b_:.10f} | {c:.10f} | {d:.1e} |" for a, b_, c, d in rows]
    L += ["", "| Seed mean | Harness | Saved (handoff) | abs diff |", "|---|---:|---:|---:|"]
    L += [f"| {a} | {b_:.7f} | {c:.6f} | {d:.1e} |" for a, b_, c, d in means]
    L += ["", f"**Reproduction within 1e-6: {'PASSED' if ok else 'FAILED'}.** Frozen files re-hashed against FREEZE_v1.json: unchanged.", "",
          "Notes for reading this pipeline check: E (V0 controls) is not in the frozen manifest, so in a real confirmation it would "
          "be excluded unless hashed before final access; it is included here only to exercise the code path. The availability-time "
          "secondary is NOT ESTIMABLE because SoccerMon has no submission timestamps.", "", "---", ""]
    body = report.render(res, title="Harness report (development dry run)",
                         banner="DEVELOPMENT DRY RUN: NOT CONFIRMATION EVIDENCE")
    (out / f"DEV_DRY_RUN{suffix}.md").write_text("\n".join(L) + body, encoding="utf-8", newline="\n")

    def js(x):
        if isinstance(x, dict):
            return {str(k): js(v) for k, v in x.items()}
        if isinstance(x, pd.DataFrame):
            return x.to_dict()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    json.dump(js(res), open(out / f"dev_dry_run_results{suffix}.json", "w"), indent=1, default=str)
    a = res["populations"]["primary"]["comparisons"]["A"]
    print("reproduction PASSED; A primary:", a["label"], a["athlete"], a["crossed"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
