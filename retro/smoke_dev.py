"""Smoke check of the Phase-2 loading code on DEVELOPMENT VALIDATION windows only. No metrics are computed.

Exercises, under the confirmation write guard: retro.run_historical_test.v0_predictions (frozen V0 reload and
inference for the 18 V0 checkpoints + baselines) and confirmation.inference.predict_all (24 Stage-2 fits),
on the validation pack rebuilt by confirmation.inference.dev_windows (rows after 2021-09-30 are never parsed).
Records only shapes, finiteness, fit keys and prediction-identity checks.

Usage: .venv-mlp/Scripts/python.exe -B -s -m retro.smoke_dev <new dir under retro_prep/smoke>
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main(out):
    import numpy as np
    from confirmation import inference
    from . import run_historical_test as rh
    out = Path(out).resolve()
    if out.parent != (rh.ROOT / "retro_prep" / "smoke").resolve() or out.exists():
        raise SystemExit("output must be a new directory under retro_prep/smoke/")
    env = inference.runtime()
    out.mkdir(parents=True)
    counters = inference.install_guard(out, "dev-reproduction")
    windows, scaler, checks = inference.dev_windows()
    dates = np.asarray(windows.target_date).astype("datetime64[D]")
    assert dates.max() <= np.datetime64("2021-09-30")
    v0 = rh.v0_predictions(windows, scaler)
    s2, meta = inference.predict_all(windows, scaler)
    n = len(windows.window_id)
    shapes_ok = all(np.asarray(p).shape == (n, 7) and np.isfinite(p).all() for p in [*v0.values(), *s2.values()])
    record = {"runtime": env, "input_checks": checks, "max_target_date": str(dates.max()), "windows": n,
              "v0_fits": sorted(f"{m}/{s}" for m, s in v0), "stage2_fits": sorted(s2), "all_shapes_finite": bool(shapes_ok),
              "baselines_identical_v0_vs_stage2_path": {b: bool(np.array_equal(v0[(b, "")], s2[b])) for b in ("rolling_mean_7d", "persistence")},
              "d16_ridge_predictions_identical_to_v0_jepa_both": {
                  str(s): bool(np.array_equal(v0[("jepa_both", str(s))], s2[f"d16_ridge_e{s}"])) for s in (0, 1, 2)},
              "d16_ridge_vs_v0_jepa_max_abs_pred_diff": float(max(np.abs(v0[("jepa_both", str(s))] - s2[f"d16_ridge_e{s}"]).max() for s in (0, 1, 2))),
              "guard_denied_opens": counters["denied"], "metrics_computed": False, "test_period_touched": False}
    (out / "smoke.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k not in ("runtime", "v0_fits", "stage2_fits")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
