"""Environment + pipeline check on the VALIDATION period only (2021-07-08..2021-09-30).

Reproduces the reference numbers from frozen artifacts and saved settings and prints each difference:
  frozen 64D + Ridge 0.572210, frozen 64D + MLP 0.561479, frozen 16D + Ridge 0.589958  (frozen readouts)
  refit-readout 64D + MLP 0.567393                        (diagnostics inner-slice MLP probe on frozen L4)
  pre-chosen improved model 0.555271                      (experiments/improve: aux_0.3 encoders, L4, blend, MLP)
Floating point may differ slightly across platforms (Linux vs the Windows reference machine): differences are
REPORTED, not forced. Exit code 1 if any metric differs from its reference by more than 1e-3.
Usage: python -B scripts/cloud_check.py      (from the repository root; about 1-2 minutes on CPU)
"""
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "synth")]

TOL = 1e-3
EXPECTED_ENV = {"python": "3.12", "torch": "2.8.0", "numpy": "2.3.5", "pandas": "3.0.1"}


def main():
    t0 = time.time()
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
           "platform": platform.platform()}
    print("environment:", json.dumps(env))
    for k, v in EXPECTED_ENV.items():
        if not env[k].startswith(v):
            print(f"  WARNING: {k} {env[k]} differs from the reference environment ({v})")

    import devdata
    devdata.activate()
    from confirmation import inference, metric
    from confirmation._frozen import frozen_target_sd
    from diagnostics import lib
    from experiments.improve import encoders as enc
    from experiments.improve import readouts as ro
    counters = inference.install_guard(Path(tempfile.mkdtemp()), "dev-reproduction")   # no writes inside the repo
    train, val, scaler, checks = devdata.load_windows()
    print("data:", json.dumps(checks))
    sd = frozen_target_sd()
    yva, idva = val.y_raw, val.athlete_id.astype(str)
    ytr, idtr, dtr = train.y_raw, train.athlete_id.astype(str), train.target_date.astype("datetime64[D]")
    devdata.guard_dates(val.target_date, "validation targets")
    score = lambda p: float(metric.score(yva, p, idva, sd))

    frozen, _ = inference.predict_all(val, scaler)
    results = {
        "frozen 64D + Ridge": (0.572210, np.mean([score(frozen[f"d64_ridge_e{e}"]) for e in (0, 1, 2)])),
        "frozen 64D + MLP": (0.561479, np.mean([score(frozen[f"d64_mlp_e{e}_p{p}"]) for e in (0, 1, 2) for p in (0, 1, 2)])),
        "frozen 16D + Ridge": (0.589958, np.mean([score(frozen[f"d16_ridge_e{e}"]) for e in (0, 1, 2)])),
    }
    xtr, xva = lib.inputs(train), lib.inputs(val)

    def l4(model, x):
        with torch.no_grad():
            X = torch.as_tensor(x, dtype=torch.float32)
            return torch.cat([model(X[s:s + 128])["prediction"] for s in range(0, len(X), 128)]).numpy().astype(float)
    diag = json.loads((ROOT / "diagnostics" / "results.json").read_text())["ladder"]["d64_mlp"]["L4"]
    refit = []
    for e in (0, 1, 2):
        model = lib.load_encoder(64, e)
        p, _ = lib.mlp_probe(l4(model, xtr), ytr, idtr, dtr, l4(model, xva), scaler.wellness_mean, sd, seed=0)
        refit.append(score(p))
    results["refit-readout 64D + MLP"] = (diag["mean"], float(np.mean(refit)))

    exp = json.loads((ROOT / "experiments" / "improve" / "results.json").read_text())["summary"]["aux_0.3|L4|blend|mlp"]
    r7 = frozen["rolling_mean_7d"]
    pick = []
    for s in (0, 1, 2):
        arm = enc.ArmModel("aux")
        arm.load_state_dict(torch.load(ROOT / "experiments" / "improve" / "checkpoints" / f"aux_0.3_seed{s}.pt",
                                       map_location="cpu", weights_only=True)["state"])
        arm.eval()
        ztr, zva = enc.representations(arm, xtr)["L4"], enc.representations(arm, xva)["L4"]
        hp = exp["hp"][str(s)]
        fn = ro._mlp_fit(ztr, ytr, idtr, hp["base"], sd)
        w = np.array(hp["extra"])
        pick.append(score((1 - w) * fn(zva) + w * r7))
    results["pre-chosen improved model (aux_0.3 / L4 / blend / MLP)"] = (exp["val"], float(np.mean(pick)))

    print(f"\n{'metric':58s} {'reference':>10s} {'this run':>10s} {'difference':>12s}")
    worst = 0.
    for name, (ref, got) in results.items():
        worst = max(worst, abs(got - ref))
        print(f"{name:58s} {ref:10.6f} {got:10.6f} {got - ref:+12.2e}")
    print(f"\nper-seed: refit {[round(v, 6) for v in refit]} (ref {[round(v, 6) for v in diag['per_seed'].values()]}); "
          f"pick {[round(v, 6) for v in pick]} (ref {[round(v, 6) for v in exp['val_per_seed']]})")
    status = "PASS" if worst <= TOL else "FAIL"
    print(f"max |difference| {worst:.2e} (tolerance {TOL}); guard denied opens {counters['denied']}; {time.time() - t0:.0f}s -> {status}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
