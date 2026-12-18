"""Implements ideas 1 (baseline-anchored readouts) and 2 (encoder objectives) on development data only.

Selection on the inner slice of the training period (inner fit <= 2021-05-12, inner slice 2021-05-20..06-30);
final refit on all training targets (<= 2021-06-30); one evaluation on validation (2021-07-08..09-30). Test-period rows
are discarded unparsed at load (diagnostics.lib.load_data / confirmation.inference.dev_calendar) and asserted absent.
The pre-declared pick is the configuration with the lowest seed-mean INNER-SLICE score among retrained encoders
(the frozen encoder saw the inner slice in training and had its epoch chosen on validation, so it cannot compete on
inner scores; it is reported as "idea 1 alone").
Writes only inside experiments/improve/ (confirmation write guard). Usage:
  .venv-mlp/Scripts/python.exe -B -s -m experiments.improve.run > experiments/improve/run_log.txt 2>&1
"""
import datetime
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from confirmation import inference  # noqa: E402
from confirmation._frozen import WELLNESS, frozen_target_sd  # noqa: E402
from diagnostics import lib  # noqa: E402
from experiments.improve import encoders as enc  # noqa: E402
from experiments.improve import readouts as ro  # noqa: E402

OUT = inference.ROOT / "experiments" / "improve"
QUICK = os.environ.get("IMPROVE_QUICK") == "1"
SEEDS = (0,) if QUICK else (0, 1, 2)
MAX_EPOCHS = 4 if QUICK else 100
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    env = inference.runtime()
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT / "athlete_level").mkdir(exist_ok=True)
    counters = inference.install_guard(OUT, "dev-reproduction")
    if QUICK:
        lib.MAX_EPOCHS = 3
    from retro.run_historical_test import v0_predictions
    from synth_v0.calendar_baselines import MeanReference, history_predictions
    train, val, scaler, meta, checks = lib.load_data()
    log("data", checks)
    sd = frozen_target_sd()
    xtr, xva = lib.inputs(train), lib.inputs(val)
    ytr, yva = train.y_raw, val.y_raw
    idtr, idva = train.athlete_id.astype(str), val.athlete_id.astype(str)
    it, iv = lib.inner_masks(train.target_date)
    table = pd.read_csv(inference.ATHLETE_MEANS).set_index("athlete_id")[WELLNESS]
    means = MeanReference(table, scaler.wellness_mean.copy(), set(table.index))

    def baselines(w):
        bp, _ = history_predictions(w, means)
        return np.hstack([bp["rolling_mean_7d"], bp["persistence"], means.predict(w.athlete_id.astype(str))])
    Btr, Bva = baselines(train), baselines(val)
    frozen, _ = inference.predict_all(val, scaler)
    assert np.array_equal(Bva[:, :7], frozen["rolling_mean_7d"])
    v0 = v0_predictions(val, scaler)
    athletes = np.unique(idva)
    mult = lib.multiplicities(len(athletes))
    refs = {"concat": [lib.scores(yva, v0[("concat_both", str(s))], idva, sd) for s in (0, 1, 2)],
            "7-day mean": [lib.scores(yva, frozen["rolling_mean_7d"], idva, sd)]}

    rows = {}       # (encoder, rep, variant, family) -> {seed: {...}}
    enc_info = {}

    def readouts(name, seed, Zsel_tr, Zfin_tr, Zfin_va, rep, variants):
        sel = {"Z_fit": Zsel_tr[it], "Z_eval": Zsel_tr[iv], "y_fit": ytr[it], "y_eval": ytr[iv], "ids_fit": idtr[it],
               "ids_eval": idtr[iv], "B_fit": Btr[it], "B_eval": Btr[iv]}
        fin = {"Z_fit": Zfin_tr, "Z_eval": Zfin_va, "y_fit": ytr, "y_eval": yva, "ids_fit": idtr, "ids_eval": idva,
               "B_fit": Btr, "B_eval": Bva}
        for variant in variants:
            for family in ("ridge", "mlp"):
                inner, hp, p = ro.run_variant(variant, family, sel, fin, sd)
                s = lib.scores(yva, p, idva, sd)
                rows.setdefault((name, rep, variant, family), {})[seed] = {"inner": inner, "val": s["score"], "hp": hp,
                                                                         "composite": s["composite"], "per_variable": s["per_variable"],
                                                                         "pred": p}
                log(f"  {name} s{seed} {rep} {variant:8s} {family:5s} inner {inner:.5f} val {s['score']:.5f}")

    # ---------------------------------------------------------------- frozen encoder: idea 1 alone
    for seed in SEEDS:
        model = lib.load_encoder(64, seed)
        S_tr, S_va = lib.extract_stages(model, xtr, train.target_wellness), lib.extract_stages(model, xva, val.target_wellness)
        readouts("frozen", seed, S_tr["L4"], S_tr["L4"], S_va["L4"], "L4", ro.VARIANTS)
        readouts("frozen", seed, S_tr["L3"], S_tr["L3"], S_va["L3"], "L3", ("plain",))
        del model
    # ---------------------------------------------------------------- retrained encoders: idea 2 (+ idea 1 readouts)
    for name in enc.ARMS:
        for seed in SEEDS:
            log(f"encoder {name} seed {seed}: selection run (inner fit <= 2021-05-12)")
            mon = {"x_fit": xtr[it], "x_val": xtr[iv], "y_fit": ytr[it], "y_val": ytr[iv], "ids_fit": idtr[it], "ids_val": idtr[iv], "sd": sd}
            arm_sel, info = enc.train(name, seed, xtr[it], train.target_wellness[it], train.y_standardized[it], idtr[it],
                                      epochs=MAX_EPOCHS, monitor=mon, log=log)
            log(f"encoder {name} seed {seed}: final run on all training targets for {info['best_epoch']} epochs")
            arm_fin, _ = enc.train(name, seed, xtr, train.target_wellness, train.y_standardized, idtr, epochs=info["best_epoch"], log=log)
            path = OUT / "checkpoints" / f"{name}_seed{seed}.pt"
            import torch
            torch.save({"arm": name, "seed": seed, "epochs": info["best_epoch"], "state": arm_fin.state_dict()}, path)
            enc_info.setdefault(name, {})[seed] = {k: v for k, v in info.items() if k != "history"} | {
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "history": info["history"]}
            Rs_tr, Rf_tr, Rf_va = enc.representations(arm_sel, xtr), enc.representations(arm_fin, xtr), enc.representations(arm_fin, xva)
            readouts(name, seed, Rs_tr["L4"], Rf_tr["L4"], Rf_va["L4"], "L4", ro.VARIANTS)
            readouts(name, seed, Rs_tr["L3"], Rf_tr["L3"], Rf_va["L3"], "L3", ("plain",))
            if "head" in Rf_va:   # the auxiliary head's own forecasts (no fitting)
                to_raw = lambda h: h * scaler.wellness_scale + scaler.wellness_mean
                inner = float(lib.metric.score(ytr[iv], to_raw(Rs_tr["head"][iv]), idtr[iv], sd))
                p = to_raw(Rf_va["head"])
                s = lib.scores(yva, p, idva, sd)
                rows.setdefault((name, "head", "plain", "head"), {})[seed] = {"inner": inner, "val": s["score"], "hp": None,
                                                                            "composite": s["composite"], "per_variable": s["per_variable"], "pred": p}
                log(f"  {name} s{seed} head direct inner {inner:.5f} val {s['score']:.5f}")
            del arm_sel, arm_fin

    # ---------------------------------------------------------------- summaries
    lam_pick = min(("aux_0.3", "aux_1.0"), key=lambda a: np.mean([enc_info[a][s]["inner_probe"] for s in SEEDS]))
    ref_key = ("control", "L4", "plain")
    summary = {}
    for key, by_seed in rows.items():
        comp = np.mean([by_seed[s]["composite"] for s in SEEDS], 0)
        entry = {"encoder": key[0], "rep": key[1], "variant": key[2], "family": key[3],
                 "inner": float(np.mean([by_seed[s]["inner"] for s in SEEDS])), "val": float(np.mean([by_seed[s]["val"] for s in SEEDS])),
                 "val_per_seed": [by_seed[s]["val"] for s in SEEDS], "per_variable": np.mean([by_seed[s]["per_variable"] for s in SEEDS], 0).tolist(),
                 "hp": {int(s): by_seed[s]["hp"] for s in SEEDS}}
        for rname, rkey in (("vs control plain", ref_key + (key[3] if key[3] != "head" else "ridge",)),
                            ("vs frozen plain", ("frozen", "L4", "plain", key[3] if key[3] != "head" else "ridge"))):
            if rkey in rows:
                rc = np.mean([rows[rkey][s]["composite"] for s in SEEDS], 0)
                entry[rname] = {"delta": entry["val"] - float(np.mean([rows[rkey][s]["val"] for s in SEEDS])), "ci": lib.ci(comp - rc, mult)}
        for rname, rlist in refs.items():
            rc = np.mean([r["composite"] for r in rlist], 0)
            entry[f"vs {rname}"] = {"delta": entry["val"] - float(np.mean([r["score"] for r in rlist])), "ci": lib.ci(comp - rc, mult)}
        summary["|".join(key)] = entry
    eligible = {k: v for k, v in summary.items() if v["encoder"] != "frozen" and not (v["encoder"].startswith("aux") and v["encoder"] != lam_pick)}
    pick = min(eligible, key=lambda k: eligible[k]["inner"])
    frozen_pick = min((k for k in summary if summary[k]["encoder"] == "frozen"), key=lambda k: summary[k]["inner"])

    def anatomy(key):
        enc_, rep, var, fam = key.split("|")
        preds = [rows[(enc_, rep, var, fam)][s]["pred"] for s in SEEDS]
        r7 = frozen["rolling_mean_7d"]
        swing = (np.abs(yva - r7) / sd).mean(1)
        q = np.quantile(swing, [1 / 3, 2 / 3])
        out = {}
        for tname, mask in (("stable", swing <= q[0]), ("big swing", swing > q[1])):
            mine = np.mean([lib.per_athlete_mean(lib.window_composite(yva, p, sd), idva, athletes, mask)[0] for p in preds], 0)
            base, pres = lib.per_athlete_mean(lib.window_composite(yva, r7, sd), idva, athletes, mask)
            out[f"{tname}: minus 7-day mean"] = {"delta": float((mine - base)[pres].mean()), "ci": lib.ci(mine - base, mult, pres)}
        points, draws = [], []
        for p in preds:
            E = (p - yva) / sd
            b2 = np.array([(E[idva == a].mean(0) ** 2).mean() for a in athletes])
            ms = np.array([(E[idva == a] ** 2).mean() for a in athletes])
            points.append(b2.mean() / ms.mean())
            draws.append((mult @ b2) / (mult @ ms))
        out["bias share of MSE"] = {"value": float(np.mean(points)), "ci": lib.bs.interval(np.mean(draws, 0))}
        return out

    results = {"task": "Implementation of idea 1 (anchored readouts) and idea 2 (encoder objectives); development data only",
               "started_utc": started, "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "quick": QUICK,
               "runtime": env, "guard_denied_opens": counters["denied"], "data": checks, "seeds": list(SEEDS),
               "references": {k: float(np.mean([r["score"] for r in v])) for k, v in refs.items()},
               "lambda_pick": lam_pick, "pick": pick, "frozen_pick": frozen_pick,
               "pick_anatomy": anatomy(pick), "frozen_pick_anatomy": anatomy(frozen_pick),
               "encoders": enc_info, "summary": summary}
    (OUT / ("quick_results.json" if QUICK else "results.json")).write_text(
        json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    (OUT / "athlete_level" / "composites.json").write_text(json.dumps(
        {"athletes": athletes.tolist(), **{"|".join(k): np.mean([v[s]["composite"] for s in SEEDS], 0).tolist() for k, v in rows.items()}}), encoding="utf-8")
    log("pick", pick, summary[pick]["val"], "| frozen pick", frozen_pick, summary[frozen_pick]["val"], "| guard denied", counters["denied"])


if __name__ == "__main__":
    main()
