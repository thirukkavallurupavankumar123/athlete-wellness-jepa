"""Diagnosis of the frozen Stage-2 64D JEPA + MLP pipeline (16D as contrast). No fixes, no encoder training.

Fits: Ridge and 32-unit MLP probes on FROZEN representations, training-period targets only; alpha / stopping chosen
on the inner slice (training targets 2021-05-20..06-30; inner fit <= 2021-05-12). Evaluation: validation only.
Writes only inside diagnostics/ (confirmation write guard, dev-reproduction mode: raw files, test material and saved
prediction/representation files cannot be opened). Athlete-level outputs go to diagnostics/athlete_level/ (git-ignored).

Usage: .venv-mlp/Scripts/python.exe -B -s -m diagnostics.run_diagnostics > diagnostics/run_log.txt 2>&1
"""
import datetime
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from confirmation import inference  # noqa: E402
from confirmation._frozen import WELLNESS, frozen_target_sd  # noqa: E402
from diagnostics import lib  # noqa: E402

OUT = inference.ROOT / "diagnostics"
STAGES = ["L0", "L1", "L2", "L2b", "L3", "L4", "L5"]
EXTRA = ["G3", "G1"]
REF = {"d64_ridge": 0.572210, "d64_mlp": 0.561479, "d16_ridge": 0.589958, "d16_mlp": 0.581728,
       "concat": 0.563326, "rolling_mean_7d": 0.573332}
T0 = time.time()
import os  # noqa: E402
QUICK = os.environ.get("DIAG_QUICK") == "1"     # smoke mode: one seed, 2-epoch MLPs, separate output
SEEDS = (0,) if QUICK else (0, 1, 2)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def predict_l4(model, x):
    import torch
    with torch.no_grad():
        X = torch.as_tensor(x, dtype=torch.float32)
        return torch.cat([model(X[s:s + 128])["prediction"] for s in range(0, len(X), 128)]).numpy().astype(float)


ABLATIONS = {
    "training (values, masks, presence; all days)": lambda x: _abl(x, slice(None), list(range(0, 6)) + [20]),
    "metadata (seen flags, bounded gaps -> never-seen state)": lambda x: _meta(x),
    "wellness D-7..D-2 (values, masks, presence)": lambda x: _abl(x, slice(0, 6), list(range(6, 20)) + [21]),
    "wellness D-1 only (values, masks, presence)": lambda x: _abl(x, slice(6, 7), list(range(6, 20)) + [21]),
}


def _abl(x, days, cols):
    """Frozen 'missing' encoding of the standardizer: value 0, mask 0, presence flag 0."""
    x = x.copy()
    for c in cols:
        x[:, days, c] = 0.
    return x


def _meta(x):
    """Frozen 'never seen' metadata state: seen flags 0, bounded log gaps 1 (gap capped at G_cap)."""
    x = x.copy()
    x[:, :, 22:24] = 0.
    x[:, :, 24:26] = 1.
    return x


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    env = inference.runtime()
    if QUICK:
        lib.MAX_EPOCHS = 2
    (OUT / "athlete_level").mkdir(exist_ok=True)
    counters = inference.install_guard(OUT, "dev-reproduction")
    from retro.run_historical_test import v0_predictions   # read-only reuse of the frozen V0 loading path
    train, val, scaler, meta, data_checks = lib.load_data()
    log("data", data_checks)
    sd = frozen_target_sd()
    assert np.array_equal(sd, scaler.wellness_scale)
    tmean = scaler.wellness_mean
    xtr, xva = lib.inputs(train), lib.inputs(val)
    ytr, yva = train.y_raw, val.y_raw
    idtr, idva = train.athlete_id.astype(str), val.athlete_id.astype(str)
    dtr = train.target_date.astype("datetime64[D]")
    athletes = np.unique(idva)
    mult = lib.multiplicities(len(athletes))
    checks = {"data": data_checks}

    frozen, _ = inference.predict_all(val, scaler)
    v0 = v0_predictions(val, scaler)
    concat = [v0[("concat_both", str(s))] for s in (0, 1, 2)]
    ref_vals = {"concat": float(np.mean([lib.scores(yva, p, idva, sd)["score"] for p in concat])),
                "rolling_mean_7d": lib.scores(yva, frozen["rolling_mean_7d"], idva, sd)["score"]}
    log("references", ref_vals)

    # ---------------------------------------------------------------- 1. ladder + 2. health + 6. temporal + 5. ablation
    ladder, health, abl = {}, {}, {}
    def probe(stage, width, seed, Xtr, Xva):
        out = {}
        pr, info = lib.ridge_probe(Xtr, ytr, idtr, dtr, Xva, sd)
        out["ridge"] = {**lib.scores(yva, pr, idva, sd), **info}
        pm, info = lib.mlp_probe(Xtr, ytr, idtr, dtr, Xva, tmean, sd, seed=0)
        out["mlp"] = {**lib.scores(yva, pm, idva, sd), **info}
        ladder.setdefault(stage, {}).setdefault(width, {})[seed] = out
        log(f"{stage} d{width} e{seed}: ridge {out['ridge']['score']:.6f} (alphas {out['ridge']['alphas']}), "
            f"mlp {out['mlp']['score']:.6f} (epoch {out['mlp']['best_epoch']})")

    probe("L0", 0, 0, xtr.reshape(len(xtr), -1), xva.reshape(len(xva), -1))
    health["L0"] = {0: {0: lib.health(xva.reshape(len(xva), -1))}}
    l4check = {}
    for width in (64, 16):
        for seed in SEEDS:
            model = lib.load_encoder(width, seed)
            Str = lib.extract_stages(model, xtr, train.target_wellness)
            Sva = lib.extract_stages(model, xva, val.target_wellness)
            fr = lib.frozen_readouts(width, seed, Sva["L4"], scaler)
            same = bool(np.array_equal(fr["ridge"], frozen[f"d{width}_ridge_e{seed}"]) and
                        all(np.array_equal(fr[f"mlp_p{p}"], frozen[f"d{width}_mlp_e{seed}_p{p}"]) for p in (0, 1, 2)))
            l4check[(width, seed)] = {"ridge": lib.scores(yva, fr["ridge"], idva, sd)["score"],
                                      "mlp": float(np.mean([lib.scores(yva, fr[f"mlp_p{p}"], idva, sd)["score"] for p in (0, 1, 2)])),
                                      "identical_to_frozen_inference_layer": same}
            log(f"L4 frozen-readout check d{width} e{seed}", l4check[(width, seed)])
            for st in STAGES[1:] + EXTRA:
                health.setdefault(st, {}).setdefault(width, {})[seed] = lib.health(Sva[st])
                probe(st, width, seed, Str[st], Sva[st])
            base = {"ridge": fr["ridge"], **{f"mlp_p{p}": fr[f"mlp_p{p}"] for p in (0, 1, 2)}}
            for name, fn in ABLATIONS.items():
                z = predict_l4(model, fn(xva))
                pa = lib.frozen_readouts(width, seed, z, scaler)
                abl.setdefault(name, {}).setdefault(width, {})[seed] = {
                    k: {"ablated": lib.scores(yva, pa[k], idva, sd), "base": lib.scores(yva, base[k], idva, sd)} for k in base}
            del model, Str, Sva
    # L4 reproduction check (frozen readouts on freshly extracted L4 representations).
    l4 = {}
    for width in (64, 16):
        r = float(np.mean([l4check[(width, s)]["ridge"] for s in SEEDS]))
        m = float(np.mean([l4check[(width, s)]["mlp"] for s in SEEDS]))
        l4[f"d{width}"] = {"ridge": r, "mlp": m, "ridge_ref": REF[f"d{width}_ridge"], "mlp_ref": REF[f"d{width}_mlp"],
                           "pass": abs(r - REF[f"d{width}_ridge"]) <= 1e-4 and abs(m - REF[f"d{width}_mlp"]) <= 1e-4,
                           "identical_predictions": all(l4check[(width, s)]["identical_to_frozen_inference_layer"] for s in SEEDS)}
    checks["L4_reproduction"] = l4
    checks["references"] = {k: {"value": v, "ref": REF[k], "pass": abs(v - REF[k]) <= 1e-4} for k, v in ref_vals.items()}
    log("L4 check", l4)
    if not QUICK and not all(v["pass"] for v in l4.values()):
        raise SystemExit("L4 reproduction check FAILED: stopping")

    # ---------------------------------------------------------------- ladder summaries with paired CIs
    def seedmean(stage, width, fam):
        w = 0 if stage == "L0" else width
        runs = ladder[stage][w]
        comp = np.mean([runs[s][fam]["composite"] for s in runs], 0)
        return {"per_seed": {int(s): runs[s][fam]["score"] for s in runs}, "mean": float(np.mean([runs[s][fam]["score"] for s in runs])),
                "per_variable": np.mean([runs[s][fam]["per_variable"] for s in runs], 0).tolist(), "composite": comp}
    summary, jumps = {}, {}
    pairs = [("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L3", "L4"), ("L2", "L2b"), ("L2b", "L3"), ("L4", "L5"),
             ("L3", "G3"), ("L3", "G1"), ("L0", "L4")]
    for width in (64, 16):
        for fam in ("ridge", "mlp"):
            sm = {st: seedmean(st, width, fam) for st in STAGES + EXTRA}
            summary[f"d{width}_{fam}"] = {st: {k: v for k, v in d.items() if k != "composite"} for st, d in sm.items()}
            jumps[f"d{width}_{fam}"] = {f"{a}->{b}": {"delta": sm[b]["mean"] - sm[a]["mean"],
                                                      "ci": lib.ci(sm[b]["composite"] - sm[a]["composite"], mult)} for a, b in pairs}
            if width == 64:
                (OUT / "athlete_level" / f"ladder_composites_d64_{fam}.json").write_text(json.dumps(
                    {"athletes": athletes.tolist(), **{st: sm[st]["composite"].tolist() for st in sm}}), encoding="utf-8")
    # 64D vs 16D at each stage (paired)
    width_contrast = {}
    for fam in ("ridge", "mlp"):
        for st in STAGES[1:] + EXTRA:
            a, b = seedmean(st, 64, fam), seedmean(st, 16, fam)
            width_contrast[f"{fam}_{st}"] = {"delta_64_minus_16": a["mean"] - b["mean"], "ci": lib.ci(a["composite"] - b["composite"], mult)}

    # ---------------------------------------------------------------- 2. health summary (seed means)
    health_sum = {}
    for st, by_w in health.items():
        for w, by_s in by_w.items():
            keys = by_s[0].keys()
            health_sum[f"{st}_d{w}"] = {k: float(np.mean([by_s[s][k] for s in by_s])) for k in keys}

    # ---------------------------------------------------------------- 4. error anatomy (frozen 64D+MLP fits)
    models = {"64D+MLP": [frozen[f"d64_mlp_e{e}_p{p}"] for e in (0, 1, 2) for p in (0, 1, 2)],  # full frozen pipeline
              "7-day mean": [frozen["rolling_mean_7d"]], "concat": concat}
    wcomp = {m: [lib.window_composite(yva, p, sd) for p in ps] for m, ps in models.items()}

    def athlete_level(m, mask=None):
        vals = [lib.per_athlete_mean(w, idva, athletes, mask) for w in wcomp[m]]
        return np.mean([v for v, _ in vals], 0), vals[0][1]

    def binned(labels, order):
        rows = []
        for b in order:
            mask = labels == b
            if not mask.any():
                continue
            per = {m: athlete_level(m, mask) for m in models}
            pres = per["64D+MLP"][1]
            row = {"bin": str(b), "windows": int(mask.sum()), "athletes": int(pres.sum())}
            for m, (v, p) in per.items():
                row[m] = float(v[p].mean())
            for c in ("7-day mean", "concat"):
                d = per["64D+MLP"][0] - per[c][0]
                row[f"64D minus {c}"] = float(d[pres].mean())
                row[f"ci vs {c}"] = lib.ci(d, mult, pres)
            rows.append(row)
        return rows

    # a. athlete bias share (MSE decomposition, standardized units, equal athletes and variables)
    def bias_parts(p):
        E = (p - yva) / sd
        b2, ms, deb = [], [], []
        for a in athletes:
            e = E[idva == a]
            bias = e.mean(0)
            b2.append(float((bias ** 2).mean())); ms.append(float((e ** 2).mean())); deb.append(float(np.abs(e - bias).mean()))
        return np.array(b2), np.array(ms), np.array(deb)
    anatomy = {"bias": {}}
    for m, ps in models.items():
        parts = [bias_parts(p) for p in ps]
        share_draws = np.mean([(mult @ b2) / (mult @ ms) for b2, ms, _ in parts], 0)
        anatomy["bias"][m] = {"bias_share_of_mse": float(np.mean([b2.mean() / ms.mean() for b2, ms, _ in parts])),
                              "ci": lib.bs.interval(share_draws),
                              "mae": float(np.mean([lib.scores(yva, p, idva, sd)["score"] for p in ps])),
                              "mae_after_oracle_athlete_debias": float(np.mean([deb.mean() for _, _, deb in parts])),
                              "per_athlete_bias_share_quartiles": np.quantile(np.mean([b2 / ms for b2, ms, _ in parts], 0), [0, .25, .5, .75, 1]).tolist()}
        (OUT / "athlete_level" / f"bias_{m.replace(' ', '_').replace('+', '')}.json").write_text(json.dumps(
            {"athletes": athletes.tolist(), "bias_sq": np.mean([b2 for b2, _, _ in parts], 0).tolist(),
             "mse": np.mean([ms for _, ms, _ in parts], 0).tolist()}), encoding="utf-8")
    # b. swing terciles
    r7 = frozen["rolling_mean_7d"]
    swing = (np.abs(yva - r7) / sd).mean(1)
    q = np.quantile(swing, [1 / 3, 2 / 3])
    terc = np.where(swing <= q[0], "1 stable", np.where(swing <= q[1], "2 middle", "3 big swing"))
    anatomy["swing_thresholds"] = q.tolist()
    anatomy["swing_terciles"] = binned(terc, ["1 stable", "2 middle", "3 big swing"])
    # c. dispersion and calibration
    import pandas as pd
    def demean(v):
        return v - pd.Series(v).groupby(idva).transform("mean").to_numpy()
    disp = {}
    for m, ps in models.items():
        per_t = []
        for i, v in enumerate(WELLNESS):
            vals = []
            dev_y = demean(yva[:, i])
            for p in ps:
                dev_p = demean(p[:, i])
                slope, icpt = np.polyfit(p[:, i], yva[:, i], 1)
                ws, wi = np.polyfit(dev_p, dev_y, 1)
                vals.append([p[:, i].std() / yva[:, i].std(), dev_p.std() / dev_y.std(), slope, icpt, ws])
            v_ = np.mean(vals, 0)
            per_t.append({"target": v, "pred_sd": float(np.mean([p[:, i].std() for p in ps])), "truth_sd": float(yva[:, i].std()),
                          "sd_ratio": float(v_[0]), "within_athlete_sd_ratio": float(v_[1]),
                          "calibration_slope": float(v_[2]), "calibration_intercept": float(v_[3]),
                          "within_athlete_calibration_slope": float(v_[4])})
        disp[m] = per_t
    anatomy["dispersion"] = disp
    # d. history availability; e. weekday
    nw = meta["n_wellness_days"]
    anatomy["by_n_wellness_days"] = binned(np.where(nw <= 3, "1-3", nw.astype(str)), ["1-3", "4", "5", "6", "7"])
    nt = meta["n_training_days"]
    anatomy["by_n_training_days"] = binned(np.select([nt == 0, nt <= 2, nt <= 4, nt <= 6], ["0", "1-2", "3-4", "5-6"], "7"),
                                           ["0", "1-2", "3-4", "5-6", "7"])
    g = meta["gap_wellness_days"]
    anatomy["by_gap_since_last_wellness"] = binned(np.select([g <= 1, g <= 2, g <= 7], ["1", "2", "3-7"], "8+"), ["1", "2", "3-7", "8+"])
    days = np.array(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    anatomy["by_weekday"] = binned(days[meta["weekday"]], list(days))

    # ---------------------------------------------------------------- 5. ablation summary
    abl_sum = {}
    for name, by_w in abl.items():
        for w, by_s in by_w.items():
            for fam, keys in (("ridge", ["ridge"]), ("mlp", ["mlp_p0", "mlp_p1", "mlp_p2"])):
                dv = np.mean([[by_s[s][k]["ablated"]["per_variable"] - by_s[s][k]["base"]["per_variable"] for k in keys] for s in by_s], (0, 1))
                dc = np.mean([[by_s[s][k]["ablated"]["composite"] - by_s[s][k]["base"]["composite"] for k in keys] for s in by_s], (0, 1))
                ab = float(np.mean([[by_s[s][k]["ablated"]["score"] for k in keys] for s in by_s]))
                bs_ = float(np.mean([[by_s[s][k]["base"]["score"] for k in keys] for s in by_s]))
                abl_sum[f"d{w}_{fam}|{name}"] = {"base": bs_, "ablated": ab, "delta": ab - bs_, "ci": lib.ci(dc, mult),
                                                 "delta_per_target": dict(zip(WELLNESS, map(float, dv)))}

    results = {"task": "Diagnostics of the frozen Stage-2 pipeline (validation only; separate from the locked retrospective study)",
               "started_utc": started, "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "runtime": env, "runtime_archive": "retro_prep/env_archive/ does not exist; verified with confirmation.inference.runtime() lock",
               "guard_denied_opens": counters["denied"], "checks": checks, "bootstrap": {"draws": lib.BOOT_DRAWS, "seed": lib.BOOT_SEED},
               "probe_recipe": {"ridge": "frozen fit_ridge; per-variable alpha on inner slice from (0.01, 0.1, 1, 10, 100, 1000, 1e4, 1e5); refit on all training targets",
                                "mlp": "D->32->7, AdamW 1e-3/1e-4, batch 128, clip 1, athlete-weighted MSE; stopping epoch on inner slice "
                                       "(patience 15, max 100); retrained on all training targets for that epoch count; probe seed 0",
                                "inner_slice": "inner validation 2021-05-20..06-30; inner fit <= 2021-05-12"},
               "ladder": summary, "jumps": jumps, "width_contrast": width_contrast, "health": health_sum,
               "ladder_runs": {st: {f"d{w}": {int(s): {f: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r[f].items()
                                                         if k not in ("athletes", "composite")} for f in r} for s, r in bs_.items()}
                                    for w, bs_ in d.items()} for st, d in ladder.items()},
               "anatomy": anatomy, "ablation": abl_sum, "references_used": REF}
    (OUT / ("quick_results.json" if QUICK else "results.json")).write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    log("done; guard denied", counters["denied"])


if __name__ == "__main__":
    main()
