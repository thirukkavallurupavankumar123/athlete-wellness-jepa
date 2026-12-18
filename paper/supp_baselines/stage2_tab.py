"""SUPPLEMENTARY baseline study, stage 2 (supplementary environment /home/user/venvs/supp): arms 1-3, the arm-5
LightGBM fits, the analysis and the report (protocol §3-§6, §9-§10; amendment 1).

Usage:  /home/user/venvs/supp/bin/python -B -m paper.supp_baselines.stage2_tab --work DIR --pmzip ZIP --pmdata DIR --run

1. Gate; environment versions; .venv-v2 still has no new package (§8 checks 1-2).
2. Stage 1's checks passed and its forecasts match their SHA-256s.
3. PMData copy (§8 check 3); pytest paper/supp_baselines/tests/test_tab_parts.py (§8 check 9); counts (§8 check 8);
   feature leakage test with a positive control (§8 check 6). Any failure stops the run before a tabular fit.
4. Arms 1-3 on SoccerMon (4 quarters) and PMData (fold A); arm-5 LightGBM (3 fractions x 4 quarters).
5. Contrasts S1-S4 on both datasets; paper/results/supp_baselines/{REPORT.md, results.json, checks.json}.
"""
import argparse
import importlib.metadata as md
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from paper.supp_baselines import common as C  # noqa: E402

from confirmation import metric  # noqa: E402
from v2.data.calendar import MASKS, VALUES  # noqa: E402
from v2.data.windows import build  # noqa: E402
from v2.stage_ri import frame as FR  # noqa: E402
from v2.stage_t import stats as ST  # noqa: E402

from paper.pmdata import score as PS  # noqa: E402
from paper.supp_baselines import ablation as AB  # noqa: E402
from paper.supp_baselines import features as FT  # noqa: E402
from paper.supp_baselines import tabular as T  # noqa: E402

ROOT = C.ROOT
VERSIONS = {"numpy": "2.3.5", "pandas": "3.0.1", "torch": "2.8.0+cpu", "lightgbm": "4.7.0", "scikit-learn": "1.9.1",
            "scipy": "1.18.1"}
RECORDED = ("joblib", "threadpoolctl", "cloudpickle", "narwhals")
SEEDED = ("V2", "WO", "LGBM")
CONTRASTS = (("S1", "BPB"), ("S2", "EN"), ("S3", "LGBM"), ("S4", "WO"))
NAMES = {"V2": "V2", "WO": "V2 wellness-only", "BPB": "Best personal baseline (BPB)", "EN": "Elastic Net (squared loss)",
         "LGBM": "LightGBM (L1)", **{m: m for m in FT.MEMBERS}}
SENT = 99.0
CTX = {}


# ---------------------------------------------------------------- environment and stage-1 checks
def env_check():
    got = {k: md.version(k) for k in VERSIONS}
    rec = {k: md.version(k) for k in RECORDED}
    if Path(sys.prefix).resolve() != C.SUPP_ENV.resolve():
        raise C.Refused("stage 2 runs in the supplementary environment only")
    if got != VERSIONS:
        raise C.Refused(f"package versions differ: {got}")
    import torch
    if torch.__version__ != VERSIONS["torch"] or not torch.__file__.startswith(str((ROOT / ".venv-v2").resolve())):
        raise C.Refused("torch is not .venv-v2's installed copy")
    probe = subprocess.run([str(ROOT / ".venv-v2/bin/python"), "-I", "-c",
                            "import importlib.util as u; print([m for m in ('lightgbm','sklearn','scipy') if u.find_spec(m)])"],
                           capture_output=True, text=True)
    if probe.stdout.strip() != "[]":
        raise C.Refused(".venv-v2 was modified (a new package is importable there)")
    return {"versions": got, "recorded": rec, "prefix": str(C.SUPP_ENV), "venv_v2_unmodified": True}


def stage1_check(work):
    s1 = Path(work) / "stage1"
    ch = json.loads((s1 / "checks.json").read_text(encoding="utf-8"))
    if not (ch.get("passed") and ch["reproduction_soccermon"]["passed"] and ch["reproduction_pmdata"]["passed"]
            and ch["counts"]["passed"] and ch["prefit_v2"]["returncode"] == 0):
        raise C.Refused("stage 1 did not pass")
    man = json.loads((s1 / "manifest.json").read_text(encoding="utf-8"))
    bad = [f for f, h in man.items() if C.sha256(s1 / "fits" / f) != h]
    if bad or len(man) != 78:
        raise C.Refused(f"stage-1 forecasts differ from their SHA-256s: {bad}")
    return ch, len(man)


def s1_pred(model, ds, fold, frac, seed):
    name = f"{ds}_{fold}_{'100' if frac is None else int(frac * 100)}_{model}_s{seed}.npz"
    return np.load(Path(CTX["work"]) / "stage1" / "fits" / name)["pred"]


# ---------------------------------------------------------------- data, features, members
def prepare(pmdata):
    """Folds (28-day windows), athletes' training SDs, members and features for every fold (computed before forking)."""
    reg = {}
    keys = [("sm", q, None) for q in C.QUARTERS] + [("sm", q, f) for f in C.FRACTIONS for q in C.QUARTERS] + \
           [("pm", n, None) for n in C.PM_FOLDS]
    for k in keys:
        ds, fold, frac = k
        if ds == "pm":
            day, fd = C.pm_day(pmdata), C.pm_fold(pmdata, fold, 28)
        else:
            day, fd = C.sm_day(), (C.sm_fold(fold) if frac is None else C.sm_frac_fold(fold, frac))
        ath = FT.athlete_sd(day, C.train_rows(day, fd))
        e = {"fd": fd, "day": day, "ath": ath,
             "X_tr": FT.features(fd.train, fd.scaler, ath), "X_ev": FT.features(fd.eval, fd.scaler, ath)}
        if frac is None:
            e["mem_in"] = FT.members(fd.train.subset(fd.inner_slice), fd.scaler)
            e["mem_ev"] = FT.members(fd.eval, fd.scaler)
        reg[k] = e
    return reg


# ---------------------------------------------------------------- leakage test (protocol §8 check 6)
def perturb(day, mask):
    d = day.copy()
    d.loc[mask, VALUES] = SENT
    d.loc[mask, MASKS + ["training_observed", "wellness_observed", "training_seen", "wellness_seen"]] = True
    d.loc[mask, ["days_since_training", "days_since_wellness"]] = 0
    return d


def outputs(day, row, e):
    ws = build(day, np.array([row]), e["fd"].scaler, 28)
    mem = np.stack([v[0] for v in FT.members(ws, e["fd"].scaler).values()])
    return mem, FT.features(ws, e["fd"].scaler, e["ath"])[0], AB.ablated_inputs(ws, 14)[0]


def leakage(e, n=200, seed=0):
    fd, day = e["fd"], e["day"]
    dates = day["date"].to_numpy().astype("datetime64[D]")
    rows = np.arange(len(day))
    pick = np.sort(np.random.default_rng(seed).choice(len(fd.eval), min(n, len(fd.eval)), replace=False))
    res = {"targets": int(len(pick)), "unchanged": 0, "control_changed": 0, "batch_equal": 0}
    for i in pick:
        r, u = int(fd.eval.row[i]), fd.eval.target_date[i].astype("datetime64[D]")
        base = outputs(day, r, e)
        res["batch_equal"] += int(np.array_equal(base[1], e["X_ev"][i]))
        fut = outputs(perturb(day, dates >= u), r, e)
        res["unchanged"] += int(all(np.array_equal(a, b) for a, b in zip(base, fut)))
        ctl = outputs(perturb(day, rows == r - 1), r, e)
        res["control_changed"] += int(all(not np.array_equal(a, b) for a, b in zip(base, ctl)))
    res["passed"] = res["unchanged"] == res["control_changed"] == res["batch_equal"] == res["targets"]
    return res


# ---------------------------------------------------------------- tabular jobs (forked workers read CTX)
def job_path(kind, key):
    ds, fold, frac, v = key[:4]
    seed = f"_s{key[4]}" if kind == "lgb" else ""
    return Path(CTX["work"]) / "stage2" / kind / f"{ds}_{fold}_{'100' if frac is None else int(frac * 100)}_v{v}{seed}.npz"


def run_job(job):
    kind, key = job
    path = job_path(kind, key)
    if path.exists():
        return path.name, "cached"
    t0 = time.time()
    e = CTX["reg"][key[:3]]
    ds = key[0]
    if kind == "en":
        out = T.en_answer((e["X_tr"], e["X_ev"], e["fd"], ds, key[3]))
    else:
        out = T.lgb_answer((e["X_tr"], e["X_ev"], e["fd"], ds, key[3], key[4]))
    pred = out.pop("pred")
    out["seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=np.asarray(pred, float), meta=json.dumps(out, default=float))
    tmp.rename(path)
    return path.name, out["seconds"]


def load_job(kind, key):
    z = np.load(job_path(kind, key))
    return z["pred"], json.loads(str(z["meta"]))


def assemble(kind, ds, fold, frac, seed=None):
    """Per-answer predictions -> [N, 7] and the per-answer metadata."""
    cols, metas = [], []
    for v in range(7):
        p, m = load_job(kind, (ds, fold, frac, v) + ((seed,) if kind == "lgb" else ()))
        cols.append(p); metas.append(m)
    return np.stack(cols, 1), metas


# ---------------------------------------------------------------- scoring and contrasts
def sm_primary(fd, p, sd=None, g=None):
    sd = np.asarray(fd.scaler.wellness_scale, float) if sd is None else sd
    g = FR.answer_grids(fd.train.y_raw) if g is None else g
    return FR.round_to_answers(p, g), sd


def sm_comp(fd, p, m):
    y, ids = fd.eval.y_raw, fd.eval.athlete_id.astype(str)
    if m == "primary":
        r, sd = sm_primary(fd, p)
        return metric.athlete_composites(y, r, ids, sd)
    return FR.rmse_composites(y, p, ids, np.asarray(fd.scaler.wellness_scale, float))


def sm_label(comb):
    lo, hi = comb["combined_ci"]
    if not (hi < 0 or lo > 0):
        return "inconclusive"
    first = hi < 0
    agree = comb["quarters_favouring_first"] if first else comb["quarters_favouring_second"]
    if agree >= 3:
        return "robust: V2 better" if first else "robust: comparator better"
    return "favourable to V2, not robust" if first else "favourable to comparator, not robust"


def pm_label(label):
    return label.replace("first", "V2").replace("second", "comparator")


def analyse(reg, P):
    """P[(ds, fold)][arm] = list of evaluation predictions (one per seed for seeded arms)."""
    out = {"soccermon": {}, "pmdata": {}}
    arms = ["V2", "WO", "BPB", "EN", "LGBM"] + list(FT.MEMBERS)
    # ---------------- SoccerMon
    sm = {}
    for a in arms:
        per_q = {}
        for q in C.QUARTERS:
            fd = reg[("sm", q, None)]["fd"]
            y, ids = fd.eval.y_raw, fd.eval.athlete_id.astype(str)
            sd = np.asarray(fd.scaler.wellness_scale, float)
            pr, se, pv = [], [], []
            for p in P[("sm", q)][a]:
                r, _ = sm_primary(fd, p)
                pr.append(float(metric.score(y, r, ids, sd))); se.append(float(FR.rmse_score(y, p, ids, sd)))
                pv.append(metric.per_variable(y, r, ids, sd))
            per_q[q] = {"primary": pr, "secondary": se, "per_answer": np.mean(pv, 0).tolist()}
        sm[a] = {"quarters": per_q,
                 "primary_mean": float(np.mean([np.mean(v["primary"]) for v in per_q.values()])),
                 "secondary_mean": float(np.mean([np.mean(v["secondary"]) for v in per_q.values()])),
                 "primary_per_seed": [float(np.mean([v["primary"][s] for v in per_q.values()]))
                                      for s in range(len(next(iter(per_q.values()))["primary"]))],
                 "per_answer": np.mean([v["per_answer"] for v in per_q.values()], 0).tolist()}
    out["soccermon"]["scores"] = sm
    con = {}
    for cid, y_arm in CONTRASTS:
        for m in ("primary", "secondary"):
            pq = {}
            for q in C.QUARTERS:
                fd = reg[("sm", q, None)]["fd"]
                cx = [sm_comp(fd, p, m) for p in P[("sm", q)]["V2"]]
                cy = [sm_comp(fd, p, m) for p in P[("sm", q)][y_arm]]
                ath = cx[0][0]
                assert all(np.array_equal(c[0], ath) for c in cx + cy)
                d = np.mean([c[1] for c in cx], 0) - np.mean([c[1] for c in cy], 0)
                pq[q] = {"athletes": list(ath), "athlete_delta": d, "delta": float(d.mean()),
                         "ci": ST.ci(d, ST.multiplicities(len(d)))}
            comb = ST.combined(pq)
            con[f"{cid} V2 - {y_arm} [{m}]"] = {
                "delta": comb["mean_delta"], "ci": comb["combined_ci"],
                "per_quarter": {q: {"delta": v["delta"], "ci": v["ci"]} for q, v in pq.items()},
                "quarters_favouring_V2": comb["quarters_favouring_first"],
                "quarters_favouring_comparator": comb["quarters_favouring_second"],
                "athletes_in_union": comb["athletes_in_union"],
                "label": sm_label(comb) if m == "primary" else "secondary (no label)"}
    out["soccermon"]["contrasts"] = con
    # ---------------- PMData
    fds = {n: reg[("pm", n, None)]["fd"] for n in C.PM_FOLDS}
    parts = sorted(set().union(*[set(fd.eval.athlete_id.astype(str)) for fd in fds.values()]))
    errs = {(n, a, s): PS.std_errors(fds[n], p) for n in C.PM_FOLDS for a in arms for s, p in enumerate(P[("pm", n)][a])}
    nseed = {a: len(P[("pm", C.PM_FOLDS[0])][a]) for a in arms}

    def comp(a, s, folds):
        return PS.pooled([(fds[f].eval.athlete_id, errs[(f, a, s)]) for f in folds], parts)

    pm = {}
    for a in arms:
        e = {}
        for scope in ["pooled"] + list(C.PM_FOLDS):
            fl = list(C.PM_FOLDS) if scope == "pooled" else [scope]
            per = [comp(a, s, fl) for s in range(nseed[a])]
            e[scope] = {m: {"per_seed": [float(np.nanmean(c[m])) for c in per],
                            "mean": float(np.mean([np.nanmean(c[m]) for c in per]))} for m in ("primary", "secondary")}
        pv = []
        for s in range(nseed[a]):
            ea = np.concatenate([errs[(f, a, s)]["abs"] for f in C.PM_FOLDS])
            ia = np.concatenate([fds[f].eval.athlete_id for f in C.PM_FOLDS]).astype(str)
            pv.append(np.mean([ea[ia == p].mean(0) for p in parts], 0))
        e["per_answer"] = np.mean(pv, 0).tolist()
        pm[a] = e
    out["pmdata"]["scores"] = pm

    def pdiff(x, y, folds, m):
        dx = np.mean([comp(x, s, folds)[m] for s in range(nseed[x])], 0)
        dy = np.mean([comp(y, s, folds)[m] for s in range(nseed[y])], 0)
        d = dx - dy
        return d[np.isfinite(d)]

    rep = {}
    for f in C.PM_FOLDS:
        ids = fds[f].eval.athlete_id.astype(str)
        cnt = [int((ids == p).sum()) for p in np.unique(ids)]
        rep[f] = bool(sum(n >= 10 for n in cnt) >= 10)
    pcon = {}
    for cid, y_arm in CONTRASTS:
        for m in ("primary", "secondary"):
            d = pdiff("V2", y_arm, list(C.PM_FOLDS), m)
            c = PS.contrast(d, ST.multiplicities(len(d)))
            per_fold = {}
            for f in C.PM_FOLDS:
                df = pdiff("V2", y_arm, [f], m)
                per_fold[f] = PS.contrast(df, ST.multiplicities(len(df)))
            fold_deltas = [per_fold[f]["delta"] for f in C.PM_FOLDS if rep[f]]
            if m == "primary":
                label, crit = PS.verdict(c, fold_deltas, robust_allowed=True)
                label = pm_label(label)
            else:
                label, crit = "secondary (no label)", {}
            pcon[f"{cid} V2 - {y_arm} [{m}]"] = {"pooled": c, "per_fold": per_fold, "label": label, "criteria": crit}
    out["pmdata"]["contrasts"] = pcon
    out["pmdata"]["participants"] = len(parts)
    out["pmdata"]["folds_reported"] = rep
    out["soccermon"]["athletes_union"] = len(set().union(*[set(reg[("sm", q, None)]["fd"].eval.athlete_id.astype(str))
                                                            for q in C.QUARTERS]))
    return out


def history_length(reg, P5):
    """Arm 5: scores with the full fold's SDs and grids; OLS slopes against the fraction kept (descriptive)."""
    fr = list(C.FRACTIONS) + [1.0]
    out = {"scores": {}, "slopes": {}, "v2_minus_lgbm": {}, "counts": {}}
    for q in C.QUARTERS:
        fd = reg[("sm", q, None)]["fd"]
        y, ids = fd.eval.y_raw, fd.eval.athlete_id.astype(str)
        sd, g = np.asarray(fd.scaler.wellness_scale, float), FR.answer_grids(fd.train.y_raw)
        for model in ("V2", "LGBM"):
            tab = {}
            for f in fr:
                ps = P5[(q, f, model)]
                tab[f] = {"primary": [float(metric.score(y, FR.round_to_answers(p, g), ids, sd)) for p in ps],
                          "secondary": [float(FR.rmse_score(y, p, ids, sd)) for p in ps]}
            out["scores"][f"{q} {model}"] = {f"{f:.2f}": v for f, v in tab.items()}
            sl = [float(np.polyfit(fr, [tab[f]["primary"][s] for f in fr], 1)[0]) for s in range(len(C.SEEDS))]
            out["slopes"][f"{q} {model}"] = {"per_seed": sl, "mean": float(np.mean(sl)), "min": min(sl), "max": max(sl)}
        out["v2_minus_lgbm"][q] = {f"{f:.2f}": float(np.mean(P5_score(out, q, "V2", f)) - np.mean(P5_score(out, q, "LGBM", f)))
                                   for f in fr}
        for f in C.FRACTIONS:
            ff = reg[("sm", q, f)]["fd"]
            out["counts"][f"{q} {f:.2f}"] = {"train": len(ff.train), "inner_fit": int(ff.inner_fit.sum()),
                                             "inner_slice": int(ff.inner_slice.sum()),
                                             "first_kept": str(C.frac_cut(q, f)[2])}
    out["mean_over_quarters"] = {f"{model} {f:.2f}": float(np.mean([np.mean(P5_score(out, q, model, f)) for q in C.QUARTERS]))
                                 for model in ("V2", "LGBM") for f in fr}
    return out


def P5_score(out, q, model, f):
    return out["scores"][f"{q} {model}"][f"{f:.2f}"]["primary"]


# ---------------------------------------------------------------- report
def f4(x):
    return f"{x:.4f}"


def fci(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def report(res, sel, h5, checks):
    sm, pm = res["soccermon"], res["pmdata"]
    g = checks["gate"]
    L = ["# SUPPLEMENTARY: reviewer-anticipated baselines (V2 vs BPB, Elastic Net, LightGBM, V2 wellness-only; "
         "error vs length of training history)", "",
         "**SUPPLEMENTARY.** Freeze exception of `paper/DECISIONS.md` row 6. These results change no main-study result, "
         "report, decision or verdict; the 7-day median stays the main study's pre-registered comparator. Main-study "
         "numbers appear only as references.", "",
         f"Protocol `{C.PROTOCOL_REL}` pinned at commit `b6015ea`, amended twice before any fit (amendment 1, `a798e21`: "
         f"arm-4 proof (c) replaced by (c′); amendment 2, `{g['protocol_commit'][:7]}`: (c′)(iii) numerically equivalent). One run; every setting fixed in advance. Aggregates only; no "
         "athlete or participant IDs. On PMData, \"V2\" means M0 (the V2-INC recipe refitted on PMData).", "",
         "## Configurations (exact)", "",
         "| Arm | Tried (inner slice only) | Scored comparator |", "|---|---|---|",
         "| 1 Personal baselines | 7 deterministic members; BPB = 1 rule (per answer and fold) | BPB; 7 members descriptive |",
         "| 2 Elastic Net (squared loss) | 15 grid points per answer and fold | 1 |",
         "| 3 LightGBM (`regression_l1`) | 4 grid points per answer, fold and seed, early stopping | 1 (3 seeds) |",
         "| 4 V2 wellness-only | 1 | 1 (3 seeds) |",
         "| 5 Error vs length of training history | 2 models × 3 fractions | descriptive |",
         "| References | V2-INC and PMData M0 regenerated as locked | 0 new |", "",
         f"Fits: V2 encoders 78 (SoccerMon 12 reproduction + 12 wellness-only + 36 history-length; PMData 9 + 9); "
         f"LightGBM trainings {checks['fit_counts']['lgb_trainings']}; Elastic Net fits {checks['fit_counts']['en_fits']}. "
         "8 supplementary contrasts (S1-S4 × 2 datasets), unadjusted, all reported.", "",
         "Primary metric: equal-athlete (equal-participant) standardised MAE of forecasts rounded to valid answers "
         "(lower is better). Secondary: unrounded RMSE (never sets a label). Δ = V2 − comparator; negative favours V2.", ""]
    rs, rp = checks["stage1"]["reproduction_soccermon"], checks["stage1"]["reproduction_pmdata"]
    L += [f"**Reproduction gates: passed.** SoccerMon V2-INC per-seed scores equal stage RI's D0 (max |diff| "
          f"{max(v['max_abs_diff_primary'] for v in rs['per_seed'].values()):.1e} / "
          f"{max(v['max_abs_diff_secondary'] for v in rs['per_seed'].values()):.1e}); means {rs['means']['primary']:.4f} / "
          f"{rs['means']['secondary']:.4f} = FINAL 0.4722 / 0.7204. PMData M0 per-seed pooled scores equal the committed "
          f"PMData results (max |diff| {max(rp['max_abs_diff'].values()):.1e}).", ""]
    # ---------------- contrasts
    L += ["## Supplementary primary contrasts", "",
          "SoccerMon: four development quarters; per-quarter paired athlete bootstrap and a combined CI from one multiplicity "
          "matrix over the union of athletes (2,000 draws, seed 1729); robust = combined CI excludes 0 and ≥ 3/4 quarters "
          "agree. PMData fold A: pooled paired participant bootstrap (2,000, seed 1729); robust = CI excludes 0, ≥ 2/3 "
          "months agree and sign count ≥ the exact one-sided threshold (12/16 for 16 untied).", "",
          "| ID | Dataset | Contrast | Δ primary | 95% CI | agreement | Δ secondary [CI] | Label |",
          "|---|---|---|---:|---|---|---|---|"]
    for cid, y_arm in CONTRASTS:
        c, c2 = sm["contrasts"][f"{cid} V2 - {y_arm} [primary]"], sm["contrasts"][f"{cid} V2 - {y_arm} [secondary]"]
        L.append(f"| {cid} | SoccerMon | V2 − {NAMES[y_arm]} | **{c['delta']:+.4f}** | {fci(c['ci'])} | "
                 f"quarters V2/comp {c['quarters_favouring_V2']}/{c['quarters_favouring_comparator']} | "
                 f"{c2['delta']:+.4f} {fci(c2['ci'])} | **{c['label']}** |")
        p, p2 = pm["contrasts"][f"{cid} V2 - {y_arm} [primary]"], pm["contrasts"][f"{cid} V2 - {y_arm} [secondary]"]
        pp = p["pooled"]
        months = sum((v["delta"] < 0) for v in p["per_fold"].values())
        L.append(f"| {cid} | PMData (A) | V2 (M0) − {NAMES[y_arm]} | **{pp['delta']:+.4f}** | {fci(pp['ci'])} | "
                 f"participants {pp['favour_first']}/{pp['favour_second']} (ties {pp['ties']}; threshold "
                 f"{pp['sign_critical']}), months favouring V2 {months}/3 | {p2['pooled']['delta']:+.4f} "
                 f"{fci(p2['pooled']['ci'])} | **{p['label']}** |")
    L += ["", "Per-quarter / per-month Δ (primary):", ""]
    for cid, y_arm in CONTRASTS:
        c = sm["contrasts"][f"{cid} V2 - {y_arm} [primary]"]
        p = pm["contrasts"][f"{cid} V2 - {y_arm} [primary]"]
        L.append(f"- {cid}: SoccerMon " + "; ".join(f"{q} {v['delta']:+.4f} {fci(v['ci'])}" for q, v in c["per_quarter"].items())
                 + ". PMData " + "; ".join(f"{f} {v['delta']:+.4f} {fci(v['ci'])}" for f, v in p["per_fold"].items()) + ".")
    # ---------------- scores
    order = ["V2", "WO", "BPB", "EN", "LGBM"] + list(FT.MEMBERS)
    L += ["", "## Scores (seed mean; per seed in brackets)", "",
          "SoccerMon: mean over the four quarters of the quarter scores. PMData: pooled fold A (3 months).", "",
          "| Arm | SoccerMon primary | SoccerMon secondary | " + " | ".join(C.QUARTERS) + " | PMData primary | PMData secondary |",
          "|---|---:|---:|" + "---:|" * len(C.QUARTERS) + "---:|---:|"]
    for a in order:
        s, p = sm["scores"][a], pm["scores"][a]["pooled"]
        ps = f" [{', '.join(f4(x) for x in s['primary_per_seed'])}]" if a in SEEDED else ""
        pps = f" [{', '.join(f4(x) for x in p['primary']['per_seed'])}]" if a in SEEDED else ""
        L.append(f"| {NAMES[a]} | {f4(s['primary_mean'])}{ps} | {f4(s['secondary_mean'])} | "
                 + " | ".join(f4(np.mean(s["quarters"][q]["primary"])) for q in C.QUARTERS)
                 + f" | {f4(p['primary']['mean'])}{pps} | {f4(p['secondary']['mean'])} |")
    L += ["", "The 7 personal-baseline members are descriptive; `med7` is the main study's 7-day median.", "",
          "Per-answer primary error (seed mean; " + ", ".join(C.TARGETS) + "):", ""]
    for a in ["V2", "WO", "BPB", "EN", "LGBM", "med7"]:
        L.append(f"- {NAMES[a]}: SoccerMon " + ", ".join(f"{x:.3f}" for x in sm["scores"][a]["per_answer"])
                 + "; PMData " + ", ".join(f"{x:.3f}" for x in pm["scores"][a]["per_answer"]))
    # ---------------- selections
    L += ["", "## Inner-slice choices (descriptive)", "", "BPB member per answer (" + ", ".join(C.TARGETS) + "):", ""]
    for k, v in sel["BPB"].items():
        L.append(f"- {k}: " + ", ".join(v))
    L += ["", "Elastic Net (alpha / l1_ratio) per answer; convergence warnings (inner / refit):", ""]
    for k, v in sel["EN"].items():
        L.append(f"- {k}: " + ", ".join(f"{x['alpha']}/{x['l1_ratio']}" for x in v["answers"])
                 + f"; warnings {v['warnings_inner']} / {v['warnings_refit']}")
    L += ["", "LightGBM (num_leaves / min_data_in_leaf / rounds) per answer, seeds 0/1/2:", ""]
    for k, v in sel["LGBM"].items():
        L.append(f"- {k}: " + " | ".join(", ".join(f"{x['num_leaves']}/{x['min_data_in_leaf']}/{x['best_iter']}" for x in s)
                                         for s in v))
    # ---------------- arm 4 wording
    L += ["", "## Arm 4: V2 wellness-only", "",
          "Training load is removed by input ablation (channels 0-5, 20, 22 → 0; 24 → the unseen placeholder); no model "
          "code changed. Its eval-mode forward is bit-identical to the K=1 fusion with the same weights (proof (a)). **In "
          "training it is distributionally equivalent to a K=1 model: its dropout draws differ, so it is not draw-identical.** "
          "The training-encoder weights receive exactly-zero gradients at every step, contribute nothing to the clipping "
          "norm beyond float32 summation order (relative ≤ 1e-6; amendment 2), and are changed only by AdamW's decoupled "
          "weight decay, which cannot reach any output (proof (c′)).", ""]
    # ---------------- arm 5
    fr = [f"{f:.2f}" for f in list(C.FRACTIONS) + [1.0]]
    L += ["## Arm 5: error vs length of training history (SoccerMon; descriptive)", "",
          "Training targets in the most recent 25/50/75/100% of each quarter's training days; scaler and fallbacks from the "
          "kept rows; same evaluation windows, scored with the full fold's SDs and grids. This shortens the span of past "
          "days; it does not add athletes and is not a test of \"more data\". No CIs, no label.", "",
          "| Quarter | Model | " + " | ".join(fr) + " | OLS slope (seed mean [min, max]) |", "|---|---|" + "---:|" * len(fr) + "---|"]
    for q in C.QUARTERS:
        for model in ("V2", "LGBM"):
            sc = h5["scores"][f"{q} {model}"]
            s = h5["slopes"][f"{q} {model}"]
            L.append(f"| {q} | {NAMES[model]} | " + " | ".join(f4(np.mean(sc[f]["primary"])) for f in fr)
                     + f" | {s['mean']:+.4f} [{s['min']:+.4f}, {s['max']:+.4f}] |")
    L += ["", "Mean over quarters: " + "; ".join(f"{k} {v:.4f}" for k, v in h5["mean_over_quarters"].items()) + ".", "",
          "V2 − LightGBM per fraction (seed means): " + "; ".join(
              f"{q} " + ", ".join(f"{f} {v:+.4f}" for f, v in d.items()) for q, d in h5["v2_minus_lgbm"].items()) + ".", "",
          "Window counts (train / inner fit / inner slice; first kept day): " + "; ".join(
              f"{k} {v['train']}/{v['inner_fit']}/{v['inner_slice']} ({v['first_kept']})" for k, v in h5["counts"].items()) + ".", ""]
    # ---------------- guards
    L += ["## Guards, checks and limitations", "",
          f"- Gate: protocol amendment-2 SHA-256, {len(g['code_sha256'])} code SHA-256s, {len(g['wheel_sha256'])} wheel "
          f"SHA-256s, the {g['final_pin_files']} FINAL §7 file hashes and the {g['pmdata_pin_files']} pinned PMData code "
          "hashes matched.",
          f"- Environments: every V2 fit ran in the original `.venv-v2` (stage 1); arms 1-3, arm-5 LightGBM and the "
          f"analysis ran in the supplementary environment ({', '.join(f'{k} {v}' for k, v in checks['env']['versions'].items())}; "
          f"recorded {', '.join(f'{k} {v}' for k, v in checks['env']['recorded'].items())}); `.venv-v2` unmodified.",
          f"- Pre-fit checks: arm-4 proofs {checks['stage1']['prefit_v2']['summary']} ((c′) record: "
          f"`{checks['stage1']['prefit_v2'].get('c_prime')}`); tabular unit checks "
          f"{checks['prefit_tab']['summary']}; counts as pinned (SoccerMon, history-length, PMData); PMData zip SHA-256 "
          f"and {checks['pmdata_copy']['members_equal']} unpacked files equal to their members.",
          "- Leakage test (200 evaluation targets per fold; sentinels on every calendar row dated ≥ u): all members, 420 "
          "features and arm-4 inputs unchanged; positive control (day u−1) changed all three: " + "; ".join(
              f"{k} {v['unchanged']}/{v['targets']}" for k, v in checks["leakage"].items()) + ".",
          f"- Data: latest SoccerMon date read {checks['max_date']}; devdata cutoff {checks['cutoff']} (unchanged). Raw PMData "
          "stayed outside the repository.",
          "- Limitations: BPB's fallbacks use the full training-side fold scaler, which mildly overlaps the inner slice "
          "for athletes with no observed value in a window (owner answer 3). Elastic Net minimises squared error, which "
          "is not aligned with the MAE metric. Arm 5 changes the span of past days, not the number of athletes. "
          "Development quarters were used for V2's selection in the main study.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--pmzip", required=True)
    ap.add_argument("--pmdata", required=True)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.run:
        raise C.Refused("--run flag required")
    work = Path(a.work).resolve()
    if ROOT in work.parents or work == ROOT:
        raise C.Refused("--work must be outside the repository")
    CTX["work"] = str(work)
    pmdata = str(Path(a.pmdata).resolve())
    checks = {"gate": C.gate()}
    checks["env"] = env_check()
    s1, n1 = stage1_check(work)
    checks["stage1"] = {k: s1[k] for k in ("prefit_v2", "reproduction_soccermon", "reproduction_pmdata", "counts")}
    checks["stage1"]["forecasts_verified"] = n1
    print("gate, environment and stage 1 passed", flush=True)
    checks["pmdata_copy"] = C.check_pm_zip(a.pmzip, pmdata)
    t = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "paper/supp_baselines/tests/test_tab_parts.py"], cwd=ROOT, capture_output=True, text=True)
    summary = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]
    checks["prefit_tab"] = {"returncode": t.returncode, "summary": summary}
    print("pre-fit unit checks:", summary, flush=True)
    if t.returncode != 0:
        raise C.Refused("pre-fit checks failed: " + summary)
    ok1, d1 = C.sm_counts()
    ok2, d2 = C.pm_counts(pmdata)
    if not (ok1 and ok2):
        raise C.Refused("fold counts differ from the protocol")
    checks["counts"] = {"passed": True}
    reg = prepare(pmdata)
    CTX["reg"] = reg
    checks["features"] = {f"{k[0]} {k[1]} {k[2] or 1.0}": list(v["X_tr"].shape) for k, v in reg.items()}
    if any(v["X_tr"].shape[1] != 420 or not np.isfinite(v["X_tr"]).all() or not np.isfinite(v["X_ev"]).all()
           for v in reg.values()):
        raise C.Refused("feature matrix shape or finiteness")
    lk = {}
    for k in [("sm", q, None) for q in C.QUARTERS] + [("pm", n, None) for n in C.PM_FOLDS]:
        lk[f"{'SoccerMon' if k[0] == 'sm' else 'PMData'} {k[1]}"] = leakage(reg[k])
    checks["leakage"] = lk
    print("leakage:", json.dumps({k: v["passed"] for k, v in lk.items()}), flush=True)
    if not all(v["passed"] for v in lk.values()):
        raise C.Refused("leakage test failed: " + json.dumps(lk))

    # ---------------- arms 2, 3 and arm-5 LightGBM
    base = [("sm", q, None) for q in C.QUARTERS] + [("pm", n, None) for n in C.PM_FOLDS]
    en_jobs = [("en", k + (v,)) for k in base for v in range(7)]
    lgb_jobs = [("lgb", k + (v, s)) for k in base for s in C.SEEDS for v in range(7)]
    h5_jobs = [("lgb", ("sm", q, f, v, s)) for f in C.FRACTIONS for q in C.QUARTERS for s in C.SEEDS for v in range(7)]
    jobs = lgb_jobs + h5_jobs + en_jobs
    assert len(en_jobs) == 49 and len(lgb_jobs) == 147 and len(h5_jobs) == 252
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (name, sec) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name} {sec}", flush=True)

    # ---------------- assemble
    P, sel = {}, {"BPB": {}, "EN": {}, "LGBM": {}}
    en_fits = lgb_tr = 0
    for k in base:
        ds, fold, _ = k
        e = reg[k]
        fd = e["fd"]
        p_bpb, choice, _ = T.bpb(fd, ds, fd.train.subset(fd.inner_slice), e["mem_in"], e["mem_ev"])
        p_en, m_en = assemble("en", ds, fold, None)
        lg = [assemble("lgb", ds, fold, None, s) for s in C.SEEDS]
        en_fits += sum(m["fits"] for m in m_en)
        lgb_tr += sum(m["fits"] for _, ms in lg for m in ms)
        if ds == "sm":
            v2 = [s1_pred("V2", "sm", fold, None, s) for s in C.SEEDS]
            wo = [s1_pred("WO", "sm", fold, None, s) for s in C.SEEDS]
        else:
            fd14 = C.pm_fold(pmdata, fold, 14)
            if not (C.same_windows(fd14.eval, fd.eval) and C.same_scaler(fd14.scaler, fd.scaler)):
                raise C.Refused("PMData history-14 and history-28 folds differ")
            v2 = [s1_pred("V2", "pm", fold, None, s) for s in C.SEEDS]
            wo = [s1_pred("WO", "pm", fold, None, s) for s in C.SEEDS]
        P[(ds, fold)] = {"V2": v2, "WO": wo, "LGBM": [x[0] for x in lg], "EN": [p_en], "BPB": [p_bpb],
                         **{m: [e["mem_ev"][m]] for m in FT.MEMBERS}}
        label = f"{'SoccerMon' if ds == 'sm' else 'PMData'} {fold}"
        sel["BPB"][label] = choice
        sel["EN"][label] = {"answers": [{"alpha": m["alpha"], "l1_ratio": m["l1_ratio"]} for m in m_en],
                            "warnings_inner": sum(m["convergence_warnings_inner"] for m in m_en),
                            "warnings_refit": sum(m["convergence_warnings_refit"] for m in m_en)}
        sel["LGBM"][label] = [[{kk: m[kk] for kk in ("num_leaves", "min_data_in_leaf", "best_iter")} for m in ms] for _, ms in lg]
    P5 = {}
    for q in C.QUARTERS:
        for f in C.FRACTIONS:
            P5[(q, f, "V2")] = [s1_pred("V2", "sm", q, f, s) for s in C.SEEDS]
            lg = [assemble("lgb", "sm", q, f, s) for s in C.SEEDS]
            lgb_tr += sum(m["fits"] for _, ms in lg for m in ms)
            P5[(q, f, "LGBM")] = [x[0] for x in lg]
        P5[(q, 1.0, "V2")] = P[("sm", q)]["V2"]
        P5[(q, 1.0, "LGBM")] = P[("sm", q)]["LGBM"]
    for v in list(P.values()) + list(P5.values()):
        for p in (v.values() if isinstance(v, dict) else [v]):
            if not all(np.isfinite(x).all() for x in p):
                raise C.Refused("non-finite forecast")
    checks["fit_counts"] = {"en_fits": en_fits, "lgb_trainings": lgb_tr}
    if en_fits != 784 or lgb_tr != 315 + 420 + 1260:
        raise C.Refused(f"fit counts differ from protocol §11: {checks['fit_counts']}")

    res = analyse(reg, P)
    h5 = history_length(reg, P5)
    checks["max_date"] = C.max_date_guard()
    checks["cutoff"] = str(C.devdata.CUTOFF)
    text = report(res, sel, h5, checks)
    full = {"protocol": checks["gate"], "label": "SUPPLEMENTARY", "results": res, "selections": sel, "history_length": h5}
    blob = json.dumps(full, default=float) + text
    if re.search(r"Team[AB]-|\bathlete_id\b|\bpm\d\d\b|\bp\d\d\b", blob):
        raise C.Refused("athlete or participant identifiers in the output")
    out = ROOT / C.RESULTS_REL
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(full, indent=1, default=float), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
