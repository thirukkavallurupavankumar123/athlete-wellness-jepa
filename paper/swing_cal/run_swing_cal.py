"""SWING_CAL: one-time run of paper/protocols/SWING_CAL_PROTOCOL.md (pinned in PINS.md).

Usage:  .venv-v2/bin/python -B -m paper.swing_cal.run_swing_cal --work /path/outside/repo --run

1. Gate: protocol and code SHA-256s match PINS.md; FINAL.md §7 code pin matches; no finished report.
2. Pre-fit checks: pytest paper/swing_cal/tests.
3. 12 V2-INC fits (4 development quarters x seeds 0, 1, 2), recipe.fit_v1_final(fd, 14, seed) with defaults plus
   inner_hook; cached outside the repository.
4. Reproduction checks: per-seed scores equal v2/results/ri D0 (<= 1e-12); means reproduce FINAL 0.4722 / 0.7204.
   Any failure stops the run before any swing or coverage number is computed.
5. Analyses (a) and (b); paper/results/swing_cal/{REPORT.md, results.json, checks.json} (aggregates only).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "synth")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import devdata  # noqa: E402
from confirmation import bootstrap as BS  # noqa: E402
from confirmation import metric  # noqa: E402
from v2 import data as D  # noqa: E402
from v2.models import recipe  # noqa: E402
from v2.stage_dc.run_dc import rolling_median_7d  # noqa: E402
from v2.stage_ri import frame as FR  # noqa: E402
from v2.stage_t import stats as ST  # noqa: E402

from paper.swing_cal import lib as L  # noqa: E402

PROTOCOL_REL = "paper/protocols/SWING_CAL_PROTOCOL.md"
PINS_REL = "paper/protocols/PINS.md"
FINAL_REL = "v2/protocols/FINAL.md"
RI_REL = "v2/results/ri/results.json"
RESULTS_REL = "paper/results/swing_cal"
CODE = ["paper/swing_cal/__init__.py", "paper/swing_cal/lib.py", "paper/swing_cal/run_swing_cal.py",
        "paper/swing_cal/tests/__init__.py", "paper/swing_cal/tests/conftest.py", "paper/swing_cal/tests/test_swing_cal.py"]
SEEDS = (0, 1, 2)
TARGETS = FR.TARGETS
FINAL_MEANS = {"primary": 0.4722, "secondary": 0.7204}


class Refused(RuntimeError):
    pass


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(root=ROOT):
    pins = (root / PINS_REL).read_text(encoding="utf-8")
    m = re.search(r"\| `" + re.escape(PROTOCOL_REL) + r"` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \|", pins)
    if not m or sha256(root / PROTOCOL_REL) != m.group(2):
        raise Refused("protocol SHA-256 differs from PINS.md (or no pin)")
    code = dict(re.findall(r"\| `(paper/swing_cal/[^`]+)` \| `([0-9a-f]{64})` \|", pins))
    if set(code) != set(CODE):
        raise Refused(f"PINS.md code table does not list exactly {CODE}")
    bad = [f for f in CODE if sha256(root / f) != code[f]]
    if bad:
        raise Refused(f"code SHA-256 differs from PINS.md: {bad}")
    final = dict(re.findall(r"\| `(v2/[^`]+\.py)` \| `([0-9a-f]{64})` \|", (root / FINAL_REL).read_text(encoding="utf-8")))
    if len(final) != 11:
        raise Refused("FINAL.md code pin not parsed")
    badf = [f for f, h in final.items() if sha256(root / f) != h]
    if badf:
        raise Refused(f"FINAL §7 code pin differs: {badf}")
    if (root / RESULTS_REL / "REPORT.md").exists():
        raise Refused("a finished SWING_CAL run exists (run once)")
    return {"protocol_commit": m.group(1), "protocol_sha256": m.group(2), "code_sha256": code, "final_pin_files": len(final)}


# ---------------------------------------------------------------- fits
STATE = {}


def fold(q):
    if q not in STATE:
        if "day" not in STATE:
            STATE["day"] = D.load()
        STATE[q] = D.load_fold(STATE["day"], D.fold(q), history=28)       # as stage T
    return STATE[q]


def fit_path(work, q, s):
    return Path(work) / "fits" / f"{q}_V2INC_s{s}.npz"


def fit_one(job):
    work, q, s = job
    path = fit_path(work, q, s)
    if path.exists():
        return str(path), "cached"
    recipe.set_determinism()
    fd = fold(q)
    t0 = time.time()
    box = {}
    p, meta = recipe.fit_v1_final(fd, 14, s, log=lambda *a, **k: None, inner_hook=lambda p_in: box.setdefault("p_in", p_in))
    keep = {k: meta[k] for k in ("encoder_best_epoch", "encoder_epochs_run", "readout_stop_epoch", "blend_weights", "inner_score")}
    keep["seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=np.asarray(p, float), p_in=np.asarray(box["p_in"], float), meta=json.dumps(keep, default=float))
    tmp.rename(path)
    return str(path), keep["seconds"]


def load_fit(work, q, s):
    z = np.load(fit_path(work, q, s))
    return z["pred"], z["p_in"], json.loads(str(z["meta"]))


def reproduction(work):
    ri = json.loads((ROOT / RI_REL).read_text(encoding="utf-8"))["quarters"]
    out, ok = {"per_seed": {}}, True
    means = {"primary": [], "secondary": []}
    for q in D.QUARTERS:
        fd = fold(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        g = FR.answer_grids(fd.train.y_raw)
        prim, sec = [], []
        for s in SEEDS:
            p, p_in, _ = load_fit(work, q, s)
            if p.shape != y.shape or not np.isfinite(p).all() or p_in.shape != (int(fd.inner_slice.sum()), 7):
                raise Refused(f"bad fit {q} s{s}")
            prim.append(float(metric.score(y, FR.round_to_answers(p, g), ids, sd)))
            sec.append(float(FR.rmse_score(y, p, ids, sd)))
        ref = ri[q]["arms"]["D0"]
        d1 = max(abs(a - b) for a, b in zip(prim, ref["primary_per_seed"]))
        d2 = max(abs(a - b) for a, b in zip(sec, ref["secondary_per_seed"]))
        out["per_seed"][q] = {"primary": prim, "secondary": sec, "max_abs_diff_primary": d1, "max_abs_diff_secondary": d2,
                              "passed": d1 <= 1e-12 and d2 <= 1e-12}
        ok &= out["per_seed"][q]["passed"]
        means["primary"].append(np.mean(prim)); means["secondary"].append(np.mean(sec))
    m = {k: float(np.mean(v)) for k, v in means.items()}
    out["means"] = m
    out["means_match_final"] = all(round(m[k], 4) == FINAL_MEANS[k] for k in m)
    out["check2_passed"] = bool(ok)
    out["passed"] = bool(ok and out["means_match_final"])
    return out


# ---------------------------------------------------------------- analysis
def analyse(work):
    qs = list(D.QUARTERS)
    athletes = sorted(set().union(*[set(fold(q).eval.athlete_id.astype(str)) for q in qs]))
    A = len(athletes)
    aidx = {a: i for i, a in enumerate(athletes)}
    M = ST.multiplicities(A).astype(float)
    rec = {}
    for q in qs:
        fd = fold(q)
        sc = fd.scaler
        sd = np.asarray(sc.wellness_scale, float)
        y_tr, y_ev = fd.train.y_raw.astype(float), fd.eval.y_raw.astype(float)
        m7_tr, m7_ev = rolling_median_7d(fd.train, sc), rolling_median_7d(fd.eval, sc)
        lab, tau = L.swing_labels(np.abs(y_tr - m7_tr), np.abs(y_ev - m7_ev))
        fits = [load_fit(work, q, s) for s in SEEDS]
        s1 = [np.abs(p - m7_ev) / sd for p, _, _ in fits]
        s2 = L.sd7(fd.eval, sc, L.athlete_train_sd(STATE["day"], fd.fold.train_end)) / sd
        rec[q] = {"fd": fd, "sd": sd, "lab": lab, "tau": tau, "share": lab.mean(0), "s1": s1, "s2": s2, "fits": fits,
                  "ids": fd.eval.athlete_id.astype(str), "y": y_ev}

    # ---------------- (a) within-athlete AUROC (primary)
    cells = {}
    for q in qs:
        r = rec[q]
        for v, t in enumerate(TARGETS):
            inc = bool(L.cell_included(r["share"][v]))
            a1 = L.nanmean_stack([L.within_athlete(x[:, v], r["lab"][:, v], r["ids"], athletes) for x in r["s1"]])
            a1_seeds = [L.within_athlete(x[:, v], r["lab"][:, v], r["ids"], athletes) for x in r["s1"]]
            a2 = L.within_athlete(r["s2"][:, v], r["lab"][:, v], r["ids"], athletes)
            elig = np.isfinite(a2)
            cells[(q, t)] = {"included": inc, "share": float(r["share"][v]), "tau": float(r["tau"][v]),
                             "eligible": int(elig.sum()), "a1": a1, "a1_seeds": a1_seeds, "a2": a2}

    def summarise(get):
        """get(cell) -> per-athlete values [A] (NaN = ineligible). Returns point and draws for cells, quarters, pooled."""
        qp, qd = {}, {}
        cell_pt = {}
        for q in qs:
            pts, drs = [], []
            for t in TARGETS:
                c = cells[(q, t)]
                v = get(c)
                pt = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                cell_pt[(q, t)] = pt
                if c["included"] and np.isfinite(pt):
                    pts.append(pt); drs.append(L.weighted_mean_draws(v, M))
            qp[q] = float(np.mean(pts)) if pts else float("nan")
            qd[q] = L.nanmean_stack(drs) if drs else np.full(len(M), np.nan)
        pooled_pt = float(np.nanmean([qp[q] for q in qs]))
        pooled_dr = L.nanmean_stack([qd[q] for q in qs if np.isfinite(qp[q])])
        return {"cells": cell_pt, "quarters": qp, "pooled": pooled_pt, "pooled_draws": pooled_dr, "quarter_draws": qd}

    def ci(d):
        iv = BS.interval(d)
        return [iv["lower"], iv["upper"]], iv["finite_draws"]

    w1 = summarise(lambda c: c["a1"])
    w2 = summarise(lambda c: c["a2"])
    wd = summarise(lambda c: c["a1"] - c["a2"])
    w1_seeds = [summarise(lambda c, i=i: c["a1_seeds"][i]) for i in range(len(SEEDS))]
    d_ci, d_fin = ci(wd["pooled_draws"])
    a = {"within_athlete": {
        "S1_V2": {"pooled": w1["pooled"], "ci": ci(w1["pooled_draws"])[0], "per_seed_pooled": [x["pooled"] for x in w1_seeds],
                  "quarters": w1["quarters"]},
        "S2_SD7": {"pooled": w2["pooled"], "ci": ci(w2["pooled_draws"])[0], "quarters": w2["quarters"]},
        "A1_delta": {"pooled": wd["pooled"], "ci": d_ci, "finite_draws": d_fin, "quarters": wd["quarters"],
                     "quarter_ci": {q: ci(wd["quarter_draws"][q])[0] for q in qs},
                     "per_seed_pooled": [x["pooled"] - w2["pooled"] for x in w1_seeds]},
    }}
    a["within_athlete"]["A1_label"] = L.a1_label(wd["pooled"], d_ci, [wd["quarters"][q] for q in qs])
    for k in ("S1_V2", "S2_SD7"):
        a["within_athlete"][k]["better_than_chance"] = bool(a["within_athlete"][k]["ci"][0] > 0.5)
    # per answer (pooled over quarters, included cells) for both scores and the difference
    per_ans = {}
    for t in TARGETS:
        row = {}
        for name, get in (("S1_V2", lambda c: c["a1"]), ("S2_SD7", lambda c: c["a2"]), ("delta", lambda c: c["a1"] - c["a2"])):
            pts, drs = [], []
            for q in qs:
                c = cells[(q, t)]
                v = get(c)
                if c["included"] and np.isfinite(v).any():
                    pts.append(float(np.nanmean(v))); drs.append(L.weighted_mean_draws(v, M))
            row[name] = {"value": float(np.mean(pts)) if pts else None, "ci": ci(L.nanmean_stack(drs))[0] if drs else None,
                         "quarters_used": len(pts)}
        per_ans[t] = row
    a["within_athlete"]["per_answer"] = per_ans
    a["cells"] = {f"{q} {t}": {"swing_share": c["share"], "tau": c["tau"], "included": c["included"],
                               "eligible_athletes": c["eligible"], "S1_V2": w1["cells"][(q, t)], "S2_SD7": w2["cells"][(q, t)]}
                  for (q, t), c in cells.items()}

    # ---------------- (a) pooled AUROC (secondary)
    def stacked(v_list, seed=None):
        sc_, lb_, at_ = [], [], []
        for q in qs:
            r = rec[q]
            for v in v_list:
                if not cells[(q, TARGETS[v])]["included"]:
                    continue
                x = r["s1"][seed][:, v] if seed is not None else r["s2"][:, v]
                sc_.append(x); lb_.append(r["lab"][:, v]); at_.append(np.array([aidx[i] for i in r["ids"]]))
        if not sc_:
            return None
        C, P, N = L.pair_counts(np.concatenate(sc_), np.concatenate(lb_), np.concatenate(at_), A)
        return L.weighted_auroc(C, P, N, np.ones(A))[0], L.weighted_auroc(C, P, N, M)

    pooled = {"per_answer": {}}
    acc = {"S1_V2": [], "S2_SD7": [], "delta": []}
    for v, t in enumerate(TARGETS):
        s1r = [stacked([v], seed=i) for i in range(len(SEEDS))]
        s2r = stacked([v])
        if s2r is None:
            pooled["per_answer"][t] = None
            continue
        p1 = float(np.mean([x[0] for x in s1r])); d1 = np.mean([x[1] for x in s1r], 0)
        pooled["per_answer"][t] = {"S1_V2": p1, "S1_ci": ci(d1)[0], "S2_SD7": float(s2r[0]), "S2_ci": ci(s2r[1])[0],
                                   "delta": p1 - float(s2r[0]), "delta_ci": ci(d1 - s2r[1])[0]}
        acc["S1_V2"].append(d1); acc["S2_SD7"].append(s2r[1]); acc["delta"].append(d1 - s2r[1])
    pa = [x for x in pooled["per_answer"].values() if x]
    pooled["mean_over_answers"] = {"S1_V2": float(np.mean([x["S1_V2"] for x in pa])), "S1_ci": ci(np.mean(acc["S1_V2"], 0))[0],
                                   "S2_SD7": float(np.mean([x["S2_SD7"] for x in pa])), "S2_ci": ci(np.mean(acc["S2_SD7"], 0))[0],
                                   "delta": float(np.mean([x["delta"] for x in pa])), "delta_ci": ci(np.mean(acc["delta"], 0))[0]}
    m1 = [stacked(list(range(7)), seed=i) for i in range(len(SEEDS))]
    m2 = stacked(list(range(7)))
    pooled["micro"] = {"S1_V2": float(np.mean([x[0] for x in m1])), "S2_SD7": float(m2[0]),
                       "delta_ci": ci(np.mean([x[1] for x in m1], 0) - m2[1])[0]}
    for k in ("S1", "S2"):
        pooled["mean_over_answers"][f"{k}_better_than_chance"] = bool(pooled["mean_over_answers"][f"{k}_ci"][0] > 0.5)
    a["pooled_auroc_secondary"] = pooled

    # ---------------- (b) calibration
    b = {"levels": {}}
    for alpha in L.ALPHAS:
        nominal = 1 - alpha
        cov_n = np.zeros(A); n_pairs = np.zeros(A); n_win = np.zeros(A)
        cov_ans = np.zeros((A, 7)); n_ans = np.zeros((A, 7))
        perq, widths, qhat_tab = {}, {t: [] for t in TARGETS}, {}
        for q in qs:
            r = rec[q]
            fd = r["fd"]
            y_in = fd.train.y_raw[fd.inner_slice].astype(float)
            ia = np.array([aidx[i] for i in r["ids"]])
            cq = np.zeros((len(r["y"]), 7))
            qh = []
            for p, p_in, _ in r["fits"]:
                qv = np.array([L.conformal_quantile(np.abs(y_in[:, v] - p_in[:, v]), alpha) for v in range(7)])
                qh.append(qv)
                cq += L.covered(r["y"], p, qv[None, :]) / len(SEEDS)
            qh = np.mean(qh, 0)
            qhat_tab[q] = {t: float(x) for t, x in zip(TARGETS, qh)}
            for v, t in enumerate(TARGETS):
                widths[t].append((2 * qh[v], 2 * qh[v] / r["sd"][v]))
            cov_n += np.bincount(ia, weights=cq.sum(1), minlength=A)
            n_pairs += np.bincount(ia, minlength=A) * 7
            n_win += np.bincount(ia, minlength=A)
            for v in range(7):
                cov_ans[:, v] += np.bincount(ia, weights=cq[:, v], minlength=A)
                n_ans[:, v] += np.bincount(ia, minlength=A)
            ath = np.unique(ia)
            rate_q = np.array([cq[ia == i].mean() for i in ath])
            perq[q] = {"window_level": float(cq.mean()), "equal_athlete": float(rate_q.mean()),
                       "per_answer": {t: float(cq[:, v].mean()) for v, t in enumerate(TARGETS)},
                       "calibration_windows": int(len(y_in))}
        present = n_pairs > 0
        wl = float(cov_n.sum() / n_pairs.sum())
        wl_ci = ci((M[:, present] @ cov_n[present]) / (M[:, present] @ n_pairs[present]))[0]
        rate = np.where(present, cov_n / np.maximum(n_pairs, 1), np.nan)
        ea = float(np.nanmean(rate))
        ea_ci = ci(L.weighted_mean_draws(rate, M))[0]
        keep = n_win >= 10
        lev = {"nominal": nominal, "window_level": wl, "window_level_ci": wl_ci, "equal_athlete": ea, "equal_athlete_ci": ea_ci,
               "label": L.coverage_label(wl, wl_ci, nominal), "per_quarter": perq,
               "per_answer_window_level": {t: float(cov_ans[:, v].sum() / n_ans[:, v].sum()) for v, t in enumerate(TARGETS)},
               "spread_all_answers": L.spread(rate[keep], nominal),
               "spread_per_answer": {t: L.spread(cov_ans[keep, v] / n_ans[keep, v], nominal) for v, t in enumerate(TARGETS)},
               "width_raw_mean": {t: float(np.mean([w[0] for w in widths[t]])) for t in TARGETS},
               "width_sd_mean": {t: float(np.mean([w[1] for w in widths[t]])) for t in TARGETS},
               "qhat_seed_mean": qhat_tab}
        lev["athlete_label"] = ("heterogeneous across athletes" if lev["spread_all_answers"]["share_below_nominal_minus_10pts"] > 0.20
                                else "not heterogeneous by the 20% rule")
        b["levels"][f"{int(round(nominal * 100))}%"] = lev
    fits_meta = {f"{q} s{s}": rec[q]["fits"][i][2] for q in qs for i, s in enumerate(SEEDS)}
    return {"athletes_union": A, "eval_windows": int(sum(len(rec[q]["y"]) for q in qs)), "a": a, "b": b,
            "fits": {k: {kk: v[kk] for kk in ("encoder_best_epoch", "readout_stop_epoch", "blend_weights")} for k, v in fits_meta.items()}}


# ---------------------------------------------------------------- report
def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4f}"


def fci(c):
    return "n/a" if c is None else f"[{c[0]:.4f}, {c[1]:.4f}]"


def report(res, checks):
    qs = list(D.QUARTERS)
    a, b = res["a"], res["b"]
    w = a["within_athlete"]
    rp = checks["reproduction"]
    L_ = ["# SWING_CAL: swing-day flagging and calibration of V2-INC (SoccerMon development quarters)", "",
          f"Protocol `{PROTOCOL_REL}` pinned at commit `{checks['gate']['protocol_commit']}`. One run; everything fixed in "
          "advance. Development quarters 2020-Q4..2021-Q3 only (date guard in force). Aggregates only; no athlete IDs.", "",
          "**Configurations:** 0 new trained models (V2-INC regenerated as locked: 12 fits, 4 quarters × seeds 0/1/2); "
          "(a) 1 swing label × 2 pre-specified scores (S1 = V2's predicted |forecast − 7-day median|, S2 = athlete 7-day SD); "
          "(b) 1 split-conformal procedure at 2 levels (80%, 90%). Nothing else was computed.", "",
          f"**Reproduction gate: passed.** Per-seed primary and secondary scores equal stage RI's D0 (max |diff| "
          f"{max(v['max_abs_diff_primary'] for v in rp['per_seed'].values()):.1e} / "
          f"{max(v['max_abs_diff_secondary'] for v in rp['per_seed'].values()):.1e}); means {rp['means']['primary']:.4f} / "
          f"{rp['means']['secondary']:.4f} = FINAL 0.4722 / 0.7204. FINAL §7 code pin matched.", "",
          f"{res['eval_windows']} evaluation windows, {res['athletes_union']} athletes. CIs: paired athlete bootstrap, "
          "2,000 draws, seed 1729 (one multiplicity matrix over the union of athletes).", "",
          "## (a) Swing-day flagging", "",
          "Swing = |answer − athlete's 7-day median| strictly above the 2/3 quantile of the same quantity over the quarter's "
          "training windows. Cells with < 5% (or > 95%) swings are reported but excluded from pooled means.", "",
          "### Primary: within-athlete AUROC (when, not who)", "",
          "| Score | Pooled | 95% CI | " + " | ".join(qs) + " |", "|---|---:|---|" + "---:|" * len(qs)]
    for k, name in (("S1_V2", "S1: V2 predicted departure"), ("S2_SD7", "S2: 7-day SD")):
        L_.append(f"| {name} | {f4(w[k]['pooled'])} | {fci(w[k]['ci'])} | " + " | ".join(f4(w[k]['quarters'][q]) for q in qs) + " |")
    d = w["A1_delta"]
    L_.append(f"| **A1: S1 − S2** | **{d['pooled']:+.4f}** | {fci(d['ci'])} | " + " | ".join(f"{d['quarters'][q]:+.4f}" for q in qs) + " |")
    L_ += ["", f"**A1 verdict: {w['A1_label']}.** Quarters with Δ > 0: {sum(d['quarters'][q] > 0 for q in qs)}/4. "
           f"Per-seed pooled Δ: {', '.join(f'{x:+.4f}' for x in d['per_seed_pooled'])}. "
           f"S1 per-seed pooled AUROC: {', '.join(f4(x) for x in w['S1_V2']['per_seed_pooled'])}.",
           f"Better than chance within athletes (CI lower > 0.5): S1 {w['S1_V2']['better_than_chance']}, S2 {w['S2_SD7']['better_than_chance']}.",
           "", "Per-quarter Δ CIs: " + "; ".join(f"{q} {fci(d['quarter_ci'][q])}" for q in qs), "",
           "Per answer (within-athlete, mean over included quarters):", "",
           "| Answer | S1 | S2 | Δ | Δ 95% CI | quarters used |", "|---|---:|---:|---:|---|---:|"]
    for t, r in w["per_answer"].items():
        L_.append(f"| {t} | {f4(r['S1_V2']['value'])} | {f4(r['S2_SD7']['value'])} | {f4(r['delta']['value'])} | {fci(r['delta']['ci'])} | {r['delta']['quarters_used']} |")
    L_ += ["", "Swing share, eligible athletes (≥ 5 swing and ≥ 5 non-swing targets) and inclusion per quarter × answer:", "",
           "| Quarter | " + " | ".join(TARGETS) + " |", "|---|" + "---|" * 7]
    for q in qs:
        L_.append(f"| {q} | " + " | ".join(
            f"{a['cells'][f'{q} {t}']['swing_share']:.1%}, {a['cells'][f'{q} {t}']['eligible_athletes']} ath"
            + ("" if a["cells"][f"{q} {t}"]["included"] else " (excluded)") for t in TARGETS) + " |")
    p = a["pooled_auroc_secondary"]
    mo = p["mean_over_answers"]
    L_ += ["", "### Secondary: pooled AUROC (mixes who and when; does not decide)", "",
           f"Mean over answers: S1 {f4(mo['S1_V2'])} {fci(mo['S1_ci'])}, S2 {f4(mo['S2_SD7'])} {fci(mo['S2_ci'])}, "
           f"Δ {mo['delta']:+.4f} {fci(mo['delta_ci'])}. Micro (all pairs stacked): S1 {f4(p['micro']['S1_V2'])}, "
           f"S2 {f4(p['micro']['S2_SD7'])}, Δ CI {fci(p['micro']['delta_ci'])}.", "",
           "| Answer | S1 | S1 CI | S2 | S2 CI | Δ | Δ CI |", "|---|---:|---|---:|---|---:|---|"]
    for t, r in p["per_answer"].items():
        if r:
            L_.append(f"| {t} | {f4(r['S1_V2'])} | {fci(r['S1_ci'])} | {f4(r['S2_SD7'])} | {fci(r['S2_ci'])} | {r['delta']:+.4f} | {fci(r['delta_ci'])} |")
    L_ += ["", "## (b) Calibration: split-conformal intervals", "",
           "Interval per answer = unrounded V2-INC forecast ± the conformal quantile of absolute residuals of the selection "
           "pipeline's inner-slice predictions (S−49..S−8; selection encoder trained on targets ≤ S−57, readout stopped and "
           "blended on that slice); coverage judged against the observed answer. Each seed separately, then averaged.", ""]
    for lv, x in b["levels"].items():
        sp = x["spread_all_answers"]
        L_ += [f"### {lv} intervals", "",
               f"- Window-level coverage (pooled): **{x['window_level']:.4f}** {fci(x['window_level_ci'])} → **{x['label']}**.",
               f"- Equal-athlete coverage: {x['equal_athlete']:.4f} {fci(x['equal_athlete_ci'])}.",
               "- Per quarter (window-level / equal-athlete; calibration windows): " + "; ".join(
                   f"{q} {v['window_level']:.3f} / {v['equal_athlete']:.3f} ({v['calibration_windows']})" for q, v in x["per_quarter"].items()),
               f"- Across athletes (≥ 10 windows, n = {sp['athletes']}): min {sp['min']:.3f}, p10 {sp['p10']:.3f}, "
               f"p25 {sp['p25']:.3f}, median {sp['p50']:.3f}, p75 {sp['p75']:.3f}, p90 {sp['p90']:.3f}; share below nominal − 10 pts "
               f"{sp['share_below_nominal_minus_10pts']:.1%} → {x['athlete_label']}.", "",
               "| Answer | coverage | width (raw) | width (SD) | athletes below nominal − 10 pts |", "|---|---:|---:|---:|---:|"]
        for t in TARGETS:
            L_.append(f"| {t} | {x['per_answer_window_level'][t]:.3f} | {x['width_raw_mean'][t]:.2f} | {x['width_sd_mean'][t]:.2f} | "
                      f"{x['spread_per_answer'][t]['share_below_nominal_minus_10pts']:.1%} |")
        L_.append("")
    L_ += ["## Guards and integrity", "",
           f"- Gate: protocol SHA-256, {len(checks['gate']['code_sha256'])} code SHA-256s (PINS.md) and the "
           f"{checks['gate']['final_pin_files']} FINAL §7 file hashes matched.",
           f"- Pre-fit checks (pytest `paper/swing_cal/tests`): {checks['prefit']['summary']}.",
           f"- Reproduction: {sum(v['passed'] for v in rp['per_seed'].values())}/4 quarters per-seed identical (≤ 1e-12); FINAL means reproduced.",
           f"- Data: latest date read {checks['max_date']}; devdata cutoff {checks['cutoff']} (unchanged); no Q4 or test data.",
           "- Limitations stated in the protocol: the calibration model is weaker than the evaluated model (fewer training "
           "targets: conservative), and its readout stop epoch and blend were chosen on the same inner slice (slightly "
           "optimistic); development quarters were used for V2's selection.", ""]
    return "\n".join(L_)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.run:
        raise Refused("--run flag required")
    work = Path(a.work).resolve()
    if ROOT in work.parents or work == ROOT:
        raise Refused("--work must be outside the repository")
    checks = {"gate": gate()}
    print("gate passed", flush=True)
    t = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "paper/swing_cal/tests"],
                       cwd=ROOT, capture_output=True, text=True)
    summary = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]
    checks["prefit"] = {"returncode": t.returncode, "summary": summary}
    print("pre-fit checks:", summary, flush=True)
    if t.returncode != 0:
        raise Refused("pre-fit checks failed: " + summary)
    cutoff = devdata.CUTOFF
    for q in D.QUARTERS:
        fold(q)                                    # load once in the parent; workers inherit by fork
    jobs = [(str(work), q, s) for q in D.QUARTERS for s in SEEDS]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (p, sec) in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            print(f"[{i}/12] {Path(p).name} {sec}", flush=True)
    checks["reproduction"] = reproduction(work)
    print("reproduction:", json.dumps({q: v["passed"] for q, v in checks["reproduction"]["per_seed"].items()}),
          checks["reproduction"]["means"], flush=True)
    if not checks["reproduction"]["passed"]:
        (work / "reproduction_failed.json").write_text(json.dumps(checks["reproduction"], indent=1), encoding="utf-8")
        raise Refused("reproduction checks failed (details in the work folder); no analysis computed")
    res = analyse(work)
    checks["max_date"] = str(STATE["day"]["date"].max().date())
    checks["cutoff"] = str(devdata.CUTOFF)
    assert devdata.CUTOFF == cutoff == np.datetime64("2021-10-01") and checks["max_date"] < "2021-10-01"
    text = report(res, checks)
    blob = json.dumps(res, default=float) + text
    if re.search(r"Team[AB]-|\bathlete_id\b", blob):
        raise Refused("athlete identifiers in the output")
    out = ROOT / RESULTS_REL
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"protocol": checks["gate"], "results": res}, indent=1, default=float), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
