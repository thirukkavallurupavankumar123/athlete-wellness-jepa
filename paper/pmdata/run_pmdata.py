"""PMData replication: the one-time run of protocol paper/protocols/PMDATA_PROTOCOL.md (pinned in PINS.md).

Usage:  .venv-v2/bin/python -B -m paper.pmdata.run_pmdata --data /path/to/unpacked_pmdata --work /path/outside/repo --run

Order (protocol §10):
1. Gate: the protocol and code SHA-256s match PINS.md, and no finished report exists.
2. Pre-fit checks: the pytest suite paper/pmdata/tests (a failure stops the run).
3. Calendars R1 and R0, folds, and the §8 window counts (a mismatch stops the run).
4. 60 encoder fits (A-R1, B-R1, A-R0 x M0, M1 x seeds 0, 1, 2), cached in --work (outside the repository; a resumed
   run reuses finished fits and never refits them).
5. Scoring once, and paper/results/pmdata/{REPORT.md, results.json, checks.json} (aggregates only).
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
from v2.data.calendar import prepare  # noqa: E402
from v2.data.windows import eligible_targets  # noqa: E402
from v2.models import recipe  # noqa: E402
from v2.stage_t import stats as ST  # noqa: E402

from paper.pmdata import calendar as C  # noqa: E402
from paper.pmdata import folds as F  # noqa: E402
from paper.pmdata import model_m1 as M  # noqa: E402
from paper.pmdata import score as SC  # noqa: E402

PROTOCOL_REL = "paper/protocols/PMDATA_PROTOCOL.md"
PINS_REL = "paper/protocols/PINS.md"
RESULTS_REL = "paper/results/pmdata"
CODE = ["paper/pmdata/__init__.py", "paper/pmdata/calendar.py", "paper/pmdata/folds.py", "paper/pmdata/model_m1.py",
        "paper/pmdata/score.py", "paper/pmdata/run_pmdata.py", "paper/pmdata/tests/__init__.py",
        "paper/pmdata/tests/conftest.py", "paper/pmdata/tests/test_pmdata_checks.py"]
SEEDS = (0, 1, 2)
MODELS = ("M0", "M1")
BASELINES = ("median", "mean", "persistence")
MONTHS = {"A-Jan": ("2020-01-01", "2020-01-31"), "A-Feb": ("2020-02-01", "2020-02-29"), "A-Mar": ("2020-03-01", "2020-03-31")}
DESIGNS = (("A", "R1"), ("B", "R1"), ("A", "R0"))
PRIMARY_CONTRASTS = (("C1", "M1", "M0"), ("C2", "M0", "median"), ("C3", "M1", "median"))
DESCRIPTIVE_CONTRASTS = (("D1", "M0", "mean"), ("D2", "M0", "persistence"), ("D3", "M1", "mean"), ("D4", "M1", "persistence"))
# protocol §8: [train, inner_fit, inner_slice, eval, eval participants, eval participants with >= 10 targets]
EXPECTED = {
    ("A", "R1"): {"A-Jan": [472, 135, 245, 369, 16, 16], "A-Feb": [839, 505, 261, 359, 16, 16], "A-Mar": [1189, 850, 255, 267, 15, 11]},
    ("A", "R0"): {"A-Jan": [516, 152, 266, 376, 16, 16], "A-Feb": [897, 552, 267, 360, 16, 16], "A-Mar": [1248, 908, 256, 271, 15, 11]},
    ("B", "R1"): {"B1": [1161, 985, 121, 385, 4, 4], "B2": [1163, 976, 131, 383, 4, 4], "B3": [1160, 972, 132, 386, 4, 4],
                  "B4": [1154, 997, 108, 392, 4, 4]},
}
TOTAL = {"R1": 1546, "R0": 1609}


class Refused(RuntimeError):
    pass


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(root=ROOT):
    pins = (root / PINS_REL).read_text(encoding="utf-8")
    m = re.search(r"\| `" + re.escape(PROTOCOL_REL) + r"` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \|", pins)
    if not m or sha256(root / PROTOCOL_REL) != m.group(2):
        raise Refused("protocol SHA-256 differs from PINS.md (or no pin)")
    code = dict(re.findall(r"\| `(paper/pmdata/[^`]+)` \| `([0-9a-f]{64})` \|", pins))
    if set(code) != set(CODE):
        raise Refused(f"PINS.md code table does not list exactly {CODE}")
    bad = [f for f in CODE if sha256(root / f) != code[f]]
    if bad:
        raise Refused(f"code SHA-256 differs from PINS.md: {bad}")
    if (root / RESULTS_REL / "REPORT.md").exists():
        raise Refused("a finished PMData run exists (run once)")
    return {"protocol_commit": m.group(1), "protocol_sha256": m.group(2), "code_sha256": code}


# ---------------------------------------------------------------- data
def build_data(data):
    out, groups = {}, None
    for design, rule in DESIGNS:
        cal, fb = C.build(data, rule)
        day = prepare(cal)
        fbraw = F.align_fitbit(day, fb)
        end = day["date"].max().to_datetime64().astype("datetime64[D]")
        if design == "A":
            folds = {n: F.PMFold(n, "A", np.datetime64(s) - np.timedelta64(8, "D"), np.datetime64(s), np.datetime64(e))
                     for n, (s, e) in MONTHS.items()}
        else:
            rows = eligible_targets(day)
            ids = day["athlete_id"].to_numpy(str)
            cnt = {a: int((ids[rows] == a).sum()) for a in sorted(set(ids))}
            ncal = {a: int((ids == a).sum()) for a in cnt}
            order = sorted(cnt, key=lambda a: (-cnt[a], -ncal[a], a))
            groups = [[], [], [], []]
            for k, a in enumerate(order):
                g = k % 8
                groups[g if g < 4 else 7 - g].append(a)
            folds = {f"B{i + 1}": F.PMFold(f"B{i + 1}", "B", end, test_ids=tuple(g)) for i, g in enumerate(groups)}
        for name, fold in folds.items():
            out[(design, rule, name)] = {"day": day, "fbraw": fbraw, "fold": fold, "fd": F.load_fold(day, fold)}
    return out


def counts(data):
    res, ok = {}, True
    for (design, rule, name), v in data.items():
        fd = v["fd"]
        pc = {a: int((fd.eval.athlete_id == a).sum()) for a in np.unique(fd.eval.athlete_id)}
        got = [len(fd.train), int(fd.inner_fit.sum()), int(fd.inner_slice.sum()), len(fd.eval), len(pc),
               int(sum(n >= 10 for n in pc.values()))]
        exp = EXPECTED[(design, rule)][name]
        res[f"{design}-{rule}-{name}"] = {"got": got, "expected": exp, "match": got == exp}
        ok &= got == exp
    for rule in ("R1", "R0"):
        k = next(k for k in data if k[1] == rule)
        n = len(eligible_targets(data[k]["day"]))
        res[f"total-{rule}"] = {"got": n, "expected": TOTAL[rule], "match": n == TOTAL[rule]}
        ok &= n == TOTAL[rule]
    return ok, res


def integrity(data):
    """Leakage, guard and scaler checks (protocol §3.4, §4.2)."""
    out = {"max_calendar_date": None, "cutoff": str(devdata.CUTOFF), "history_before_target": True,
           "fitbit_scaler_rows_training_only": True, "eval_disjoint_from_train": True}
    mx = []
    for (design, rule, name), v in data.items():
        day, fd, fold = v["day"], v["fd"], v["fold"]
        dates = day["date"].to_numpy().astype("datetime64[D]")
        mx.append(dates.max())
        for ws in (fd.train, fd.eval):
            r = ws.row
            ok = (dates[r - 1] == ws.target_date.astype("datetime64[D]") - np.timedelta64(1, "D")) | (day["pos"].to_numpy()[r] == 0)
            out["history_before_target"] &= bool(ok.all())
        tr = fold.train_rows(day)
        if design == "A":
            out["fitbit_scaler_rows_training_only"] &= bool((dates[tr] <= fold.train_end).all()) and \
                bool((dates[tr].max() < fold.eval_start))
        else:
            out["fitbit_scaler_rows_training_only"] &= not np.isin(day["athlete_id"].to_numpy(str)[tr], fold.test_ids).any()
        out["eval_disjoint_from_train"] &= not (set(fd.train.keys) & set(fd.eval.keys))
    out["max_calendar_date"] = str(max(mx))
    out["passed"] = bool(all(v for k, v in out.items() if isinstance(v, bool)) and max(mx) < np.datetime64("2021-10-01"))
    return out


# ---------------------------------------------------------------- fits
DATA = None


def fit_path(work, key, model, seed):
    return Path(work) / "fits" / f"{key[0]}_{key[1]}_{key[2]}_{model}_s{seed}.npz"


def fit_one(job):
    work, key, model, seed = job
    path = fit_path(work, key, model, seed)
    if path.exists():
        return str(path), "cached"
    recipe.set_determinism()
    v = DATA[key]
    fd, day, fold = v["fd"], v["day"], v["fold"]
    t0 = time.time()
    quiet = lambda *a, **k: None  # noqa: E731
    if model == "M0":
        p, meta = recipe.fit_v1_final(fd, 14, seed, log=quiet)
        fb_n = None
    else:
        fs = F.FitbitScaler.fit(v["fbraw"], fold.train_rows(day))
        z, m = fs.transform(v["fbraw"])
        with M.as_m1(seed, lambda ws: F.fitbit_windows(day, ws.row, z, m)):
            p, meta = recipe.fit_v1_final(fd, 14, seed, log=quiet)
        fb_n = fs.n_train.tolist()
    keep = {k: meta[k] for k in ("encoder_best_epoch", "encoder_epochs_run", "encoder_inner_probe", "readout_stop_epoch",
                                 "blend_weights", "inner_score")}
    keep["fitbit_train_counts"] = fb_n
    keep["seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=np.asarray(p, float), meta=json.dumps(keep, default=float))
    tmp.rename(path)
    return str(path), keep["seconds"]


def load_fit(work, key, model, seed):
    z = np.load(fit_path(work, key, model, seed))
    return z["pred"], json.loads(str(z["meta"]))


# ---------------------------------------------------------------- analysis
def analyse(data, work):
    res = {}
    for design, rule in DESIGNS:
        keys = sorted((k for k in data if k[:2] == (design, rule)), key=lambda k: k[2])
        parts = sorted(set().union(*[set(data[k]["fd"].eval.athlete_id) for k in keys]))
        errs, metas = {}, {}
        for k in keys:
            fd = data[k]["fd"]
            for b, pred in SC.baselines(fd).items():
                errs[(k[2], b, None)] = SC.std_errors(fd, pred)
            for mdl in MODELS:
                for s in SEEDS:
                    pred, meta = load_fit(work, k, mdl, s)
                    if pred.shape != fd.eval.y_raw.shape or not np.isfinite(pred).all():
                        raise ValueError(f"bad predictions {k} {mdl} {s}")
                    errs[(k[2], mdl, s)] = SC.std_errors(fd, pred)
                    metas[(k[2], mdl, s)] = meta
        arms = list(MODELS) + list(BASELINES)
        seeds_of = lambda a: SEEDS if a in MODELS else (None,)  # noqa: E731
        fold_names = [k[2] for k in keys]
        ids = {k[2]: data[k]["fd"].eval.athlete_id for k in keys}

        def comp(arm, seed, folds):
            return SC.pooled([(ids[f], errs[(f, arm, seed)]) for f in folds], parts)

        scores = {}
        for a in arms:
            entry = {}
            for scope in ["pooled"] + fold_names:
                fl = fold_names if scope == "pooled" else [scope]
                per = [comp(a, s, fl) for s in seeds_of(a)]
                entry[scope] = {m: {"per_seed": [float(np.nanmean(c[m])) for c in per] if a in MODELS else None,
                                    "mean": float(np.mean([np.nanmean(c[m]) for c in per]))} for m in ("primary", "secondary")}
            scores[a] = entry
        reportable = {}
        for f in fold_names:
            pc = {a: int((ids[f] == a).sum()) for a in np.unique(ids[f])}
            reportable[f] = {"participants": len(pc), "participants_ge10": int(sum(n >= 10 for n in pc.values())),
                             "reported": bool(sum(n >= 10 for n in pc.values()) >= 10)}

        def pdiff(x, y, folds, m):
            dx = np.mean([comp(x, s, folds)[m] for s in seeds_of(x)], 0)
            dy = np.mean([comp(y, s, folds)[m] for s in seeds_of(y)], 0)
            d = dx - dy
            return d[np.isfinite(d)]

        contrasts = {}
        for cid, x, y in PRIMARY_CONTRASTS + DESCRIPTIVE_CONTRASTS:
            for m in ("primary", "secondary"):
                d = pdiff(x, y, fold_names, m)
                c = SC.contrast(d, ST.multiplicities(len(d)))
                per_fold = {}
                for f in fold_names:
                    dfo = pdiff(x, y, [f], m)
                    per_fold[f] = SC.contrast(dfo, ST.multiplicities(len(dfo)))
                    per_fold[f]["reported"] = reportable[f]["reported"]
                fold_deltas = [per_fold[f]["delta"] for f in fold_names if reportable[f]["reported"]]
                if cid.startswith("C") and m == "primary":
                    label, crit = SC.verdict(c, fold_deltas, robust_allowed=(design == "A"))
                    if rule == "R0":
                        label = "sensitivity: " + label
                else:
                    label, crit = "descriptive", {}
                # per-seed pooled deltas (score difference per seed; baselines are seed-independent)
                per_seed = [float(np.nanmean(comp(x, s if x in MODELS else None, fold_names)[m]) -
                                  np.nanmean(comp(y, s if y in MODELS else None, fold_names)[m])) for s in SEEDS]
                contrasts[f"{cid} {x} - {y} [{m}]"] = {"pooled": c, "per_fold": per_fold if design == "A" else None,
                                                       "per_seed_delta": per_seed, "label": label, "criteria": crit}
        fits = {f"{f} {mdl}": {"best_epoch": [metas[(f, mdl, s)]["encoder_best_epoch"] for s in SEEDS],
                               "readout_stop_epoch": [metas[(f, mdl, s)]["readout_stop_epoch"] for s in SEEDS],
                               "inner_score": [metas[(f, mdl, s)]["inner_score"] for s in SEEDS],
                               "fitbit_train_counts": metas[(f, "M1", 0)]["fitbit_train_counts"] if mdl == "M1" else None}
                for f in fold_names for mdl in MODELS}
        per_target = {}
        for a in arms:
            v = []
            for s in seeds_of(a):
                ea = np.concatenate([errs[(f, a, s)]["abs"] for f in fold_names])
                ia = np.concatenate([ids[f] for f in fold_names]).astype(str)
                v.append(np.mean([ea[ia == p].mean(0) for p in parts], 0))
            per_target[a] = np.mean(v, 0).round(5).tolist()
        res[f"{design}-{rule}"] = {"participants": len(parts), "eval_targets": int(sum(len(ids[f]) for f in fold_names)),
                                   "folds": reportable, "scores": scores, "contrasts": contrasts, "fits": fits,
                                   "per_target_primary": per_target}
    return res


# ---------------------------------------------------------------- report
def report(res, checks):
    L = ["# PMData replication: results", "",
         f"Protocol `{PROTOCOL_REL}` pinned at commit `{checks['gate']['protocol_commit']}` (SHA-256 "
         f"`{checks['gate']['protocol_sha256'][:16]}…`). One run, all settings fixed in advance. Aggregates only; no participant IDs.",
         "", "Configurations: **2 learned (M0, M1) + 3 deterministic baselines (7-day median, 7-day mean, persistence)**; "
         "60 encoder fits (A-R1, B-R1, A-R0 × 2 models × seeds 0/1/2), each scored separately. Nothing else was fitted on PMData.",
         "", "Primary metric: equal-participant standardised MAE after rounding to the integer answer grid (lower is better). "
         "Secondary: unrounded RMSE. Contrasts X − Y < 0 favour X. CIs: paired participant bootstrap, 2,000 draws, seed 1729 "
         "(approximate with 16 clusters). Sign count: participants favouring X / favouring Y (ties excluded); threshold "
         "≥ 12/16 (one-sided exact sign test p < 0.05; recomputed for untied n).", ""]
    titles = {"A-R1": "Design A (rolling monthly origin), rule R1: PRIMARY",
              "B-R1": "Design B (leave-participants-out 4×4), rule R1: SECONDARY, descriptive, never robust",
              "A-R0": "Design A, rule R0 (readiness 0 valid): SENSITIVITY"}
    for k, r in res.items():
        L += [f"## {titles[k]}", "", f"{r['participants']} participants, {r['eval_targets']} evaluation targets.", ""]
        if k.startswith("A"):
            L += ["Fold reporting rule (≥ 10 participants with ≥ 10 targets): " + ", ".join(
                f"{f} {v['participants_ge10']}/{v['participants']} → {'reported' if v['reported'] else 'not reported'}"
                for f, v in r["folds"].items()), ""]
        scopes = ["pooled"] + (list(r["folds"]) if k.startswith("A") else [])
        for m in ("primary", "secondary"):
            L += [f"**Scores, {m}** (seed mean; per seed in brackets)", "",
                  "| Arm | " + " | ".join(scopes) + " |", "|---|" + "---:|" * len(scopes)]
            for a, e in r["scores"].items():
                cells = []
                for s in scopes:
                    x = e[s][m]
                    cells.append(f"{x['mean']:.4f}" + (f" [{', '.join(f'{v:.4f}' for v in x['per_seed'])}]" if x["per_seed"] else ""))
                L.append(f"| {a} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["**Contrasts** (pooled)", "",
              "| Contrast | Δ | 95% CI | sign X/Y (ties) | p one-sided | per-seed Δ | per-fold Δ | Verdict |",
              "|---|---:|---|---|---:|---|---|---|"]
        for cname, c in r["contrasts"].items():
            p = c["pooled"]
            pfirst = p["p_first"] if p["delta"] < 0 else p["p_second"]
            pf = "; ".join(f"{f[2:]} {v['delta']:+.4f}" for f, v in c["per_fold"].items()) if c["per_fold"] else "n/a"
            L.append(f"| {cname} | {p['delta']:+.4f} | [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] | "
                     f"{p['favour_first']}/{p['favour_second']} ({p['ties']}) | {pfirst:.4f} | "
                     f"{', '.join(f'{v:+.4f}' for v in c['per_seed_delta'])} | {pf} | {c['label']} |")
        L.append("")
        if k.startswith("A"):
            L += ["Per-fold contrast CIs (primary metric):", ""]
            for cname, c in r["contrasts"].items():
                if cname.startswith("C") and "[primary]" in cname:
                    L.append(f"- {cname}: " + "; ".join(f"{f} {v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}], "
                                                         f"sign {v['favour_first']}/{v['favour_second']}"
                                                         for f, v in c["per_fold"].items()))
            L.append("")
        L += ["Per-target primary error (pooled, seed mean; readiness, fatigue, sleep_duration, sleep_quality, stress, "
              "soreness, mood):", ""]
        L += [f"- {a}: " + ", ".join(f"{v:.3f}" for v in t) for a, t in r["per_target_primary"].items()]
        L += ["", "Selected encoder epochs (seeds 0/1/2): " + "; ".join(
            f"{f} {', '.join(map(str, v['best_epoch']))}" for f, v in r["fits"].items()), ""]
    g = checks
    L += ["## Guard and integrity checks", "",
          f"- Gate: protocol SHA-256 and {len(g['gate']['code_sha256'])} code SHA-256s match `PINS.md`: passed.",
          f"- Pre-fit checks (pytest `paper/pmdata/tests`): {g['prefit']['summary']}.",
          f"- Window counts vs protocol §8: {'all match' if g['counts']['passed'] else 'MISMATCH'} "
          f"({sum(v['match'] for v in g['counts']['detail'].values())}/{len(g['counts']['detail'])}).",
          f"- Integrity: history strictly before the target {g['integrity']['history_before_target']}; input scalers "
          f"(calendar and Fitbit) on training rows only {g['integrity']['fitbit_scaler_rows_training_only']}; evaluation "
          f"disjoint from training {g['integrity']['eval_disjoint_from_train']}; latest PMData date "
          f"{g['integrity']['max_calendar_date']}; devdata cutoff {g['integrity']['cutoff']} (unchanged).",
          "- No SoccerMon data read by the run. Raw PMData stayed outside the repository; no participant IDs in any output "
          f"(scan: {g['privacy']}).", ""]
    return "\n".join(L)


def main(argv=None):
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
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
    t = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "paper/pmdata/tests"],
                       cwd=ROOT, capture_output=True, text=True)
    summary = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]
    checks["prefit"] = {"returncode": t.returncode, "summary": summary}
    print("pre-fit checks:", summary, flush=True)
    if t.returncode != 0:
        raise Refused("pre-fit checks failed: " + summary)
    cutoff = devdata.CUTOFF
    DATA = build_data(a.data)
    ok, det = counts(DATA)
    checks["counts"] = {"passed": ok, "detail": det}
    if not ok:
        raise Refused("window counts differ from protocol §8: " + json.dumps(det))
    checks["integrity"] = integrity(DATA)
    if not checks["integrity"]["passed"]:
        raise Refused("integrity check failed: " + json.dumps(checks["integrity"]))
    print("counts and integrity passed", flush=True)
    jobs = [(str(work), k, mdl, s) for k in DATA for mdl in MODELS for s in SEEDS]
    assert len(jobs) == 60
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (p, sec) in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            print(f"[{i}/60] {Path(p).name} {sec}", flush=True)
    res = analyse(DATA, work)
    assert devdata.CUTOFF == cutoff == np.datetime64("2021-10-01")
    out = ROOT / RESULTS_REL
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(res)
    checks["privacy"] = "clean" if not re.search(r"\bpm\d\d\b|\bp\d\d\b", blob) else "FOUND IDS"
    if checks["privacy"] != "clean":
        raise Refused("participant labels in results")
    text = report(res, checks)
    if re.search(r"\bpm\d\d\b|\bp\d\d\b", text):
        raise Refused("participant labels in report")
    (out / "results.json").write_text(json.dumps({"protocol": checks["gate"], "results": res}, indent=1), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
