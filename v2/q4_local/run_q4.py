"""Q4_LOCAL: one-time retrospective 2021-Q4 scoring of the locked V2-INC and V1 final (protocol v2/protocols/Q4_LOCAL.md).

LOCAL MACHINE ONLY. The cloud has no data dated >= 2021-10-01; there the gate refuses (no full calendar).

Order: gate (flag, freeze + protocol hash, FINAL.md code pin, run-once marker, full-calendar SHA-256) -> raise the
in-process date cutoff to 2022-01-01 -> data equivalence and window counts -> FINAL reproduction check on the
2021-Q3 development fold (seed 0, within 1e-3 of the committed stage-RI scores) -> marker Q4_SCORING_STARTED.json ->
6 fits on the 2021-Q4 fold (V2-INC and V1 final x seeds 0/1/2) -> scoring and report -> Q4_SCORING_FINISHED.json.
Every result is labelled retrospective (the period was seen for V0 and V1).

Usage (local machine, after the user's go-ahead):
    python -B -m v2.q4_local.run_q4 --run-q4-local                 (new run)
    python -B -m v2.q4_local.run_q4 --run-q4-local --resume RUN    (continue an interrupted run; reuses finished fits)
"""
import argparse
import dataclasses
import datetime
import hashlib
import io
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_REL = "v2/protocols/Q4_LOCAL.md"
FREEZE_REL = "v2/protocols/Q4_LOCAL_FREEZE.json"
FINAL_REL = "v2/protocols/FINAL.md"
RESULTS_REL = "v2/results/q4_local"
WORK_REL = "v2/_work/q4_local"
RI_RESULTS_REL = "v2/results/ri/results.json"
START_MARKER, FINISH_MARKER = "Q4_SCORING_STARTED.json", "Q4_SCORING_FINISHED.json"
FROZEN_CODE = ("v2/q4_local/__init__.py", "v2/q4_local/run_q4.py", "v2/stage_t/run_t.py", "v2/stage_t/stats.py",
               "v2/stage_dc/run_dc.py", "v2/stage_ri/run_ri.py")
REPRO_TOL = 1e-3
SEEDS = (0, 1, 2)
ARMS = {"V2INC": 14, "V1F": 7}                                   # FINAL.md: recipe.fit_v1_final(fd, H, seed), defaults


@dataclasses.dataclass(frozen=True)
class Block:
    name: str
    train_end: str
    eval_start: str
    eval_end: str
    cutoff: str                  # in-process devdata cutoff after the gate (first refused date)
    expected_windows: int
    expected_athletes: int
    calendar_rel: str
    calendar_sha256: str


Q4 = Block("2021-Q4", "2021-09-30", "2021-10-08", "2021-12-31", "2022-01-01", 1671, 45,
           "analysis/pipeline_h7/athlete_days.csv", "9ea3cd718daa100589228e7b8276cd92f42c66fd3d648383df5df9dbfc61b6f2")


class Refused(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}]", *a, flush=True)


# ---------------------------------------------------------------- gate (no data read)
def final_pin(root=ROOT):
    import re
    text = (Path(root) / FINAL_REL).read_text(encoding="utf-8")
    pins = dict(re.findall(r"\| `(v2/[^`]+\.py)` \| `([0-9a-f]{64})` \|", text))
    bad = [f for f, h in pins.items() if not (Path(root) / f).is_file() or sha256(Path(root) / f) != h]
    return {"files": len(pins), "mismatched": bad, "passed": len(pins) == 11 and not bad}


def markers(root=ROOT):
    base = Path(root) / RESULTS_REL
    return sorted(p.parent.name for p in base.glob(f"*/{START_MARKER}")) if base.is_dir() else []


def gate(args, root=ROOT, block=Q4):
    """Raise Refused unless every §5 condition holds. Returns (freeze record, run name)."""
    root = Path(root)
    if not args.run_q4_local:
        raise Refused("flag --run-q4-local not given")
    fp = root / FREEZE_REL
    if not fp.is_file():
        raise Refused(f"{FREEZE_REL} does not exist")
    freeze = json.loads(fp.read_text(encoding="utf-8"))
    if freeze.get("protocol_sha256") != sha256(root / PROTOCOL_REL):
        raise Refused("protocol SHA-256 differs from the freeze")
    for f, h in freeze.get("code_sha256", {}).items():
        if not (root / f).is_file() or sha256(root / f) != h:
            raise Refused(f"code SHA-256 differs from the freeze: {f}")
    if set(freeze.get("code_sha256", {})) != set(FROZEN_CODE):
        raise Refused("freeze does not list exactly the runner code files")
    pin = final_pin(root)
    if not pin["passed"]:
        raise Refused(f"FINAL.md code pin fails: {pin['mismatched'] or pin['files']}")
    started = markers(root)
    if args.resume:
        if args.resume not in started:
            raise Refused(f"--resume {args.resume}: no started run of that name")
        if (root / RESULTS_REL / args.resume / FINISH_MARKER).exists():
            raise Refused(f"--resume {args.resume}: that run already finished")
        m = json.loads((root / RESULTS_REL / args.resume / START_MARKER).read_text(encoding="utf-8"))
        if m.get("freeze_sha256") != sha256(fp):
            raise Refused("--resume: the freeze changed since the run started")
        run = args.resume
    else:
        if started:
            raise Refused(f"run-once: a Q4 scoring run already started ({', '.join(started)})")
        run = args.out or datetime.datetime.now(datetime.timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        if (root / RESULTS_REL / run).exists():
            raise Refused(f"output folder exists: {RESULTS_REL}/{run}")
    cal = root / block.calendar_rel
    if not cal.is_file():
        raise Refused(f"{block.calendar_rel} not found (local machine only)")
    if sha256(cal) != block.calendar_sha256:
        raise Refused(f"{block.calendar_rel}: SHA-256 differs from the pinned value")
    return freeze, run


def raise_cutoff(block=Q4):
    """Only after the gate: the in-process devdata cutoff becomes block.cutoff. Returns the previous value."""
    import devdata
    prev = devdata.CUTOFF
    devdata.CUTOFF = np.datetime64(block.cutoff)
    return prev


# ---------------------------------------------------------------- data
def full_calendar(block=Q4, root=ROOT):
    """The frozen athlete-day table, rows dated <= block.eval_end (later rows discarded as text, never parsed), prepared
    by v2.data.calendar.prepare (every date guarded with the current cutoff)."""
    import pandas as pd
    from v2.data import calendar as C
    path = Path(root) / block.calendar_rel
    if sha256(path) != block.calendar_sha256:
        raise Refused("calendar SHA-256 differs")
    kept = []
    with open(path, newline="", encoding="utf-8") as f:
        header = f.readline()
        import csv
        di = next(csv.reader([header])).index("date")
        for line in f:
            date = line.split(",", di + 1)[di]
            if len(date) != 10 or date[4] != "-":
                raise Refused("unexpected calendar layout")
            if date <= block.eval_end:
                kept.append(line)
    day = pd.read_csv(io.StringIO(header + "".join(kept)), parse_dates=["date"])
    return C.prepare(day)


def truncate(day, last):
    d = day.loc[day["date"] <= np.datetime64(last)].reset_index(drop=True)
    return d


def data_equivalence(full_day):
    """§6.1: full calendar <= 2021-09-30 equals the development calendar (every V2 column, every row)."""
    from v2 import data as D
    dev = D.load()
    cut = truncate(full_day, "2021-09-30")
    same = list(cut.columns) == list(dev.columns) and len(cut) == len(dev) and cut.equals(dev)
    return {"rows_dev": int(len(dev)), "rows_full_truncated": int(len(cut)), "rows_full_total": int(len(full_day)),
            "max_date_full": str(full_day["date"].max().date()), "identical": bool(same)}


def block_fold(day, block=Q4):
    from v2.data import Fold, load_fold
    f = Fold(block.name, np.datetime64(block.train_end), np.datetime64(block.eval_start), np.datetime64(block.eval_end))
    return load_fold(day, f, history=28)


def counts(fd, block=Q4):
    c = {"eval_windows": int(len(fd.eval)), "eval_athletes": int(len(np.unique(fd.eval.athlete_id))),
         "train_windows": int(len(fd.train)), "inner_fit": int(fd.inner_fit.sum()), "inner_slice": int(fd.inner_slice.sum()),
         "eval_first": str(fd.eval.target_date.min()), "eval_last": str(fd.eval.target_date.max()),
         "train_last": str(fd.train.target_date.max())}
    c["passed"] = (c["eval_windows"] == block.expected_windows and c["eval_athletes"] == block.expected_athletes
                   and c["inner_fit"] > 0 and c["inner_slice"] > 0 and c["train_last"] <= block.train_end
                   and c["eval_first"] >= block.eval_start and c["eval_last"] <= block.eval_end)
    return c


# ---------------------------------------------------------------- fits (worker processes)
_STATE = {}


def _fold(kind, block):
    if kind not in _STATE:
        if kind == "repro":                                   # development fold 2021-Q3 from data_dev
            from v2 import data as D
            _STATE[kind] = D.load_fold(D.load(), D.fold("2021-Q3"), history=28)
        else:
            raise_cutoff(block)
            _STATE[kind] = block_fold(full_calendar(block), block)
    return _STATE[kind]


def fit_paths(work, kind, arm, seed):
    base = Path(work) / kind / f"{arm}_seed{seed}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def fit_task(task):
    kind, arm, seed, work, block = task
    from v2.stage_t import run_t
    guard = run_t.setup(work)
    from confirmation import metric
    from v2.models import recipe
    jp, npz = fit_paths(work, kind, arm, seed)
    if jp.exists() and npz.exists():
        return kind, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd = _fold(kind, block)
    p, meta = recipe.fit_v1_final(fd, ARMS[arm], seed, log=lambda *a: log(f"[{kind} {arm} s{seed}]", *a), in_sample=True)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"kind": kind, "arm": arm, "history": ARMS[arm], "seed": seed, "seconds": round(time.time() - t, 1),
            "eval_score_unrounded": float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd)), **meta}
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, prediction=p, window_id=run_t.window_ids(fd.eval))
    jp.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    return kind, arm, seed, "fitted", guard["denied"]


def run_tasks(tasks, work, block, workers=4):
    denied = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for kind, arm, seed, status, den in pool.imap_unordered(fit_task, [(*t, str(work), block) for t in tasks]):
            denied = max(denied, den)
            log(f"{kind} {arm} s{seed}: {status}")
    return denied


def load_fits(work, kind, arm, fd, seeds=SEEDS):
    from v2.stage_t.run_t import window_ids
    ids = window_ids(fd.eval)
    preds, metas = [], []
    for s in seeds:
        jp, npz = fit_paths(work, kind, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise Refused(f"{kind} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text(encoding="utf-8")))
    return preds, metas


# ---------------------------------------------------------------- reproduction check (§6.3)
def reproduction(work, root=ROOT):
    from confirmation import metric
    from v2 import data as D
    from v2.stage_ri import frame as F
    ri = json.loads((Path(root) / RI_RESULTS_REL).read_text(encoding="utf-8"))
    fd = D.load_fold(D.load(), D.fold("2021-Q3"), history=28)
    y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
    g = F.answer_grids(fd.train.y_raw)
    out = {}
    for arm, ref in (("V2INC", "D0"), ("V1F", "v1_final")):
        (p,), (m,) = load_fits(work, "repro", arm, fd, seeds=(0,))
        prim = float(metric.score(y, F.round_to_answers(p, g), ids, sd))
        sec = F.rmse_score(y, p, ids, sd)
        r = ri["quarters"]["2021-Q3"]["arms"][ref]
        out[arm] = {"primary": prim, "primary_committed": r["primary_per_seed"][0], "secondary": sec,
                    "secondary_committed": r["secondary_per_seed"][0],
                    "abs_diff_max": max(abs(prim - r["primary_per_seed"][0]), abs(sec - r["secondary_per_seed"][0])),
                    "encoder_best_epoch": m["encoder_best_epoch"], "readout_stop_epoch": m["readout_stop_epoch"]}
    out["passed"] = all(v["abs_diff_max"] <= REPRO_TOL for v in out.values() if isinstance(v, dict))
    return out


# ---------------------------------------------------------------- scoring
LABEL = {"V2INC": "V2-INC (final V2)", "V1F": "V1 final", "median": "7-day median", "r7": "7-day mean"}
ORDER = ("V2INC", "V1F", "median", "r7")
CONTRASTS = (("V2-INC - V1 final", "V2INC", "V1F"), ("V2-INC - 7-day median", "V2INC", "median"),
             ("V1 final - 7-day median", "V1F", "median"))


def analyse(fd, preds_by_arm, metas_by_arm):
    """Scores, contrasts and descriptives for one block. preds_by_arm: {arm: [pred per seed]} for V2INC and V1F."""
    from confirmation import metric
    from v2.stage_dc import run_dc
    from v2.stage_ri import frame as F
    from v2.stage_t import run_t
    from v2.stage_t import stats as S
    y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
    base = np.asarray(fd.eval.baseline_raw, float)
    g = F.answer_grids(fd.train.y_raw)
    athletes = np.unique(ids)
    mult = S.multiplicities(len(athletes))
    thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
    labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
    labels["v1_window_rule"], _ = S.v1_window_rule(y, base, sd)
    preds = dict(preds_by_arm)
    preds["median"] = [run_dc.rolling_median_7d(fd.eval, fd.scaler)]
    preds["r7"] = [base]
    res = {"status": "retrospective (2021-Q4 was seen for V0 and V1)", "counts": {"windows": int(len(y)), "athletes": int(len(athletes))},
           "grids": {t: [float(x[0]), float(x[-1]), len(x)] for t, x in zip(F.TARGETS, g)}, "arms": {}, "contrasts": {}, "swing": {}, "fits": {}}
    comp = {}
    for arm in ORDER:
        ps = preds[arm]
        rp = [F.round_to_answers(p, g) for p in ps]
        prim = [float(metric.score(y, r, ids, sd)) for r in rp]
        sec = [F.rmse_score(y, p, ids, sd) for p in ps]
        cp, cs = [], []
        for p, r in zip(ps, rp):
            a, c1 = metric.athlete_composites(y, r, ids, sd)
            a2, c2 = F.rmse_composites(y, p, ids, sd)
            assert np.array_equal(np.asarray(a).astype(str), athletes) and np.array_equal(a2, athletes)
            cp.append(c1); cs.append(c2)
        comp[arm] = {"primary": np.mean(cp, 0), "secondary": np.mean(cs, 0)}
        ds = [S.dispersion(y, p, ids) for p in ps]
        res["arms"][arm] = {"primary": float(np.mean(prim)), "primary_per_seed": prim, "secondary": float(np.mean(sec)), "secondary_per_seed": sec,
                            "mae_unrounded": float(np.mean([metric.score(y, p, ids, sd) for p in ps])),
                            "primary_per_variable": np.mean([metric.per_variable(y, r, ids, sd) for r in rp], 0).tolist(),
                            "secondary_per_variable": np.mean([F.rmse_per_variable(y, p, ids, sd) for p in ps], 0).tolist(),
                            "bias_share_unrounded": float(np.mean([S.bias_share(y, p, ids, sd)[0] for p in ps])),
                            "within_athlete_sd_ratio": [float(np.mean([d[i]["within_athlete_sd_ratio"] for d in ds])) for i in range(7)]}
        for rule, bins in run_t.RULES.items():
            st = S.mean_bin_stats([S.bin_stats(y, r, ids, sd, labels[rule], len(bins)) for r in rp])
            res["swing"].setdefault(rule, {})[arm] = {n: v for n, v in zip(bins, st)}
        if arm in metas_by_arm:
            res["fits"][arm] = [run_t.fit_summary(m) for m in metas_by_arm[arm]]
    for n, a, b in CONTRASTS:
        for m in ("primary", "secondary"):
            diff = comp[a][m] - comp[b][m]
            res["contrasts"][f"{n} [{m}]"] = {"delta": res["arms"][a][m] - res["arms"][b][m], "ci": S.ci(diff, mult),
                                               "label": "retrospective"}
    res["representation_level"] = {}
    for n, _, b in CONTRASTS:
        p, s = res["contrasts"][f"{n} [primary]"]["ci"], res["contrasts"][f"{n} [secondary]"]["ci"]
        lab = "yes (favours first)" if (p[1] < 0 and s[1] < 0) else ("yes (favours second)" if (p[0] > 0 and s[0] > 0) else "no")
        res["representation_level"][n] = lab + (" — secondary vs median: median is not RMSE-optimal" if b == "median" else "")
    return res


def report(res, checks, block=Q4):
    from v2.stage_ri import frame as F
    ci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"  # noqa: E731
    L = [f"# Q4_LOCAL: retrospective {block.name} scoring of the final V2", "",
         f"**RETROSPECTIVE.** {block.name} (targets {block.eval_start}..{block.eval_end}) is the V0 test period; it was seen for V0 "
         "and for V1. Nothing here is confirmatory; nothing was chosen on it. Protocol `v2/protocols/Q4_LOCAL.md`; model "
         "`v2/protocols/FINAL.md` (locked). Training targets ≤ " + block.train_end + "; 7-day purge; inner slice and readout as FINAL.md. "
         "Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of unrounded "
         "predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Paired whole-athlete bootstrap 95% CIs (2,000 draws, "
         "seed 1729).", "", f"Windows {res['counts']['windows']}, athletes {res['counts']['athletes']}.", "", "## Checks", ""]
    L += [f"- {k}: {json.dumps(v) if not isinstance(v, dict) else ('passed ' + str(v.get('passed', v.get('identical'))))}" for k, v in checks.items()]
    L += ["", "## Scores", "", "| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |", "|---|---:|---|---:|---:|---|"]
    for arm in ORDER:
        a = res["arms"][arm]
        L.append(f"| {LABEL[arm]} | **{a['primary']:.6f}** | {', '.join(f'{x:.6f}' for x in a['primary_per_seed'])} | {a['mae_unrounded']:.6f} | "
                 f"{a['secondary']:.6f} | {', '.join(f'{x:.6f}' for x in a['secondary_per_seed'])} |")
    L += ["", "## Contrasts (retrospective; Δ = first − second, negative favours the first)", "",
          "| Contrast | metric | Δ | 95% CI |", "|---|---|---:|---|"]
    for k, c in res["contrasts"].items():
        n, m = k.rsplit(" [", 1)
        m = m[:-1] + (" (median not RMSE-optimal)" if m.startswith("secondary") and n.endswith("median") else "")
        L.append(f"| {n} | {m} | {c['delta']:+.4f} | {ci(c['ci'])} |")
    L += ["", "Representation-level (CI excludes 0 in the same direction on both metrics):", ""]
    L += [f"- {n}: {v}" for n, v in res["representation_level"].items()]
    for key, title in (("primary_per_variable", "Per-target primary"), ("secondary_per_variable", "Per-target secondary"),
                       ("within_athlete_sd_ratio", "Within-athlete SD ratio (unrounded)")):
        L += ["", f"## {title}", "", "| Arm | " + " | ".join(F.TARGETS) + " |", "|---|" + "---:|" * 7]
        L += [f"| {LABEL[a]} | " + " | ".join(f"{x:.4f}" for x in res["arms"][a][key]) + " |" for a in ORDER]
    L += ["", "## Athlete-bias share of MSE (unrounded)", "", "| Arm | bias share |", "|---|---:|"]
    L += [f"| {LABEL[a]} | {100 * res['arms'][a]['bias_share_unrounded']:.2f}% |" for a in ORDER]
    L += ["", "## Swing vs stable (rounded)", ""]
    for rule, d in res["swing"].items():
        bins = list(d[ORDER[0]])
        L += [f"**{rule}**", "", "| Arm | " + " | ".join(f"{b} MAE | {b} share" for b in bins) + " |", "|---|" + "---:|---:|" * len(bins)]
        L += [f"| {LABEL[a]} | " + " | ".join(f"{d[a][b]['mae']:.4f} | {100 * d[a][b]['share_of_error']:.1f}%" for b in bins) + " |" for a in ORDER]
        L.append("")
    L += ["## Selection record", "", "| Arm | best epoch per seed | readout stop | blend weights (seed 0) |", "|---|---|---|---|"]
    for arm, fs in res["fits"].items():
        L.append(f"| {LABEL[arm]} | {', '.join(str(f['encoder_best_epoch']) for f in fs)} | {', '.join(str(f['readout_stop_epoch']) for f in fs)} | {fs[0]['blend_weights']} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def environment():
    import pandas as pd
    import torch
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-q4-local", action="store_true")
    ap.add_argument("--resume")
    ap.add_argument("--out")
    return ap.parse_args(argv)


def main(argv=None, block=Q4):
    args = parse(sys.argv[1:] if argv is None else argv)
    freeze, run = gate(args)                                   # Refused -> nothing read, nothing written
    res_dir, work = ROOT / RESULTS_REL / run, ROOT / WORK_REL / run
    res_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    raise_cutoff(block)
    checks = {"gate": {"passed": True, "freeze_sha256": sha256(ROOT / FREEZE_REL), "final_code_pin": final_pin()}}
    full = full_calendar(block)
    checks["data_equivalence"] = data_equivalence(full)
    fd = block_fold(full, block)
    checks["counts"] = counts(fd, block)
    log(f"data equivalence {checks['data_equivalence']['identical']}; counts {checks['counts']}")
    if not (checks["data_equivalence"]["identical"] and checks["counts"]["passed"]):
        (res_dir / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
        log("STOP: data checks failed; nothing scored")
        return 1
    denied = run_tasks([("repro", a, 0) for a in ARMS], work, block)
    checks["reproduction_2021Q3_seed0"] = reproduction(work)
    checks["guard_denied"] = denied
    (res_dir / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    log(f"reproduction check: {checks['reproduction_2021Q3_seed0']}")
    if not checks["reproduction_2021Q3_seed0"]["passed"] or denied:
        log("STOP: reproduction check failed or guard denials; nothing scored")
        return 1
    mp_ = res_dir / START_MARKER
    if not mp_.exists():
        mp_.write_text(json.dumps({"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "run": run,
                                   "freeze_sha256": sha256(ROOT / FREEZE_REL), "protocol_sha256": freeze["protocol_sha256"],
                                   "environment": environment()}, indent=1), encoding="utf-8")
    denied = max(denied, run_tasks([("q4", a, s) for a in ARMS for s in SEEDS], work, block))
    if denied:
        log("STOP: guard denials")
        return 1
    loaded = {a: load_fits(work, "q4", a, fd) for a in ARMS}
    res = analyse(fd, {a: v[0] for a, v in loaded.items()}, {a: v[1] for a, v in loaded.items()})
    res["checks"] = checks
    (res_dir / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (res_dir / "REPORT.md").write_text(report(res, checks, block), encoding="utf-8")
    (res_dir / FINISH_MARKER).write_text(json.dumps({"finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}), encoding="utf-8")
    log(f"done: results in {RESULTS_REL}/{run}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
