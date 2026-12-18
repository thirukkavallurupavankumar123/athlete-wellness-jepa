"""SUPPLEMENTARY baseline study: gate, data, folds, counts and scoring shared by both stages
(protocol paper/protocols/SUPP_BASELINES_PROTOCOL.md, amendment 1; pinned in PINS.md).

Imports only the frozen V2 / pinned PMData code, numpy, pandas and torch, so it runs in both environments.
"""
import hashlib
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "synth")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import devdata  # noqa: E402
from v2 import data as D  # noqa: E402
from v2.data.calendar import prepare  # noqa: E402
from v2.data.folds import TRAIN_START  # noqa: E402
from v2.data.windows import eligible_targets  # noqa: E402
from v2.stage_ri import frame as FR  # noqa: E402

from paper.pmdata import calendar as PC  # noqa: E402
from paper.pmdata import folds as PF  # noqa: E402
from paper.pmdata import score as PS  # noqa: E402
from paper.pmdata.run_pmdata import EXPECTED as PM_EXPECTED, MONTHS  # noqa: E402

PROTOCOL_REL = "paper/protocols/SUPP_BASELINES_PROTOCOL.md"
PINS_REL = "paper/protocols/PINS.md"
FINAL_REL = "v2/protocols/FINAL.md"
RI_REL = "v2/results/ri/results.json"
PM_RESULTS_REL = "paper/results/pmdata/results.json"
RESULTS_REL = "paper/results/supp_baselines"
CODE = ["paper/supp_baselines/__init__.py", "paper/supp_baselines/ablation.py", "paper/supp_baselines/common.py",
        "paper/supp_baselines/features.py", "paper/supp_baselines/tabular.py", "paper/supp_baselines/stage1_v2.py",
        "paper/supp_baselines/stage2_tab.py", "paper/supp_baselines/tests/__init__.py",
        "paper/supp_baselines/tests/conftest.py", "paper/supp_baselines/tests/test_v2_parts.py",
        "paper/supp_baselines/tests/test_tab_parts.py"]
PM_CODE_N = 9
WHEELS_DIR = Path("/home/user/venvs/wheels")
SUPP_ENV = Path("/home/user/venvs/supp")
WHEELS_N = 7
PM_ZIP_SHA = "1a97dda9c86c943a88d904c1767c75ca73b87eb0c27c3296fa36bfe07c464fe7"
PM_ZIP_SIZE = 24_864_681
PM_FILES = 237

SEEDS = (0, 1, 2)
FRACTIONS = (0.25, 0.5, 0.75)
QUARTERS = tuple(D.QUARTERS)
PM_FOLDS = tuple(MONTHS)
TARGETS = FR.TARGETS
FINAL_MEANS = {"primary": 0.4722, "secondary": 0.7204}

# protocol §8 check 8: train / inner fit / inner slice / eval
SM_EXPECTED = {"2020-Q4": [4672, 3362, 1114, 1950], "2021-Q1": [6759, 5824, 759, 2556],
               "2021-Q2": [9150, 7657, 1278, 2397], "2021-Q3": [11563, 10261, 1110, 2830]}
PM_EXPECTED_A = {k: v[:4] for k, v in PM_EXPECTED[("A", "R1")].items()}
# protocol §9: D (days); per fraction (train, inner fit, first kept date); 100% = SM_EXPECTED
FRAC_EXPECTED = {
    "2020-Q4": (267, {0.25: (1766, 456, "2020-07-19"), 0.5: (3213, 1903, None), 0.75: (4324, 3014, None)}),
    "2021-Q1": (359, {0.25: (2031, 1096, "2020-09-26"), 0.5: (4327, 3392, None), 0.75: (6148, 5213, None)}),
    "2021-Q2": (449, {0.25: (2697, 1204, "2020-12-02"), 0.5: (5622, 4129, None), 0.75: (8080, 6587, None)}),
    "2021-Q3": (540, {0.25: (3751, 2449, "2021-02-09"), 0.5: (6807, 5505, None), 0.75: (10067, 8765, None)}),
}


class Refused(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- gate (protocol §8 check 1)
def gate(root=ROOT):
    pins = (root / PINS_REL).read_text(encoding="utf-8")
    p = re.escape(PROTOCOL_REL)
    rows = [(0,) + m for m in re.findall(r"\| `" + p + r"` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \|", pins)]
    rows += [(int(n), c, h) for n, c, h in
             re.findall(r"\| `" + p + r"` amendment (\d+) \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \|", pins)]
    if not rows:
        raise Refused("protocol not pinned in PINS.md")
    amend, commit, pinned = max(rows)
    if amend != 2 or sha256(root / PROTOCOL_REL) != pinned:
        raise Refused(f"protocol SHA-256 differs from the latest PINS.md entry (amendment {amend})")
    code = dict(re.findall(r"\| `(paper/supp_baselines/[^`]+)` \| `([0-9a-f]{64})` \|", pins))
    if set(code) != set(CODE):
        raise Refused(f"PINS.md code table does not list exactly {CODE}")
    bad = [f for f in CODE if sha256(root / f) != code[f]]
    if bad:
        raise Refused(f"code SHA-256 differs from PINS.md: {bad}")
    wheels = dict(re.findall(r"\| `([A-Za-z0-9_.+-]+\.whl)` \| `([0-9a-f]{64})` \|", pins))
    if len(wheels) != WHEELS_N:
        raise Refused("PINS.md wheel table not found")
    badw = [w for w, h in wheels.items() if not (WHEELS_DIR / w).exists() or sha256(WHEELS_DIR / w) != h]
    if badw:
        raise Refused(f"wheel SHA-256 differs from PINS.md: {badw}")
    final = dict(re.findall(r"\| `(v2/[^`]+\.py)` \| `([0-9a-f]{64})` \|", (root / FINAL_REL).read_text(encoding="utf-8")))
    if len(final) != 11:
        raise Refused("FINAL.md code pin not parsed")
    badf = [f for f, h in final.items() if sha256(root / f) != h]
    if badf:
        raise Refused(f"FINAL §7 code pin differs: {badf}")
    pm = dict(re.findall(r"\| `(paper/pmdata/[^`]+)` \| `([0-9a-f]{64})` \|", pins))
    if len(pm) != PM_CODE_N or any(sha256(root / f) != h for f, h in pm.items()):
        raise Refused("pinned paper/pmdata code differs from PINS.md")
    if (root / RESULTS_REL / "REPORT.md").exists():
        raise Refused("a finished supplementary run exists (run once)")
    return {"protocol_commit": commit, "protocol_sha256": pinned, "amendment": amend, "code_sha256": code,
            "wheel_sha256": wheels, "final_pin_files": len(final), "pmdata_pin_files": len(pm)}


# ---------------------------------------------------------------- PMData copy (protocol §8 check 3)
def check_pm_zip(zip_path, data_dir):
    """The zip's SHA-256 and size equal the audit's, and every unpacked file equals its zip member (byte for byte)."""
    zp, dd = Path(zip_path), Path(data_dir).resolve()
    if ROOT in dd.parents or dd == ROOT:
        raise Refused("PMData must be unpacked outside the repository")
    if zp.stat().st_size != PM_ZIP_SIZE or sha256(zp) != PM_ZIP_SHA:
        raise Refused("PMData zip SHA-256 / size differ from the audit")
    n, names = 0, set()
    with zipfile.ZipFile(zp) as zf:
        for i in zf.infolist():
            name = i.filename.replace("\\", "/")
            if not name or name.endswith("/"):
                continue
            f = (dd / name).resolve()
            if dd not in f.parents or not f.is_file():
                raise Refused("an unpacked PMData file is missing")
            with zf.open(i) as src:
                if src.read() != f.read_bytes():
                    raise Refused("an unpacked PMData file differs from its zip member")
            n += 1
            names.add(str(f))
    extra = [p for p in dd.rglob("*") if p.is_file() and str(p.resolve()) not in names]
    if n != PM_FILES or extra:
        raise Refused(f"unpacked PMData folder holds {n} members and {len(extra)} extra files")
    return {"zip_sha256": PM_ZIP_SHA, "zip_bytes": PM_ZIP_SIZE, "members_equal": n}


# ---------------------------------------------------------------- data
STATE = {}


def sm_day():
    if "sm_day" not in STATE:
        STATE["sm_day"] = D.load()
    return STATE["sm_day"]


def sm_fold(q):
    """As stage T: D.load_fold(day, D.fold(q), history=28)."""
    k = ("sm", q)
    if k not in STATE:
        STATE[k] = D.load_fold(sm_day(), D.fold(q), history=28)
    return STATE[k]


def frac_cut(q, f):
    fo = D.fold(q)
    days = int((fo.train_end - TRAIN_START) / np.timedelta64(1, "D")) + 1
    return fo, days, fo.train_end - np.timedelta64(math.ceil(f * days) - 1, "D")


def sm_frac_fold(q, f):
    """Protocol §9: training targets in the most recent ceil(f*D) days; scaler and fallbacks on the kept rows only."""
    k = ("frac", q, f)
    if k not in STATE:
        fo, _, cut = frac_cut(q, f)
        fold = PF.PMFold(q, "A", fo.train_end, fo.eval_start, fo.eval_end, inner_days=42, train_start=cut)
        STATE[k] = PF.load_fold(sm_day(), fold, history=28)
    return STATE[k]


def pm_day(data_dir):
    if "pm_day" not in STATE:
        cal, _ = PC.build(data_dir, "R1")
        STATE["pm_day"] = prepare(cal)
    return STATE["pm_day"]


def pm_fold_def(name):
    s, e = MONTHS[name]
    return PF.PMFold(name, "A", np.datetime64(s) - np.timedelta64(8, "D"), np.datetime64(s), np.datetime64(e))


def pm_fold(data_dir, name, history):
    """history=14: exactly as the pinned PMData run (V2 = M0 fits); history=28: the features of arms 1-3."""
    k = ("pm", name, history)
    if k not in STATE:
        STATE[k] = PF.load_fold(pm_day(data_dir), pm_fold_def(name), history=history)
    return STATE[k]


def train_rows(day, fd):
    """Training-side calendar rows of the fold (the rows its scaler and fallbacks were fitted on)."""
    if isinstance(fd.fold, PF.PMFold):
        return fd.fold.train_rows(day)
    d = day["date"].to_numpy().astype("datetime64[D]")
    return (d >= TRAIN_START) & (d <= fd.fold.train_end)


def same_windows(a, b):
    return (np.array_equal(a.row, b.row) and np.array_equal(a.y_raw, b.y_raw)
            and np.array_equal(a.athlete_id.astype(str), b.athlete_id.astype(str)))


def same_scaler(a, b):
    return (np.array_equal(a.mean, b.mean) and np.array_equal(a.scale, b.scale)
            and a.athlete_means.equals(b.athlete_means))


# ---------------------------------------------------------------- counts (protocol §8 check 8, §9)
def fold_counts(fd):
    return [len(fd.train), int(fd.inner_fit.sum()), int(fd.inner_slice.sum()), len(fd.eval)]


def sm_counts():
    out, ok = {}, True
    for q in QUARTERS:
        fd = sm_fold(q)
        got = fold_counts(fd)
        out[q] = {"got": got, "expected": SM_EXPECTED[q], "match": got == SM_EXPECTED[q]}
        ok &= out[q]["match"]
        days_exp, fr = FRAC_EXPECTED[q]
        _, days, _ = frac_cut(q, 1.0)
        out[f"{q} D"] = {"got": days, "expected": days_exp, "match": days == days_exp}
        ok &= days == days_exp
        for f, (n_tr, n_if, first) in fr.items():
            ff = sm_frac_fold(q, f)
            _, _, cut = frac_cut(q, f)
            g = fold_counts(ff)
            exp = [n_tr, n_if, SM_EXPECTED[q][2], SM_EXPECTED[q][3]]
            m = g == exp and (first is None or str(cut) == first) and same_windows(ff.eval, fd.eval) \
                and int(ff.inner_slice.sum()) == int(fd.inner_slice.sum()) \
                and bool((ff.train.target_date.astype("datetime64[D]") >= cut).all())
            out[f"{q} {f:.0%}"] = {"got": g + [str(cut)], "expected": exp + [first], "match": bool(m)}
            ok &= bool(m)
    return bool(ok), out


def pm_counts(data_dir):
    out, ok = {}, True
    for n in PM_FOLDS:
        a, b = pm_fold(data_dir, n, 14), pm_fold(data_dir, n, 28)
        got = fold_counts(a)
        m = got == PM_EXPECTED_A[n] and fold_counts(b) == got and same_windows(a.eval, b.eval) \
            and same_windows(a.train, b.train) and same_scaler(a.scaler, b.scaler)
        out[n] = {"got": got, "expected": PM_EXPECTED_A[n], "history_14_28_identical": bool(m), "match": bool(m)}
        ok &= bool(m)
    n_el = len(eligible_targets(pm_day(data_dir)))
    out["total-R1"] = {"got": n_el, "expected": 1546, "match": n_el == 1546}
    return bool(ok and n_el == 1546), out


# ---------------------------------------------------------------- scoring
def grids(fd, dataset):
    return FR.answer_grids(fd.train.y_raw) if dataset == "sm" else PS.integer_grids(fd.train.y_raw)


def answer_scores(y, p, ids, sd, g):
    """Per answer: equal-athlete mean of per-athlete mean |round(p) - y| / SD (selection criterion of arms 1-3) -> [7]."""
    r = FR.round_to_answers(np.asarray(p, float), g)
    e = np.abs(r - np.asarray(y, float)) / np.asarray(sd, float)[None, :]
    ids = np.asarray(ids).astype(str)
    return np.mean([e[ids == a].mean(0) for a in np.unique(ids)], 0)


def raw_from_std(p_std, scaler):
    return np.asarray(p_std, float) * np.asarray(scaler.wellness_scale, float) + np.asarray(scaler.wellness_mean, float)


def max_date_guard():
    d = str(sm_day()["date"].max().date())
    if not (d < "2021-10-01" and devdata.CUTOFF == np.datetime64("2021-10-01")):
        raise Refused("date guard")
    return d
