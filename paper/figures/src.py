"""Committed-source access for the paper assets, with a traceability registry.

Every number in a figure, table or supplementary item is read here from a committed file (or from origin/v3-dev, or
from the step-1 outputs in paper/table5/), and each read is recorded against the asset being built, so that
paper/figures/INDEX.md can list asset -> source file and key -> script -> commit. Nothing is computed from raw data.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = {}
CUR = {"asset": None}
_CACHE = {}

RI = "v2/results/ri/results.json"
L = "v2/results/l/results.json"
XT = "v2/results/xteam/results.json"
Q4 = "v2/results/q4_local/run_20261207T043123Z/results.json"
V3 = "origin/v3-dev:v3/results/v3/results.json"
PM = "paper/results/pmdata/results.json"
SW = "paper/results/swing_cal/results.json"
SB = "paper/results/supp_baselines/results.json"
SBC = "paper/results/supp_baselines/checks.json"
T5S = "paper/table5/soccermon_points.json"
T5P = "paper/table5/pmdata_points.json"
MD = "paper/audit/missing_data.csv"            # DECISIONS row 9 (descriptive missing-data audit)
QUARTERS = ("2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3")
MONTHS = ("A-Jan", "A-Feb", "A-Mar")
ANSWERS = ("readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood")
ANSWER_NAMES = {"readiness": "Readiness", "fatigue": "Fatigue", "sleep_duration": "Sleep duration",
                "sleep_quality": "Sleep quality", "stress": "Stress", "soreness": "Soreness", "mood": "Mood"}


def text(rel):
    if rel not in _CACHE:
        if rel.startswith("origin/"):
            _CACHE[rel] = subprocess.run(["git", "show", rel], cwd=ROOT, capture_output=True, text=True,
                                         check=True).stdout
        else:
            _CACHE[rel] = (ROOT / rel).read_text(encoding="utf-8")
    return _CACHE[rel]


def _json(rel):
    k = ("json", rel)
    if k not in _CACHE:
        _CACHE[k] = json.loads(text(rel))
    return _CACHE[k]


def note(rel, key):
    if CUR["asset"]:
        REG.setdefault(CUR["asset"], {"sources": set(), "script": None})["sources"].add((rel, key))


def get(rel, *keys):
    """Value at rel -> keys (dict keys / list indices); the read is recorded for the current asset."""
    v = _json(rel)
    for k in keys:
        v = v[k]
    note(rel, ".".join(str(k) for k in keys))
    return v


def grab(rel, pattern, group=1, cast=None, label=None):
    """A value parsed from a committed text file by regex (recorded with the pattern's label)."""
    m = re.search(pattern, text(rel), re.M)
    if not m:
        raise RuntimeError(f"pattern not found in {rel}: {pattern}")
    v = m.group(group)
    note(rel, label or f"regex {pattern[:60]}")
    if cast is int:
        return int(v.replace(",", ""))
    return cast(v) if cast else v


def md(dataset, scope, rule, answer, field):
    """One cell of paper/audit/missing_data.csv (row = dataset, scope prefix, validity rule, answer); recorded."""
    import csv
    import io
    k = ("csv", MD)
    if k not in _CACHE:
        _CACHE[k] = list(csv.DictReader(io.StringIO(text(MD))))
    rows = [r for r in _CACHE[k] if r["dataset"] == dataset and r["scope"].startswith(scope)
            and r["validity_rule"] == rule and r["answer"] == answer]
    if len(rows) != 1:
        raise RuntimeError(f"missing_data.csv: {len(rows)} rows for {dataset}/{scope}/{rule}/{answer}")
    note(MD, f"{dataset}|{rows[0]['scope']}|{rule}|{answer}.{field}")
    v = rows[0][field]
    return int(v) if v.isdigit() else v

def start(asset, script):
    CUR["asset"] = asset
    REG.setdefault(asset, {"sources": set(), "script": script})["script"] = script


def head():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def commit_of(rel):
    """Last commit that changed a committed source (or the v3-dev tip for origin/v3-dev files)."""
    if rel.startswith("origin/"):
        br, path = rel.split(":", 1)
        out = subprocess.run(["git", "log", "-1", "--format=%h", br, "--", path], cwd=ROOT, capture_output=True, text=True)
    else:
        out = subprocess.run(["git", "log", "-1", "--format=%h", "--", rel], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or "(this commit)"


def save_registry(path):
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for a, v in REG.items():
        old[a] = {"script": v["script"], "sources": sorted([list(s) for s in v["sources"]])}
    path.write_text(json.dumps(old, indent=1, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------- formatting (single rounding at presentation)
def f(x, d=4, sign=False):
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(c, d=4):
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
