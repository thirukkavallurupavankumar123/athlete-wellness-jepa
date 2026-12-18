"""Plotted-value audit: every value drawn in a figure equals a value in its committed source.

Independent of make_figures.py and src.py: it reads paper/figures/out/PLOTTED_VALUES.json (the values handed to the
plotting calls) and paper/figures/registry.json (the source files and key paths each figure read). It re-reads every source
from git, either the HEAD blob or the named origin/<branch> blob, and checks that the working-tree file is byte-identical
to HEAD. A plotted value passes when it equals (|difference| <= 1e-12) a numeric leaf of its figure's registered
sub-trees, or one of the two derivations the figures use:
  - the mean of a committed per-seed list (Supplementary Figure S2: seed mean per quarter and fraction);
  - for one seed, the mean over the four quarters of the committed per-quarter per-seed scores (Figure 2, SoccerMon
    supplementary arms).
Figure 1 draws counts as text: the counts as drawn (transcribed from the figure) are checked against
paper/audit/missing_data.csv and MISSING_DATA.md; make_figures also reads them from the CSV and cross-checks the
evaluation windows against the committed results.
Writes paper/figures/out/PLOTTED_AUDIT.json; exit status 1 on any failure.
Run: /home/user/venvs/fig/bin/python -B paper/figures/verify_plotted.py
"""
import csv
import bisect
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-12
FIG = {"Figure 2", "Figure 3", "Figure 4", "Figure 5", "Supplementary Figure S1", "Supplementary Figure S2"}


def blob(rel):
    spec = rel if rel.startswith("origin/") else f"HEAD:{rel}"
    out = subprocess.run(["git", "show", spec], cwd=ROOT, capture_output=True, check=True).stdout
    if not rel.startswith("origin/") and (ROOT / rel).read_bytes() != out:
        raise SystemExit(f"FAIL: {rel} differs from its committed version")
    return out.decode("utf-8")


def walk(node, key):
    """Follow a dotted key path; dict keys may themselves contain dots (longest match first)."""
    parts = key.split(".") if key else []
    i = 0
    while i < len(parts):
        for j in range(len(parts), i, -1):
            k = ".".join(parts[i:j])
            if isinstance(node, dict) and k in node:
                node, i = node[k], j
                break
            if isinstance(node, list) and k.isdigit() and int(k) < len(node):
                node, i = node[int(k)], j
                break
        else:
            raise KeyError(f"{key!r}: no step at {parts[i]!r}")
    return node


def leaves(node, out):
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        out.append(float(node))
    elif isinstance(node, dict):
        for v in node.values():
            leaves(v, out)
    elif isinstance(node, list):
        for v in node:
            leaves(v, out)
        if node and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in node):
            out.append(sum(node) / len(node))                      # derivation 1: mean of a per-seed list


def quarter_seed_means(node, out):
    """Derivation 2: for {"quarters": {q: {metric: [per-seed]}}}, per seed, the mean over quarters."""
    if isinstance(node, dict):
        q = node.get("quarters")
        if isinstance(q, dict) and len(q) == 4 and all(isinstance(x, dict) for x in q.values()):
            qs = list(q.values())
            for m in qs[0]:
                if all(isinstance(x.get(m), list) for x in qs):
                    for s in range(len(qs[0][m])):
                        out.append(sum(x[m][s] for x in qs) / 4)
        for v in node.values():
            quarter_seed_means(v, out)


def main():
    reg = json.loads((ROOT / "paper/figures/registry.json").read_text(encoding="utf-8"))
    pv = json.loads((ROOT / "paper/figures/out/PLOTTED_VALUES.json").read_text(encoding="utf-8"))
    cache, report, fails = {}, {}, 0
    for fig in sorted(FIG):
        cands = []
        for rel, key in reg[fig]["sources"]:
            if not rel.endswith(".json"):
                continue
            if rel not in cache:
                cache[rel] = json.loads(blob(rel))
            try:
                sub = walk(cache[rel], key)
            except KeyError:
                continue                                           # regex/label reads of text files
            leaves(sub, cands)
            quarter_seed_means(sub, cands)
        cands.sort()
        bad = []
        for lab, v in pv[fig]:
            i = bisect.bisect_left(cands, v - TOL)
            if not (i < len(cands) and abs(cands[i] - v) <= TOL):
                bad.append([lab, v])
        report[fig] = {"values": len(pv[fig]), "matched": len(pv[fig]) - len(bad), "unmatched": bad}
        fails += len(bad)
        print(f"{fig}: {len(pv[fig]) - len(bad)}/{len(pv[fig])} plotted values match their committed source")
    # Figure 1: drawn counts vs the audit CSV and the MD summary lines
    md = blob("paper/audit/MISSING_DATA.md")
    rows = list(csv.DictReader(io.StringIO(blob("paper/audit/missing_data.csv"))))
    f1 = []
    for ds, scope, rule, hdr in (("SoccerMon", "development calendar", "SoccerMon adapter",
                                  "## SoccerMon, development calendar"),
                                 ("PMData", "study calendar", "R1", "## PMData, study calendar 2019-11-01..2020-03-31, validity rule R1")):
        r = [x for x in rows if x["dataset"] == ds and x["scope"].startswith(scope) and x["validity_rule"] == rule
             and x["answer"] == "readiness"]
        sec = md[md.index(hdr):]
        line = sec.splitlines()[2]
        for field, words in (("calendar_rows", "calendar rows"), ("report_days", "report days"),
                             ("complete_days", "complete days"), ("eligible_targets", "eligible targets"),
                             ("evaluation_windows", "evaluation windows")):
            csv_v = int(r[0][field])
            m = re.search(rf"{words} ([0-9,]+)", line)
            md_v = int(m.group(1).replace(",", "")) if m else None
            ok = len(r) == 1 and csv_v == md_v
            f1.append([ds, field, csv_v, md_v, "PASS" if ok else "FAIL"])
            fails += not ok
    drawn = {("SoccerMon", "calendar_rows"): 23076, ("SoccerMon", "report_days"): 15072,
             ("SoccerMon", "complete_days"): 14998, ("SoccerMon", "eligible_targets"): 14605,
             ("SoccerMon", "evaluation_windows"): 9733, ("PMData", "calendar_rows"): 2299,
             ("PMData", "report_days"): 1724, ("PMData", "complete_days"): 1651,
             ("PMData", "eligible_targets"): 1546, ("PMData", "evaluation_windows"): 995}
    for row in f1:
        if drawn[(row[0], row[1])] != row[2]:
            row[4] = "FAIL (drawn text differs)"
            fails += 1
    report["Figure 1"] = {"counts": f1}
    print(f"Figure 1: {sum(r[4] == 'PASS' for r in f1)}/{len(f1)} drawn counts match missing_data.csv and MISSING_DATA.md")
    (ROOT / "paper/figures/out/PLOTTED_AUDIT.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("PASS" if not fails else f"FAIL: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
