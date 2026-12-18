"""Table 5, step 1c gate (paper DECISIONS 8): every pin the pinned runners check, without their run-once refusal.

The pinned runners (paper/pmdata/run_pmdata.py, paper/supp_baselines/stage1_v2.py and stage2_tab.py) refuse when
their REPORT.md exists. DECISIONS 8 re-runs their code paths unchanged for a reproduction, so this gate repeats
their hash checks (protocols, code, wheels, FINAL pin) and leaves out only that run-once check. It computes nothing.
"""
from paper.pmdata import run_pmdata as RP
from paper.supp_baselines import common as C

ROOT = C.ROOT


def gate():
    report = ROOT / C.RESULTS_REL / "REPORT.md"
    pm_report = ROOT / RP.RESULTS_REL / "REPORT.md"
    if not (report.exists() and pm_report.exists()):
        raise C.Refused("the committed runs to be reproduced are missing")
    # the supplementary gate with its run-once check removed: run it on the pins, catching only that refusal
    try:
        supp = C.gate()
    except C.Refused as e:
        if "run once" not in str(e):
            raise
        supp = _supp_gate_without_run_once()
    pins = (ROOT / C.PINS_REL).read_text(encoding="utf-8")
    import re
    m = re.search(r"\| `" + re.escape(RP.PROTOCOL_REL) + r"` \| `([0-9a-f]{40})` \| `([0-9a-f]{64})` \|", pins)
    if not m or C.sha256(ROOT / RP.PROTOCOL_REL) != m.group(2):
        raise C.Refused("PMData protocol SHA-256 differs from PINS.md")
    code = dict(re.findall(r"\| `(paper/pmdata/[^`]+)` \| `([0-9a-f]{64})` \|", pins))
    if set(code) != set(RP.CODE) or any(C.sha256(ROOT / f) != h for f, h in code.items()):
        raise C.Refused("pinned paper/pmdata code differs from PINS.md")
    return {"supp": supp, "pmdata_protocol_commit": m.group(1), "pmdata_protocol_sha256": m.group(2),
            "pmdata_code_files": len(code)}


def _supp_gate_without_run_once():
    """C.gate's checks in order, on a copy of its source with the final run-once test only (verified textually)."""
    import inspect
    src = inspect.getsource(C.gate)
    tail = '    if (root / RESULTS_REL / "REPORT.md").exists():\n        raise Refused("a finished supplementary run exists (run once)")\n'
    if src.count(tail) != 1:
        raise C.Refused("unexpected C.gate source; refusing")
    ns = dict(vars(C))
    exec(compile(src.replace(tail, ""), "<C.gate without run-once>", "exec"), ns)  # noqa: S102
    return ns["gate"]()
