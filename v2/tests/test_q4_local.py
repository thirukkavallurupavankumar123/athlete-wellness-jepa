"""Q4_LOCAL runner (protocol v2/protocols/Q4_LOCAL.md), tested in the cloud on development data only: every gate refusal,
the cutoff staying at 2021-10-01 unless the gate passes, the full-calendar loader and data-equivalence check on the
development calendar, the fold and count checks, the reproduction check, and the scoring / report path on a stand-in
block (2021-Q3 with cached stage-T fits). No row dated >= 2021-10-01 is created or read."""
import argparse
import json
import shutil

import numpy as np
import pytest

import devdata
from v2 import data as D
from v2.q4_local import run_q4 as Q
from v2.stage_t import run_t
from v2.xteam import folds as X

DEV_CAL = "data_dev/pipeline_h7/athlete_days.csv"


def args(**kw):
    return argparse.Namespace(**({"run_q4_local": True, "resume": None, "out": None} | kw))


def stand_in(calendar_rel=DEV_CAL, eval_end="2021-09-30", **kw):
    f = D.fold("2021-Q3")
    base = dict(name="2021-Q3", train_end=str(f.train_end), eval_start=str(f.eval_start), eval_end=eval_end, cutoff="2021-10-01",
                expected_windows=2830, expected_athletes=47, calendar_rel=calendar_rel,
                calendar_sha256=Q.sha256(Q.ROOT / calendar_rel))
    return Q.Block(**(base | kw))


@pytest.fixture()
def tree(tmp_path):
    """A copy of the files the gate reads, with a valid freeze and a stand-in calendar."""
    final_text = (Q.ROOT / Q.FINAL_REL).read_text(encoding="utf-8")
    import re
    pinned = re.findall(r"\| `(v2/[^`]+\.py)` \|", final_text)
    for rel in [Q.PROTOCOL_REL, Q.FINAL_REL, *pinned, *Q.FROZEN_CODE, DEV_CAL]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Q.ROOT / rel, tmp_path / rel)
    freeze = {"protocol_sha256": Q.sha256(tmp_path / Q.PROTOCOL_REL), "code_sha256": {f: Q.sha256(tmp_path / f) for f in Q.FROZEN_CODE}}
    (tmp_path / Q.FREEZE_REL).write_text(json.dumps(freeze), encoding="utf-8")
    return tmp_path


def test_gate_passes_on_a_complete_tree(tree):
    freeze, run = Q.gate(args(out="run_x"), tree, stand_in())
    assert run == "run_x" and freeze["protocol_sha256"]


@pytest.mark.parametrize("break_it,msg", [
    (lambda t: None, "flag"),
    (lambda t: (t / Q.FREEZE_REL).unlink(), "does not exist"),
    (lambda t: (t / Q.PROTOCOL_REL).write_text("changed", encoding="utf-8"), "protocol"),
    (lambda t: (t / "v2/q4_local/run_q4.py").write_text("changed", encoding="utf-8"), "code SHA-256"),
    (lambda t: (t / "v2/models/recipe.py").write_text("changed", encoding="utf-8"), "FINAL.md code pin"),
    (lambda t: ((t / Q.RESULTS_REL / "run_old").mkdir(parents=True), (t / Q.RESULTS_REL / "run_old" / Q.START_MARKER).write_text("{}")), "run-once"),
    (lambda t: (t / DEV_CAL).unlink(), "not found"),
    (lambda t: (t / DEV_CAL).write_text("x", encoding="utf-8"), "SHA-256 differs"),
])
def test_gate_refusals(tree, break_it, msg):
    a = args(run_q4_local=(msg != "flag"))
    break_it(tree)
    with pytest.raises(Q.Refused, match=msg):
        Q.gate(a, tree, stand_in())


def test_resume_rules(tree):
    with pytest.raises(Q.Refused, match="no started run"):
        Q.gate(args(resume="run_a"), tree, stand_in())
    d = tree / Q.RESULTS_REL / "run_a"
    d.mkdir(parents=True)
    (d / Q.START_MARKER).write_text(json.dumps({"freeze_sha256": Q.sha256(tree / Q.FREEZE_REL)}))
    assert Q.gate(args(resume="run_a"), tree, stand_in())[1] == "run_a"
    (d / Q.START_MARKER).write_text(json.dumps({"freeze_sha256": "0" * 64}))
    with pytest.raises(Q.Refused, match="freeze changed"):
        Q.gate(args(resume="run_a"), tree, stand_in())
    (d / Q.FINISH_MARKER).write_text("{}")
    with pytest.raises(Q.Refused, match="already finished"):
        Q.gate(args(resume="run_a"), tree, stand_in())


def test_cloud_refuses_and_cutoff_unchanged(tree, monkeypatch):
    """main() refuses without the full calendar and leaves the cutoff at 2021-10-01. The gate is run against a temporary
    copy of the tree (no Q4 calendar), never against the real repository: with the real calendar present, calling the real
    runner here would execute the one-time run (DECISIONS 24)."""
    assert not (tree / Q.Q4.calendar_rel).exists()           # the temporary tree has no full calendar
    real_gate = Q.gate
    seen = []

    def gate_on_tree(a, root=None, block=Q.Q4):
        seen.append(block)
        return real_gate(a, tree, block)                    # never Q.ROOT

    monkeypatch.setattr(Q, "gate", gate_on_tree)
    monkeypatch.setattr(Q, "ROOT", tree)                     # anything main() might write would land in tmp
    before = devdata.CUTOFF
    with pytest.raises(Q.Refused, match="not found"):
        Q.main(["--run-q4-local"])
    assert seen == [Q.Q4]
    assert devdata.CUTOFF == before == np.datetime64("2021-10-01")
    assert not (tree / Q.RESULTS_REL).exists()               # refused before anything was written


def test_raise_cutoff_is_in_process_and_reversible():
    prev = Q.raise_cutoff(stand_in())
    try:
        assert devdata.CUTOFF == np.datetime64("2021-10-01") == prev
    finally:
        devdata.CUTOFF = prev


def test_loader_equivalence_fold_and_counts():
    b = stand_in()
    full = Q.full_calendar(b)
    eq = Q.data_equivalence(full)
    assert eq["identical"] and eq["rows_full_total"] == eq["rows_dev"]
    fd = Q.block_fold(full, b)
    assert X.same_fold(fd, D.load_fold(D.load(), D.fold("2021-Q3")))
    c = Q.counts(fd, b)
    assert c["passed"], c
    assert not Q.counts(fd, stand_in(expected_windows=1671))["passed"]
    early = Q.full_calendar(stand_in(eval_end="2021-06-30"))
    assert str(early["date"].max().date()) <= "2021-06-30"


def _copy_stage_t(work, kind, arm, h, seeds, q="2021-Q3"):
    for s in seeds:
        jp, npz = run_t.fit_paths(run_t.WORK, q, h, s)
        dj, dn = Q.fit_paths(work, kind, arm, s)
        dj.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(jp, dj); shutil.copyfile(npz, dn)


needs_t = pytest.mark.skipif(not run_t.fit_paths(run_t.WORK, "2021-Q3", 7, 2)[1].exists(), reason="stage-T fits not present")


@needs_t
def test_reproduction_check_on_cached_fits(tmp_path):
    _copy_stage_t(tmp_path, "repro", "V2INC", 14, (0,))
    _copy_stage_t(tmp_path, "repro", "V1F", 7, (0,))
    r = Q.reproduction(tmp_path)
    assert r["passed"] and r["V2INC"]["abs_diff_max"] == 0.0 and r["V1F"]["abs_diff_max"] == 0.0


@needs_t
def test_scoring_and_report_on_stand_in_block(tmp_path):
    """2021-Q3 with the cached T-14 / T-7 fits reproduces the stage-RI scores of V2-INC, V1 final, median and mean."""
    _copy_stage_t(tmp_path, "q4", "V2INC", 14, Q.SEEDS)
    _copy_stage_t(tmp_path, "q4", "V1F", 7, Q.SEEDS)
    fd = D.load_fold(D.load(), D.fold("2021-Q3"))
    loaded = {a: Q.load_fits(tmp_path, "q4", a, fd) for a in Q.ARMS}
    res = Q.analyse(fd, {a: v[0] for a, v in loaded.items()}, {a: v[1] for a, v in loaded.items()})
    ri = json.loads((Q.ROOT / Q.RI_RESULTS_REL).read_text())["quarters"]["2021-Q3"]["arms"]
    for arm, ref in (("V2INC", "D0"), ("V1F", "v1_final"), ("median", "median"), ("r7", "r7")):
        assert res["arms"][arm]["primary_per_seed"] == ri[ref]["primary_per_seed"]
        assert res["arms"][arm]["secondary_per_seed"] == ri[ref]["secondary_per_seed"]
    assert set(res["contrasts"]) == {f"{n} [{m}]" for n, _, _ in Q.CONTRASTS for m in ("primary", "secondary")}
    assert all(c["label"] == "retrospective" for c in res["contrasts"].values())
    text = json.dumps(res) + Q.report(res, {"gate": {"passed": True}}, stand_in())
    assert "RETROSPECTIVE" in text and "TeamA-" not in text and "TeamB-" not in text
