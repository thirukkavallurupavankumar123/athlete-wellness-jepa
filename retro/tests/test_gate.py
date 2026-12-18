"""Refusal paths of the Phase-2 entry point and the 2a -> 2b ordering. Temporary directories only."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from retro import run_historical_test as rh

GOOD = ["--run-historical-test", "--first-target", "2021-10-08", "--last-target", "2021-12-31"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "retro_prep").mkdir()
        (self.root / "retro").mkdir()
        self.proto = self.root / rh.PROTOCOL_REL
        self.proto.write_text("synthetic protocol\n", encoding="utf-8")
        self.code = self.root / "retro" / "x.py"
        self.code.write_text("x = 1\n", encoding="utf-8")
        self.freeze = self.root / rh.FREEZE_REL
        self.write_freeze()

    def tearDown(self):
        self.tmp.cleanup()

    def write_freeze(self, proto_hash=None):
        self.freeze.write_text(json.dumps({"sha256": {rh.PROTOCOL_REL: proto_hash or sha(self.proto)},
                                           "code_sha256": {"retro/x.py": sha(self.code)}}), encoding="utf-8")

    def gate(self, argv):
        return rh.gate(rh.parse(argv), self.root)

    def test_all_preconditions_pass(self):
        _, out = self.gate(GOOD)
        self.assertEqual(out.parent, (self.root / rh.RUNS_REL).resolve())
        self.assertFalse(out.exists())

    def test_no_freeze(self):
        self.freeze.unlink()
        with self.assertRaisesRegex(rh.Refused, "does not exist"):
            self.gate(GOOD)

    def test_wrong_protocol_hash(self):
        self.write_freeze(proto_hash="0" * 64)
        with self.assertRaisesRegex(rh.Refused, "protocol SHA-256"):
            self.gate(GOOD)

    def test_protocol_edited_after_freeze(self):
        self.proto.write_text("edited\n", encoding="utf-8")
        with self.assertRaisesRegex(rh.Refused, "protocol SHA-256"):
            self.gate(GOOD)

    def test_frozen_code_changed(self):
        self.code.write_text("x = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(rh.Refused, "frozen retro files changed"):
            self.gate(GOOD)

    def test_no_flag(self):
        with self.assertRaisesRegex(rh.Refused, "--run-historical-test"):
            self.gate(GOOD[1:])

    def test_wrong_dates(self):
        for first, last in (("2021-10-01", "2021-12-31"), ("2021-10-08", "2021-12-30"), ("2021-07-08", "2021-09-30"), (None, None)):
            argv = ["--run-historical-test"] + (["--first-target", first, "--last-target", last] if first else [])
            with self.assertRaisesRegex(rh.Refused, "exactly 2021-10-08..2021-12-31"):
                self.gate(argv)

    def test_output_outside_run_folder(self):
        for bad in (self.root / "elsewhere", self.root / "retro_prep", self.root / rh.RUNS_REL / "a" / "b", self.root / rh.RUNS_REL):
            with self.assertRaisesRegex(rh.Refused, "directly under"):
                self.gate(GOOD + ["--out", str(bad)])

    def test_existing_run_folder(self):
        existing = self.root / rh.RUNS_REL / "r1"
        existing.mkdir(parents=True)
        with self.assertRaisesRegex(rh.Refused, "existing run directory"):
            self.gate(GOOD + ["--out", str(existing)])

    def test_2b_marker_forbids_rescoring(self):
        earlier = self.root / rh.RUNS_REL / "historical_1"
        earlier.mkdir(parents=True)
        self.gate(GOOD)                                   # a run that stopped in 2a does not block
        (earlier / rh.LOCK_NAME).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(rh.Refused, "re-scoring is forbidden"):
            self.gate(GOOD)

    def test_main_returns_refusal_code_without_loading(self):
        # The real repository has no RETRO_FREEZE... until Step 4, and never a valid flag here: always refused.
        self.assertEqual(rh.main(["--first-target", "2021-10-08", "--last-target", "2021-12-31"]), 2)


class Ordering(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def stage_2a(self, passed):
        def run():
            self.calls.append("2a")
            return {"record": {"passed": passed, "rows": []}}
        return run

    def stage_2b(self, a):
        self.calls.append("2b")
        return {}

    def stage_2c(self, a, b):
        self.calls.append("2c")

    def test_2a_failure_blocks_2b(self):
        status = rh.execute(self.out, self.stage_2a(False), self.stage_2b, self.stage_2c)
        self.assertEqual(self.calls, ["2a"])
        self.assertEqual(status["status"], "ABORTED_2A_FAILED")
        self.assertFalse(json.loads((self.out / "STATUS.json").read_text())["stage_2b_run"])
        self.assertTrue((self.out / "2a_pipeline_check.json").is_file())
        self.assertFalse((self.out / rh.LOCK_NAME).exists())

    def test_2a_pass_runs_2b_then_2c(self):
        status = rh.execute(self.out, self.stage_2a(True), self.stage_2b, self.stage_2c)
        self.assertEqual(self.calls, ["2a", "2b", "2c"])
        self.assertEqual(status["status"], "COMPLETED")
        self.assertTrue((self.out / rh.LOCK_NAME).is_file())

    def test_pipeline_check_tolerance(self):
        info = {"windows": 1671, "athletes": 45, "keys_equal_v0_manifest": True, "first_target": "2021-10-08", "last_target": "2021-12-31"}
        scores = {}
        for m, v in rh.V0_LISTED.items():
            seeds = ("",) if m in ("rolling_mean_7d", "persistence") else ("0", "1", "2")
            for s in seeds:
                scores[(m, s)] = v
        ref = {k: (v, 1671, 45) for k, v in scores.items()}
        self.assertTrue(rh.pipeline_check(info, scores, ref)["passed"])
        bumped = dict(scores)
        bumped[("gru_both", "1")] += 2e-6
        self.assertFalse(rh.pipeline_check(info, bumped, ref)["passed"])
        self.assertFalse(rh.pipeline_check({**info, "windows": 1670}, scores, ref)["passed"])
        self.assertFalse(rh.pipeline_check(info, scores, {k: v for k, v in ref.items() if k != ("persistence", "")})["passed"])
        d16 = {s: rh.V0_LISTED["jepa_both"] for s in (0, 1, 2)}
        self.assertTrue(rh.pipeline_check(info, scores, ref, d16)["passed"])
        self.assertFalse(rh.pipeline_check(info, scores, ref, {**d16, 2: d16[2] + 2e-6})["passed"])
        self.assertFalse(rh.pipeline_check(info, scores, ref, {0: d16[0], 1: d16[1]})["passed"])


if __name__ == "__main__":
    unittest.main()
