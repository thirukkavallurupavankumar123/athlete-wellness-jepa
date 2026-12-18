"""Confirmation-mode refusal paths (synthetic files only; no model is loaded, nothing is inferred)."""
import json
import tempfile
import unittest
from pathlib import Path

from confirmation import inference as inf


class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.annex = self.d / "annex_R2.json"
        self.annex.write_text(json.dumps({"population": "synthetic", "adapter": "soccermon_native"}))

    def tearDown(self):
        self.tmp.cleanup()

    def freeze(self, listed):
        rec = {"freeze_version": "test", "sha256": {}, "source_annexes": ({"R2": inf.sha256(self.annex)} if listed else {})}
        (self.d / "FREEZE_test.json").write_text(json.dumps(rec))

    def test_no_annex_refused(self):
        with self.assertRaises(inf.Refused):
            inf.annex_gate(None, True, self.d)

    def test_missing_annex_file_refused(self):
        with self.assertRaises(inf.Refused):
            inf.annex_gate(self.d / "nope.json", True, self.d)

    def test_annex_not_in_any_freeze_refused(self):
        self.freeze(listed=False)
        with self.assertRaises(inf.Refused):
            inf.annex_gate(self.annex, True, self.d)

    def test_annex_edited_after_freeze_refused(self):
        self.freeze(listed=True)
        self.annex.write_text(json.dumps({"population": "edited"}))
        with self.assertRaises(inf.Refused):
            inf.annex_gate(self.annex, True, self.d)

    def test_listed_annex_without_unseal_refused(self):
        self.freeze(listed=True)
        with self.assertRaises(inf.Refused):
            inf.annex_gate(self.annex, False, self.d)

    def test_gate_conditions_both_required(self):
        self.freeze(listed=True)
        rec = inf.annex_gate(self.annex, True, self.d)          # pure check; runs nothing
        self.assertEqual(rec["annex_sha256"], inf.sha256(self.annex))

    def test_no_real_annex_or_freeze_listing_exists(self):
        for f in (inf.ROOT / "confirmation_prep").glob("FREEZE_*.json"):
            self.assertFalse(json.loads(f.read_text()).get("source_annexes"), f.name)


class RunRefusals(unittest.TestCase):
    def test_confirmation_refused_before_anything_is_created(self):
        out = inf.OUTPUT_ROOT / "should_not_exist_test"
        with self.assertRaises(inf.Refused):
            inf.run("confirmation", out)
        self.assertFalse(out.exists())
        with self.assertRaises(inf.Refused):
            inf.run("confirmation", out, annex=None, unseal=True)
        self.assertFalse(out.exists())

    def test_output_outside_run_root_refused(self):
        with self.assertRaises(inf.Refused):
            inf.run("dev-reproduction", inf.ROOT / "analysis" / "x")

    def test_unknown_mode_refused(self):
        with self.assertRaises(inf.Refused):
            inf.run("final-test", inf.OUTPUT_ROOT / "should_not_exist_test2")

    def test_cli_exit_code_on_refusal(self):
        self.assertEqual(inf.main(["confirmation", "--out", str(inf.OUTPUT_ROOT / "should_not_exist_test3"), "--unseal"]), 2)
        self.assertFalse((inf.OUTPUT_ROOT / "should_not_exist_test3").exists())


if __name__ == "__main__":
    unittest.main()
