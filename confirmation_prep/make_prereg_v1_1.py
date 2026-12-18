"""Build PREREGISTRATION_v1.1.md from the untouched PREREGISTRATION_v1.md (amendment v1.1: A1, A2, A4).

Every replacement is asserted to match exactly once, so the result differs from v1 only where stated.
Usage: python -I -B make_prereg_v1_1.py <synth_root>
"""
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve() / "confirmation_prep"
src = root / "PREREGISTRATION_v1.md"
v1_hash = hashlib.sha256(src.read_bytes()).hexdigest()
t = src.read_text(encoding="utf-8")

OLD_10 = t[t.index("## 10. Decision table (D3)"):t.index("## 11. Hierarchy (D4)")]
NEW_10 = """## 10. Decision table (D3, as amended in v1.1)

For every comparison in the hierarchy (A, B, C, D), with Δ = MAE(64D model) − MAE(comparator) and h = 0.009. The athlete interval [L, U] comes from the paired whole-athlete bootstrap; its half-width is hw. The crossed interval [L_x, U_x] comes from the athlete × week bootstrap.

| Label | Rule |
|---|---|
| **Confirmed** | U < 0 and U_x < 0 |
| **Confirmed, not robust to calendar dependence** | U < 0 and the crossed interval includes 0 |
| **Not confirmed** | Athlete interval includes 0 and hw ≤ h |
| **Inconclusive (under-precise)** | Athlete interval includes 0 and hw > h |
| **Reversed** | L > 0 |

The flag **"precision target not met"** is appended to ANY label when hw > h. The precision target governs only how non-exclusion is interpreted; it never removes an exclusion of zero.

Both intervals are always reported. The athlete interval alone determines the primary label; the crossed interval only adds the robustness qualifier.

**10.1 Definitions and implementation notes (approved).**

1. "Includes 0" means L ≤ 0 ≤ U (exact zeros included).
2. U < 0 with a crossed interval lying entirely above zero (L_x > 0) is logically possible but has not been observed. It receives **Confirmed, not robust to calendar dependence**, because the athlete interval alone sets the primary label and the crossed interval only adds the qualifier. With this, the table is exhaustive: every combination of bounds and hw maps to exactly one label (`confirmation/tests/test_decide.py`, ExhaustiveSweep).
3. The "Unclassified (D3 gap)" label of v1 is removed. v1 clarification 2 is superseded.
4. The same table labels B, C and D (v1 clarification 4, approved).
5. The operational choices flagged in v1 section 17 (#2 target deadline only in 12.1, #14 exclusion precedence, #16 month numbering) are approved as written.

"""
assert t.count(OLD_10) == 1
t = t.replace(OLD_10, NEW_10)

reps = [
    ("Status: **frozen v1, pending approval for registration upload.** Its SHA-256, and those of the frozen manifest, the environment lock and the calibrated precision file, are recorded in `confirmation_prep/FREEZE_v1.json`.",
     "Status: **frozen v1.1 (amendment 1 to v1), pending registration upload.** Its SHA-256, and those of the frozen manifest, the environment lock, the calibrated precision file and the harness, are recorded in `confirmation_prep/FREEZE_v1.1.json`. v1 (`PREREGISTRATION_v1.md`, `FREEZE_v1.json`) is preserved unchanged."),
    ("A comparison is interpreted confirmatorily only if every comparison above it passed the gate (10.1.3). Otherwise it is reported descriptively, with both intervals.",
     "Gate: either Confirmed variant (section 10, with or without the precision flag) opens the gate; every other label closes it. A comparison is interpreted confirmatorily only if every comparison above it opened the gate. Otherwise it is reported descriptively, with both intervals."),
    ("| D1 (follows from event-date semantics); flagged for confirmation |", "| D1 (follows from event-date semantics); approved at v1.1 |"),
    ("| Decision table replaced by D3 with h = 0.009; clarifications 10.1 added | D3 |",
     "| Decision table replaced by D3 with h = 0.009; clarifications 10.1 added (superseded in part by amendment 1) | D3 |"),
    ("(X1 overlaps X2 in the frozen builder, `calendar_pipeline.py:211-212`); flagged for confirmation |",
     "(X1 overlaps X2 in the frozen builder, `calendar_pipeline.py:211-212`); approved at v1.1 |"),
    ("| D6 operationalization; flagged for confirmation |", "| D6 operationalization; approved at v1.1 |"),
    ("*(empty at freeze)*", f"""| # | Date | Change | Reason |
|---|---|---|---|
| 1 (v1 → v1.1) | 2026-10-10 | Section 10: D3 replaced by an exhaustive table. "Confirmed" no longer requires hw ≤ h. "Confirmed, not robust" requires only U < 0 with the crossed interval including 0. "Precision target not met" is now a flag appended to any label when hw > h. The "Unclassified (D3 gap)" label is removed and v1 clarification 2 superseded. Section 11: either Confirmed variant opens the gate, and B, C and D use the same table. v1 clarifications 3–5 approved. | D3 was not exhaustive; the gap surfaced when the development dry run produced an unlabelled case for comparison D. The fix follows the standard role of a precision target (it governs interpretation of non-exclusion only). Chosen on logic, before any fresh data exists. |

Consequence for the development dry run (pipeline check only, not evidence): comparison D changes from "Unclassified (D3 gap)" to "Confirmed; precision target not met" in the primary population, and to "Confirmed, not robust to calendar dependence; precision target not met" in the ≥ 1 population. D remains descriptive (gate closed at B). Comparison B gains the flag ("Inconclusive (under-precise); precision target not met"). No metric or interval changes (`DEV_DRY_RUN_v1.1.md`).

Amended from `PREREGISTRATION_v1.md`, sha256 `{v1_hash}`."""),
]
for old, new in reps:
    assert t.count(old) == 1, old[:80]
    t = t.replace(old, new)
assert "Unclassified (D3 gap: athlete upper bound" not in t.split("## 18. Amendments log")[0]
out = root / "PREREGISTRATION_v1.1.md"
out.write_text(t, encoding="utf-8", newline="\n")
print(out, hashlib.sha256(out.read_bytes()).hexdigest())
