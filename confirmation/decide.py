"""D3 decision labels and D4 fixed-sequence gatekeeping (PREREGISTRATION_v1.1 sections 10-11).

Amendment v1.1 table (athlete = paired whole-athlete interval [L, U] with half-width hw; crossed = [Lx, Ux]):
  Confirmed                                       U < 0 and Ux < 0
  Confirmed, not robust to calendar dependence    U < 0 and the crossed interval does not have Ux < 0
                                                  (Lx <= 0 <= Ux, or the logically possible Lx > 0: the
                                                  athlete interval alone sets the primary label, the
                                                  crossed interval only adds the qualifier)
  Not confirmed                                   L <= 0 <= U and hw <= h
  Inconclusive (under-precise)                    L <= 0 <= U and hw > h
  Reversed                                        L > 0
  + flag "precision target not met" appended to ANY label when hw > h.
Gate: either Confirmed variant opens it (with or without the precision flag); every other label closes it.
"Includes 0" means L <= 0 <= U.
"""
H = 0.009
CONFIRMED = "Confirmed"
NOT_ROBUST = "Confirmed, not robust to calendar dependence"
NOT_CONFIRMED = "Not confirmed"
INCONCLUSIVE = "Inconclusive (under-precise)"
REVERSED = "Reversed"
PRECISION_FLAG = "precision target not met"
LABELS = (CONFIRMED, NOT_ROBUST, NOT_CONFIRMED, INCONCLUSIVE, REVERSED)
HIERARCHY = ("A", "B", "C", "D")


def label(athlete, crossed, h=H):
    """athlete: dict with lower, upper and (optionally) half_width; crossed: dict with lower, upper."""
    lo, up = athlete["lower"], athlete["upper"]
    hw = athlete.get("half_width", (up - lo) / 2)
    if lo > 0:
        primary = REVERSED
    elif up < 0:
        primary = CONFIRMED if crossed["upper"] < 0 else NOT_ROBUST
    else:                                   # L <= 0 <= U
        primary = INCONCLUSIVE if hw > h else NOT_CONFIRMED
    flag = PRECISION_FLAG if hw > h else None
    return {"primary_label": primary, "precision_flag": flag,
            "label": f"{primary}; {flag}" if flag else primary,
            "half_width": hw, "gate_open": primary in (CONFIRMED, NOT_ROBUST)}


def gatekeeping(labels):
    """labels: {comparison: label dict} for A-D. A comparison is confirmatory only if every comparison
    above it opened the gate."""
    out, open_so_far, closed_at = {}, True, None
    for c in HIERARCHY:
        out[c] = {**labels[c], "interpretation": "confirmatory" if open_so_far else f"descriptive (gate closed at {closed_at})"}
        if open_so_far and not labels[c]["gate_open"]:
            open_so_far, closed_at = False, c
    return out
