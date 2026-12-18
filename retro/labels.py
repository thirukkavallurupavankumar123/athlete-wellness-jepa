"""Mechanical labels, qualifier, precision note, retention ratio, reproduction statements (RETRO_PROTOCOL_v1.1 sections 6-8).

Athlete CI [L, U], point estimate d. "Includes 0" means L <= 0 <= U (exact zeros included).
  Retrospective advantage for 64D          U < 0
  Favours 64D, uncertain                   d < 0 and L <= 0 <= U
  Favours comparator, uncertain            d >= 0 and L <= 0 <= U
  Retrospective advantage for comparator   L > 0
Qualifier (only when the athlete CI excludes 0): "not robust to calendar dependence" unless the crossed CI
lies strictly on the same side of 0 as the athlete CI (so it is appended when the crossed CI includes 0, and in
the logically possible opposite-side case). Half-width beside h = 0.009 is descriptive only.
"""
import math

H = 0.009
ADV_64 = "Retrospective advantage for 64D"
FAV_64 = "Favours 64D, uncertain"
FAV_COMP = "Favours comparator, uncertain"
ADV_COMP = "Retrospective advantage for comparator"
LABELS = (ADV_64, FAV_64, FAV_COMP, ADV_COMP)
QUALIFIER = "not robust to calendar dependence"
NEGATIVE_SENTENCE = "the development advantage did not reproduce on the previously exposed test period"
UNCLEAR_SENTENCE = ("The development advantage did not clearly reproduce on the previously exposed test period: "
                    "the point estimate favours 64D but the interval includes zero.")
DEV = {"A": {"d64": 0.572210, "d16": 0.589958}, "C": {"d64": 0.561479, "d16": 0.581728}}


def _finite(*xs):
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs):
        raise ValueError(f"label inputs must be finite numbers: {xs}")


def includes_zero(ci):
    return ci["lower"] <= 0 <= ci["upper"]


def label(delta, athlete, crossed, h=H):
    lo, up, xlo, xup = athlete["lower"], athlete["upper"], crossed["lower"], crossed["upper"]
    _finite(delta, lo, up, xlo, xup)
    if lo > up or xlo > xup:
        raise ValueError("interval lower bound exceeds upper bound")
    if up < 0:
        primary = ADV_64
    elif lo > 0:
        primary = ADV_COMP
    elif delta < 0:
        primary = FAV_64
    else:
        primary = FAV_COMP
    qualifier = None
    if primary == ADV_64 and not xup < 0:
        qualifier = QUALIFIER
    elif primary == ADV_COMP and not xlo > 0:
        qualifier = QUALIFIER
    hw, xhw = (up - lo) / 2, (xup - xlo) / 2
    return {"primary_label": primary, "qualifier": qualifier,
            "label": f"{primary}; {qualifier}" if qualifier else primary,
            "athlete_half_width": hw, "crossed_half_width": xhw,
            "precision_note": f"athlete half-width {hw:.6f} vs h = {h} (descriptive only)",
            "half_width_exceeds_h": hw > h}


def dev_delta(contrast):
    d = DEV[contrast]
    return d["d64"] - d["d16"]


def retention(delta_test, delta_dev):
    """Delta_test / Delta_dev, reported plainly. None when Delta_dev is 0."""
    _finite(delta_test, delta_dev)
    return None if delta_dev == 0 else delta_test / delta_dev


def did_not_reproduce(lab):
    """v1.1: 'did not reproduce' only for the two comparator-favouring labels."""
    return lab["primary_label"] in (FAV_COMP, ADV_COMP)


def reproduction_statement(lab):
    """v1.1 section 8: the printed statement for contrasts A and C, by label alone."""
    p = lab["primary_label"]
    if p == ADV_64:
        return None
    if p == FAV_64:
        return UNCLEAR_SENTENCE
    return NEGATIVE_SENTENCE
