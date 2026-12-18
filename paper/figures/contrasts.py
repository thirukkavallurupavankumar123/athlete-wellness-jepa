"""Catalogue of every pre-specified contrast (LABELS.md purpose includes "pre-specified contrast"), both metrics,
read from committed results. Used by Figure 4, Table T4 and the per-quarter / per-month supplementary figure."""
from paper.figures import src as S

DEV = "development quarters reused"
UNSEEN = "unseen athletes"
PMREL = "independent dataset, recipe refitted"
PMSUPP = "independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused"
PIN, PINF = "pinned before run", "pinned after freeze"


def _sm(rel, key, name, labels, unit="quarters", first="first"):
    out = []
    for m in ("primary", "secondary"):
        c = S.get(rel, *key(m))
        fav1 = c.get(f"{unit}_favouring_{first}", c.get("quarters_favouring_first", c.get("folds_favouring_first")))
        fav2 = c.get(f"{unit}_favouring_comparator", c.get("quarters_favouring_second", c.get("folds_favouring_second")))
        n = (fav1 or 0) + (fav2 or 0)
        est = c.get("mean_delta", c.get("delta"))
        cc = c.get("combined_ci", c.get("ci"))
        per = {k: (v["delta"], v["ci"]) for k, v in (c.get("per_quarter") or c.get("per_fold") or {}).items()}
        out.append({"name": name, "metric": m, "estimate": est, "ci": cc,
                    "agreement": f"{fav1}/{n} {unit} favour first" if fav1 is not None else "—",
                    "sign": "—", "verdict": c.get("label", "—") if m == "primary" else "secondary (no label)",
                    "labels": labels, "per_unit": per, "unit": unit})
    return out


def _pm(rel, key, name, labels):
    out = []
    for m in ("primary", "secondary"):
        c = S.get(rel, *key(m))
        p = c["pooled"]
        pf = c.get("per_fold") or {}
        months = [k for k in S.MONTHS if k in pf]
        agree = sum(pf[k]["delta"] < 0 for k in months)
        out.append({"name": name, "metric": m, "estimate": p["delta"], "ci": p["ci"],
                    "agreement": f"{agree}/{len(months)} months favour first",
                    "sign": f"{p['favour_first']}/{p['n_untied']} favour first (critical {p['sign_critical']})",
                    "verdict": c.get("label", "—") if m == "primary" else "secondary (no label)", "labels": labels,
                    "per_unit": {k: (pf[k]["delta"], pf[k]["ci"]) for k in months}, "unit": "months"})
    return out


def catalogue():
    rows = []
    for ds, x in (("SoccerMon", None),):
        rows += [dict(r, dataset="SoccerMon", family="V2 confirmatory (stage RI)") for r in
                 _sm(S.RI, lambda m: ("combined", f"RI* (RI-D0) - 7-day median [{m}]"), "V2-INC − 7-day median",
                     (PIN, "pre-specified contrast", DEV))]
    rows += [dict(r, dataset="SoccerMon", family="V2 stage L (pre-registered)") for r in
             _sm(S.L, lambda m: ("combined", f"JEPA value: L2 - L0 [{m}]"), "Supervised-only (L2) − JEPA (L0 = V2-INC)",
                 (PIN, "pre-specified contrast (pre-registered; no promotion)", DEV))]
    for k, nm in (("X1: V2-INC - V1 final", "X1 V2-INC − V1 final"), ("X2: V2-INC - 7-day median", "X2 V2-INC − 7-day median"),
                  ("X3: N - V2-INC", "X3 N − V2-INC")):
        rows += [dict(r, dataset="SoccerMon cross-team", family="XTEAM") for r in
                 _sm(S.XT, lambda m, k=k: ("pooled", f"{k} [{m}]"), nm, (PIN, "pre-specified contrast", UNSEEN), unit="folds")]
    rows += [dict(r, dataset="SoccerMon", family="V3 replacement rule") for r in
             _sm(S.V3, lambda m: ("combined", f"V3 - V2 final [{m}]"), "V3 − V2 final", (PIN, "pre-specified contrast", DEV))]
    for d, rule, purpose in (("A-R1", "R1", "pre-specified contrast"), ("A-R0", "R0", "pre-specified contrast (sensitivity)")):
        for cid, nm in (("C1 M1 - M0", "C1 M1 − M0"), ("C2 M0 - median", "C2 M0 − 7-day median"),
                        ("C3 M1 - median", "C3 M1 − 7-day median")):
            rows += [dict(r, dataset=f"PMData fold A, rule {rule}", family="PMDATA") for r in
                     _pm(S.PM, lambda m, cid=cid, d=d: ("results", d, "contrasts", f"{cid} [{m}]"), nm, (PIN, purpose, PMREL))]
    for cid, arm, nm in (("S1", "BPB", "S1 V2 − BPB"), ("S2", "EN", "S2 V2 − Elastic Net"), ("S3", "LGBM", "S3 V2 − LightGBM"),
                         ("S4", "WO", "S4 V2 − wellness-only")):
        rows += [dict(r, dataset="SoccerMon", family="SUPP_BASELINES") for r in
                 _sm(S.SB, lambda m, cid=cid, arm=arm: ("results", "soccermon", "contrasts", f"{cid} V2 - {arm} [{m}]"), nm,
                     (PINF, "pre-specified contrast, supplementary", DEV), first="V2")]
        rows += [dict(r, dataset="PMData fold A, rule R1", family="SUPP_BASELINES") for r in
                 _pm(S.SB, lambda m, cid=cid, arm=arm: ("results", "pmdata", "contrasts", f"{cid} V2 - {arm} [{m}]"), nm,
                     (PINF, "pre-specified contrast, supplementary", PMSUPP))]
    return rows


def swing_a1():
    w = S.get(S.SW, "results", "a", "within_athlete")
    d = w["A1_delta"]
    agree = sum(v < 0 for v in d["quarters"].values())
    return {"name": "A1 within-athlete swing AUROC, V2 − SD7 score", "dataset": "SoccerMon", "metric": "AUROC",
            "estimate": d["pooled"], "ci": d["ci"], "agreement": f"{agree}/{len(d['quarters'])} quarters < 0",
            "sign": "—", "verdict": w["A1_label"], "family": "SWING_CAL",
            "labels": (PIN, "pre-specified contrast", DEV), "per_unit": {q: (v, d["quarter_ci"][q]) for q, v in d["quarters"].items()},
            "unit": "quarters", "v2": w["S1_V2"], "sd7": w["S2_SD7"]}


def descriptive():
    """Descriptive contrasts quoted in EVIDENCE_MATRIX (B6, D2 design B, D4); listed in T4, not in Figure 4."""
    lab_d = (PIN, "descriptive", DEV)
    rows = [dict(r, dataset="SoccerMon", family="V2 stage RI (descriptive)") for r in
            _sm(S.RI, lambda m: ("combined", f"RI* (RI-D0) - V1 final [{m}]"), "V2-INC − V1 final", lab_d)]
    for r in rows:
        r["verdict"] = "descriptive"
    pm = _pm(S.PM, lambda m: ("results", "A-R1", "contrasts", f"D2 M0 - persistence [{m}]"), "D2 M0 − persistence",
             (PIN, "descriptive", PMREL))
    rows += [dict(r, dataset="PMData fold A, rule R1", family="PMDATA (descriptive)") for r in pm]
    b = _pm(S.PM, lambda m: ("results", "B-R1", "contrasts", f"C2 M0 - median [{m}]"), "M0 − 7-day median (design B)",
            (PIN, "descriptive", PMREL + "; unseen athletes"))
    for r in b:
        r["agreement"] = "pooled only (design B)"
    rows += [dict(r, dataset="PMData design B, rule R1", family="PMDATA (descriptive)") for r in b]
    return rows
