"""Precision calibration from SAVED Stage-2 validation Ridge predictions (items 9-11, 13).

READ-ONLY. No training, no refit, no inference. Reads only:
  analysis/v1/stage2_capacity/run_002/d{16,64}/both/encoder_seed_{0,1,2}/predictions_validation_ridge.csv
  analysis/v1/stage2_capacity/run_002/fit_scores.csv        (saved per-seed scores, consistency check)
  analysis/jepa_attention_h7/normalization.json             (frozen target SDs)
  confirmation_prep/precision_design.py                     (design model, imported unchanged)

Guard: every target_date must lie in 2021-07-08..2021-09-30; aborts on any date >= 2021-10-01.
The development contrast returned by calibrate_from_dev_errors() is discarded and never
written: it is not a planning effect. No h is chosen or recommended here.

Usage: python -I -B calibrate_run.py <synth_root> <out_dir>
"""
import hashlib, importlib.util, json, math, os, sys
import numpy as np
import pandas as pd

WELLNESS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
VAL_START, VAL_END, TEST_START = pd.Timestamp("2021-07-08"), pd.Timestamp("2021-09-30"), pd.Timestamp("2021-10-01")
RUN = "analysis/v1/stage2_capacity/run_002"
SAVED_SEED_MEANS = {16: 0.589958, 64: 0.572210}
BASE = dict(completeness=0.70, attrition=0.10, imbalance_cv=0.3, runin_days=14)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_design(root):
    spec = importlib.util.spec_from_file_location("precision_design", os.path.join(root, "confirmation_prep", "precision_design.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_table(root, scale, inputs):
    cols, keys, truth0 = {}, None, None
    for d in (16, 64):
        for s in (0, 1, 2):
            rel = f"{RUN}/d{d}/both/encoder_seed_{s}/predictions_validation_ridge.csv"
            p = os.path.join(root, rel)
            inputs[rel] = sha256(p)
            f = pd.read_csv(p, float_precision="round_trip")
            td = pd.to_datetime(f.target_date)
            if (td >= TEST_START).any():
                raise SystemExit(f"ABORT: target_date >= 2021-10-01 in {rel}")
            if not ((td >= VAL_START) & (td <= VAL_END)).all():
                raise SystemExit(f"ABORT: target_date outside validation in {rel}")
            f = f.sort_values("window_id").reset_index(drop=True)
            k = f[["window_id", "athlete_id", "target_date"]]
            t = f[[f"truth_{v}" for v in WELLNESS]].to_numpy(float)
            if keys is None:
                keys, truth0 = k, t
            elif not (k.equals(keys) and np.array_equal(t, truth0)):
                raise SystemExit(f"ABORT: window keys/truth differ across fits ({rel})")
            pred = f[[f"prediction_{v}" for v in WELLNESS]].to_numpy(float)
            cols[f"err{d}_s{s}"] = (np.abs(pred - t) / scale[None, :]).mean(1)
    tab = keys.rename(columns={"athlete_id": "athlete"}).copy()
    for c, v in cols.items():
        tab[c] = v
    return tab


def equal_athlete(tab, col):
    return float(tab.groupby("athlete")[col].mean().mean())


def lag_autocorr(tab, lag):
    d = tab.copy()
    d["target_date"] = pd.to_datetime(d["target_date"])
    d["diff"] = d[["err64_s0", "err64_s1", "err64_s2"]].mean(axis=1) - d[["err16_s0", "err16_s1", "err16_s2"]].mean(axis=1)
    ath = d.groupby("athlete")["diff"].mean()
    d["resid"] = d["diff"] - d["athlete"].map(ath)
    cal = d.groupby("target_date")["resid"].mean().sort_index()
    cal = cal.reindex(pd.date_range(cal.index.min(), cal.index.max()))
    d["e"] = d["resid"] - d["target_date"].map(cal)
    phis = []
    for _, g in d.sort_values("target_date").groupby("athlete"):
        s = g.set_index("target_date")["e"]
        s = s.reindex(pd.date_range(s.index.min(), s.index.max()))
        if s.notna().sum() > 10:
            r = s.autocorr(lag=lag)
            if np.isfinite(r):
                phis.append(r)
    return {"within_athlete_median": float(np.median(phis)) if phis else None,
            "within_athlete_iqr": [float(np.percentile(phis, 25)), float(np.percentile(phis, 75))] if phis else None,
            "athletes_used": len(phis), "calendar_series": float(cal.autocorr(lag=lag))}, d


def team_calendar(d, s2w):
    """Supplementary: club-level calendar shock variance and cross-team correlation."""
    d = d.copy()
    d["team"] = d["athlete"].str.split("-").str[0]
    out, series = {}, {}
    for team, g in d.groupby("team"):
        c = g.groupby("target_date")["resid"].mean()
        m_day = g.groupby("target_date").size().mean()
        out[team] = {"athletes": int(g.athlete.nunique()), "days": int(c.size),
                     "mean_athletes_per_day": float(m_day),
                     "s2c_team": float(max(c.var() - s2w / m_day, 0.0))}
        series[team] = c
    teams = sorted(series)
    rho = float(pd.concat([series[t] for t in teams], axis=1).dropna().corr().iloc[0, 1]) if len(teams) == 2 else None
    s2c_club = float(np.mean([out[t]["s2c_team"] for t in teams]))
    s2c_club_max = float(np.max([out[t]["s2c_team"] for t in teams]))
    return {"teams": out, "cross_team_daily_shock_corr": rho, "s2c_club": s2c_club, "s2c_club_max": s2c_club_max}


def main(root, outdir):
    root = os.path.abspath(root)
    pdm = load_design(root)
    Z = pdm.Z
    inputs = {}
    norm_rel = "analysis/jepa_attention_h7/normalization.json"
    inputs[norm_rel] = sha256(os.path.join(root, norm_rel))
    inputs["confirmation_prep/precision_design.py"] = sha256(os.path.join(root, "confirmation_prep", "precision_design.py"))
    norm = json.load(open(os.path.join(root, norm_rel)))
    scale = np.array([norm["features"][v]["scale"] for v in WELLNESS], float)

    tab = build_table(root, scale, inputs)
    tab.to_csv(os.path.join(outdir, "dev_validation_composite_errors.csv"), index=False, lineterminator="\n")

    # --- consistency check vs saved Stage-2 values (1e-6) ---
    fs = pd.read_csv(os.path.join(root, RUN, "fit_scores.csv"))
    inputs[f"{RUN}/fit_scores.csv"] = sha256(os.path.join(root, RUN, "fit_scores.csv"))
    fs = fs[(fs.variant == "both") & (fs.probe == "ridge")]
    cons = {"per_seed": [], "seed_means": {}}
    ok = True
    for d in (16, 64):
        vals = []
        for s in (0, 1, 2):
            mine = equal_athlete(tab, f"err{d}_s{s}")
            saved = float(fs[(fs.dimension == d) & (fs.encoder_seed == s)].primary_mae.iloc[0])
            ok &= abs(mine - saved) <= 1e-6
            cons["per_seed"].append(dict(dimension=d, encoder_seed=s, recomputed=mine, saved=saved, abs_diff=abs(mine - saved)))
            vals.append(mine)
        m = float(np.mean(vals))
        ok &= abs(m - SAVED_SEED_MEANS[d]) <= 1e-6
        cons["seed_means"][str(d)] = dict(recomputed=m, saved=SAVED_SEED_MEANS[d], abs_diff=abs(m - SAVED_SEED_MEANS[d]))
    cons["passed_1e-6"] = bool(ok)
    if not ok:
        json.dump(dict(consistency=cons, status="STOP: consistency check failed"), open(os.path.join(outdir, "precision_calibrated.json"), "w"), indent=1)
        raise SystemExit("STOP: recomputed metrics do not reproduce saved Stage-2 values within 1e-6")

    # --- calibration (function used unchanged) ---
    cal = pdm.calibrate_from_dev_errors(tab)
    cal.pop("delta_hat_dev")  # deliberately discarded: not a planning effect
    N, T, W = cal["N"], cal["T"], cal["windows"]
    REF = dict(N=N, T=T, windows=W, n_mean=W / N)
    n_i = tab.groupby("athlete").size()
    n_h = float(len(n_i) / (1.0 / n_i).sum())
    Dw = (1 + cal["phi_w"]) / (1 - cal["phi_w"])
    Dc = (1 + cal["phi_c"]) / (1 - cal["phi_c"])
    k_ath, k_win, k_cal = cal["tau2"], cal["s2w"] * Dw, cal["s2c"] * Dc
    var_ref_model = k_ath / N + k_win / (N * n_h) + k_cal / T
    lag7, dres = lag_autocorr(tab, 7)
    lag1, _ = lag_autocorr(tab, 1)
    club = team_calendar(dres, cal["s2w"])
    rho = min(max(club["cross_team_daily_shock_corr"] or 0.0, 0.0), 1.0)

    def shares_for(cal_coef):
        # Shares chosen so var_terms_from_shares(shares, REF) == absolute (tau2, s2w*Dw, cal_coef):
        # design_rel_var then returns ABSOLUTE Var(Delta_hat) using the unchanged design logic.
        return dict(athlete=k_ath / REF["N"], within=k_win / (REF["N"] * REF["n_mean"]), calendar=cal_coef / REF["T"])

    layouts = {
        "as_calibrated": k_cal,                                         # development layout (two teams pooled)
        "single_club": club["s2c_club"] * Dc,                          # one club's own calendar shock
        "two_club": club["s2c_club"] * Dc * (1 + rho) / 2,              # equal split across two clubs
        "single_club_conservative": club["s2c_club_max"] * Dc,         # larger of the two team estimates
    }

    def h_abs(layout, N_, months, **kw):
        p = {**BASE, **kw}
        v = pdm.design_rel_var(shares_for(layouts[layout]), N=N_, months=months, ref=REF, **p)
        return Z * math.sqrt(v)

    Ns, months = [15, 25, 35, 50, 75], [3, 6, 9, 12]
    grid = {lay: [[round(h_abs(lay, n, m), 5) for m in months] for n in Ns] for lay in layouts}
    sens = {}
    for lay in layouts:
        base = h_abs(lay, 35, 6)
        rows = {"base_N35_6mo": base,
                "completeness_0.50": h_abs(lay, 35, 6, completeness=0.50),
                "completeness_0.85": h_abs(lay, 35, 6, completeness=0.85),
                "attrition_0.30": h_abs(lay, 35, 6, attrition=0.30),
                "imbalance_cv_0.8": h_abs(lay, 35, 6, imbalance_cv=0.8),
                "runin_42d": h_abs(lay, 35, 6, runin_days=42)}
        sens[lay] = {k: {"h": round(v, 5), "pct_change_vs_base": round(100 * (v / base - 1), 1)} for k, v in rows.items()}

    # --- smallest designs per candidate h (design scenarios; no h selected) ---
    cand = {"h1": 0.006, "h2": 0.009, "h3": 0.012}
    month_grid = [3, 6, 9, 12, 18, 24]
    designs = {}
    for name, h in cand.items():
        designs[name] = {"h": h}
        for lay in ("single_club", "two_club", "single_club_conservative"):
            rows = []
            for m in month_grid:
                floor = h_abs(lay, 10 ** 7, m)
                nmin = next((n for n in range(4, 501, 2 if lay == "two_club" else 1) if h_abs(lay, n, m) <= h), None)
                rows.append(dict(months=m, min_total_athletes=nmin,
                                 per_club=(nmin // 2 if (nmin and lay == "two_club") else nmin),
                                 achieved_h=round(h_abs(lay, nmin, m), 5) if nmin else None,
                                 calendar_floor_h=round(floor, 5), attainable=floor < h))
            designs[name][lay] = rows

    # --- effect-size sensitivity (design scenarios only) ---
    deltas = [0.0, -0.0030, -0.0059, -0.0089, -0.0178]
    hs = [0.004, 0.006, 0.008, 0.009, 0.012, 0.015]
    power = {f"{dl:+.4f}": {"label": "design scenario only",
                            **{str(h): round(pdm.power_ci_excludes_zero(dl, h), 3) for h in hs}} for dl in deltas}
    detect80 = {str(h): round(h * (Z + 0.841621) / Z, 4) for h in hs}

    hb_a, hb_w = cal["h_ref_athlete_boot"], cal["h_ref_week_boot"]
    out = dict(
        status="calibrated", read_only=True, inputs_sha256=inputs,
        consistency_check=cons,
        reference_design=dict(N=N, T=T, windows=W, n_mean=REF["n_mean"], n_harmonic=n_h,
                              replaces_placeholder=dict(N=45, T=85, windows=2607)),
        components={k: v for k, v in cal.items() if k not in ("h_ref_athlete_boot", "h_ref_week_boot")},
        design_effects=dict(Dw=Dw, Dc=Dc),
        variance_shares_at_reference={"athlete": k_ath / N / var_ref_model,
                                      "within": k_win / (N * n_h) / var_ref_model,
                                      "calendar": k_cal / T / var_ref_model},
        h_ref=dict(athlete_bootstrap=hb_a, week_bootstrap=hb_w, model_implied=Z * math.sqrt(var_ref_model),
                   relative_difference_week_vs_athlete=(hb_w - hb_a) / hb_a,
                   material_disagreement_gt_25pct=bool(abs(hb_w - hb_a) / min(hb_a, hb_w) > 0.25),
                   bootstrap=dict(draws=1000, seed=1729)),
        autocorrelation=dict(lag1=lag1, lag7=lag7),
        club_calendar_supplement=dict(**club, rho_used_clipped_0_1=rho,
                                      note="Supplementary estimate outside calibrate_from_dev_errors(); used only for single-/two-club layouts."),
        layouts_calendar_coefficient=layouts,
        assumptions=dict(**BASE, months_to_days=30.4, Z=Z),
        halfwidth_grid_abs=dict(N=Ns, months=months, tables=grid),
        sensitivity_N35_6mo=sens,
        candidate_h_designs=designs,
        effect_size_sensitivity=dict(deltas_label="design scenario only", h=hs, P_upper_bound_below_zero=power,
                                     detectable_80pct=detect80),
        not_reported=["development contrast (delta_hat_dev) discarded by design; it is not a planning effect",
                      "no h selected or recommended"],
    )
    with open(os.path.join(outdir, "precision_calibrated.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_report(out, os.path.join(outdir, "precision_report.md"))
    print(json.dumps({k: out[k] for k in ("consistency_check", "reference_design", "components", "design_effects",
                                         "variance_shares_at_reference", "h_ref", "autocorrelation", "club_calendar_supplement")}, indent=1))


LAYOUT_TITLES = {
    "as_calibrated": "Calibrated components as estimated (development layout: two SoccerMon teams pooled)",
    "single_club": "Single club (club-level calendar shock = mean of the two team estimates)",
    "two_club": "Two clubs, athletes split equally (independent club shocks; cross-team correlation clipped to [0,1])",
    "single_club_conservative": "Single club, conservative (club-level calendar shock = larger team estimate)",
}


def write_report(o, path):
    f6 = lambda x: f"{x:.6f}"
    c, rd, h = o["components"], o["reference_design"], o["h_ref"]
    L = ["# Precision calibration report", "",
         "Source: `confirmation_prep/calibrate_run.py` -> `confirmation_prep/precision_calibrated.json`. "
         "Read-only: built from the SAVED per-window validation predictions of the six frozen Stage-2 Ridge fits "
         "(training + wellness, 16D and 64D, encoder seeds 0-2). No model was trained, refit or run. Every target date "
         "was asserted to lie in 2021-07-08..2021-09-30.", "",
         "All half-widths are 95% half-widths of Delta = MAE(64D+Ridge) - MAE(16D+Ridge) in ABSOLUTE standardized-MAE "
         "units. **No h is chosen or recommended here.** The development contrast returned by "
         "`calibrate_from_dev_errors()` was discarded and is not used as a planning effect.", "",
         "## 1. Consistency check (gate)", "",
         "| Width | Seed | Recomputed from per-window table | Saved (fit_scores.csv) | abs diff |", "|---:|---:|---:|---:|---:|"]
    for r in o["consistency_check"]["per_seed"]:
        L.append(f"| {r['dimension']} | {r['encoder_seed']} | {r['recomputed']:.10f} | {r['saved']:.10f} | {r['abs_diff']:.1e} |")
    for d, r in o["consistency_check"]["seed_means"].items():
        L.append(f"| {d} | mean | {r['recomputed']:.10f} | {r['saved']:.6f} (handoff value) | {r['abs_diff']:.1e} |")
    L += ["", f"Passed within 1e-6: **{o['consistency_check']['passed_1e-6']}**.", "",
          "## 2. Reference design (replaces the N=45, T=85 placeholder)", "",
          "| Quantity | Value |", "|---|---:|",
          f"| Validation athletes N | {rd['N']} |", f"| Distinct target days T | {rd['T']} |",
          f"| Windows | {rd['windows']} |", f"| Mean windows per athlete | {rd['n_mean']:.2f} |",
          f"| Harmonic mean windows per athlete | {rd['n_harmonic']:.2f} |", "",
          "## 3. Calibrated variance components", "",
          "| Component | Estimate |", "|---|---:|",
          f"| tau^2 (athlete heterogeneity of the paired difference) | {c['tau2']:.3e} |",
          f"| sigma_w^2 (within-athlete residual) | {c['s2w']:.3e} |",
          f"| phi_w (lag-1, within-athlete; median over athletes) | {c['phi_w']:.4f} |",
          f"| sigma_c^2 (shared calendar shock) | {c['s2c']:.3e} |",
          f"| phi_c (lag-1, calendar) | {c['phi_c']:.4f} |",
          f"| D_w / D_c | {o['design_effects']['Dw']:.4f} / {o['design_effects']['Dc']:.4f} |", "",
          "Variance shares at the reference design: " + ", ".join(f"{k} {100*v:.1f}%" for k, v in o["variance_shares_at_reference"].items()) + ".", "",
          "### Lag-7 (weekly) autocorrelation", "",
          "| Series | Lag 1 | Lag 7 |", "|---|---:|---:|",
          f"| Within-athlete residual, median over {o['autocorrelation']['lag7']['athletes_used']} athletes | {o['autocorrelation']['lag1']['within_athlete_median']:.4f} | {o['autocorrelation']['lag7']['within_athlete_median']:.4f} (IQR {o['autocorrelation']['lag7']['within_athlete_iqr'][0]:.3f} to {o['autocorrelation']['lag7']['within_athlete_iqr'][1]:.3f}) |",
          f"| Calendar shock series | {o['autocorrelation']['lag1']['calendar_series']:.4f} | {o['autocorrelation']['lag7']['calendar_series']:.4f} |", "",
          "The within-athlete lag-7 term is near zero, so no seasonal term is added for e. The calendar series shows a modest "
          "lag-7 correlation; because the calendar share is under 4% of Var(Delta_hat), its effect on half-widths is small, "
          "but a weekly match cycle cannot be excluded for a club with a stronger calendar component.", "",
          "### Club-level calendar supplement (outside `calibrate_from_dev_errors`)", ""]
    cs = o["club_calendar_supplement"]
    L += ["| Team | Athletes | Days | Mean athletes/day | sigma_c^2 (team) |", "|---|---:|---:|---:|---:|"]
    for t, r in cs["teams"].items():
        L.append(f"| {t} | {r['athletes']} | {r['days']} | {r['mean_athletes_per_day']:.1f} | {r['s2c_team']:.3e} |")
    L += ["", f"Cross-team daily shock correlation {cs['cross_team_daily_shock_corr']:.4f} (used clipped to [0,1]: {cs['rho_used_clipped_0_1']}). "
          "TeamB's estimate is truncated at zero by the method-of-moments leakage correction.", "",
          "## 4. Reference half-width h_ref", "",
          "| Method | h_ref |", "|---|---:|",
          f"| Athlete bootstrap (1,000 draws, seed 1729) | {f6(h['athlete_bootstrap'])} |",
          f"| Week bootstrap (Mon-Sun weeks, 1,000 draws, seed 1729) | {f6(h['week_bootstrap'])} |",
          f"| Variance-component model at the reference design | {f6(h['model_implied'])} |", "",
          f"Week vs athlete: {100*h['relative_difference_week_vs_athlete']:+.1f}%. Material disagreement (>25%): **{'YES' if h['material_disagreement_gt_25pct'] else 'NO'}**. "
          "The week bootstrap keeps every athlete in every draw, so it does not capture athlete heterogeneity, which is the dominant "
          "component here; it is therefore much narrower. In the decision rule the athlete interval is the binding one, and the week "
          "interval acts as an additional requirement.", ""]
    g = o["halfwidth_grid_abs"]
    a = o["assumptions"]
    L += ["## 5. Achievable 95% half-widths (absolute)", "",
          f"Fixed: completeness {a['completeness']}, attrition {a['attrition']}, imbalance CV {a['imbalance_cv']}, run-in {a['runin_days']} days; months x 30.4 days.", ""]
    for lay, t in g["tables"].items():
        L += [f"### {LAYOUT_TITLES[lay]}", "", "| Athletes | " + " | ".join(f"{m} months" for m in g["months"]) + " |",
              "|---:|" + "---:|" * len(g["months"])]
        for n, row in zip(g["N"], t):
            L.append(f"| {n} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
        L.append("")
    L += ["## 6. Sensitivity (35 athletes, 6 months)", "",
          "| Factor | " + " | ".join(LAYOUT_TITLES[k].split(" (")[0] for k in o["sensitivity_N35_6mo"]) + " |",
          "|---|" + "---:|" * len(o["sensitivity_N35_6mo"])]
    keys = list(next(iter(o["sensitivity_N35_6mo"].values())).keys())
    for k in keys:
        L.append(f"| {k} | " + " | ".join(f"{v[k]['h']:.4f} ({v[k]['pct_change_vs_base']:+.1f}%)" for v in o["sensitivity_N35_6mo"].values()) + " |")
    L += ["", "## 7. Smallest athlete x month designs per candidate h (design scenarios; no h selected)", "",
          "Minimum total athletes reaching each candidate h, base assumptions. Two-club totals are even, split equally. "
          "The calendar floor is the half-width with unlimited athletes at that duration.", ""]
    for name, dd in o["candidate_h_designs"].items():
        L += [f"### {name} = {dd['h']}", "", "| Months | Single club: athletes (achieved h) | Two clubs: total athletes / per club (achieved h) | Single club conservative: athletes (achieved h) | Calendar floor (single / two) |",
              "|---:|---|---|---|---|"]
        for s, t, sc in zip(dd["single_club"], dd["two_club"], dd["single_club_conservative"]):
            cell = lambda r: (f"{r['min_total_athletes']} ({r['achieved_h']:.4f})" if r["min_total_athletes"] else "not attainable <=500")
            L.append(f"| {s['months']} | {cell(s)} | {t['min_total_athletes']} / {t['per_club']} ({t['achieved_h']:.4f}) | {cell(sc)} | {s['calendar_floor_h']:.4f} / {t['calendar_floor_h']:.4f} |")
        L.append("")
    L += ["Caveats: (1) tau^2 comes from a validation period that was used repeatedly for selection and covers 47 athletes of "
          "one league; heterogeneity in a new population may be larger, which would raise every half-width roughly in proportion "
          "to sqrt(tau^2). (2) Designs with fewer than about 20 athletes rely on the normal approximation and on a percentile "
          "athlete bootstrap with few clusters; their real coverage is less certain. (3) The proposed 14-eligible-target athlete "
          "minimum is not modelled here; it is easily met at the durations shown but affects very short designs.", "",
          "## 8. Effect-size sensitivity: P(upper 95% bound < 0)", "",
          "Every row is a **design scenario only**: not an expected or predicted effect, not derived as a forecast of the "
          "confirmation result, and never a reason to tune the model. Normal approximation.", "",
          "| True Delta (design scenario only) | " + " | ".join(f"h = {x}" for x in o["effect_size_sensitivity"]["h"]) + " |",
          "|---|" + "---:|" * len(o["effect_size_sensitivity"]["h"])]
    for dl, row in o["effect_size_sensitivity"]["P_upper_bound_below_zero"].items():
        L.append(f"| {dl} (design scenario only) | " + " | ".join(f"{row[str(x)]:.3f}" for x in o["effect_size_sensitivity"]["h"]) + " |")
    L += ["", "True |Delta| detectable with 80% probability at each h: " +
          ", ".join(f"h={k}: {v}" for k, v in o["effect_size_sensitivity"]["detectable_80pct"].items()) + ".", "",
          "The zero row is the one-sided false-confirmation rate (2.5%).", ""]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
