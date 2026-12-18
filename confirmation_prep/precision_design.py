"""
SYNTH confirmation study - precision / study-size design (Track B).

READ-ONLY with respect to all model artifacts. This script never trains,
refits, or scores a model. It has two parts:

  Part 1 (runs now, no data needed)
    - Variance-component precision model for the paired primary contrast
        Delta = MAE(64D+Ridge) - MAE(16D+Ridge)
    - Athlete x calendar-coverage scaling table, expressed as a multiplier
      of the development-reference half-width h_ref (calibrated later).
    - Effect-size sensitivity (power) as a function of half-width h only.

  Part 2 (runs only once the Synth project folder is connected)
    - calibrate_from_dev_errors(): estimates variance components from the
      SAVED, PERMITTED Stage-2 validation per-window absolute errors of the
      frozen 16D and 64D Ridge fits. Uses them as nuisance/dependence
      information only. Never touches the consumed V0 final test.

Model for the per-window paired difference (standardized, 7-var averaged,
seed-averaged):

    d_{i,t} = Delta + a_i + c_t + e_{i,t}

    a_i  athlete-level heterogeneity of the 64D-vs-16D difference  (var tau2)
    c_t  shared calendar shock, AR(1) over target dates           (var s2c, phi_c)
    e_it within-athlete residual, AR(1) because H7 windows overlap (var s2w, phi_w)

Equal-athlete estimator:  Delta_hat = mean_i ( mean_t d_{i,t} )

    Var(Delta_hat) ~= tau2/N + s2w*Dw/(N * n_h) + s2c*Dc/T

    n_h = harmonic mean of per-athlete eligible targets (imbalance penalty)
    Dw  = (1+phi_w)/(1-phi_w)   (large-n AR(1) design effect)
    Dc  = (1+phi_c)/(1-phi_c)
    T   = number of distinct target calendar days

Encoder seeds are FIXED frozen models: they contribute no sampling variance
to the confirmation estimate and are never treated as participants.
"""

import math
import json
import numpy as np

Z = 1.959964  # two-sided 95%

# ---------------------------------------------------------------------------
# Reference design: approximately the Stage-2 development validation period.
# 2,607 windows over ~85 target days (2021-07-08 .. 2021-09-30).
# N_ref is NOT known from the handoff; 45 is a placeholder to be replaced
# by the true validation athlete count during calibration.
# ---------------------------------------------------------------------------
REF = dict(N=45, T=85, windows=2607)
REF["n_mean"] = REF["windows"] / REF["N"]

# Dependence regimes = shares of Var(Delta_hat) at the reference design.
REGIMES = {
    "A_athlete_dominated": dict(athlete=0.50, within=0.40, calendar=0.10),
    "B_within_dominated":  dict(athlete=0.20, within=0.70, calendar=0.10),
    "C_calendar_heavy":    dict(athlete=0.25, within=0.35, calendar=0.40),
}


def var_terms_from_shares(shares, ref=REF):
    """Convert reference-design variance shares into per-unit coefficients
    (relative units: Var(Delta_hat at reference) == 1)."""
    k_ath = shares["athlete"] * ref["N"]                    # tau2
    k_win = shares["within"] * ref["N"] * ref["n_mean"]     # s2w*Dw
    k_cal = shares["calendar"] * ref["T"]                   # s2c*Dc
    return k_ath, k_win, k_cal


def harmonic_n(n_mean, cv):
    """Harmonic mean of per-athlete counts under a gamma-ish imbalance with
    coefficient of variation cv (delta-method approx: H ~= mean/(1+cv^2))."""
    return n_mean / (1.0 + cv ** 2)


def design_rel_var(shares, N, months, completeness, attrition=0.0,
                   imbalance_cv=0.3, runin_days=14, ref=REF):
    """Relative Var(Delta_hat) of a prospective design vs the reference.

    months       calendar duration of collection (including run-in)
    completeness fraction of eligible calendar days with a complete target
                 AND a valid H7 history
    attrition    fraction of athletes lost at the mid-point (they contribute
                 roughly half their days; all remain in the equal-athlete mean)
    runin_days   days lost per athlete before the first eligible target
                 (state establishment + the 7 history days)
    """
    k_ath, k_win, k_cal = var_terms_from_shares(shares, ref)
    days = months * 30.4
    T = max(days - runin_days, 1.0)
    n_full = completeness * T
    n_mean = (1 - attrition) * n_full + attrition * 0.5 * n_full
    # attrition also adds imbalance
    cv = math.sqrt(imbalance_cv ** 2 + (attrition * (1 - attrition) * 0.25 / max((1 - attrition * 0.5) ** 2, 1e-9)))
    n_h = harmonic_n(n_mean, cv)
    return k_ath / N + k_win / (N * n_h) + k_cal / T


def h_multiplier(shares, **kw):
    return math.sqrt(design_rel_var(shares, **kw))


def power_ci_excludes_zero(delta, h):
    """P(95% CI upper bound < 0) when the true contrast is delta (<0 favours
    64D) and the CI half-width is h (normal approximation)."""
    se = h / Z
    return float(0.5 * math.erfc(-((-delta) / se - Z) / math.sqrt(2)))


# ---------------------------------------------------------------------------
# Part 2: calibration from saved permitted development errors (not run yet)
# ---------------------------------------------------------------------------
def calibrate_from_dev_errors(df):
    """df: one row per (athlete, target_date) from the Stage-2 VALIDATION
    period only, with columns
        athlete, target_date,
        err64_s0, err64_s1, err64_s2, err16_s0, err16_s1, err16_s2
    where each err is the standardized absolute error averaged over the
    seven variables for the frozen Ridge readout of that encoder seed.
    (Per-variable averaging order must match the frozen primary metric;
    this per-window composite is used ONLY for variance estimation.)

    Returns method-of-moments variance components, AR(1) coefficients and
    athlete- and week-bootstrap SEs of Delta_hat (seed 1729, 1,000 draws).
    """
    import pandas as pd
    d = df.copy()
    d["target_date"] = pd.to_datetime(d["target_date"])
    d["diff"] = d[["err64_s0", "err64_s1", "err64_s2"]].mean(axis=1) - \
                d[["err16_s0", "err16_s1", "err16_s2"]].mean(axis=1)

    ath = d.groupby("athlete")["diff"].mean()
    delta_hat = ath.mean()

    # calendar shock: daily mean across athletes after removing athlete means
    d["resid"] = d["diff"] - d["athlete"].map(ath)
    cal = d.groupby("target_date")["resid"].mean().sort_index()
    cal = cal.reindex(pd.date_range(cal.index.min(), cal.index.max()))
    phi_c = cal.autocorr(lag=1) if cal.notna().sum() > 10 else 0.0
    s2c = cal.var()

    d["e"] = d["resid"] - d["target_date"].map(cal)
    s2w = d["e"].var()
    phis = []
    for _, g in d.sort_values("target_date").groupby("athlete"):
        s = g.set_index("target_date")["e"]
        s = s.reindex(pd.date_range(s.index.min(), s.index.max()))
        if s.notna().sum() > 10:
            phis.append(s.autocorr(lag=1))
    phi_w = float(np.nanmedian(phis)) if phis else 0.0

    # remove leakage of within-athlete noise into the daily calendar mean
    m_day = d.groupby("target_date").size().mean()
    s2c = max(s2c - s2w / m_day, 0.0)

    n_i = d.groupby("athlete").size()
    n_h = len(n_i) / (1.0 / n_i).sum()
    Dw = (1 + phi_w) / (1 - phi_w)
    tau2 = max(ath.var() - s2w * Dw / n_h, 0.0)

    rng = np.random.default_rng(1729)
    athletes = ath.index.to_numpy()
    boots = [ath.loc[rng.choice(athletes, len(athletes))].mean() for _ in range(1000)]

    d["week"] = d["target_date"].dt.to_period("W-SUN")
    weeks = d["week"].unique()
    rng = np.random.default_rng(1729)
    wboots = []
    for _ in range(1000):
        pick = rng.choice(weeks, len(weeks))
        sub = pd.concat([d[d["week"] == w] for w in pick])
        wboots.append(sub.groupby("athlete")["diff"].mean().mean())

    def pct_hw(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return (hi - lo) / 2

    return dict(
        N=len(n_i), T=int(d["target_date"].nunique()), windows=len(d),
        delta_hat_dev=float(delta_hat),
        tau2=float(tau2), s2w=float(s2w), phi_w=phi_w,
        s2c=float(s2c), phi_c=float(phi_c),
        h_ref_athlete_boot=float(pct_hw(boots)),
        h_ref_week_boot=float(pct_hw(wboots)),
    )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    out = {}

    # Scenario table: athletes x months, completeness 0.70, attrition 0.10
    Ns = [15, 25, 35, 50, 75]
    months = [3, 6, 9, 12]
    tables = {}
    for rname, sh in REGIMES.items():
        rows = []
        for N in Ns:
            rows.append([round(h_multiplier(sh, N=N, months=m, completeness=0.70,
                                            attrition=0.10), 2) for m in months])
        tables[rname] = rows
    out["scenario_N_x_months"] = dict(N=Ns, months=months, tables=tables,
                                      fixed=dict(completeness=0.70, attrition=0.10,
                                                 imbalance_cv=0.3, runin_days=14))

    # Completeness / attrition / run-in sensitivity at N=35, 6 months
    sens = {}
    for rname, sh in REGIMES.items():
        base = dict(N=35, months=6, completeness=0.70, attrition=0.10)
        sens[rname] = {
            "base": round(h_multiplier(sh, **base), 2),
            "completeness_0.50": round(h_multiplier(sh, **{**base, "completeness": 0.50}), 2),
            "completeness_0.85": round(h_multiplier(sh, **{**base, "completeness": 0.85}), 2),
            "attrition_0.30": round(h_multiplier(sh, **{**base, "attrition": 0.30}), 2),
            "imbalance_cv_0.8": round(h_multiplier(sh, **base, imbalance_cv=0.8), 2),
            "runin_42d": round(h_multiplier(sh, **base, runin_days=42), 2),
        }
    out["sensitivity_N35_6mo"] = sens

    # Effect-size sensitivity: Stage-2 Ridge gain = 0.589958 - 0.572210
    gain = 0.589958 - 0.572210
    deltas = {
        "zero": 0.0,
        "conservative_0.5pct_of_16D": -0.005 * 0.589958,
        "conservative_1pct_of_16D": -0.010 * 0.589958,
        "half_stage2": -gain / 2,
        "full_stage2": -gain,
    }
    hs = [0.004, 0.006, 0.008, 0.009, 0.010, 0.012, 0.015]
    out["power"] = {k: {str(h): round(power_ci_excludes_zero(v, h), 3) for h in hs}
                    for k, v in deltas.items()}
    out["deltas"] = {k: round(v, 5) for k, v in deltas.items()}
    out["detectable_80pct"] = {str(h): round(h * (Z + 0.841621) / Z, 4) for h in hs}

    print(json.dumps(out, indent=1))
    with open("precision_design_results.json", "w") as f:
        json.dump(out, f, indent=1)

    # self-test of calibration on synthetic data (no real data involved)
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    dates = pd.date_range("2021-07-08", "2021-09-30")
    cshock = rng.normal(0, 0.01, len(dates))
    for a in range(40):
        ai = rng.normal(0, 0.02)
        e = 0.0
        for j, dt in enumerate(dates):
            e = 0.6 * e + rng.normal(0, 0.05)
            if rng.random() < 0.7:
                base = 0.55 + rng.normal(0, 0.1)
                diff = -0.015 + ai + cshock[j] + e
                rows.append(dict(athlete=a, target_date=dt,
                                 err64_s0=base + diff, err64_s1=base + diff, err64_s2=base + diff,
                                 err16_s0=base, err16_s1=base, err16_s2=base))
    print("\nSYNTHETIC calibration self-test (not Synth data):")
    print(json.dumps(calibrate_from_dev_errors(pd.DataFrame(rows)), indent=1))
