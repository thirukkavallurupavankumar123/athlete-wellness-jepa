# Precision calibration report

Source: `confirmation_prep/calibrate_run.py` -> `confirmation_prep/precision_calibrated.json`. Read-only: built from the SAVED per-window validation predictions of the six frozen Stage-2 Ridge fits (training + wellness, 16D and 64D, encoder seeds 0-2). No model was trained, refit or run. Every target date was asserted to lie in 2021-07-08..2021-09-30.

All half-widths are 95% half-widths of Delta = MAE(64D+Ridge) - MAE(16D+Ridge) in ABSOLUTE standardized-MAE units. **No h is chosen or recommended here.** The development contrast returned by `calibrate_from_dev_errors()` was discarded and is not used as a planning effect.

## 1. Consistency check (gate)

| Width | Seed | Recomputed from per-window table | Saved (fit_scores.csv) | abs diff |
|---:|---:|---:|---:|---:|
| 16 | 0 | 0.5897134400 | 0.5897134400 | 0.0e+00 |
| 16 | 1 | 0.5948560893 | 0.5948560893 | 0.0e+00 |
| 16 | 2 | 0.5853048715 | 0.5853048715 | 1.1e-16 |
| 64 | 0 | 0.5701130187 | 0.5701130187 | 0.0e+00 |
| 64 | 1 | 0.5736746121 | 0.5736746121 | 0.0e+00 |
| 64 | 2 | 0.5728409657 | 0.5728409657 | 0.0e+00 |
| 16 | mean | 0.5899581336 | 0.589958 (handoff value) | 1.3e-07 |
| 64 | mean | 0.5722095322 | 0.572210 (handoff value) | 4.7e-07 |

Passed within 1e-6: **True**.

## 2. Reference design (replaces the N=45, T=85 placeholder)

| Quantity | Value |
|---|---:|
| Validation athletes N | 47 |
| Distinct target days T | 85 |
| Windows | 2607 |
| Mean windows per athlete | 55.47 |
| Harmonic mean windows per athlete | 33.87 |

## 3. Calibrated variance components

| Component | Estimate |
|---|---:|
| tau^2 (athlete heterogeneity of the paired difference) | 3.429e-04 |
| sigma_w^2 (within-athlete residual) | 3.736e-03 |
| phi_w (lag-1, within-athlete; median over athletes) | 0.0899 |
| sigma_c^2 (shared calendar shock) | 3.075e-05 |
| phi_c (lag-1, calendar) | 0.0464 |
| D_w / D_c | 1.1977 / 1.0972 |

Variance shares at the reference design: athlete 69.5%, within 26.8%, calendar 3.8%.

### Lag-7 (weekly) autocorrelation

| Series | Lag 1 | Lag 7 |
|---|---:|---:|
| Within-athlete residual, median over 44 athletes | 0.0899 | -0.0162 (IQR -0.143 to 0.133) |
| Calendar shock series | 0.0464 | 0.1415 |

The within-athlete lag-7 term is near zero, so no seasonal term is added for e. The calendar series shows a modest lag-7 correlation; because the calendar share is under 4% of Var(Delta_hat), its effect on half-widths is small, but a weekly match cycle cannot be excluded for a club with a stronger calendar component.

### Club-level calendar supplement (outside `calibrate_from_dev_errors`)

| Team | Athletes | Days | Mean athletes/day | sigma_c^2 (team) |
|---|---:|---:|---:|---:|
| TeamA | 26 | 85 | 20.7 | 8.900e-05 |
| TeamB | 21 | 84 | 10.0 | 0.000e+00 |

Cross-team daily shock correlation -0.0115 (used clipped to [0,1]: 0.0). TeamB's estimate is truncated at zero by the method-of-moments leakage correction.

## 4. Reference half-width h_ref

| Method | h_ref |
|---|---:|
| Athlete bootstrap (1,000 draws, seed 1729) | 0.005911 |
| Week bootstrap (Mon-Sun weeks, 1,000 draws, seed 1729) | 0.002527 |
| Variance-component model at the reference design | 0.006352 |

Week vs athlete: -57.2%. Material disagreement (>25%): **YES**. The week bootstrap keeps every athlete in every draw, so it does not capture athlete heterogeneity, which is the dominant component here; it is therefore much narrower. In the decision rule the athlete interval is the binding one, and the week interval acts as an additional requirement.

## 5. Achievable 95% half-widths (absolute)

Fixed: completeness 0.7, attrition 0.1, imbalance CV 0.3, run-in 14 days; months x 30.4 days.

### Calibrated components as estimated (development layout: two SoccerMon teams pooled)

| Athletes | 3 months | 6 months | 9 months | 12 months |
|---:|---:|---:|---:|---:|
| 15 | 0.0107 | 0.0100 | 0.0098 | 0.0097 |
| 25 | 0.0083 | 0.0078 | 0.0076 | 0.0075 |
| 35 | 0.0071 | 0.0066 | 0.0064 | 0.0063 |
| 50 | 0.0060 | 0.0055 | 0.0054 | 0.0053 |
| 75 | 0.0049 | 0.0045 | 0.0044 | 0.0044 |

### Single club (club-level calendar shock = mean of the two team estimates)

| Athletes | 3 months | 6 months | 9 months | 12 months |
|---:|---:|---:|---:|---:|
| 15 | 0.0107 | 0.0100 | 0.0098 | 0.0097 |
| 25 | 0.0084 | 0.0078 | 0.0076 | 0.0075 |
| 35 | 0.0071 | 0.0066 | 0.0064 | 0.0064 |
| 50 | 0.0060 | 0.0056 | 0.0054 | 0.0053 |
| 75 | 0.0050 | 0.0046 | 0.0044 | 0.0044 |

### Two clubs, athletes split equally (independent club shocks; cross-team correlation clipped to [0,1])

| Athletes | 3 months | 6 months | 9 months | 12 months |
|---:|---:|---:|---:|---:|
| 15 | 0.0107 | 0.0100 | 0.0098 | 0.0097 |
| 25 | 0.0083 | 0.0077 | 0.0076 | 0.0075 |
| 35 | 0.0070 | 0.0066 | 0.0064 | 0.0063 |
| 50 | 0.0059 | 0.0055 | 0.0054 | 0.0053 |
| 75 | 0.0049 | 0.0045 | 0.0044 | 0.0043 |

### Single club, conservative (club-level calendar shock = larger team estimate)

| Athletes | 3 months | 6 months | 9 months | 12 months |
|---:|---:|---:|---:|---:|
| 15 | 0.0108 | 0.0101 | 0.0098 | 0.0097 |
| 25 | 0.0085 | 0.0079 | 0.0076 | 0.0076 |
| 35 | 0.0073 | 0.0067 | 0.0065 | 0.0064 |
| 50 | 0.0062 | 0.0057 | 0.0055 | 0.0054 |
| 75 | 0.0052 | 0.0047 | 0.0045 | 0.0044 |

## 6. Sensitivity (35 athletes, 6 months)

| Factor | Calibrated components as estimated | Single club | Two clubs, athletes split equally | Single club, conservative |
|---|---:|---:|---:|---:|
| base_N35_6mo | 0.0066 (+0.0%) | 0.0066 (+0.0%) | 0.0066 (+0.0%) | 0.0067 (+0.0%) |
| completeness_0.50 | 0.0067 (+2.2%) | 0.0067 (+2.2%) | 0.0067 (+2.2%) | 0.0068 (+2.2%) |
| completeness_0.85 | 0.0065 (-1.0%) | 0.0065 (-1.0%) | 0.0065 (-1.0%) | 0.0066 (-1.0%) |
| attrition_0.30 | 0.0066 (+0.9%) | 0.0067 (+0.9%) | 0.0066 (+0.9%) | 0.0067 (+0.9%) |
| imbalance_cv_0.8 | 0.0068 (+2.7%) | 0.0068 (+2.7%) | 0.0067 (+2.8%) | 0.0069 (+2.7%) |
| runin_42d | 0.0067 (+1.3%) | 0.0067 (+1.4%) | 0.0066 (+1.3%) | 0.0068 (+1.6%) |

## 7. Smallest athlete x month designs per candidate h (design scenarios; no h selected)

Minimum total athletes reaching each candidate h, base assumptions. Two-club totals are even, split equally. The calendar floor is the half-width with unlimited athletes at that duration.

### h1 = 0.006

| Months | Single club: athletes (achieved h) | Two clubs: total athletes / per club (achieved h) | Single club conservative: athletes (achieved h) | Calendar floor (single / two) |
|---:|---|---|---|---|
| 3 | 51 (0.0060) | 50 / 25 (0.0059) | 55 (0.0060) | 0.0016 / 0.0011 |
| 6 | 43 (0.0060) | 42 / 21 (0.0060) | 45 (0.0059) | 0.0011 / 0.0008 |
| 9 | 41 (0.0060) | 42 / 21 (0.0059) | 42 (0.0060) | 0.0008 / 0.0006 |
| 12 | 40 (0.0060) | 40 / 20 (0.0059) | 41 (0.0059) | 0.0007 / 0.0005 |
| 18 | 39 (0.0060) | 40 / 20 (0.0059) | 39 (0.0060) | 0.0006 / 0.0004 |
| 24 | 38 (0.0060) | 38 / 19 (0.0060) | 39 (0.0059) | 0.0005 / 0.0004 |

### h2 = 0.009

| Months | Single club: athletes (achieved h) | Two clubs: total athletes / per club (achieved h) | Single club conservative: athletes (achieved h) | Calendar floor (single / two) |
|---:|---|---|---|---|
| 3 | 22 (0.0089) | 22 / 11 (0.0088) | 23 (0.0089) | 0.0016 / 0.0011 |
| 6 | 19 (0.0089) | 20 / 10 (0.0087) | 19 (0.0090) | 0.0011 / 0.0008 |
| 9 | 18 (0.0089) | 18 / 9 (0.0089) | 18 (0.0090) | 0.0008 / 0.0006 |
| 12 | 18 (0.0089) | 18 / 9 (0.0088) | 18 (0.0089) | 0.0007 / 0.0005 |
| 18 | 18 (0.0088) | 18 / 9 (0.0087) | 18 (0.0088) | 0.0006 / 0.0004 |
| 24 | 17 (0.0089) | 18 / 9 (0.0087) | 17 (0.0090) | 0.0005 / 0.0004 |

### h3 = 0.012

| Months | Single club: athletes (achieved h) | Two clubs: total athletes / per club (achieved h) | Single club conservative: athletes (achieved h) | Calendar floor (single / two) |
|---:|---|---|---|---|
| 3 | 12 (0.0120) | 12 / 6 (0.0119) | 13 (0.0116) | 0.0016 / 0.0011 |
| 6 | 11 (0.0117) | 12 / 6 (0.0112) | 11 (0.0117) | 0.0011 / 0.0008 |
| 9 | 10 (0.0120) | 10 / 5 (0.0120) | 11 (0.0115) | 0.0008 / 0.0006 |
| 12 | 10 (0.0118) | 10 / 5 (0.0118) | 10 (0.0119) | 0.0007 / 0.0005 |
| 18 | 10 (0.0117) | 10 / 5 (0.0117) | 10 (0.0117) | 0.0006 / 0.0004 |
| 24 | 10 (0.0117) | 10 / 5 (0.0117) | 10 (0.0117) | 0.0005 / 0.0004 |

Caveats: (1) tau^2 comes from a validation period that was used repeatedly for selection and covers 47 athletes of one league; heterogeneity in a new population may be larger, which would raise every half-width roughly in proportion to sqrt(tau^2). (2) Designs with fewer than about 20 athletes rely on the normal approximation and on a percentile athlete bootstrap with few clusters; their real coverage is less certain. (3) The proposed 14-eligible-target athlete minimum is not modelled here; it is easily met at the durations shown but affects very short designs.

## 8. Effect-size sensitivity: P(upper 95% bound < 0)

Every row is a **design scenario only**: not an expected or predicted effect, not derived as a forecast of the confirmation result, and never a reason to tune the model. Normal approximation.

| True Delta (design scenario only) | h = 0.004 | h = 0.006 | h = 0.008 | h = 0.009 | h = 0.012 | h = 0.015 |
|---|---:|---:|---:|---:|---:|---:|
| +0.0000 (design scenario only) | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| -0.0030 (design scenario only) | 0.312 | 0.164 | 0.110 | 0.096 | 0.071 | 0.058 |
| -0.0059 (design scenario only) | 0.824 | 0.487 | 0.303 | 0.250 | 0.160 | 0.117 |
| -0.0089 (design scenario only) | 0.992 | 0.828 | 0.587 | 0.491 | 0.306 | 0.213 |
| -0.0178 (design scenario only) | 1.000 | 1.000 | 0.992 | 0.972 | 0.828 | 0.643 |

True |Delta| detectable with 80% probability at each h: h=0.004: 0.0057, h=0.006: 0.0086, h=0.008: 0.0114, h=0.009: 0.0129, h=0.012: 0.0172, h=0.015: 0.0214.

The zero row is the one-sided false-confirmation rate (2.5%).

