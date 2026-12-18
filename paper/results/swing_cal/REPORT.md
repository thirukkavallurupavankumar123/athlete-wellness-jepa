# SWING_CAL: swing-day flagging and calibration of V2-INC (SoccerMon development quarters)

Protocol `paper/protocols/SWING_CAL_PROTOCOL.md` pinned at commit `76b80077ffa7435c0b498308acba1a2c2fd80571`. One run; everything fixed in advance. Development quarters 2020-Q4..2021-Q3 only (date guard in force). Aggregates only; no athlete IDs.

**Configurations:** 0 new trained models (V2-INC regenerated as locked: 12 fits, 4 quarters × seeds 0/1/2); (a) 1 swing label × 2 pre-specified scores (S1 = V2's predicted |forecast − 7-day median|, S2 = athlete 7-day SD); (b) 1 split-conformal procedure at 2 levels (80%, 90%). Nothing else was computed.

**Reproduction gate: passed.** Per-seed primary and secondary scores equal stage RI's D0 (max |diff| 0.0e+00 / 0.0e+00); means 0.4722 / 0.7204 = FINAL 0.4722 / 0.7204. FINAL §7 code pin matched.

9733 evaluation windows, 50 athletes. CIs: paired athlete bootstrap, 2,000 draws, seed 1729 (one multiplicity matrix over the union of athletes).

## (a) Swing-day flagging

Swing = |answer − athlete's 7-day median| strictly above the 2/3 quantile of the same quantity over the quarter's training windows. Cells with < 5% (or > 95%) swings are reported but excluded from pooled means.

### Primary: within-athlete AUROC (when, not who)

| Score | Pooled | 95% CI | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---:|---|---:|---:|---:|---:|
| S1: V2 predicted departure | 0.5680 | [0.5544, 0.5802] | 0.5646 | 0.5684 | 0.5507 | 0.5884 |
| S2: 7-day SD | 0.5691 | [0.5572, 0.5813] | 0.5624 | 0.5778 | 0.5661 | 0.5702 |
| **A1: S1 − S2** | **-0.0011** | [-0.0147, 0.0126] | +0.0022 | -0.0094 | -0.0154 | +0.0181 |

**A1 verdict: inconclusive.** Quarters with Δ > 0: 2/4. Per-seed pooled Δ: +0.0003, -0.0079, +0.0043. S1 per-seed pooled AUROC: 0.5694, 0.5612, 0.5734.
Better than chance within athletes (CI lower > 0.5): S1 True, S2 True.

Per-quarter Δ CIs: 2020-Q4 [-0.0256, 0.0282]; 2021-Q1 [-0.0286, 0.0096]; 2021-Q2 [-0.0457, 0.0143]; 2021-Q3 [-0.0021, 0.0373]

Per answer (within-athlete, mean over included quarters):

| Answer | S1 | S2 | Δ | Δ 95% CI | quarters used |
|---|---:|---:|---:|---|---:|
| readiness | 0.6367 | 0.5531 | 0.0836 | [0.0493, 0.1165] | 4 |
| fatigue | 0.5779 | 0.5914 | -0.0135 | [-0.0419, 0.0136] | 4 |
| sleep_duration | 0.5542 | 0.5146 | 0.0396 | [0.0180, 0.0611] | 4 |
| sleep_quality | 0.5536 | 0.5216 | 0.0320 | [-0.0003, 0.0670] | 4 |
| stress | 0.5423 | 0.6129 | -0.0706 | [-0.1027, -0.0392] | 4 |
| soreness | n/a | n/a | n/a | n/a | 0 |
| mood | 0.5434 | 0.6211 | -0.0777 | [-0.1024, -0.0539] | 4 |

Swing share, eligible athletes (≥ 5 swing and ≥ 5 non-swing targets) and inclusion per quarter × answer:

| Quarter | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---|---|---|---|---|---|---|
| 2020-Q4 | 14.4%, 20 ath | 29.9%, 28 ath | 34.2%, 28 ath | 5.4%, 10 ath | 21.8%, 19 ath | 4.6%, 7 ath (excluded) | 22.2%, 19 ath |
| 2021-Q1 | 11.4%, 20 ath | 32.2%, 32 ath | 30.2%, 34 ath | 30.6%, 32 ath | 20.9%, 20 ath | 3.8%, 9 ath (excluded) | 21.6%, 23 ath |
| 2021-Q2 | 11.8%, 20 ath | 32.5%, 29 ath | 25.6%, 33 ath | 26.9%, 35 ath | 17.0%, 21 ath | 2.9%, 5 ath (excluded) | 17.6%, 23 ath |
| 2021-Q3 | 14.3%, 29 ath | 34.0%, 38 ath | 31.1%, 41 ath | 35.2%, 40 ath | 15.8%, 23 ath | 3.5%, 7 ath (excluded) | 17.0%, 28 ath |

### Secondary: pooled AUROC (mixes who and when; does not decide)

Mean over answers: S1 0.6650 [0.6404, 0.6861], S2 0.7290 [0.7047, 0.7491], Δ -0.0640 [-0.0739, -0.0514]. Micro (all pairs stacked): S1 0.6771, S2 0.7385, Δ CI [-0.0717, -0.0494].

| Answer | S1 | S1 CI | S2 | S2 CI | Δ | Δ CI |
|---|---:|---|---:|---|---:|---|
| readiness | 0.6755 | [0.6434, 0.7083] | 0.7197 | [0.6807, 0.7512] | -0.0442 | [-0.0865, 0.0016] |
| fatigue | 0.6873 | [0.6399, 0.7249] | 0.7393 | [0.6969, 0.7685] | -0.0521 | [-0.0713, -0.0301] |
| sleep_duration | 0.6035 | [0.5791, 0.6296] | 0.6521 | [0.6121, 0.6885] | -0.0485 | [-0.0744, -0.0208] |
| sleep_quality | 0.6409 | [0.6033, 0.6712] | 0.6900 | [0.6482, 0.7264] | -0.0491 | [-0.0701, -0.0243] |
| stress | 0.7002 | [0.6668, 0.7293] | 0.7978 | [0.7682, 0.8222] | -0.0977 | [-0.1170, -0.0766] |
| mood | 0.6825 | [0.6473, 0.7114] | 0.7751 | [0.7435, 0.8016] | -0.0925 | [-0.1143, -0.0719] |

## (b) Calibration: split-conformal intervals

Interval per answer = unrounded V2-INC forecast ± the conformal quantile of absolute residuals of the selection pipeline's inner-slice predictions (S−49..S−8; selection encoder trained on targets ≤ S−57, readout stopped and blended on that slice); coverage judged against the observed answer. Each seed separately, then averaged.

### 80% intervals

- Window-level coverage (pooled): **0.8081** [0.7777, 0.8364] → **calibrated**.
- Equal-athlete coverage: 0.7929 [0.7650, 0.8190].
- Per quarter (window-level / equal-athlete; calibration windows): 2020-Q4 0.802 / 0.797 (1114); 2021-Q1 0.828 / 0.823 (759); 2021-Q2 0.823 / 0.809 (1278); 2021-Q3 0.782 / 0.766 (1110)
- Across athletes (≥ 10 windows, n = 50): min 0.526, p10 0.664, p25 0.713, median 0.802, p75 0.874, p90 0.915; share below nominal − 10 pts 20.0% → not heterogeneous by the 20% rule.

| Answer | coverage | width (raw) | width (SD) | athletes below nominal − 10 pts |
|---|---:|---:|---:|---:|
| readiness | 0.803 | 2.10 | 1.48 | 24.0% |
| fatigue | 0.804 | 1.29 | 2.10 | 18.0% |
| sleep_duration | 0.803 | 1.93 | 1.96 | 18.0% |
| sleep_quality | 0.801 | 1.56 | 2.18 | 28.0% |
| stress | 0.829 | 1.00 | 1.58 | 24.0% |
| soreness | 0.799 | 1.40 | 1.93 | 20.0% |
| mood | 0.819 | 0.97 | 1.60 | 30.0% |

### 90% intervals

- Window-level coverage (pooled): **0.9077** [0.8894, 0.9244] → **calibrated**.
- Equal-athlete coverage: 0.8973 [0.8792, 0.9141].
- Per quarter (window-level / equal-athlete; calibration windows): 2020-Q4 0.901 / 0.896 (1114); 2021-Q1 0.928 / 0.922 (759); 2021-Q2 0.916 / 0.904 (1278); 2021-Q3 0.887 / 0.874 (1110)
- Across athletes (≥ 10 windows, n = 50): min 0.682, p10 0.811, p25 0.864, median 0.904, p75 0.946, p90 0.967; share below nominal − 10 pts 6.0% → not heterogeneous by the 20% rule.

| Answer | coverage | width (raw) | width (SD) | athletes below nominal − 10 pts |
|---|---:|---:|---:|---:|
| readiness | 0.901 | 2.98 | 2.10 | 20.0% |
| fatigue | 0.906 | 1.73 | 2.81 | 10.0% |
| sleep_duration | 0.898 | 2.80 | 2.84 | 12.0% |
| sleep_quality | 0.906 | 2.06 | 2.89 | 16.0% |
| stress | 0.923 | 1.72 | 2.71 | 10.0% |
| soreness | 0.906 | 1.88 | 2.58 | 14.0% |
| mood | 0.914 | 1.66 | 2.74 | 10.0% |

## Guards and integrity

- Gate: protocol SHA-256, 6 code SHA-256s (PINS.md) and the 11 FINAL §7 file hashes matched.
- Pre-fit checks (pytest `paper/swing_cal/tests`): 10 passed in 0.29s.
- Reproduction: 4/4 quarters per-seed identical (≤ 1e-12); FINAL means reproduced.
- Data: latest date read 2021-09-30; devdata cutoff 2021-10-01 (unchanged); no Q4 or test data.
- Limitations stated in the protocol: the calibration model is weaker than the evaluated model (fewer training targets: conservative), and its readout stop epoch and blend were chosen on the same inner slice (slightly optimistic); development quarters were used for V2's selection.
