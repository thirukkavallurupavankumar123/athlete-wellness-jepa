# Supplement S3b. Reproduction checks and leakage guard

| Study | Check | Tolerance / rule | Observed | Result |
|---|---|---|---|---|
| SUPP_BASELINES stage 1 | V2-INC (12 fits) per-seed vs stage RI | 1e-12 | 0.0e+00 | PASS |
| SUPP_BASELINES stage 1 | PMData M0 (9 fits) per-seed vs PMDATA run | 1e-12 | 1.1e-16 | PASS |
| SUPP_BASELINES leakage test | future sentinels (≥ day u) on 7 folds | all unchanged | 1,400/1,400 unchanged | PASS |
| SUPP_BASELINES leakage test | positive control (day u−1 perturbed) | all changed | SoccerMon 2020-Q4 200/200; SoccerMon 2021-Q1 200/200; SoccerMon 2021-Q2 200/200; SoccerMon 2021-Q3 200/200; PMData A-Jan 200/200; PMData A-Feb 200/200; PMData A-Mar 200/200 | PASS |
| Table 5 step 1b | deterministic members, per-quarter per-answer | 1e-12 | 0.0e+00 | PASS |
| Table 5 step 1c | PMData re-run (M0, WO, median, BPB, EN, LightGBM) | 1e-12 / 1e-9 | 1.1e-16 | PASS |

The leakage test shows that the features of the targets tested do not change when every later calendar row is overwritten; it does not prove the design leak-free.
