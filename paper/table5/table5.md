# Table 5. Forecast errors in questionnaire units

Label: pinned after freeze · reproduction; supplementary, descriptive · same folds, seeds and data as the committed runs (paper DECISIONS 8). SoccerMon: mean over the four development quarters 2020-Q4..2021-Q3 (V2 = V2-INC). PMData: fold A (Jan-Mar), rule R1, pooled over months (V2 = M0, the V2 recipe refitted). Seeds 0/1/2 scored separately, then averaged.

Points differences are descriptive: no confidence intervals, labels, verdicts or ranking. Negative = V2 lower error. The relative change is 100 × (V2 / 7-day median − 1) from the standardised scores (model error / reference error − 1; negative = V2 lower error).

## Rounded MAE (main block)

| Answer | Dataset | Unit | 7-day median | V2 | V2 - 7-day median | V2 - BPB | V2 - EN | V2 - wellness-only | Relative change vs 7-day median (%) |
|---|---|---|---|---|---|---|---|---|---|
| Readiness | SoccerMon | points (1-10) | 0.695 | 0.644 | -0.050 | -0.024 | +0.008 | -0.034 | -7.2 |
| Readiness | PMData | points (0-10; 0 = missing under R1) | 0.921 | 0.896 | -0.025 | +0.025 | -0.037 | -0.001 | -2.8 |
| Fatigue | SoccerMon | points (1-5) | 0.339 | 0.307 | -0.032 | -0.018 | -0.001 | -0.010 | -9.4 |
| Fatigue | PMData | points (1-5) | 0.441 | 0.425 | -0.016 | +0.012 | +0.005 | +0.008 | -3.8 |
| Sleep duration | SoccerMon | hours (grid 1/12 h) | 0.636 h (38.1 min) | 0.640 h (38.4 min) | +0.005 h (+0.3 min) | +0.035 h (+2.1 min) | +0.012 h (+0.7 min) | +0.001 h (+0.1 min) | +0.7 |
| Sleep duration | PMData | hours (whole hours) | 0.806 h (48.4 min) | 0.781 h (46.9 min) | -0.025 h (-1.5 min) | +0.048 h (+2.9 min) | +0.018 h (+1.1 min) | +0.009 h (+0.5 min) | -3.2 |
| Sleep quality | SoccerMon | points (1-5) | 0.383 | 0.366 | -0.017 | +0.009 | +0.009 | -0.003 | -4.5 |
| Sleep quality | PMData | points (1-5) | 0.491 | 0.474 | -0.017 | +0.010 | -0.002 | -0.002 | -3.5 |
| Stress | SoccerMon | points (1-5) | 0.200 | 0.198 | -0.002 | +0.005 | +0.012 | +0.001 | -1.2 |
| Stress | PMData | points (1-5) | 0.415 | 0.378 | -0.037 | +0.010 | +0.001 | +0.001 | -8.9 |
| Soreness | SoccerMon | points (1-5) | 0.404 | 0.381 | -0.023 | +0.008 | +0.014 | -0.014 | -5.7 |
| Soreness | PMData | points (1-5) | 0.347 | 0.317 | -0.030 | -0.009 | +0.017 | +0.000 | -8.7 |
| Mood | SoccerMon | points (1-5) | 0.216 | 0.214 | -0.002 | +0.005 | +0.012 | +0.004 | -1.0 |
| Mood | PMData | points (1-5) | 0.293 | 0.300 | +0.007 | +0.025 | +0.056 | +0.003 | +2.3 |
| all answers (standardised composite) | SoccerMon | SD units | — | — | — | — | — | — | -4.2 |
| all answers (standardised composite) | PMData | SD units | — | — | — | — | — | — | -4.3 |

## RMSE (unrounded)

| Answer | Dataset | Unit | 7-day median | V2 | V2 - 7-day median | V2 - BPB | V2 - EN | V2 - wellness-only | Relative change vs 7-day median (%) |
|---|---|---|---|---|---|---|---|---|---|
| Readiness | SoccerMon | points (1-10) | 1.033 | 0.920 | -0.113 | not available | not available | not available | not available |
| Readiness | PMData | points (0-10; 0 = missing under R1) | 1.241 | 1.172 | -0.069 | +0.009 | -0.033 | +0.002 | not available |
| Fatigue | SoccerMon | points (1-5) | 0.552 | 0.479 | -0.073 | not available | not available | not available | not available |
| Fatigue | PMData | points (1-5) | 0.661 | 0.597 | -0.064 | -0.014 | -0.002 | +0.004 | not available |
| Sleep duration | SoccerMon | hours (grid 1/12 h) | 0.913 h (54.8 min) | 0.860 h (51.6 min) | -0.053 h (-3.2 min) | not available | not available | not available | not available |
| Sleep duration | PMData | hours (whole hours) | 1.146 h (68.8 min) | 1.092 h (65.5 min) | -0.054 h (-3.3 min) | +0.025 h (+1.5 min) | +0.027 h (+1.6 min) | +0.002 h (+0.1 min) | not available |
| Sleep quality | SoccerMon | points (1-5) | 0.612 | 0.563 | -0.049 | not available | not available | not available | not available |
| Sleep quality | PMData | points (1-5) | 0.706 | 0.645 | -0.061 | -0.019 | -0.004 | +0.002 | not available |
| Stress | SoccerMon | points (1-5) | 0.370 | 0.356 | -0.014 | not available | not available | not available | not available |
| Stress | PMData | points (1-5) | 0.636 | 0.566 | -0.069 | +0.009 | +0.010 | +0.004 | not available |
| Soreness | SoccerMon | points (1-5) | 0.630 | 0.557 | -0.073 | not available | not available | not available | not available |
| Soreness | PMData | points (1-5) | 0.573 | 0.504 | -0.069 | -0.012 | +0.007 | -0.001 | not available |
| Mood | SoccerMon | points (1-5) | 0.398 | 0.379 | -0.019 | not available | not available | not available | not available |
| Mood | PMData | points (1-5) | 0.515 | 0.485 | -0.030 | -0.016 | +0.015 | +0.002 | not available |
| all answers (standardised composite) | SoccerMon | SD units | — | — | — | — | — | — | -8.6 |
| all answers (standardised composite) | PMData | SD units | — | — | — | — | — | — | -8.4 |

The 7-day median is not the optimal point forecast under squared-error loss, so RMSE improvements against it are not improvements against an RMSE-optimal baseline.

Not available: SoccerMon RMSE in points for BPB, Elastic Net and wellness-only, because per-quarter per-answer RMSE is committed only for stage-RI arms (V2-INC = D0, 7-day median, V1 final; `v2/results/ri/results.json quarters.<q>.arms.<arm>.secondary_per_variable`). Per-answer relative change for RMSE is not given: standardised per-answer RMSE is not committed for the PMData arms.

Sleep duration: hours, minutes in brackets. Readiness 0 counts as missing under PMData rule R1.

Derivation of every cell: `paper/table5/DERIVATION.md`. Gates: `paper/table5/REPRODUCTION.md`.
