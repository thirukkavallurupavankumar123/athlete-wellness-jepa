# Q4_LOCAL: retrospective 2021-Q4 scoring of the final V2

**RETROSPECTIVE.** 2021-Q4 (targets 2021-10-08..2021-12-31) is the V0 test period; it was seen for V0 and for V1. Nothing here is confirmatory; nothing was chosen on it. Protocol `v2/protocols/Q4_LOCAL.md`; model `v2/protocols/FINAL.md` (locked). Training targets ≤ 2021-09-30; 7-day purge; inner slice and readout as FINAL.md. Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Paired whole-athlete bootstrap 95% CIs (2,000 draws, seed 1729).

Windows 1671, athletes 45.

## Checks

- gate: passed True
- data_equivalence: passed True
- counts: passed True
- reproduction_2021Q3_seed0: passed True
- guard_denied: 0

## Scores

| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |
|---|---:|---|---:|---:|---|
| V2-INC (final V2) | **0.497452** | 0.496927, 0.497059, 0.498370 | 0.559798 | 0.747627 | 0.747356, 0.747667, 0.747858 |
| V1 final | **0.508799** | 0.506400, 0.509801, 0.510196 | 0.563907 | 0.753235 | 0.753705, 0.751829, 0.754170 |
| 7-day median | **0.551863** | 0.551863 | 0.548496 | 0.838160 | 0.838160 |
| 7-day mean | **0.558753** | 0.558753 | 0.592936 | 0.800678 | 0.800678 |

## Contrasts (retrospective; Δ = first − second, negative favours the first)

| Contrast | metric | Δ | 95% CI |
|---|---|---:|---|
| V2-INC - V1 final | primary | -0.0113 | [-0.0180, -0.0052] |
| V2-INC - V1 final | secondary | -0.0056 | [-0.0106, -0.0007] |
| V2-INC - 7-day median | primary | -0.0544 | [-0.0800, -0.0318] |
| V2-INC - 7-day median | secondary (median not RMSE-optimal) | -0.0905 | [-0.1148, -0.0669] |
| V1 final - 7-day median | primary | -0.0431 | [-0.0655, -0.0226] |
| V1 final - 7-day median | secondary (median not RMSE-optimal) | -0.0849 | [-0.1077, -0.0624] |

Representation-level (CI excludes 0 in the same direction on both metrics):

- V2-INC - V1 final: yes (favours first)
- V2-INC - 7-day median: yes (favours first) — secondary vs median: median is not RMSE-optimal
- V1 final - 7-day median: yes (favours first) — secondary vs median: median is not RMSE-optimal

## Per-target primary

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2-INC (final V2) | 0.5261 | 0.5288 | 0.7709 | 0.5485 | 0.3044 | 0.4642 | 0.3393 |
| V1 final | 0.5366 | 0.5477 | 0.7773 | 0.5673 | 0.3044 | 0.4889 | 0.3393 |
| 7-day median | 0.5732 | 0.6956 | 0.7908 | 0.6311 | 0.3054 | 0.5320 | 0.3349 |
| 7-day mean | 0.5865 | 0.6855 | 0.8421 | 0.6263 | 0.3044 | 0.5272 | 0.3393 |

## Per-target secondary

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2-INC (final V2) | 0.7360 | 0.8358 | 1.0572 | 0.8153 | 0.5123 | 0.7170 | 0.5597 |
| V1 final | 0.7394 | 0.8447 | 1.0666 | 0.8268 | 0.5123 | 0.7233 | 0.5597 |
| 7-day median | 0.8295 | 0.9944 | 1.1378 | 0.9439 | 0.5389 | 0.8462 | 0.5764 |
| 7-day mean | 0.7995 | 0.9219 | 1.1310 | 0.8845 | 0.5123 | 0.7958 | 0.5597 |

## Within-athlete SD ratio (unrounded)

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2-INC (final V2) | 0.4556 | 0.3135 | 0.2332 | 0.2125 | 0.5525 | 0.4171 | 0.5471 |
| V1 final | 0.5059 | 0.3233 | 0.2645 | 0.2430 | 0.5525 | 0.4430 | 0.5471 |
| 7-day median | 0.6542 | 0.6665 | 0.4659 | 0.6284 | 0.6564 | 0.7234 | 0.6409 |
| 7-day mean | 0.5841 | 0.5107 | 0.4470 | 0.4634 | 0.5525 | 0.5573 | 0.5471 |

## Athlete-bias share of MSE (unrounded)

| Arm | bias share |
|---|---:|
| V2-INC (final V2) | 8.85% |
| V1 final | 8.18% |
| 7-day median | 6.59% |
| 7-day mean | 4.96% |

## Swing vs stable (rounded)

**sd_rule**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| V2-INC (final V2) | 0.2333 | 37.2% | 1.3768 | 62.8% |
| V1 final | 0.2339 | 36.6% | 1.4221 | 63.4% |
| 7-day median | 0.2053 | 31.2% | 1.6764 | 68.8% |
| 7-day mean | 0.2124 | 32.2% | 1.6802 | 67.8% |

**tercile_rule**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| V2-INC (final V2) | 0.0766 | 5.2% | 0.2899 | 16.3% | 1.1471 | 78.5% |
| V1 final | 0.0705 | 4.6% | 0.2968 | 16.1% | 1.1845 | 79.3% |
| 7-day median | 0.0238 | 1.5% | 0.2263 | 12.9% | 1.3811 | 85.6% |
| 7-day mean | 0.0152 | 1.1% | 0.2463 | 12.8% | 1.4036 | 86.1% |

**v1_window_rule**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| V2-INC (final V2) | 0.1800 | 12.2% | 0.4166 | 28.4% | 0.8409 | 59.5% |
| V1 final | 0.1847 | 12.1% | 0.4173 | 28.1% | 0.8638 | 59.8% |
| 7-day median | 0.1618 | 10.2% | 0.4284 | 27.5% | 0.9887 | 62.3% |
| 7-day mean | 0.1694 | 10.7% | 0.4442 | 28.4% | 0.9795 | 61.0% |

## Selection record

| Arm | best epoch per seed | readout stop | blend weights (seed 0) |
|---|---|---|---|
| V2-INC (final V2) | 10, 10, 15 | 17, 27, 19 | [0.2, 0.0, 0.1, 0.0, 1.0, 0.1, 1.0] |
| V1 final | 10, 5, 15 | 8, 27, 22 | [0.3, 0.0, 0.0, 0.1, 1.0, 0.3, 1.0] |
