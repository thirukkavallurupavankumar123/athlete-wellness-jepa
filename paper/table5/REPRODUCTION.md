# Table 5 reproduction gates (paper DECISIONS 8)

Every gate value, the observed maximum absolute difference and PASS/FAIL. Full-precision values.

## SoccerMon (step 1b): deterministic members vs committed per-quarter per-answer scores

Tolerance 1e-12. Data: devdata, cutoff 2021-10-01, latest date 2021-09-30.

| Quarter | Member | max abs diff | PASS/FAIL |
|---|---|---|---|
| 2020-Q4 | med3 | 0.000e+00 | PASS |
| 2020-Q4 | med7 | 0.000e+00 | PASS |
| 2020-Q4 | med14 | 0.000e+00 | PASS |
| 2020-Q4 | med28 | 0.000e+00 | PASS |
| 2020-Q4 | ewm3 | 0.000e+00 | PASS |
| 2020-Q4 | ewm7 | 0.000e+00 | PASS |
| 2020-Q4 | ewm14 | 0.000e+00 | PASS |
| 2021-Q1 | med3 | 0.000e+00 | PASS |
| 2021-Q1 | med7 | 0.000e+00 | PASS |
| 2021-Q1 | med14 | 0.000e+00 | PASS |
| 2021-Q1 | med28 | 0.000e+00 | PASS |
| 2021-Q1 | ewm3 | 0.000e+00 | PASS |
| 2021-Q1 | ewm7 | 0.000e+00 | PASS |
| 2021-Q1 | ewm14 | 0.000e+00 | PASS |
| 2021-Q2 | med3 | 0.000e+00 | PASS |
| 2021-Q2 | med7 | 0.000e+00 | PASS |
| 2021-Q2 | med14 | 0.000e+00 | PASS |
| 2021-Q2 | med28 | 0.000e+00 | PASS |
| 2021-Q2 | ewm3 | 0.000e+00 | PASS |
| 2021-Q2 | ewm7 | 0.000e+00 | PASS |
| 2021-Q2 | ewm14 | 0.000e+00 | PASS |
| 2021-Q3 | med3 | 0.000e+00 | PASS |
| 2021-Q3 | med7 | 0.000e+00 | PASS |
| 2021-Q3 | med14 | 0.000e+00 | PASS |
| 2021-Q3 | med28 | 0.000e+00 | PASS |
| 2021-Q3 | ewm3 | 0.000e+00 | PASS |
| 2021-Q3 | ewm7 | 0.000e+00 | PASS |
| 2021-Q3 | ewm14 | 0.000e+00 | PASS |

Additional checks (reported): SD history 14 vs 28 max abs diff 2020-Q4 0.0e+00, 2021-Q1 0.0e+00, 2021-Q2 0.0e+00, 2021-Q3 0.0e+00; conversion check (per_answer × SD vs raw-unit recomputation) max 1.11e-16; supplementary V2 vs stage-RI D0 per-answer max 0.0e+00; med7 vs stage-RI median per-answer max 0.0e+00.

## PMData (step 1c): re-run of the pinned code

Gate: pinned protocol (PMData commit a7b24ee; supplementary amendment 2, commit 803b509), 11 supplementary code files, 9 PMData code files, 7 wheels and 11 FINAL files: all SHA-256s equal PINS.md. Zip SHA-256 1a97dda9c86c943a88d904c1767c75ca73b87eb0c27c3296fa36bfe07c464fe7, 24864681 bytes, 237 members equal. Pinned unit checks: 6 passed in 7.37s. Participants: 16.

| Arm | Reference | Tolerance | max abs diff, per-seed pooled (primary, secondary; one value = max of both) | max abs diff, per-answer pooled | PASS/FAIL |
|---|---|---|---|---|---|
| V2 = M0 (pm_v2) | paper/results/pmdata A-R1 M0 pooled per_seed | 1e-12 | 1.110e-16, 1.110e-16 | — | PASS |
| wellness-only (pm_v2) | supp pmdata WO pooled per_seed | 1e-12 | 0.000e+00, 0.000e+00 | — | PASS |
| V2 | paper/results/supp_baselines pmdata scores.V2.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| WO | paper/results/supp_baselines pmdata scores.WO.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| LGBM | paper/results/supp_baselines pmdata scores.LGBM.pooled | 1e-09 | 0.000e+00 | 0.000e+00 | PASS |
| EN | paper/results/supp_baselines pmdata scores.EN.pooled | 1e-09 | 0.000e+00 | 0.000e+00 | PASS |
| BPB | paper/results/supp_baselines pmdata scores.BPB.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| median | paper/results/pmdata A-R1 median pooled (and supp med7 per_answer) | 1e-12 | 1.110e-16 | 0.000e+00 | PASS |
| med3 (reported, not a gate) | paper/results/supp_baselines pmdata scores.med3.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| med7 (reported, not a gate) | paper/results/supp_baselines pmdata scores.med7.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| med14 (reported, not a gate) | paper/results/supp_baselines pmdata scores.med14.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| med28 (reported, not a gate) | paper/results/supp_baselines pmdata scores.med28.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| ewm3 (reported, not a gate) | paper/results/supp_baselines pmdata scores.ewm3.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| ewm7 (reported, not a gate) | paper/results/supp_baselines pmdata scores.ewm7.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |
| ewm14 (reported, not a gate) | paper/results/supp_baselines pmdata scores.ewm14.pooled | 1e-12 | 0.000e+00 | 0.000e+00 | PASS |

7-day median forecasts identical to member med7: True.

The unpacked PMData copy and every per-window forecast file were deleted after the step (CC BY-NC 4.0); only these aggregates are committed.
