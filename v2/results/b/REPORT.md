# Stage B: personal-baseline inputs on V2-T14

Protocol `v2/protocols/B.md` with amendments C1–C3 (sha256 `d8beea464cab40c0…`). Development data only (≤ 2021-09-30). Guard denials: 0. Equal-athlete standardized MAE, primary population, seeds 0/1/2 scored separately and averaged. Configurations: 3 arms in stage B (2 new; B0 = stage-T T-14); running total **8/15**. Nothing chosen on evaluation data.

## Outcome

- **Stage B is null.** null: B* = B0; no confirmatory test; V2-T14 remains incumbent. All evaluation contrasts below are descriptive.
- Incumbent after stage B: **V2-T14**.

## 1. Checks (§4): reference = cached stage-T T-14 fit, 2020-Q4, seed 0

| Fit | predictions identical | max prediction diff | selection identical | encoder history identical | pass |
|---|---|---:|---|---|---|
| B0 retrained | True | 0 | True | True | True |
| B1, projection frozen at 0 | True | 0 | True | True | True |
| B2, projection frozen at 0 | True | 0 | True | True | True |

## 2. Selection on the inner slice (§5)

Inner score: seed mean per quarter, then mean over quarters. Move to a more complex arm only if lower by ≥ 0.002.

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.532171 | 0.575315 | 0.496894 | 0.486353 | 0.522683 |
| B1 window baseline → context | 0.532285 | 0.576108 | 0.496361 | 0.484532 | 0.522321 |
| B2 daily deviations → days | 0.531903 | 0.574983 | 0.495972 | 0.483843 | 0.521675 |
- B1 vs current B0: inner gain +0.00036 → rejected
- B2 vs current B0: inner gain +0.00101 → rejected
- **B\* = B0**. null: B* = B0; no confirmatory test; V2-T14 remains incumbent.

## 3. Evaluation scores

| Arm | params | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean | per seed (mean over quarters) |
|---|---:|---:|---:|---:|---:|---:|---|
| B0 = V2-T14 (incumbent) | 73,351 | 0.544265 | 0.532253 | 0.497908 | 0.552978 | **0.531851** | 0.531133, 0.533296, 0.531123 |
| B1 window baseline → context | 75,335 | 0.544766 | 0.530506 | 0.499306 | 0.552885 | **0.531866** | 0.531121, 0.531890, 0.532587 |
| B2 daily deviations → days | 73,991 | 0.544377 | 0.530981 | 0.495631 | 0.551213 | **0.530550** | 0.529695, 0.531773, 0.530184 |
| V1 final (R0) | 73,351 | 0.548800 | 0.535891 | 0.500411 | 0.558843 | **0.535987** | 0.536535, 0.535650, 0.535774 |
| 7-day mean | – | 0.560879 | 0.527009 | 0.503171 | 0.571877 | **0.540734** | 0.540734 |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---:|---|---:|---|
| B1 - V2-T14 | +0.0005 [-0.0031, +0.0051] | -0.0017 [-0.0076, +0.0062] | +0.0014 [-0.0011, +0.0040] | -0.0001 [-0.0031, +0.0029] | +0.0000 | [-0.0020, +0.0028] | 2/4 | descriptive |
| B2 - V2-T14 | +0.0001 [-0.0011, +0.0013] | -0.0013 [-0.0029, +0.0009] | -0.0023 [-0.0035, -0.0011] | -0.0018 [-0.0030, -0.0005] | -0.0013 | [-0.0021, -0.0004] | 3/4 | descriptive |
| B2 - B1 | -0.0004 [-0.0045, +0.0028] | +0.0005 [-0.0060, +0.0055] | -0.0037 [-0.0068, -0.0009] | -0.0017 [-0.0041, +0.0007] | -0.0013 | [-0.0036, +0.0005] | 3/4 | descriptive |
| B1 - V1 final | -0.0040 [-0.0070, -0.0006] | -0.0054 [-0.0105, +0.0015] | -0.0011 [-0.0036, +0.0014] | -0.0060 [-0.0103, -0.0017] | -0.0041 | [-0.0063, -0.0015] | 4/4 | descriptive |
| B2 - V1 final | -0.0044 [-0.0068, -0.0020] | -0.0049 [-0.0092, -0.0012] | -0.0048 [-0.0070, -0.0026] | -0.0076 [-0.0113, -0.0039] | -0.0054 | [-0.0071, -0.0036] | 4/4 | descriptive |
| B1 - 7-day mean | -0.0161 [-0.0248, -0.0080] | +0.0035 [-0.0102, +0.0199] | -0.0039 [-0.0102, +0.0030] | -0.0190 [-0.0305, -0.0084] | -0.0089 | [-0.0167, -0.0009] | 3/4 | descriptive |
| B2 - 7-day mean | -0.0165 [-0.0259, -0.0078] | +0.0040 [-0.0075, +0.0164] | -0.0075 [-0.0154, +0.0003] | -0.0207 [-0.0313, -0.0105] | -0.0102 | [-0.0179, -0.0029] | 3/4 | descriptive |

## 5. Per-target MAE / SD (mean over quarters)

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.4885 | 0.5933 | 0.6506 | 0.5955 | 0.3635 | 0.5993 | 0.4324 |
| B1 window baseline → context | 0.4883 | 0.5966 | 0.6498 | 0.5938 | 0.3635 | 0.5984 | 0.4326 |
| B2 daily deviations → days | 0.4877 | 0.5896 | 0.6479 | 0.5943 | 0.3635 | 0.5987 | 0.4322 |
| V1 final (R0) | 0.5007 | 0.5968 | 0.6610 | 0.5960 | 0.3635 | 0.6042 | 0.4297 |
| 7-day mean | 0.5135 | 0.6188 | 0.6779 | 0.5925 | 0.3635 | 0.5959 | 0.4230 |

## 6. Athlete bias and spread (diagnostics §4a, §4c; mean over seeds and quarters)

| Arm | athlete-bias share of MSE | MAE after oracle per-athlete debias |
|---|---:|---:|
| B0 = V2-T14 (incumbent) | 4.94% | 0.5213 |
| B1 window baseline → context | 5.24% | 0.5212 |
| B2 daily deviations → days | 4.91% | 0.5206 |
| V1 final (R0) | 5.07% | 0.5248 |
| 7-day mean | 3.65% | 0.5428 |

**Overall SD ratio, prediction / truth**

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.741 | 0.616 | 0.460 | 0.614 | 0.835 | 0.701 | 0.811 |
| B1 window baseline → context | 0.728 | 0.638 | 0.453 | 0.600 | 0.835 | 0.719 | 0.805 |
| B2 daily deviations → days | 0.742 | 0.624 | 0.460 | 0.613 | 0.835 | 0.708 | 0.810 |
| V1 final (R0) | 0.729 | 0.607 | 0.459 | 0.614 | 0.835 | 0.706 | 0.813 |
| 7-day mean | 0.810 | 0.720 | 0.590 | 0.696 | 0.835 | 0.766 | 0.839 |

**Within-athlete SD ratio, prediction / truth**

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.482 | 0.376 | 0.277 | 0.357 | 0.606 | 0.479 | 0.534 |
| B1 window baseline → context | 0.459 | 0.384 | 0.257 | 0.325 | 0.606 | 0.481 | 0.502 |
| B2 daily deviations → days | 0.484 | 0.369 | 0.269 | 0.352 | 0.606 | 0.481 | 0.535 |
| V1 final (R0) | 0.514 | 0.390 | 0.312 | 0.382 | 0.606 | 0.503 | 0.557 |
| 7-day mean | 0.584 | 0.508 | 0.431 | 0.478 | 0.606 | 0.555 | 0.592 |

**Within-athlete calibration slope (1 = calibrated)**

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.736 | 0.473 | 0.062 | 0.164 | 0.425 | 0.470 | 0.463 |
| B1 window baseline → context | 0.773 | 0.451 | 0.035 | 0.186 | 0.425 | 0.447 | 0.504 |
| B2 daily deviations → days | 0.736 | 0.499 | 0.079 | 0.170 | 0.425 | 0.456 | 0.463 |
| V1 final (R0) | 0.654 | 0.439 | 0.059 | 0.156 | 0.425 | 0.402 | 0.442 |
| 7-day mean | 0.405 | 0.147 | 0.009 | 0.091 | 0.425 | 0.251 | 0.401 |

## 7. Swing vs stable (mean over quarters; bin MAE and share of total error)

**Rule 1: |y − 7-day mean| ≥ 1 training SD**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.3113 | 47.8% | 1.4381 | 52.2% |
| B1 window baseline → context | 0.3117 | 47.8% | 1.4385 | 52.2% |
| B2 daily deviations → days | 0.3103 | 47.8% | 1.4358 | 52.2% |
| V1 final (R0) | 0.3102 | 47.4% | 1.4618 | 52.6% |
| 7-day mean | 0.2868 | 44.2% | 1.5748 | 55.8% |

**Rule 2: per-target terciles, training-side thresholds**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.1312 | 9.2% | 0.4179 | 22.9% | 1.1877 | 67.9% |
| B1 window baseline → context | 0.1320 | 9.2% | 0.4195 | 22.9% | 1.1882 | 68.0% |
| B2 daily deviations → days | 0.1299 | 9.1% | 0.4183 | 22.9% | 1.1862 | 67.9% |
| V1 final (R0) | 0.1217 | 8.6% | 0.4231 | 22.9% | 1.2093 | 68.5% |
| 7-day mean | 0.0456 | 3.7% | 0.4424 | 23.8% | 1.3012 | 72.6% |

**Rule 3: V1 diagnostic, window mean over targets, evaluation terciles**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| B0 = V2-T14 (incumbent) | 0.2678 | 14.5% | 0.4595 | 29.6% | 0.8375 | 55.8% |
| B1 window baseline → context | 0.2699 | 14.5% | 0.4591 | 29.6% | 0.8384 | 55.9% |
| B2 daily deviations → days | 0.2668 | 14.5% | 0.4578 | 29.6% | 0.8361 | 55.9% |
| V1 final (R0) | 0.2637 | 14.3% | 0.4614 | 29.6% | 0.8474 | 56.0% |
| 7-day mean | 0.2361 | 12.7% | 0.4633 | 29.6% | 0.8797 | 57.7% |

## 8. Train–inner gap and learning curves (seed means)

| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (final) | best epoch per seed | epochs run | readout stop |
|---|---|---:|---:|---:|---:|---|---|---|
| B0 = V2-T14 (incumbent) | 2020-Q4 | 0.5808 | 0.5322 | -0.0486 | 0.5658 | 10, 15, 15 | 40, 45, 45 | 65, 20, 24 |
| B0 = V2-T14 (incumbent) | 2021-Q1 | 0.5601 | 0.5753 | +0.0152 | 0.5631 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 |
| B0 = V2-T14 (incumbent) | 2021-Q2 | 0.5710 | 0.4969 | -0.0741 | 0.5451 | 10, 5, 5 | 40, 35, 35 | 25, 61, 11 |
| B0 = V2-T14 (incumbent) | 2021-Q3 | 0.5313 | 0.4864 | -0.0449 | 0.5298 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 |
| B1 window baseline → context | 2020-Q4 | 0.5817 | 0.5323 | -0.0494 | 0.5672 | 10, 10, 15 | 40, 40, 45 | 39, 38, 22 |
| B1 window baseline → context | 2021-Q1 | 0.5568 | 0.5761 | +0.0193 | 0.5581 | 10, 10, 10 | 40, 40, 40 | 21, 11, 11 |
| B1 window baseline → context | 2021-Q2 | 0.5725 | 0.4964 | -0.0761 | 0.5469 | 10, 10, 5 | 40, 40, 35 | 6, 6, 11 |
| B1 window baseline → context | 2021-Q3 | 0.5332 | 0.4845 | -0.0486 | 0.5317 | 10, 5, 10 | 40, 35, 40 | 11, 11, 32 |
| B2 daily deviations → days | 2020-Q4 | 0.5821 | 0.5319 | -0.0502 | 0.5670 | 10, 10, 15 | 40, 40, 45 | 39, 38, 34 |
| B2 daily deviations → days | 2021-Q1 | 0.5591 | 0.5750 | +0.0159 | 0.5624 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 |
| B2 daily deviations → days | 2021-Q2 | 0.5680 | 0.4960 | -0.0720 | 0.5421 | 10, 10, 5 | 40, 40, 35 | 25, 6, 11 |
| B2 daily deviations → days | 2021-Q3 | 0.5301 | 0.4838 | -0.0463 | 0.5285 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 |

Inner-slice Ridge-probe curves (selection runs, seed mean over epochs all seeds reached):

- B0 2020-Q4: e5 0.5800, e10 0.5708, e15 0.5709, e20 0.5726, e25 0.5768, e30 0.5880, e35 0.5895, e40 0.5957
- B0 2021-Q1: e5 0.5918, e10 0.5892, e15 0.5934, e20 0.5959, e25 0.5978, e30 0.6049, e35 0.6122
- B0 2021-Q2: e5 0.5200, e10 0.5190, e15 0.5202, e20 0.5235, e25 0.5294, e30 0.5326, e35 0.5375
- B0 2021-Q3: e5 0.5088, e10 0.5051, e15 0.5080, e20 0.5092, e25 0.5169, e30 0.5191, e35 0.5262, e40 0.5299
- B1 2020-Q4: e5 0.5762, e10 0.5675, e15 0.5704, e20 0.5738, e25 0.5802, e30 0.5872, e35 0.5876, e40 0.5927
- B1 2021-Q1: e5 0.5893, e10 0.5882, e15 0.5914, e20 0.5944, e25 0.5969, e30 0.6008, e35 0.6075, e40 0.6132
- B1 2021-Q2: e5 0.5205, e10 0.5192, e15 0.5231, e20 0.5246, e25 0.5314, e30 0.5357, e35 0.5366
- B1 2021-Q3: e5 0.5019, e10 0.5010, e15 0.5040, e20 0.5048, e25 0.5115, e30 0.5130, e35 0.5171
- B2 2020-Q4: e5 0.5794, e10 0.5700, e15 0.5727, e20 0.5743, e25 0.5807, e30 0.5922, e35 0.5940, e40 0.6028
- B2 2021-Q1: e5 0.5905, e10 0.5881, e15 0.5925, e20 0.5967, e25 0.6003, e30 0.6065, e35 0.6155
- B2 2021-Q2: e5 0.5202, e10 0.5181, e15 0.5198, e20 0.5249, e25 0.5318, e30 0.5356, e35 0.5398
- B2 2021-Q3: e5 0.5055, e10 0.5020, e15 0.5052, e20 0.5053, e25 0.5121, e30 0.5162, e35 0.5234, e40 0.5283

## 9. Projection summaries (final encoders; mean over seeds and quarters; descriptive)

| B1 block / group | Frobenius norm |
|---|---:|
| means | 1.6617 |
| sds | 0.3998 |
| counts | 0.2550 |
| training features | 0.4628 |
| wellness features | 1.6647 |
| bias | 0.0629 |

| B2 feature | column norm |
|---|---:|
| session_count | 0.3801 |
| reported_duration_min | 0.4578 |
| duration_weighted_rpe | 0.8292 |
| readiness | 0.3233 |
| fatigue | 0.4220 |
| sleep_duration | 0.5565 |
| sleep_quality | 0.3336 |
| stress | 0.3071 |
| soreness | 0.3287 |
| mood | 0.3566 |
| all (Frobenius) | 1.4545 |

## 10. Inputs and counts

| Quarter | Train windows | Eval windows | Eval athletes | eval windows with any fallback | eval feature fallback share | train |dev| median / p99 / max | clipped (train / eval) |
|---|---:|---:|---:|---:|---:|---|---|
| 2020-Q4 | 4672 | 1950 | 35 | 1.0% | 0.6% | 0.51 / 2.81 / 8.16 | 0.059% / 0.075% |
| 2021-Q1 | 6759 | 2556 | 41 | 8.4% | 6.3% | 0.50 / 2.86 / 8.45 | 0.065% / 0.045% |
| 2021-Q2 | 9150 | 2397 | 42 | 5.4% | 2.5% | 0.50 / 2.86 / 8.18 | 0.059% / 0.044% |
| 2021-Q3 | 11563 | 2830 | 47 | 8.8% | 4.4% | 0.49 / 2.89 / 8.22 | 0.056% / 0.111% |

## 11. Selection record (new fits)

- B1 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 39, blend [0.5, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0], inner 0.53154, 126.5s
- B1 2020-Q4 s1: encoder epoch 10 (run 40), readout stop 38, blend [0.5, 0.3, 0.5, 0.4, 1.0, 1.0, 1.0], inner 0.53195, 124.3s
- B1 2020-Q4 s2: encoder epoch 15 (run 45), readout stop 22, blend [0.5, 0.3, 0.6, 0.4, 1.0, 0.9, 1.0], inner 0.53336, 147.0s
- B1 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 21, blend [0.4, 0.3, 0.2, 0.3, 1.0, 0.1, 0.1], inner 0.57604, 190.2s
- B1 2021-Q1 s1: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.4, 0.2, 0.2, 1.0, 0.1, 0.3], inner 0.57811, 181.4s
- B1 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.5, 0.2, 0.2, 0.2, 1.0, 0.1, 0.2], inner 0.57417, 183.0s
- B1 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 6, blend [0.3, 1.0, 0.3, 0.4, 1.0, 1.0, 1.0], inner 0.49656, 241.3s
- B1 2021-Q2 s1: encoder epoch 10 (run 40), readout stop 6, blend [0.5, 1.0, 0.4, 0.3, 1.0, 0.8, 1.0], inner 0.49645, 235.6s
- B1 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.7, 0.4, 0.2, 1.0, 1.0, 1.0], inner 0.49607, 191.9s
- B1 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.4, 0.5], inner 0.48605, 313.6s
- B1 2021-Q3 s1: encoder epoch 5 (run 35), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.3, 0.3], inner 0.48521, 256.1s
- B1 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 32, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.4, 0.3], inner 0.48234, 329.0s
- B2 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 39, blend [0.5, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0], inner 0.53101, 116.1s
- B2 2020-Q4 s1: encoder epoch 10 (run 40), readout stop 38, blend [0.5, 0.4, 0.4, 0.5, 1.0, 1.0, 1.0], inner 0.53368, 124.3s
- B2 2020-Q4 s2: encoder epoch 15 (run 45), readout stop 34, blend [0.4, 0.2, 0.4, 0.4, 1.0, 0.9, 1.0], inner 0.53102, 139.8s
- B2 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 24, blend [0.4, 0.3, 0.2, 0.2, 1.0, 0.2, 0.2], inner 0.57530, 191.9s
- B2 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 54, blend [0.4, 0.3, 0.1, 1.0, 1.0, 0.0, 0.1], inner 0.57415, 158.3s
- B2 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.5, 0.3, 0.1, 0.3, 1.0, 0.0, 0.1], inner 0.57549, 178.8s
- B2 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 25, blend [0.3, 0.5, 0.4, 0.4, 1.0, 0.7, 1.0], inner 0.49614, 245.1s
- B2 2021-Q2 s1: encoder epoch 10 (run 40), readout stop 6, blend [0.5, 0.6, 0.4, 0.3, 1.0, 1.0, 1.0], inner 0.49613, 228.2s
- B2 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.4, 0.5, 0.3, 1.0, 1.0, 1.0], inner 0.49564, 185.0s
- B2 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.3, 0.6], inner 0.48434, 303.8s
- B2 2021-Q3 s1: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.3, 1.0], inner 0.48470, 307.1s
- B2 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.3, 1.0, 1.0, 0.3, 1.0], inner 0.48249, 309.9s
