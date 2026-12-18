# Stage T: history length 7 / 14 / 28 days (V1 final recipe)

Protocol `v2/protocols/T.md` with amendments A1–A4 (sha256 `8f64acad323b401b…`). Development data only (≤ 2021-09-30). Guard denials: 0. Equal-athlete standardized MAE, primary population, seeds 0/1/2 scored separately and averaged. Configurations scored: 3 (T-7, T-14, T-28); nothing chosen on evaluation data.

## Outcome

> **Reviewer note (2026-12-06, added after review; no number changed).** Stage T approved: H\* = 14 is promoted as the
> incumbent **V2-T14**. The only pre-registered (confirmatory) contrast is T-14 − V1 final. Every other contrast in this
> report, in particular **T-14 − 7-day mean** and T-28 − T-14, is descriptive only and was not pre-registered as a test.

- **H\* = 14.** Confirmatory contrast T14 - V1 final: mean Δ -0.0041, combined CI [-0.0056, -0.0026], quarters favouring T-14: 4/4 → **robust**; promoted.
- Fidelity gate (T-7 vs R0 V1 final, |Δ quarter mean| ≤ 0.002): **passed**.

## 1. Fidelity gate

| Quarter | T-7 | V1 final (R0) | Δ quarter mean | per-seed Δ | max prediction diff | selection identical | pass |
|---|---:|---:|---:|---|---:|---|---|
| 2020-Q4 | 0.548800 | 0.548800 | 0 | 0, 0, 0 | 0 | True | True |
| 2021-Q1 | 0.535891 | 0.535891 | 0 | 0, 0, 0 | 0 | True | True |
| 2021-Q2 | 0.500411 | 0.500411 | 0 | 0, 0, 0 | 0 | True | True |
| 2021-Q3 | 0.558843 | 0.558843 | 0 | 0, 0, 0 | 0 | True | True |

## 2. History-length choice on the inner slice (A1)

Inner score = equal-athlete standardized MAE of the selection chain on the inner slice; seed mean per quarter, then mean over quarters. A longer H replaces the current choice only if lower by ≥ 0.002.

| H | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| 7 | 0.534559 | 0.576854 | 0.498863 | 0.492023 | 0.525575 |
| 14 | 0.532171 | 0.575315 | 0.496894 | 0.486353 | 0.522683 |
| 28 | 0.533622 | 0.571566 | 0.495205 | 0.484582 | 0.521243 |
- T-14 vs current T-7: inner gain +0.00289 → accepted
- T-28 vs current T-14: inner gain +0.00144 → rejected
- **H\* = 14**: H* = 14: T14 - V1 final is confirmatory.

## 3. Evaluation scores

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean | per seed (mean over quarters) |
|---|---:|---:|---:|---:|---:|---|
| T-7 | 0.548800 | 0.535891 | 0.500411 | 0.558843 | **0.535987** | 0.536535, 0.535650, 0.535774 |
| T-14 | 0.544265 | 0.532253 | 0.497908 | 0.552978 | **0.531851** | 0.531133, 0.533296, 0.531123 |
| T-28 | 0.544034 | 0.530818 | 0.494831 | 0.551040 | **0.530181** | 0.530579, 0.530748, 0.529216 |
| V1 final (R0) | 0.548800 | 0.535891 | 0.500411 | 0.558843 | **0.535987** | 0.536535, 0.535650, 0.535774 |
| concat + blend (R0) | 0.552886 | 0.539695 | 0.501879 | 0.561348 | **0.538952** | 0.538409, 0.538452, 0.539996 |
| 7-day mean | 0.560879 | 0.527009 | 0.503171 | 0.571877 | **0.540734** | 0.540734 |

Per seed and quarter:

| Arm | Quarter | seed 0 | seed 1 | seed 2 |
|---|---|---:|---:|---:|
| T-7 | 2020-Q4 | 0.548549 | 0.549257 | 0.548594 |
| T-7 | 2021-Q1 | 0.536285 | 0.535337 | 0.536052 |
| T-7 | 2021-Q2 | 0.501373 | 0.497735 | 0.502126 |
| T-7 | 2021-Q3 | 0.559932 | 0.560272 | 0.556326 |
| T-14 | 2020-Q4 | 0.543693 | 0.544954 | 0.544147 |
| T-14 | 2021-Q1 | 0.532703 | 0.534978 | 0.529080 |
| T-14 | 2021-Q2 | 0.493971 | 0.500064 | 0.499689 |
| T-14 | 2021-Q3 | 0.554167 | 0.553190 | 0.551577 |
| T-28 | 2020-Q4 | 0.544870 | 0.544369 | 0.542862 |
| T-28 | 2021-Q1 | 0.529194 | 0.534240 | 0.529021 |
| T-28 | 2021-Q2 | 0.493348 | 0.494346 | 0.496800 |
| T-28 | 2021-Q3 | 0.554902 | 0.550038 | 0.548181 |
| V1 final (R0) | 2020-Q4 | 0.548549 | 0.549257 | 0.548594 |
| V1 final (R0) | 2021-Q1 | 0.536285 | 0.535337 | 0.536052 |
| V1 final (R0) | 2021-Q2 | 0.501373 | 0.497735 | 0.502126 |
| V1 final (R0) | 2021-Q3 | 0.559932 | 0.560272 | 0.556326 |
| concat + blend (R0) | 2020-Q4 | 0.552919 | 0.556057 | 0.549682 |
| concat + blend (R0) | 2021-Q1 | 0.542714 | 0.535394 | 0.540976 |
| concat + blend (R0) | 2021-Q2 | 0.500626 | 0.500248 | 0.504763 |
| concat + blend (R0) | 2021-Q3 | 0.557376 | 0.562107 | 0.564561 |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---:|---|---:|---|
| T7 - V1 final (fidelity) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] | 0/4 | fidelity |
| T14 - V1 final | -0.0045 [-0.0071, -0.0020] | -0.0036 [-0.0079, -0.0004] | -0.0025 [-0.0045, -0.0005] | -0.0059 [-0.0089, -0.0027] | -0.0041 | [-0.0056, -0.0026] | 4/4 | robust |
| T28 - V1 final | -0.0048 [-0.0075, -0.0023] | -0.0051 [-0.0115, -0.0002] | -0.0056 [-0.0091, -0.0023] | -0.0078 [-0.0125, -0.0031] | -0.0058 | [-0.0082, -0.0034] | 4/4 | descriptive |
| T28 - T14 | -0.0002 [-0.0020, +0.0016] | -0.0014 [-0.0043, +0.0011] | -0.0031 [-0.0053, -0.0009] | -0.0019 [-0.0048, +0.0011] | -0.0017 | [-0.0029, -0.0004] | 4/4 | descriptive |
| T14 - concat+blend | -0.0086 [-0.0136, -0.0041] | -0.0074 [-0.0120, -0.0030] | -0.0040 [-0.0076, -0.0006] | -0.0084 [-0.0123, -0.0047] | -0.0071 | [-0.0095, -0.0047] | 4/4 | descriptive |
| T28 - concat+blend | -0.0089 [-0.0133, -0.0047] | -0.0089 [-0.0142, -0.0035] | -0.0070 [-0.0121, -0.0023] | -0.0103 [-0.0155, -0.0051] | -0.0088 | [-0.0118, -0.0056] | 4/4 | descriptive |
| T14 - 7-day mean | -0.0166 [-0.0261, -0.0076] | +0.0052 [-0.0059, +0.0164] | -0.0053 [-0.0126, +0.0020] | -0.0189 [-0.0293, -0.0088] | -0.0089 | [-0.0161, -0.0020] | 3/4 | descriptive |
| T28 - 7-day mean | -0.0168 [-0.0271, -0.0076] | +0.0038 [-0.0081, +0.0160] | -0.0083 [-0.0168, +0.0000] | -0.0208 [-0.0324, -0.0099] | -0.0106 | [-0.0185, -0.0031] | 3/4 | descriptive |

## 5. Per-target MAE / SD (mean over quarters)

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| T-7 | 0.5007 | 0.5968 | 0.6610 | 0.5960 | 0.3635 | 0.6042 | 0.4297 |
| T-14 | 0.4885 | 0.5933 | 0.6506 | 0.5955 | 0.3635 | 0.5993 | 0.4324 |
| T-28 | 0.4855 | 0.5933 | 0.6450 | 0.5945 | 0.3635 | 0.5966 | 0.4330 |
| V1 final (R0) | 0.5007 | 0.5968 | 0.6610 | 0.5960 | 0.3635 | 0.6042 | 0.4297 |
| concat + blend (R0) | 0.4972 | 0.6103 | 0.6630 | 0.5991 | 0.3635 | 0.6131 | 0.4264 |
| 7-day mean | 0.5135 | 0.6188 | 0.6779 | 0.5925 | 0.3635 | 0.5959 | 0.4230 |

## 6. Swing vs stable (A4; mean over quarters; MAE = equal-athlete |error|/SD over the bin's cells; share = share of total error)

**Rule 1: |y − 7-day mean| ≥ 1 training SD**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| T-7 | 0.3102 | 47.4% | 1.4618 | 52.6% |
| T-14 | 0.3113 | 47.8% | 1.4381 | 52.2% |
| T-28 | 0.3119 | 48.1% | 1.4273 | 51.9% |
| V1 final (R0) | 0.3102 | 47.4% | 1.4618 | 52.6% |
| concat + blend (R0) | 0.3098 | 47.2% | 1.4747 | 52.8% |
| 7-day mean | 0.2868 | 44.2% | 1.5748 | 55.8% |

Share of cells: stable 81.7%, swing 18.3%

**Rule 2: per-target terciles, training-side thresholds**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| T-7 | 0.1217 | 8.6% | 0.4231 | 22.9% | 1.2093 | 68.5% |
| T-14 | 0.1312 | 9.2% | 0.4179 | 22.9% | 1.1877 | 67.9% |
| T-28 | 0.1346 | 9.6% | 0.4170 | 22.9% | 1.1793 | 67.6% |
| V1 final (R0) | 0.1217 | 8.6% | 0.4231 | 22.9% | 1.2093 | 68.5% |
| concat + blend (R0) | 0.1155 | 8.2% | 0.4294 | 23.1% | 1.2202 | 68.7% |
| 7-day mean | 0.0456 | 3.7% | 0.4424 | 23.8% | 1.3012 | 72.6% |

Share of cells: stable 42.9%, middle 28.0%, big swing 29.1%

**Rule 3: V1 diagnostic (window mean over targets, evaluation terciles)**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| T-7 | 0.2637 | 14.3% | 0.4614 | 29.6% | 0.8474 | 56.0% |
| T-14 | 0.2678 | 14.5% | 0.4595 | 29.6% | 0.8375 | 55.8% |
| T-28 | 0.2707 | 14.7% | 0.4578 | 29.6% | 0.8335 | 55.7% |
| V1 final (R0) | 0.2637 | 14.3% | 0.4614 | 29.6% | 0.8474 | 56.0% |
| concat + blend (R0) | 0.2640 | 14.2% | 0.4626 | 29.7% | 0.8524 | 56.1% |
| 7-day mean | 0.2361 | 12.7% | 0.4633 | 29.6% | 0.8797 | 57.7% |

Share of cells: stable 33.3%, middle 33.3%, big swing 33.3%

Rule-2 thresholds (s at 1/3, 2/3 per target) and rule-3 thresholds are in `results.json`.

## 7. Train–inner gap and learning curves (seed means)

| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (in-sample, final) | best epoch per seed | epochs run per seed | readout stop per seed |
|---|---|---:|---:|---:|---:|---|---|---|
| T-7 | 2020-Q4 | 0.5888 | 0.5346 | -0.0542 | 0.5726 | 10, 10, 15 | 40, 40, 45 | 30, 30, 30 |
| T-7 | 2021-Q1 | 0.5653 | 0.5769 | +0.0115 | 0.5670 | 10, 5, 10 | 40, 35, 40 | 24, 41, 11 |
| T-7 | 2021-Q2 | 0.5765 | 0.4989 | -0.0777 | 0.5500 | 10, 10, 5 | 40, 40, 35 | 6, 25, 11 |
| T-7 | 2021-Q3 | 0.5415 | 0.4920 | -0.0495 | 0.5435 | 5, 5, 5 | 35, 35, 35 | 22, 32, 22 |
| T-14 | 2020-Q4 | 0.5808 | 0.5322 | -0.0486 | 0.5658 | 10, 15, 15 | 40, 45, 45 | 65, 20, 24 |
| T-14 | 2021-Q1 | 0.5601 | 0.5753 | +0.0152 | 0.5631 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 |
| T-14 | 2021-Q2 | 0.5710 | 0.4969 | -0.0741 | 0.5451 | 10, 5, 5 | 40, 35, 35 | 25, 61, 11 |
| T-14 | 2021-Q3 | 0.5313 | 0.4864 | -0.0449 | 0.5298 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 |
| T-28 | 2020-Q4 | 0.5873 | 0.5336 | -0.0537 | 0.5706 | 10, 15, 10 | 40, 45, 40 | 25, 20, 30 |
| T-28 | 2021-Q1 | 0.5609 | 0.5716 | +0.0106 | 0.5631 | 10, 5, 10 | 40, 35, 40 | 24, 29, 11 |
| T-28 | 2021-Q2 | 0.5668 | 0.4952 | -0.0716 | 0.5410 | 10, 10, 5 | 40, 40, 35 | 25, 6, 11 |
| T-28 | 2021-Q3 | 0.5318 | 0.4846 | -0.0472 | 0.5301 | 10, 10, 10 | 40, 40, 40 | 23, 11, 11 |

Inner-slice Ridge-probe curves (every 5 epochs, selection runs; seed mean where all seeds ran):

- T-7 2020-Q4: e5 0.5835, e10 0.5730, e15 0.5724, e20 0.5759, e25 0.5791, e30 0.5888, e35 0.5955, e40 0.6018
- T-7 2021-Q1: e5 0.5959, e10 0.5908, e15 0.5977, e20 0.5975, e25 0.6004, e30 0.6079, e35 0.6152
- T-7 2021-Q2: e5 0.5267, e10 0.5229, e15 0.5271, e20 0.5304, e25 0.5364, e30 0.5433, e35 0.5475
- T-7 2021-Q3: e5 0.5103, e10 0.5115, e15 0.5134, e20 0.5146, e25 0.5184, e30 0.5209, e35 0.5252
- T-14 2020-Q4: e5 0.5800, e10 0.5708, e15 0.5709, e20 0.5726, e25 0.5768, e30 0.5880, e35 0.5895, e40 0.5957
- T-14 2021-Q1: e5 0.5918, e10 0.5892, e15 0.5934, e20 0.5959, e25 0.5978, e30 0.6049, e35 0.6122
- T-14 2021-Q2: e5 0.5200, e10 0.5190, e15 0.5202, e20 0.5235, e25 0.5294, e30 0.5326, e35 0.5375
- T-14 2021-Q3: e5 0.5088, e10 0.5051, e15 0.5080, e20 0.5092, e25 0.5169, e30 0.5191, e35 0.5262, e40 0.5299
- T-28 2020-Q4: e5 0.5823, e10 0.5709, e15 0.5713, e20 0.5741, e25 0.5811, e30 0.5908, e35 0.5962, e40 0.6020
- T-28 2021-Q1: e5 0.5864, e10 0.5847, e15 0.5889, e20 0.5902, e25 0.5941, e30 0.5998, e35 0.6059
- T-28 2021-Q2: e5 0.5170, e10 0.5162, e15 0.5187, e20 0.5231, e25 0.5299, e30 0.5341, e35 0.5366
- T-28 2021-Q3: e5 0.5049, e10 0.5010, e15 0.5045, e20 0.5069, e25 0.5134, e30 0.5187, e35 0.5243, e40 0.5289

## 8. Counts

| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | NYS share / mean days, H=14 | H=28 |
|---|---:|---:|---:|---:|---:|---|---|
| 2020-Q4 | 4672 | 3362 | 1114 | 1950 | 35 | 3.0% / 0.12 | 8.5% / 0.96 |
| 2021-Q1 | 6759 | 5824 | 759 | 2556 | 41 | 2.3% / 0.10 | 6.6% / 0.75 |
| 2021-Q2 | 9150 | 7657 | 1278 | 2397 | 42 | 2.0% / 0.08 | 5.6% / 0.63 |
| 2021-Q3 | 11563 | 10261 | 1110 | 2830 | 47 | 1.7% / 0.07 | 4.9% / 0.55 |

Encoder parameters: 73,351 online + 2,656 EMA, identical for every H. H = 7 never has not-yet-seen days.

## 9. Selection record (per fit)

- T-7 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 30, blend [0.4, 0.3, 0.5, 0.6, 1.0, 1.0, 1.0], inner 0.53407, 44.8s
- T-7 2020-Q4 s1: encoder epoch 10 (run 40), readout stop 30, blend [0.7, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0], inner 0.53423, 44.2s
- T-7 2020-Q4 s2: encoder epoch 15 (run 45), readout stop 30, blend [0.3, 0.2, 0.7, 0.6, 1.0, 0.9, 1.0], inner 0.53538, 52.2s
- T-7 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 24, blend [0.3, 0.2, 0.1, 0.3, 1.0, 0.1, 0.3], inner 0.57551, 67.0s
- T-7 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 41, blend [0.4, 0.3, 0.2, 0.7, 1.0, 0.0, 0.2], inner 0.57829, 52.9s
- T-7 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.5, 0.2, 0.0, 0.4, 1.0, 0.0, 0.4], inner 0.57676, 60.5s
- T-7 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 6, blend [0.4, 1.0, 0.3, 0.7, 1.0, 1.0, 1.0], inner 0.49840, 78.1s
- T-7 2021-Q2 s1: encoder epoch 10 (run 40), readout stop 25, blend [0.5, 0.6, 0.4, 0.6, 1.0, 0.8, 1.0], inner 0.49880, 79.2s
- T-7 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.6, 0.5, 0.4, 1.0, 1.0, 1.0], inner 0.49939, 62.0s
- T-7 2021-Q3 s0: encoder epoch 5 (run 35), readout stop 22, blend [0.3, 0.1, 0.4, 1.0, 1.0, 0.5, 1.0], inner 0.49195, 82.2s
- T-7 2021-Q3 s1: encoder epoch 5 (run 35), readout stop 32, blend [0.3, 0.0, 0.4, 1.0, 1.0, 0.4, 1.0], inner 0.49209, 83.0s
- T-7 2021-Q3 s2: encoder epoch 5 (run 35), readout stop 22, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.6, 1.0], inner 0.49203, 82.5s
- T-14 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 65, blend [0.5, 0.3, 0.3, 0.5, 1.0, 0.9, 1.0], inner 0.53081, 81.2s
- T-14 2020-Q4 s1: encoder epoch 15 (run 45), readout stop 20, blend [0.5, 0.4, 0.4, 0.5, 1.0, 0.9, 1.0], inner 0.53431, 96.9s
- T-14 2020-Q4 s2: encoder epoch 15 (run 45), readout stop 24, blend [0.3, 0.2, 0.5, 0.4, 1.0, 0.9, 1.0], inner 0.53140, 94.9s
- T-14 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 24, blend [0.4, 0.3, 0.2, 0.2, 1.0, 0.1, 0.2], inner 0.57649, 123.5s
- T-14 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 54, blend [0.3, 0.3, 0.1, 1.0, 1.0, 0.0, 0.1], inner 0.57410, 101.2s
- T-14 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.5, 0.2, 0.1, 0.4, 1.0, 0.0, 0.2], inner 0.57536, 123.3s
- T-14 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 25, blend [0.3, 0.5, 0.3, 0.4, 1.0, 0.6, 1.0], inner 0.49602, 163.9s
- T-14 2021-Q2 s1: encoder epoch 5 (run 35), readout stop 61, blend [0.4, 1.0, 0.5, 0.3, 1.0, 1.0, 1.0], inner 0.49791, 136.2s
- T-14 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.4, 0.4, 0.3, 1.0, 1.0, 1.0], inner 0.49674, 128.5s
- T-14 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.3, 1.0, 1.0, 0.2, 1.0], inner 0.48818, 197.1s
- T-14 2021-Q3 s1: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.2, 1.0], inner 0.48652, 187.9s
- T-14 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.3, 1.0, 1.0, 0.2, 0.5], inner 0.48436, 190.7s
- T-28 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 25, blend [0.6, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0], inner 0.53304, 139.0s
- T-28 2020-Q4 s1: encoder epoch 15 (run 45), readout stop 20, blend [0.6, 0.4, 0.4, 0.5, 1.0, 1.0, 1.0], inner 0.53502, 168.7s
- T-28 2020-Q4 s2: encoder epoch 10 (run 40), readout stop 30, blend [0.4, 0.2, 0.4, 0.6, 1.0, 1.0, 1.0], inner 0.53281, 138.9s
- T-28 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 24, blend [0.4, 0.2, 0.3, 0.3, 1.0, 0.1, 0.2], inner 0.57068, 232.0s
- T-28 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 29, blend [0.2, 0.2, 0.2, 1.0, 1.0, 0.0, 0.1], inner 0.57298, 191.5s
- T-28 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.4, 0.2, 0.1, 0.3, 1.0, 0.1, 0.2], inner 0.57104, 238.0s
- T-28 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 25, blend [0.3, 0.3, 0.3, 0.3, 1.0, 0.6, 1.0], inner 0.49281, 313.4s
- T-28 2021-Q2 s1: encoder epoch 10 (run 40), readout stop 6, blend [0.4, 0.7, 0.3, 0.3, 1.0, 0.6, 1.0], inner 0.49495, 314.7s
- T-28 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.5, 0.5, 0.4, 0.4, 1.0, 1.0, 1.0], inner 0.49785, 250.1s
- T-28 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 23, blend [0.3, 0.0, 0.0, 1.0, 1.0, 0.4, 0.4], inner 0.48504, 429.6s
- T-28 2021-Q3 s1: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.4, 0.6], inner 0.48570, 420.8s
- T-28 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.0, 0.2, 1.0, 1.0, 0.4, 0.3], inner 0.48300, 418.7s
