# Stage A: aggregation of the 28-day history (V1 final recipe)

Protocol `v2/protocols/A.md` with amendments B1–B4 (sha256 `5a84cdf5216c525c…`). Development data only (≤ 2021-09-30). Guard denials: 0. Equal-athlete standardized MAE, primary population, seeds 0/1/2 scored separately and averaged. Configurations: 4 arms scored in stage A (3 new; A0 = stage-T T-28); cumulative V2 configurations 6 of the cap 15. Nothing chosen on evaluation data.

## Outcome

- **Stage A is null.** null (B1): A* = A0; no confirmatory test; V2-T14 remains incumbent. All evaluation contrasts below are descriptive.
- Incumbent after stage A: **V2-T14**.

## 1. Pre-check (§4, B3): reference = cached stage-T T-28 fit, 2020-Q4, seed 0

| Fit | predictions identical | max prediction diff | selection identical | encoder history identical | pass |
|---|---|---:|---|---|---|
| A0 retrained | True | 0 | True | True | True |
| A1, projection frozen at 0 | True | 0 | True | True | True |

## 2. Selection on the inner slice (§5, B1, B2)

Inner score: seed mean per quarter, then mean over quarters. Move to a more complex arm only if lower by ≥ 0.002.

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| A0 final state (T-28) | 0.533622 | 0.571566 | 0.495205 | 0.484582 | 0.521243 |
| A1 window means | 0.533276 | 0.575110 | 0.495184 | 0.486232 | 0.522451 |
| A2 attention | 0.531780 | 0.572372 | 0.495250 | 0.484199 | 0.520900 |
| A3 means + attention | 0.533241 | 0.576412 | 0.495107 | 0.486742 | 0.522876 |
| V2-T14 (incumbent) | 0.532171 | 0.575315 | 0.496894 | 0.486353 | 0.522683 |
- A1 vs current A0: inner gain -0.00121 → rejected
- A2 vs current A0: inner gain +0.00034 → rejected
- A3 vs current A0: inner gain -0.00163 → rejected
- **A\* = A0**; inner gain of A\* over V2-T14: +0.00144.
- null (B1): A* = A0; no confirmatory test; V2-T14 remains incumbent.

## 3. Evaluation scores

| Arm | params | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean | per seed (mean over quarters) |
|---|---:|---:|---:|---:|---:|---:|---|
| A0 final state (T-28) | 73,351 | 0.544034 | 0.530818 | 0.494831 | 0.551040 | **0.530181** | 0.530579, 0.530748, 0.529216 |
| A1 window means | 90,055 | 0.544170 | 0.529587 | 0.496601 | 0.548247 | **0.529651** | 0.529871, 0.528805, 0.530277 |
| A2 attention | 90,903 | 0.543408 | 0.528584 | 0.494916 | 0.550386 | **0.529323** | 0.528642, 0.530005, 0.529323 |
| A3 means + attention | 107,607 | 0.544906 | 0.528693 | 0.496147 | 0.549521 | **0.529817** | 0.530252, 0.528532, 0.530666 |
| V2-T14 (incumbent) | 73,351 | 0.544265 | 0.532253 | 0.497908 | 0.552978 | **0.531851** | 0.531133, 0.533296, 0.531123 |
| V1 final (R0) | 73,351 | 0.548800 | 0.535891 | 0.500411 | 0.558843 | **0.535987** | 0.536535, 0.535650, 0.535774 |
| 7-day mean | – | 0.560879 | 0.527009 | 0.503171 | 0.571877 | **0.540734** | 0.540734 |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---:|---|---:|---|
| A0 - V2-T14 | -0.0002 [-0.0020, +0.0016] | -0.0014 [-0.0043, +0.0011] | -0.0031 [-0.0053, -0.0009] | -0.0019 [-0.0048, +0.0011] | -0.0017 | [-0.0029, -0.0004] | 4/4 | descriptive |
| A1 - V2-T14 | -0.0001 [-0.0033, +0.0043] | -0.0027 [-0.0064, +0.0007] | -0.0013 [-0.0038, +0.0010] | -0.0047 [-0.0071, -0.0025] | -0.0022 | [-0.0037, -0.0007] | 4/4 | descriptive |
| A2 - V2-T14 | -0.0009 [-0.0036, +0.0021] | -0.0037 [-0.0060, -0.0011] | -0.0030 [-0.0053, -0.0006] | -0.0026 [-0.0050, -0.0001] | -0.0025 | [-0.0038, -0.0011] | 4/4 | descriptive |
| A3 - V2-T14 | +0.0006 [-0.0030, +0.0051] | -0.0036 [-0.0061, -0.0010] | -0.0018 [-0.0035, +0.0000] | -0.0035 [-0.0054, -0.0016] | -0.0020 | [-0.0034, -0.0004] | 3/4 | descriptive |
| A1 - A0 | +0.0001 [-0.0023, +0.0034] | -0.0012 [-0.0057, +0.0030] | +0.0018 [-0.0006, +0.0039] | -0.0028 [-0.0059, +0.0001] | -0.0005 | [-0.0024, +0.0012] | 2/4 | descriptive |
| A2 - A0 | -0.0006 [-0.0029, +0.0018] | -0.0022 [-0.0050, +0.0007] | +0.0001 [-0.0017, +0.0017] | -0.0007 [-0.0032, +0.0020] | -0.0009 | [-0.0022, +0.0006] | 3/4 | descriptive |
| A3 - A0 | +0.0009 [-0.0025, +0.0047] | -0.0021 [-0.0054, +0.0016] | +0.0013 [-0.0006, +0.0033] | -0.0015 [-0.0046, +0.0015] | -0.0004 | [-0.0022, +0.0015] | 2/4 | descriptive |
| A0 - V1 final | -0.0048 [-0.0075, -0.0023] | -0.0051 [-0.0115, -0.0002] | -0.0056 [-0.0091, -0.0023] | -0.0078 [-0.0125, -0.0031] | -0.0058 | [-0.0082, -0.0034] | 4/4 | descriptive |
| A1 - V1 final | -0.0046 [-0.0080, -0.0010] | -0.0063 [-0.0122, -0.0012] | -0.0038 [-0.0070, -0.0010] | -0.0106 [-0.0144, -0.0068] | -0.0063 | [-0.0084, -0.0044] | 4/4 | descriptive |
| A2 - V1 final | -0.0054 [-0.0078, -0.0028] | -0.0073 [-0.0124, -0.0027] | -0.0055 [-0.0091, -0.0019] | -0.0085 [-0.0124, -0.0046] | -0.0067 | [-0.0085, -0.0048] | 4/4 | descriptive |
| A3 - V1 final | -0.0039 [-0.0074, -0.0001] | -0.0072 [-0.0117, -0.0032] | -0.0043 [-0.0070, -0.0018] | -0.0093 [-0.0127, -0.0060] | -0.0062 | [-0.0081, -0.0043] | 4/4 | descriptive |
| A0 - 7-day mean | -0.0168 [-0.0271, -0.0076] | +0.0038 [-0.0081, +0.0160] | -0.0083 [-0.0168, +0.0000] | -0.0208 [-0.0324, -0.0099] | -0.0106 | [-0.0185, -0.0031] | 3/4 | descriptive |
| A1 - 7-day mean | -0.0167 [-0.0276, -0.0064] | +0.0026 [-0.0082, +0.0131] | -0.0066 [-0.0137, +0.0000] | -0.0236 [-0.0340, -0.0140] | -0.0111 | [-0.0189, -0.0041] | 3/4 | descriptive |
| A2 - 7-day mean | -0.0175 [-0.0280, -0.0076] | +0.0016 [-0.0097, +0.0128] | -0.0083 [-0.0163, -0.0005] | -0.0215 [-0.0324, -0.0113] | -0.0114 | [-0.0192, -0.0039] | 3/4 | descriptive |
| A3 - 7-day mean | -0.0160 [-0.0269, -0.0056] | +0.0017 [-0.0089, +0.0123] | -0.0070 [-0.0143, -0.0001] | -0.0224 [-0.0325, -0.0128] | -0.0109 | [-0.0187, -0.0038] | 3/4 | descriptive |

## 5. Per-target MAE / SD (mean over quarters)

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 final state (T-28) | 0.4855 | 0.5933 | 0.6450 | 0.5945 | 0.3635 | 0.5966 | 0.4330 |
| A1 window means | 0.4885 | 0.5893 | 0.6445 | 0.5921 | 0.3635 | 0.5933 | 0.4364 |
| A2 attention | 0.4853 | 0.5903 | 0.6457 | 0.5919 | 0.3635 | 0.5971 | 0.4315 |
| A3 means + attention | 0.4883 | 0.5905 | 0.6435 | 0.5930 | 0.3637 | 0.5983 | 0.4314 |
| V2-T14 (incumbent) | 0.4885 | 0.5933 | 0.6506 | 0.5955 | 0.3635 | 0.5993 | 0.4324 |
| V1 final (R0) | 0.5007 | 0.5968 | 0.6610 | 0.5960 | 0.3635 | 0.6042 | 0.4297 |
| 7-day mean | 0.5135 | 0.6188 | 0.6779 | 0.5925 | 0.3635 | 0.5959 | 0.4230 |

## 6. Swing vs stable (mean over quarters; bin MAE and share of total error)

**Rule 1: |y − 7-day mean| ≥ 1 training SD**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| A0 final state (T-28) | 0.3119 | 48.1% | 1.4273 | 51.9% |
| A1 window means | 0.3094 | 47.7% | 1.4387 | 52.3% |
| A2 attention | 0.3105 | 47.9% | 1.4291 | 52.1% |
| A3 means + attention | 0.3096 | 47.7% | 1.4382 | 52.3% |
| V2-T14 (incumbent) | 0.3113 | 47.8% | 1.4381 | 52.2% |
| V1 final (R0) | 0.3102 | 47.4% | 1.4618 | 52.6% |
| 7-day mean | 0.2868 | 44.2% | 1.5748 | 55.8% |

**Rule 2: per-target terciles, training-side thresholds**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| A0 final state (T-28) | 0.1346 | 9.6% | 0.4170 | 22.9% | 1.1793 | 67.6% |
| A1 window means | 0.1283 | 9.0% | 0.4154 | 22.9% | 1.1894 | 68.1% |
| A2 attention | 0.1330 | 9.3% | 0.4153 | 22.9% | 1.1809 | 67.8% |
| A3 means + attention | 0.1278 | 9.0% | 0.4174 | 22.9% | 1.1886 | 68.1% |
| V2-T14 (incumbent) | 0.1312 | 9.2% | 0.4179 | 22.9% | 1.1877 | 67.9% |
| V1 final (R0) | 0.1217 | 8.6% | 0.4231 | 22.9% | 1.2093 | 68.5% |
| 7-day mean | 0.0456 | 3.7% | 0.4424 | 23.8% | 1.3012 | 72.6% |

**Rule 3 (continuity): V1 diagnostic, window mean over targets, evaluation terciles**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| A0 final state (T-28) | 0.2707 | 14.7% | 0.4578 | 29.6% | 0.8335 | 55.7% |
| A1 window means | 0.2687 | 14.4% | 0.4582 | 29.6% | 0.8358 | 55.9% |
| A2 attention | 0.2690 | 14.6% | 0.4579 | 29.6% | 0.8337 | 55.8% |
| A3 means + attention | 0.2664 | 14.4% | 0.4579 | 29.6% | 0.8367 | 56.0% |
| V2-T14 (incumbent) | 0.2678 | 14.5% | 0.4595 | 29.6% | 0.8375 | 55.8% |
| V1 final (R0) | 0.2637 | 14.3% | 0.4614 | 29.6% | 0.8474 | 56.0% |
| 7-day mean | 0.2361 | 12.7% | 0.4633 | 29.6% | 0.8797 | 57.7% |

## 7. Train–inner gap and learning curves (seed means)

| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (final) | best epoch per seed | epochs run | readout stop |
|---|---|---:|---:|---:|---:|---|---|---|
| A0 final state (T-28) | 2020-Q4 | 0.5873 | 0.5336 | -0.0537 | 0.5706 | 10, 15, 10 | 40, 45, 40 | 25, 20, 30 |
| A0 final state (T-28) | 2021-Q1 | 0.5609 | 0.5716 | +0.0106 | 0.5631 | 10, 5, 10 | 40, 35, 40 | 24, 29, 11 |
| A0 final state (T-28) | 2021-Q2 | 0.5668 | 0.4952 | -0.0716 | 0.5410 | 10, 10, 5 | 40, 40, 35 | 25, 6, 11 |
| A0 final state (T-28) | 2021-Q3 | 0.5318 | 0.4846 | -0.0472 | 0.5301 | 10, 10, 10 | 40, 40, 40 | 23, 11, 11 |
| A1 window means | 2020-Q4 | 0.5808 | 0.5333 | -0.0476 | 0.5669 | 10, 10, 10 | 40, 40, 40 | 30, 38, 65 |
| A1 window means | 2021-Q1 | 0.5575 | 0.5751 | +0.0177 | 0.5614 | 10, 5, 10 | 40, 35, 40 | 24, 40, 13 |
| A1 window means | 2021-Q2 | 0.5694 | 0.4952 | -0.0742 | 0.5444 | 5, 5, 5 | 35, 35, 35 | 30, 53, 11 |
| A1 window means | 2021-Q3 | 0.5287 | 0.4862 | -0.0424 | 0.5257 | 10, 15, 10 | 40, 45, 40 | 32, 11, 22 |
| A2 attention | 2020-Q4 | 0.5798 | 0.5318 | -0.0480 | 0.5643 | 15, 15, 10 | 45, 45, 40 | 25, 22, 65 |
| A2 attention | 2021-Q1 | 0.5571 | 0.5724 | +0.0153 | 0.5585 | 10, 5, 10 | 40, 35, 40 | 11, 54, 11 |
| A2 attention | 2021-Q2 | 0.5670 | 0.4952 | -0.0717 | 0.5413 | 10, 5, 5 | 40, 35, 35 | 61, 25, 11 |
| A2 attention | 2021-Q3 | 0.5296 | 0.4842 | -0.0455 | 0.5261 | 10, 15, 10 | 40, 45, 40 | 23, 6, 6 |
| A3 means + attention | 2020-Q4 | 0.5793 | 0.5332 | -0.0461 | 0.5641 | 15, 10, 10 | 45, 40, 40 | 25, 50, 43 |
| A3 means + attention | 2021-Q1 | 0.5628 | 0.5764 | +0.0136 | 0.5655 | 5, 5, 5 | 35, 35, 35 | 24, 19, 14 |
| A3 means + attention | 2021-Q2 | 0.5681 | 0.4951 | -0.0730 | 0.5436 | 5, 10, 5 | 35, 40, 35 | 54, 6, 11 |
| A3 means + attention | 2021-Q3 | 0.5298 | 0.4867 | -0.0430 | 0.5283 | 10, 15, 5 | 40, 45, 35 | 32, 5, 11 |
| V2-T14 (incumbent) | 2020-Q4 | 0.5808 | 0.5322 | -0.0486 | 0.5658 | 10, 15, 15 | 40, 45, 45 | 65, 20, 24 |
| V2-T14 (incumbent) | 2021-Q1 | 0.5601 | 0.5753 | +0.0152 | 0.5631 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 |
| V2-T14 (incumbent) | 2021-Q2 | 0.5710 | 0.4969 | -0.0741 | 0.5451 | 10, 5, 5 | 40, 35, 35 | 25, 61, 11 |
| V2-T14 (incumbent) | 2021-Q3 | 0.5313 | 0.4864 | -0.0449 | 0.5298 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 |

Inner-slice Ridge-probe curves (selection runs, seed mean over epochs all seeds reached):

- A0 2020-Q4: e5 0.5823, e10 0.5709, e15 0.5713, e20 0.5741, e25 0.5811, e30 0.5908, e35 0.5962, e40 0.6020
- A0 2021-Q1: e5 0.5864, e10 0.5847, e15 0.5889, e20 0.5902, e25 0.5941, e30 0.5998, e35 0.6059
- A0 2021-Q2: e5 0.5170, e10 0.5162, e15 0.5187, e20 0.5231, e25 0.5299, e30 0.5341, e35 0.5366
- A0 2021-Q3: e5 0.5049, e10 0.5010, e15 0.5045, e20 0.5069, e25 0.5134, e30 0.5187, e35 0.5243, e40 0.5289
- A1 2020-Q4: e5 0.5810, e10 0.5721, e15 0.5738, e20 0.5794, e25 0.5878, e30 0.5936, e35 0.5995, e40 0.6071
- A1 2021-Q1: e5 0.5921, e10 0.5947, e15 0.6050, e20 0.6035, e25 0.6062, e30 0.6143, e35 0.6190
- A1 2021-Q2: e5 0.5181, e10 0.5204, e15 0.5229, e20 0.5278, e25 0.5284, e30 0.5337, e35 0.5417
- A1 2021-Q3: e5 0.5075, e10 0.5045, e15 0.5069, e20 0.5073, e25 0.5148, e30 0.5150, e35 0.5240, e40 0.5260
- A2 2020-Q4: e5 0.5809, e10 0.5735, e15 0.5718, e20 0.5808, e25 0.5865, e30 0.5982, e35 0.5990, e40 0.6096
- A2 2021-Q1: e5 0.5852, e10 0.5869, e15 0.5918, e20 0.5945, e25 0.5983, e30 0.6117, e35 0.6152
- A2 2021-Q2: e5 0.5159, e10 0.5170, e15 0.5198, e20 0.5252, e25 0.5291, e30 0.5386, e35 0.5435
- A2 2021-Q3: e5 0.5051, e10 0.5040, e15 0.5066, e20 0.5085, e25 0.5120, e30 0.5156, e35 0.5238, e40 0.5256
- A3 2020-Q4: e5 0.5787, e10 0.5745, e15 0.5765, e20 0.5838, e25 0.5921, e30 0.5988, e35 0.6068, e40 0.6194
- A3 2021-Q1: e5 0.5907, e10 0.5945, e15 0.6032, e20 0.6025, e25 0.6125, e30 0.6198, e35 0.6312
- A3 2021-Q2: e5 0.5188, e10 0.5198, e15 0.5251, e20 0.5285, e25 0.5330, e30 0.5424, e35 0.5525
- A3 2021-Q3: e5 0.5053, e10 0.5040, e15 0.5073, e20 0.5103, e25 0.5149, e30 0.5214, e35 0.5302

## 8. Attention weights (A2, A3; final encoders on evaluation windows; mean over seeds and quarters; descriptive)

| Arm | slice | normalised entropy (1 = uniform) | weight on days with no observed modality | those days' share of valid days | weight on u−1, u−2, u−3 |
|---|---:|---:|---:|---:|---|
| A2 | 3 | 0.9963 | 0.0803 | 0.0848 | 0.334, 0.333, 0.333 |
| A2 | 7 | 0.9888 | 0.0789 | 0.0944 | 0.146, 0.144, 0.143 |
| A2 | 14 | 0.9778 | 0.0758 | 0.1094 | 0.078, 0.076, 0.074 |
| A2 | 28 | 0.9803 | 0.0852 | 0.1276 | 0.040, 0.039, 0.039 |
| A3 | 3 | 0.9918 | 0.0841 | 0.0848 | 0.334, 0.332, 0.334 |
| A3 | 7 | 0.9952 | 0.0910 | 0.0944 | 0.144, 0.143, 0.143 |
| A3 | 14 | 0.9909 | 0.0917 | 0.1094 | 0.074, 0.073, 0.073 |
| A3 | 28 | 0.9846 | 0.1045 | 0.1276 | 0.038, 0.038, 0.038 |

Window-means projection, Frobenius norm per feature block (A1, A3; mean over seeds and quarters):

| Arm | m28 | m3−m28 | m7−m28 | m14−m28 | fractions |
|---|---:|---:|---:|---:|---:|
| A1 | 1.3634 | 1.0015 | 1.0307 | 1.2796 | 0.1990 |
| A3 | 1.1635 | 1.0275 | 1.0368 | 1.2702 | 0.1818 |

## 9. Counts

| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | windows with NYS days (H=28) |
|---|---:|---:|---:|---:|---:|---:|
| 2020-Q4 | 4672 | 3362 | 1114 | 1950 | 35 | 8.5% |
| 2021-Q1 | 6759 | 5824 | 759 | 2556 | 41 | 6.6% |
| 2021-Q2 | 9150 | 7657 | 1278 | 2397 | 42 | 5.6% |
| 2021-Q3 | 11563 | 10261 | 1110 | 2830 | 47 | 4.9% |

## 10. Selection record (new fits)

- A1 2020-Q4 s0: encoder epoch 10 (run 40), readout stop 30, blend [0.6, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0], inner 0.53318, 126.5s
- A1 2020-Q4 s1: encoder epoch 10 (run 40), readout stop 38, blend [0.6, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0], inner 0.53404, 133.3s
- A1 2020-Q4 s2: encoder epoch 10 (run 40), readout stop 65, blend [0.5, 0.2, 0.5, 0.5, 1.0, 0.8, 1.0], inner 0.53261, 131.2s
- A1 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 24, blend [0.5, 0.4, 0.3, 0.4, 1.0, 0.2, 0.2], inner 0.57388, 213.7s
- A1 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 40, blend [0.3, 0.3, 0.4, 0.4, 1.0, 0.2, 0.1], inner 0.57692, 166.9s
- A1 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 13, blend [0.6, 0.4, 0.2, 0.4, 1.0, 0.1, 0.1], inner 0.57454, 207.0s
- A1 2021-Q2 s0: encoder epoch 5 (run 35), readout stop 30, blend [0.4, 0.5, 0.2, 0.3, 1.0, 1.0, 1.0], inner 0.49439, 222.6s
- A1 2021-Q2 s1: encoder epoch 5 (run 35), readout stop 53, blend [0.5, 0.7, 0.2, 0.4, 1.0, 0.7, 1.0], inner 0.49500, 221.5s
- A1 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.5, 0.5, 0.3, 0.3, 1.0, 1.0, 1.0], inner 0.49616, 213.3s
- A1 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 32, blend [0.4, 0.0, 0.3, 1.0, 1.0, 0.3, 0.7], inner 0.48711, 358.1s
- A1 2021-Q3 s1: encoder epoch 15 (run 45), readout stop 11, blend [0.4, 0.1, 0.2, 1.0, 1.0, 0.4, 1.0], inner 0.48598, 420.0s
- A1 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 22, blend [0.4, 0.0, 0.1, 1.0, 1.0, 0.4, 1.0], inner 0.48561, 348.0s
- A2 2020-Q4 s0: encoder epoch 15 (run 45), readout stop 25, blend [0.5, 0.2, 0.3, 0.4, 1.0, 1.0, 1.0], inner 0.53015, 174.0s
- A2 2020-Q4 s1: encoder epoch 15 (run 45), readout stop 22, blend [0.6, 0.3, 0.5, 0.4, 1.0, 1.0, 1.0], inner 0.53283, 174.0s
- A2 2020-Q4 s2: encoder epoch 10 (run 40), readout stop 65, blend [0.4, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0], inner 0.53237, 144.1s
- A2 2021-Q1 s0: encoder epoch 10 (run 40), readout stop 11, blend [0.3, 0.2, 0.2, 0.3, 1.0, 0.1, 0.2], inner 0.57061, 229.4s
- A2 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 54, blend [0.3, 0.2, 0.3, 0.5, 1.0, 0.0, 0.1], inner 0.57379, 188.3s
- A2 2021-Q1 s2: encoder epoch 10 (run 40), readout stop 11, blend [0.5, 0.2, 0.1, 0.3, 1.0, 0.0, 0.4], inner 0.57272, 226.0s
- A2 2021-Q2 s0: encoder epoch 10 (run 40), readout stop 61, blend [0.4, 0.5, 0.3, 0.2, 1.0, 0.6, 1.0], inner 0.49412, 304.8s
- A2 2021-Q2 s1: encoder epoch 5 (run 35), readout stop 25, blend [0.4, 0.9, 0.4, 0.3, 1.0, 0.5, 1.0], inner 0.49554, 238.4s
- A2 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.4, 0.4, 0.3, 1.0, 1.0, 1.0], inner 0.49609, 238.0s
- A2 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 23, blend [0.3, 0.1, 0.1, 1.0, 1.0, 0.4, 0.6], inner 0.48588, 387.3s
- A2 2021-Q3 s1: encoder epoch 15 (run 45), readout stop 6, blend [0.4, 0.0, 0.3, 1.0, 1.0, 0.4, 0.6], inner 0.48391, 472.2s
- A2 2021-Q3 s2: encoder epoch 10 (run 40), readout stop 6, blend [0.4, 0.0, 0.3, 1.0, 1.0, 0.4, 1.0], inner 0.48281, 380.4s
- A3 2020-Q4 s0: encoder epoch 15 (run 45), readout stop 25, blend [0.4, 0.3, 0.4, 0.4, 1.0, 1.0, 1.0], inner 0.53177, 178.6s
- A3 2020-Q4 s1: encoder epoch 10 (run 40), readout stop 50, blend [0.5, 0.3, 0.5, 0.4, 1.0, 1.0, 1.0], inner 0.53381, 147.5s
- A3 2020-Q4 s2: encoder epoch 10 (run 40), readout stop 43, blend [0.6, 0.3, 0.4, 0.5, 1.0, 1.0, 1.0], inner 0.53415, 149.1s
- A3 2021-Q1 s0: encoder epoch 5 (run 35), readout stop 24, blend [0.5, 0.4, 0.3, 0.3, 1.0, 0.1, 0.2], inner 0.57525, 188.3s
- A3 2021-Q1 s1: encoder epoch 5 (run 35), readout stop 19, blend [0.4, 0.4, 0.4, 0.4, 0.4, 0.2, 0.2], inner 0.57917, 188.6s
- A3 2021-Q1 s2: encoder epoch 5 (run 35), readout stop 14, blend [0.4, 0.3, 0.2, 0.4, 1.0, 0.0, 0.3], inner 0.57482, 191.5s
- A3 2021-Q2 s0: encoder epoch 5 (run 35), readout stop 54, blend [0.5, 0.4, 0.2, 0.2, 1.0, 1.0, 1.0], inner 0.49249, 254.7s
- A3 2021-Q2 s1: encoder epoch 10 (run 40), readout stop 6, blend [0.4, 1.0, 0.3, 0.4, 1.0, 0.7, 1.0], inner 0.49667, 310.1s
- A3 2021-Q2 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.5, 0.6, 0.3, 0.2, 1.0, 1.0, 1.0], inner 0.49616, 253.5s
- A3 2021-Q3 s0: encoder epoch 10 (run 40), readout stop 32, blend [0.4, 0.1, 0.2, 1.0, 1.0, 0.3, 1.0], inner 0.48688, 416.0s
- A3 2021-Q3 s1: encoder epoch 15 (run 45), readout stop 5, blend [0.4, 0.0, 0.3, 1.0, 1.0, 0.3, 1.0], inner 0.48451, 486.8s
- A3 2021-Q3 s2: encoder epoch 5 (run 35), readout stop 11, blend [0.4, 0.0, 0.2, 1.0, 1.0, 0.5, 1.0], inner 0.48884, 329.1s
