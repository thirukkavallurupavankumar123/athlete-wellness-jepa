# Stage L: training objective under the decision-19 frame

Protocol `v2/protocols/L.md` (sha256 `58ce2515335b26ab…`). Development data only (≤ 2021-09-30). Guard denials: 0. Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Configurations: 2 new (L1, L2); running total **13/15**. Nothing chosen on evaluation data. On the secondary metric, the contrasts cited as evidence are those vs V1 final and the 7-day mean; contrasts vs the 7-day median are labelled (the median is not RMSE-optimal).

## Outcome

- **Stage L is null.** null: L* = L0; no confirmatory test; V2-INC remains incumbent.
- Pre-registered **JEPA value** (L2 − L0; positive = JEPA helps): primary -0.0012 [-0.0036, +0.0011], 3/4 quarters favour L2; secondary -0.0002 [-0.0017, +0.0014], 3/4.
- Incumbent after stage L: **V2-INC**.

## 1. Checks (§4)

- L0 retrained through the stage-L runner (2020-Q4, seed 0) vs the cached T-14 fit: predictions identical True (max diff 0); fields identical True.
- L0 = V2-INC reused: rounded primary, unrounded secondary and rounded inner scores reproduce stage RI exactly (checked per quarter and seed).

## 2. Selection on the inner slice (rounded MAE)

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.482519 | 0.512267 | 0.440191 | 0.432889 | 0.466967 |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.484483 | 0.506514 | 0.440395 | 0.437527 | 0.467230 |
| L2 supervised-only (head MSE; L3) | 0.484143 | 0.510513 | 0.437635 | 0.433836 | 0.466532 |
- L1 vs current L0: inner gain -0.00026 → rejected
- L2 vs current L0: inner gain +0.00043 → rejected
- **L\* = L0**. null: L* = L0; no confirmatory test; V2-INC remains incumbent.

## 3. Scores (mean over quarters)

| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |
|---|---:|---|---:|---:|---|
| L0 = V2-INC (V1 JEPA + 0.3 head) | **0.472160** | 0.470214, 0.476277, 0.469990 | 0.531851 | 0.720437 | 0.717273, 0.724934, 0.719102 |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | **0.473677** | 0.473835, 0.471767, 0.475429 | 0.532414 | 0.722036 | 0.721946, 0.721328, 0.722834 |
| L2 supervised-only (head MSE; L3) | **0.470924** | 0.468910, 0.470291, 0.473571 | 0.531949 | 0.720205 | 0.718748, 0.720306, 0.721561 |
| 7-day median | **0.492955** | 0.492955 | 0.491785 | 0.787978 | 0.787978 |
| V1 final (R0) | **0.477006** | 0.477879, 0.476358, 0.476782 | 0.535987 | 0.726725 | 0.727408, 0.726474, 0.726294 |
| 7-day mean | **0.498589** | 0.498589 | 0.540734 | 0.749307 | 0.749307 |

Per quarter, primary (secondary):

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.488823 (0.737954) | 0.462713 (0.707208) | 0.445675 (0.675674) | 0.491430 (0.760911) |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.492212 (0.742676) | 0.461104 (0.706949) | 0.449410 (0.676590) | 0.491982 (0.761928) |
| L2 supervised-only (head MSE; L3) | 0.492655 (0.743306) | 0.455952 (0.704590) | 0.444764 (0.673368) | 0.490323 (0.759555) |
| 7-day median | 0.507960 (0.802721) | 0.481323 (0.774117) | 0.462258 (0.736571) | 0.520280 (0.838503) |
| V1 final (R0) | 0.493471 (0.744748) | 0.463228 (0.711199) | 0.451135 (0.681398) | 0.500191 (0.769556) |
| 7-day mean | 0.518100 (0.769674) | 0.481877 (0.731246) | 0.467063 (0.700029) | 0.527314 (0.796280) |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | metric | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---|---:|---|---:|---|
| JEPA value: L2 - L0 | primary | +0.0038 [+0.0003, +0.0075] | -0.0068 [-0.0121, -0.0022] | -0.0009 [-0.0051, +0.0030] | -0.0011 [-0.0059, +0.0031] | -0.0012 | [-0.0036, +0.0011] | 3/4 | descriptive |
| JEPA value: L2 - L0 | secondary | +0.0054 [+0.0027, +0.0088] | -0.0026 [-0.0051, -0.0003] | -0.0023 [-0.0040, -0.0007] | -0.0014 [-0.0036, +0.0008] | -0.0002 | [-0.0017, +0.0014] | 3/4 | descriptive |
| L1 - L0 | primary | +0.0034 [+0.0005, +0.0065] | -0.0016 [-0.0065, +0.0036] | +0.0037 [+0.0010, +0.0068] | +0.0006 [-0.0022, +0.0034] | +0.0015 | [-0.0002, +0.0033] | 1/4 | descriptive |
| L1 - L0 | secondary | +0.0047 [+0.0030, +0.0068] | -0.0003 [-0.0034, +0.0031] | +0.0009 [-0.0008, +0.0023] | +0.0010 [-0.0010, +0.0031] | +0.0016 | [+0.0004, +0.0029] | 1/4 | descriptive |
| L2 - L1 | primary | +0.0004 [-0.0017, +0.0026] | -0.0052 [-0.0114, -0.0004] | -0.0046 [-0.0090, -0.0012] | -0.0017 [-0.0053, +0.0019] | -0.0028 | [-0.0048, -0.0010] | 3/4 | descriptive |
| L2 - L1 | secondary | +0.0006 [-0.0010, +0.0025] | -0.0024 [-0.0044, -0.0006] | -0.0032 [-0.0053, -0.0015] | -0.0024 [-0.0047, -0.0000] | -0.0018 | [-0.0028, -0.0009] | 3/4 | descriptive |
| L1 - 7-day median | primary | -0.0157 [-0.0260, -0.0057] | -0.0202 [-0.0320, -0.0084] | -0.0128 [-0.0224, -0.0031] | -0.0283 [-0.0377, -0.0190] | -0.0193 | [-0.0268, -0.0123] | 4/4 | descriptive |
| L1 - 7-day median | secondary (median not RMSE-optimal) | -0.0600 [-0.0733, -0.0457] | -0.0672 [-0.0852, -0.0482] | -0.0600 [-0.0728, -0.0476] | -0.0766 [-0.0903, -0.0636] | -0.0659 | [-0.0774, -0.0546] | 4/4 | descriptive |
| L1 - V1 final | primary | -0.0013 [-0.0048, +0.0022] | -0.0021 [-0.0061, +0.0016] | -0.0017 [-0.0056, +0.0022] | -0.0082 [-0.0113, -0.0052] | -0.0033 | [-0.0053, -0.0013] | 4/4 | descriptive |
| L1 - V1 final | secondary | -0.0021 [-0.0051, +0.0015] | -0.0043 [-0.0065, -0.0020] | -0.0048 [-0.0072, -0.0026] | -0.0076 [-0.0096, -0.0059] | -0.0047 | [-0.0059, -0.0035] | 4/4 | descriptive |
| L1 - 7-day mean | primary | -0.0259 [-0.0372, -0.0162] | -0.0208 [-0.0310, -0.0109] | -0.0177 [-0.0274, -0.0069] | -0.0353 [-0.0445, -0.0261] | -0.0249 | [-0.0311, -0.0187] | 4/4 | descriptive |
| L1 - 7-day mean | secondary | -0.0270 [-0.0368, -0.0170] | -0.0243 [-0.0361, -0.0130] | -0.0234 [-0.0316, -0.0157] | -0.0344 [-0.0442, -0.0254] | -0.0273 | [-0.0351, -0.0198] | 4/4 | descriptive |
| L2 - 7-day median | primary | -0.0153 [-0.0255, -0.0052] | -0.0254 [-0.0369, -0.0146] | -0.0175 [-0.0266, -0.0096] | -0.0300 [-0.0393, -0.0209] | -0.0220 | [-0.0296, -0.0150] | 4/4 | descriptive |
| L2 - 7-day median | secondary (median not RMSE-optimal) | -0.0594 [-0.0732, -0.0446] | -0.0695 [-0.0875, -0.0511] | -0.0632 [-0.0762, -0.0505] | -0.0789 [-0.0933, -0.0655] | -0.0678 | [-0.0797, -0.0559] | 4/4 | descriptive |
| L2 - V1 final | primary | -0.0008 [-0.0042, +0.0029] | -0.0073 [-0.0143, -0.0016] | -0.0064 [-0.0108, -0.0023] | -0.0099 [-0.0151, -0.0053] | -0.0061 | [-0.0086, -0.0036] | 4/4 | descriptive |
| L2 - V1 final | secondary | -0.0014 [-0.0052, +0.0029] | -0.0066 [-0.0097, -0.0038] | -0.0080 [-0.0112, -0.0052] | -0.0100 [-0.0137, -0.0069] | -0.0065 | [-0.0082, -0.0049] | 4/4 | descriptive |
| L2 - 7-day mean | primary | -0.0254 [-0.0369, -0.0157] | -0.0259 [-0.0346, -0.0176] | -0.0223 [-0.0314, -0.0140] | -0.0370 [-0.0459, -0.0279] | -0.0277 | [-0.0337, -0.0218] | 4/4 | descriptive |
| L2 - 7-day mean | secondary | -0.0264 [-0.0365, -0.0154] | -0.0267 [-0.0382, -0.0157] | -0.0267 [-0.0350, -0.0190] | -0.0367 [-0.0472, -0.0275] | -0.0291 | [-0.0373, -0.0214] | 4/4 | descriptive |

Representation-level (CI excludes 0 in the same direction on both metrics):

- JEPA value: L2 - L0: no
- L1 - L0: no
- L2 - L1: yes (favours first)
- L1 - 7-day median: yes (favours first) — secondary vs median: median is not RMSE-optimal
- L1 - V1 final: yes (favours first)
- L1 - 7-day mean: yes (favours first)
- L2 - 7-day median: yes (favours first) — secondary vs median: median is not RMSE-optimal
- L2 - V1 final: yes (favours first)
- L2 - 7-day mean: yes (favours first)

## Per-target primary (rounded MAE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.4546 | 0.4987 | 0.6504 | 0.5118 | 0.3122 | 0.5239 | 0.3535 |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.4550 | 0.4966 | 0.6509 | 0.5154 | 0.3122 | 0.5345 | 0.3512 |
| L2 supervised-only (head MSE; L3) | 0.4499 | 0.4880 | 0.6514 | 0.5147 | 0.3122 | 0.5312 | 0.3491 |
| 7-day median | 0.4899 | 0.5504 | 0.6459 | 0.5358 | 0.3161 | 0.5557 | 0.3570 |
| V1 final (R0) | 0.4656 | 0.5003 | 0.6607 | 0.5140 | 0.3122 | 0.5320 | 0.3542 |
| 7-day mean | 0.4933 | 0.5609 | 0.6786 | 0.5383 | 0.3122 | 0.5511 | 0.3557 |

## Per-target secondary (RMSE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.6490 | 0.7782 | 0.8741 | 0.7886 | 0.5613 | 0.7656 | 0.6263 |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.6515 | 0.7747 | 0.8750 | 0.7892 | 0.5613 | 0.7768 | 0.6258 |
| L2 supervised-only (head MSE; L3) | 0.6487 | 0.7734 | 0.8738 | 0.7861 | 0.5613 | 0.7732 | 0.6249 |
| 7-day median | 0.7286 | 0.8961 | 0.9282 | 0.8568 | 0.5836 | 0.8653 | 0.6572 |
| V1 final (R0) | 0.6640 | 0.7848 | 0.8854 | 0.7896 | 0.5613 | 0.7760 | 0.6260 |
| 7-day mean | 0.6974 | 0.8403 | 0.9137 | 0.8121 | 0.5613 | 0.7940 | 0.6265 |

## Within-athlete SD ratio, prediction / truth (unrounded), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.4818 | 0.3757 | 0.2770 | 0.3572 | 0.6056 | 0.4790 | 0.5340 |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.4853 | 0.3695 | 0.2823 | 0.3719 | 0.6056 | 0.4937 | 0.5515 |
| L2 supervised-only (head MSE; L3) | 0.4910 | 0.3784 | 0.2873 | 0.3619 | 0.6056 | 0.4935 | 0.5554 |
| 7-day median | 0.6503 | 0.6906 | 0.4837 | 0.6511 | 0.7111 | 0.7428 | 0.6923 |
| V1 final (R0) | 0.5139 | 0.3904 | 0.3121 | 0.3824 | 0.6056 | 0.5032 | 0.5566 |
| 7-day mean | 0.5843 | 0.5082 | 0.4306 | 0.4779 | 0.6056 | 0.5546 | 0.5920 |

## Athlete-bias share of MSE (unrounded)

| Arm | bias share |
|---|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 4.94% |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 4.91% |
| L2 supervised-only (head MSE; L3) | 4.72% |
| 7-day median | 5.14% |
| V1 final (R0) | 5.07% |
| 7-day mean | 3.65% |

## Swing vs stable (rounded predictions; mean over quarters)

**Rule 1: |y − 7-day mean| ≥ 1 training SD**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.2195 | 38.0% | 1.5143 | 62.0% |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.2193 | 37.6% | 1.5228 | 62.4% |
| L2 supervised-only (head MSE; L3) | 0.2161 | 37.4% | 1.5195 | 62.6% |
| 7-day median | 0.2113 | 35.4% | 1.6442 | 64.6% |
| V1 final (R0) | 0.2189 | 37.6% | 1.5367 | 62.4% |
| 7-day mean | 0.2152 | 36.0% | 1.6504 | 64.0% |

**Rule 2: per-target terciles, training-side thresholds**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.0622 | 4.3% | 0.2622 | 16.0% | 1.2326 | 79.8% |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.0549 | 3.8% | 0.2650 | 16.0% | 1.2417 | 80.3% |
| L2 supervised-only (head MSE; L3) | 0.0533 | 3.7% | 0.2629 | 15.9% | 1.2368 | 80.4% |
| 7-day median | 0.0226 | 1.6% | 0.2597 | 15.2% | 1.3464 | 83.2% |
| V1 final (R0) | 0.0554 | 3.8% | 0.2598 | 15.7% | 1.2567 | 80.5% |
| 7-day mean | 0.0183 | 1.5% | 0.2559 | 14.6% | 1.3721 | 83.9% |

**Rule 3: V1 diagnostic, window mean over targets, evaluation terciles**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| L0 = V2-INC (V1 JEPA + 0.3 head) | 0.1703 | 10.7% | 0.3910 | 28.5% | 0.8092 | 60.8% |
| L1 hybrid (1.0 head MSE + 0.1 JEPA) | 0.1676 | 10.5% | 0.3938 | 28.5% | 0.8113 | 60.9% |
| L2 supervised-only (head MSE; L3) | 0.1702 | 10.6% | 0.3904 | 28.5% | 0.8062 | 60.9% |
| 7-day median | 0.1625 | 9.8% | 0.4068 | 28.3% | 0.8575 | 61.9% |
| V1 final (R0) | 0.1712 | 10.6% | 0.3921 | 28.4% | 0.8174 | 61.0% |
| 7-day mean | 0.1637 | 10.1% | 0.4121 | 28.5% | 0.8568 | 61.4% |

## Learning curves and selection record

| Arm | Quarter | best epoch per seed | epochs run | readout stop | blend weights (seed 0) |
|---|---|---|---|---|---|
| L0 | 2020-Q4 | 10, 15, 15 | 40, 45, 45 | 65, 20, 24 | [0.5, 0.3, 0.3, 0.5, 1.0, 0.9, 1.0] |
| L0 | 2021-Q1 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 | [0.4, 0.3, 0.2, 0.2, 1.0, 0.1, 0.2] |
| L0 | 2021-Q2 | 10, 5, 5 | 40, 35, 35 | 25, 61, 11 | [0.3, 0.5, 0.3, 0.4, 1.0, 0.6, 1.0] |
| L0 | 2021-Q3 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 | [0.3, 0.0, 0.3, 1.0, 1.0, 0.2, 1.0] |
| L1 | 2020-Q4 | 10, 10, 15 | 40, 40, 45 | 39, 20, 34 | [0.5, 0.4, 0.4, 0.5, 1.0, 1.0, 1.0] |
| L1 | 2021-Q1 | 5, 5, 5 | 35, 35, 35 | 40, 40, 80 | [0.3, 0.1, 0.2, 0.4, 1.0, 0.0, 0.4] |
| L1 | 2021-Q2 | 5, 10, 5 | 35, 40, 35 | 24, 6, 11 | [0.4, 0.6, 0.3, 1.0, 1.0, 1.0, 1.0] |
| L1 | 2021-Q3 | 10, 5, 5 | 40, 35, 35 | 22, 11, 6 | [0.4, 0.0, 0.3, 1.0, 1.0, 0.4, 1.0] |
| L2 | 2020-Q4 | 10, 5, 15 | 40, 35, 45 | 20, 17, 11 | [0.5, 0.4, 0.5, 0.5, 1.0, 0.9, 1.0] |
| L2 | 2021-Q1 | 5, 20, 5 | 35, 50, 35 | 17, 11, 11 | [0.4, 0.3, 0.1, 0.3, 1.0, 0.0, 0.4] |
| L2 | 2021-Q2 | 5, 5, 5 | 35, 35, 35 | 10, 10, 10 | [0.5, 0.4, 0.3, 0.5, 1.0, 1.0, 1.0] |
| L2 | 2021-Q3 | 10, 10, 5 | 40, 40, 35 | 11, 11, 11 | [0.3, 0.0, 0.4, 1.0, 1.0, 0.4, 1.0] |

Inner-slice Ridge-probe curves (seed mean over epochs all seeds reached):

- L0 2020-Q4: e5 0.5800, e10 0.5708, e15 0.5709, e20 0.5726, e25 0.5768, e30 0.5880, e35 0.5895, e40 0.5957
- L0 2021-Q1: e5 0.5918, e10 0.5892, e15 0.5934, e20 0.5959, e25 0.5978, e30 0.6049, e35 0.6122
- L0 2021-Q2: e5 0.5200, e10 0.5190, e15 0.5202, e20 0.5235, e25 0.5294, e30 0.5326, e35 0.5375
- L0 2021-Q3: e5 0.5088, e10 0.5051, e15 0.5080, e20 0.5092, e25 0.5169, e30 0.5191, e35 0.5262, e40 0.5299
- L1 2020-Q4: e5 0.5763, e10 0.5716, e15 0.5749, e20 0.5808, e25 0.5876, e30 0.5968, e35 0.6001, e40 0.6068
- L1 2021-Q1: e5 0.5921, e10 0.5967, e15 0.5998, e20 0.6007, e25 0.6041, e30 0.6084, e35 0.6156
- L1 2021-Q2: e5 0.5184, e10 0.5207, e15 0.5235, e20 0.5280, e25 0.5331, e30 0.5359, e35 0.5435
- L1 2021-Q3: e5 0.5072, e10 0.5078, e15 0.5112, e20 0.5116, e25 0.5153, e30 0.5180, e35 0.5244
- L2 2020-Q4: e5 0.5743, e10 0.5718, e15 0.5732, e20 0.5736, e25 0.5777, e30 0.5825, e35 0.5861
- L2 2021-Q1: e5 0.5896, e10 0.5928, e15 0.5943, e20 0.5956, e25 0.5980, e30 0.6018, e35 0.6083
- L2 2021-Q2: e5 0.5132, e10 0.5189, e15 0.5237, e20 0.5260, e25 0.5308, e30 0.5359, e35 0.5432
- L2 2021-Q3: e5 0.5056, e10 0.5042, e15 0.5088, e20 0.5109, e25 0.5144, e30 0.5180, e35 0.5229

L1 loss components at the last training epoch of the final encoder (seed mean):

- 2020-Q4: forecast 0.5151, alignment 0.2887, prediction_variance 0.0001, online_future_variance 0.0000
- 2021-Q1: forecast 0.5555, alignment 0.3090, prediction_variance 0.0001, online_future_variance 0.0000
- 2021-Q2: forecast 0.5485, alignment 0.3059, prediction_variance 0.0001, online_future_variance 0.0000
- 2021-Q3: forecast 0.5328, alignment 0.3009, prediction_variance 0.0001, online_future_variance 0.0000
