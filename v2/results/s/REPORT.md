# Stage S: the full V2 spec front end

Protocol `v2/protocols/S.md` (sha256 `b34042d237e5cd30…`). Development data only (≤ 2021-09-30). Guard denials: 0. Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Configurations: 1 new (S1); running total **14/15**. Nothing chosen on evaluation data. On the secondary metric, the contrasts cited as evidence are those vs V1 final and the 7-day mean; contrasts vs the 7-day median are labelled (the median is not RMSE-optimal). S1 changes the encoders, missing tokens, metadata + FiLM and fusion together: no per-block attribution.

## Outcome

- **Stage S is null.** null: S* = S0; no confirmatory test; V2-INC remains incumbent.
- S1 − V2-INC (reported regardless of selection): primary +0.0054 [+0.0026, +0.0081], 0/4 quarters favour S1; secondary +0.0054 [+0.0035, +0.0072], 0/4.
- Incumbent after stage S: **V2-INC**.

## 1. Checks (§4)

- S0 retrained through the stage-S runner (2020-Q4, seed 0) vs the cached T-14 fit: predictions identical True (max diff 0); fields identical True.
- S0 = V2-INC reused: rounded primary, unrounded secondary and rounded inner scores reproduce stage RI exactly (checked per quarter and seed).
- S1 at init on 4672 real 2020-Q4 training-side windows (seed 0): FiLM identity exact True; fusion gates exactly 1 True; EMA target = online wellness encoder True.
- Parameters (online trainable): S0 73,351, S1 62,521 (S1 parts: training_encoder 3,296, wellness_encoder 4,832, metadata_encoder 224, film 4,352, fusion 15,954, gru 24,960, predictor 8,448, aux_head 455).

## 2. Selection on the inner slice (rounded MAE)

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.482519 | 0.512267 | 0.440191 | 0.432889 | 0.466967 |
| S1 = V2 spec front end | 0.480711 | 0.516605 | 0.448512 | 0.432475 | 0.469576 |
- S1 vs current S0: inner gain -0.00261 → rejected
- **S\* = S0**. null: S* = S0; no confirmatory test; V2-INC remains incumbent.

## 3. Scores (mean over quarters)

| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |
|---|---:|---|---:|---:|---|
| S0 = V2-INC (V1 front end) | **0.472160** | 0.470214, 0.476277, 0.469990 | 0.531851 | 0.720437 | 0.717273, 0.724934, 0.719102 |
| S1 = V2 spec front end | **0.477574** | 0.477812, 0.479181, 0.475729 | 0.535912 | 0.725873 | 0.726031, 0.727665, 0.723923 |
| 7-day median | **0.492955** | 0.492955 | 0.491785 | 0.787978 | 0.787978 |
| V1 final (R0) | **0.477006** | 0.477879, 0.476358, 0.476782 | 0.535987 | 0.726725 | 0.727408, 0.726474, 0.726294 |
| 7-day mean | **0.498589** | 0.498589 | 0.540734 | 0.749307 | 0.749307 |

Per quarter, primary (secondary):

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.488823 (0.737954) | 0.462713 (0.707208) | 0.445675 (0.675674) | 0.491430 (0.760911) |
| S1 = V2 spec front end | 0.495979 (0.742843) | 0.465157 (0.710362) | 0.452629 (0.683724) | 0.496531 (0.766564) |
| 7-day median | 0.507960 (0.802721) | 0.481323 (0.774117) | 0.462258 (0.736571) | 0.520280 (0.838503) |
| V1 final (R0) | 0.493471 (0.744748) | 0.463228 (0.711199) | 0.451135 (0.681398) | 0.500191 (0.769556) |
| 7-day mean | 0.518100 (0.769674) | 0.481877 (0.731246) | 0.467063 (0.700029) | 0.527314 (0.796280) |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | metric | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---|---:|---|---:|---|
| S1 - V2-INC | primary | +0.0072 [+0.0027, +0.0119] | +0.0024 [-0.0029, +0.0071] | +0.0070 [+0.0021, +0.0116] | +0.0051 [+0.0010, +0.0098] | +0.0054 | [+0.0026, +0.0081] | 0/4 | descriptive |
| S1 - V2-INC | secondary | +0.0049 [+0.0025, +0.0071] | +0.0032 [+0.0003, +0.0061] | +0.0080 [+0.0046, +0.0121] | +0.0057 [+0.0030, +0.0087] | +0.0054 | [+0.0035, +0.0072] | 0/4 | descriptive |
| S1 - 7-day median | primary | -0.0120 [-0.0222, -0.0014] | -0.0162 [-0.0291, -0.0031] | -0.0096 [-0.0164, -0.0031] | -0.0237 [-0.0330, -0.0144] | -0.0154 | [-0.0228, -0.0085] | 4/4 | descriptive |
| S1 - 7-day median | secondary (median not RMSE-optimal) | -0.0599 [-0.0727, -0.0463] | -0.0638 [-0.0808, -0.0460] | -0.0528 [-0.0638, -0.0416] | -0.0719 [-0.0849, -0.0588] | -0.0621 | [-0.0731, -0.0514] | 4/4 | descriptive |
| S1 - V1 final | primary | +0.0025 [-0.0016, +0.0071] | +0.0019 [-0.0067, +0.0084] | +0.0015 [-0.0022, +0.0049] | -0.0037 [-0.0069, -0.0003] | +0.0006 | [-0.0022, +0.0031] | 1/4 | descriptive |
| S1 - V1 final | secondary | -0.0019 [-0.0056, +0.0018] | -0.0008 [-0.0058, +0.0034] | +0.0023 [+0.0002, +0.0046] | -0.0030 [-0.0054, -0.0007] | -0.0009 | [-0.0028, +0.0009] | 3/4 | descriptive |
| S1 - 7-day mean | primary | -0.0221 [-0.0322, -0.0134] | -0.0167 [-0.0266, -0.0066] | -0.0144 [-0.0203, -0.0078] | -0.0308 [-0.0396, -0.0217] | -0.0210 | [-0.0268, -0.0156] | 4/4 | descriptive |
| S1 - 7-day mean | secondary | -0.0268 [-0.0362, -0.0178] | -0.0209 [-0.0325, -0.0097] | -0.0163 [-0.0215, -0.0108] | -0.0297 [-0.0390, -0.0208] | -0.0234 | [-0.0305, -0.0167] | 4/4 | descriptive |

Representation-level (CI excludes 0 in the same direction on both metrics):

- S1 - V2-INC: yes (favours second)
- S1 - 7-day median: yes (favours first) — secondary vs median: median is not RMSE-optimal
- S1 - V1 final: no
- S1 - 7-day mean: yes (favours first)

## Per-target primary (rounded MAE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.4546 | 0.4987 | 0.6504 | 0.5118 | 0.3122 | 0.5239 | 0.3535 |
| S1 = V2 spec front end | 0.4518 | 0.5114 | 0.6582 | 0.5226 | 0.3122 | 0.5315 | 0.3553 |
| 7-day median | 0.4899 | 0.5504 | 0.6459 | 0.5358 | 0.3161 | 0.5557 | 0.3570 |
| V1 final (R0) | 0.4656 | 0.5003 | 0.6607 | 0.5140 | 0.3122 | 0.5320 | 0.3542 |
| 7-day mean | 0.4933 | 0.5609 | 0.6786 | 0.5383 | 0.3122 | 0.5511 | 0.3557 |

## Per-target secondary (RMSE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.6490 | 0.7782 | 0.8741 | 0.7886 | 0.5613 | 0.7656 | 0.6263 |
| S1 = V2 spec front end | 0.6513 | 0.7923 | 0.8812 | 0.7949 | 0.5613 | 0.7735 | 0.6266 |
| 7-day median | 0.7286 | 0.8961 | 0.9282 | 0.8568 | 0.5836 | 0.8653 | 0.6572 |
| V1 final (R0) | 0.6640 | 0.7848 | 0.8854 | 0.7896 | 0.5613 | 0.7760 | 0.6260 |
| 7-day mean | 0.6974 | 0.8403 | 0.9137 | 0.8121 | 0.5613 | 0.7940 | 0.6265 |

## Within-athlete SD ratio, prediction / truth (unrounded), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.4818 | 0.3757 | 0.2770 | 0.3572 | 0.6056 | 0.4790 | 0.5340 |
| S1 = V2 spec front end | 0.4961 | 0.3866 | 0.2947 | 0.3926 | 0.6056 | 0.4852 | 0.5314 |
| 7-day median | 0.6503 | 0.6906 | 0.4837 | 0.6511 | 0.7111 | 0.7428 | 0.6923 |
| V1 final (R0) | 0.5139 | 0.3904 | 0.3121 | 0.3824 | 0.6056 | 0.5032 | 0.5566 |
| 7-day mean | 0.5843 | 0.5082 | 0.4306 | 0.4779 | 0.6056 | 0.5546 | 0.5920 |

## Athlete-bias share of MSE (unrounded)

| Arm | bias share |
|---|---:|
| S0 = V2-INC (V1 front end) | 4.94% |
| S1 = V2 spec front end | 5.04% |
| 7-day median | 5.14% |
| V1 final (R0) | 5.07% |
| 7-day mean | 3.65% |

## Swing vs stable (rounded predictions; mean over quarters)

**Rule 1: |y − 7-day mean| ≥ 1 training SD**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.2195 | 38.0% | 1.5143 | 62.0% |
| S1 = V2 spec front end | 0.2187 | 37.8% | 1.5403 | 62.2% |
| 7-day median | 0.2113 | 35.4% | 1.6442 | 64.6% |
| V1 final (R0) | 0.2189 | 37.6% | 1.5367 | 62.4% |
| 7-day mean | 0.2152 | 36.0% | 1.6504 | 64.0% |

**Rule 2: per-target terciles, training-side thresholds**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.0622 | 4.3% | 0.2622 | 16.0% | 1.2326 | 79.8% |
| S1 = V2 spec front end | 0.0569 | 4.0% | 0.2561 | 15.5% | 1.2600 | 80.4% |
| 7-day median | 0.0226 | 1.6% | 0.2597 | 15.2% | 1.3464 | 83.2% |
| V1 final (R0) | 0.0554 | 3.8% | 0.2598 | 15.7% | 1.2567 | 80.5% |
| 7-day mean | 0.0183 | 1.5% | 0.2559 | 14.6% | 1.3721 | 83.9% |

**Rule 3: V1 diagnostic, window mean over targets, evaluation terciles**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| S0 = V2-INC (V1 front end) | 0.1703 | 10.7% | 0.3910 | 28.5% | 0.8092 | 60.8% |
| S1 = V2 spec front end | 0.1713 | 10.6% | 0.3929 | 28.5% | 0.8184 | 60.8% |
| 7-day median | 0.1625 | 9.8% | 0.4068 | 28.3% | 0.8575 | 61.9% |
| V1 final (R0) | 0.1712 | 10.6% | 0.3921 | 28.4% | 0.8174 | 61.0% |
| 7-day mean | 0.1637 | 10.1% | 0.4121 | 28.5% | 0.8568 | 61.4% |

## Block usage of S1 (final encoders, evaluation windows, seed means)

FiLM: mean |γ − 1| and mean |β| over observed days of the modality (0 = identity). Gates: 1 + tanh(·), 1 = neutral. Missing-token share: missing features among observed days of the modality.

| Quarter | gt_mean | gt_sd | gw_mean | gw_sd | film_t_scale_mean | film_t_shift_mean | film_w_scale_mean | film_w_shift_mean | missing_token_share_training | missing_token_share_wellness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2020-Q4 | 1.1846 | 0.1849 | 1.2934 | 0.1620 | 0.0986 | 0.0385 | 0.1787 | 0.0380 | 0.0000 | 0.0001 |
| 2021-Q1 | 1.1637 | 0.1694 | 1.3344 | 0.1631 | 0.1030 | 0.0405 | 0.1890 | 0.0474 | 0.0000 | 0.0014 |
| 2021-Q2 | 1.1337 | 0.1721 | 1.2619 | 0.1438 | 0.0690 | 0.0364 | 0.1556 | 0.0442 | 0.0000 | 0.0011 |
| 2021-Q3 | 1.0622 | 0.1269 | 1.2181 | 0.1360 | 0.0533 | 0.0309 | 0.1414 | 0.0352 | 0.0000 | 0.0003 |

## Learning curves and selection record

| Arm | Quarter | best epoch per seed | epochs run | readout stop | blend weights (seed 0) |
|---|---|---|---|---|---|
| S0 | 2020-Q4 | 10, 15, 15 | 40, 45, 45 | 65, 20, 24 | [0.5, 0.3, 0.3, 0.5, 1.0, 0.9, 1.0] |
| S0 | 2021-Q1 | 10, 5, 10 | 40, 35, 40 | 24, 54, 11 | [0.4, 0.3, 0.2, 0.2, 1.0, 0.1, 0.2] |
| S0 | 2021-Q2 | 10, 5, 5 | 40, 35, 35 | 25, 61, 11 | [0.3, 0.5, 0.3, 0.4, 1.0, 0.6, 1.0] |
| S0 | 2021-Q3 | 10, 10, 10 | 40, 40, 40 | 11, 11, 11 | [0.3, 0.0, 0.3, 1.0, 1.0, 0.2, 1.0] |
| S1 | 2020-Q4 | 20, 20, 15 | 50, 50, 45 | 38, 25, 30 | [0.4, 0.2, 0.6, 0.7, 1.0, 1.0, 1.0] |
| S1 | 2021-Q1 | 15, 15, 20 | 45, 45, 50 | 21, 11, 40 | [0.4, 0.4, 0.4, 0.7, 1.0, 0.2, 0.1] |
| S1 | 2021-Q2 | 20, 15, 10 | 50, 45, 40 | 12, 6, 36 | [0.4, 1.0, 0.7, 0.7, 1.0, 1.0, 1.0] |
| S1 | 2021-Q3 | 20, 10, 10 | 50, 40, 40 | 18, 22, 18 | [0.4, 0.2, 0.7, 1.0, 1.0, 0.4, 1.0] |

Inner-slice Ridge-probe curves (seed mean over epochs all seeds reached):

- S0 2020-Q4: e5 0.5800, e10 0.5708, e15 0.5709, e20 0.5726, e25 0.5768, e30 0.5880, e35 0.5895, e40 0.5957
- S0 2021-Q1: e5 0.5918, e10 0.5892, e15 0.5934, e20 0.5959, e25 0.5978, e30 0.6049, e35 0.6122
- S0 2021-Q2: e5 0.5200, e10 0.5190, e15 0.5202, e20 0.5235, e25 0.5294, e30 0.5326, e35 0.5375
- S0 2021-Q3: e5 0.5088, e10 0.5051, e15 0.5080, e20 0.5092, e25 0.5169, e30 0.5191, e35 0.5262, e40 0.5299
- S1 2020-Q4: e5 0.6069, e10 0.5987, e15 0.5919, e20 0.5921, e25 0.5966, e30 0.6071, e35 0.6110, e40 0.6227, e45 0.6347
- S1 2021-Q1: e5 0.6180, e10 0.6125, e15 0.6080, e20 0.6096, e25 0.6169, e30 0.6260, e35 0.6338, e40 0.6404, e45 0.6528
- S1 2021-Q2: e5 0.5550, e10 0.5447, e15 0.5443, e20 0.5459, e25 0.5500, e30 0.5542, e35 0.5554, e40 0.5637
- S1 2021-Q3: e5 0.5289, e10 0.5197, e15 0.5212, e20 0.5208, e25 0.5261, e30 0.5309, e35 0.5373, e40 0.5453
