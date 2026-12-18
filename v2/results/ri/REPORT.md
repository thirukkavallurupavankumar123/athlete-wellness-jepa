# Stage RI: incumbent re-selected under the rounded-MAE frame

Protocol `v2/protocols/RI.md` (sha256 `00273120a813230b…`); frame of DECISIONS 19. Development data only (≤ 2021-09-30). Guard denials: 0. Primary = equal-athlete standardized MAE of predictions rounded to valid answers (training-side grids; ties down); secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds scored separately and averaged. Configurations: 1 new (RI-D2 rounded); running total **11/15**. Nothing chosen on evaluation data.

## Outcome

- **RI\* = RI-D0** (inner rounded gain of RI-D2 over RI-D0: -0.00009; margin 0.002).
- Confirmatory RI* (RI-D0) - 7-day median [primary]: mean Δ -0.0208, combined CI [-0.0290, -0.0135], quarters favouring RI*: 4/4 → **robust**.
- The incumbent beats the 7-day median on the primary metric. Representation-level (both metrics): **yes (favours first)**.
- Incumbent after stage RI: **RI-D0 (V2-T14, rounded)**.

## 1. Checks (§4): re-run readouts vs cached fits

- 24/24 re-run readouts bit-identical to the cached evaluation predictions with identical inner scores (max difference 0).

## 2. Selection on the inner slice (rounded MAE)

| Candidate | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean |
|---|---:|---:|---:|---:|---:|
| RI-D0 | 0.482519 | 0.512267 | 0.440191 | 0.432889 | 0.466967 |
| RI-D2 | 0.487079 | 0.516133 | 0.438423 | 0.426577 | 0.467053 |

## 3. Scores (mean over quarters; per quarter in results.json)

| Arm | primary: rounded MAE | per seed | MAE unrounded | rounding effect | secondary: RMSE unrounded | per seed |
|---|---:|---|---:|---:|---:|---|
| RI-D0 (V2-T14, MLP + blend) | **0.472160** | 0.470214, 0.476277, 0.469990 | 0.531851 | -0.0597 | 0.720437 | 0.717273, 0.724934, 0.719102 |
| RI-D2 (V2-T14-MAE) | **0.465309** | 0.464515, 0.465665, 0.465745 | 0.502933 | -0.0376 | 0.722436 | 0.720415, 0.724701, 0.722192 |
| 7-day median (C3) | **0.492955** | 0.492955 | 0.491785 | +0.0012 | 0.787978 | 0.787978 |
| 7-day mean | **0.498589** | 0.498589 | 0.540734 | -0.0421 | 0.749307 | 0.749307 |
| V1 final (R0) | **0.477006** | 0.477879, 0.476358, 0.476782 | 0.535987 | -0.0590 | 0.726725 | 0.727408, 0.726474, 0.726294 |

Per quarter, primary (secondary):

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---:|---:|---:|---:|
| RI-D0 (V2-T14, MLP + blend) | 0.488823 (0.737954) | 0.462713 (0.707208) | 0.445675 (0.675674) | 0.491430 (0.760911) |
| RI-D2 (V2-T14-MAE) | 0.486182 (0.739252) | 0.465241 (0.715863) | 0.430890 (0.672738) | 0.478921 (0.761891) |
| 7-day median (C3) | 0.507960 (0.802721) | 0.481323 (0.774117) | 0.462258 (0.736571) | 0.520280 (0.838503) |
| 7-day mean | 0.518100 (0.769674) | 0.481877 (0.731246) | 0.467063 (0.700029) | 0.527314 (0.796280) |
| V1 final (R0) | 0.493471 (0.744748) | 0.463228 (0.711199) | 0.451135 (0.681398) | 0.500191 (0.769556) |

## 4. Contrasts (Δ = first − second; negative favours the first)

| Contrast | metric | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---|---:|---|---:|---|
| RI* (RI-D0) - 7-day median | primary | -0.0191 [-0.0296, -0.0090] | -0.0186 [-0.0309, -0.0060] | -0.0166 [-0.0253, -0.0075] | -0.0289 [-0.0399, -0.0182] | -0.0208 | [-0.0290, -0.0135] | 4/4 | robust |
| RI* (RI-D0) - 7-day median | secondary | -0.0648 [-0.0782, -0.0505] | -0.0669 [-0.0849, -0.0484] | -0.0609 [-0.0741, -0.0483] | -0.0776 [-0.0920, -0.0640] | -0.0675 | [-0.0792, -0.0561] | 4/4 | descriptive |
| RI-D2 - 7-day median | primary | -0.0218 [-0.0408, -0.0022] | -0.0161 [-0.0338, +0.0032] | -0.0314 [-0.0499, -0.0133] | -0.0414 [-0.0551, -0.0282] | -0.0276 | [-0.0415, -0.0143] | 4/4 | descriptive |
| RI-D2 - 7-day median | secondary | -0.0635 [-0.0820, -0.0451] | -0.0583 [-0.0777, -0.0371] | -0.0638 [-0.0854, -0.0455] | -0.0766 [-0.0933, -0.0615] | -0.0655 | [-0.0806, -0.0512] | 4/4 | descriptive |
| RI-D2 - RI-D0 | primary | -0.0026 [-0.0150, +0.0111] | +0.0025 [-0.0080, +0.0159] | -0.0148 [-0.0263, -0.0024] | -0.0125 [-0.0199, -0.0059] | -0.0069 | [-0.0150, +0.0023] | 3/4 | descriptive |
| RI-D2 - RI-D0 | secondary | +0.0013 [-0.0090, +0.0123] | +0.0087 [-0.0027, +0.0211] | -0.0029 [-0.0159, +0.0079] | +0.0010 [-0.0057, +0.0078] | +0.0020 | [-0.0049, +0.0090] | 1/4 | descriptive |
| RI* (RI-D0) - V1 final | primary | -0.0046 [-0.0075, -0.0020] | -0.0005 [-0.0054, +0.0039] | -0.0055 [-0.0084, -0.0027] | -0.0088 [-0.0132, -0.0045] | -0.0048 | [-0.0067, -0.0028] | 4/4 | descriptive |
| RI* (RI-D0) - V1 final | secondary | -0.0068 [-0.0102, -0.0035] | -0.0040 [-0.0077, -0.0006] | -0.0057 [-0.0083, -0.0034] | -0.0086 [-0.0117, -0.0057] | -0.0063 | [-0.0081, -0.0046] | 4/4 | descriptive |
| RI* (RI-D0) - 7-day mean | primary | -0.0293 [-0.0410, -0.0188] | -0.0192 [-0.0288, -0.0093] | -0.0214 [-0.0302, -0.0113] | -0.0359 [-0.0464, -0.0251] | -0.0264 | [-0.0331, -0.0199] | 4/4 | descriptive |
| RI* (RI-D0) - 7-day mean | secondary | -0.0317 [-0.0418, -0.0214] | -0.0240 [-0.0364, -0.0123] | -0.0244 [-0.0329, -0.0166] | -0.0354 [-0.0464, -0.0256] | -0.0289 | [-0.0374, -0.0210] | 4/4 | descriptive |

Representation-level (CI excludes 0 in the same direction on both metrics):

- RI* (RI-D0) - 7-day median: yes (favours first)
- RI-D2 - 7-day median: yes (favours first)
- RI-D2 - RI-D0: no
- RI* (RI-D0) - V1 final: yes (favours first)
- RI* (RI-D0) - 7-day mean: yes (favours first)

## 5. Per-target primary (rounded MAE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| RI-D0 (V2-T14, MLP + blend) | 0.4546 | 0.4987 | 0.6504 | 0.5118 | 0.3122 | 0.5239 | 0.3535 |
| RI-D2 (V2-T14-MAE) | 0.4535 | 0.5161 | 0.6434 | 0.5141 | 0.2888 | 0.4968 | 0.3444 |
| 7-day median (C3) | 0.4899 | 0.5504 | 0.6459 | 0.5358 | 0.3161 | 0.5557 | 0.3570 |
| 7-day mean | 0.4933 | 0.5609 | 0.6786 | 0.5383 | 0.3122 | 0.5511 | 0.3557 |
| V1 final (R0) | 0.4656 | 0.5003 | 0.6607 | 0.5140 | 0.3122 | 0.5320 | 0.3542 |

## 6. Per-target secondary (RMSE / SD, unrounded), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| RI-D0 (V2-T14, MLP + blend) | 0.6490 | 0.7782 | 0.8741 | 0.7886 | 0.5613 | 0.7656 | 0.6263 |
| RI-D2 (V2-T14-MAE) | 0.6551 | 0.8220 | 0.8745 | 0.7948 | 0.5403 | 0.7561 | 0.6143 |
| 7-day median (C3) | 0.7286 | 0.8961 | 0.9282 | 0.8568 | 0.5836 | 0.8653 | 0.6572 |
| 7-day mean | 0.6974 | 0.8403 | 0.9137 | 0.8121 | 0.5613 | 0.7940 | 0.6265 |
| V1 final (R0) | 0.6640 | 0.7848 | 0.8854 | 0.7896 | 0.5613 | 0.7760 | 0.6260 |

## 7. Athlete-bias share of MSE (unrounded predictions)

| Arm | bias share |
|---|---:|
| RI-D0 (V2-T14, MLP + blend) | 4.94% |
| RI-D2 (V2-T14-MAE) | 10.58% |
| 7-day median (C3) | 5.14% |
| 7-day mean | 3.65% |
| V1 final (R0) | 5.07% |

## 8. Answer grids (training side; min, max, step, size)

| Quarter | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---|---|---|---|---|---|---|
| 2020-Q4 | 1–10 by 1 (10) | 1–5 by 1 (5) | 2–12 by 0.08333 (121) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) |
| 2021-Q1 | 1–10 by 1 (10) | 1–5 by 1 (5) | 1–12 by 0.08333 (133) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) |
| 2021-Q2 | 1–10 by 1 (10) | 1–5 by 1 (5) | 1–12 by 0.08333 (133) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) |
| 2021-Q3 | 1–10 by 1 (10) | 1–5 by 1 (5) | 1–12 by 0.08333 (133) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) | 1–5 by 1 (5) |
