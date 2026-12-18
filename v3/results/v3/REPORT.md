# V3: the complete V2 spec model trained end to end, scored once against the locked V2

Protocol `v3/protocols/V3.md` (sha256 `5c9775acb985abdf…`). Development data only (≤ 2021-09-30); guard denials 0. Four rolling quarters 2020-Q4..2021-Q3. Primary = equal-athlete standardized MAE of predictions rounded to the training-side answer grids; secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds 0/1/2 scored separately and averaged. Paired whole-athlete bootstrap, 2,000 draws, seed 1729. **One V3 configuration; nothing tuned or chosen on evaluation data.**

## Outcome

- **Confirmatory V3 − V2 final (primary):** mean Δ +0.0107, combined CI [+0.0046, +0.0171], quarters favouring V3 1/4 → **not robust (comparator better)**.
- Secondary V3 − V2 final: mean Δ +0.0216 → not favourable.
- **V3 replaces V2: NO** (rule: robust on the primary metric in V3's favour AND secondary mean Δ < 0).

## 1. Model and comparator checks

- V3 trainable parameters **94,217** (spec 94,217); EMA target 4,832 (spec 4,832).
- Comparators refitted with the frozen V2 code reproduce `v2/results/ri` per-seed scores: **yes** (max |Δ| 0, tolerance 1e-12).

## 2. Scores (mean over quarters)

| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |
|---|---:|---|---:|---:|---|
| V3 (full spec, end to end) | **0.482910** | 0.482694, 0.483900, 0.482135 | 0.536672 | 0.742054 | 0.740621, 0.742767, 0.742773 |
| V2 final (V2-INC) | **0.472160** | 0.470214, 0.476277, 0.469990 | 0.531851 | 0.720437 | 0.717273, 0.724934, 0.719102 |
| V1 final | **0.477006** | 0.477879, 0.476358, 0.476782 | 0.535987 | 0.726725 | 0.727408, 0.726474, 0.726294 |
| 7-day median | **0.492955** | 0.492955 | 0.491785 | 0.787978 | 0.787978 |
| 7-day mean | **0.498589** | 0.498589 | 0.540734 | 0.749307 | 0.749307 |

Per quarter, primary (seed mean; per seed):

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---|---|---|---|
| V3 (full spec, end to end) | **0.501976** (0.5056, 0.4978, 0.5026) | **0.479778** (0.4787, 0.4822, 0.4784) | **0.445626** (0.4409, 0.4524, 0.4436) | **0.504259** (0.5056, 0.5032, 0.5040) |
| V2 final (V2-INC) | **0.488823** (0.4904, 0.4889, 0.4871) | **0.462713** (0.4591, 0.4706, 0.4584) | **0.445675** (0.4371, 0.4537, 0.4462) | **0.491430** (0.4942, 0.4918, 0.4883) |
| V1 final | **0.493471** (0.4943, 0.4931, 0.4929) | **0.463228** (0.4603, 0.4683, 0.4611) | **0.451135** (0.4575, 0.4435, 0.4525) | **0.500191** (0.4994, 0.5005, 0.5006) |
| 7-day median | **0.507960** | **0.481323** | **0.462258** | **0.520280** |
| 7-day mean | **0.518100** | **0.481877** | **0.467063** | **0.527314** |

Per quarter, secondary (seed mean; per seed):

| Arm | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 |
|---|---|---|---|---|
| V3 (full spec, end to end) | **0.761066** (0.7654, 0.7565, 0.7613) | **0.736691** (0.7319, 0.7421, 0.7361) | **0.687104** (0.6828, 0.6919, 0.6867) | **0.783354** (0.7825, 0.7806, 0.7870) |
| V2 final (V2-INC) | **0.737954** (0.7375, 0.7385, 0.7379) | **0.707208** (0.7017, 0.7145, 0.7055) | **0.675674** (0.6678, 0.6842, 0.6750) | **0.760911** (0.7621, 0.7626, 0.7580) |
| V1 final | **0.744748** (0.7453, 0.7460, 0.7429) | **0.711199** (0.7080, 0.7125, 0.7132) | **0.681398** (0.6869, 0.6766, 0.6806) | **0.769556** (0.7694, 0.7708, 0.7685) |
| 7-day median | **0.802721** | **0.774117** | **0.736571** | **0.838503** |
| 7-day mean | **0.769674** | **0.731246** | **0.700029** | **0.796280** |

## 3. Contrasts (Δ = first − second; negative favours the first)

| Contrast | metric | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | mean Δ | combined 95% CI | quarters < 0 | label |
|---|---|---|---|---|---|---:|---|---:|---|
| V3 - V2 final | primary | +0.0132 [+0.0030, +0.0262] | +0.0171 [+0.0069, +0.0262] | -0.0000 [-0.0100, +0.0092] | +0.0128 [+0.0037, +0.0239] | +0.0107 | [+0.0046, +0.0171] | 1/4 | not robust (comparator better) |
| V3 - V2 final | secondary | +0.0231 [+0.0109, +0.0394] | +0.0295 [+0.0190, +0.0402] | +0.0114 [+0.0065, +0.0162] | +0.0224 [+0.0143, +0.0325] | +0.0216 | [+0.0154, +0.0283] | 0/4 | descriptive |
| V3 - V1 final | primary | +0.0085 [-0.0015, +0.0216] | +0.0166 [+0.0082, +0.0245] | -0.0055 [-0.0147, +0.0030] | +0.0041 [-0.0052, +0.0146] | +0.0059 | [+0.0004, +0.0119] | 1/4 | descriptive |
| V3 - V1 final | secondary | +0.0163 [+0.0056, +0.0300] | +0.0255 [+0.0157, +0.0356] | +0.0057 [+0.0014, +0.0099] | +0.0138 [+0.0055, +0.0241] | +0.0153 | [+0.0101, +0.0210] | 0/4 | descriptive |
| V3 - 7-day median | primary | -0.0060 [-0.0203, +0.0109] | -0.0015 [-0.0112, +0.0083] | -0.0166 [-0.0258, -0.0080] | -0.0160 [-0.0261, -0.0065] | -0.0100 | [-0.0179, -0.0025] | 4/4 | descriptive |
| V3 - 7-day median | secondary (median not RMSE-optimal) | -0.0417 [-0.0583, -0.0223] | -0.0374 [-0.0529, -0.0203] | -0.0495 [-0.0610, -0.0376] | -0.0551 [-0.0683, -0.0419] | -0.0459 | [-0.0569, -0.0345] | 4/4 | descriptive |

Representation-level (combined CI excludes 0 in the same direction on both metrics):

- V3 - V2 final: yes (favours second)
- V3 - V1 final: yes (favours second)
- V3 - 7-day median: yes (favours first)

## Per-target primary (rounded MAE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.4623 | 0.5233 | 0.6735 | 0.5261 | 0.3106 | 0.5237 | 0.3609 |
| V2 final (V2-INC) | 0.4546 | 0.4987 | 0.6504 | 0.5118 | 0.3122 | 0.5239 | 0.3535 |
| V1 final | 0.4656 | 0.5003 | 0.6607 | 0.5140 | 0.3122 | 0.5320 | 0.3542 |
| 7-day median | 0.4899 | 0.5504 | 0.6459 | 0.5358 | 0.3161 | 0.5557 | 0.3570 |
| 7-day mean | 0.4933 | 0.5609 | 0.6786 | 0.5383 | 0.3122 | 0.5511 | 0.3557 |

## Per-target secondary (RMSE / SD), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.6691 | 0.8243 | 0.9090 | 0.8136 | 0.5624 | 0.7886 | 0.6275 |
| V2 final (V2-INC) | 0.6490 | 0.7782 | 0.8741 | 0.7886 | 0.5613 | 0.7656 | 0.6263 |
| V1 final | 0.6640 | 0.7848 | 0.8854 | 0.7896 | 0.5613 | 0.7760 | 0.6260 |
| 7-day median | 0.7286 | 0.8961 | 0.9282 | 0.8568 | 0.5836 | 0.8653 | 0.6572 |
| 7-day mean | 0.6974 | 0.8403 | 0.9137 | 0.8121 | 0.5613 | 0.7940 | 0.6265 |

## Within-athlete prediction / truth SD ratio (unrounded), mean over quarters

| Arm | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.5903 | 0.5216 | 0.4112 | 0.4593 | 0.6052 | 0.5839 | 0.5922 |
| V2 final (V2-INC) | 0.4818 | 0.3757 | 0.2770 | 0.3572 | 0.6056 | 0.4790 | 0.5340 |
| V1 final | 0.5139 | 0.3904 | 0.3121 | 0.3824 | 0.6056 | 0.5032 | 0.5566 |
| 7-day median | 0.6503 | 0.6906 | 0.4837 | 0.6511 | 0.7111 | 0.7428 | 0.6923 |
| 7-day mean | 0.5843 | 0.5082 | 0.4306 | 0.4779 | 0.6056 | 0.5546 | 0.5920 |

## Athlete-bias share of MSE (unrounded), mean over quarters

| Arm | bias share |
|---|---:|
| V3 (full spec, end to end) | 4.98% |
| V2 final (V2-INC) | 4.94% |
| V1 final | 5.07% |
| 7-day median | 5.14% |
| 7-day mean | 3.65% |

## Swing vs stable (rounded), mean over quarters

**sd_rule**

| Arm | stable MAE | stable share | swing MAE | swing share |
|---|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.2206 | 37.7% | 1.5618 | 62.3% |
| V2 final (V2-INC) | 0.2195 | 38.0% | 1.5143 | 62.0% |
| V1 final | 0.2189 | 37.6% | 1.5367 | 62.4% |
| 7-day median | 0.2113 | 35.4% | 1.6442 | 64.6% |
| 7-day mean | 0.2152 | 36.0% | 1.6504 | 64.0% |

**tercile_rule**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.0590 | 3.9% | 0.2710 | 16.2% | 1.2717 | 80.0% |
| V2 final (V2-INC) | 0.0622 | 4.3% | 0.2622 | 16.0% | 1.2326 | 79.8% |
| V1 final | 0.0554 | 3.8% | 0.2598 | 15.7% | 1.2567 | 80.5% |
| 7-day median | 0.0226 | 1.6% | 0.2597 | 15.2% | 1.3464 | 83.2% |
| 7-day mean | 0.0183 | 1.5% | 0.2559 | 14.6% | 1.3721 | 83.9% |

**v1_window_rule**

| Arm | stable MAE | stable share | middle MAE | middle share | big swing MAE | big swing share |
|---|---:|---:|---:|---:|---:|---:|
| V3 (full spec, end to end) | 0.1829 | 10.8% | 0.4006 | 28.5% | 0.8242 | 60.7% |
| V2 final (V2-INC) | 0.1703 | 10.7% | 0.3910 | 28.5% | 0.8092 | 60.8% |
| V1 final | 0.1712 | 10.6% | 0.3921 | 28.4% | 0.8174 | 61.0% |
| 7-day median | 0.1625 | 9.8% | 0.4068 | 28.3% | 0.8575 | 61.9% |
| 7-day mean | 0.1637 | 10.1% | 0.4121 | 28.5% | 0.8568 | 61.4% |

## V3 diagnostics (final models, evaluation windows; per quarter, seed mean)

| Quarter | best epochs | epochs run | inner rounded MAE | gate train (obs) | gate well (obs) | FiLM train |γ−1| / |β| | FiLM well |γ−1| / |β| |
|---|---|---|---:|---|---|---|---|
| 2020-Q4 | 34, 15, 24 | 44, 25, 34 | 0.4772 | 1.066 ± 0.134 (1.059) | 1.161 ± 0.145 (1.171) | 0.060 / 0.037 | 0.114 / 0.028 |
| 2021-Q1 | 24, 26, 21 | 34, 36, 31 | 0.5325 | 1.050 ± 0.128 (1.062) | 1.163 ± 0.139 (1.175) | 0.057 / 0.035 | 0.102 / 0.032 |
| 2021-Q2 | 18, 15, 14 | 28, 25, 24 | 0.4439 | 0.994 ± 0.085 (0.979) | 1.141 ± 0.104 (1.149) | 0.057 / 0.029 | 0.097 / 0.030 |
| 2021-Q3 | 19, 12, 13 | 29, 22, 23 | 0.4314 | 1.034 ± 0.113 (1.040) | 1.134 ± 0.138 (1.144) | 0.055 / 0.027 | 0.088 / 0.027 |

Gates are 1 + tanh(·) (1 = neutral); FiLM is identity at |γ−1| = |β| = 0.

**Attention weight by lag** (mean over quarters, seeds and evaluation windows; uniform = 1/slice length):

| Slice | uniform | lag 1 | lags 1–3 | lags 1–7 |
|---|---:|---:|---:|---:|
| 3 days | 0.333 | 0.336 | 1.000 | 1.000 |
| 7 days | 0.143 | 0.145 | 0.431 | 1.000 |
| 14 days | 0.071 | 0.073 | 0.218 | 0.504 |
| 28 days | 0.036 | 0.038 | 0.114 | 0.263 |

**Decoder correction size** (mean |ŷ − b| vs mean |y − b|, training-SD units, evaluation windows):

| | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 correction |ŷ − b| | 0.1985 | 0.2323 | 0.0961 | 0.0775 | 0.0062 | 0.1794 | 0.0060 |
| truth − 7-day mean |y − b| | 0.4916 | 0.5833 | 0.6511 | 0.5993 | 0.3557 | 0.5867 | 0.3896 |

**Loss trajectories** (selection fits, seed 0; epochs 1, 5, 10, … and the last):

*2020-Q4*

| epoch | forecast MAE | alignment | var(pred) | var(online future) | inner rounded MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6142 | 0.2142 | 0.0346 | 0.0029 | 0.4944 |
| 5 | 0.6141 | 0.2350 | 0.0000 | 0.0000 | 0.4966 |
| 10 | 0.6092 | 0.2666 | 0.0001 | 0.0000 | 0.4879 |
| 15 | 0.5902 | 0.2765 | 0.0000 | 0.0000 | 0.4872 |
| 20 | 0.5795 | 0.2897 | 0.0000 | 0.0000 | 0.4829 |
| 25 | 0.5593 | 0.2900 | 0.0000 | 0.0000 | 0.4850 |
| 30 | 0.5401 | 0.3018 | 0.0000 | 0.0000 | 0.4790 |
| 35 | 0.5222 | 0.3008 | 0.0000 | 0.0000 | 0.4802 |
| 40 | 0.5169 | 0.3084 | 0.0000 | 0.0000 | 0.4838 |
| 44 | 0.4990 | 0.3089 | 0.0000 | 0.0000 | 0.4918 |

*2021-Q1*

| epoch | forecast MAE | alignment | var(pred) | var(online future) | inner rounded MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5931 | 0.2273 | 0.0204 | 0.0018 | 0.5552 |
| 5 | 0.5900 | 0.2726 | 0.0000 | 0.0000 | 0.5537 |
| 10 | 0.5792 | 0.2837 | 0.0000 | 0.0000 | 0.5450 |
| 15 | 0.5673 | 0.2946 | 0.0001 | 0.0000 | 0.5519 |
| 20 | 0.5563 | 0.3032 | 0.0000 | 0.0000 | 0.5438 |
| 25 | 0.5454 | 0.2995 | 0.0000 | 0.0000 | 0.5396 |
| 30 | 0.5308 | 0.2928 | 0.0000 | 0.0000 | 0.5551 |
| 34 | 0.5199 | 0.2917 | 0.0000 | 0.0000 | 0.5493 |

*2021-Q2*

| epoch | forecast MAE | alignment | var(pred) | var(online future) | inner rounded MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5929 | 0.2353 | 0.0166 | 0.0013 | 0.4547 |
| 5 | 0.5931 | 0.2485 | 0.0000 | 0.0000 | 0.4526 |
| 10 | 0.5881 | 0.2743 | 0.0001 | 0.0000 | 0.4480 |
| 15 | 0.5771 | 0.3017 | 0.0000 | 0.0000 | 0.4519 |
| 20 | 0.5670 | 0.3173 | 0.0000 | 0.0000 | 0.4441 |
| 25 | 0.5490 | 0.3242 | 0.0000 | 0.0000 | 0.4461 |
| 28 | 0.5444 | 0.3306 | 0.0000 | 0.0000 | 0.4492 |

*2021-Q3*

| epoch | forecast MAE | alignment | var(pred) | var(online future) | inner rounded MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5555 | 0.2065 | 0.0115 | 0.0010 | 0.4531 |
| 5 | 0.5547 | 0.2181 | 0.0000 | 0.0000 | 0.4624 |
| 10 | 0.5443 | 0.2931 | 0.0001 | 0.0000 | 0.4413 |
| 15 | 0.5362 | 0.3057 | 0.0000 | 0.0000 | 0.4370 |
| 20 | 0.5235 | 0.3180 | 0.0000 | 0.0000 | 0.4365 |
| 25 | 0.5121 | 0.3285 | 0.0000 | 0.0000 | 0.4361 |
| 29 | 0.5029 | 0.3271 | 0.0000 | 0.0000 | 0.4493 |

