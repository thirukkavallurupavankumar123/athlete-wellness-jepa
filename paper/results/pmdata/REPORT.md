# PMData replication: results

Protocol `paper/protocols/PMDATA_PROTOCOL.md` pinned at commit `a7b24eed326ed5a3219d869b395ff1d21ebdc2fd` (SHA-256 `71b81fd7b96534ae…`). One run, all settings fixed in advance. Aggregates only; no participant IDs.

Configurations: **2 learned (M0, M1) + 3 deterministic baselines (7-day median, 7-day mean, persistence)**; 60 encoder fits (A-R1, B-R1, A-R0 × 2 models × seeds 0/1/2), each scored separately. Nothing else was fitted on PMData.

Primary metric: equal-participant standardised MAE after rounding to the integer answer grid (lower is better). Secondary: unrounded RMSE. Contrasts X − Y < 0 favour X. CIs: paired participant bootstrap, 2,000 draws, seed 1729 (approximate with 16 clusters). Sign count: participants favouring X / favouring Y (ties excluded); threshold ≥ 12/16 (one-sided exact sign test p < 0.05; recomputed for untied n).

## Design A (rolling monthly origin), rule R1: PRIMARY

16 participants, 995 evaluation targets.

Fold reporting rule (≥ 10 participants with ≥ 10 targets): A-Feb 16/16 → reported, A-Jan 16/16 → reported, A-Mar 11/15 → reported

**Scores, primary** (seed mean; per seed in brackets)

| Arm | pooled | A-Feb | A-Jan | A-Mar |
|---|---:|---:|---:|---:|
| M0 | 0.5341 [0.5335, 0.5366, 0.5321] | 0.5519 [0.5474, 0.5589, 0.5495] | 0.5437 [0.5464, 0.5437, 0.5410] | 0.5105 [0.5123, 0.5101, 0.5090] |
| M1 | 0.5325 [0.5284, 0.5322, 0.5369] | 0.5448 [0.5371, 0.5485, 0.5488] | 0.5452 [0.5443, 0.5423, 0.5491] | 0.5178 [0.5095, 0.5161, 0.5277] |
| median | 0.5578 | 0.5809 | 0.5523 | 0.5625 |
| mean | 0.5518 | 0.5785 | 0.5486 | 0.5469 |
| persistence | 0.6305 | 0.6686 | 0.6225 | 0.6107 |

**Scores, secondary** (seed mean; per seed in brackets)

| Arm | pooled | A-Feb | A-Jan | A-Mar |
|---|---:|---:|---:|---:|
| M0 | 0.7723 [0.7722, 0.7693, 0.7754] | 0.7743 [0.7744, 0.7734, 0.7753] | 0.7606 [0.7610, 0.7567, 0.7640] | 0.7334 [0.7377, 0.7269, 0.7356] |
| M1 | 0.7714 [0.7703, 0.7677, 0.7764] | 0.7725 [0.7722, 0.7691, 0.7762] | 0.7597 [0.7599, 0.7560, 0.7632] | 0.7364 [0.7346, 0.7344, 0.7401] |
| median | 0.8435 | 0.8485 | 0.8166 | 0.7991 |
| mean | 0.8001 | 0.8062 | 0.7748 | 0.7660 |
| persistence | 0.9682 | 0.9923 | 0.9306 | 0.8953 |

**Contrasts** (pooled)

| Contrast | Δ | 95% CI | sign X/Y (ties) | p one-sided | per-seed Δ | per-fold Δ | Verdict |
|---|---:|---|---|---:|---|---|---|
| C1 M1 - M0 [primary] | -0.0016 | [-0.0053, +0.0017] | 9/7 (0) | 0.4018 | -0.0051, -0.0044, +0.0048 | Feb -0.0071; Jan +0.0015; Mar +0.0073 | inconclusive |
| C1 M1 - M0 [secondary] | -0.0009 | [-0.0041, +0.0016] | 7/9 (0) | 0.7728 | -0.0020, -0.0016, +0.0009 | Feb -0.0018; Jan -0.0009; Mar +0.0029 | descriptive |
| C2 M0 - median [primary] | -0.0237 | [-0.0356, -0.0123] | 15/1 (0) | 0.0003 | -0.0243, -0.0212, -0.0257 | Feb -0.0290; Jan -0.0086; Mar -0.0521 | robust: first better |
| C2 M0 - median [secondary] | -0.0711 | [-0.0899, -0.0518] | 15/1 (0) | 0.0003 | -0.0712, -0.0742, -0.0680 | Feb -0.0742; Jan -0.0560; Mar -0.0657 | descriptive |
| C3 M1 - median [primary] | -0.0253 | [-0.0364, -0.0155] | 16/0 (0) | 0.0000 | -0.0293, -0.0256, -0.0209 | Feb -0.0361; Jan -0.0071; Mar -0.0448 | robust: first better |
| C3 M1 - median [secondary] | -0.0720 | [-0.0908, -0.0519] | 15/1 (0) | 0.0003 | -0.0732, -0.0758, -0.0671 | Feb -0.0760; Jan -0.0569; Mar -0.0628 | descriptive |
| D1 M0 - mean [primary] | -0.0178 | [-0.0366, -0.0005] | 13/3 (0) | 0.0106 | -0.0183, -0.0152, -0.0197 | Feb -0.0266; Jan -0.0049; Mar -0.0365 | descriptive |
| D1 M0 - mean [secondary] | -0.0278 | [-0.0423, -0.0163] | 16/0 (0) | 0.0000 | -0.0279, -0.0308, -0.0247 | Feb -0.0318; Jan -0.0142; Mar -0.0326 | descriptive |
| D2 M0 - persistence [primary] | -0.0964 | [-0.1314, -0.0620] | 15/1 (0) | 0.0003 | -0.0969, -0.0938, -0.0983 | Feb -0.1167; Jan -0.0788; Mar -0.1002 | descriptive |
| D2 M0 - persistence [secondary] | -0.1959 | [-0.2363, -0.1530] | 16/0 (0) | 0.0000 | -0.1960, -0.1989, -0.1928 | Feb -0.2180; Jan -0.1700; Mar -0.1619 | descriptive |
| D3 M1 - mean [primary] | -0.0193 | [-0.0374, -0.0037] | 13/3 (0) | 0.0106 | -0.0234, -0.0196, -0.0149 | Feb -0.0337; Jan -0.0034; Mar -0.0292 | descriptive |
| D3 M1 - mean [secondary] | -0.0287 | [-0.0430, -0.0171] | 15/1 (0) | 0.0003 | -0.0298, -0.0324, -0.0237 | Feb -0.0337; Jan -0.0151; Mar -0.0297 | descriptive |
| D4 M1 - persistence [primary] | -0.0979 | [-0.1336, -0.0631] | 15/1 (0) | 0.0003 | -0.1020, -0.0983, -0.0935 | Feb -0.1238; Jan -0.0773; Mar -0.0929 | descriptive |
| D4 M1 - persistence [secondary] | -0.1968 | [-0.2382, -0.1530] | 16/0 (0) | 0.0000 | -0.1980, -0.2006, -0.1919 | Feb -0.2198; Jan -0.1709; Mar -0.1590 | descriptive |

Per-fold contrast CIs (primary metric):

- C1 M1 - M0 [primary]: A-Feb -0.0071 [-0.0141, +0.0005], sign 12/4; A-Jan +0.0015 [-0.0021, +0.0042], sign 3/11; A-Mar +0.0073 [+0.0002, +0.0148], sign 5/10
- C2 M0 - median [primary]: A-Feb -0.0290 [-0.0515, -0.0075], sign 10/6; A-Jan -0.0086 [-0.0255, +0.0173], sign 14/2; A-Mar -0.0521 [-0.0859, -0.0214], sign 12/3
- C3 M1 - median [primary]: A-Feb -0.0361 [-0.0606, -0.0132], sign 12/4; A-Jan -0.0071 [-0.0226, +0.0162], sign 13/3; A-Mar -0.0448 [-0.0742, -0.0174], sign 10/5

Per-target primary error (pooled, seed mean; readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood):

- M0: 0.527, 0.595, 0.554, 0.614, 0.492, 0.515, 0.441
- M1: 0.529, 0.589, 0.552, 0.617, 0.498, 0.510, 0.432
- median: 0.542, 0.618, 0.573, 0.636, 0.540, 0.564, 0.431
- mean: 0.540, 0.609, 0.577, 0.616, 0.531, 0.540, 0.451
- persistence: 0.616, 0.700, 0.686, 0.758, 0.558, 0.596, 0.500

Selected encoder epochs (seeds 0/1/2): A-Feb M0 20, 15, 25; A-Feb M1 25, 15, 15; A-Jan M0 20, 15, 20; A-Jan M1 30, 15, 10; A-Mar M0 10, 25, 15; A-Mar M1 15, 10, 15

## Design B (leave-participants-out 4×4), rule R1: SECONDARY, descriptive, never robust

16 participants, 1546 evaluation targets.

**Scores, primary** (seed mean; per seed in brackets)

| Arm | pooled |
|---|---:|
| M0 | 0.6159 [0.6156, 0.6206, 0.6116] |
| M1 | 0.6123 [0.6156, 0.6108, 0.6104] |
| median | 0.6208 |
| mean | 0.6095 |
| persistence | 0.7005 |

**Scores, secondary** (seed mean; per seed in brackets)

| Arm | pooled |
|---|---:|
| M0 | 0.8800 [0.8803, 0.8842, 0.8754] |
| M1 | 0.8813 [0.8838, 0.8825, 0.8776] |
| median | 0.9394 |
| mean | 0.8832 |
| persistence | 1.0749 |

**Contrasts** (pooled)

| Contrast | Δ | 95% CI | sign X/Y (ties) | p one-sided | per-seed Δ | per-fold Δ | Verdict |
|---|---:|---|---|---:|---|---|---|
| C1 M1 - M0 [primary] | -0.0037 | [-0.0122, +0.0048] | 10/6 (0) | 0.2272 | +0.0000, -0.0098, -0.0011 | n/a | inconclusive |
| C1 M1 - M0 [secondary] | +0.0013 | [-0.0056, +0.0082] | 8/8 (0) | 0.5982 | +0.0035, -0.0017, +0.0022 | n/a | descriptive |
| C2 M0 - median [primary] | -0.0048 | [-0.0245, +0.0159] | 10/6 (0) | 0.2272 | -0.0052, -0.0002, -0.0092 | n/a | inconclusive |
| C2 M0 - median [secondary] | -0.0594 | [-0.0843, -0.0356] | 14/2 (0) | 0.0021 | -0.0591, -0.0552, -0.0640 | n/a | descriptive |
| C3 M1 - median [primary] | -0.0085 | [-0.0263, +0.0101] | 10/6 (0) | 0.2272 | -0.0051, -0.0100, -0.0103 | n/a | inconclusive |
| C3 M1 - median [secondary] | -0.0581 | [-0.0805, -0.0358] | 14/2 (0) | 0.0021 | -0.0556, -0.0569, -0.0617 | n/a | descriptive |
| D1 M0 - mean [primary] | +0.0064 | [-0.0176, +0.0304] | 8/8 (0) | 0.5982 | +0.0061, +0.0111, +0.0020 | n/a | descriptive |
| D1 M0 - mean [secondary] | -0.0032 | [-0.0256, +0.0192] | 10/6 (0) | 0.2272 | -0.0029, +0.0010, -0.0078 | n/a | descriptive |
| D2 M0 - persistence [primary] | -0.0845 | [-0.1252, -0.0390] | 14/2 (0) | 0.0021 | -0.0849, -0.0799, -0.0889 | n/a | descriptive |
| D2 M0 - persistence [secondary] | -0.1949 | [-0.2456, -0.1456] | 16/0 (0) | 0.0000 | -0.1945, -0.1907, -0.1994 | n/a | descriptive |
| D3 M1 - mean [primary] | +0.0027 | [-0.0179, +0.0250] | 9/7 (0) | 0.7728 | +0.0061, +0.0012, +0.0009 | n/a | descriptive |
| D3 M1 - mean [secondary] | -0.0019 | [-0.0214, +0.0192] | 9/7 (0) | 0.4018 | +0.0006, -0.0007, -0.0056 | n/a | descriptive |
| D4 M1 - persistence [primary] | -0.0882 | [-0.1302, -0.0416] | 14/2 (0) | 0.0021 | -0.0848, -0.0897, -0.0901 | n/a | descriptive |
| D4 M1 - persistence [secondary] | -0.1935 | [-0.2456, -0.1431] | 16/0 (0) | 0.0000 | -0.1910, -0.1924, -0.1972 | n/a | descriptive |

Per-target primary error (pooled, seed mean; readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood):

- M0: 0.618, 0.672, 0.651, 0.651, 0.599, 0.602, 0.519
- M1: 0.611, 0.653, 0.659, 0.645, 0.600, 0.602, 0.515
- median: 0.604, 0.680, 0.628, 0.684, 0.616, 0.629, 0.504
- mean: 0.596, 0.669, 0.621, 0.656, 0.602, 0.602, 0.521
- persistence: 0.675, 0.782, 0.749, 0.812, 0.654, 0.641, 0.591

Selected encoder epochs (seeds 0/1/2): B1 M0 30, 25, 10; B1 M1 15, 10, 15; B2 M0 15, 20, 10; B2 M1 25, 15, 20; B3 M0 10, 15, 30; B3 M1 15, 15, 15; B4 M0 15, 30, 30; B4 M1 15, 30, 10

## Design A, rule R0 (readiness 0 valid): SENSITIVITY

16 participants, 1007 evaluation targets.

Fold reporting rule (≥ 10 participants with ≥ 10 targets): A-Feb 16/16 → reported, A-Jan 16/16 → reported, A-Mar 11/15 → reported

**Scores, primary** (seed mean; per seed in brackets)

| Arm | pooled | A-Feb | A-Jan | A-Mar |
|---|---:|---:|---:|---:|
| M0 | 0.5183 [0.5137, 0.5200, 0.5213] | 0.5362 [0.5250, 0.5420, 0.5415] | 0.5281 [0.5292, 0.5242, 0.5309] | 0.5004 [0.4927, 0.5031, 0.5053] |
| M1 | 0.5226 [0.5194, 0.5244, 0.5241] | 0.5409 [0.5341, 0.5460, 0.5427] | 0.5346 [0.5314, 0.5350, 0.5375] | 0.4972 [0.4979, 0.4979, 0.4956] |
| median | 0.5463 | 0.5679 | 0.5441 | 0.5443 |
| mean | 0.5403 | 0.5654 | 0.5411 | 0.5276 |
| persistence | 0.6153 | 0.6541 | 0.6076 | 0.5876 |

**Scores, secondary** (seed mean; per seed in brackets)

| Arm | pooled | A-Feb | A-Jan | A-Mar |
|---|---:|---:|---:|---:|
| M0 | 0.7555 [0.7541, 0.7523, 0.7599] | 0.7593 [0.7584, 0.7555, 0.7641] | 0.7435 [0.7452, 0.7400, 0.7452] | 0.7156 [0.7115, 0.7152, 0.7200] |
| M1 | 0.7591 [0.7590, 0.7579, 0.7605] | 0.7616 [0.7619, 0.7599, 0.7629] | 0.7493 [0.7492, 0.7482, 0.7505] | 0.7112 [0.7110, 0.7105, 0.7121] |
| median | 0.8309 | 0.8326 | 0.8081 | 0.7788 |
| mean | 0.7875 | 0.7916 | 0.7651 | 0.7459 |
| persistence | 0.9490 | 0.9732 | 0.9131 | 0.8697 |

**Contrasts** (pooled)

| Contrast | Δ | 95% CI | sign X/Y (ties) | p one-sided | per-seed Δ | per-fold Δ | Verdict |
|---|---:|---|---|---:|---|---|---|
| C1 M1 - M0 [primary] | +0.0043 | [+0.0014, +0.0072] | 5/11 (0) | 0.1051 | +0.0057, +0.0043, +0.0028 | Feb +0.0048; Jan +0.0065; Mar -0.0032 | sensitivity: favourable to second, not robust |
| C1 M1 - M0 [secondary] | +0.0037 | [+0.0007, +0.0068] | 5/11 (0) | 0.1051 | +0.0049, +0.0056, +0.0005 | Feb +0.0022; Jan +0.0058; Mar -0.0044 | descriptive |
| C2 M0 - median [primary] | -0.0280 | [-0.0421, -0.0152] | 15/1 (0) | 0.0003 | -0.0326, -0.0263, -0.0250 | Feb -0.0317; Jan -0.0160; Mar -0.0439 | sensitivity: robust: first better |
| C2 M0 - median [secondary] | -0.0755 | [-0.0955, -0.0545] | 16/0 (0) | 0.0000 | -0.0768, -0.0786, -0.0710 | Feb -0.0732; Jan -0.0647; Mar -0.0632 | descriptive |
| C3 M1 - median [primary] | -0.0237 | [-0.0368, -0.0115] | 13/3 (0) | 0.0106 | -0.0269, -0.0219, -0.0222 | Feb -0.0270; Jan -0.0095; Mar -0.0472 | sensitivity: robust: first better |
| C3 M1 - median [secondary] | -0.0718 | [-0.0896, -0.0526] | 16/0 (0) | 0.0000 | -0.0720, -0.0730, -0.0705 | Feb -0.0710; Jan -0.0588; Mar -0.0676 | descriptive |
| D1 M0 - mean [primary] | -0.0219 | [-0.0417, -0.0060] | 11/5 (0) | 0.1051 | -0.0266, -0.0202, -0.0189 | Feb -0.0293; Jan -0.0130; Mar -0.0272 | descriptive |
| D1 M0 - mean [secondary] | -0.0320 | [-0.0488, -0.0203] | 16/0 (0) | 0.0000 | -0.0334, -0.0351, -0.0276 | Feb -0.0323; Jan -0.0216; Mar -0.0303 | descriptive |
| D2 M0 - persistence [primary] | -0.0969 | [-0.1339, -0.0606] | 15/1 (0) | 0.0003 | -0.1016, -0.0953, -0.0940 | Feb -0.1179; Jan -0.0795; Mar -0.0873 | descriptive |
| D2 M0 - persistence [secondary] | -0.1935 | [-0.2344, -0.1517] | 16/0 (0) | 0.0000 | -0.1949, -0.1966, -0.1891 | Feb -0.2139; Jan -0.1696; Mar -0.1541 | descriptive |
| D3 M1 - mean [primary] | -0.0176 | [-0.0361, -0.0023] | 10/6 (0) | 0.2272 | -0.0208, -0.0159, -0.0161 | Feb -0.0245; Jan -0.0065; Mar -0.0304 | descriptive |
| D3 M1 - mean [secondary] | -0.0284 | [-0.0428, -0.0175] | 16/0 (0) | 0.0000 | -0.0285, -0.0296, -0.0270 | Feb -0.0301; Jan -0.0158; Mar -0.0347 | descriptive |
| D4 M1 - persistence [primary] | -0.0927 | [-0.1291, -0.0566] | 15/1 (0) | 0.0003 | -0.0959, -0.0909, -0.0912 | Feb -0.1132; Jan -0.0730; Mar -0.0905 | descriptive |
| D4 M1 - persistence [secondary] | -0.1899 | [-0.2300, -0.1486] | 16/0 (0) | 0.0000 | -0.1900, -0.1911, -0.1885 | Feb -0.2116; Jan -0.1638; Mar -0.1585 | descriptive |

Per-fold contrast CIs (primary metric):

- C1 M1 - M0 [primary]: A-Feb +0.0048 [-0.0010, +0.0107], sign 7/9; A-Jan +0.0065 [+0.0022, +0.0107], sign 4/12; A-Mar -0.0032 [-0.0145, +0.0068], sign 6/9
- C2 M0 - median [primary]: A-Feb -0.0317 [-0.0545, -0.0092], sign 12/4; A-Jan -0.0160 [-0.0302, +0.0017], sign 13/3; A-Mar -0.0439 [-0.0814, -0.0023], sign 13/2
- C3 M1 - median [primary]: A-Feb -0.0270 [-0.0472, -0.0068], sign 12/4; A-Jan -0.0095 [-0.0232, +0.0083], sign 11/5; A-Mar -0.0472 [-0.0875, -0.0078], sign 12/3

Per-target primary error (pooled, seed mean; readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood):

- M0: 0.439, 0.587, 0.557, 0.613, 0.490, 0.509, 0.434
- M1: 0.446, 0.583, 0.553, 0.604, 0.495, 0.523, 0.455
- median: 0.460, 0.616, 0.574, 0.639, 0.536, 0.564, 0.435
- mean: 0.456, 0.607, 0.579, 0.617, 0.528, 0.540, 0.455
- persistence: 0.511, 0.695, 0.689, 0.756, 0.554, 0.595, 0.505

Selected encoder epochs (seeds 0/1/2): A-Feb M0 20, 20, 15; A-Feb M1 15, 10, 10; A-Jan M0 15, 10, 15; A-Jan M1 20, 10, 10; A-Mar M0 15, 25, 20; A-Mar M1 15, 20, 10

## Guard and integrity checks

- Gate: protocol SHA-256 and 9 code SHA-256s match `PINS.md`: passed.
- Pre-fit checks (pytest `paper/pmdata/tests`): 21 passed in 5.39s.
- Window counts vs protocol §8: all match (12/12).
- Integrity: history strictly before the target True; input scalers (calendar and Fitbit) on training rows only True; evaluation disjoint from training True; latest PMData date 2020-03-31; devdata cutoff 2021-10-01 (unchanged).
- No SoccerMon data read by the run. Raw PMData stayed outside the repository; no participant IDs in any output (scan: clean).
