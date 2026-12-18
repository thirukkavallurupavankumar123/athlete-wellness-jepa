# SUPPLEMENTARY: reviewer-anticipated baselines (V2 vs BPB, Elastic Net, LightGBM, V2 wellness-only; error vs length of training history)

**SUPPLEMENTARY.** Freeze exception of `paper/DECISIONS.md` row 6. These results change no main-study result, report, decision or verdict; the 7-day median stays the main study's pre-registered comparator. Main-study numbers appear only as references.

Protocol `paper/protocols/SUPP_BASELINES_PROTOCOL.md` pinned at commit `b6015ea`, amended twice before any fit (amendment 1, `a798e21`: arm-4 proof (c) replaced by (c′); amendment 2, `803b509`: (c′)(iii) numerically equivalent). One run; every setting fixed in advance. Aggregates only; no athlete or participant IDs. On PMData, "V2" means M0 (the V2-INC recipe refitted on PMData).

## Configurations (exact)

| Arm | Tried (inner slice only) | Scored comparator |
|---|---|---|
| 1 Personal baselines | 7 deterministic members; BPB = 1 rule (per answer and fold) | BPB; 7 members descriptive |
| 2 Elastic Net (squared loss) | 15 grid points per answer and fold | 1 |
| 3 LightGBM (`regression_l1`) | 4 grid points per answer, fold and seed, early stopping | 1 (3 seeds) |
| 4 V2 wellness-only | 1 | 1 (3 seeds) |
| 5 Error vs length of training history | 2 models × 3 fractions | descriptive |
| References | V2-INC and PMData M0 regenerated as locked | 0 new |

Fits: V2 encoders 78 (SoccerMon 12 reproduction + 12 wellness-only + 36 history-length; PMData 9 + 9); LightGBM trainings 1995; Elastic Net fits 784. 8 supplementary contrasts (S1-S4 × 2 datasets), unadjusted, all reported.

Primary metric: equal-athlete (equal-participant) standardised MAE of forecasts rounded to valid answers (lower is better). Secondary: unrounded RMSE (never sets a label). Δ = V2 − comparator; negative favours V2.

**Reproduction gates: passed.** SoccerMon V2-INC per-seed scores equal stage RI's D0 (max |diff| 0.0e+00 / 0.0e+00); means 0.4722 / 0.7204 = FINAL 0.4722 / 0.7204. PMData M0 per-seed pooled scores equal the committed PMData results (max |diff| 1.1e-16).

## Supplementary primary contrasts

SoccerMon: four development quarters; per-quarter paired athlete bootstrap and a combined CI from one multiplicity matrix over the union of athletes (2,000 draws, seed 1729); robust = combined CI excludes 0 and ≥ 3/4 quarters agree. PMData fold A: pooled paired participant bootstrap (2,000, seed 1729); robust = CI excludes 0, ≥ 2/3 months agree and sign count ≥ the exact one-sided threshold (12/16 for 16 untied).

| ID | Dataset | Contrast | Δ primary | 95% CI | agreement | Δ secondary [CI] | Label |
|---|---|---|---:|---|---|---|---|
| S1 | SoccerMon | V2 − Best personal baseline (BPB) | **+0.0042** | [-0.0012, +0.0094] | quarters V2/comp 2/2 | -0.0134 [-0.0195, -0.0072] | **inconclusive** |
| S1 | PMData (A) | V2 (M0) − Best personal baseline (BPB) | **+0.0158** | [-0.0023, +0.0354] | participants 6/10 (ties 0; threshold 12), months favouring V2 1/3 | -0.0082 [-0.0244, +0.0081] | **inconclusive** |
| S2 | SoccerMon | V2 − Elastic Net (squared loss) | **+0.0125** | [+0.0058, +0.0185] | quarters V2/comp 0/4 | +0.0030 [-0.0054, +0.0115] | **robust: comparator better** |
| S2 | PMData (A) | V2 (M0) − Elastic Net (squared loss) | **+0.0151** | [-0.0002, +0.0318] | participants 5/11 (ties 0; threshold 12), months favouring V2 0/3 | +0.0056 [-0.0087, +0.0198] | **inconclusive** |
| S3 | SoccerMon | V2 − LightGBM (L1) | **+0.0067** | [-0.0035, +0.0151] | quarters V2/comp 0/4 | -0.0071 [-0.0166, +0.0015] | **inconclusive** |
| S3 | PMData (A) | V2 (M0) − LightGBM (L1) | **+0.0020** | [-0.0230, +0.0270] | participants 7/9 (ties 0; threshold 12), months favouring V2 1/3 | -0.0254 [-0.0542, +0.0016] | **inconclusive** |
| S4 | SoccerMon | V2 − V2 wellness-only | **-0.0075** | [-0.0104, -0.0047] | quarters V2/comp 4/0 | -0.0087 [-0.0117, -0.0061] | **robust: V2 better** |
| S4 | PMData (A) | V2 (M0) − V2 wellness-only | **+0.0026** | [-0.0040, +0.0088] | participants 5/11 (ties 0; threshold 12), months favouring V2 1/3 | +0.0024 [-0.0007, +0.0054] | **inconclusive** |

Per-quarter / per-month Δ (primary):

- S1: SoccerMon 2020-Q4 +0.0142 [+0.0063, +0.0224]; 2021-Q1 -0.0003 [-0.0089, +0.0086]; 2021-Q2 +0.0128 [+0.0025, +0.0232]; 2021-Q3 -0.0100 [-0.0215, +0.0005]. PMData A-Jan +0.0381 [+0.0104, +0.0705]; A-Feb +0.0190 [-0.0000, +0.0371]; A-Mar -0.0459 [-0.0923, -0.0040].
- S2: SoccerMon 2020-Q4 +0.0116 [-0.0032, +0.0262]; 2021-Q1 +0.0082 [-0.0056, +0.0193]; 2021-Q2 +0.0190 [+0.0099, +0.0278]; 2021-Q3 +0.0111 [+0.0039, +0.0189]. PMData A-Jan +0.0102 [-0.0223, +0.0396]; A-Feb +0.0179 [-0.0014, +0.0361]; A-Mar +0.0163 [-0.0195, +0.0481].
- S3: SoccerMon 2020-Q4 +0.0043 [-0.0181, +0.0225]; 2021-Q1 +0.0018 [-0.0109, +0.0130]; 2021-Q2 +0.0130 [-0.0007, +0.0251]; 2021-Q3 +0.0077 [-0.0020, +0.0161]. PMData A-Jan -0.0048 [-0.0562, +0.0410]; A-Feb +0.0028 [-0.0133, +0.0171]; A-Mar +0.0096 [-0.0324, +0.0486].
- S4: SoccerMon 2020-Q4 -0.0076 [-0.0136, -0.0002]; 2021-Q1 -0.0014 [-0.0062, +0.0035]; 2021-Q2 -0.0107 [-0.0147, -0.0067]; 2021-Q3 -0.0104 [-0.0166, -0.0047]. PMData A-Jan +0.0089 [+0.0054, +0.0125]; A-Feb +0.0007 [-0.0045, +0.0054]; A-Mar -0.0016 [-0.0234, +0.0198].

## Scores (seed mean; per seed in brackets)

SoccerMon: mean over the four quarters of the quarter scores. PMData: pooled fold A (3 months).

| Arm | SoccerMon primary | SoccerMon secondary | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | PMData primary | PMData secondary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 0.4722 [0.4702, 0.4763, 0.4700] | 0.7204 | 0.4888 | 0.4627 | 0.4457 | 0.4914 | 0.5341 [0.5335, 0.5366, 0.5321] | 0.7723 |
| V2 wellness-only | 0.4797 [0.4805, 0.4808, 0.4778] | 0.7292 | 0.4965 | 0.4642 | 0.4563 | 0.5019 | 0.5315 [0.5301, 0.5315, 0.5330] | 0.7700 |
| Best personal baseline (BPB) | 0.4680 | 0.7338 | 0.4746 | 0.4630 | 0.4329 | 0.5014 | 0.5183 | 0.7805 |
| Elastic Net (squared loss) | 0.4597 | 0.7174 | 0.4772 | 0.4545 | 0.4267 | 0.4803 | 0.5190 | 0.7668 |
| LightGBM (L1) | 0.4654 [0.4678, 0.4655, 0.4630] | 0.7276 | 0.4845 | 0.4609 | 0.4327 | 0.4837 | 0.5321 [0.5339, 0.5330, 0.5294] | 0.7978 |
| med3 | 0.5329 | 0.8276 | 0.5481 | 0.5234 | 0.4964 | 0.5636 | 0.5813 | 0.8683 |
| med7 | 0.4930 | 0.7880 | 0.5080 | 0.4813 | 0.4623 | 0.5203 | 0.5578 | 0.8435 |
| med14 | 0.4753 | 0.7708 | 0.4818 | 0.4724 | 0.4437 | 0.5031 | 0.5245 | 0.8151 |
| med28 | 0.4716 | 0.7679 | 0.4835 | 0.4680 | 0.4360 | 0.4988 | 0.5187 | 0.8087 |
| ewm3 | 0.4748 | 0.7271 | 0.4876 | 0.4638 | 0.4373 | 0.5105 | 0.5199 | 0.7693 |
| ewm7 | 0.4703 | 0.7143 | 0.4829 | 0.4617 | 0.4377 | 0.4988 | 0.5101 | 0.7520 |
| ewm14 | 0.4701 | 0.7142 | 0.4834 | 0.4642 | 0.4359 | 0.4969 | 0.5095 | 0.7519 |

The 7 personal-baseline members are descriptive; `med7` is the main study's 7-day median.

Per-answer primary error (seed mean; readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood):

- V2: SoccerMon 0.455, 0.499, 0.650, 0.512, 0.312, 0.524, 0.353; PMData 0.527, 0.595, 0.554, 0.614, 0.492, 0.515, 0.441
- V2 wellness-only: SoccerMon 0.479, 0.515, 0.649, 0.515, 0.310, 0.542, 0.348; PMData 0.528, 0.583, 0.548, 0.617, 0.492, 0.515, 0.437
- Best personal baseline (BPB): SoccerMon 0.472, 0.527, 0.615, 0.499, 0.305, 0.513, 0.345; PMData 0.513, 0.580, 0.520, 0.601, 0.479, 0.531, 0.403
- Elastic Net (squared loss): SoccerMon 0.449, 0.500, 0.639, 0.500, 0.293, 0.505, 0.333; PMData 0.549, 0.587, 0.541, 0.617, 0.492, 0.488, 0.359
- LightGBM (L1): SoccerMon 0.455, 0.523, 0.621, 0.494, 0.302, 0.511, 0.352; PMData 0.538, 0.596, 0.549, 0.615, 0.504, 0.499, 0.423
- med7: SoccerMon 0.490, 0.550, 0.646, 0.536, 0.316, 0.556, 0.357; PMData 0.542, 0.618, 0.573, 0.636, 0.540, 0.564, 0.431

## Inner-slice choices (descriptive)

BPB member per answer (readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood):

- SoccerMon 2020-Q4: ewm3, ewm14, med28, med28, ewm3, ewm3, ewm3
- SoccerMon 2021-Q1: ewm7, ewm7, med28, med28, med7, ewm7, ewm14
- SoccerMon 2021-Q2: med28, med28, med28, ewm14, med14, ewm3, ewm7
- SoccerMon 2021-Q3: med14, ewm3, med28, med28, ewm14, ewm7, ewm14
- PMData A-Jan: ewm7, ewm14, ewm7, ewm14, ewm3, ewm14, med7
- PMData A-Feb: med28, ewm14, med14, ewm3, ewm14, ewm14, med14
- PMData A-Mar: med28, med14, med28, med14, ewm14, med14, med14

Elastic Net (alpha / l1_ratio) per answer; convergence warnings (inner / refit):

- SoccerMon 2020-Q4: 0.03/0.9, 0.03/0.9, 0.1/0.9, 0.03/0.9, 0.1/0.9, 0.03/0.9, 0.03/0.9; warnings 5 / 0
- SoccerMon 2021-Q1: 0.03/0.9, 0.003/0.5, 0.03/0.9, 0.1/0.9, 0.1/0.5, 0.1/0.5, 0.003/0.5; warnings 2 / 0
- SoccerMon 2021-Q2: 0.1/0.5, 0.1/0.1, 0.03/0.9, 0.03/0.9, 0.1/0.5, 0.1/0.1, 0.01/0.1; warnings 1 / 0
- SoccerMon 2021-Q3: 0.03/0.5, 0.01/0.1, 0.03/0.1, 0.1/0.9, 0.03/0.1, 0.01/0.5, 0.1/0.5; warnings 0 / 0
- PMData A-Jan: 0.1/0.9, 0.1/0.9, 0.1/0.5, 0.1/0.9, 0.1/0.9, 0.1/0.9, 0.1/0.9; warnings 6 / 0
- PMData A-Feb: 0.1/0.9, 0.1/0.5, 0.1/0.5, 0.1/0.5, 0.1/0.9, 0.1/0.9, 0.1/0.5; warnings 22 / 0
- PMData A-Mar: 0.1/0.9, 0.1/0.5, 0.1/0.9, 0.1/0.5, 0.03/0.9, 0.03/0.9, 0.1/0.5; warnings 19 / 0

LightGBM (num_leaves / min_data_in_leaf / rounds) per answer, seeds 0/1/2:

- SoccerMon 2020-Q4: 31/100/279, 7/100/1, 7/20/73, 7/100/110, 31/20/204, 31/20/69, 31/100/111 | 31/20/944, 7/100/6, 7/20/68, 7/100/158, 31/20/201, 31/20/119, 31/100/98 | 31/20/103, 7/20/29, 7/20/86, 31/100/203, 31/20/274, 31/20/67, 7/20/123
- SoccerMon 2021-Q1: 31/100/212, 31/100/190, 31/20/155, 31/20/166, 7/20/281, 31/20/247, 7/20/139 | 31/20/134, 31/20/428, 31/20/264, 31/100/304, 31/100/125, 31/100/348, 31/20/115 | 31/100/367, 31/20/199, 7/20/345, 31/20/293, 31/100/261, 31/20/138, 31/20/116
- SoccerMon 2021-Q2: 31/100/125, 31/100/108, 31/100/348, 31/100/147, 31/100/369, 31/20/389, 7/20/187 | 31/100/165, 31/100/72, 31/100/332, 31/100/152, 7/100/579, 7/100/207, 31/20/200 | 31/100/216, 31/100/107, 31/100/344, 7/20/146, 31/20/134, 31/20/492, 7/100/185
- SoccerMon 2021-Q3: 31/20/393, 31/100/207, 7/100/344, 31/100/140, 31/20/171, 7/100/227, 7/100/218 | 31/20/304, 31/100/361, 7/20/171, 7/20/103, 31/20/173, 7/100/147, 31/20/112 | 31/20/308, 31/100/226, 7/20/184, 31/100/147, 31/100/152, 31/100/97, 7/100/281
- PMData A-Jan: 7/20/122, 7/100/1, 7/20/331, 7/100/1, 7/100/1, 7/100/1, 7/100/1 | 7/20/123, 7/100/1, 7/20/146, 7/100/1, 7/100/1, 7/100/1, 7/100/1 | 7/20/200, 7/100/1, 7/20/311, 7/100/1, 7/100/1, 7/100/1, 7/100/1
- PMData A-Feb: 7/100/171, 7/100/1, 7/20/61, 7/100/1, 7/100/3, 7/100/1, 7/100/330 | 7/100/135, 7/100/1, 31/20/44, 7/100/1, 7/100/1, 7/100/1, 7/20/149 | 7/100/321, 7/100/1, 7/20/84, 7/100/1, 7/100/11, 7/100/1, 7/20/134
- PMData A-Mar: 7/20/111, 7/100/1, 7/20/113, 7/100/1, 7/100/1, 7/100/29, 7/20/113 | 7/100/217, 7/100/1, 7/100/122, 7/100/1, 7/100/1, 7/20/90, 7/20/78 | 7/100/162, 7/100/3, 7/100/81, 7/100/1, 7/100/1, 7/100/100, 31/20/46

## Arm 4: V2 wellness-only

Training load is removed by input ablation (channels 0-5, 20, 22 → 0; 24 → the unseen placeholder); no model code changed. Its eval-mode forward is bit-identical to the K=1 fusion with the same weights (proof (a)). **In training it is distributionally equivalent to a K=1 model: its dropout draws differ, so it is not draw-identical.** The training-encoder weights receive exactly-zero gradients at every step, contribute nothing to the clipping norm beyond float32 summation order (relative ≤ 1e-6; amendment 2), and are changed only by AdamW's decoupled weight decay, which cannot reach any output (proof (c′)).

## Arm 5: error vs length of training history (SoccerMon; descriptive)

Training targets in the most recent 25/50/75/100% of each quarter's training days; scaler and fallbacks from the kept rows; same evaluation windows, scored with the full fold's SDs and grids. This shortens the span of past days; it does not add athletes and is not a test of "more data". No CIs, no label.

| Quarter | Model | 0.25 | 0.50 | 0.75 | 1.00 | OLS slope (seed mean [min, max]) |
|---|---|---:|---:|---:|---:|---|
| 2020-Q4 | V2 | 0.4928 | 0.4939 | 0.4921 | 0.4888 | -0.0055 [-0.0096, -0.0029] |
| 2020-Q4 | LightGBM (L1) | 0.4987 | 0.4847 | 0.4901 | 0.4845 | -0.0148 [-0.0232, -0.0090] |
| 2021-Q1 | V2 | 0.4588 | 0.4545 | 0.4618 | 0.4627 | +0.0076 [-0.0016, +0.0247] |
| 2021-Q1 | LightGBM (L1) | 0.4802 | 0.4703 | 0.4611 | 0.4609 | -0.0269 [-0.0333, -0.0186] |
| 2021-Q2 | V2 | 0.4577 | 0.4448 | 0.4375 | 0.4457 | -0.0174 [-0.0300, -0.0067] |
| 2021-Q2 | LightGBM (L1) | 0.4531 | 0.4402 | 0.4336 | 0.4327 | -0.0272 [-0.0280, -0.0260] |
| 2021-Q3 | V2 | 0.4962 | 0.4945 | 0.4902 | 0.4914 | -0.0075 [-0.0151, -0.0021] |
| 2021-Q3 | LightGBM (L1) | 0.4860 | 0.4890 | 0.4826 | 0.4837 | -0.0054 [-0.0074, -0.0024] |

Mean over quarters: V2 0.25 0.4764; V2 0.50 0.4719; V2 0.75 0.4704; V2 1.00 0.4722; LGBM 0.25 0.4795; LGBM 0.50 0.4710; LGBM 0.75 0.4668; LGBM 1.00 0.4654.

V2 − LightGBM per fraction (seed means): 2020-Q4 0.25 -0.0059, 0.50 +0.0092, 0.75 +0.0019, 1.00 +0.0043; 2021-Q1 0.25 -0.0215, 0.50 -0.0158, 0.75 +0.0007, 1.00 +0.0018; 2021-Q2 0.25 +0.0046, 0.50 +0.0046, 0.75 +0.0039, 1.00 +0.0130; 2021-Q3 0.25 +0.0102, 0.50 +0.0055, 0.75 +0.0076, 1.00 +0.0077.

Window counts (train / inner fit / inner slice; first kept day): 2020-Q4 0.25 1766/456/1114 (2020-07-19); 2020-Q4 0.50 3213/1903/1114 (2020-05-13); 2020-Q4 0.75 4324/3014/1114 (2020-03-07); 2021-Q1 0.25 2031/1096/759 (2020-09-26); 2021-Q1 0.50 4327/3392/759 (2020-06-28); 2021-Q1 0.75 6148/5213/759 (2020-03-30); 2021-Q2 0.25 2697/1204/1278 (2020-12-02); 2021-Q2 0.50 5622/4129/1278 (2020-08-12); 2021-Q2 0.75 8080/6587/1278 (2020-04-22); 2021-Q3 0.25 3751/2449/1110 (2021-02-09); 2021-Q3 0.50 6807/5505/1110 (2020-09-27); 2021-Q3 0.75 10067/8765/1110 (2020-05-15).

## Guards, checks and limitations

- Gate: protocol amendment-2 SHA-256, 11 code SHA-256s, 7 wheel SHA-256s, the 11 FINAL §7 file hashes and the 9 pinned PMData code hashes matched.
- Environments: every V2 fit ran in the original `.venv-v2` (stage 1); arms 1-3, arm-5 LightGBM and the analysis ran in the supplementary environment (numpy 2.3.5, pandas 3.0.1, torch 2.8.0+cpu, lightgbm 4.7.0, scikit-learn 1.9.1, scipy 1.18.1; recorded joblib 1.6.0, threadpoolctl 3.8.0, cloudpickle 3.1.3, narwhals 2.30.0); `.venv-v2` unmodified.
- Pre-fit checks: arm-4 proofs 5 passed in 93.02s (0:01:33) ((c′) record: `(c') summary: {'enc_steps': [1350, 740], 'readout_clips': 2325, 'fail_i': 0, 'fail_iii': 0, 'fail_ret': 0, 'max_rel_norm': 2.026242268872623e-07, 'max_rel_factor_clipped': 1.2313023657504874e-07, 'clipped_steps': 48, 'norm_not_bit_identical': 622} {'draws': 6, 'identical': True}`); tabular unit checks 6 passed in 3.23s; counts as pinned (SoccerMon, history-length, PMData); PMData zip SHA-256 and 237 unpacked files equal to their members.
- Leakage test (200 evaluation targets per fold; sentinels on every calendar row dated ≥ u): all members, 420 features and arm-4 inputs unchanged; positive control (day u−1) changed all three: SoccerMon 2020-Q4 200/200; SoccerMon 2021-Q1 200/200; SoccerMon 2021-Q2 200/200; SoccerMon 2021-Q3 200/200; PMData A-Jan 200/200; PMData A-Feb 200/200; PMData A-Mar 200/200.
- Data: latest SoccerMon date read 2021-09-30; devdata cutoff 2021-10-01 (unchanged). Raw PMData stayed outside the repository.
- Limitations: BPB's fallbacks use the full training-side fold scaler, which mildly overlaps the inner slice for athletes with no observed value in a window (owner answer 3). Elastic Net minimises squared error, which is not aligned with the MAE metric. Arm 5 changes the span of past days, not the number of athletes. Development quarters were used for V2's selection in the main study.
