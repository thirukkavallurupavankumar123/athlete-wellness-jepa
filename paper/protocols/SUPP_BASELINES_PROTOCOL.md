# SUPPLEMENTARY: reviewer-anticipated baselines

Status: **approved by the owner on 2026-12-07** with the answers and changes in §14. It is pinned by the commit and SHA-256
in `paper/protocols/PINS.md`. At approval nothing had been run: no fit, no forecast and no score. Changes after the pin
go in §13 (Amendments).

**Scope (paper/DECISIONS.md row 6).** This is one supplementary study under a freeze exception. Its results are
**supplementary**, kept in `paper/results/supp_baselines/`, and they **change no main-study result, report, decision or
verdict**:

- the 7-day median stays the main study's pre-registered comparator;
- V2-INC (`v2/protocols/FINAL.md`) and the PMData M0/M1 results stay as they are.

After this study the freeze applies again.

## 1. Questions

| # | Question | Arm |
|---|---|---|
| Q1 | Is V2's gain over the 7-day median partly just its longer window? Does V2 beat the **best personal baseline** (BPB), chosen on the inner slice? | 1 |
| Q2 | Does V2 beat standard tabular learners on the same inputs? | 2 (Elastic Net), 3 (LightGBM) |
| Q3 | How much does the training-load input contribute? | 4 (V2 wellness-only) |
| Q4 | How does error change with the **length of training history** (the most recent fractions of each fold's training days) for V2 and gradient boosting? | 5 (error vs length of training history, SoccerMon only) |

## 2. Data, splits and the reference model

**SoccerMon.**

- The four rolling development quarters, 2020-Q4..2021-Q3, exactly as V2 (`v2.data.fold(q)`; FINAL §2): 7-day purge,
  inner slice S−49..S−8, inner fit ≤ S−57, refit on the whole training side, training from 2020-01-01.
- Windows are loaded as stage T did (`load_fold(day, fold, history=28)`); V2 uses the last 14 days.
- Date guard unchanged; nothing dated ≥ 2021-10-01 is read.

**PMData.**

- **Fold A only** (A-Jan, A-Feb, A-Mar; rule R1; 21-day inner slice), exactly as pinned in
  `paper/protocols/PMDATA_PROTOCOL.md`. The pipeline is the pinned `paper/pmdata/` code, imported unchanged.
- The re-attached reduced zip has been checked: SHA-256 `1a97dda9…c464fe7` equals the audit's hash, and its size is
  24,864,681 bytes, both on 2026-12-07.
- It is unpacked outside the repository with the path-checked extractor (237 files). Raw files and participant IDs are
  never committed.
- The runner re-checks the zip's SHA-256 and that every unpacked file equals its zip member before reading.

**Reference V2.**

| Dataset | Reference | Regeneration | Reproduction check |
|---|---|---|---|
| SoccerMon | **V2-INC** as locked: `recipe.fit_v1_final(fd, 14, seed)` with defaults | 12 fits | §8 check 4 |
| PMData | **M0** (the V2-INC recipe refitted on PMData, pinned) | 9 fits (3 months × 3 seeds) | §8 check 5 |

**On PMData, "V2" in every contrast, table and label means M0** (the V2-INC recipe refitted on PMData), and "V2
wellness-only" means M0 with the arm-4 ablation.

Seeds are 0, 1 and 2. No stored forecasts exist in the session, so both references are regenerated deterministically
before any new arm runs. These regenerations are reproductions, not new configurations.

**Common rules for every arm:**

- Forecasts use inputs strictly ≤ day u−1.
- Every scaler (inputs, features, fallbacks) is fitted per fold on that fold's training rows only. A model fitted on
  the inner fit uses scalers fitted on the inner fit.
- Settings are chosen on the inner slice, then the model is refit on the whole training side.
- Forecasts are **rounded to valid answers** for the primary metric, as in the main study:
  - SoccerMon: the `frame.answer_grids` grid of the fold's training targets;
  - PMData: the integer grid of the pinned PMData protocol.
- Primary metric: the main study's equal-athlete (equal-participant) standardised MAE of rounded forecasts, with the
  fold SDs. Secondary: unrounded RMSE.

## 3. Arm 1: personal-baseline family and BPB

**Members** (7, deterministic, per answer v, raw values; nothing fitted):

| Member | Prediction |
|---|---|
| `med3`, `med7`, `med14`, `med28` | Median of the athlete's observed values of v in u−k..u−1, k = 3, 7, 14, 28 |
| `ewm3`, `ewm7`, `ewm14` | Exponentially weighted mean over observed values in u−28..u−1, weight of lag d (day u−d) = 0.5^((d−1)/h), h = 3, 7, 14 days, normalised over the observed lags |

- **Fallback:** if no value is observed in the window, use the athlete's training-side mean, else the population
  training mean (`FoldScaler.fallback`, as V1/V2's baselines).
- Raw history values are recovered from the standardised 28-day window and snapped to the answer grid, as
  `run_dc.recovered_raw7` does for 7 days.
- `med7` is the main study's 7-day median (`rolling_median_7d`) and must equal it exactly (pre-fit check).

**BPB (the comparator).**

- Per answer v, the member with the lowest **inner-slice** equal-athlete standardised MAE of rounded forecasts, with
  fallbacks and scaler from the fold scaler as in V2.
- Ties go to the first member in the order above (`med3` … `ewm14`).
- **Overlap (owner answer 3).** The fallbacks use the full training-side fold scaler, as V2's own inner-slice selection
  does, so the selection is consistent with V2. The athlete and population training means then include inner-slice rows.
  This **mildly overlaps the inner slice** for athletes whose window has no observed value. It is accepted for
  consistency and stated as a limitation.
- Members have no parameters, so there is no refit. The chosen member per answer is applied to the evaluation windows.
- The choice is made separately per fold (quarter or month).
- All 7 members are reported descriptively.

## 4. Features for arms 2 and 3 (pre-specified, 420 per window)

**Block F1: V2's own 14-day inputs, flattened (378 = 14 days × 27 channels).** For each day u−14..u−1, the
`v1_front.to_inputs` channels:

| Channels | Content |
|---|---|
| 3 | Training values (session count, duration, duration-weighted RPE; fold-standardised; 0 where missing) |
| 3 | Training masks |
| 7 | Wellness values (fold-standardised; 0 where missing) |
| 7 | Wellness masks |
| 4 | Observation-pattern metadata (training observed, wellness observed, training seen, wellness seen) |
| 2 | Gaps (log1p of days since training / wellness, capped at 28, ÷ log1p 28) |
| 1 | Not-yet-seen flag |

**Block F2: the athlete's recent level and spread (42 = 7 answers × 3 windows × 2).** For each answer and k ∈ {7, 14, 28}:

- the **median** of the observed raw values in u−k..u−1, standardised with the fold scaler; fallback: the athlete's
  training mean, else the population mean;
- the **SD** (ddof 0) of the same values ÷ the fold SD; fallback with fewer than 2 observations: the athlete's
  training-side SD, else the population SD (= 1 after division).

**Leakage.** No feature uses day u or later. The test is in §8 check 6.

The features are identical on PMData, built from the pinned PMData calendar with 28-day windows; the eligible target set
does not change.

## 5. Arm 2: Elastic Net (one model per answer; squared loss)

- **Implementation:** scikit-learn `ElasticNet`:
  - `fit_intercept=True`, `max_iter=10000`, `tol=1e-4`, `selection="cyclic"` (deterministic);
  - target = the fold-standardised answer (`y_std`);
  - **loss: squared error** (Elastic Net's penalised least squares). It is labelled "Elastic Net (squared loss)"
    everywhere; it is not aligned with the MAE metric, and this is stated.
  - `sample_weight` = V2's athlete weights (inverse athlete frequency, mean 1; `readout.athlete_weights`).
- **Feature scaling:** each of the 420 features is z-scored with the mean and SD of the windows being fitted (inner
  fit for selection, whole training side for the refit); SD < 1e-6 → 1.
- **Grid (15 per answer):** alpha ∈ {0.001, 0.003, 0.01, 0.03, 0.1} × l1_ratio ∈ {0.1, 0.5, 0.9}.
- **Selection:**
  - Per answer: the lowest inner-slice equal-athlete standardised MAE of rounded forecasts.
  - Ties go to the larger alpha, then the larger l1_ratio.
  - Refit on the whole training side with the chosen pair.
  - Convergence warnings are counted and reported.
- Deterministic: one fit, no seeds.

## 6. Arm 3: gradient boosting (LightGBM, one model per answer)

- **Implementation:** `lightgbm.train`, on the 420 features (unscaled; trees do not need scaling) and the standardised
  target, with athlete weights.
- **Fixed parameters:**

  | Parameter | Value |
  |---|---|
  | objective | **`regression_l1`** (owner change 4) |
  | metric | `l1` (weighted) |
  | learning_rate | 0.05 |
  | feature_fraction | 0.8 |
  | bagging_fraction | 0.8 |
  | bagging_freq | 1 |
  | lambda_l2 | 1.0 |
  | max_bin | 255 |
  | num_threads | 1 |
  | deterministic | true |
  | force_row_wise | true |
  | seed | s (LightGBM derives the bagging, feature and data seeds from it) |
  | verbose | −1 |

- **Why L1:** the primary metric is a mean absolute error, which is minimised by the conditional median. An L1
  objective aligns the learner with the metric. Elastic Net keeps its squared loss.
- **Grid (4 per answer):** num_leaves ∈ {7, 31} × min_data_in_leaf ∈ {20, 100}.
- **Early stopping:** fitted on the inner fit with at most 2,000 rounds, stopping after 100 rounds without improvement
  of the weighted L1 on the **inner slice**. Each grid point's best iteration is recorded.
- **Selection:**
  - Per answer and seed: the grid point with the lowest inner-slice equal-athlete standardised MAE of rounded forecasts
    at its best iteration.
  - Ties go to fewer leaves, then the larger min_data_in_leaf.
  - **Refit** on the whole training side with the chosen grid point for exactly its best-iteration count (no early
    stopping in the refit).
- **Seeds 0, 1, 2:** each is a separate fit, scored separately; forecasts are never averaged.

## 7. Arm 4: V2 wellness-only

**Proposed removal: input ablation, with no change to model code.** V2-INC's training-load information enters only
through its inputs. For every history day, the arm sets:

| Channels | Content | Set to |
|---|---|---|
| 0-5 | Training values and masks | 0 |
| 20 | `training_observed` | 0 |
| 22 | `training_seen` | 0 |
| 24 | Days-since-training gap | 1 (the unseen placeholder log1p(28)/log1p(28)) |

The other 21 channels are unchanged. Because the training token's presence is `training_observed`, the training
modality is then **absent on every day**:

- the fusion attends over the wellness token only;
- days with training but no wellness become empty days (the learned empty-day vector);
- the metadata projection sees constants in the three training channels.

Everything else (architecture, initialisation, loss, epochs rule, D0 readout and blend, seeds) is V2-INC's. On PMData,
the same ablation is applied to M0's inputs.

**Why this and not a new K=1 model.**

- It touches no model code, so the V2-INC path is unchanged by construction.
- It keeps V2-INC's random initialisation and dropout stream for every shared module.
- It is mathematically the K=1 model: a masked key contributes nothing to the attention.
- The training encoder's parameters stay in the model. **(Amendment 1.)** They receive gradients that are exactly zero,
  not "no gradient". AdamW's decoupled weight decay therefore still shrinks them by a factor (1 − lr·wd) = (1 − 1e-7)
  per step. This is **their only change, and it cannot reach any output**, because their token is masked on every day.
  The draft's claim that they "never change" was false; see (c′).

**Pre-fit proofs (§8 check 7):**

- (a) With training ablated, the V2-INC forward equals the generalised fusion at **K=1** (wellness token only; the
  `fusion_k` function of the pinned PMData M1 code) with the same weights, **bit-identical in eval mode** (the
  deterministic forward function). This is the condition of owner answer 2.
  - Train mode is not claimed bit-identical. Dropout draws one mask entry per attention key and still runs the
    training encoder on zeros, so the random stream differs from a K=1 model, though the distribution of the forward
    is the same.
  - This corrects the draft, which said "eval and train mode"; it was corrected before the pin.
- (b) The K=2 path is unchanged: the ablation wrapper with ablation off returns `to_inputs` exactly, and §8 check 4
  reproduces V2-INC.
- (c′) **(Amendment 1, replacing (c); the failed (c) is recorded in commit 65f0699.)** One full V2-INC training run on
  ablated inputs (`recipe.fit_v1_final` on SoccerMon 2020-Q4, seed 0, with the arm-4 ablation: selection run and refit;
  its forecasts are discarded and never scored) must show:
  - (i) the training-encoder gradients are present and **exactly zero at every optimiser step** of both runs;
  - (ii) **every forecast is bit-identical whatever values those weights take**: the refit model's context and L4 on
    the evaluation inputs are unchanged after the training-encoder parameters are replaced by random values (3 draws);
  - (iii) **(Amendment 2: numerically equivalent.)** V2 clips gradients (`clip_grad_norm_`, max norm 1.0). With and
    without the zero-gradient training-encoder parameters, the total gradient norm may differ **only by summation
    order**: relative difference ≤ 1e-6 at every step, and the clip factor's relative difference ≤ 1e-6 at every step
    where clipping is active (norm > 1). A float32 sum that includes zero terms is not order-invariant, so the original
    requirement of bit-identity was not achievable (failed check: commit 7b1d1fa; observed ≤ 2 float32 ulps, relative
    ≤ 2.0e-7). These differences are about four orders of magnitude below the seed spread of V2-INC's scores (relative
    per-seed range 0.7-3.8% per quarter, `v2/results/ri`).
  - (i) and (ii) stay **exact**. (ii) was not evaluated in the failed run; it must run and pass before any fit.

  The checks are made by test-time wrappers around the recipe's own calls. No model, recipe or arm code changes.

**Reporting arm 4 (amendment 1).** In training, arm 4 is **distributionally equivalent** to a K=1 model: its dropout
draws differ from a K=1 model's, so it is not draw-identical. Only its eval-mode forward is bit-identical to the K=1
fusion (proof (a)).

## 8. Pre-fit checks (all before any new arm; any failure stops the run and is reported)

1. **Gate.** The protocol SHA-256 matches `PINS.md`. The code SHA-256s (recorded after the tests pass, before any fit)
   match. The FINAL §7 code pin matches. The pinned `paper/pmdata/` code hashes match. No finished supplementary report
   exists (run once).
2. **Environments (owner answer 1).**
   - **Every V2 fit** (both reproductions, arm 4, the arm-5 V2 fits) runs in the original **`.venv-v2`** only, which is
     not modified.
   - Arms 1-3, the arm-5 LightGBM fits, the analysis and the report run in a **separate environment outside the
     repository** (`/home/user/venvs/supp`). It is built from `.venv-v2`'s Python 3.12 interpreter. It sees
     `.venv-v2`'s packages read-only through a `.pth` path entry (so numpy, pandas and torch are the identical
     installed copies), and the new packages are installed into it from wheels with `--no-deps --no-index`.
   - The wheel SHA-256s are recorded in `PINS.md` with the code hashes before any fit. The runner checks the installed
     versions and the wheel hashes.
   - The run has two stages: stage 1 (`.venv-v2`: gate, V2 checks and V2 fits) writes forecasts and their SHA-256s to
     the work folder outside the repository; stage 2 (supplementary environment) checks those hashes and stage 1's
     checks before using them.

   Versions:

   | Package | Version |
   |---|---|
   | numpy | 2.3.5 |
   | pandas | 3.0.1 |
   | torch | 2.8.0+cpu |
   | lightgbm | 4.7.0 |
   | scikit-learn | 1.9.1 |
   | scipy | 1.18.1 |
   | joblib, threadpoolctl | as resolved by pip; versions recorded |

   `.venv-v2` is not modified.
3. **PMData data.** The zip's SHA-256 equals the audit's, and the unpacked files equal the zip members.
4. **V2-INC reproduction (SoccerMon), before any new arm:**
   - the per-seed primary and secondary scores of the 12 regenerated fits equal `v2/results/ri/results.json` D0
     (≤ 1e-12);
   - their means reproduce FINAL's **0.4722 / 0.7204**.
5. **PMData M0 reproduction:** the per-seed pooled fold-A primary and secondary scores of the 9 regenerated fits equal
   `paper/results/pmdata/results.json` (A-R1, M0) (≤ 1e-12): 0.5335 / 0.5366 / 0.5321 primary.
6. **Feature leakage test.** On the real calendars, for a sample of 200 evaluation targets per fold:
   - overwrite every calendar value dated ≥ u with sentinels and rebuild;
   - assert that every arm-1 member, all 420 arm-2/3 features and the arm-4 inputs are unchanged;
   - a positive control (changing day u−1) must change them.
7. **Arm-4 proofs** (a)-(c) of §7.
8. **Fold counts as pinned:**
   - SoccerMon per quarter: train / inner fit / inner slice / eval = 4,672 / 3,362 / 1,114 / 1,950; 6,759 / 5,824 /
     759 / 2,556; 9,150 / 7,657 / 1,278 / 2,397; 11,563 / 10,261 / 1,110 / 2,830.
   - PMData fold A: the pinned §8 counts (472 / 135 / 245 / 369; 839 / 505 / 261 / 359; 1,189 / 850 / 255 / 267).
   - History-length counts as in §9.
9. **Unit checks:**
   - `med7` equals `rolling_median_7d` exactly;
   - the EWM weights are as defined;
   - Elastic Net and LightGBM are deterministic (two fits → identical predictions);
   - LightGBM runs single-threaded.

## 9. Arm 5: error vs length of training history (SoccerMon only; descriptive)

- **Models:** V2-INC (recipe unchanged, seeds 0/1/2) and the arm-3 LightGBM (same grid, selection and seeds).
- **Reduced training history:** the training period runs from 2020-01-01 to train_end, D calendar days. Fraction f
  keeps the training targets dated in the **most recent ⌈f·D⌉ days** (f = 0.25, 0.5, 0.75).
  - This shortens the **length of training history**. It does not add athletes and is not a test of "more data" in
    general (owner change 5): the athletes are largely the same at every fraction (§9 table), and only the span of past
    days changes. The inner slice (last 42 days)
  is always inside; the inner fit is the kept targets ≤ S−57.
- Input scaler and fallbacks are fitted on the kept calendar rows only. This uses the pinned `paper/pmdata/folds.PMFold`
  with `train_start` = the cut and `inner_days` = 42; it is proven bit-identical to V2 when the cut is 2020-01-01.
- **Scoring:** the same evaluation windows. For comparability across fractions, the **full fold's** metric SDs and
  answer grids are used. **100%** = the V2-INC reproduction and arm 3 of this study.

**Window counts** (targets; computed from the data layer only):

| Quarter | D (days) | 25%: train / inner fit (from) | 50% | 75% | 100% |
|---|---:|---|---|---|---|
| 2020-Q4 | 267 | 1,766 / 456 (2020-07-19) | 3,213 / 1,903 | 4,324 / 3,014 | 4,672 / 3,362 |
| 2021-Q1 | 359 | 2,031 / 1,096 (2020-09-26) | 4,327 / 3,392 | 6,148 / 5,213 | 6,759 / 5,824 |
| 2021-Q2 | 449 | 2,697 / 1,204 (2020-12-02) | 5,622 / 4,129 | 8,080 / 6,587 | 9,150 / 7,657 |
| 2021-Q3 | 540 | 3,751 / 2,449 (2021-02-09) | 6,807 / 5,505 | 10,067 / 8,765 | 11,563 / 10,261 |

The inner slice is unchanged at every fraction (1,114 / 759 / 1,278 / 1,110).

**Reported:**

- scores per fraction, quarter, model and seed;
- per quarter and model, the OLS **slope of the primary score against the fraction of training history kept**
  (0.25-1.0), per seed;
- the mean slope with its seed range (min-max);
- the V2 − LightGBM difference per fraction.

There are no CIs and no robust label.

## 10. Contrasts, inference and decision rules

**Supplementary primary contrasts** (primary metric; negative = V2 better). Each is computed on SoccerMon (four
quarters) and on PMData (fold A):

| ID | Contrast |
|---|---|
| S1 | V2 − BPB (the key check) |
| S2 | V2 − Elastic Net |
| S3 | V2 − LightGBM |
| S4 | V2 − V2 wellness-only |

- **Seeds.** Per athlete, the composite is averaged over seeds for the seeded arms (V2, LightGBM, wellness-only)
  before differencing. Elastic Net and BPB are deterministic.
- **SoccerMon:**
  - per-quarter paired athlete-bootstrap CI;
  - a combined CI from one multiplicity matrix over the union of athletes (`v2.stage_t.stats.combined`; 2,000 draws,
    seed 1729).
  - **Robust** = the combined CI excludes 0 **and** ≥ 3/4 quarters agree with the CI's direction ("robust: V2 better"
    or "robust: comparator better").
- **PMData:**
  - pooled fold-A paired participant bootstrap (2,000, seed 1729) and sign count (ties excluded);
  - **robust** = the pooled CI excludes 0, ≥ 2/3 months agree, and the sign count ≥ 12/16 (one-sided exact sign test
    p < 0.05, threshold recomputed for untied n), as pinned for PMData.
- Otherwise the label is "favourable, not robust" (CI excludes 0) or "inconclusive".
- **Secondary metric** (unrounded RMSE): reported for every contrast; it never sets a label.
- **Descriptive only:**
  - the 7 personal-baseline members;
  - BPB's chosen member per answer and fold;
  - the Elastic Net and LightGBM chosen settings;
  - per-answer errors;
  - error vs length of training history.
- **Multiplicity:** 8 supplementary contrasts (4 × 2 datasets), unadjusted, all reported whatever their outcome.
- **Labelling:** every table and file is headed **SUPPLEMENTARY**. Main-study numbers are quoted only as references and
  are never recomputed into, or replaced by, these results.

## 11. Configuration count (exact)

| Arm | Configurations tried | Comparator scored |
|---|---|---|
| 1 Personal baselines | 7 deterministic members; BPB = 1 selection rule over them (per answer, per fold) | 1 (BPB) + 7 members descriptive |
| 2 Elastic Net | 15 grid points per answer (inner fit only) | 1 |
| 3 LightGBM | 4 grid points per answer per seed, with early stopping (inner fit only) | 1 (3 seeds) |
| 4 V2 wellness-only | 1 | 1 (3 seeds) |
| 5 Error vs length of training history | 2 models × 3 fractions (the arm-3 grid re-applied at each fraction) | 6 descriptive points (3 seeds where seeded) |
| References | V2-INC and PMData M0 regenerated as locked | 0 new |

- **New scored comparators:** 4 per dataset (BPB, Elastic Net, LightGBM, wellness-only); 8 supplementary contrasts.
- **Fits:**

  | | V2 encoder fits | LightGBM trainings | Elastic Net fits |
  |---|---:|---:|---:|
  | SoccerMon | 12 reproduction + 12 wellness-only + 36 history-length = 60 | 4 quarters × 3 seeds × 7 answers × 5 (4 inner + 1 refit) = 420; history-length 3 × 420 = 1,260 | 4 × 7 × 16 = 448 |
  | PMData | 9 reproduction + 9 wellness-only = 18 | 3 × 3 × 7 × 5 = 315 | 3 × 7 × 16 = 336 |

## 12. Expected outcome (stated before any computation)

- **S1 (V2 − BPB).** BPB may close part of V2's gap to the 7-day median. A longer median or an EWM may suit some
  answers, and V2's D0 readout already blends in the 7-day mean. **V2 may remain ahead by less than it is ahead of the
  7-day median, or the contrast may be inconclusive.** Either is reported in full.
- **S2 (V2 − Elastic Net).** A linear model on these features is a strong baseline. A small or inconclusive difference
  is plausible.
- **S3 (V2 − LightGBM).** **Boosting may match V2**, especially on SoccerMon where data is larger. On PMData (472-1,189
  training targets per month) boosting may overfit or match. Either is reported in full.
- **S4 (V2 − wellness-only).** The training load is expected to add little. A difference near zero (inconclusive) would
  mean V2's skill comes from the wellness history.
- **Error vs length of training history.** Both models are expected to improve with a longer training history, with
  flattening slopes. Whether V2 gains more from a longer history than LightGBM is open.
- **Nothing here changes the main study's verdicts.** A result unfavourable to V2 is reported as a supplementary
  finding, with no re-analysis or change of the main model.

## 13. Outputs, runtime and amendments

- **Code:** `paper/supp_baselines/` (runner, arms, features, tests), written only after the pin. Its SHA-256s are
  recorded in `PINS.md` after the tests pass and before any fit.
- **Results:** `paper/results/supp_baselines/` (REPORT.md, results.json, checks.json): aggregates only, with no athlete
  or participant IDs. The fit cache and unpacked PMData stay outside the repository.
- **Estimated runtime** (4 workers, single-threaded fits):
  - V2 encoder fits: about 30-40 min (SoccerMon about 1.5-3.5 min each, as measured in SWING_CAL; PMData about 15 s);
  - LightGBM: about 30-60 min;
  - Elastic Net: about 10 min;
  - checks: about 5 min;
  - **total about 1.5-2 h**.
- **Amendments:**
  1. **2026-12-07, owner-approved, before any fit.** Proof (c) of §7 failed as a pre-fit check (commit 65f0699): the
     training-encoder weights receive exactly-zero gradients and are shrunk by AdamW's decoupled weight decay; they do
     not stay at their initial values. It is replaced by (c′) (i)-(iii). Proof (a) is bit-identity in eval mode only,
     and arm 4 is reported as distributionally (not draw-) equivalent to a K=1 model in training. No model or arm
     changes.
  2. **2026-12-07, owner-approved, before any fit.** (c′)(iii) failed as a bit-identity check (commit 7b1d1fa): in 622
     of 2,090 steps the clipping norm with and without the zero-gradient parameters differed by 1-2 float32 ulps
     (relative ≤ 2.0e-7; the clip factor differed in 9 of the 48 clipped steps). (i) passed exactly; (ii) was not
     evaluated. (iii) becomes "numerically equivalent" (relative differences ≤ 1e-6, §7); (i) and (ii) stay exact, and
     (ii) must pass before any fit. No model or arm changes.

## 14. Owner answers and changes (2026-12-07, before the pin)

1. **Packages:** lightgbm 4.7.0, scikit-learn 1.9.1, scipy 1.18.1 in a separate environment outside the repository. All
   V2 fits run in the original `.venv-v2` only (§8 check 2).
2. **Arm 4:** input ablation approved, conditional on proof (a), bit-identity with the K=1 fusion. If any of (a)-(c)
   fails, the run stops and is reported (§7).
3. **BPB fallbacks:** the full training-side fold scaler, for consistency with V2's selection. The mild overlap with
   the inner slice for athletes with missing history is stated (§3).
4. **Change:** LightGBM objective `regression_l1`, because MAE is minimised by the median (§6). Elastic Net stays
   squared-loss and is labelled as such (§5).
5. **Change:** arm 5 is described as "error vs length of training history" (most recent fractions of days), not as
   "more data"; it does not test more athletes (§9).
6. **Contrasts:** on PMData, "V2" means M0 throughout (§2).
