# SYNTH V2, Step 0: audit of V1 (no training)

Branch `v2-dev`, created from `cloud-dev` at `2e35e48`. Read only; nothing in V1 was changed or retrained. Development data only
(≤ 2021-09-30, loaded through `devdata` with `guard_dates`). The counts come from `v2/audit/audit_counts.py`; its output is
`v2/audit/audit_counts.json` (aggregates only, no athlete IDs).

Two design documents are audited:
- **PDF:** `SYNTH_V2_Architecture_and_Training_Strategy.pdf`, which gives the block design and parameter counts.
- **DOC:** the shared Docs page "SYNTH V2 Architecture and Execution Spec", revision 4. Its sections up to the data contract are written; the later
  sections (architecture, objective, evaluation, plan, open items) are still placeholders.

Each answer cites the code it comes from. **⚠ marks a contradiction with the PDF, the DOC or the instruction message.**

---

## 1. Inputs, masks and missing data in V1

**Day layout.** The V1 input is `[N, 7, 26]` per window, in this per-day order:

| Columns | Content |
|---|---|
| 0–5 | training: 3 values + 3 masks |
| 6–19 | wellness: 7 values + 7 masks |
| 20–25 | metadata: 6 columns |

Sources: `synth_v0/calendar_features.py: DayStandardizer.transform_rows`, `CalendarWindows.flat_features`,
`synth_v1/stage2/models.py: Backbone64.daily_states`.

**Training values** (`calendar_pipeline.py`, lines 18–19, 86–113): `session_count`, `reported_duration_min` and `duration_weighted_rpe`,
aggregated per athlete-day from `session.json` records. Their masks are `session_count_valid`, `duration_valid` and `rpe_valid`.
- Σ(duration × RPE) / Σ duration over records that have both; RPE mean if the total duration is 0.
- `duration_valid` needs every record to have a duration.
- `rpe_valid` also needs no positive-duration record with RPE missing.

**The PDF's "3 values + 3 masks (UNVERIFIED)" is confirmed.**

**⚠ The training masks carry no information beyond "a session was recorded".**
- On development data all three masks are 1 on every day with a session record (`session_count_valid`, `duration_valid` and
  `rpe_valid` are each 1.000 on the 12,764 session days).
- On every day without a record, the values are NaN and the masks are 0. This is enforced: `validate_calendar_days` rejects
  "observed zero/rest" for unreported training.
- So for training, **an unreported day and a rest day cannot be told apart**: V1 treats both as unknown.
- A "real zero" exists only as a zero-duration session day, and there are **2** such days in the whole development calendar.
- The "missing vs real zero" distinction the DOC asks to preserve exists in practice only for wellness values. Wellness is a 1–10 or
  hours scale, so zeros are rare there too.

**Wellness:** the 7 targets in `WELLNESS` order (readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood),
each with a mask `obs_<v>`.
- `wellness_observed` = any of the 7 present.
- `wellness_complete` = all 7 present.
- Development calendar: 15,072 observed wellness days, of which 14,998 are complete; only 74 are partial.

**Metadata** (`calendar_pipeline.py`, lines 21–22, 67–72, 136–141), confirmed as **4 binary flags + 2 gaps**:

| Index | Column | Definition |
|---|---|---|
| 20 | `training_observed` | ≥ 1 session record on the day |
| 21 | `wellness_observed` | ≥ 1 wellness value on the day |
| 22 | `training_seen` | an earlier-or-same-day session record exists for this athlete |
| 23 | `wellness_seen` | same for wellness |
| 24 | `bounded_log_gap_training` | log(1 + min(gap, 28)) / log(1 + 28) ∈ [0, 1] |
| 25 | `bounded_log_gap_wellness` | same for wellness |

- The gap is the number of days since the last observed day, **0 on an observed day**.
- An unseen gap is filled with the cap 28, so its bounded value is 1.0 while the seen flag is 0.
- Indices 20, 22 and 24 are the training-derived ones: the V1 wellness-only variant zeroes them.

**⚠ The gaps are already log-transformed and bounded.** Applying the PDF's "log(1 + gap) → 1→4" to columns 24–25 would
apply the log twice, which the PDF itself warns against (p. 7).
- **V2 must take the integer `days_since_*` (capped at 28) and apply log1p once.**
- Equivalently, it may use the bounded value as is, with no second log.
- An unseen gap needs a finite placeholder, its embedding multiplied by the seen flag, and the seen flag kept.

**Calendar extent.** Calendar rows exist only from an athlete's **first evidence** (first session or wellness report) to the end of the export.
- Before that there are no rows, and the frozen window builder never pads.
- 20 of 50 athletes start after 2020-03-31; the latest first record is 2021-08-30.

**Normalisation** (`DayStandardizer.fit`):
- **What is fitted:** mean and SD (ddof 0) of the 10 numerical values (3 training + 7 wellness), over **unique calendar rows**
  dated `train_start..train_end` (not over window copies), observed values only. An SD below 1e-6 is replaced by 1.
- **Missing values:** a missing value becomes **0 after scaling** and its mask stays 0.
- **Metadata:** flags are not standardised; gaps are already bounded.
- **Target SDs:** the metric's target SDs are `wellness_scale`, the SDs of all observed training-period wellness *days*, not of target windows only.
- **Per fold:** robustness_dev refits all of this per split (`run.load_split`). V2 must do the same, which is the DOC's "fitted on each
  training fold only". ✓

## 2. Target eligibility (V1)

`build_window_manifest` plus `cohort_inclusive` (`calendar_pipeline.py`, lines 204–236). A target day u is eligible if all three hold:
1. u is `wellness_complete`: **all 7 answers observed**;
2. the athlete has ≥ H = 7 preceding calendar rows (no padding);
3. ≥ 1 wellness-observed day falls in u−7..u−1.

The split label comes from the target date, with the purge (`CalendarConfig.purge`) removing the first `purge` days of each
evaluation range.

**⚠ DOC contradiction.** The DOC says a target is eligible if "day u has at least one observed answer … matching V1". **V1 requires all
seven.**
- The 74 partial days are the most V2 could add.
- The PDF says "retain V1 eligibility initially".
- **Recommendation: keep V1's complete-target rule**, so V2 and R0 score the identical target set.

**⚠ Frozen-builder trap.** `CalendarConfig` sets `purge = history_days` unless told otherwise, and refuses `purge_days < history_days`.
- Calling the frozen builder with `history_days=28` therefore silently moves the split purge to 28 days.
- V2 must build its 28-day histories itself on top of the H = 7 target set (section 8), not call the frozen builder with H = 28.

## 3. 7-day mean and its fallbacks

`calendar_baselines.history_predictions` and `MeanReference`. Per target variable, independently:
1. the mean of that variable's observed values in u−7..u−1;
2. if none, the last observed value in u−7..u−1, which is necessarily also missing in that case, so this step never changes anything;
3. if none, the **athlete's training-period mean** (`MeanReference.fit` over training-day rows of the split);
4. if the athlete has no training-period rows, the **population training mean**.

In robustness_dev the population fallback is the split normaliser's `wellness_mean`, as in `experiments/improve`. These are the same
observed-days means.

The PDF's decoder baseline b = Σ m·y / Σ m over u−7..u−1, "with the exact train-derived V1 fallback", is this definition. V2 should
compute b with exactly these fallbacks, in standardised space, so the decoder's starting point equals the R0 7-day mean arm.

## 4. V1 JEPA loss and variance penalty

From `synth_v1/stage2/losses.py` and `configs/v1/stage2_64d_core.json`.

```
total = alignment + var(prediction) + var(online_wellness_encoder(future))           # coefficients [1, 1, 1]
alignment = mean_i  w_i · (1 − cos(prediction_i, stopgrad(EMA_target(future_i))))  # w = athlete weights, mean 1
var(z)    = mean_d  relu(0.5/√D − √(Var_batch(normalize(z))_d + 1e-4))             # D = 64 → threshold 0.0625
```

- The penalty is on **L2-normalised** vectors.
- The threshold is 0.5/√D = 0.0625.
- ε = 1e-4 sits inside the square root.
- The penalty is applied to **two** tensors (the predictor output and the online wellness encoding of the future day), each with weight 1.
- The variance terms are not athlete-weighted.
- The covariance coefficient is 0. Stage 3A's 0.01 was null.

**The future target is** `target_wellness = [standardised day-u answers, ones]` (14D, `gather_windows`). The EMA target encoder is a deep copy of the
online wellness modality encoder (14 → 32 → 64), updated with momentum 0.99 after every optimiser step.

**The V1 final recipe** (`experiments/improve/encoders.py`, arm `aux_0.3`) adds 0.3 · the athlete-weighted **MSE** of a linear
head (64 → 7) on the GRU context to the standardised targets.

**⚠ Differences from the PDF:**
- The PDF's alignment weight 0.1 is lower than V1's 1.
- The PDF's "VICReg-style mean max(0, γ − SD)" is written on unnormalised latents; V1 normalises first, and has two variance terms.
- The PDF's forecast loss is **MAE**. Every V1 supervised head (aux head, MLP readout, concat) trains on athlete-weighted **MSE** and
  only *selects* on MAE.

These are new choices, not V1 settings, and must be labelled so in the stage-L protocol.

## 5. Optimisation, epochs and early stopping in V1

| Part | Optimiser | Batch | Clip | Epoch budget and stopping | Final fit |
|---|---|---|---|---|---|
| JEPA encoder (improve / robustness_dev) | AdamW lr 1e-3, wd 1e-4 | 128 | 1.0 | Every 5 epochs a Ridge probe on L4 (fit on inner-fit, scored on inner slice); patience 6 evaluations; max 100 | Retrain from scratch on the whole training side for the selected epoch count, same seed |
| MLP readout (D → 32 → 7) | AdamW 1e-3 / 1e-4 | 128 | 1.0 | Every epoch on the inner slice; patience 15; max 100; athlete-weighted MSE | Retrain on the whole training side for that count |
| Supervised concat | AdamW 1e-3 / 1e-4 (`analysis/supervised_attention_h7/training_config.json`) | 128 | 1.0 | Every epoch; patience 15; max 100 | Retrain for the selected epoch |
| Blend | Grid w ∈ {0, 0.1, …, 1} per target, toward the 7-day mean, chosen on the inner slice with the *selection* model | | | | Applied to the refit model |

- Dropout is 0.1 throughout the V1 64D model.
- Selected encoder epochs were 5–20 in every block and in the 2021-Q4 run.
- Concat epochs were 35–62.

**⚠ Differences from the PDF:**
- The PDF proposes batch 64, max 60, patience 10 *epochs* on inner MAE, min improvement 1e-4, "restore best epoch" and no dropout.
- V1 uses batch 128, max 100, evaluation every 5 epochs with patience 6 evaluations, then **refits on the full training side**
  (no checkpoint restore).
- The PDF itself calls its settings "proposed additions".
- **Recommendation for comparability with R0:** use V1's convention. Select the epoch count on inner-fit → inner slice, then refit on
  the whole training side. This is what makes R0, robustness_dev and the 2021-Q4 run line up.

## 6. The 0.068 "target-readout benchmark"

Found in `diagnostics/DIAGNOSTIC_REPORT.md`, ladder table, row **L5**. The values are on the development validation set:

| Readout | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|
| Ridge | 0.1800 | 0.2097 | 0.2144 | 0.2014 |
| MLP | 0.0599 | 0.0677 | 0.0773 | **0.0683** |

**How L5 is computed** (`diagnostics/lib.py`, line 110):
1. Take the **EMA target encoder of the frozen Stage-2 64D encoders** (`analysis/v1/stage2_capacity/run_002`, seeds 0–2).
2. Apply it to the **true day-u wellness** `[y_std, 1]`.
3. Fit the diagnostics probe on training targets: Ridge alpha, or MLP 32-hidden with athlete-weighted MSE, its stopping epoch on the
   inner slice (patience 15), probe seed 0.
4. Score equal-athlete standardised MAE on validation.

**⚠ This is a reconstruction ceiling, not a forecast.**
- **What it means:** the input *is* the answer, so 0.068 only says that the 64D target latent keeps the 7 answers almost losslessly.
  It must never be compared with forecasting MAEs (≈ 0.55).
- **Bias in the encoder epoch:** the Stage-2 encoder epoch was chosen on validation, which slightly biases it.
- **Using it as a V2 target-quality gate is legitimate:** the V2 EMA target latent, probed the same way per fold, should reach a similar
  order of magnitude. A gap there signals a lossy target, not a forecasting result.
- **Gate rule:** it needs its own fold-matched V1 number, computed with the same probe. The figure 0.068 is from a different split and
  encoders.

## 7. V1 parameter counts and the PDF's arithmetic

V1 64D (`synth_v1.stage2.models.parameter_counts`):

| Component | Parameters |
|---|---:|
| Registry | 5,184 |
| Fusion | 34,304 |
| GRU | 24,960 |
| Predictor | 8,448 |
| **Online total** | **72,896** |
| EMA target | 2,656 |
| Total stored | 75,552 |

**PDF block counts, checked by hand:**
- Feature block 1 → 8 → 8 is 16 + 72 = 88 parameters, plus an 8D missing token = 96 per feature.
- Training branch: 3 × 96 + (27·32 + 32) + (32·64 + 64) = 288 + 896 + 2,112 = **3,296** ✓.
- Wellness branch: 7 × 96 + (63·32 + 32) + 2,112 = 672 + 2,048 + 2,112 = **4,832** ✓.
- GRU 64/64: 3 × (2 · 64 · 64 + 2 · 64) = **24,960** ✓ (identical to V1).

The totals (94,217 online, 99,049 stored) will be checked by the Step 3 unit tests against the instantiated model.

## 8. What a 28-day history does to eligibility, per fold

Each fold uses the robustness_dev split (7-day purge). "H7" is V1's eligible set, i.e. the R0 target set.

| Fold | Train H7 | … with < 28 preceding rows | Inner slice H7 (< 28) | Eval H7 (athletes) | Eval H7 with < 28 rows | Strict H28, no padding: train / eval (athletes) | Eval lost with a 28-day purge |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2020-Q4 | 4,672 | 561 | 1,114 (15) | 1,950 (35) | 4 | 4,127 / 1,951 (34) | 563 (29%) |
| 2021-Q1 | 6,759 | 565 | 759 (0) | 2,556 (41) | 54 | 6,216 / 2,514 (41) | 412 (16%) |
| 2021-Q2 | 9,150 | 619 | 1,278 (10) | 2,397 (42) | 28 | 8,565 / 2,393 (40) | 505 (21%) |
| 2021-Q3 | 11,563 | 633 | 1,110 (14) | 2,830 (47) | 69 | 10,988 / 2,794 (47) | 580 (20%) |
| dev split | 11,775 | 647 | 1,128 (28) | 2,607 (47) | 59 | 11,186 / 2,579 (47) | 479 (18%) |

- **Strict H28** is the frozen rule with H = 28: ≥ 28 preceding calendar rows and ≥ 1 wellness day in u−28..u−1.
  - It drops about 550–650 training windows.
  - It changes the evaluation set: it loses windows near an athlete's start and adds a few with wellness only in u−28..u−8.
    2020-Q4 even gains one window, and 2021-Q2 loses two athletes.
  - The "would-be added" targets (wellness only in u−28..u−8) number 17–62 per training side and 5–34 per evaluation block.
- **⚠ The PDF says "do not pad days before the first eligible evidence"** and that a longer context "reduces early-window eligibility". The DOC says
  those days are "marked 'not yet seen' and are not padded". Your instruction says "'not yet seen' before an athlete's first record".
  These are compatible only under one reading: **keep the 28 positions, put no fabricated values in them, set every mask and seen flag
  to 0, and add an explicit "before first record" flag.** This is padding by position, never by value.
- **Recommendation:**
  - **The V2 target set equals the V1 H7 eligible set exactly**, per fold. Its 28-day histories fill positions before the first record as
    "not yet seen".
  - This keeps every comparison on the identical targets as R0 and robustness_dev, without dropping 4–69 evaluation windows per block.
  - Stage T's 7-, 14- and 28-day arms then share this target set by construction.
  - The strict-H28 counts above stay as a descriptive sensitivity check only.
- **⚠ Purge.** The PDF asks for a purge of **at least 28 days** at split boundaries ("no shared window" convention). Your frame says to use
  robustness_dev's **7-day** purge.
  - A 28-day purge would drop 16–29% of every evaluation block and break the alignment with R0 and robustness_dev.
  - With forward-chaining splits, a shorter purge leaks no *evaluation* label into training. Training targets all precede the evaluation
    block, and normaliser, SDs and fallbacks are fitted on training days only.
  - The only effect is that evaluation histories contain days that were training targets, which is ordinary forecasting.
  - **Recommendation: 7-day purge (your frame).** Record the PDF rule as not adopted, with this reason, in every protocol.

## 9. Match context: coverage of `game-performance.csv`

The file has 155 rows, from 30 players (20 in Team A, 10 in Team B), all in the calendar. The columns are `player_name`,
`team_performance`, `offensive_performance`, `defensive_performance` and `timestamp`. There is no opponent, no home/away flag and no
kick-off time.

| Team | Rows | Pooled match dates | Reports per date (min / median / max) | Dates by month | Largest gap |
|---|---:|---:|---|---|---:|
| A (27 athletes) | 104 | 33 | 1 / 1 / 11 | 2020: Jun 2, Jul 3, Aug 6, Sep 3, Oct 4, Nov 3; 2021: Apr 1, Aug 7, Sep 4 | 158 days |
| B (23 athletes) | 51 | 25 | 1 / 1 / 5 | 2020: Aug 6, Sep 3, Nov 1; 2021: Aug 9, Sep 6 | 269 days |

**Coverage is inadequate for a match-context stage.**
1. **Gaps in the 2021 season.** Both teams trained every month (training records span 2020-01 to 2021-09). Yet in 2021 there are no
   pooled match dates for May–July in either team, and Team B has none at all from December 2020 to July 2021.
   - The 2021 league season was under way in those months, so these are missing reports, not missing matches.
   - A "days since last match" feature would read "no match for months" during the season.
2. **Unreliable pooled dates.** The median is **one** report per match date. Several pooled "dates" are probably one player's entry
   rather than a fixture: Team B's median gap between dates is 3.5 days.
3. **Post-match reports.** A report dated u is written after the match, so it says nothing about "match on day u" before the match.
   The DOC acknowledges this and plans to use **public league fixture lists** for "match on day u".
   - **⚠ That would be a new external data source.** CLAUDE.md says the public SoccerMon release is the only data available. Adding one
     needs your explicit decision; it would be dated ≤ 2021-09-30, so it is not test data.
   - Without it, the only leak-free feature is "days since the last game report dated before u", and gaps 1–2 make that unreliable.

**Recommendation:** treat stage C as **not viable from SoccerMon alone**. Either drop it, or approve an external fixture list as a
separately documented source, with its provenance and team-name matching audited first.

## 10. Personal-baseline features (DOC, new)

DOC definition: for each of the 7 wellness and 3 training values, (value − athlete's own mean over the previous 28 days) / own SD over
the same days, masked. The fallback is the training-fold population values when fewer than 7 days are observed.

**Points to fix in the Step-1 protocol:**
- **(a) Window.** Use u−28..u−1 strictly (the history window). The value being normalised is each history day's own value, so
  each day t uses the stats of t−28..t−1, or one shared stat over u−28..u−1. These are different features; I propose **one shared
  stat per window over u−28..u−1** (simplest, no extra look-back beyond 28 days).
- **(b) Fallback.** When fewer than 7 observed days are available, use the training-fold population mean and SD. Then the feature equals
  the ordinary standardised value.
- **(c) Zero SD.** An athlete with a constant value over 28 days (common for some 1–5 scales) has SD 0. This needs an SD floor; I
  propose the population SD × 0.1, to be set in the protocol before any run.
- **(d) Training values.** They are mostly unknown on non-session days, so their personal stats rest on session days only.

## 11. Other contradictions and remarks

- **Imports.** The DOC says "V2 may import nothing from V1 code". Your rule 3 allows `devdata`, `confirmation.metric` and
  `confirmation.bootstrap` (and the frozen training code for R0 only). **I follow your rule 3**: V1 and V2 are scored by the same
  metric code.
- **Tags.** The DOC says protocols are "committed and tagged". Your rule 2 forbids tags. **Protocols are pinned by commit hash.**
- **Decoder.** The PDF (p. 12) has a plain residual decoder ŷ = b + Δŷ with zero-init. Your Step 3 asks for a *gated* residual,
  b + α_k(direct − b). With zero-init the two are different parametrisations; the gated one is a learned per-target blend, matching the
  DOC's "learned per-answer gated blend". I will implement the gated form and keep the plain residual as a stage-D arm.
- **Inner slice vs nested folds.** The PDF suggests nested rolling-origin selection on earlier folds. Your frame uses robustness_dev's
  rule: the last 6 weeks inner slice, inner fit ending 8 days before. I follow your frame.
- **Data-volume claims.** The PDF's counts (731 dates, 16,265 sessions, 17,008 wellness days) are full-release numbers. The development
  data (≤ 2021-09-30) has 631 calendar dates, 14,629 session records and 15,072 observed wellness days. The PDF's 50 athletes (27 + 23)
  is ✓.
- **What V2 has to beat.** On the four blocks, V1 final (aux_0.3 + blend) averages 0.5360 and concat+blend 0.5390. The plain 7-day mean
  averages 0.5408 (block 2021-Q1: 0.5270, better than V1 final's 0.5359). V1 final's advantage over the 7-day mean is not robust:
  −0.0047 [−0.0117, +0.0019]. Its advantage over control+blend is −0.0008 (not robust).
  - On 2021-Q4 (exposed), V1 final − concat+blend was −0.0018 [−0.0062, +0.0028].
  - **The bar is effectively "beat the 7-day-mean-anchored models by more than about 0.003–0.005"**, and the DOC's "1–3% better" (about
    0.005–0.016) would be a large effect by V1's standards.
  - Promotion margins in each protocol should be set with this in mind, and a null result is likely for several stages.
- **Swing-day definition** for reporting (`diagnostics/run_diagnostics.py`, lines 230–236): per window, the mean over targets of
  |y − r7| / SD; tertiles of the evaluation windows of the same block. I will reuse this definition per fold.

## 12. Proposed Step 1 (awaiting approval)

- `v2/` package layout: `data`, `models`, `train`, `eval`, `tests`, `configs`, `protocols`, `results`.
- `.venv-v2`: a copy of the `.venv` package set (torch CPU) with the versions pinned in `v2/requirements.txt`.
- `v2.data` builds, per fold, 28-day windows on exactly the V1 H7 target set:
  - "not yet seen" positions;
  - gaps from the integer `days_since_*` with a single log1p;
  - the personal-baseline features per section 10;
  - train-fold-only normaliser, target SDs and 7-day-mean fallbacks, re-implemented and tested equal to V1 (≤ 1e-12) on all folds.
- Unit tests: date guard; no day-u leakage (perturbing day u changes no input); missing vs zero; all-missing days; window counts and
  target keys identical to the V1 H7 manifest per fold; 7-day-mean b identical to V1's `rolling_mean_7d`.
- `scripts/cloud_check.py` re-run and PASS recorded before anything else.

**Decisions needed from you before Step 1:**
1. Purge of 7 days (recommended) vs the PDF's 28.
2. Target set = V1 H7 complete-target set with "not yet seen" padding by position (recommended) vs the DOC's "≥ 1 observed answer" and
   strict no-padding.
3. Personal-baseline variant (shared per-window stats over u−28..u−1, SD floor).
4. Stage C: drop it, or approve an external fixture list.
5. Selection convention: V1's "select the epoch count on the inner slice, then refit" (recommended) vs the PDF's "restore best
   checkpoint".
