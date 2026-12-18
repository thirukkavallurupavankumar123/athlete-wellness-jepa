# PAPER stage 1: PMData external replication protocol

Status: **approved by the owner on 2026-12-07** with the answers to O1-O5 recorded in §11. It is pinned by the commit
and SHA-256 recorded in `paper/protocols/PINS.md`. At approval no model had been trained and nothing had been scored on
PMData. Any change after the pin goes in §12 (Amendments) with a date and reason, and the scores keep the label of the
version they ran under.

Sources: owner decisions of 2026-12-07 (items 1-7 below are theirs, restated without change of meaning); the stage-0 audit
`paper/audit/PMDATA_AUDIT.md` (commit 31cfc04); the V2-INC recipe as pinned in `v2/protocols/FINAL.md`. Window counts in §8
come from the audit script's logic (`paper/audit/pmdata_audit.py`) run on the unpacked data outside the repository, and
are aggregates only.

The owner's answers to the open questions of the draft (O1-O5) and the added scaler rule are in §11. Where they changed
the draft (O4: metric SDs), the text below already follows them.

---

## 1. Question and claims

Does the locked SYNTH recipe (V2-INC), refitted unchanged on a second, independent cohort (PMData: 16 recreational
participants, Nov 2019 - Mar 2020, PMSys wellness + sRPE + Fitbit), forecast next-day wellness better than simple
per-person baselines? Does adding wearable (Fitbit) day summaries help?

Primary contrasts (fold design A, primary target rule):

| # | Contrast | Reads as |
|---|---|---|
| C1 | M1 − M0 | Do Fitbit day features add to wellness + sRPE? |
| C2 | M0 − 7-day median | Does the SYNTH recipe beat the strongest simple baseline? |
| C3 | M1 − 7-day median | Does the recipe plus wearables beat it? |

Negative = the first model has lower error (better). Everything else is secondary or descriptive.

PMData is a different population (recreational participants, not elite footballers) on the same PMSys questionnaire.
This is a **replication of the recipe** (refit from scratch), not a transfer of SoccerMon weights. No SoccerMon weights,
normalisers or scores enter any PMData fit.

## 2. Data and provenance

- Release: PMData (Thambawita et al., MMSys 2020), official host `datasets.simula.no/downloads/pmdata.zip`. Provenance,
  file sizes and SHA-256 values are in the audit §1:
  - original zip SHA-256 `53a49d94…125357` (owner-computed);
  - reduced zip `pmdata_fitbit_pmsys.zip`, 24,864,681 bytes, SHA-256 `1a97dda9…c464fe7`.
- Files used per participant:
  - `pmsys/wellness.csv`, `pmsys/srpe.csv`;
  - `fitbit/steps.json`, `very_active_minutes.json`, `moderately_active_minutes.json`, `time_in_heart_rate_zones.json`,
    `sleep.json`, `resting_heart_rate.json`.
- Not used: `pmsys/injury.csv`, food/Google Docs files, `participant-overview.xlsx` (demographics; not read), all other
  Fitbit files (`heart_rate.json` was removed from the reduced zip).
- **Handling:**
  - Raw data stays outside the repository, unpacked by the path-checked extractor.
  - The pipeline takes the unpacked path as an argument and writes derived tables to a working directory outside the
    repository (or a git-ignored path).
  - Never committed: raw or derived per-day files, participant IDs (p01…p16), or any per-participant row.
  - Results files hold aggregates only. Per-participant values appear only as anonymous ranks (#1…#16, the audit's
    labels) where a figure needs them.
  - Python reads the data with `-I`; nothing inside the data directory is executed.
- SoccerMon rules are unchanged:
  - no SoccerMon data is read by the PMData pipeline;
  - `devdata` and its 2021-10-01 guard stay in force (all PMData dates are < 2020-04-01, so `v2.data.calendar.prepare`'s
    guard call passes unchanged).

## 3. Data pipeline (exact)

### 3.1 Calendar

- **Dates.** Every timestamp is converted UTC → Europe/Oslo and the local date taken. Fitbit `dateTime` / `dateOfSleep`
  values are already device-local dates and are used as given.
- **Range.** One contiguous calendar per participant: from the participant's first PMSys record (wellness or sRPE) to the
  study end E = the last wellness date in the cohort (2020-03-31). 2,299 participant-days in total.
- **Wellness.**
  - Reports are ordered by `effective_time_frame`; with several on one local date, the **last** one is used.
  - Columns: readiness, fatigue, sleep_duration (`sleep_duration_h`), sleep_quality, stress, soreness, mood.
  - Validity per variable (**primary rule R1**):

    | Variable | Valid range |
    |---|---|
    | readiness | 1..10 |
    | the five 1..5 scales | 1..5 |
    | sleep_duration | 0..24 h |

  - Readiness 0 and a 0 on any 1..5 scale count as **missing for that variable only**.
  - **Sensitivity rule R0:** the same as R1, except readiness 0 is valid (0..10). Zeros on the 1..5 scales stay missing
    under R0.
  - Invalid values become NaN with mask 0. `wellness_observed` = at least one of the seven valid.
- **Training (sRPE)** for local date d = the local date of `end_date_time`; records with that date are aggregated exactly
  as SoccerMon's adapter does (`synth/synth_v0/calendar_pipeline.py` lines 83-111):

  | Field | Definition |
  |---|---|
  | `session_count` | number of records; `session_count_valid` = 1 |
  | `reported_duration_min` | Σ `duration_min` |
  | `duration_valid` | every record has a duration |
  | `duration_weighted_rpe` | Σ(dur·rpe) / Σdur over records with both; the plain RPE mean if Σdur = 0 |
  | `rpe_valid` | `duration_valid` and no positive-duration record lacks RPE and (Σdur > 0 or ≥ 1 RPE) |

  - `training_observed` = at least one record on d.
  - Days without a record have training unobserved (as in SoccerMon: there is no "rest day" report).
  - A value is NaN wherever its mask is 0.
- **Schema.** The result is the V2 raw calendar contract (`v2.data.calendar.REQUIRED`): `athlete_id` = an opaque label,
  `team` = `"PMData"` (one cohort; no model input uses it), `date`, 3 training values + 3 masks, 7 wellness values +
  7 `obs_*` masks, `training_observed`, `wellness_observed`. Its own validation applies unchanged:
  - values finite exactly where masks are 1;
  - contiguous days;
  - `wellness_observed` consistent with the masks.

  `prepare()` then adds `wellness_complete`, `pos`, the seen flags and the integer gaps unchanged.

### 3.2 Targets and windows (owner item 3)

- A target day u is eligible when (`v2.data.windows.eligible_targets`, unchanged):
  - u is complete (all seven valid under the rule in force);
  - pos(u) ≥ 7;
  - at least one wellness-observed day in u−7..u−1.
- Counts: R1 = **1,546** targets; R0 = 1,609.
- History H = 14 calendar days u−14..u−1, built by `v2.data.windows.build` (unchanged). Rows before the participant's
  first record get the not-yet-seen flag, as in V2.
- The strict-H14 variant (1,456 targets) is **not** used; it was descriptive in the audit only.

### 3.3 What is reused from V2, and what is new

V2, V1 and V3 files are **read-only**. Everything new lives in `paper/pmdata/` (code) and `paper/results/pmdata/`
(aggregates).

| Piece | Source |
|---|---|
| `calendar.prepare`, `windows.eligible_targets`, `windows.build`, `v1_front.to_inputs` | V2, imported unchanged |
| `V1FinalArm("final")`, `recipe.fit_v1_final` | V2, imported unchanged (M0) |
| `stage_ri.frame.round_to_answers`, `rmse_composites`; `stage_t.stats` bootstrap | V2, imported unchanged |
| `normalize.rolling_mean_7d`, `stage_dc.run_dc.rolling_median_7d` | V2, imported unchanged |
| PMData fold (dates, 21-day inner slice) | **new**, `paper/pmdata/folds.py` |
| PMData fold scaler | **new**, same definitions as `v2.data.normalize.FoldScaler` |
| Integer answer grid | **new**, per owner item 5 |
| Fitbit features + third modality (M1) | **new**, `paper/pmdata/fitbit.py`, `paper/pmdata/model_m1.py` |
| Persistence baseline | **new**, re-implementation of `synth_v0/calendar_baselines.py` |

**Why the fold and scaler must be new (found while drafting).** `v2/data/folds.py` hard-codes
`TRAIN_START = 2020-01-01`, and both `Fold.segments` and `FoldScaler.fit` drop every row before it. PMData starts in
November 2019. Reusing them would silently discard the Nov-Dec training data: 551 of the 1,546 targets, and all of fold
A-Jan's training set. The new classes keep the same definitions with no lower date bound:

- **Scaler:** mean and SD (ddof 0) of the 10 calendar values over observed training-side calendar rows; an SD < 1e-6
  becomes 1; per-participant wellness means are the fallbacks.
- **Fold:** the same 7-day purge.

A test checks that on the SoccerMon development calendar (restricted to dates ≥ 2020-01-01) they give **bit-identical**
results to V2's classes.

### 3.4 Leakage rule

- All inputs for target u come from days ≤ u−1.
- The wellness target of u (reported on the morning of u) is never an input.
- For Fitbit, see §4.2.

## 4. Models (owner item 4)

There are two learned configurations (M0, M1) and three baselines, with no tuning: every setting below is fixed now.
The epoch count and the readout's early stop / blend weight are chosen on the inner slice by the V2 recipe's own rules
(§6), then the model is refit. Encoder seeds are 0, 1 and 2, scored separately; the readout seed is 0.

### 4.1 M0: the V2-INC recipe refitted on PMData

- Architecture: `V1FinalArm("final")`, 73,351 parameters, H = 14, input [14, 27]:
  - 3 training values + 3 masks;
  - 7 wellness values + 7 masks;
  - 6 metadata channels;
  - the not-yet-seen flag.
- Objective and optimiser as FINAL.md: V1 JEPA loss + 0.3 × aux MSE; AdamW (lr 1e-3, weight decay 1e-4); batch 128;
  gradient clip 1.
- Epoch selection: Ridge probe on L4 every 5 epochs; patience 6; maximum 100.
- Readout D0: MLP 64 → 32 → 7, early-stopped on the inner slice (patience 15), plus a per-target blend with the 7-day
  mean, w ∈ {0, 0.1, …, 1}, chosen on the inner slice.
- Entry point: `recipe.fit_v1_final(fd, 14, seed)` on a PMData fold object exposing the same interface.

**Metadata handling (owner asked to specify and justify).** V2-INC has no identity or context metadata. Its 6 metadata
channels are:

- `training_observed`, `wellness_observed`;
- `training_seen`, `wellness_seen`;
- days since training / wellness, as log1p(d)/log1p(28) capped at 28.

All six are derived from the observation pattern alone, so they are **recomputed from PMData by `prepare()` and used
unchanged**. `team` and `athlete_id` are not model inputs in V2-INC. Nothing SoccerMon-specific (team, position, match
calendar) exists in the recipe, so nothing needs replacing or dropping.

PMData's `participant-overview.xlsx` (age, sex, height) is **not** added. Doing so would change the architecture, and
with 16 participants a static per-person input could act as an identity code.

Justification: M0 must be the recipe as locked. Any metadata change would make C2 a test of a different model.

### 4.2 M1: M0 + Fitbit day features (labelled "M1 (+Fitbit)" everywhere)

**Features of calendar day d.** Six features; each has a value and a mask (1 = valid), so 12 input dimensions.

| # | Feature | Definition (day d) | Transform | Valid (mask = 1) when |
|---|---|---|---|---|
| F1 | steps | Σ minute steps (`steps.json`) dated d | log1p | worn(d) |
| F2 | MVPA minutes | very_active + moderately_active minutes dated d | none | worn(d) and both values present |
| F3 | HR-zone minutes | IN_DEFAULT_ZONE_1 + _2 + _3 minutes (`time_in_heart_rate_zones.json`; BELOW_DEFAULT_ZONE_1 excluded) | none | worn(d) and a record for d |
| F4 | sleep minutes asleep | `minutesAsleep` of the main sleep with `dateOfSleep` = d | none | value > 0 |
| F5 | sleep efficiency | `efficiency` of the same sleep log | none | value > 0 |
| F6 | resting HR | `resting_heart_rate.json` value dated d | none | value > 0 |

- **Wear flag:** worn(d) = steps(d) > 0. It is F1's mask, so it needs no separate channel. Activity features F1-F3 are
  masked when the device was not worn (an unworn day reports 0 active minutes; audit §6).
- **Main sleep:** the log with the most `minutesAsleep` among those with that `dateOfSleep` (the audit's rule).
- Sleep (F4, F5) and resting HR (F6) use their own validity, independent of the wear flag.
- A participant without a file (2 have no resting-HR file) has that feature's mask at 0 on every day.
- **Timing (leakage).** M1 uses Fitbit days u−14..u−1 only, aligned with the other history rows.
  - `dateOfSleep` = d is the night that **ends on the morning of d**.
  - For target u, the most recent sleep input is therefore the night ending on the morning of u−1.
  - The night ending on the morning of u (logged before the morning-u report) is **deliberately excluded**: the owner's
    rule is inputs ≤ u−1.
  - Activity and resting HR of day d ≤ u−1 are complete before u.
- **Standardisation.** Each value (after log1p for F1) is standardised with the mean and SD (ddof 0; an SD < 1e-6
  becomes 1) of its valid values on the fold's training-side calendar rows:
  - fold A: dates ≤ train_end;
  - fold B: training participants only.

  Standardised values are clipped to [−5, 5]. Masked values are set to 0.
- **Scaler rule (owner, 2026-12-07; all inputs).** The Fitbit feature scalers and every other input scaler (the 10
  calendar values of §3.3) are fitted **per fold on that fold's training rows only**: fold A, calendar rows dated
  ≤ train_end; fold B, the 12 training participants' calendar rows. No evaluation-period row (A) or test participant (B)
  contributes to any mean, SD or fallback. Under R0 the scalers are refitted on the R0 calendar.
- **Input:** [14, 39] = M0's 27 channels + F1..F6 values (channels 27-32) + F1..F6 masks (33-38).
- **Architecture change (only this):**
  - A third modality, `fitbit`: `ModalityEncoder(12)` (Linear 12→32, GELU, LayerNorm, Dropout 0.1, Linear 32→64) plus
    an identity vector. 2,592 + 64 = **2,656 extra parameters → 76,007 in total** (checked at implementation).
  - Modality presence = at least one of the six masks is 1.
  - Fusion generalised from the hard-coded 2 tokens to K tokens (`reshape(-1, K, D)`). Nothing else changes:
    - the attention key-padding mask already ignores absent modalities;
    - the 6 metadata channels stay the same 6;
    - a day with only Fitbit data present is "active", so it gets the attention output rather than the empty-day vector.
  - The JEPA target encoder (next-day wellness), predictor, aux head, readout and every hyperparameter are identical
    to M0.
- **Equivalence tests (stage 2, before any M1 fit):**
  - (a) the generalised fusion with K = 2 is bit-identical to `v1_front.Fusion` on random inputs;
  - (b) M1 with all Fitbit masks set to 0 gives the same forward output as M0 with the same weights;
  - (c) M1's shared modules start from the **same initial values as M0** for the same seed. M0's modules are built
    first under `torch.manual_seed(seed)` exactly as `V1FinalArm`; the Fitbit encoder and identity are then initialised
    from a separate `torch.Generator` seeded with 10,000 + seed.

  Training randomness (dropout, batch order) diverges after initialisation; this is accepted.

### 4.3 Baselines (deterministic)

Each baseline works per target on observed raw values in u−7..u−1. "Fallback" means the participant's training-side
mean, else the population training mean (`FoldScaler.fallback` definitions). In fold B a test participant has no
training rows, so the population mean applies.

| Baseline | Prediction |
|---|---|
| **7-day median** | median of the observed values; else fallback (`rolling_median_7d`) |
| **7-day mean** | mean of the observed values; else fallback (`rolling_mean_7d`) |
| **Persistence** | the most recent observed value; else fallback (as V1 `calendar_baselines.py`) |

## 5. Folds (owner item 2)

### 5.1 Design A: rolling monthly origin (primary)

Three folds, one per evaluation month. Training = all eligible targets dated ≤ train_end = eval_start − 8 days (7-day
purge), from all participants. The inner slice is the last **21** days of training targets; the inner fit is the
targets ≤ inner_start − 8 days (V2's INNER_GAP).

| Fold | Eval | Train end | Inner slice | Inner fit end |
|---|---|---|---|---|
| A-Jan | 2020-01-01..01-31 | 2019-12-24 | 2019-12-04..12-24 | 2019-11-26 |
| A-Feb | 2020-02-01..02-29 | 2020-01-24 | 2020-01-04..01-24 | 2019-12-27 |
| A-Mar | 2020-03-01..03-31 | 2020-02-22 | 2020-02-02..02-22 | 2020-01-25 |

December cannot be an evaluation month: its inner fit would be empty (audit T6).

The fold scaler and metric SDs are fitted on that fold's training side only.

**Pooled A.** Each evaluation target appears in exactly one fold:

1. Each fold's standardised absolute errors use that fold's SDs.
2. The per-participant composite is the mean over all of the participant's evaluation targets across the three folds
   (per target, then the mean over the 7 targets).
3. The pooled score is the equal-participant mean over the 16 participants.

### 5.2 Design B: leave-participants-out 4 × 4 (secondary)

- **Groups.** Participants are ranked by R1 eligible targets (ties by calendar days; there are no ties) and dealt in a
  snake order (1-2-3-4-4-3-2-1 …) into 4 groups of 4.
- Each fold tests one group on **all** its eligible targets and trains on the other 12 participants' eligible targets.
- The inner slice is the training participants' last 21 days (2020-03-11..03-31); the inner fit is ≤ 2020-03-03.
- Scaler and SDs come from the training participants only.
- B tests **generalisation to new people**, not to the future: training and test periods overlap in calendar time. It is
  labelled accordingly.
- Pooled B = each participant scored in the one fold where they were tested; equal-participant mean over 16.

### 5.3 Fold reporting rule (owner item 2)

A fold is reported on its own only if it has **≥ 10 participants with ≥ 10 evaluation targets each**.

- **A:** Jan 16, Feb 16 and Mar 11 participants qualify (§8), so all three monthly folds are reported.
- **B:** every fold has 4 test participants, so **no B fold can be reported on its own**. Only pooled B is reported (see
  O2).

## 6. Selection and refit (no tuning)

Per fold and seed (the V2 recipe, unchanged):

1. **Epochs.** Train on the inner fit and probe L4 with Ridge on the inner slice every 5 epochs (patience 6, maximum 100).
   The epoch count is the best probe epoch.
2. **Refit** the encoder from scratch on all training targets for that epoch count.
3. **Readout D0:**
   - Early-stopped on the inner slice; then the per-target blend weight w is chosen on the inner slice.
   - Refit on all training targets for the chosen epochs and w, as `recipe.fit_v1_final` does.
4. Predict the evaluation targets once.

No evaluation-period target is used for any choice.

- Configurations tried: **2 learned** (M0, M1) **+ 3 deterministic baselines.** No other configuration is fitted on
  PMData.
- Fits:
  - fold A: 3 folds × 2 models × 3 seeds = 18 (each with its inner run);
  - fold B: 4 × 2 × 3 = 24;
  - R0 sensitivity on fold A: 18 more (O3).
  - Total: **60 encoder fits** (each a selection run plus a refit).

## 7. Metric and inference

### 7.1 Metric (owner item 5)

- **Primary:** equal-participant standardised MAE **after rounding**.
  - Predictions are rounded to the nearest point of an **integer grid** for all seven targets (whole-hour sleep
    included), using `round_to_answers`; ties go to the lower value.
  - Per target, the grid spans the integers from the minimum to the maximum training-target value of the fold.
  - |error| ÷ SD_v is averaged within participant per target, then over the 7 targets, then over participants with
    equal weight.
  - SD_v = the fold scaler's wellness SD: SD (ddof 0) of the observed values of variable v over the fold's
    **training-side calendar rows** (V2's definition, `FoldScaler.wellness_scale`; owner answer O4). This keeps the
    metric identical in definition to the SoccerMon results. The same SDs are used by the inner-slice probe and
    readout, exactly as in `recipe.fit_v1_final`.
- **Secondary:** the same structure, **unrounded** RMSE: `rmse_composites` (per participant √mean sq. error / SD_v, mean
  over targets, equal-participant mean).
- **Seeds:** each seed is scored separately and the three scores averaged. Predictions are never averaged. Baselines are
  deterministic.

### 7.2 Inference (owner item 6)

For each contrast X − Y the per-participant pooled composite difference is averaged over seeds. Two statistics are then
reported:

1. **Paired participant bootstrap** (resample the 16 participants with replacement; 2,000 draws; seed 1729; percentile
   95% CI), using the V2 stats code.
   - With only 16 clusters, percentile intervals are approximate and may under-cover. The report says so.
2. **Sign count:** the number of participants whose difference favours X (< 0).
   - Exact ties (difference = 0) are excluded and n reduced.
   - One-sided exact binomial (sign) test, p computed and reported.

**"Robust" label.** A contrast is robust only if all three hold, in the same direction:

- (i) the pooled A 95% CI excludes 0;
- (ii) at least 2 of 3 monthly folds have point estimates in that direction;
- (iii) the sign count clears the threshold in that direction: **≥ 12/16** (one-sided exact sign test p < 0.05;
  owner answer O1). Exact ties (difference = 0) are excluded and the threshold is recomputed for the reduced n as the
  smallest k with one-sided p < 0.05 (n = 16 → 12, 15 → 12, 14 → 11, 13 → 10, 12 → 10).

Otherwise the label is:

- "favourable, not robust": a point estimate in a direction without all three;
- "inconclusive": the CI includes 0.

**Fold B** reports the pooled CI and sign count, labelled "descriptive (new participants)". It is **never** labelled
robust (owner answer O2).

- **Multiplicity:** three primary contrasts, with no adjustment. All three are reported whatever their outcome.
- **Secondary-metric results** are reported for every contrast but cannot make a contrast robust.

### 7.3 Sensitivity and descriptive results

- R0 (readiness 0 valid) on **design A only** (owner answer O3): the three primary contrasts with the same inference,
  labelled "sensitivity".
- Descriptive only:
  - per-target errors;
  - per-fold scores;
  - the 7-day-mean and persistence baselines (and their contrasts with M0);
  - Fitbit missingness on evaluation days.

## 8. Window counts per fold

These are aggregates, computed with the audit script's calendar and eligibility logic. The counts are expected to
reproduce exactly in stage 2; any difference stops the run.

### 8.1 Design A, primary rule R1 (targets)

| Fold | Train (participants) | Inner fit (participants) | Inner slice (participants) | Eval (participants) | Eval participants with ≥ 10 targets | Eval targets per participant, min-max |
|---|---:|---:|---:|---:|---:|---:|
| A-Jan | 472 (16) | 135 (15) | 245 (16) | 369 (16) | 16 | 12-31 |
| A-Feb | 839 (16) | 505 (16) | 261 (16) | 359 (16) | 16 | 13-28 |
| A-Mar | 1,189 (16) | 850 (16) | 255 (16) | 267 (15) | 11 | 5-29 |
| Pooled A eval | | | | **995 (16)** | | |

### 8.2 Design A, sensitivity rule R0

| Fold | Train | Inner fit | Inner slice | Eval (participants) | Eval participants with ≥ 10 targets |
|---|---:|---:|---:|---:|---:|
| A-Jan | 516 | 152 | 266 | 376 (16) | 16 |
| A-Feb | 897 | 552 | 267 | 360 (16) | 16 |
| A-Mar | 1,248 | 908 | 256 | 271 (15) | 11 |

### 8.3 Design B (LPO 4 × 4), R1 (R0 in brackets)

| Fold | Test participants | Test targets | Test participants with ≥ 10 targets | Train | Inner fit | Inner slice |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 4 | 385 [389] | 4 | 1,161 [1,220] | 985 [1,041] | 121 [124] |
| B2 | 4 | 383 [387] | 4 | 1,163 [1,222] | 976 [1,031] | 131 [135] |
| B3 | 4 | 386 [391] | 4 | 1,160 [1,218] | 972 [1,029] | 132 [133] |
| B4 | 4 | 392 [442] | 4 | 1,154 [1,167] | 997 [1,006] | 108 [112] |
| Pooled B | 16 | 1,546 [1,609] | | | | |

Context: SoccerMon V2 trained on several thousand targets per quarter. PMData A-Jan trains on 472 and selects its epochs
from an inner fit of 135 targets. Fold A-Jan is the weakest fold and is reported as such.

## 9. Expected outcome (owner item 7, stated before any fit)

**M0 may not beat the 7-day median on PMData, and M1 − M0 may be inconclusive. Both outcomes will be reported.**

Reasons:

- the training sets are small (§8);
- there are 16 participants;
- whole-hour sleep and integer scales make rounding coarse;
- on SoccerMon the margin of V2 over the median came from far more data.

A null or negative C2 would be reported as a limit of the recipe at small scale, not explained away. No configuration
will be added after scores are seen.

## 10. Outputs and stage-2 plan (after the pin only)

- **Code:** `paper/pmdata/`:
  - `calendar.py` (§3.1; reads the external path);
  - `folds.py`, `scaler.py` (§3.3);
  - `fitbit.py`, `model_m1.py` (§4.2);
  - `baselines.py` (§4.3);
  - `run_pmdata.py`, a one-time runner with a run-once marker (V2 Q4 pattern).

  Tests go in `paper/pmdata/tests/` and are run against a temporary tree. **No test calls the real runner.**
- **Run order:**
  1. tests;
  2. check the §8 counts (a mismatch stops the run);
  3. R1 design A;
  4. design B;
  5. R0 design A;
  6. write `paper/results/pmdata/` (REPORT.md, results.json, checks.json; aggregates only);
  7. commit that folder alone with an explicit `git add`.
- **Pre-fit checks (all must pass before any fit; any failure stops the work and is reported):**
  - the new fold and scaler classes give results bit-identical to V2's `Fold.segments`, `FoldScaler.fit` and
    `load_fold` on the SoccerMon development calendar;
  - the generalised fusion at K = 2 is bit-identical to V2-INC's `Fusion`;
  - the three M0/M1 equivalence tests (a)-(c) of §4.2.
- **Labels and integrity:** every score file carries the protocol SHA-256. The code does not exist at the protocol pin,
  so its SHA-256s are recorded in `PINS.md` in a separate commit after the pre-fit checks pass and before the first
  fit. The runner refuses to start if the protocol or any code SHA-256 differs from `PINS.md`, or if
  `paper/results/pmdata/` already holds a finished run.

## 11. Owner answers (2026-12-07)

The draft's open items, as decided by the owner before the pin:

- **O1: sign-count threshold.** ≥ 12/16 (one-sided exact sign test p < 0.05). Exact ties are excluded and the threshold
  is recomputed for the reduced n. The p-value wording is kept. (The draft's 11/16 gives p = 0.105.)
- **O2: fold B.** Pooled only, descriptive, never labelled robust.
- **O3: R0 sensitivity.** On fold A only.
- **O4: metric SDs.** V2's definition: SDs from the fold's training-side calendar rows (`FoldScaler.wellness_scale`),
  so the metric matches the SoccerMon results. This replaces "SDs from training targets" in owner item 5.
- **O5: Fitbit list.** Approved as drafted (6 features + masks, 12 dimensions).
  - Excluded: distance and calories (collinear with steps), lightly-active and sedentary minutes (wear-dominated),
    sleep score (14.6% missing, a proprietary composite) and exercise logs (34% missing).
  - Excluded: the night ending on the morning of u (leakage rule).
- **Added:** Fitbit feature scalers and every other input scaler are fitted per fold on that fold's training rows only
  (§4.2, scaler rule).

## 12. Amendments

None.
