# PAPER-PREP stage 0: PMData feasibility audit

**Stage 0 only: no model is trained and nothing is scored.** Aggregates only: no raw PMData file, row or participant ID is
committed. Participants are labelled by rank (#1..#16, ordered by eligible targets), not by PMData ID. Architecture work is
closed; V2-INC is the reference model; V1, V2 and V3 code and results are untouched (branch `paper-dev`, from `v2-dev`).
SoccerMon rules are unchanged; only aggregate SoccerMon development statistics (≤ 2021-09-30) are quoted for comparison.

Produced by `paper/audit/pmdata_audit.py`. It reads the unpacked data from a folder outside the repository and prints JSON.

## 0. Provenance

| Item | Value |
|---|---|
| Dataset | PMData (Thambawita et al., MMSys 2020), licence CC BY-NC 4.0 |
| Source URL | https://datasets.simula.no/downloads/pmdata.zip (official release, datasets.simula.no/pmdata) |
| Download | 2026-12-07, by the project owner **in a browser**: the host's TLS certificate chain is incomplete for non-browser clients (the Sectigo "Public Server Authentication CA DV R36" intermediate is not sent), so command-line download with verification failed in the cloud session |
| Original zip | about 1.2 GB (size as reported by the owner); SHA-256 `53a49d94a2e9713fb8a0fc57d4d9dec3e1e4d2ae866969cd1f7537a5bc125357` (owner-computed; the original was not available in the session to re-check) |
| Reduced zip used here | `pmdata_fitbit_pmsys.zip`, **24,864,681 bytes** (23.7 MiB); SHA-256 **`1a97dda9c86c943a88d904c1767c75ca73b87eb0c27c3296fa36bfe07c464fe7`** (computed in the session); 237 files, 338 MB unpacked |
| Kept (by the owner) | `participant-overview.xlsx`; for each of the 16 participants the `pmsys/` folder (wellness.csv, srpe.csv, injury.csv) and the `fitbit/` folder |
| Excluded (by the owner) | everything else in the release, including the food images; and `fitbit/heart_rate.json` (intraday heart rate) for every participant. Resting heart rate is kept (`fitbit/resting_heart_rate.json`) |
| Handling | Treated as untrusted data. Extracted by a path-checked extractor into a new folder outside the repository: the zip uses Windows `\` separators; absolute paths, `..` and links were refused, and none were present. Nothing in the data was executed. `participant-overview.xlsx` was not read (no Excel reader in the pinned environment; not needed for these counts) |

## 1. Conventions used for the counts (mirroring SYNTH `v2/data`)

- **Calendar:** one row per participant per local date (Europe/Oslo). It runs from the participant's first PMSys record
  (wellness or sRPE) to the study end, **2020-03-31**, and is contiguous, so missing days are real calendar gaps.
- **Wellness date:** the local date of `effective_time_frame` (stored in UTC; 10 of 1,747 reports change date under the
  conversion). Where a date has several reports (22 participant-days, up to 3 reports), the **last** report is kept.
  This gives 1,724 report days.
- **Complete day:** all seven answers valid under SoccerMon's adapter ranges: readiness 1–10, the five 1–5 scales,
  sleep 0–24 h.
- **sRPE day:** the local date of `end_date_time`. A session is valid when it has both a duration and an RPE.
- **Eligible target u (our rule, `v2.data.windows.eligible_targets`):** u is complete; there are ≥ 7 calendar rows before u;
  and there is ≥ 1 wellness-observed day in u−7..u−1.
  - The **14-day history keeps the same target set**: positions before the first record are "not yet seen", as in V2.
    So the H = 7 and H = 14 counts are equal by construction.
  - **Strict H14** (sensitivity only): ≥ 14 calendar rows before u and ≥ 1 wellness day in u−14..u−1. It can also add a few
    targets whose only recent report lies in u−14..u−8.
- **Fitbit daily value present:**
  - resting HR > 0 (Fitbit writes 0 when it has no estimate);
  - steps, distance and calories: the daily sum of the minute series > 0;
  - active-minute files: the record exists; sedentary minutes must be < 1440, since 1440 means the watch was not worn;
  - heart-rate zone minutes > 0;
  - sleep: the longest log per `dateOfSleep` (the wake date); sleep score by the local date of its end timestamp;
  - exercise: at least one logged exercise starting that day.

## 2. Inventory (task 1)

- **Cohort:** 16 participants, 2019-11-01..2020-03-31 (5 months). Calendar spans are 136–152 days per participant, 2,299 participant-days in all.
- **Wellness:** 1,724 report days (75% of calendar days), of which 1,651 are complete under SoccerMon ranges and 1,720 if
  readiness 0 is accepted.
- **sRPE:** sessions on **730 days (32%)**, 719 with valid duration and RPE. Two participants have ≤ 3 sRPE days in all, and a third has
  11 sRPE days but none with a valid duration. As in SoccerMon, a day without sRPE cannot be separated into
  rest and unreported.
- **Fitbit coverage:**
  - main sleep on 1,832 days (80%);
  - resting HR on 1,612 (70%); two participants have no resting-HR file at all, and one of them also lacks
    `lightly_active_minutes.json`;
  - steps > 0 (watch worn) on 2,104 (92%).
- **Overlap with wellness report days:**
  - worn (steps > 0): **1,660 / 1,724 (96%)**;
  - Fitbit sleep: 1,485 (86%);
  - resting HR: 1,288 (75%);
  - complete day ∩ sleep ∩ resting HR ∩ steps: 1,201 (70% of complete days).

## 3. Target scales vs SoccerMon (task 2)

Both datasets come from the same PMSys app, so the item wording and coding direction are the same by design. The data
cannot verify the coding direction; check it against the PMData paper and the PMSys documentation before stage 1. The
values differ as follows. SoccerMon figures are development data ≤ 2021-09-30, about 15,050 reports per target.

| Target | SoccerMon | PMData | Difference |
|---|---|---|---|
| readiness | 1–10, integers; mean 6.83, SD 1.42 | **0–10**, integers; mean 5.17, SD 1.66 (1–10 only) | **71 reports of 0** (4.1%), concentrated in one participant (#12: 77 → 132 complete days if 0 is accepted). Our ranges treat 0 as missing. The PMData scale appears to start at 0; decide before stage 1 whether 0 is a valid answer |
| fatigue, sleep_quality, stress, soreness, mood | 1–5, integers | 0–5, integers | 2–3 zeros each, from **4 reports with 0 on a 1–5 scale** (invalid; treated as missing). Means are lower in PMData (e.g. fatigue 2.71 vs 3.02, stress 2.92 vs 3.19) |
| sleep_duration | hours; 1–12; **half-hour steps** (4,813 of 15,048 reports are non-integer, almost all .5); mean 8.15, SD 0.97 | hours (`sleep_duration_h`); 0–12; **whole hours only**; mean 6.72, SD 1.34 | Same unit, coarser answer grid. V2's rounding grid for sleep (1/12 h, from the training side) would let predictions land between PMData's possible answers: for PMData the grid from its training side is 1 h. 2 reports of 0 h are inside SoccerMon's 0–24 range |

- **Units and grid for evaluation:** with `v2.stage_ri.frame.answer_grids` applied to PMData training targets, the grids are
  integers for all seven targets, including sleep. This is the same function as in SoccerMon, with different data.
- **Population:** PMData participants are recreationally active adults, not elite female footballers. Training frequency is
  far lower (sRPE on 32% of days), and the levels and spreads of all targets differ. **Standardisation must use PMData
  training-side SDs**, as V2 always does per fold.
- **Extra columns:** `soreness_area` exists in PMData wellness and is not used. PMSys `injury.csv` is present for 15
  participants and is not used.

## 4. Usable forecast windows (task 3)

- **1,546 eligible targets** from 16 participants for both H = 7 and H = 14 (our rule).
- Strict H14: 1,456.
- With readiness 0 accepted: 1,609.
- Per participant: 60–140 targets (T2).
- For comparison, one SoccerMon quarter has about 1,700–2,800 evaluation targets from about 45 athletes.

## 5. Fold designs (task 4; proposal only, nothing run)

The 5 months are too short for SoccerMon's 42-day inner slice in the early folds. Counts for two inner-slice lengths are in
T6-14 and T6-21.

**Option A: rolling monthly folds (recommended for the temporal check).**
- Evaluation blocks: January, February and March 2020.
- 7-day purge (S−7..S−1); training side = targets ≤ S−8 (from 2019-11-01); inner slice = the last **21 days** of the
  training side; inner fit = targets ≤ 8 days before the inner slice.
- Expected targets:

  | Block | Training | Inner fit | Inner slice | Evaluation |
  |---|---:|---:|---:|---:|
  | Jan | 472 | 135 | 245 | 369 |
  | Feb | 839 | 505 | 261 | 359 |
  | Mar | 1,189 | 850 | 255 | 267 |

- **December cannot be a fold:** its training side ends 2019-11-23 with 95 targets, and its inner fit is empty with either
  inner-slice length. It serves only as training data.
- The 14-day inner slice leaves more for the inner fit (227 / 578 / 934) but gives a smaller selection set (158 / 180 / 168).
- January's inner fit (135 targets, 13 participants by late November) is thin. A robust rule over 3 folds needs ≥ 2/3 (or
  3/3) agreement; this is to be fixed in the stage-1 protocol.

**Option B: leave-participants-out (the cross-team analogue).**
- 4 groups × 4 participants, balanced by target count (T7): about 385 test and 1,160 training targets per fold. Each fold
  uses the whole period for both sides, so test participants are unseen and test dates are not.
- An inner slice within the training participants: either the last 21 days (temporal) or one held-out training participant
  group. This is to be fixed in the protocol.
- **Normaliser, SDs and answer grids from the training participants only.**
- Absolute scores are not comparable across folds, because each uses its own SDs. Compare arms within a fold, then pool
  with the combined bootstrap, as in XTEAM.

**Common to both:**
- V1 eligible targets; 7-day purge for temporal splits.
- Seeds 0/1/2.
- Primary rounded MAE and secondary RMSE, using the PMData integer grids.
- Paired whole-participant bootstrap: with only 15–16 participants per fold, the CIs will be wide.

## 6. Candidate Fitbit daily features (task 5)

Percentages are over the calendar days (T4) and over eligible target days. For inputs, the history days u−H..u−1 are what
matter.
- **Best covered:** steps, distance, active and sedentary minutes, and heart-rate-zone minutes (3–5% missing on target days).
- **Sleep** (minutes asleep, efficiency, time in bed, sleep score): 13–15% missing.
- **Resting HR:** 22% missing, and absent for 2 participants.
- **Exercise logs** are sparse (34% of target days have none), and an empty day is ambiguous (no exercise vs. not logged).
- **Wear detection:**
  - The active-minute files report 0, not missing, when the watch is off, so their "0% missing" is not real coverage.
  - Calories are logged even when the watch is off (basal estimate).
  - Use steps > 0 or sedentary < 1440 as the wear flag, and treat the other features as missing on non-wear days.
- **Leakage note:** Fitbit sleep is dated by wake date. The log dated u is the night before day u's morning report, which is
  the same night the target `sleep_duration` describes. Inputs must therefore stop at u−1, which the window rule already
  enforces, including for sleep. Never use day-u Fitbit values.
- **Not available in this archive:** intraday heart rate (`heart_rate.json` excluded), so no HRV or minute-level features.

## 7. Feasibility summary

- **Feasible for a small external validation of the wellness-only forecasting setup:** 1,546 targets, 16 participants,
  near-daily wellness reports (75% of days), and the same PMSys items.
- **Not comparable on training load:** sRPE is sparse (32% of days; 3 participants almost none), so V2's training modality
  carries little signal. The Fitbit activity and sleep features are the natural substitute, but they are a new input modality
  for V2-INC, which has no such encoder. Using them would be a new model, not an external validation of the locked one.
- **Decisions needed before stage 1:**
  1. readiness 0: missing or valid;
  2. fold design A, B or both;
  3. inner-slice length (14 or 21 days);
  4. whether Fitbit features enter at all (only as a separately labelled extension);
  5. the minimum per-fold participant count for reporting.

## 8. Tables

### T1. Inventory per participant (ranked by eligible targets; labels are ranks, not PMData IDs)

| Rank | Calendar days | Wellness report days | Complete (SoccerMon ranges) | Complete (readiness 0 valid) | sRPE days (valid) | Fitbit sleep days | Resting-HR days | Steps > 0 days | Active-min days (sedentary < 1440) | Wellness ∩ worn (steps > 0) | Wellness ∩ Fitbit sleep | Wellness ∩ resting HR | Complete ∩ sleep ∩ RHR ∩ steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #1 | 151 | 147 | 146 | 147 | 46 (46) | 150 | 150 | 151 | 151 | 147 | 146 | 146 | 145 |
| #2 | 152 | 143 | 142 | 142 | 82 (82) | 144 | 35 | 147 | 148 | 138 | 136 | 33 | 33 |
| #3 | 152 | 138 | 138 | 138 | 31 (31) | 150 | 152 | 152 | 152 | 138 | 137 | 138 | 137 |
| #4 | 147 | 132 | 132 | 132 | 103 (103) | 142 | 144 | 147 | 147 | 132 | 127 | 129 | 127 |
| #5 | 136 | 124 | 124 | 124 | 55 (55) | 118 | 126 | 132 | 132 | 120 | 107 | 115 | 103 |
| #6 | 137 | 107 | 105 | 106 | 28 (28) | 119 | 80 | 119 | 119 | 107 | 107 | 69 | 69 |
| #7 | 138 | 102 | 102 | 102 | 3 (3) | 124 | 134 | 136 | 136 | 101 | 94 | 101 | 94 |
| #8 | 150 | 99 | 99 | 99 | 84 (84) | 142 | 89 | 148 | 148 | 98 | 96 | 57 | 56 |
| #9 | 142 | 103 | 100 | 103 | 107 (107) | 133 | 139 | 139 | 139 | 100 | 94 | 100 | 91 |
| #10 | 137 | 95 | 91 | 95 | 26 (26) | 91 | 102 | 104 | 105 | 93 | 80 | 92 | 76 |
| #11 | 136 | 93 | 91 | 93 | 95 (95) | 135 | 136 | 136 | 136 | 93 | 93 | 93 | 91 |
| #12 | 152 | 134 | 77 | 132 | 8 (8) | 118 | 86 | 144 | 144 | 128 | 105 | 75 | 54 |
| #13 | 138 | 82 | 82 | 82 | 11 (0) | 133 | 138 | 138 | 138 | 82 | 81 | 82 | 81 |
| #14 | 137 | 83 | 80 | 83 | 39 (39) | 4 | 0 | 111 | 113 | 74 | 4 | 0 | 0 |
| #15 | 152 | 75 | 75 | 75 | 2 (2) | 78 | 101 | 120 | 119 | 62 | 44 | 58 | 44 |
| #16 | 142 | 67 | 67 | 67 | 10 (10) | 51 | 0 | 80 | 82 | 47 | 34 | 0 | 0 |
| **All 16** | 2299 | 1724 | 1651 | 1720 | 730 (719) | 1832 | 1612 | 2104 | 2109 | 1660 | 1485 | 1288 | 1201 |

### T2. Usable forecast targets per participant

| Rank | H = 7 and H = 14 (our rule) | strict H14 (sensitivity) | readiness 0 valid (sensitivity) | days with > 1 report | reports with UTC date ≠ local date |
| --- | ---: | ---: | ---: | ---: | ---: |
| #1 | 139 | 132 | 140 | 0 | 0 |
| #2 | 135 | 128 | 135 | 2 | 2 |
| #3 | 131 | 125 | 131 | 0 | 0 |
| #4 | 125 | 118 | 125 | 1 | 0 |
| #5 | 117 | 110 | 117 | 1 | 0 |
| #6 | 99 | 92 | 99 | 0 | 0 |
| #7 | 95 | 90 | 95 | 0 | 0 |
| #8 | 94 | 90 | 94 | 0 | 0 |
| #9 | 92 | 87 | 95 | 1 | 0 |
| #10 | 84 | 78 | 88 | 1 | 0 |
| #11 | 83 | 76 | 85 | 2 | 0 |
| #12 | 76 | 76 | 126 | 3 | 0 |
| #13 | 74 | 68 | 74 | 0 | 0 |
| #14 | 73 | 68 | 76 | 0 | 0 |
| #15 | 69 | 64 | 69 | 7 | 7 |
| #16 | 60 | 54 | 60 | 4 | 1 |
| **All 16** | 1546 | 1456 | 1609 | 22 | 10 |

### T3. Answer scales (all reports after one-per-day; n = 1724)

| Target | PMData min–max | integer only | zeros | outside SoccerMon range | value counts |
| --- | --- | --- | ---: | ---: | --- |
| readiness | 0–10 | yes | 71 | 71 | 0: 71, 1: 16, 2: 71, 3: 173, 4: 276, 5: 474, 6: 285, 7: 225, 8: 103, 9: 15, 10: 15 |
| fatigue | 0–5 | yes | 2 | 2 | 0: 2, 1: 66, 2: 499, 3: 1029, 4: 118, 5: 10 |
| sleep_duration | 0–12 | yes | 2 | 0 | 0: 2, 1: 1, 2: 2, 3: 12, 4: 51, 5: 228, 6: 421, 7: 549, 8: 335, 9: 88, 10: 28, 11: 5, 12: 2 |
| sleep_quality | 0–5 | yes | 2 | 2 | 0: 2, 1: 17, 2: 387, 3: 893, 4: 398, 5: 27 |
| stress | 0–5 | yes | 3 | 3 | 0: 3, 1: 36, 2: 385, 3: 1002, 4: 282, 5: 16 |
| soreness | 0–5 | yes | 2 | 2 | 0: 2, 1: 23, 2: 389, 3: 1184, 4: 111, 5: 15 |
| mood | 0–5 | yes | 3 | 3 | 0: 3, 1: 15, 2: 125, 3: 1101, 4: 453, 5: 27 |

### T4. Candidate Fitbit daily features: % missing

| Feature | % missing, calendar days | % missing, eligible target days | participants with any value |
| --- | ---: | ---: | ---: |
| resting_hr | 29.9 | 22.3 | 14 |
| steps | 8.5 | 3.3 | 16 |
| distance | 8.5 | 3.3 | 16 |
| calories | 2.2 | 2.9 | 16 |
| very_active_min | 0.0 | 0.0 | 16 |
| moderately_active_min | 0.0 | 0.0 | 16 |
| lightly_active_min | 6.0 | 4.7 | 15 |
| sedentary_min | 8.3 | 3.2 | 16 |
| hr_zone_minutes | 8.2 | 3.3 | 16 |
| sleep_minutes_asleep | 20.3 | 13.3 | 16 |
| sleep_efficiency | 20.4 | 13.4 | 16 |
| sleep_time_in_bed | 20.3 | 13.3 | 16 |
| sleep_score | 22.2 | 14.6 | 16 |
| exercise_logged | 41.3 | 34.2 | 16 |

### T5. Eligible targets by calendar month (H = 7 / 14 rule)

| 2019-11 | 2019-12 | 2020-01 | 2020-02 | 2020-03 |
| ---: | ---: | ---: | ---: | ---: |
| 186 | 365 | 369 | 359 | 267 |

### T6-14. Rolling monthly folds, 7-day purge, inner slice = last 14 days of the training side (inner fit ends 8 days before it)

| Eval block | Purge | Training targets (participants) | Inner slice | Inner-slice targets | Inner-fit targets | Eval targets (participants) | Eval targets, strict H14 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 2019-12-01..2019-12-31 | 2019-11-24..2019-11-30 | 95 (13) | 2019-11-10..2019-11-23 | 89 | 0 | 365 (16) | 366 |
| 2020-01-01..2020-01-31 | 2019-12-25..2019-12-31 | 472 (16) | 2019-12-11..2019-12-24 | 158 | 227 | 369 (16) | 370 |
| 2020-02-01..2020-02-29 | 2020-01-25..2020-01-31 | 839 (16) | 2020-01-11..2020-01-24 | 180 | 578 | 359 (16) | 359 |
| 2020-03-01..2020-03-31 | 2020-02-23..2020-02-29 | 1189 (16) | 2020-02-09..2020-02-22 | 168 | 934 | 267 (15) | 268 |

### T6-21. Rolling monthly folds, 7-day purge, inner slice = last 21 days of the training side (inner fit ends 8 days before it)

| Eval block | Purge | Training targets (participants) | Inner slice | Inner-slice targets | Inner-fit targets | Eval targets (participants) | Eval targets, strict H14 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 2019-12-01..2019-12-31 | 2019-11-24..2019-11-30 | 95 (13) | 2019-11-03..2019-11-23 | 95 | 0 | 365 (16) | 366 |
| 2020-01-01..2020-01-31 | 2019-12-25..2019-12-31 | 472 (16) | 2019-12-04..2019-12-24 | 245 | 135 | 369 (16) | 370 |
| 2020-02-01..2020-02-29 | 2020-01-25..2020-01-31 | 839 (16) | 2020-01-04..2020-01-24 | 261 | 505 | 359 (16) | 359 |
| 2020-03-01..2020-03-31 | 2020-02-23..2020-02-29 | 1189 (16) | 2020-02-02..2020-02-22 | 255 | 850 | 267 (15) | 268 |

### T7. Leave-participants-out, 4 groups × 4 participants (balanced by eligible targets)

| Group | Participants | Test targets | Training targets |
| --- | ---: | ---: | ---: |
| 1 | 4 | 385 | 1161 |
| 2 | 4 | 383 | 1163 |
| 3 | 4 | 386 | 1160 |
| 4 | 4 | 392 | 1154 |
