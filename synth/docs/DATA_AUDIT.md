# SoccerMon local data audit

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

Audit date: 30 September 2026. Scope: the actual files under `F:/synth/data`, independently recomputed. No model was fitted. Earlier analysis outputs were used only to identify hypotheses; their counts were not inputs to this audit.

## Scope and reproducibility

This is **not the complete published SoccerMon sensor collection**. The local copy has both teams' subjective 2020–2021 data, but only Team B objective data for June–December 2020. There are no local Team A objective files or 2021 objective files. “Missing locally” does not mean “not collected.” Do not claim a 2021 sensor generalization result from this copy.

Fresh evidence is in analysis/current_audit (`../analysis/current_audit/`). inventory.csv (`../analysis/current_audit/inventory.csv`) records every original non-Git file, size and small text/source hashes. sensor_metadata.csv (`../analysis/current_audit/sensor_metadata.csv`) inventories every canonical sensor file. Each file's complete ID column was checked for exactly one non-null ID, matching its filename; row counts come from Parquet metadata. This PyArrow version exposes no string min/max statistics, so IDs were read rather than inferred from missing statistics.

All 1,010,791,580 canonical sensor rows were scanned in batches of 131,072 across all 15 numeric signal/quality columns. All timestamp columns were separately scanned for cadence, nulls, resets and gaps. Change rates and GPS/speed agreement were measured in 79 explicitly listed files containing 46,945,479 rows; these sampled quantities are not population estimates. At most a single sensor file is materialized for timing; no billion-row pandas table is built.

Recompute with the bundled Python executable at `C:/Users/GCET/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe`:

```text
analysis/recompute_audit.py metadata
analysis/recompute_audit.py subjective
analysis/recompute_audit.py sensors
analysis/audit_supplement.py implementation
analysis/audit_supplement.py timing
analysis/audit_supplement.py clocks
analysis/assemble_evidence.py
analysis/write_audit_reports.py
```

These scripts only write audit outputs. The sensor scan supports checkpoints; remove its audit checkpoint before intentionally rescanning changed raw files. Timestamp dictionary encoding parses distinct strings once per file. The raw data and existing model source were left unchanged.

## Verified coverage

The subjective files are 18 CSVs and one session JSON under `data/subjective/subjective/`: seven wellness matrices, eight training-load matrices, and three event tables. All 15 wide matrices share exactly 50 ID columns and 731 unique daily date rows, 2020-01-01 through 2021-12-31. Roster: 27 Team A, 23 Team B. Empty cells remain missing; a matrix row is not evidence that a player submitted a report that day.

| year | training_athletes | wellness_athletes | training_days | session_rows | any_wellness | complete_targets | objective_athletes | sensor_files | sensor_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2020 | 38 | 38 | 6226 | 7086 | 7085 | 7060 | 20 | 1837 | 1010791580 |
| 2021 | 50 | 50 | 7971 | 9179 | 9923 | 9871 | 0 | 0 | 0 |
| combined | 50 | 50 | 14197 | 16265 | 17008 | 16931 | 20 | 1837 | 1010791580 |

Subjective observations start on 2020-01-09 and extend to 2021-12-31. Exact source-specific first/last dates, longest report streak and largest gaps for each athlete are in athlete_coverage.csv (`../analysis/current_audit/athlete_coverage.csv`). Full-grid denominators are 36,550 athlete-days; first-to-last recorded spans have 25,529 days. Neither number measures active enrollment: enrollment dates were not supplied. Twelve roster athletes have no training or wellness records in 2020 but have records in 2021.

Combined day partitions: 12,471 training + wellness; 1,726 training only; 4,537 wellness only; 17,816 neither on the full grid. Of 17,008 observed questionnaire days, 16,931 are complete and 77 partial: 99.55% complete conditional on any wellness report. Availability is mostly joint, but the 77 partial rows must keep per-variable masks.

Sessions have fields `date`, `duration`, `rpe`, `srpe`; no session time, session type, or unique event ID is present in this JSON. There are 16,265 records, 14,197 athlete-days, 1,968 multi-record days, and at most six records per day. No session field is missing. Duration ranges 0–190 minutes, RPE 0–10; two records have zero duration and four have zero RPE. Retain and flag those explicit zeros; do not equate an absent record with zero exposure.

Event tables are sparse and should not enter V0 as daily negatives:

| source | rows | athletes | duplicate_rows | date_min | date_max |
| --- | --- | --- | --- | --- | --- |
| game-performance | 248 | 36 | 1 | 2020-06-20 | 2021-11-17 |
| injury | 162 | 15 | 6 | 2020-01-14 | 2021-11-03 |
| illness | 15 | 4 | 0 | 2020-08-11 | 2021-12-09 |

Injury/illness are reports of perceived problems, not a complete medically diagnosed surveillance label. Absence of an event report cannot establish absence of injury or illness. Game performance has three subjective rating fields, and only 36 contributing athletes overall. Exclude these targets from V0.

## Exact identifier and day alignment

identifier_sets.csv (`../analysis/current_audit/identifier_sets.csv`) gives the complete 58-ID union with membership in training, wellness and objective sources. All 50 subjective IDs occur in both training and wellness over the two years. There are 20 objective IDs, 12 exact matches, eight sensor-only IDs and 38 subjective-only IDs. No fuzzy UUID matching, team-based reassignment or inferred identity mapping was performed.

The 12 matching IDs account for 1,072 sensor athlete-days. All objective files are unique athlete-date keys; the remaining 765 sensor days belong to the eight unmatched athletes.

| year | tr_w_days | s_tr_days | s_w_days | s_tr_w_days |
| --- | --- | --- | --- | --- |
| 2020 | 5471 | 920 | 899 | 840 |
| 2021 | 7000 | 0 | 0 | 0 |
| combined | 12471 | 920 | 899 | 840 |

Here training means at least one JSON session record, wellness means at least one numeric wellness item, and sensor means a canonical file exists. Sensor existence is not a quality guarantee. The exact 12 IDs are listed in the `overlap_ids` column of overlap.csv (`../analysis/current_audit/overlap.csv`), not inferred from previous notes.

## Wellness values, scales and missingness

| variable | n | missing | zero | min | max | mean |
| --- | --- | --- | --- | --- | --- | --- |
| readiness | 16997 | 19553 | 0 | 1.0 | 10.0 | 6.799 |
| fatigue | 16992 | 19558 | 0 | 1.0 | 5.0 | 3.029 |
| sleep_duration | 16981 | 19569 | 0 | 1.0 | 12.0 | 8.143 |
| sleep_quality | 16994 | 19556 | 0 | 1.0 | 5.0 | 3.263 |
| stress | 16997 | 19553 | 0 | 1.0 | 5.0 | 3.202 |
| soreness | 16999 | 19551 | 0 | 1.0 | 5.0 | 2.799 |
| mood | 16999 | 19551 | 0 | 1.0 | 5.0 | 3.372 |

Readiness is an observed integer 1–10. The five other questionnaire ratings are integers 1–5. Sleep duration is in hours and contains fractional values, including minute conversions such as 7.833333 hours; do not parse it as a categorical 1–5 scale. No local numeric wellness zero occurs. Preserve a true zero separately from missingness if supported by a future source's questionnaire specification. Readiness zero is outside the documented 1–10 instrument. Local sleep values of 1 and 12 hours are extreme but are not proven export errors; retain them with sensitivity checks, rather than clipping to an invented “normal” range.

The instrument description confirms these scales in the [SoccerMon paper](https://www.nature.com/articles/s41597-024-03386-x). Local counts here are measured independently and differ slightly from the paper's report counts; published counts must not overwrite the local export.

wellness_dynamics.csv (`../analysis/current_audit/wellness_dynamics.csv`) uses **exact adjacent calendar days**, not adjacent reports across gaps. Among adjacent observed pairs, readiness is unchanged 47.82%, stress 80.03%, mood 79.65%; sleep duration is unchanged 33.81%. Descriptive between-athlete variance fractions range 16.41%–41.29%. Demeaned lag-one correlation is only 0.043 for sleep duration, versus 0.446 for readiness. This is descriptive full-data analysis, not training statistics or evidence of model performance. Identity, reporting habits and persistence are substantial competitors to learned dynamics.

## Raw versus derived training information

Minimal source: retain session count, summed reported duration and duration-weighted RPE. These summarize logged exposure and perceived internal response, not independently verified work performed. Keep supplied load tables for validation/provenance, outside the model input.

| check | cells | match_1e6 | match_001 | max_error |
| --- | --- | --- | --- | --- |
| srpe = rpe * duration | 16265 | 16265 | 16265 | 0.0 |
| daily_load = summed session srpe | 36550 | 36440 | 36440 | 1800.0 |
| weekly_load | 36550 | 36174 | 36174 | 2560.0 |
| atl | 36550 | 18764 | 36000 | 365.714286 |
| ctl28 | 36550 | 16340 | 35776 | 313.571429 |
| ctl42 | 36550 | 13301 | 35734 | 283.809524 |
| acwr | 36550 | 36550 | 36550 | 0.0 |
| strain | 36550 | 36550 | 36550 | 0.0 |
| monotony trailing7 mean / std ddof=0 | 36550 | 15424 | 35766 | 7.342926 |
| monotony trailing7 mean / std ddof=1 | 36550 | 15680 | 15687 | 6.594518 |

Every session has `srpe = duration × rpe` exactly. On positive-duration days, summed sRPE is exactly summed duration times duration-weighted RPE. Feeding all three adds a deterministic transform, not independent evidence. Session count retains information about how the daily total is divided among records.

Supplied daily load disagrees with summed JSON sRPE in **110 cells**, maximum difference 1,800; see load_discrepancies.csv (`../analysis/current_audit/load_discrepancies.csv`). Thus the supplied `daily_load` cannot silently substitute for the session-derived quantity. Supplied weekly load disagrees with a trailing seven-day daily-load sum in 376 cells. ATL/CTL are mostly close to trailing means within 0.01 but have sizable exceptional discrepancies. Supplied ACWR equals supplied ATL/CTL28 (zero denominator mapped to zero) to floating-point tolerance in every cell; supplied strain equals weekly load × monotony in every cell.

Monotony is closest to a trailing population-standard-deviation formula, but not exactly reproduced: 35,766/36,550 cells within 0.01, versus 15,687 with sample standard deviation. Formula conventions, rounding and export inconsistencies are unresolved. Do not call this formula fully verified. Do not feed ATL, CTL, ACWR, monotony, strain and several load totals as independent modalities. If later included as ablations, compute them causally from the chosen raw source and version the definition.

There are 76 excess exactly identical session tuples, involving 151 records. With no event times/IDs, repeated same-day duration/RPE can be either distinct sessions or duplicated reports. Primary V0 must preserve source multiplicity; label this uncertainty and compare an explicitly deduplicated sensitivity export. Never silently deduplicate. Event tables additionally have six repeated injury rows and one repeated performance row. Wellness matrix date/ID keys are unique.

## Calendar window feasibility

Target date is `u = t+1`. History is exactly `[u-H, …, u-1]`. Require H positions since the athlete's first recorded session or wellness report; this is a conservative computational start, not a known enrollment date. No pre-start padding is counted here. Year assignment uses target date; a 2021 history may include late 2020. Every target has all seven wellness items. Sparse windows keep empty days; strict windows require the indicated report on every history day.

Combined complete-target candidates:

| history_days | targets | athletes | mean_samples | median_samples | strict_consecutive_training | strict_consecutive_wellness | strict_consecutive_both | strict_consecutive_three |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16891 | 50 | 337.82 | 351.0 | 11943 | 14530 | 10904 | 754 |
| 3 | 16818 | 50 | 336.36 | 349.0 | 6347 | 11624 | 5184 | 201 |
| 7 | 16670 | 50 | 333.4 | 345.0 | 2211 | 8654 | 1579 | 1 |
| 14 | 16422 | 50 | 328.44 | 339.0 | 789 | 6018 | 485 | 0 |
| 21 | 16186 | 50 | 323.72 | 335.5 | 365 | 4539 | 181 | 0 |
| 28 | 15949 | 50 | 318.98 | 333.5 | 182 | 3580 | 68 | 0 |

Recommended inclusive cohort requires at least one past wellness report, allowing training to be absent:

| history_days | targets | mean_samples | median_samples | mean_training_day_fraction | mean_wellness_day_fraction | history_all_3_somewhere | history_same_day_three |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 14585 | 291.7 | 284.0 | 0.75 | 1.0 | 755 | 755 |
| 3 | 16379 | 327.58 | 334.5 | 0.713 | 0.882 | 1328 | 1282 |
| 7 | 16513 | 330.26 | 341.0 | 0.701 | 0.859 | 1508 | 1491 |
| 14 | 16334 | 326.68 | 336.0 | 0.691 | 0.843 | 1570 | 1561 |
| 21 | 16131 | 322.62 | 332.5 | 0.684 | 0.833 | 1570 | 1565 |
| 28 | 15910 | 318.2 | 332.0 | 0.679 | 0.825 | 1571 | 1564 |

`history_all_3_somewhere` requires some report of each modality in the window, possibly on different days. `history_same_day_three` requires at least one jointly observed three-modality day. Neither means all H days have all modalities. Strict three-modality counts are in the first table. All year/cohort combinations, including 2020 and 2021 separately, are in windows.csv (`../analysis/current_audit/windows.csv`); per-athlete counts are in athlete_window_counts.csv (`../analysis/current_audit/athlete_window_counts.csv`).

Choose **seven calendar days** initially. Moving from three to seven days increases training+wellness eligible windows from 15,554 to 16,200. Fourteen days gives only eight additional such windows (16,208), while reducing complete-window coverage and increasing temporal capacity. Seven days is supported as a pragmatic starting point, not proven statistically optimal. Strict seven-day training+wellness windows number only 1,579; making daily completeness mandatory would select a narrow compliance cohort. Compare 1/3/7/14/21/28 on validation with a common target set as well as each natural cohort.

## Objective signals and quality

Canonical sensor data: 1,837 Parquet files, 20 Team B IDs, 138 dates, 2020-06-01–2020-12-13, 28,404,940,775 bytes. All files have 17 columns: `player_name`, `time`, `lat`, `lon`, `speed`, `heart_rate`, `hacc`, `hdop`, `signal_quality`, `num_satellites`, `inst_acc_impulse`, three acceleration and three gyro axes. Two files use integer speed/impulse types; cast by a schema adapter, not by assuming every schema is identical. No explicit session ID, device ID or absolute datetime appears.

All-file findings (sensor_quality.csv (`../analysis/current_audit/sensor_quality.csv`), all_file_timing.csv (`../analysis/current_audit/all_file_timing.csv`)):

- HR zero: 924,648,840 rows, **91.4777%**. There are 1,647 all-zero-HR files, 110 files with only the positive HR value 82, and 80 files with more than one positive HR value. Varying positive values do not by themselves prove valid HR. Only 42 same-day sensor/training/wellness days have a varying-positive-HR file. Zero HR coincides with speed >0.5 in 478,375,954 rows, so zero cannot be physiological rest HR.
- Speed zero: 405,568,748 rows, **40.1239%**, including 382,325,363 rows with nonzero coordinates. Speed zero can mean stationary movement or sensor/export failure; no blanket zero-to-missing rule is supported. Two files are all-zero speed. Observed speed range: 0–9.052785; no negative values.
- At least one zero coordinate: 23,243,385 rows, **2.2995%**. Treat `(lat==0) OR (lon==0)` as unusable location for this dataset's geographic setting. No out-of-range coordinates occur. Range validity alone does not establish GPS accuracy. In the sampled signal comparison there are 4,275 coordinate steps implying >15 m/s; time quantization and position jumps both require care.
- Quality fields span hacc 0–7, hdop 1–31, signal quality 0–370 and satellites 0–26. Their encoding/unit thresholds are not calibrated by local metadata. Do not divide by a guessed scale or set an arbitrary GNSS cutoff without checking the export specification.
- Numeric signal columns have no Arrow null/NaN/infinite values. This does **not** mean physiological completeness: zeros and frozen values encode missingness. Acceleration axis ranges reach approximately ±18; gyro axes reach ±7.999. Heuristic thresholds `max(abs(accel))>=17` and `max(abs(gyro))>=7.99` flag 149 and 255 rows respectively; these are candidate clipping checks, not verified manufacturer saturation limits.
- Timing across all files: median 99.9863 rows/s, range 99.5997–99.9982. Median positive time increment 0.1 s; **90.0000%** of adjacent rows have equal timestamps. No null time or negative reset occurs. Two gaps >5 s occur in one file, maximum 6.5 s. File spans range 149.9–11,476 s, median 5,549.3 s. Distinct timestamps are not distinct physical samples.
- Sampled acceleration/gyro x-axis change rates have medians 96.44/97.21 Hz, whereas speed changes at 6.17 Hz. This supports genuine higher-rate motion structure with coarser timestamp labels, not 100 independent GPS fixes/s. Median sampled GPS-step/speed ratio is 1.0165 on a restricted sensible-motion subset, consistent with speed in m/s but not proof for every row. Published device hardware rates are not the exported row cadence.
- 121,919 adjacent rows repeat all 15 numeric fields. These checks exclude timestamp and ID: they are **not confirmed duplicate full rows**, and were not deleted. All canonical Parquet sizes differ, ruling out byte-identical duplicate canonical files; this does not rule out semantically duplicated excerpts with different serialization.

There are 1,837 same-stem CSV conversions, plus the 18 primary subjective CSVs. The converter code demonstrates the relationship; 1,024-row prefixes of all 79 sampled conversions match Parquet values within 1e-12 numeric tolerance. Complete CSV-to-Parquet equivalence was not scanned. Count canonical Parquet only. No temporary conversion files were found in the current inventory, despite older notes mentioning them. Folder/date filenames provide an athlete-date recording boundary, not proof of a single uninterrupted training bout or alignment to a JSON session.

## Consequence for sensor integration

Objective data should **not** enter primary V0. The temporal test period has no objective coverage, the paired subset is only 12 athletes, and useful HR pairing is much narrower. First build quality-aware session/file/day summaries and a small MLP. After validating units, time reconstruction and movement segmentation, compare 10–30 s acceleration/gyro windows with a compact CNN/TCN. Preserve row order inside repeated timestamp bins; do not assume timestamps provide 0.01 s precision. Convolution is justified by measured high-rate motion structure, not by numeric datatype. GPS/speed summaries and temporal motion encoding should be separate baselines.

## Remaining limits

Rest versus non-reporting, enrollment, report submission time, true session multiplicity, some load formulas, GNSS quality encodings and sensor semantic duplicates remain unverified. These are explicitly unresolved facts, not gaps filled by assumptions. Dataset coverage alone cannot establish the best history length, forecast skill, causal training effects or transfer to another sport.
