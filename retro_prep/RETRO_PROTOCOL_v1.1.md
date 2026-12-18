# SYNTH retrospective protocol v1.1: evidence on a previously exposed test period

Status: **locked v1.1 (amendment 1 to v1).** v1 (`RETRO_PROTOCOL_v1.md`, `RETRO_FREEZE_v1.json`, tag `retro-protocol-v1`) is preserved unchanged. The SHA-256 of this file, the block inclusion table, all `retro/` code and tests, and the preflight manifest are recorded in `retro_prep/RETRO_FREEZE_v1.1.json`. The file cannot contain its own hash. Section 13 logs every change from v1. Any later change creates a new protocol version and a new freeze file.

**This study is RETROSPECTIVE EVIDENCE ON A PREVIOUSLY EXPOSED TEST PERIOD. It is never independent confirmation.** No result produced under this protocol may be described as confirmed, as coming from untouched data, or as independent. Those three words are reserved: the report generator (`retro/report.py`) refuses to emit them in any result statement.

---

## 1. Status and exposure statement

**Data.** SoccerMon 2020–2021, public release, the only data available. Fresh data acquisition is permanently out of scope.

**Split used throughout development** (frozen `CalendarConfig`, `synth/synth_v0/calendar_pipeline.py:32-41`; purge = H = 7 days):

| Segment | Target dates | Windows / athletes |
|---|---|---|
| train | through 2021-06-30 | |
| purge | 2021-07-01..07-07 | |
| validation | 2021-07-08..09-30 | 2,607 / 47 |
| purge | 2021-10-01..10-07 | |
| **V0 test** | **2021-10-08..12-31** | **1,671 / 45** |

**The V0 test period is previously exposed.** It was evaluated once, at the end of V0 (`analysis/final_test_h7/`, run lock `analysis/LOCKED_FINAL_TEST_H7.json`). Its known results (equal-athlete standardized MAE, seed means, training + wellness unless stated):

| V0 model | V0 test metric |
|---|---:|
| supervised concat | 0.585765 |
| supervised attention | 0.589111 |
| supervised GRU | 0.591781 |
| 7-day rolling mean | 0.598357 |
| supervised MLP | 0.605899 |
| V0 16D JEPA + Ridge | 0.615212 |
| persistence | 0.617890 |
| supervised attention, wellness-only | 0.595419 |

These results influenced the broad V1 decision to investigate readout and capacity. No V1 checkpoint, hyperparameter, probe, alpha, stopping point or seed was selected on test data. All V1 selection used the development validation period only.

**Exposure of the 16D comparator (established in preflight, section 11).** The frozen Stage-2 16D reference encoders and their Ridge readouts are **byte-identical** to the V0 `jepa_both` checkpoints and selected probes that were scored on the V0 test:

| Encoder seed | Stage-2 slot | V0 checkpoint | SHA-256 (encoder / Ridge probe) |
|---|---|---|---|
| 0 | enc16_s0 / ridge16_s0 | `analysis/jepa_attention_h7/both/seed_0` | `1e6f4486…1f16` / `664f5aa7…5392` |
| 1 | enc16_s1 / ridge16_s1 | `analysis/jepa_attention_h7/both/seed_1` | `3be9d6a7…12d9` / `a4ba838b…304c` |
| 2 | enc16_s2 / ridge16_s2 | `analysis/jepa_attention_h7/both/seed_2` | `db7638a5…a130` / `666848aa…0a54` |

So "No Stage-1/2/3A model has ever been scored on the test period" holds for every **64D** fit and every **MLP readout** (16D and 64D). It does **not** hold for the **16D + Ridge** arm. That arm *is* the V0 16D JEPA + Ridge model, and its test metric (0.615212) is already known. Consequences, fixed now:
- For contrast A, the only quantity not previously observed is the 64D + Ridge test metric. Δ_A is still computed and bootstrapped in the usual paired way.
- The 16D MLP readouts were trained in Stage 2 on frozen, previously exposed 16D encoders. Their test metrics have never been observed.
- In Phase 2, the Stage-2 16D + Ridge per-fit metrics must equal the 2a re-scored V0 `jepa_both` metrics within 1e-6 (consistency check, section 9).

## 2. Primary contrast A

Frozen Stage-2 **64D + Ridge** vs frozen matched Stage-2 **16D + Ridge**. Training + wellness condition. Three encoder seeds each (`analysis/v1/stage2_capacity/run_002/d{16,64}/both/encoder_seed_{0,1,2}`).

**Δ_A = MAE(64D) − MAE(16D). A negative Δ favours 64D.** MAE(·) is the seed mean of per-fit metrics (section 4.3). Only A is primary.

## 3. Secondary contrasts (descriptive; no gatekeeping)

| Id | Contrast (Δ = first − second) | Fits |
|---|---|---|
| C | 64D + MLP vs 16D + MLP | 18 frozen MLP readouts (3 encoder × 3 probe seeds per width) |
| B | 64D + Ridge vs frozen 7-day rolling mean | |
| D | 64D + Ridge vs frozen persistence | |
| E | 64D + Ridge and 64D + MLP vs V0 supervised concat, attention and GRU (`*_both`) | 9 frozen V0 checkpoints, inference only, no retraining |

**E is feasible.** All 9 checkpoints were found and hash-verified in preflight against the V0 run's checkpoint manifest and run lock (section 11). E therefore has six descriptive contrasts: E_ridge_concat, E_ridge_attention, E_ridge_gru, E_mlp_concat, E_mlp_attention, E_mlp_gru.

## 4. Data, windows, metric

### 4.1 Windows
- **Targets:** the original V0 test target dates 2021-10-08..2021-12-31, built exactly as at V0. That means the frozen calendar (`analysis/pipeline_h7/athlete_days.csv`, verified by `run_calendar_baselines.load_verified_pipeline`) and the frozen window/metadata builder (`synth_v0.calendar_pipeline.build_window_manifest`, `CalendarConfig()`).
- Selection is `split == "test" & cohort_inclusive`, checked by the frozen `synth_v0.locked_test.check_test_manifest` and gathered by the frozen `synth_v0.locked_test.gather_locked_windows`.
- Semantics are event date. The original eligibility rule applies: the target is complete in all 7 variables; there are ≥ 7 preceding calendar rows with no padding; and at least one usable wellness value falls in D−7..D−1.
- **Normalizer and target SDs** are the frozen training-period ones (`analysis/baselines_h7/normalization.json` = `analysis/jepa_attention_h7/normalization.json`, byte-identical, sha256 `1ed17900…7ec33`). **Nothing is refit:** no normalizer, SD, probe, alpha or baseline state.

### 4.2 Athlete sets
- **PRIMARY:** the original V0 test semantics, i.e. all athletes with ≥ 1 eligible window. That is 1,671 windows over 45 athletes, matching the V0 table.
- **SENSITIVITY:** athletes with ≥ 14 eligible windows. From preflight presence counts, that is 33 athletes and 1,581 windows; 12 athletes and 90 windows are excluded.

Test-period exclusions by reason (presence counts from preflight; candidate = a calendar row of an athlete dated 2021-10-08..12-31; 4,250 candidates over 50 athletes):

| Reason | Candidate targets |
|---|---:|
| X2: target report incomplete or absent | 2,555 |
| X1: no frozen window (< 7 calendar rows before D) | 0 |
| X3: history wellness rule fails | 24 |
| **eligible** | **1,671** |

### 4.3 Metric and seeds
- **Metric:** equal-athlete standardized MAE. For each of the 7 wellness targets, |error| ÷ frozen training-period SD; average within athlete; average athletes equally; average the 7 targets. This is the frozen implementation, called through `confirmation.metric.score` (= `synth_v1.stage1_metrics.score_matched_forecasts`).
- **Seeds:** each frozen fit is scored separately, then the metrics are averaged (`confirmation.seeds`). For Ridge, the mean over 3 encoder seeds. For MLP, the mean over probe seeds within each encoder seed, then over encoder seeds. For V0 controls, the mean over 3 seeds. **Predictions are never averaged.** No seed is ever selected or dropped.

## 5. Uncertainty

Athletes in the analysis population are sorted by ID. Modules: `confirmation.bootstrap`, used by import.
- **Paired whole-athlete percentile bootstrap**, R = 10,000 draws, `numpy.random.default_rng(1729)`. The same resamples are used for every fit. Seed aggregation and the contrast are formed within each draw. The 95% interval is `numpy.quantile(Δ_draws, [0.025, 0.975])`.
- **Crossed athlete × Monday–Sunday target-week bootstrap**, R = 10,000, seed 1729. Athlete draws are identical to the primary draws, then come independent week draws. This is a dependence sensitivity. The fraction of draws with athlete dropout is reported; draws with no athlete remaining are excluded from the quantiles.

## 6. Mechanical labels (every contrast)

From the athlete-bootstrap 95% CI [L, U] and the point estimate Δ̂. "Includes 0" means L ≤ 0 ≤ U, with exact zeros included.

| Label | Rule |
|---|---|
| **Retrospective advantage for 64D** | U < 0 |
| **Favours 64D, uncertain** | Δ̂ < 0 and L ≤ 0 ≤ U |
| **Favours comparator, uncertain** | Δ̂ ≥ 0 and L ≤ 0 ≤ U (Δ̂ = 0 exactly falls here) |
| **Retrospective advantage for comparator** | L > 0 |

The table is exhaustive and exclusive. When the CI excludes 0, the CI alone sets the label, even if Δ̂ lies outside the CI.

**Qualifier** (only when the athlete CI excludes 0): append "; not robust to calendar dependence" when the crossed CI [L_x, U_x] includes 0 (L_x ≤ 0 ≤ U_x). *Clarification, fixed now:* the logically possible case of a crossed CI lying entirely on the opposite side of 0 also gets the qualifier. The crossed CI never changes the label itself.

**Precision note** (descriptive only): the athlete half-width (U − L)/2 is reported beside h = 0.009. It never changes a label.

In contrast E the "64D" in a label refers to the 64D model named first (Ridge or MLP).

## 7. Always reported, whatever the direction

For each population (primary and sensitivity) and each contrast:
- Δ̂ and % change relative to the comparator (100 · Δ̂ / MAE(comparator));
- both CIs and both half-widths;
- athletes and windows: eligible, and excluded by reason;
- per-variable MAEs (seed-aggregated, ÷ SD);
- the per-athlete distribution of Δ (min, quartiles, max, count < 0). Athlete-level values go only to the run folder, never into the committed record;
- the per-seed (per-fit) metrics;
- the **retention ratio** = Δ̂_test / Δ_dev, for A with Δ_dev = 0.572210 − 0.589958 = −0.017748, and for C with Δ_dev = 0.561479 − 0.581728 = −0.020249 (Stage-2 development validation, training + wellness, seed means). It is reported as a plain number, with no favourable framing. A value of 1 means the development difference recurred in full; 0 means no difference; a negative value means the direction reversed.

## 8. Negative-result rule

Whatever the outcome: no weight, alpha, checkpoint, seed, architecture, window or data-selection change, and no re-scoring of the test period. Immediately before 2b, the Phase-2 entry point writes an exclusive, irreversible marker `STAGE_2B_STARTED.json` inside its run folder. It refuses to start whenever any folder under `retro_prep/runs/` already holds that marker, so the Stage-2 models are scored on the test period at most once. A run that stopped in 2a never wrote the marker; it re-scores only the already-known V0 models. For contrast A, and separately for C (the two contrasts with a development advantage), the report prints a reproduction statement determined by the label alone (amended in v1.1):

| Label | Printed statement |
|---|---|
| Retrospective advantage for 64D | (none) |
| Favours 64D, uncertain | **"The development advantage did not clearly reproduce on the previously exposed test period: the point estimate favours 64D but the interval includes zero."** |
| Favours comparator, uncertain | **"the development advantage did not reproduce on the previously exposed test period"** |
| Retrospective advantage for comparator | **"the development advantage did not reproduce on the previously exposed test period"** |

## 9. Phase 2 procedure (fixed now; runs only after a message beginning "PHASE 2 AUTHORIZED")

Entry point (gated on `RETRO_FREEZE_v1.1.json` and this file): `retro/run_historical_test.py --run-historical-test --first-target 2021-10-08 --last-target 2021-12-31`, locked environment `.venv-mlp` (Python 3.12.14, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1), one thread, deterministic algorithms, no bytecode.

- **2a. Pipeline check.**
  - Rebuild the test windows. They must be exactly 1,671 windows over 45 athletes, with keys equal to `analysis/final_test_h7/test_window_manifest.csv`.
  - Re-score the KNOWN V0 models by inference: V0 16D JEPA + Ridge (`jepa_both`), the V0 supervised controls (`concat_both`, `attention_both`, `gru_both`, `mlp_both`, `attention_wellness_only`, 3 seeds each), the 7-day mean and persistence. Loading uses the frozen `synth_v0.locked_test.load_selected` / `predict_selected` / `load_baselines` / `baseline_predictions`, with historical parameter flags preserved and seeds reset before reload, as at V0.
  - **Every metric must reproduce within 1e-6 absolute:** each per-fit value vs the saved `analysis/final_test_h7/test_metrics.csv` (inclusive, ALL, `equal_athlete_MAE_std`; sha256 `de3fd0e7…7687`), and each seed mean vs the table in section 1.
  - 2a also re-scores the Stage-2 16D + Ridge fits loaded from their own Stage-2 paths (`analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_{0,1,2}`) with the frozen Stage-2 loading calls. Each fit must equal V0 `jepa_both` seed s within 1e-6, and their seed mean must equal 0.615212 within 1e-6 (amended in v1.1).
  - If any check fails, **STOP before 2b.** The 2a result is written and 2b is never called.
- **2b.** Score the frozen Stage-2 models once: 6 Ridge + 18 MLP fits, plus the frozen baselines, via `confirmation.inference.predict_all` (bit-exact frozen inference layer, used by import) on the same windows. Run the consistency check d16_ridge_e{s} (from `predict_all`) = V0 jepa_both seed s (|Δ metric| ≤ 1e-6; reported). Then run the analysis of sections 4–7.
- **2c.** Generate the report automatically from the fixed template `retro/report.py`. Section A is development-validation evidence; section B is previously exposed test evidence; section C states that independent confirmation is unavailable.
- **Guards:** all used artifacts are hashed before and after (abort on change). The confirmation write guard is installed: no writes outside the new run folder `retro_prep/runs/<run>/`, and no reads of saved test predictions. The saved V0 reference metrics are read, hash-checked, before the guard. Only test-period targets are scored; validation or training targets are never scored.

## 10. Robustness study (LOCKED NOW; run later REGARDLESS of the Phase-2 outcome; its training needs a separate authorization)

Eligible windows = frozen-builder windows with `cohort_inclusive` (same rule as 4.1). Purge = 7 days, applied on the training side.

**a. Cross-team** (label: **"cross-athlete within one league and period"**). There are two splits: Team A → Team B and Team B → Team A.
- Train on all eligible targets of the training team.
- Inner validation: the last 12 weeks (84 days) of the training team's targets. Inner-train targets end 8 days before inner validation starts (1-week purge).
- Evaluate on all eligible windows of the other team.

Presence counts: Team A has 10,770 eligible windows over 27 athletes (targets 2020-03-21..2021-12-31; inner validation 2021-10-09..12-31, 1,278 windows). Team B has 5,743 windows over 23 athletes (2020-01-16..2021-11-18; inner validation 2021-08-27..11-18, 886 windows).

**b. Rolling-origin, expanding window.**
- Candidate evaluation blocks are the calendar quarters 2020-Q3..2021-Q4. Blocks never overlap.
- Training side: all eligible targets ≤ block start − 8 days (1-week purge).
- Inner validation: the last 6 weeks (42 days) of the training side. Inner-train targets end 8 days before inner validation starts.
- Inclusion (presence counts only): ≥ 20 athletes with ≥ 14 eligible targets in the block, AND ≥ 3,000 eligible training-side windows.

**Frozen inclusion table** (computed in preflight, `retro_prep/preflight_manifest.json`):

| Block | Eval targets | Athletes ≥ 14 | Eval windows (all / athletes ≥ 14) | Training side | Training windows | Inner val (windows) | Inner train windows | Included |
|---|---|---:|---:|---|---:|---|---:|---|
| 2020-Q3 | 2020-07-01..09-30 | 32 | 2,373 / 2,351 | 2020-01-16..06-23 | 2,343 | 05-13..06-23 (884) | 1,332 | **no** (training < 3,000) |
| 2020-Q4 | 2020-10-01..12-31 | 31 | 1,950 / 1,933 | 2020-01-16..09-23 | 4,672 | 08-13..09-23 (1,114) | 3,362 | yes |
| 2021-Q1 | 2021-01-01..03-31 | 39 | 2,556 / 2,545 | 2020-01-16..12-24 | 6,759 | 11-13..12-24 (759) | 5,824 | yes |
| 2021-Q2 | 2021-04-01..06-30 | 39 | 2,397 / 2,372 | 2020-01-16..2021-03-24 | 9,150 | 02-11..03-24 (1,278) | 7,657 | yes |
| 2021-Q3 | 2021-07-01..09-30 | 44 | 2,830 / 2,802 | 2020-01-16..2021-06-23 | 11,563 | 05-13..06-23 (1,110) | 10,261 | yes |
| 2021-Q4 | 2021-10-01..12-31 | 37 | 1,908 / 1,844 | 2020-01-16..2021-09-23 | 14,356 | 08-13..09-23 (1,419) | 12,697 | yes |

So 5 of 6 blocks are run. Notes, fixed now: 2021-Q3 contains the development validation period and 2021-Q4 contains the previously exposed V0 test period. Both are included by the mechanical rule. Their models are retrained under this section's rules, so no frozen model is evaluated there. Their results carry the same exposure caveat as section 1.

**c. Recipes.**
- 16D and 64D JEPA: copied exactly from the frozen Stage-2 configs (`synth/configs/v1/stage2_16d_reference.json`, `stage2_64d_core.json`, `stage2_matrix.json`, hashes in `confirmation_prep/frozen_manifest.json`). Only the best epoch, the Ridge alpha and the MLP stopping point are selected, and only on inner validation.
- Normalizer and target SDs: refit on each split's training side only. Each split's metric uses its own training-side SDs.
- Seeds: encoder 0, 1, 2; MLP probes 0, 1, 2. Seed aggregation as in 4.3.
- Supervised GRU, concat and attention: retrained with their own frozen V0 configs (`analysis/supervised_{gru,attention}_h7/training_config.json`), with the same split and selection rules.
- Baselines (7-day mean, persistence) use each split's training-side athlete/population means as fallbacks.

**d. Summaries** (within each family only; nothing is pooled across families or with the frozen-model test of section 9):
- per-split Δ with its athlete-bootstrap CI (10,000 draws, seed 1729) and label (section 6);
- the mean Δ across splits;
- the count of splits favouring 64D (Δ̂ < 0), out of the number run.

Every split is reported. Contrasts as in sections 2–3, with E restricted to the retrained V0 controls.

## 11. Preflight record (Step 2; no predictions, no metrics, no wellness values)

`retro_prep/preflight_manifest.json` (status PASSED) records:
- All 46 `confirmation_prep/frozen_manifest.json` slots (72 file entries) (Stage-2 16D/64D encoders, Ridge and MLP readouts, normalizer, target SDs, baseline state, builders, metric, configs, environment lock) match. The `confirmation/` harness matches `FREEZE_v1.2.json`.
- V0: 30 checkpoints (and 6 JEPA probes) match `analysis/final_test_h7/checkpoint_manifest.json` and the run lock. Seven saved V0 test records match the V0 run's own `verification.json`: test_metrics `de3fd0e7…7687`, per_variable_test_metrics `6248ef28…1406`, seed_test_summary `ca248731…3d0e`, checkpoint_manifest `49c31d46…86ea`, model_manifest `2a7789cb…104e`, final_protocol `a4f0d5d1…db6e`, test_window_manifest `8d29b78b…82b3`. The frozen baseline state (`baselines_h7/normalization.json`, `athlete_training_means.csv`) matches.
- The frozen window builder, run on value-free presence placeholders, reproduces the saved window manifest exactly. Its test keys equal the V0 test manifest: 1,671 windows, 45 athletes, 2021-10-08..2021-12-31. Validation: 2,607 / 47.

**Loading smoke check** (`retro/smoke_dev.py`, record `retro_prep/smoke/dev_validation_001/smoke.json`). This ran on development VALIDATION windows only (2,607 / 47; rows after 2021-09-30 never parsed), under the write guard, with no metrics computed. All 18 V0 fits plus both baselines (Phase-2 loading path) and all 24 Stage-2 fits (`predict_all`) load and produce finite [n, 7] forecasts. The two baseline paths are bit-identical. The Stage-2 16D + Ridge forecasts are bit-identical to V0 `jepa_both` (max |diff| = 0). The guard denied 0 opens.

## 12. Non-claims

- This study does not claim that width alone caused any difference (Stage 2 changes encoder, heads, attention and GRU together).
- It does not claim that JEPA is superior to supervised learning in general.
- It makes no physiological causality claim.
- It does not claim unseen-athlete generalization.
- It is not confirmation.

## 13. Amendments

| Version | Date (UTC) | Change | Reason |
|---|---|---|---|
| v1.1 | 2026-10-14 | Section 8: a label of "Favours 64D, uncertain" prints "The development advantage did not clearly reproduce on the previously exposed test period: the point estimate favours 64D but the interval includes zero." The sentence "the development advantage did not reproduce on the previously exposed test period" is kept only for "Favours comparator, uncertain" and "Retrospective advantage for comparator". Labels, rules and analysis are unchanged. | Wording precision; no results exist. |
| v1.1 | 2026-10-14 | Section 9, 2a: the Stage-2 16D + Ridge fits are also re-scored in 2a from their own Stage-2 paths. They must match V0 `jepa_both` per seed, and their seed mean must match 0.615212, within 1e-6 (previously only a 2b consistency check on byte-identical files). | Required by the Phase-2 authorization message; this is a known (previously exposed) model; no results exist. |
