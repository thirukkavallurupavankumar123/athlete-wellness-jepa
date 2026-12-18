---
title: "SYNTH confirmation study: preregistration v1.1"
registration_template: "OSF Preregistration (open-ended)"
contributors: "[to be completed before upload]"
source_document_sha256: "59b6e8515e37922469a9d1e59cab4f09a173ce2baba391337081f6396a8be17f"
---

> OSF-ready copy. NOT UPLOADED. The text below the rule is byte-identical to the frozen `PREREGISTRATION_v1.1.md` (SHA-256 `59b6e8515e37922469a9d1e59cab4f09a173ce2baba391337081f6396a8be17f`). Repository paths refer to the project archive that will be deposited with the registration.

---

# SYNTH confirmation study: preregistration v1

Status: **frozen v1.1 (amendment 1 to v1), pending registration upload.** Its SHA-256, and those of the frozen manifest, the environment lock, the calibrated precision file and the harness, are recorded in `confirmation_prep/FREEZE_v1.1.json`. v1 (`PREREGISTRATION_v1.md`, `FREEZE_v1.json`) is preserved unchanged. The file cannot contain its own hash. Any later change is an entry in the Amendments log (section 18) and creates a new freeze version.

Derived from `confirmation_prep/readiness_package_v2.md`, with approved decisions D1–D9 and rulings 1–5 applied. Section 17 lists every pre-freeze change.

---

## 1. Hypothesis and non-claims

**Primary hypothesis.** On genuinely untouched observations from a declared target population, the frozen Stage-2 64D JEPA + Ridge has lower equal-athlete standardized MAE than the frozen matched Stage-2 16D JEPA + Ridge. Condition: training + wellness. Horizon: next calendar day. History: H = 7 calendar days.

The confirmation will not claim any of the following:
- that latent width alone caused the difference (Stage 2 is a capacity-configuration contrast: encoders, heads, attention and GRU change together);
- that JEPA is generally superior to supervised learning;
- any physiological causality;
- unseen-athlete generalization, unless the selected source actually tests it (R2 does, R1 does not);
- anything from the development dry run (`DEV_DRY_RUN.md`), which is a pipeline check, not evidence.

There is one sealed final evaluation per population, with no interim looks at outcomes.

## 2. Populations, recruitment and separation (D5)

- R1 (returning SoccerMon/PmSys source) and R2 (new club or clubs) are **separate populations**. Each gets its own source-specific annex, eligibility table, estimate, intervals, decision label and claim. They are **never pooled**, either to reach a size target or for any estimate.
- R1's known-athlete claim rests on those athletes' 2020–2021 data having been in model training. It does not rest on the metadata "seen" flag, which is export-relative (section 4). The model has no athlete-identity input.
- Recruitment target: **≥ 25 athletes per population.**
- Precision target: **h = 0.009** for the 95% athlete-bootstrap half-width of Δ_A. h is a precision target, not an effect threshold.

## 3. Data: event-date data freeze, export start, duplicates (D1, rulings 2 and 3)

**Primary semantics: event date** (D1), the same as Stage-2 development. In development, windows were built by event date only (`synth/synth_v0/soccermon.py:70-73, 89-95, 145-159, 167-180`; `synth/synth_v0/calendar_pipeline.py:260-262`).

- **Data freeze.** All inputs and targets for a population come from one source export taken **14 days after the last target date**. Each record is used as it stands in that snapshot, corrections included. Every report is attached to the event date it describes, with no availability masking.
- **Export start.** The annex declares an export start date. No record dated before it is ever delivered or supplied to the builder, crosswalked or not (ruling 1). Each athlete's calendar starts at their first record in the fresh export (`calendar_pipeline.py:115-119`).
- **Wellness duplicates** (ruling 3). The delivered export holds at most one wellness report per athlete × event date. Where the source holds several, the data manager keeps the latest version present in the data-freeze snapshot. This happens before delivery and without regard to values, and the number resolved is reported per athlete. The frozen pipeline is unchanged: it aborts on duplicate wellness keys (`calendar_pipeline.py:79-80`) and on duplicate date rows (`soccermon.py:90-91`). The harness therefore runs a key-only duplicate check at ingest (athlete × date keys, no values) and refuses a violating export with a contract-violation report (`confirmation/io.py`), so the frozen builder never aborts mid-evaluation.
- **Training sessions** (ruling 3). Multiple sessions on one day are kept and aggregated by the frozen code (`calendar_pipeline.py:87-99`), as in development. Exact duplicates of a single session (same session ID, or identical in every field where no ID exists) are removed by the data manager before delivery, with counts reported. The harness refuses duplicate session IDs at ingest.
- **Secondary: availability-time cutoff** (D1; descriptive, outside the hierarchy; section 12.1).

## 4. Metadata state (ruling 1, D7)

Metadata state (training_seen, wellness_seen, bounded gaps, **G_cap = 28**, last observation **on or before day t**) is exactly what the frozen metadata builder computes from the fresh export alone (`calendar_pipeline.py:67-72, 115-119`). "Seen" is export-relative, as in development, where every athlete entered the export with seen = false. No records from before the export are ever supplied to the builder, crosswalk or not.

```python
  67  def _report_gap(day, observed, cap):
  68      last = day["date"].where(observed).groupby(day.athlete_id, sort=False).ffill()
  69      seen = last.notna()
  70      gap = (day.date - last).dt.days
  71      capped = gap.fillna(cap).clip(upper=cap).astype("int32")
  72      return seen, gap, capped, np.log1p(capped) / np.log1p(cap)
```

`G_cap` is `CalendarConfig.days_since_cap = 28` (`calendar_pipeline.py:41`). The flags are `training_observed = source_record_count > 0` and `wellness_observed` = any of the seven wellness values usable (`calendar_pipeline.py:129, 134`). Days are local calendar dates. A daylight-saving 23- or 25-hour day is one calendar day, because the frozen calendar is date-indexed (`calendar_pipeline.py:119`).

There are no separate run-in rules. The former rules A/B/C and "known seen + verified absence" are deleted (section 17).

## 5. Eligibility and exclusions (ruling 2, D9)

**Candidate targets.** For each rostered athlete, every calendar date D from the annex's first target date to the last target date.

**Target D is eligible iff both of these hold:**

- **(a)** the frozen window builder creates the window for D. It does so only when the target day has a complete seven-variable report (`wellness_complete`) and at least H = 7 calendar rows of that athlete's export calendar precede D, with no padding (`calendar_pipeline.py:211-212, 248-249`):

  ```python
   211          candidates = np.flatnonzero(group.wellness_complete.to_numpy())
   212          candidates = candidates[candidates >= H]
  ```
- **(b)** protocol eligibility holds:
  - the 7-variable target is complete in the data-freeze snapshot;
  - the **history wellness rule** holds: at least one of D − 7..D − 1 has at least one usable wellness value (`calendar_pipeline.py:227, 230`; `run_calendar_baselines.py:85-86`);

    ```python
     227      windows["n_wellness_days"] = day.wellness_observed.to_numpy()[h].sum(axis=1)
     230      windows["cohort_inclusive"] = windows.n_wellness_days.gt(0)
    ```
  - D lies within the athlete's membership and consent period (annex);
  - the athlete has **≥ 14** targets satisfying everything above (D9).

Training-observed history is not required. The target is judged by event date in the snapshot; the source's target questionnaire deadline applies only in the availability-time secondary (12.1).

**Exclusion codes.** Each non-eligible candidate target gets exactly one code, by the first rule that applies in this precedence order:

| Precedence | Code | Reason | Handling |
|---:|---|---|---|
| 1 | X6 | Consent withdrawn | All the athlete's data removed; athlete count reported |
| 2 | X4 | D outside membership or consent dates | Target ineligible |
| 3 | X2 | Target report incomplete or absent in the data-freeze snapshot | Target ineligible |
| 4 | X1 | Frozen builder creates no window for D (fewer than 7 calendar rows of the athlete's export calendar before D) | Target ineligible |
| 5 | X3 | History wellness rule fails (no usable wellness value on any of D − 7..D − 1) | Target ineligible |
| 6 | X5 | Athlete has fewer than 14 targets passing precedence 1–5 | Athlete excluded from primary; kept in the ≥ 1 sensitivity |

**Analysis populations.**
- *Primary*: targets with no code.
- *≥ 1 descriptive sensitivity* (D9): targets with no code or with X5. It never changes the primary outcome.

Dropouts keep every eligible target before departure, and gaps are never imputed. Exclusion counts per code, per athlete and per Monday–Sunday target week are reported before any metric (section 16). No coverage threshold is set or changed after model errors are observed.

## 6. Primary metric

The metric is computed per frozen fit:
1. for each athlete and variable, the mean |prediction − observed| over the athlete's eligible targets;
2. the mean over athletes, each athlete weighted equally;
3. divided by the frozen training-period SD of that variable;
4. the mean over the seven variables.

This is the frozen implementation (`synth/synth_v1/stage1_metrics.py:7-25`; `synth/synth_v0/calendar_metrics.py:19-24, 36, 54`). Target SDs are the frozen `wellness_scale` (`analysis/jepa_attention_h7/normalization.json`, sha256 `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33`) and are never recomputed:

| Variable | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---|---|---|---|---|---|---|
| Frozen SD | 1.4031447891342719 | 0.610730665378381 | 0.9512081338766163 | 0.708992575683916 | 0.6282680509555267 | 0.7298863835989587 | 0.6113162256926044 |

**Contrast A.** Δ_A = M̄_64,Ridge − M̄_16,Ridge. A negative Δ favours 64D.

## 7. Fits and seed aggregation

The frozen fits are listed with hashes in `confirmation_prep/frozen_manifest.json`:
- 3 × 16D and 3 × 64D encoders;
- 6 Ridge readouts;
- 18 MLP readouts.

**Ridge** (A, B, D): M̄_D,Ridge = mean over encoder seeds {0,1,2} of each fit's metric.

**MLP** (C): within each encoder seed, the mean over probe seeds {0,1,2} of the fit metrics; then the mean over encoder seeds.

Rules for both:
- Seed aggregation always averages **metric values**, never predictions. No ensembling.
- No seed is ever selected.
- 64D seed s is not paired with 16D seed s.
- Seeds are fixed models: they add no sampling variance and are never treated as participants.
- In every bootstrap draw the same aggregation is applied to every fit's re-scored metric.

## 8. Baselines and fallbacks (D8)

Frozen definitions are in `confirmation_prep/frozen_definitions.md`, sections c and d (`synth/synth_v0/calendar_baselines.py:26-69`). Provenance: `confirmation_prep/baseline_provenance.json`.

- **Persistence.** Per variable, the last observed value in D − 7..D − 1. If there is none, the athlete's training-period mean; if the athlete has none, the population training-period mean.
- **7-day rolling mean.** Per variable, the mean of the observed values in D − 7..D − 1. If there are none, the same fallback order as persistence.
- **Population fallback (D8): the frozen normalizer's training-period means**, declared explicitly. It applies to every athlete without a development training mean, which includes every new-club (R2) athlete. These values equal `MeanReference.population_mean` exactly (`baseline_provenance.json`):

  | Variable | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
  |---|---|---|---|---|---|---|---|
  | Population mean | 6.847652717257255 | 3.0185063332785 | 8.148765939942411 | 3.2629111842105263 | 3.1779166324097674 | 2.7659679408138103 | 3.3682696259761613 |

- **Athlete fallback.** `analysis/baselines_h7/athlete_training_means.csv` (sha256 `b4a54ae1c63ce1c463c5babadeb6aa51e938fa3748de66416195642cf38d73d5`), keyed by development pseudonym. It applies only to athletes delivered under a development pseudonym (an authorized R1 crosswalk), exactly as the frozen `MeanReference.predict` does (`calendar_baselines.py:40-42`). No baseline state is refitted on fresh data.

## 9. Uncertainty (D2)

The analysis population is sorted by athlete ID (lexicographic). N is its athlete count and R = 10,000.

**Primary: paired whole-athlete percentile bootstrap.**
- `rng = numpy.random.default_rng(1729)`; `idx = rng.integers(0, N, size=(R, N))`.
- In draw r, each athlete's multiplicity is its count in `idx[r]`.
- Every fit's metric is re-scored as the multiplicity-weighted equal-athlete mean of per-athlete composites. An athlete's composite is the mean over variables of (that athlete's MAE / frozen SD). The **same draws** are applied to every compared fit.
- Seed aggregation (section 7) and the contrast are formed within each draw.
- Interval: `numpy.quantile(Δ_draws, [0.025, 0.975])`. Achieved half-width = (upper − lower) / 2.

**Sensitivity: crossed athlete × Monday–Sunday target-week bootstrap.**
- K is the number of distinct Monday–Sunday target weeks in the analysis population (week = target date − weekday), sorted.
- `rng = numpy.random.default_rng(1729)`. Athlete indices `rng.integers(0, N, size=(R, N))` (identical to the primary draws), then week indices `rng.integers(0, K, size=(R, K))`. Athletes and weeks are resampled independently, with replacement.
- Each window's weight = athlete multiplicity × week multiplicity.
- Per-athlete composites are weighted means with those weights. The fit metric is the equal-athlete mean weighted by athlete multiplicity, over athletes with ≥ 1 positively weighted window in the draw.
- The same draws are applied to every fit.
- Reported: the fraction of draws in which ≥ 1 resampled athlete drops out (no positively weighted window), and the number of draws in which no athlete remains. Those draws are excluded from the quantiles.
- Interval as for the primary.

The former week-only bootstrap and the ">25% material disagreement" rule are removed.

## 10. Decision table (D3, as amended in v1.1)

For every comparison in the hierarchy (A, B, C, D), with Δ = MAE(64D model) − MAE(comparator) and h = 0.009. The athlete interval [L, U] comes from the paired whole-athlete bootstrap; its half-width is hw. The crossed interval [L_x, U_x] comes from the athlete × week bootstrap.

| Label | Rule |
|---|---|
| **Confirmed** | U < 0 and U_x < 0 |
| **Confirmed, not robust to calendar dependence** | U < 0 and the crossed interval includes 0 |
| **Not confirmed** | Athlete interval includes 0 and hw ≤ h |
| **Inconclusive (under-precise)** | Athlete interval includes 0 and hw > h |
| **Reversed** | L > 0 |

The flag **"precision target not met"** is appended to ANY label when hw > h. The precision target governs only how non-exclusion is interpreted; it never removes an exclusion of zero.

Both intervals are always reported. The athlete interval alone determines the primary label; the crossed interval only adds the robustness qualifier.

**10.1 Definitions and implementation notes (approved).**

1. "Includes 0" means L ≤ 0 ≤ U (exact zeros included).
2. U < 0 with a crossed interval lying entirely above zero (L_x > 0) is logically possible but has not been observed. It receives **Confirmed, not robust to calendar dependence**, because the athlete interval alone sets the primary label and the crossed interval only adds the qualifier. With this, the table is exhaustive: every combination of bounds and hw maps to exactly one label (`confirmation/tests/test_decide.py`, ExhaustiveSweep).
3. The "Unclassified (D3 gap)" label of v1 is removed. v1 clarification 2 is superseded.
4. The same table labels B, C and D (v1 clarification 4, approved).
5. The operational choices flagged in v1 section 17 (#2 target deadline only in 12.1, #14 exclusion precedence, #16 month numbering) are approved as written.

## 11. Hierarchy (D4): fixed-sequence gatekeeping

| Order | Comparison | Contrast (negative favours the first-named model) |
|---|---|---|
| A | 64D + Ridge vs matched 16D + Ridge | Δ_A = M̄_64,Ridge − M̄_16,Ridge |
| B | 64D + Ridge vs frozen 7-day rolling mean (provenance established) | Δ_B = M̄_64,Ridge − M_rolling7 |
| C | 64D + MLP vs matched 16D + MLP | Δ_C = M̄_64,MLP − M̄_16,MLP |
| D | 64D + Ridge vs persistence | Δ_D = M̄_64,Ridge − M_persistence |

Gate: either Confirmed variant (section 10, with or without the precision flag) opens the gate; every other label closes it. A comparison is interpreted confirmatorily only if every comparison above it opened the gate. Otherwise it is reported descriptively, with both intervals.

**E (exploratory, outside the hierarchy).** 64D + Ridge vs the frozen V0 supervised concat and attention controls (training + wellness, 3 seeds each). It is included only if their artifacts are hashed into the manifest and their output contract is declared before final access. Never part of the primary claim.

## 12. Secondary and descriptive analyses (never in the hierarchy)

### 12.1 Availability-time cutoff (deployment analysis, D1)

Target D is forecast at 00:00 local time (annex IANA zone) on D. An input record counts only if its server-side availability timestamp precedes that cutoff. For wellness, the latest version available before the cutoff is used; duplicates are resolved by the ruling-3 rule applied to the versions available before each cutoff. A target counts only if a complete report was available by the source's target deadline (annex). Metric, intervals and labels are computed as in the primary analysis but are descriptive only. **If the source lacks submission timestamps, this analysis is declared NOT ESTIMABLE and is never approximated.**

### 12.2 Other descriptive analyses

These are always reported and never change the primary outcome:
- the ≥ 1-target sensitivity population (D9);
- per-variable equal-athlete MAEs;
- the athlete-level distribution of per-athlete Δ;
- E.

The wellness-only condition is not part of this confirmation. Nothing is added after outcomes are seen.

## 13. Precision target and blinded stopping rule (D5, D6)

h = 0.009 (section 2).

**Checkpoints.** Month 1 is the calendar month containing the population's collection start. At the end of each calendar month from month 4 onward, a neutral data manager:
1. computes eligible-target counts per athlete and per day. Counts are taken only over windows the frozen builder would create, computed from record-presence keys with no values (`confirmation/projection.py`), applying section 5 with the targets observed so far;
2. computes the projected athlete-bootstrap half-width from the frozen calibrated variance components;
3. gives the analysts only the projection and the counts. There are no outcome values and no predictions.

**Projection.** Let N be the number of athletes with ≥ 14 eligible targets, ñ the harmonic mean of their eligible-target counts, and T the number of distinct target dates among their eligible targets. Then

    Var̂(Δ̂) = τ²/N + σw²·Dw/(N·ñ) + σc²·Dc/T,    h_proj = Z·sqrt(Var̂),   Z = 1.959964

The frozen components, copied from `confirmation_prep/precision_calibrated.json` (Stage-2 validation, N = 47, T = 85, 2,607 windows):

| Component | Value |
|---|---|
| τ² | 0.0003429104694215429 |
| σw² | 0.003735886675907188 |
| φw | 0.08994691362515997 (Dw = (1 + φw)/(1 − φw) = 1.1976739928072986) |
| σc² | 3.075263365815162e-05 |
| φc | 0.046358771881391425 (Dc = 1.0972247644386144) |

If N = 0, h_proj = ∞.

**Stopping.** Collection ends at the first checkpoint where h_proj ≤ **0.0081**, or at 12 months after collection start, whichever comes first. The last target date is that checkpoint's date, or collection start + 12 months. The data-freeze export follows 14 days later (section 3). R1 and R2 are projected and stopped separately.

For reference, at the development design the model gives 0.00635 against an athlete bootstrap of 0.00591, so the projection is slightly conservative.

## 14. Data contract (source-neutral)

A candidate source passes only if it meets every requirement below, documented by the custodian before any outcome access. If equivalence would require a learned or rescaling mapping, the source fails: that would be a new study, not a confirmation.

**14.1 Wellness instrument.** For all seven targets, document:
- exact wording, verbatim, in the athlete's language;
- anchors (end-point and mid-point labels);
- scale range and step, with no export transformation;
- direction, identical to the development instrument;
- unit (hours, with the decimal convention, for sleep duration; unitless otherwise);
- recall period, identical to development;
- app and questionnaire version with its effective-from date;
- report/event date;
- availability timestamp, if held (needed only for 12.1);
- correction lineage;
- missing/invalid semantics.

Matching numeric ranges is not equivalence. Wording, anchors, direction and recall period decide. Readiness and stress need explicit checking. The frozen adapter accepts sleep duration 0–24 h (zero valid), readiness as an integer 1–10, and the others as integers 1–5; anything else is quarantined, never clipped (`soccermon.py:30, 177-178`).

**14.2 Training and sessions.** Session-level records sufficient to rebuild the frozen 6-feature training input:
- session ID where available;
- event date (and time if held);
- duration in minutes;
- RPE on the development scale;
- a null/invalid distinction per field;
- availability timestamp if held;
- correction lineage.

Days with no record stay unknown, never zero sessions. Daily totals, sRPE totals, device-derived activity, assumed zero sessions or inferred rest are not acceptable. The original aggregation code is applied unchanged. Duplicates are handled per section 3.

**14.3 Missingness.**

| Source state | Maps to the frozen model as |
|---|---|
| No report | Observed = 0; mask = missing |
| Submitted blank field | That field invalid; others unaffected |
| Invalid value (out of range, malformed) | Field invalid; never clipped or repaired |
| Valid zero (where allowed) | Valid value |
| Later correction | Primary: as it stands in the data-freeze snapshot. Secondary 12.1: latest version before the cutoff |
| Exists but unavailable before cutoff | Secondary 12.1 only: treated as no report for that target |

No imputation procedure is added.

**14.4 Identity, provenance, exposure.**
- A stable pseudonymous athlete ID across the export. Any crosswalk to development pseudonyms is held and applied by the custodian under authorization, never by us. A crosswalk changes only the athlete fallback (section 8), never the metadata state (section 4).
- Membership start and end dates per athlete.
- Export start date (section 3).
- Release lineage: export date, system version, row counts, checksums.
- Collection system, consent or legal basis, and data controller.
- An exposure declaration covering prior sharing, analysis or use in model development.
- No reidentification, and no identity inference from numerical patterns.

**14.5 Duplicates.** As in section 3 (ruling 3), with resolved counts per athlete reported by the data manager.

**14.6 Pass criteria.** A source passes if it meets all of the following; otherwise it fails, with the reason recorded:
- freshness and zero development exposure;
- seven-target instrument equivalence;
- the training contract;
- the missingness contract;
- the duplicate rule;
- a declared population, annex and export start;
- the ability to reach ≥ 25 athletes.

Submission timestamps are not a pass criterion. Without them, 12.1 is NOT ESTIMABLE.

## 15. Software environment (ruling 4)

The **authoritative environment** is the captured lock of `F:\synth\.venv-mlp` plus its base runtime (`C:\Users\GCET\.cache\codex-runtimes\codex-primary-runtime\dependencies\python`, whose site-packages `.venv-mlp` inherits). The lock is in `confirmation_prep/env_lock/venv_mlp.{json,txt}` and `main_codex_runtime.{json,txt}`, comparison in `discrepancies.md`. Versions:
- Python 3.12.14;
- **torch 2.8.0+cpu** (exact build string);
- numpy 2.3.5;
- pandas 3.0.1.

The torch build configuration and the numpy BLAS configuration are identical to the recorded development ones. `synth/requirements.txt` and `synth/requirements-mlp.txt` are **non-authoritative** and are not edited.

## 16. Analysis harness and fixed reporting order

The harness (`confirmation/`) consumes a predictions table and an eligibility table, and contains no inference code. The fixed report order:
1. data-freeze and annex identity;
2. duplicate-resolution counts;
3. **exclusion counts per code, per athlete and per week**;
4. analysis populations;
5. per-fit metrics;
6. seed-aggregated metrics;
7. A–D intervals (athlete and crossed), labels, qualifiers and gate status;
8. E;
9. the secondary 12.1 (or NOT ESTIMABLE);
10. descriptive analyses.

The inference layer that produces the predictions table is separate, requires its own approval, and is not part of this freeze.

## 17. Pre-freeze changes (relative to readiness_package_v2.md)

| # | Change | Source |
|---|---|---|
| 1 | Primary cutoff semantics changed to event date with a single data-freeze export 14 days after the last target date; corrections as they stand in the snapshot. Availability-time cutoff demoted to a descriptive secondary, NOT ESTIMABLE without timestamps | D1; `soccermon.py:70-73, 89-95, 145-159, 167-180`; `calendar_pipeline.py:260-262` |
| 2 | Target deadline applies only to the secondary 12.1; in the primary the target is judged by event date in the snapshot | D1 (follows from event-date semantics); approved at v1.1 |
| 3 | Submission timestamps removed from the source pass criteria (14.6) | D1 |
| 4 | Primary bootstrap draws 1,000 → 10,000; crossed athlete × week bootstrap added; week-only bootstrap and the 25% material-disagreement rule removed | D2 |
| 5 | Decision table replaced by D3 with h = 0.009; clarifications 10.1 added (superseded in part by amendment 1) | D3 |
| 6 | Hierarchy fixed as A → B → C → D, with B and D included; E exploratory | D4; provenance `baseline_provenance.json` |
| 7 | h = 0.009, ≥ 25 athletes per population, R1/R2 never pooled | D5 |
| 8 | Blinded count-only stopping rule with frozen variance components | D6; `precision_calibrated.json` |
| 9 | Run-in rules A, B, C and "known seen + verified absence" deleted; metadata state is exactly the frozen builder's export-relative output; no pre-export records ever supplied | Ruling 1; D7; `calendar_pipeline.py:41, 67-72, 115-119` |
| 10 | Calendar starts at the athlete's first export record; eligibility = frozen window existence AND protocol rules; X1 redefined as "frozen builder creates no window for D"; export start date declared in the annex | Ruling 2; `calendar_pipeline.py:115-119, 211-212, 248-249` |
| 11 | Wellness duplicates resolved before delivery (latest version in the snapshot, value-blind, counts reported); training multi-session days kept and aggregated; exact session duplicates removed; key-only ingest check | Ruling 3; `calendar_pipeline.py:79-80, 87-99`; `soccermon.py:90-91` |
| 12 | Population fallback = normalizer training means, declared for every athlete without a development mean | D8; `calendar_baselines.py:40-42`; `baseline_provenance.json` |
| 13 | Athlete inclusion ≥ 14 eligible targets; ≥ 1 descriptive sensitivity unchanged | D9 |
| 14 | Exclusion-code precedence fixed (X6 > X4 > X2 > X1 > X3 > X5) | Ruling 2 (X1 overlaps X2 in the frozen builder, `calendar_pipeline.py:211-212`); approved at v1.1 |
| 15 | Authoritative environment = captured .venv-mlp lock + base runtime; requirements files non-authoritative; torch recorded as 2.8.0+cpu | Ruling 4; `env_lock/discrepancies.md` |
| 16 | Checkpoint month numbering (month 1 = month containing collection start) | D6 operationalization; approved at v1.1 |

## 18. Amendments log

| # | Date | Change | Reason |
|---|---|---|---|
| 1 (v1 → v1.1) | 2026-10-10 | Section 10: D3 replaced by an exhaustive table. "Confirmed" no longer requires hw ≤ h. "Confirmed, not robust" requires only U < 0 with the crossed interval including 0. "Precision target not met" is now a flag appended to any label when hw > h. The "Unclassified (D3 gap)" label is removed and v1 clarification 2 superseded. Section 11: either Confirmed variant opens the gate, and B, C and D use the same table. v1 clarifications 3–5 approved. | D3 was not exhaustive; the gap surfaced when the development dry run produced an unlabelled case for comparison D. The fix follows the standard role of a precision target (it governs interpretation of non-exclusion only). Chosen on logic, before any fresh data exists. |

Consequence for the development dry run (pipeline check only, not evidence): comparison D changes from "Unclassified (D3 gap)" to "Confirmed; precision target not met" in the primary population, and to "Confirmed, not robust to calendar dependence; precision target not met" in the ≥ 1 population. D remains descriptive (gate closed at B). Comparison B gains the flag ("Inconclusive (under-precise); precision target not met"). No metric or interval changes (`DEV_DRY_RUN_v1.1.md`).

Amended from `PREREGISTRATION_v1.md`, sha256 `1a066eb2fb8aebe5b1f8d89e56b2b0765556fa31cfedf019f9e2c2dc418f514f`.

## 19. Source-specific annex (to be completed before outcome access)

One annex per population. It must be completed, approved and hashed before any outcome access.

| Field | Entry |
|---|---|
| Population (R1 or R2) and declared target population (sport, sex, level, age band, country) | |
| Club(s) | |
| IANA time zone per team | |
| Target questionnaire deadline (local time; used only in 12.1) | |
| Collection start date | |
| Export start date (no earlier record is ever delivered) | |
| First target date / maximum last target date (collection start + 12 months) | |
| Data-freeze snapshot date (= last target date + 14 days) | |
| Roster (pseudonymous IDs) | |
| Membership start and end dates per athlete | |
| Consent dates and withdrawals | |
| Submission timestamps available? (wellness / sessions; server clock?) If no, 12.1 is NOT ESTIMABLE | |
| Correction/version lineage available? | |
| Crosswalk status (R1: authorized mapping to development pseudonyms, held by the custodian; R2: none) | |
| Session ID available? | |
| Data manager (name, affiliation, independence statement) | |
| Instrument version and equivalence evidence (14.1) | |
| Exposure declaration (14.4) | |
| Annex approval date and SHA-256 | |
