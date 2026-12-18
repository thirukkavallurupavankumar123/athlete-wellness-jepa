# Development robustness of the pre-chosen improved model: rolling-origin quarters

*Protocol, written and committed before any training for this study. Nothing below is changed after results are seen.
Development data only (event dates <= 2021-09-30); no test-period data exists in this repository and none is loaded.
This is development evidence, not confirmation. The locked Phase-3 study (`retro_prep/RETRO_PROTOCOL_v1.1.md` section 10,
which includes 2021-Q4) is separate and stays on the local machine.*

Approved 2026-10-14 (plan of NEXT_STEPS item 2 plus seven amendments from the project owner; amendment numbers in [A1]..[A7]).

## 1. Question

Does the improvement of the pre-chosen development model (`aux_0.3 / L4 / blend / mlp`, validation 0.5553 against the
fair baseline 0.5674) hold on other calendar quarters, when every model is retrained per quarter under the same
inner-slice selection rules?

## 2. Splits (expanding window, 1-week purge)

For a block with first target date `S`:
- **Training side:** all eligible targets <= `S - 8 days`.
- **Inner slice:** the last 42 days of the training side (`S - 49` .. `S - 8`).
- **Inner fit:** targets <= `S - 57` (8 days before the inner slice: 1-week purge).
- **Evaluation:** all eligible windows with targets in the block.

Eligible windows are built by the frozen window builder (`synth_v0.calendar_pipeline.build_window_manifest`,
`cohort_inclusive`). The per-split split labels are obtained by running the frozen builder with a per-split
`CalendarConfig` (train 2020-01-01..`S-8`, val `S-7`..block end with the frozen 7-day purge, so `S-7`..`S-1` are purged and
evaluation starts at `S`), and windows are gathered with the frozen `gather_windows`.

| Block | Evaluation targets | Training side (windows) | Inner fit / inner slice (windows) | Evaluation windows: primary (athletes) | Sensitivity: athletes with >= 14 eligible targets (windows) |
|---|---|---|---|---:|---:|
| 2020-Q4 | 2020-10-01..12-31 | ..2020-09-23 (4,672) | ..2020-08-05 / 08-13..09-23 (3,362 / 1,114) | 1,950 (35) | 31 (1,933) |
| 2021-Q1 | 2021-01-01..03-31 | ..2020-12-24 (6,759) | ..2020-11-05 / 11-13..12-24 (5,824 / 759) | 2,556 (41) | 39 (2,545) |
| 2021-Q2 | 2021-04-01..06-30 | ..2021-03-24 (9,150) | ..2021-02-03 / 02-11..03-24 (7,657 / 1,278) | 2,397 (42) | 39 (2,372) |
| 2021-Q3 | 2021-07-01..09-30 | ..2021-06-23 (11,563) | ..2021-05-05 / 05-13..06-23 (10,261 / 1,110) | 2,830 (47) | 44 (2,802) |

Window counts were checked against the frozen `retro_prep/preflight_manifest.json` before this protocol was written
(all match); the run asserts them again. 2021-Q4 is excluded (test quarter).

**Evaluation population [A4].** Primary: all athletes with >= 1 eligible window in the block. Sensitivity: athletes
with >= 14 eligible targets in the block (scored on their windows only, same SDs).

**Fitted on each split's training side only:** the normalizer (`DayStandardizer.fit` on training-side calendar days),
the target SDs used by the metric (that normalizer's `wellness_scale`), the 7-day-mean fallbacks (athlete means:
`MeanReference.fit` on training-side days; population fallback: the split normalizer's `wellness_mean`, as in
`experiments/improve`).

## 3. Arms (recipes fixed in advance; no alternatives are scored)

Encoder seeds 0, 1, 2; concat seeds 0, 1, 2; readout MLP probe seed 0. Each fit is scored separately; seed results are
averaged as metrics, never as predictions.

1. **Improved (pre-chosen):** encoder arm `aux_0.3` (`experiments.improve.encoders`), L4 representation, readout
   variant `blend`, family `mlp` (`experiments.improve.readouts.run_variant`). lambda = 0.3 and the variant are fixed,
   not re-chosen per split.
2. **Refit control:** encoder arm `control` (original JEPA loss), L4, variant `plain`, family `mlp`.
3. **Supervised concat:** `synth_v0.attention_training.train_fusion` with `fusion_kind="concat"`, input variant
   `both`, the frozen V0 config (`analysis/supervised_attention_h7/training_config.json`: AdamW lr 1e-3, wd 1e-4,
   clip 1, batch 128, max 100 epochs, patience 15, evaluated every epoch).
4. **7-day mean:** frozen definition (`synth_v0.calendar_baselines.history_predictions`, `rolling_mean_7d`) with the
   split's training-side fallbacks.

### 3.1 Recipe identity with `experiments/improve` [A1]

Arms 1 and 2 follow `experiments/improve/run.py` step for step, by importing its functions unchanged:
1. **Encoder selection run:** `encoders.train(arm, seed, inner-fit inputs, ...)` with the inner-slice monitor (Ridge
   probe on L4 fitted on inner fit, scored on the inner slice, every 5 epochs, patience 6, max 100 epochs); the best
   state is kept as the *selection encoder*.
2. **Encoder refit: yes.** `experiments/improve` retrains the encoder from scratch on **all** training-side targets
   for the selected number of epochs with the same seed (the *final encoder*). Done identically here.
3. **Readout selection** on the selection encoder's L4: fit on inner fit, choose on the inner slice (MLP stopping
   epoch, patience 15, max 100; for `blend` the per-target weight w in {0, 0.1, ..., 1}).
4. **Readout refit: yes.** `experiments/improve` refits the readout on **all** training-side targets on the final
   encoder's L4 with the chosen stopping epoch (and applies the chosen blend weights). Done identically here.

Concat follows the same pattern: epoch chosen on the inner slice (inner fit -> inner slice, `train_fusion` unchanged),
then refit from scratch on all training-side targets for that many epochs, same seed, keeping the last epoch's weights.
The refit uses a thin wrapper of the `train_fusion` loop without validation. Built-in exactness check, every concat
fit: the wrapper re-run on the inner-fit data for the selected number of epochs must reproduce the selection run's
restored predictions on the inner slice bit-exactly; otherwise the run stops.

## 4. Checks before any block is scored

**Equivalence check 1 [A1].** The new split-general code, run on the original development split (frozen
`CalendarConfig`: training targets <= 2021-06-30, inner fit <= 2021-05-12, inner slice 2021-05-20..06-30, validation
2021-07-08..09-30, refitted normalizer), must reproduce `experiments/improve/results.json` **per seed within 1e-6**:

| Configuration | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| `aux_0.3|L4|blend|mlp` | 0.5569599359 | 0.5563954370 | 0.5524564842 |
| `control|L4|plain|mlp` | 0.5713738631 | 0.5663579824 | 0.5707489650 |

Selected epochs, readout stopping epochs and blend weights are recorded beside improve's for information.
**If any of the six values differs by more than 1e-6, the study STOPS and the differences are reported. Nothing is
adjusted to make it pass.**

**Check 2.** The normalizer refitted on the development split equals the frozen normalizer exactly (verified while
writing this protocol: mean, scale, wellness mean and wellness scale are bit-identical), and the refitted athlete means
equal `analysis/baselines_h7/athlete_training_means.csv` (max |difference| 8.9e-16, CSV rounding).

**Check 3.** Writes are confined to `experiments/robustness_dev/` (`confirmation.inference.install_guard`); every
calendar and target date passes `devdata.guard_dates`; guard denials must be 0.

**Smoke run** (before the checks): a few epochs on the development split and one block, written outside the
repository (scratchpad), never reported.

## 5. Honest-selection development references [A2]

On the original development split the new concat recipe (section 3) and the control (section 3.1, the same fits as
the equivalence check) are reported beside the frozen concat 0.563326 (V0, selected on validation) as
**"honest-selection" development references, descriptive only**: per-seed and seed-mean validation scores, plus the
improved model's Δ against each with a paired athlete-bootstrap 95% CI (2,000 draws, seed 1729). They do not enter
any block summary or reading rule.

## 6. Statistics

Metric: `confirmation.metric.score` with the split's own target SDs. Per-athlete composites
(`metric.athlete_composites`) are averaged over seeds within each arm; Δ = improved − comparator (negative favours the
improved model).

**Comparisons, each kept separate (never pooled across comparisons):** improved − refit control; improved − supervised
concat; improved − 7-day mean.

**Per block:** every arm's seed mean and per-seed scores, per-target scores, the selected epochs, readout stopping
epochs and blend weights; for each comparison Δ̂ with a paired whole-athlete bootstrap 95% percentile CI (2,000
draws, seed 1729, multiplicities over the block's athletes, `confirmation.bootstrap`). Reported for the primary and
the sensitivity population.

**Across blocks, per comparison:**
- the unweighted mean of the 4 per-block Δ̂;
- **combined CI [A5]:** one paired bootstrap resampling athletes **jointly across all 4 blocks**: one multiplicity
  matrix (2,000 draws, seed 1729) over the sorted union of athletes in the 4 blocks' populations; in each draw, each
  block's Δ is the multiplicity-weighted equal-athlete mean over that block's athletes, and the draw's statistic is the
  unweighted mean over the 4 blocks; 95% percentile interval;
- the count of blocks with Δ̂ < 0, out of 4;
- every block listed.

**Reading rule [A5], fixed now (primary population):** a comparison is **"robust"** only if the combined 95% CI
excludes zero AND at least 3 of 4 blocks have Δ̂ < 0. Otherwise it is reported as **"not robust"**, with the numbers.
(A combined CI entirely above zero is "not robust" with the comparator better.) The sensitivity population's combined
statistics are reported descriptively, without a label.

**Configurations:** 3 trained recipes plus 1 baseline, on 4 blocks (plus the same 3 recipes on the development split
as references). Nothing is chosen on evaluation-block data; no other configuration is scored.

## 7. Exposure and limitations (fixed in advance)

- **2021-Q3** contains the development validation period on which the recipe was judged (and on which 62
  configurations were scored in `experiments/improve`).
- **2021-Q2** contains the inner slice (2021-05-20..06-30) used to pick lambda and the readout in `experiments/improve`.
- **2020-Q4 and 2021-Q1** are the least exposed (they were only training data in the original selection). They are
  reported in a separate, descriptive-only line (mean Δ̂ and signs); this line has no reading rule.
- **[A3] Training size and season phase are confounded.** The expanding window means earlier quarters have smaller
  training sets (2020-Q4: 4,672 training windows; the 2021-Q1 inner slice has only 759 windows). Differences between
  quarters mix season phase and training size, and must not be attributed to either after the fact.
- Development data were used throughout the project, so every number here carries some optimism; this is not
  confirmation.

## 8. Execution [A6]

- Unit of work = one (split, arm, seed) fit; each fit's predictions and metadata are cached under
  `experiments/robustness_dev/fits/`. The run is **resumable**: a rerun of the same code skips cached fits. A crash
  may be resumed only with unchanged recipes.
- 4 worker processes (1 torch thread each, deterministic algorithms), fits ordered block by block.
- **As soon as a block's fits are complete, its results (`blocks/<block>.json` and its fit files) are committed and
  pushed to `cloud-dev`.** The final `results.json`, `REPORT.md` and `run_log.txt` are committed at the end.
- Order: smoke run → equivalence check 1 + honest-selection references → (only if check 1 passes) the 4 blocks →
  report. Then stop.

Estimated run time on 4 vCPUs: about 20-30 min for the development split, about 45-60 min for the 4 blocks.

## 9. Amendment 1 (2026-10-14): two blend comparison arms

*Committed before any fit of these arms was run. Approved by the project owner after the main study (sections 1-8)
was complete. The improved arm, the existing arms, splits, seeds, selection rule, statistics and reading rule are
unchanged; nothing is re-chosen for the improved model (its cached fits are reused).*

**New arms** (seeds 0, 1, 2; same splits, inner slices and refit rule as section 3):

5. **Concat + blend.** Per-target blend weight w_v in {0, 0.1, ..., 1} toward the 7-day mean, chosen on the inner slice
   by the same criterion as the improved arm (per-target equal-athlete MAE; ties go to the smaller w). Weights are
   chosen on the concat *selection* model's inner-slice predictions (fitted on the inner fit, epoch chosen on the inner
   slice), then applied to the concat model refitted on the whole training side:
   `(1 - w) * concat + w * 7-day mean`.
   - The blend code that runs is `experiments.improve.readouts.run_variant("blend", ...)` itself, given the concat
     predictions through an identity readout.
   - The concat selection and refit models are the cached section-3 fits, with the same epochs and seeds. The
     selection model's inner-slice predictions were not saved, so they are regenerated with the exactness-checked
     wrapper (inner fit, selected epoch, same seed).
   - They must reproduce the cached concat inner score exactly, or the run stops.
6. **Control + blend.** The refit-control encoder (arm `control`) with the improved arm's readout, `blend` / `mlp`
   (`run_variant`). This is the "idea 1 alone" recipe on the retrained control, `control|L4|blend|mlp` in
   `experiments/improve`. Control encoders were not saved, so they are retrained deterministically. The selected
   encoder epochs must equal those of the cached section-3 control fits, or the run stops.

**Check (development split, before any block).** Control + blend must reproduce `experiments/improve`
`control|L4|blend|mlp` per seed within 1e-6: 0.5580270563 / 0.5568395214 / 0.5577951280. Otherwise the amendment
STOPS and the differences are reported; nothing is adjusted. Concat + blend has no earlier reference, so its
development-split values are descriptive.

**Comparisons** (each kept separate, never pooled):
- improved − concat+blend;
- improved − control+blend;
- concat+blend − 7-day mean.

Per-block Δ̂ with a paired athlete-bootstrap 95% CI, the mean Δ̂ across blocks, and the combined joint-athlete
bootstrap CI are computed exactly as in section 6 (2,000 draws, seed 1729). The count of blocks favouring each side is
reported. The section-6 reading rule applies with "the first-named arm" in place of "the improved model": "robust" only
if the combined CI excludes zero AND at least 3 of 4 blocks have Δ̂ < 0; otherwise "not robust". Both populations are
reported (sensitivity descriptive). All blend weights are reported.

**Configurations:** 5 trained recipes plus 1 baseline, on 4 blocks and the development split. Outputs are written to
`blocks_amendment1/<block>.json` and `results_amendment1.json`, and each block is committed and pushed when it finishes.
The section 1-8 results files are not modified.
