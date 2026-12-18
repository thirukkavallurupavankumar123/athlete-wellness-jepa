# Smallest defensible Synth Athlete V0 implementation plan

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

Approved refinement after review: freeze the 16D/H7 architecture; treat numerical
continuation thresholds as internal engineering rules and report effect sizes
and uncertainty first. Always report inclusive and training-present cohorts.
Strict wellness-only removes training tokens **and training-derived metadata**
on matched target keys. Ablations are a backlog, not a grid: baselines, then
supervised backbone, then JEPA. The raw data pipeline, train-only normalization
and non-neural validation baselines are now implemented; see
[PIPELINE_IMPLEMENTATION_REVIEW.md](PIPELINE_IMPLEMENTATION_REVIEW.md)
and [BASELINE_IMPLEMENTATION_REVIEW.md](BASELINE_IMPLEMENTATION_REVIEW.md).
The seven-day mean leads the primary validation point estimate, training's
increment to ridge is below 1%, and change correlations must be compared with
fixed train means. Supervised neural controls, JEPA and final-test evaluation
remain pending. Do not change the endpoint or open a larger tuning grid.

The original audit produced this plan; the new pipeline and non-neural references are now implemented, with no neural training or test evaluation. Read [DATA_AUDIT.md](DATA_AUDIT.md), [CODEBASE_AUDIT.md](CODEBASE_AUDIT.md) and [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) for the initial evidence and component-level reasoning. The primary task is retrospective end-of-day t forecasting of **next-day self-reported wellness**, not causal recovery simulation or demonstrated multi-sport physiology.

## A. Verified dataset facts

- Native subjective matrices: 50 stable IDs, 27 Team A +23 Team B, 731 calendar rows per matrix over2020–2021. Twelve roster IDs have no subjective reports in2020; all50 have reports in2021.
- 16,265 session records on14,197 days; 17,008 questionnaire days; 16,931 complete seven-variable targets and77 partial reports.
- 12,471 same-day training/wellness observations; 1,968 multi-session days. Duration0–190 min; RPE0–10. No missing session fields. Zero wellness values: none.
- Canonical sensors: 1,837 files, 1,010,791,580 rows,20 Team B athletes,138 dates between2020-06-01 and2020-12-13. No2021/Team A sensor files locally.
- Exact ID match:12 sensor/subjective athletes;1,072 matched sensor days;920 sensor+training,899 sensor+wellness,840 triple days. Only42 triple days have varying-positive HR.
- HR91.4777% zero;110 files with positive HR frozen at82; exported rows≈100Hz, timestamp increments0.1s,90% repeated adjacent timestamps. Numeric and timestamp checks covered every canonical row; signal change/GPS agreement checks sampled79 files.
- sRPE equals duration×RPE in every JSON record. Supplied daily load disagrees with summed session sRPE in110 cells; ACWR and strain are exact deterministic transforms of supplied inputs. Monotony/rolling conventions are not fully reproduced.
- 76 excess identical session tuples cannot be unambiguously deduplicated without event IDs/times. Primary source multiplicity remains as exported.
- H7 full-calendar candidates:16,670 complete targets;16,513 with some past wellness,16,200 with some training and wellness. Only1,579 have training and complete wellness on every history day.

Only the facts in this section are measured claims. Architecture/loss widths and go/no-go thresholds below are recommendations to be tested.

## B. Problems in the current implementation

| Rank | Problem | Required change |
| --- | --- | --- |
| Critical | 7,028 unreported days manufactured as present rest tokens | Replace rest_day_max_gap inference with observed/unknown semantics |
| Critical | No native JSON/wide-CSV adapter; unresolved source discrepancies | Version adapter and provenance; choose session JSON; keep supplied loads for QA |
| Critical | Cosine-only default allows collapsed target/prediction; no identity/change probes | Activate specified variance control and acceptance diagnostics; require scientific baselines |
| Critical | Athlete-disjoint training/scalers include all years, including dates after evaluation samples | Intersect ID folds with temporal cutoffs |
| Important | Encoder gap metadata disappears when modality absent | Separate always-visible daily metadata projection |
| Important | Fixed two-token backbone and64D/~81k trainable parameters | Encoder registry, variable K fusion and16D/~5.6k primary model |
| Important | Purge can differ from history; early padded histories obscure eligibility | Assert purge≥H; require H calendar positions since first source evidence |
| Important | Partial-target option is not supported by losses/probes/metrics | Keep complete targets primary; disable option until masked training/evaluation exists |
| Important | Probe/optimization favors frequent reporters; required baselines/probes missing | Equal-athlete selection/sampling; add tabular baseline, delta/identity probes and intervals |
| Important | No saved best checkpoint; reported final diagnostics may be stale | Save/restore full best run state and recompute diagnostics on selected checkpoint |
| Minor | Batch-one variance NaNs, invalid configs, empty splits, misleading erank edge case | Add meaningful invariant tests and guards |
| Minor | Hard-coded old audit roots and unpinned environment | Root-relative analysis, source/environment manifests |

## C. Final V0 architecture: tensor flow

```text
training features             [B,H,6]    -> TrainingEncoder -> [B,H,16]
wellness features             [B,H,14]   -> WellnessEncoder -> [B,H,16]
daily metadata                [B,H,6]    -> Linear6→16
registry produces token set   [B*H,K,16] + keyed embeddings16
presence mask                 [B*H,K] bool
learned common query          [B*H,1,16]
one cross-attention block     -> daily states [B,H,16]
GRU16→16 (1 layer)            -> h [B,16]
predictor16→16→16             -> predicted future wellness latent [B,16]

future wellness input         [B,14]
frozen EMA WellnessEncoder    -> stopgrad target [B,16]
latent alignment + online variance loss
frozen train-fitted ridge probe(h or predicted latent) -> seven raw wellness estimates
```

Primary H=7 calendar days, forecast horizon1 day. K=2 for V0 but fusion accepts any registered K. Athlete IDs/team never enter neural inputs. A modality's encoder can change internally without changing fusion/temporal dimensions.

## D. Exact feature definitions

Preserve full source IDs and explicit ISO dates. Parse source dates strictly `%d.%m.%Y`. Version every aggregate definition.

Training input6, in this order:

1. `session_count_z`: count JSON records for this athlete-date, retaining multiplicity.
2. `reported_duration_min_z`: sum valid reported duration; absent records are unknown, not0 exposure.
3. `duration_weighted_rpe_z`: sum(valid duration×RPE)/sum(valid duration) over records with both values valid. If sum duration=0 but RPE exists, use arithmetic mean reported RPE and flag zero-duration status in QA. If no valid RPE, value missing.
4. `session_count_valid`:0/1,1 when report records exist (or a future explicit rest report).
5. `duration_valid`:0/1; in future partial-record data require all counted records' duration valid to call the total complete.
6. `rpe_valid`:0/1; in future partial-record data require all positive-duration contributions to have valid RPE; preserve partial totals in QA but do not present them as complete exposure.

Wellness input14: standardized readiness/fatigue/sleep_duration/sleep_quality/stress/soreness/mood, then the seven corresponding observed bits in the same order. Values are raw questionnaire units before scaling; no reverse-scoring, hidden clipping or scale remapping. Target receives the same14 fields, with all seven bits1 in the primary cohort.

Daily metadata6: training_observed, wellness_observed, training_seen, wellness_seen, bounded_log_gap_training, bounded_log_gap_wellness. Observed means any report currently exists; seen means at least one report at or before this day. Gap=days since most recent report≤day, capped28; never-seen gap28 with seen0. Bounded gap=`log1p(gap)/log1p(28)`. Bits remain binary.

Do not input sRPE/daily_load/weekly_load/ATL/CTL/ACWR/monotony/strain together. Session-derived aggregates are primary; supplied values remain QA evidence. Explicit local session zeros remain observed and are flagged. Wellness readiness must follow the documented1–10 range; the five ordinal items1–5; sleep hours0–24 with observed extremes preserved. Out-of-instrument values are quarantined and counted, never silently recoded. Numeric zero is not the missing-value marker.

## E. Exact window algorithm

1. Build an immutable long record layer from JSON and all seven wide wellness matrices. Check shared IDs/date rows and reject conflicting duplicate wellness keys. Do not average conflicts automatically.
2. Aggregate sessions using section D; align questionnaire cells by exact athlete/date; produce daily source flags/masks and QA columns.
3. For each athlete define `first_evidence` as first observed session or any wellness report. Construct every calendar date from that point through the export's last date. This is a computational start, not inferred enrollment or first training day.
4. For each complete wellness day u, require `u-H >= first_evidence`. History dates are explicitly `u-H … u-1`; no observed-row compression and no pre-start padding.
5. Primary eligibility: at least one wellness report in history. Training may be fully missing. Secondary training+wellness subset requires at least one actual session-report day as well. Keep partial past wellness using masks.
6. Assign split by target u and purge rules below. Apply splits before fitting feature statistics. Persist each window's athlete_id, target_date, exact history dates and modality counts.
7. Fit transformations once on unique permitted training-day rows. Gather `[N,H,6]`, `[N,H,14]`, meta `[N,H,6]`, presence booleans and target `[N,14]`; retain raw target/history for metrics/baselines.

Reject windows with incomplete future wellness in primary training/evaluation. They remain in the coverage report, not imputed target labels. No future target mask or future reporting gap enters the online context. Compare history lengths on both their natural eligible cohorts and a common target set after H28 availability; do not confuse changing target cohorts with memory-length effects.

## F. Exact missingness and normalization algorithm

Fit mean/std for the three training summaries on valid observed training days, and each wellness variable on observed training days; use unique daily rows rather than overlapping-window copies. Never include validation/test athletes' data in held-out-fold fitting. Store fit IDs/date cutoff/counts/hash. Constant sd<1e-6 becomes1 and is reported.

For each numerical value: if valid, output `(value−train_mean)/train_sd`; otherwise output0 and mask0. For a modality with no report: mask its token from attention and fill its numerical array0. Metadata is still computed from earlier observed records. No mean imputation is performed in raw physiological units, no future ffill/backfill, and masks are not standardized. Metadata gap scaling is the fixed transform in section D, independent of physiological train statistics.

Both absent: `LN16(EMPTY_DAY16+Linear6→16(meta))`; advance GRU one step. One present: attend only to that token; both present: attend to both. All-empty rows must never enter an all-masked softmax. Missingness controls are not decoded into physiological target labels. Raw numeric0 with mask1 follows normal scaling.

No local observation explicitly proves a rest day. Leave no-session-report days unknown. If another source later supplies explicit rest status, represent it with observed training token, count/duration0 and RPE missing; revise/version that source adapter rather than heuristically relabeling this export.

## G. Exact splits and purge

Primary target dates:

- Train: eligible targets2020-01-01–2021-06-30 (earliest actual H7 primary target2020-01-16).
- Purge validation targets2021-07-01–2021-07-07; validation2021-07-08–2021-09-30.
- Purge test targets2021-10-01–2021-10-07; test2021-10-08–2021-12-31.

| split | targets | athletes | teamA_targets | teamB_targets | first_target | last_target |
| --- | --- | --- | --- | --- | --- | --- |
| train | 11775 | 45 | 7414 | 4361 | 2020-01-16 | 2021-06-30 |
| val | 2607 | 47 | 1763 | 844 | 2021-07-08 | 2021-09-30 |
| test | 1671 | 45 | 1301 | 370 | 2021-10-08 | 2021-12-31 |

There are45 training,47 validation and45 test contributors, not50 in every split. Report known-training-athlete and newly appearing athlete metrics separately. The training+wellness sensitivity cohort has11,635/2,523/1,591 windows. These are audit counts, not trained results.

For any H, purge the first **H** target dates in validation/test: earliest admitted target is split start+H. Assert `history.min >= split_start`, no overlap of any input/target day with the previous block, and no recurrent state carried between windows or splits. For the H sweep either use H-specific purge or use the stricter common28-day purge for all matched comparisons. Store both protocols separately; never silently reuse purge7 for H28.

Secondary athlete-held-out protocol: five team-stratified folds with the exact IDs in secondary_fold_manifest.json (`../analysis/current_audit/secondary_fold_manifest.json`). IDs are deterministically sorted by SHA256 of `synth-v0-heldout-0|full_id`, allocated round-robin within each team. For fold k, test IDs=fold k, validation IDs=fold(k+1)%5, train IDs=other folds. **Intersect** each ID set with its corresponding primary temporal period above. Train/scalers/probes only use training IDs up to2021-06-30. Held-out athletes' past history at inference is allowed, but no parameters/prototypes are fit from it. Unknown athlete means fall back to training population mean. Report actual per-fold sample support; five folds are not five independent populations.

## H. Exact model components and scalable interface

| Component | Layers | Parameters |
| --- | --- | --- |
| TrainingEncoder | Linear6→16, GELU, LN16, Dropout.1, Linear16→16 |416|
| WellnessEncoder | Linear14→16, GELU, LN16, Dropout.1, Linear16→16 |544|
| Fusion | Learned query16, modality embedding16/key, empty16, MHA16/2 heads; FFN16→32→16; four LN16 |2,352 at K2|
| Daily metadata | Linear6→16 |112|
| Temporal | GRU16→16,1 layer, batch_first |1,632|
| Predictor | Linear16→16, GELU, LN16, Dropout.1, Linear16→16 |576|
| Total online / frozen target | EMA is exact WellnessEncoder copy |5,632 /544|

Attention/FFN use residuals and dropout.1. Query and key/value are pre-normalized separately; FFN is pre-normalized; final LN acts after adding metadata. Every LN is across last hidden dimension16 (FFN internal width32, no additional LN32). See ARCHITECTURE_REVIEW for exact equations. No BatchNorm, transformer temporal stack or personalized ID embeddings.

Use `ModuleDict` encoder registry, stable name→embedding mapping, and `forward(modalities, availability, daily_metadata)`. Each encoder adapts its own raw payload and projects to d_model16. Collate pads registry token slots/masks; modality order cannot change identity. The registry needs only training/wellness implementations now, plus an interface test with a dummy third modality. Do not add unneeded MiniLM/video dependencies.

Concat ablation: masked16D tokens +presence2 +metadata6=40→32→16 MLP with GELU, LN32, dropout.1, output LN16 and equivalent empty policy. Report its smaller/different parameter count, and optionally capacity-match it to attention. Temporal model always receives16D daily states.

## I. JEPA training procedure

1. Initialize online encoders/fusion/GRU/predictor. Deepcopy WellnessEncoder into target. Target `requires_grad=False`, eval mode, excluded from optimizer. Assert initial exact equality and target gradients None.
2. Train minibatches selected by athlete uniformly then an eligible training window uniformly (or equivalent inverse-athlete-frequency weights). Use batch128; sample training windows only. This minibatch shuffle does not change temporal splits.
3. Online context is past days only. Compute predictor `[B,16]`. Future training-split observation goes to EMA under no_grad to form target `[B,16]`.
4. Use cosine alignment +normalized variance penalties on prediction and on the **online** wellness encoder evaluated on future training observations. Each variance penalty is `mean(relu(0.5/sqrt(16)−sqrt(var(normalize(z),correction=0)+1e-4)))`; coefficients1 initially. Regularization future inputs do not enter the forecasting context. Reject near-zero norms/nonfinite values. Frozen EMA never receives optimizer gradients.
5. AdamW lr1e-3, weight decay1e-4, gradient clipping1.0. Backprop/optimizer step, then parameter EMA `.99*target+.01*online`; copy current encoder buffers if any. Keep target dropout off after every `.train()` call.
6. Start max100 epochs; evaluate every5, patience6 evaluations. Seeds0,1,2. Save config, source hashes, RNG state, online/EMA/optimizer states and selected epoch; restore best checkpoint.
7. Select checkpoint by **equal-athlete standardized per-variable validation MAE averaged over seven items** from a frozen ridge probe on predicted latent. Probe fits training representations/labels only; tune per-variable alpha in0.01/0.1/1/10/100/1000 on validation. Probe h as a secondary representation. Do not select using latent alignment loss or test performance.
8. Recompute h/pred/target collapse diagnostics on selected checkpoint, then perform the one locked test evaluation. No test-based change of history/width/loss.

Use the same declared validation endpoint for supervised models. Variance coefficient0 and0.1 are limited ablations, not an open-ended search. EMA.99→.999 schedule is optional after primary works. Covariance regularization is **off** initially: correlated seven-variable physiology does not require16 isotropic axes. Monitor rank/covariance and compare a small penalty only if justified by validation. Falling loss is never a pass criterion.

## J. Exact baseline set

1. Training-only per-athlete mean; unseen IDs use training population mean.
2. Strict yesterday=tomorrow where yesterday is observed; alongside explicit fallback persistence: yesterday→last observed in calendar history→train athlete mean→population mean. Report strict per-variable/joint coverage and staleness.
3. Three-calendar-day observed wellness average and seven-calendar-day observed average, each with explicit LOCF/mean fallback. Fetch those full named histories independently of a candidate model's shorter H; do not label a one-day average “7d.”
4. Ridge on flattened raw standardized daily values/masks and metadata; per-variable alpha tuned on validation; training rows weighted inversely by athlete sample count. Numeric physiological features standardized, flags remain binary.
5. Small supervised tabular MLP: flatten H×(6+14+6)=182 inputs at H7; Linear182→16, GELU, LN16, dropout.1, Linear16→7. Train standardized target MSE; same validation selection/seed budget.
6. Compact supervised GRU:26 daily inputs→GRU16,1 layer→dropout.1→Linear16→7.
7. Supervised attention backbone: identical two encoders/metadata/fusion/GRU; head16→16→7. This isolates the JEPA objective from backbone utility.
8. JEPA attention and JEPA concat, each with frozen ridge probes on h and predicted latent.

All models score exactly the same target keys for a comparison. Always include a wellness-only control; apparent gains over means are insufficient if persistence/strong supervised models win.

## K. Evaluation and probes

Report seven separate raw-unit MAE/RMSE values, plus standardized aggregates using train SD. Primary score is mean over variables of equal-athlete MAE/trainSD. Equal-athlete MAE is mean of per-athlete MAEs; equal-athlete RMSE is mean of per-athlete RMSEs (state this convention). Show sample-weighted values as secondary. Skill=`1−model_error/reference_error`; report MAE and RMSE skill over the exact same persistence cohort, with zero-denominator handling.

Use paired athlete-cluster bootstrap1,000 replicates for score differences/skills, resampling whole athlete trajectories. Report seed dispersion separately; repeated windows and seeds are not independent observations. Add a calendar-block sensitivity for shared team/date effects. Describe small athlete numbers and wide intervals rather than converting billions of sensor rows into statistical sample size.

For exact adjacent observed wellness pairs, define true change `y_u−y_(u−1)` and predicted change `prediction_u−y_(u−1)`. Report change correlation, direction/balanced accuracy, MAE/RMSE on true nonzero-change days and a separate unchanged-day stratum. Delta MAE after subtracting the same yesterday equals level MAE; do not present it as independent evidence. For longer reporting gaps, score last-observed-reference changes separately by gap1/2–3/4–7/>7 days.

For change correlation, require at least10 adjacent pairs and varying true changes per athlete. A constant predicted change is assigned0 correlation; report exclusions and support. This makes the zero-change persistence reference explicit instead of leaving its correlation undefined.

JEPA diagnostics: L2 norm distributions, per-coordinate std/normalized std ratio, centered covariance spectrum, documented effective rank and mean pairwise cosine for **h, predictions and target**. Report target variability on actual distinct observations, not repeated-window copies alone. A numerical constant is rank0; fix the existing erank1 edge case. Useful low-dimensional representations need not have rank16.

Frozen probes: per-variable raw wellness prediction from h/pred; train-mean-demeaned labels using only train athlete means (population fallback for unseen IDs); adjacent-change probes on the strict adjacent cohort; identity classification with class-balanced accuracy and majority/chance reference on known training IDs across chronological blocks. No held-out true athlete means are fit. A high identity score is a shortcut diagnostic, not a success metric. Compare raw wellness-history features as an identity reference.

Stratify by team, known/unseen athlete, training availability, wellness completeness/gap and season/time block. Primary targets are observed complete reports, so conclusions are conditional on reporting; no error is estimable for unreported wellness without new labels. Missingness-only model/metadata probe is a useful negative control.

## L. Required ablations

- Training only, wellness only, training+wellness: identical target keys; remove unavailable modality tokens while keeping the common calendar/metadata contract.
- Concat versus cross-attention, identical feature definitions and protocol; report parameters.
- No time-gap metadata: remove gaps/seen flags but retain observed availability bits; document reduced metadata width.
- H1/3/7/14/21/28 with matching purge and common-target comparisons; also publish each natural cohort count.
- Compact supervised GRU and supervised same-backbone versus JEPA.
- Encoder hidden16 versus32 (64 only if smaller versions underfit), common d_model16.
- Variance weight0/0.1/1; optional EMA schedule and limited covariance study after diagnostics.
- Session duplicate-preserving versus explicit exact-tuple deduplication sensitivity; label changes in count/load.
- Inclusive primary cohort versus training+wellness-report subset; strict complete histories as compliance sensitivity only.
- Reporting-metadata-only negative control; within-athlete demeaned/identity diagnostics.

Do not run every combination as a factorial search. Primary model and baselines first, then targeted validation ablations addressing observed failure modes. Lock the final test before selecting among these.

## M. Sensor roadmap

1. Fix units and quality semantics; segment recordings with actual time gaps and motion rather than treating a file as a certified session. Zero HR and frozen82 are invalid physiology. Keep stationary speed0 unless joint evidence indicates sensor failure. Coordinate sentinel rows are masked; motion channels can remain usable on the same rows.
2. Compute compact file/day summaries: observed recording duration, valid speed mean/quantiles and integrated distance after time handling, acceleration/gyro magnitude RMS/quantiles, quality fractions, valid-HR summaries only when variation/quality supports them. Do not sum speed over100Hz rows as if each GPS fix were independent; reconstruct dt. Version thresholds/units before choosing fixed sensor input_dim.
3. Baseline summary MLP→16; compare compact CNN/TCN→16 on short acceleration/gyro windows only after row timing and repeated timestamps are handled. Standalone encoder pretraining uses permitted training dates and athlete/session-separated windows; no random overlapping raw-window split.
4. Integrate paired12-athlete subset through registry; jointly fine-tune paired training/wellness/sensor tokens using the wellness target. Equal16D output alone is not semantic alignment.
5. Compare two versus three modalities on the same sensor-eligible target keys, with identical quality filtering. Compare summary encoder versus temporal sensor encoder; require improvement over two-modal baseline, not merely joint training loss reduction.

**Separate 2020 pilot protocol:** training target period2020-06-08–2020-08-31; purge Sep1–7; validationSep8–30; purge Oct1–7; testOct8–Dec13. Require at least one usable sensor recording in the prior7days and a complete wellness target; report recomputed cohort counts before implementation. Paired sensor target support may be small. Pretrain/fine-tune only with dates≤Aug31 in this study. Do not initialize from a V0 trained throughJune2021 and then claim a prospective2020 sensor test: that would introduce future training information. This pilot cannot establish2021 sensor transfer because that local data is absent.

## N. Numbered implementation order

1. Add source manifests/native adapters and exact ID/date/schema validation. Freeze source policies for zeros, multiplicity and supplied-load discrepancies.
2. Build causal daily tables with observed/seen flags, feature masks and gaps; remove guessed rest days. Add regressions using actual small native-export slices and deliberately contradictory/missing records.
3. Implement explicit calendar target/history manifests, no pre-start padding, purge assertions and temporal+ID fold intersection. Reproduce this audit's H7 primary counts11,775/2,607/1,671.
4. Implement train-only transformations and save fit provenance. Test future-data perturbations cannot change any train-fitted artifact.
5. Complete mandatory baselines and raw-unit/equal-athlete/delta metrics, clustered intervals and strict-versus-fallback coverage.
6. Implement registry/metadata/fusion16D interface. Test zero/one/two/three available modalities, order-invariant identity tags, all-empty finite gradients and fixed daily-state width.
7. Add compact supervised GRU/tabular/backbone controls. Verify shapes, NaN handling and training-only label paths with tiny synthetic fixtures.
8. Implement reviewed JEPA16D loss/EMA/regularization; run forward/backward assertions for nonzero online gradients and no target gradients. Validate EMA initialization/update and target eval mode.
9. Add best-checkpoint saving, source/environment/RNG provenance, selected-checkpoint collapse diagnostics and frozen probes.
10. Run the first scientific experiment below using validation for decisions; final test once after protocol lock. Evaluate H/feature/fusion changes without silently changing target keys.
11. Apply go/no-go gates. Only then prepare the separate sensor pilot and collect/download missing objective years if a broader sensor claim is needed.

## O. Go / no-go criteria and first experiment

These thresholds are predeclared decision rules, not measured results.

- **Data gate:** native adapter reproduces source counts/overlap and chosen window counts; transformations are causal; input/target dates do not cross purged boundaries; source discrepancies and duplicate sensitivity are visible. Required neural shape/mask/gradient tests pass in a documented environment. No automatic skip may count as a neural test pass.
- **Utility gate:** selected primary model improves test equal-athlete standardized MAE over persistence by at least5%, paired athlete-cluster95% interval for aggregate improvement above0, with positive raw-variable MAE skill on at least4/7 items and no more than5% deterioration on any remaining item. Report seed spread and known/unseen strata. Also report RMSE/change metrics; do not swap endpoint because MAE failed.
- **Dynamics gate:** primary change endpoint is equal-athlete Pearson correlation of adjacent-day changes. Require correlation>=0.05 and the paired athlete-cluster95% interval for improvement over both zero-change persistence and the train-mean predictor above0. True-change-day RMSE must be no more than2% worse than the compact supervised GRU. Within-athlete results cannot be explained solely by identity classification or unchanged days. Identity accuracy alone is never a gate pass.
- **JEPA gate:** h/pred/target have finite nonzero norms and do not collapse (normalized mean-std ratio>0.1 and centered effective rank>2 as numerical screening, not proof of utility). Frozen probes must at least match compact supervised GRU aggregate MAE within2% and pass the utility/dynamics gates. If supervision wins clearly, retain the scalable backbone but do not claim JEPA helped; use the supervised baseline for the next study.
- **Modality gate:** training+wellness improves over wellness-only by at least2% validation equal-athlete aggregate MAE on matched targets, with the direction stable across seeds. If it fails, investigate whether reported exposure supplies usable incremental information before widening the model.
- **Sensor gate:** proceed to a bounded2020 integration study only after data/utility/dynamics gates and a reliable two-modal reference. Advancing the **JEPA** sensor branch additionally requires its JEPA gate. Lack of local2021 sensors prohibits a two-year sensor result regardless of V0 performance. A negative V0 result is a reason to revisit targets/measurement/timing, not automatically add CNN capacity.

**First experiment after implementation:** one locked forward-time protocol on the seven-day inclusive cohort, comparing means/persistence/rolling/ridge/small tabular model, compact supervised GRU and same-backbone supervision, then JEPA attention versus concat with seeds0/1/2 and frozen probes. Start decisions on validation; assess whether training adds value to wellness-only forecasts and whether JEPA retains within-athlete change information. Evaluate the final selected configuration once on Oct8–Dec31,2021. Keep full model predictions/target keys, coverage, baseline skill and collapse/identity diagnostics. No large model, raw sensor CNN, future RPE target or multi-sport claim belongs in this first experiment.
