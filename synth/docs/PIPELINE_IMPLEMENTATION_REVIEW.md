# Review of the four adjustments and implementation status

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

**Subsequent stage:** train-only normalization and non-neural validation
baselines are now implemented. See the [baseline implementation review](BASELINE_IMPLEMENTATION_REVIEW.md)
for results and limitations. The remainder of this document records the earlier
steps 1–4 checkpoint.

The four adjustments are accepted. Steps **1–4** are implemented and verified;
the reviewed architecture stays at 16D. Normalization, baselines, neural models,
JEPA fitting and performance evaluation remain later stages.

## Critical assessment

1. **Keep 16D:** this is a sensible small starting point for seven targets and
   45 training contributors, not a theorem that 16 is optimal. Overlapping
   windows do not turn 50 athletes into thousands of independent subjects.
   Freeze H7, hidden size 16, shared dimension 16 and two attention heads for the
   primary experiment. Larger widths stay in the backlog.
2. **Treat thresholds as internal rules:** report per-variable effect sizes,
   equal-athlete errors, seed spread and athlete-cluster intervals before
   applying continuation thresholds. A 5% gain is not a scientific boundary;
   rank > 2 is a numerical screen, not proof of useful physiology. Correlated
   targets can support a useful low-rank representation. An underpowered or
   uncertain result should not become an overconfident success/failure claim.
3. **Keep matched cohort reporting:** inclusive and training-present manifests
   are retained. “Training present” means a source session report exists;
   it does not establish independently verified activity. The no-training-
   history subgroup is also reported. A wellness-only ablation removes input
   information on the same targets; it is not that subgroup.
4. **Run in stages:** first data/normalization and simple baselines, then the
   supervised backbone, then the frozen primary JEPA. Width/history/loss
   investigations require a documented validation failure and a small budget.
   Required concat comparison can follow the primary run without making a
   factorial grid. The final test is used once after choices are locked.

Two refinements make these recommendations operational:

- Count matching is a regression criterion, not proof of data correctness.
  Tests also check raw values, exact athlete/date keys, source multiplicity,
  missingness, causal reporting gaps, complete targets, every history position
  and boundary purging. Future-value perturbations must leave past rows and
  training-window contents unchanged when compared by stable forecast keys.
- **Strict wellness-only also neutralizes training-derived metadata:**
  `training_observed`, `training_seen` and `bounded_log_gap_training`. Retaining
  those fields while removing only the training token still reveals training
  information. Label that separate control “wellness + training availability.”
  Conversely, strict training-only neutralizes wellness-derived metadata.
  Common target keys and the six-slot metadata interface stay fixed.

## Implemented source and data contract

- [Native adapter](../synth_v0/soccermon.py): reads session JSON, all seven
  wellness matrices and supplied daily load for QA. Validates exact IDs,
  duplicate JSON/header/date keys, common calendar/roster and numeric scales.
  Retains source record order/multiplicity and explicit session zeros; invalid
  values are recorded in quarantine. Hashes every consumed source before/after
  loading and fails if a source changes during the read.
- [Calendar/window pipeline](../synth_v0/calendar_pipeline.py): builds raw
  daily rows from first report evidence through export end. Missing training
  summaries remain NaN with false validity bits. Partial totals remain in QA
  columns, outside the three complete training values. Six daily metadata
  fields remain available when tokens are absent. No guessed rest days,
  pre-start padding or last-seven-observation windows.
- [Preparation CLI](../prepare_soccermon.py): emits source, daily and forecast
  manifests, cohort/fold counts, discrepancies, quarantine, configuration,
  runtime versions and source/code/output hashes. H7 and split dates are fixed
  for this stage; optional audit comparison verifies both cohorts.
- [Tests](../tests/test_calendar_pipeline.py): 20 tests executed, including
  three regressions against the actual local export and independent audit.
  Tests use unittest with NumPy/pandas; neural training libraries are not
  required for these data checks.

The new pipeline is separate from the legacy 5/15-dimensional 64D runner.
Its contract explicitly marks legacy compatibility false. Legacy CSV loaders
reject these marked artifacts rather than silently reinterpreting them with
the old rest/padding policy. The existing neural source was not changed.
README distinguishes this verified stage from the old prototype.

## Verified H7 results

| Cohort | Train | Validation | Test |
| --- | --- | --- | --- |
| Inclusive: some usable past wellness |11,775|2,607|1,671|
| Inclusive + training report in history |11,635|2,523|1,591|
| Inclusive + no training report in history |140|84|80|

Inclusive contributors: 45 / 47 / 45. Training-present contributors: 45 / 46 / 42.
No-training-history windows make up 1.19% / 3.22% / 4.79% of those split cohorts;
the two principal cohorts mostly overlap, but their distinction still matters
for claims about training's incremental value.

Train targets end 2021-06-30. Validation targets start 2021-07-08 after purging
July 1–7; test starts 2021-10-08 after purging October 1–7. Every admitted
validation/test input lies inside its corresponding temporal block. The five
athlete folds reproduce the earlier frozen ID manifest and intersect ID
membership with these same temporal labels. Future scaler fit masks contain
unique training-period rows and, for a fold, training IDs only.

Source regressions preserve 16,265 session records, 14,197 reported session
days, 17,008 usable wellness days, 16,931 complete reports, 77 partial reports,
76 excess identical session tuples, and 110 supplied-load discrepancies.
No local values are quarantined. The artifact calendar extends to export end,
so its row count can exceed first-to-last-observation spans; those trailing
unknown rows create no target windows without observed wellness.

Full review artifacts are in analysis/pipeline_h7 (`../analysis/pipeline_h7/`).
Read cohort_counts.csv (`../analysis/pipeline_h7/cohort_counts.csv`),
window_manifest.csv (`../analysis/pipeline_h7/window_manifest.csv`),
pipeline_contract.json (`../analysis/pipeline_h7/pipeline_contract.json`), and
verification.json (`../analysis/pipeline_h7/verification.json`).

## Next bounded step

Implement training-only normalization on unique valid training-calendar rows,
with zero fill only after standardization and unchanged binary masks. Then
establish simple baselines and matched cohort metrics. Do not start the 16D
encoders until that data contract is connected and verified. This is consistent
with the suggestion's broader order: encoders become eligible after steps 1–4,
but normalization and baselines still precede neural implementation.
