# Train-only normalization and first non-neural validation experiment

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

The next stage is complete: train-only numerical transforms, matched-target
non-neural baselines, coverage, uncertainty and change diagnostics. The data
contract is now connected to deterministic forecasting references. The frozen
16D neural architecture is unchanged; supervised neural controls, JEPA and the
locked test remain later stages.

## What was implemented

- [Numerical transforms](../synth_v0/calendar_features.py) fit the
  three training values and seven wellness values on unique permitted calendar
  days. Missing raw values stay missing in the source table; inputs use zero
  after scaling with unchanged validity bits. Means and population SDs use
  valid observations only. SD below 1e-6 is replaced by 1 and reported. Every
  feature has an observation count/date range; fit IDs and the complete fit-row
  fingerprint are saved. Fold fits exclude validation/test IDs completely.
- [References](../synth_v0/calendar_baselines.py) include population
  and athlete train means, calendar-history persistence with explicit fallback,
  observed three-day/seven-day wellness means, and inverse-athlete-frequency
  ridge. Its intercept is unpenalized; physiological features are already
  standardized and flags are not standardized again. The six frozen penalties
  are 0.01, 0.1, 1, 10, 100 and 1000; each target uses validation equal-athlete
  MAE to select one. Predictions are not clipped.
- Ridge with both modalities, strict wellness-only ridge, and metadata-only
  ridge use identical train/validation keys. Strict wellness-only zeroes all
  training values/masks and training observed/seen/gap metadata. Metadata-only
  keeps the six daily reporting fields and removes numerical values and their
  feature masks. Cohort reports reuse the same inclusive-trained models.
- [Metrics](../synth_v0/calendar_metrics.py) report seven separate
  raw-unit MAEs/RMSEs, equal-athlete and sample-weighted standardized scores,
  paired whole-athlete intervals, and shared-calendar-week sensitivity. Equal-
  athlete RMSE means the average of per-athlete RMSEs. Aggregate skill is a ratio
  of the aggregate endpoint, rather than an average of per-variable ratios.
  Adjacent changes use actually observed yesterday values, with explicit
  support/exclusions and changed/unchanged strata. Undefined skill stays missing.
- [Development CLI](../run_calendar_baselines.py) verifies raw
  artifact hashes, gathers only train/validation targets, writes fitted models
  and keyed tensor packs, and verifies reloads. It rejects test targets and
  keeps temporal and athlete-fold output folders separate. Hashes are checked
  again after the run. No test tensors, predictions or scores are produced.

The primary fit contains 18,613 unique calendar days across 46 IDs before the
June 30, 2021 cutoff. There are 10,585 valid training-summary days and roughly
12,155–12,165 observed values per wellness variable. This is deliberately
different from 11,775 overlapping training windows contributed by 45 athletes.
Validation is July 8–September 30: 2,607 inclusive targets from 47 athletes,
2,523 training-present targets from 46 athletes, and 84 no-training-history
targets from 21 athletes. These subgroup estimates are not independent studies.

## First validation results

Primary score is the mean of seven per-variable equal-athlete MAEs divided by
their unique-day training SDs. Lower is better. These are validation results,
not final-test performance.

| Reference | Inclusive standardized MAE | MAE improvement over persistence |
| --- | ---: | ---: |
| Population mean | 0.7799 | -28.31% |
| Athlete train mean | 0.6288 | -3.46% |
| Persistence with fallback | 0.6078 | 0% |
| Three-day wellness average | 0.5921 | 2.57% |
| Seven-day wellness average | **0.5733** | **5.67%** |
| Ridge: training + wellness | 0.5805 | 4.49% |
| Ridge: strict wellness-only | 0.5859 | 3.59% |
| Ridge: reporting metadata only | 0.7692 | -26.56% |

The seven-day mean's improvement over persistence has a paired athlete 95%
interval of **3.27%–7.99%**; the calendar-week sensitivity gives **3.50%–7.61%**.
Ridge's 4.49% improvement has an athlete interval of **0.58%–8.14%**. Ridge is
1.25% worse than the seven-day mean on the primary point estimate, with a paired
skill interval **-4.49%–1.69%**. Thus the point estimate favors a simple mean;
the evidence does not establish a strict ordering between those two models.

Ridge has better secondary standardized equal-athlete RMSE: 0.7722 versus 0.7934
for the seven-day mean and 0.9685 for persistence. That does not change the
predeclared MAE endpoint. It illustrates why squared-error training and MAE
selection can rank predictors differently.

## Critical interpretation

**Training's incremental value is small in this experiment.** Adding training
inputs to ridge improves over strict wellness-only by 0.93% on the inclusive
cohort (athlete interval 0.22%–1.71%; week sensitivity 0.56%–1.40%). On the
training-present cohort it is 0.79%, with an athlete interval **-0.02%–1.58%**.
The no-training-history estimate is 1.95%, interval **-0.39%–4.91%**, from just
84 targets. This cannot be attributed to observed in-window training values:
the jointly fitted model and its earlier reporting-availability metadata differ.
These are model comparisons, not causal effects of exercise.

The original 2% modality continuation rule is not met by the primary ridge
comparison. That is a prompt to investigate measurement and timing with the
planned small supervised controls, not grounds to enlarge the representation
or to reject all future nonlinear models. Four targets select the strongest
tested ridge penalty in the both-modalities fit; retain the fixed set for this
stage and document this boundary rather than opening a new search.

**Adjacent-change correlation is especially easy to overinterpret.** Fixed
athlete train means score 0.6581 on the mean per-variable equal-athlete change
correlation, compared with 0.6224 for ridge and 0.5893 for the seven-day mean.
Subtracting the same yesterday value from truth and prediction can produce a
positive correlation even when tomorrow's level forecast is constant within
athlete. Population and athlete means therefore have identical within-athlete
change correlations despite different level errors. A synthetic invariant test
demonstrates this effect with independently varying yesterday/tomorrow values.

Ridge's change-correlation difference from the athlete-mean reference is
**-0.0357**, paired athlete interval **-0.0479 to -0.0229**. Per-variable support
ranges from 32 to 42 athletes, each with at least ten adjacent pairs and varying
true changes. No baseline here establishes the proposed dynamics gate. Keep
comparisons against both zero-change persistence and train means; positive
delta correlation alone cannot establish physiological tracking. Delta MAE
after subtracting yesterday remains level MAE on those same keys.

Strict complete-yesterday coverage is 2,296 / 2,607 (**88.07%**); per-variable
coverage is saved separately. Every primary validation window has an in-H7
reference for each variable in this export, so mean fallbacks are not exercised
there. Synthetic checks exercise missing-variable fallbacks. The unseen-ID
stratum contains only four athletes and should not support a broad transfer
claim. These scores also remain conditional on complete future reports.

All intervals use 1,000 paired replicates with seed 1729. They condition on the
fitted models and fixed training scales, are not adjusted for validation alpha
selection, and are exploratory. Weekly resampling is a sensitivity to shared
calendar effects, not a full crossed athlete/time uncertainty model. Ridge is
deterministic; bootstrap randomness is not a substitute for future neural seed
dispersion. No numerical continuation rule is a scientific truth.

## Verification and review artifacts

**39 tests passed**, including actual-export regressions, training-only fit
support, future-value perturbation invariance, fold exclusion, explicit zeros,
constant-feature handling, strict ablation metadata removal, direct weighted
ridge normal equations, correct equal-athlete scoring, paired bootstrap edge
cases, and rejection of test target gathering and tampered artifacts.

Primary CLI and one end-to-end frozen fold-0 protocol check passed. Fold 0 fits
7,228 training windows from 27 athletes and evaluates 564 validation windows
from 11 entirely held-out athletes; its athlete-mean reference correctly falls
back to the population mean. This verifies the implementation path. It is not
a completed five-fold scientific study; the remaining folds have not been run.

An [independent saved-artifact check](../tools/verify_baseline_artifacts.py)
also verifies every output/code hash, tensor/manifest forecast key, fold ID
separation and test exclusion. Its pandas calculation reproduces every saved
aggregate validation MAE within 2.3e-16 across the primary and fold-0 protocols;
the check results (`../analysis/baseline_artifact_verification.json`) are saved.

- Primary metrics (`../analysis/baselines_h7/validation_metrics.csv`)
- Paired athlete intervals (`../analysis/baselines_h7/paired_athlete_intervals.csv`)
- Calendar-week sensitivity (`../analysis/baselines_h7/paired_calendar_block_intervals.csv`)
- Change-correlation comparisons (`../analysis/baselines_h7/paired_change_correlation_intervals.csv`)
- Coverage (`../analysis/baselines_h7/coverage.csv`)
- Fit provenance (`../analysis/baselines_h7/normalization.json`)
- Protocol (`../analysis/baselines_h7/baseline_protocol.json`)
- Hashes and serialization verification (`../analysis/baselines_h7/verification.json`)
- [Tests](../tests/test_calendar_baselines.py)

Reproduce from the repository root using NumPy/pandas:

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines -v
python run_calendar_baselines.py --pipeline ../analysis/pipeline_h7 --out ../analysis/baselines_h7
python run_calendar_baselines.py --pipeline ../analysis/pipeline_h7 --out ../analysis/baselines_h7_fold00 --fold 0
```

## Next bounded stage

Implement the small supervised tabular and 16D GRU controls using these same
transforms, target keys, inverse-athlete weighting and validation endpoint.
Keep a strict wellness-only counterpart and the seven-day mean as references.
Then implement the frozen attention backbone and compare supervision before
JEPA. Do not widen the model, expand history/loss grids, change the primary
endpoint or evaluate the final test in response to these validation results.
