# Supervised tabular MLP implementation and validation review

Implemented only the specified supervised tabular MLP and its strict wellness-
only counterpart. All six seed/variant runs finished, restored their best
checkpoints and reproduced their validation predictions exactly. There is a
small point-estimate advantage over ridge, but no convincing evidence that this
nonlinear model improves on the seven-day wellness mean or that training adds
a reliable incremental benefit. No final test was evaluated. Work stops here.

## Scope and frozen protocol

The [model](../synth_v0/supervised_mlp.py) is exactly:

```text
[B,7,26] -> flatten [B,182]
Linear(182,16) -> GELU -> LayerNorm(16) -> Dropout(0.1) -> Linear(16,7)
```

Both variants have **3,079 trainable parameters**: first linear 2,928, LayerNorm
32, output linear 119. Wellness-only retains the same declared architecture;
weights connected to zeroed inputs cannot supply training information.

The [data loader](../synth_v0/mlp_data.py) reuses the verified H7
train/validation packs and saved train-only normalization without refitting.
It checks input hashes, fixed protocol dates/purge, source manifests, exact
forecast-key order, target normalization and finite tensor shapes. The raw
manifest is read for split/key verification; only train/validation tensor packs
are loaded as model data. Test/purged/out split requests and arbitrary filenames
are rejected before file access. A substituted test key in either a manifest
or tensor pack is rejected even if its local file hash has been updated.

There are 11,775 training windows from 45 athletes and 2,607 validation windows
from 47 athletes. Histories contain 6 training values/masks, 14 wellness
values/masks, and 6 metadata fields per calendar day, oldest to newest. IDs and
team labels are not model inputs. Targets are the seven standardized next-day
wellness variables, in readiness/fatigue/sleep duration/sleep quality/stress/
soreness/mood order. All labels used to update parameters belong to training.

Training uses AdamW, learning rate 1e-3, weight decay 1e-4, gradient clipping 1.0,
batch size 128 and standardized-target MSE. Each row receives weight
`N/(A*n_athlete)` (mean weight 1). Uniform shuffling without replacement and
arithmetic batch means retain the inverse-athlete objective; weights are not
renormalized within batches. Validation is unweighted across windows within
athlete, then equally weighted across athletes and averaged across seven items.

The bounded stopping policy, fixed before looking at results, is 100 maximum
epochs, evaluation every epoch and patience 15 without a strictly lower
primary validation MAE. The checkpoint is selected exclusively by that MAE.
Seeds 0, 1 and 2 run on deterministic CPU PyTorch 2.8.0+cpu with one thread.
Each pair starts with the same initialization, dropout seed and shuffled batch
order. Each best checkpoint saves model/optimizer state, epoch, score, training
configuration, data fingerprint and Torch/batch RNG states. Checkpoints are
loaded with `weights_only=True`. Predictions are not clipped or rounded.

For **strict wellness-only**, all six training values/validity masks are zero,
as are metadata `training_observed`, `training_seen` and the bounded training
gap. These are daily positions 0–5 and 20/22/24 in the 26-wide input. Wellness
inputs and wellness metadata are retained. No separate training-presence array,
training cohort indicator or identity is passed to the network. Arbitrary
training-value/mask/availability/gap perturbations leave strict inputs and
predictions unchanged. Both variants use exactly the same train and validation
keys; cohort reports reuse those fitted inclusive models.

## Tests and independent verification

**53 tests passed, with no skips**: the existing 39 data/baseline checks plus
14 MLP checks. These cover [B,182] input, [B,7] output, exact architecture and
parameter count, finite outputs/gradients, nonfinite-input rejection, balanced
loss arithmetic, deterministic repeated training, strict metadata removal,
validation-key alignment, forbidden test loading, tampered keys, early stopping,
six-result export and checkpoint reloads. The end-to-end test uses a one-epoch
fixture budget; the reported scientific runs use the fixed 100-epoch cap.

The [independent artifact verifier](../tools/verify_mlp_artifacts.py)
checks output/code hashes, exact six-checkpoint prediction reloads, selected
epochs against minimum validation history, patience, manifests, raw prediction
CSVs, and seed means/sample SDs. Its pandas calculation reproduces all saved
aggregate MAEs within **2.23e-16**. Exact reload uses the same inference batch
size; changing CPU batch shapes can introduce tiny float32 rounding differences
and is separately tested with a numerical tolerance. All six actual reloads
were exact. Verification is saved with the results.

## Primary validation scores

The endpoint is mean seven-variable equal-athlete standardized MAE. Lower is
better. SD is sample SD across the three seeds (`ddof=1`), not uncertainty over
athletes. These are individual model scores, not an ensemble forecast.

| Seed | Training + wellness | Best epoch / epochs run | Strict wellness-only | Best epoch / epochs run |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.577907 | 13 / 28 | 0.584438 | 12 / 27 |
| 1 | 0.576548 | 7 / 22 | 0.580389 | 25 / 40 |
| 2 | 0.579437 | 9 / 24 | 0.582977 | 19 / 34 |
| **Mean ± SD** | **0.577964 ± 0.001445** | | **0.582601 ± 0.002050** | |

All six runs stopped by patience before the epoch cap. The checkpoints above
were restored before any reported predictions or metrics were produced.

| Comparison reference | Reference MAE | Training + wellness MLP improvement | Strict wellness-only MLP improvement |
| --- | ---: | ---: | ---: |
| Persistence | 0.607782 | 4.91% | 4.14% |
| Seven-day wellness mean | **0.573332** | **-0.81%** | **-1.62%** |
| Ridge training + wellness | 0.580501 | 0.44% | -0.36% |
| Ridge wellness-only | 0.585946 | 1.36% | 0.57% |

Negative improvement means higher error. Exact saved reference forecasts are
aligned on the existing validation keys; the user's four-decimal baselines
are rounded versions of these values. Every MLP seed is worse than the
seven-day mean on the primary endpoint.

## Raw-unit validation errors

These are **equal-athlete raw-unit MAE and RMSE, averaged across individual
seed scores**, not errors from averaged predictions. RMSE is the mean of each
athlete's RMSE. Sleep duration is in hours; other values are questionnaire
units. Sample-weighted raw errors, every seed, seed SD and both availability
subgroups are also saved in the metric CSVs.

| Variable | Training + wellness MAE | Training + wellness RMSE | Wellness-only MAE | Wellness-only RMSE |
| --- | ---: | ---: | ---: | ---: |
| Readiness | 0.8021 | 1.0645 | 0.8245 | 1.0830 |
| Fatigue | 0.3890 | 0.5048 | 0.3946 | 0.5142 |
| Sleep duration (hours) | 0.7190 | 1.0082 | 0.7180 | 1.0076 |
| Sleep quality | 0.4684 | 0.6188 | 0.4669 | 0.6169 |
| Stress | 0.2296 | 0.3303 | 0.2242 | 0.3271 |
| Soreness | 0.4445 | 0.5518 | 0.4601 | 0.5613 |
| Mood | 0.2727 | 0.3771 | 0.2714 | 0.3738 |

## Critical assessment

**Does training add incremental value?** The point estimate improves in each
paired seed: 1.12%, 0.66% and 0.61%. The mean-score improvement is **0.80%**;
the paired whole-athlete 95% interval is **-0.05% to 1.71%**, so it includes no
benefit. The training-present subgroup gives 0.84% (**-0.06% to 1.71%**), while
the no-training-history subgroup gives 0.02% (**-3.88% to 3.42%**) on 84 windows
from 21 athletes. The latter is particularly imprecise. Readiness, fatigue and
soreness benefit at the point-estimate level; sleep duration, sleep quality,
stress and mood do not. These are predictive input-set comparisons, not causal
effects of exercise. The result does not establish a reliable training benefit
or satisfy the earlier 2% engineering continuation criterion.

**Does simple nonlinear modeling help?** Training + wellness MLP improves over
matched ridge by **0.44%**, paired athlete interval **-1.27% to 2.27%**. Strict
wellness-only improves over its corresponding ridge by **0.57%**, interval
**-1.20% to 2.31%**. Both comparisons include zero and deterioration. Against
the stronger seven-day mean, the training + wellness MLP is **0.81% worse**;
its skill interval is **-4.13% to 1.71%**. Strict wellness-only is **1.62% worse**,
interval **-4.50% to 0.72%**. There is no convincing primary-endpoint evidence
here that this nonlinear model adds value. It beats persistence (training +
wellness 4.91%, interval 1.15%–8.48%), but that weaker comparison cannot override
the seven-day mean. Neither is a result about unseen-configuration capacity.

Intervals use 1,000 paired athlete-cluster draws, bootstrap seed 1729. For the
seed-mean comparison, errors are first averaged over the three fitted models
within athlete and then resampled; seeds and overlapping windows are never
treated as independent subjects. These intervals condition on the selected
checkpoints and fixed training normalization; they are exploratory validation
intervals, not adjusted for checkpoint selection and not final-test claims.
The sample is small, shared team/date effects are possible, and outcomes remain
conditional on complete future reporting. We keep MAE as the primary endpoint
and do not change width, history, objective or stopping settings after seeing
these results.

## Saved outputs and reproduction

All results are under analysis/supervised_mlp_h7 (`../analysis/supervised_mlp_h7/`):

- Per-seed scores (`../analysis/supervised_mlp_h7/seed_scores.csv`)
- Seed mean/SD (`../analysis/supervised_mlp_h7/aggregate_seed_summary.csv`)
- Raw-unit means/SDs (`../analysis/supervised_mlp_h7/raw_unit_metrics_seed_summary.csv`)
- Every seed's raw/standardized metrics (`../analysis/supervised_mlp_h7/validation_metrics.csv`)
- Paired comparisons (`../analysis/supervised_mlp_h7/paired_seed_mean_comparisons.csv`)
- Keyed validation forecasts (`../analysis/supervised_mlp_h7/validation_predictions.csv`)
- Frozen protocol/runtime (`../analysis/supervised_mlp_h7/mlp_protocol.json`)
- Independent checks (`../analysis/supervised_mlp_h7/artifact_validation.json`)
- Output verification/hashes (`../analysis/supervised_mlp_h7/verification.json`)

Each `both/seed_0` through `both/seed_2` and `wellness_only/seed_0` through
`wellness_only/seed_2` directory holds `best_checkpoint.pt`, training history,
saved standardized predictions and raw keyed predictions. The exact input
normalization and train/validation manifests are copied into the result root.

From the repository root, in an environment with NumPy/pandas and CPU PyTorch:

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp -v
python run_supervised_mlp.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/supervised_mlp_h7
python tools/verify_mlp_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/supervised_mlp_h7
```

The run used the workspace-local `F:/synth/.venv-mlp` environment with Python
3.12.14, NumPy 2.3.5, pandas 3.0.1 and torch 2.8.0+cpu. No changes were made to
the existing neural runner. No GRU, cross-attention, modality encoder, JEPA,
EMA or sensor implementation was added. **No final test predictions, tensors or
scores were produced. Stop: review these MLP results before choosing any next
implementation stage.**
