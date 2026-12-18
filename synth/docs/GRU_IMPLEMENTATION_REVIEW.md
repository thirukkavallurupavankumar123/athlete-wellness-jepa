# Supervised GRU control: implementation and validation review

Only the fixed supervised GRU and strict wellness-only counterpart were added.
All six seed/variant runs finished and restored the best validation checkpoint.
The GRU improves on the flattened MLP and ridge, and competes with the seven-day
wellness mean. Its advantage over that mean remains uncertain. Reported
training history provides a small incremental predictive improvement in this
validation experiment. These results support a bounded supervised fusion
comparison with conservative expectations; no cross-attention implementation
or final-test evaluation was performed. Stop here for review.

## Exact implementation

The [GRU model](../synth_v0/supervised_gru.py) is exactly:

```text
input [B,7,26], oldest calendar day to newest
GRU(input_size=26, hidden_size=16, num_layers=1, batch_first=True)
raw hidden [1,B,16] -> final hidden [B,16]
Dropout(0.1) -> Linear(16,7)
output [B,7]: standardized next-day wellness
```

There are **2,231 trainable parameters**: 1,248 GRU input weights, 768 recurrent
weights, 96 recurrent biases and 119 prediction-head parameters. The GRU is
unidirectional, one layer, and has no internal recurrent dropout. Only the
specified head dropout is present. No input projection, modality encoder,
attention, athlete/team embedding or other architecture was added.

Inputs remain [B,7,26] throughout the model path; the sequence is never
flattened. Daily order is training 6, wellness 14, metadata 6. Windows shuffle
along the sample axis only. No hidden state is supplied, cached or carried
between windows: PyTorch starts each window with a zero state. Even calendar
days with both modalities missing advance the sequence, retaining their
causally computed metadata and unchanged missingness semantics.

Strict wellness-only keeps the same tensor shape but zeroes training values
and validity masks (daily slots 0–5), plus training_observed/training_seen/
training-gap metadata (daily slots 20/22/24). Wellness values, masks and
wellness-derived metadata remain intact. No availability array or identity is
passed separately. Both variants use identical training and validation keys.

## Frozen data and training protocol

The [runner](../run_supervised_gru.py) reuses the existing verified
train/validation tensor packs, H7 calendar history, target definition and
normalization. It does not refit a scaler. The saved normalizer is byte-for-byte
identical to the MLP/baseline normalizer. Raw manifest split/key verification
does not gather test physiological values into model data. The existing loader
rejects forbidden split requests; a GRU scoring wrapper also rejects test dates
and mismatched validation keys.

- Train: 11,775 inclusive forecast windows, 45 contributing athletes; target
  dates through June 30, 2021. Validation: 2,607 windows from 47 athletes,
  July 8–September 30, after the previously frozen seven-day boundary purge.
- Complete seven-variable future wellness targets only; unchanged variable
  order: readiness, fatigue, sleep duration, sleep quality, stress, soreness,
  mood. Train-only variable mean/SD is reused for targets and raw-unit decoding.
- AdamW, learning rate 1e-3, weight decay 1e-4, gradient clipping 1.0, batch 128.
  Loss is standardized seven-variable MSE with the exact MLP mean-one
  inverse-athlete weight `N/(A*n_i)`. Batches use arithmetic weighted-loss means,
  not a separately renormalized within-batch weight sum.
- Maximum 100 epochs; evaluate each epoch; patience 15 without a strictly lower
  **equal-athlete standardized MAE averaged over seven variables**. Neither
  training loss nor sample-weighted validation MAE selects checkpoints.
- Seeds 0/1/2, deterministic CPU execution, one Torch thread. Paired GRU variants
  start with the same initialization and row-shuffle/dropout seed. There is no
  requirement that GRU/MLP parameters share initialization across architectures.
- Save model/optimizer state, seed, epoch, primary score, config, data fingerprint
  and Torch/shuffle RNG states. Reload with `weights_only=True` and eval mode
  before producing reported forecasts. No clipping or rounding of predictions.

All prior pipeline, baseline and MLP artifacts are hash-verified before and
after execution. Existing model implementations and prior result files remain
unchanged. The new code imports the already reviewed MLP config/loss/metric
utilities; it does not train a new MLP during the GRU scientific experiment.

## Tests and saved-checkpoint verification

**67 tests passed, no failures/errors/skips**: the prior 53 checks plus 14 focused
GRU tests. The GRU checks cover:

1. Exact [B,7,26] input, [B,7] output, [1,B,16] raw hidden and [B,16] final hidden;
   one-layer unidirectional architecture and parameter count.
2. Finite forward outputs, rejection of NaN/inf, finite nonzero gradients,
   clipping and actual optimizer parameter updates.
3. No hidden-state carryover; batch-order independence; explicit reproducible
   seeds; original temporal positions retained during training.
4. A reversal of seven positions can change outputs. This confirms software
   sensitivity only, not scientific utility of learned dynamics.
5. Strict masking of all training-derived values/masks/metadata; arbitrary
   training perturbations leave strict inputs unchanged. Changing ID/team labels
   leaves model inputs unchanged.
6. Exact normalizer reuse and validation forecast keys; rejected test gathering
   and scoring; mismatched manifest keys rejected.
7. Early stopping selects the primary-MAE minimum and restores an earlier epoch;
   same seed reruns identically; checkpoint reload reproduces predictions.
8. End-to-end export of all six checkpoints, required result files and known/
   newly appearing athlete strata. This I/O fixture uses one epoch; the actual
   scientific runs use the fixed 100-epoch budget.

The [independent artifact verifier](../tools/verify_gru_artifacts.py)
checks code/output hashes, six checkpoint reloads, target keys, exact scaler,
selected epochs/patience, raw CSV forecasts, per-variable raw MAE/RMSE and seed
mean/sample SD. Independent pandas aggregate errors agree within **2.23e-16**.
All six same-batch CPU checkpoint reloads reproduce predictions **exactly**.

## Validation per seed

Primary score is equal-athlete standardized MAE; lower is better. RMSE below is
the average of per-athlete RMSEs, standardized per variable then averaged.
Sample MAE is secondary and never used for selection.

| Variant | Seed | Primary MAE | Equal-athlete RMSE | Sample-weighted MAE | Best epoch / epochs run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training + wellness | 0 | 0.567428 | 0.761310 | 0.546654 | 23 / 38 |
| Training + wellness | 1 | 0.569149 | 0.761090 | 0.548376 | 25 / 40 |
| Training + wellness | 2 | 0.566821 | 0.761040 | 0.545435 | 40 / 55 |
| Strict wellness-only | 0 | 0.574149 | 0.768059 | 0.554839 | 27 / 42 |
| Strict wellness-only | 1 | 0.575409 | 0.771533 | 0.556415 | 25 / 40 |
| Strict wellness-only | 2 | 0.573095 | 0.770972 | 0.552242 | 40 / 55 |

All runs stopped on validation patience, and all selected epochs precede the
last epoch. Seed summaries average individual model errors, not predictions
from an ensemble. SD is sample SD (`ddof=1`) across three seeds.

| Variant | Primary MAE mean ± SD | Equal-athlete RMSE mean ± SD | Sample MAE mean ± SD |
| --- | ---: | ---: | ---: |
| Training + wellness | **0.567799 ± 0.001207** | 0.761147 ± 0.000144 | 0.546822 ± 0.001478 |
| Strict wellness-only | **0.574218 ± 0.001158** | 0.770188 ± 0.001865 | 0.554499 ± 0.002107 |

## Direct comparisons and critical answers

These compare average individual-seed errors on exactly the existing target
keys. Percentage improvement is `1 - GRU_MAE/reference_MAE`. Intervals are
paired whole-athlete percentile 95% intervals from 1,000 draws with seed 1729.

| Reference | Reference MAE | Training + wellness GRU improvement | Athlete 95% interval |
| --- | ---: | ---: | ---: |
| Flattened MLP training + wellness | 0.577964 | **1.76%** | **0.94%–2.54%** |
| Seven-day wellness mean | 0.573332 | **0.96%** | **-2.25%–3.33%** |
| Ridge training + wellness | 0.580501 | 2.19% | 0.65%–3.89% |
| Ridge strict wellness-only | 0.585946 | 3.10% | 1.43%–4.85% |
| Flattened MLP strict wellness-only | 0.582601 | 2.54% | 1.44%–3.76% |
| Persistence | 0.607782 | 6.58% | 3.02%–9.97% |

1. **Does GRU beat the flattened MLP?** Yes on this validation experiment:
   training + wellness reduces score by **0.010164**, or 1.76%, with positive
   paired skill interval. It improves over its corresponding MLP in every seed
   (1.81%,1.28%,2.18%). Strict wellness-only improves over corresponding MLP by
   **1.44%** (0.66%–2.26%). This is evidence for the GRU control under the frozen
   protocol, conditional on checkpoint selection.
2. **Does GRU beat the seven-day mean?** The training + wellness point estimate
   does in all three seeds (1.03%,0.73%,1.14%), but its average improvement 0.96%
   has an interval including deterioration and zero. The strict GRU averages
   0.574218, **0.15% worse** than the mean, interval **-2.97%–1.96%**. We can say
   the GRU competes with smoothing; we cannot establish superiority over it.
3. **Does temporal sequence modeling appear useful?** There is modest evidence
   for this recurrent inductive bias: smaller GRU 2231 versus MLP 3079 parameters,
   stable primary gains against the MLP and ridge, without widening or tuning.
   Flattening also preserves day identity through distinct input slots, so this
   is not an experiment that isolates the contribution of temporal order.
   Weight sharing, gated state aggregation and architecture differ together.
   The reversal test only verifies software capability. No learned-dynamics
   claim follows from this comparison.
4. **Does training + wellness beat strict wellness-only?** Yes at the aggregate
   validation level, by **0.006418** score units or **1.12%**; paired interval
   **0.28%–1.98%**. Reported training history provides a small incremental
   predictive improvement for this fitted input-set comparison. This is not a
   causal effect of training, nor proof of a large practical benefit.
5. **Is training contribution stable across seeds?** Yes in direction and size:
   **1.17%,1.09%,1.09%** for seeds 0/1/2. Absolute differences (both minus strict)
   are -0.006720,-0.006260,-0.006275. The training-present subgroup improves 1.18%
   (0.30%–2.07%) on 2,523 targets/46 athletes. The no-training-history subgroup
   improves 1.03% (-0.35%–2.69%) on 84 targets/21 athletes; its interval includes
   zero. In that subgroup, in-H7 observed training values cannot explain gains:
   the fitted model and earlier reporting-gap/seen information differ too.
6. **Proceed to supervised cross-attention?** A **single bounded supervised
   fusion comparison at the frozen 16D width is justified**, with conservative
   expectations. The pattern is closest to your Case A: clear MLP improvement
   and competitive seven-day mean performance, with a small stable training
   increment. The earlier 2% modality engineering threshold is still not met by
   the point estimate; it must not be reported as a gate pass. If treated as a
   hard continuation requirement, it would defer progression. As the previously
   agreed heuristic, it tempers expectations rather than proving futility.
   There is no evidence here that attention is needed; fusion utility still has
   to beat both this GRU and smoothing on matched validation keys. This is only
   a recommendation; no fusion model was implemented or run.

## Raw-unit per-variable errors

Equal-athlete MAE/RMSE averaged across individual seeds; sleep duration is in
hours and other items retain questionnaire units. Every seed and sample-
weighted raw error, as well as seed SD and cohort breakdowns, are saved.

| Variable | Training + wellness MAE | Training + wellness RMSE | Strict wellness-only MAE | Strict wellness-only RMSE |
| --- | ---: | ---: | ---: | ---: |
| Readiness | 0.7587 | 1.0185 | 0.7999 | 1.0711 |
| Fatigue | 0.3811 | 0.4943 | 0.3856 | 0.5054 |
| Sleep duration (hours) | 0.7057 | 0.9991 | 0.7034 | 0.9974 |
| Sleep quality | 0.4667 | 0.6134 | 0.4630 | 0.6133 |
| Stress | 0.2244 | 0.3239 | 0.2200 | 0.3203 |
| Soreness | 0.4392 | 0.5474 | 0.4592 | 0.5612 |
| Mood | 0.2756 | 0.3739 | 0.2728 | 0.3719 |

Training's point-estimate MAE benefits concentrate in readiness, fatigue and
soreness. Sleep duration, sleep quality, stress and mood are slightly worse.
That heterogeneity matters even with positive aggregate improvement.

## Known and newly appearing athletes

Known means present in the permitted training-period scaler/mean-reference fit
IDs, matching the earlier baseline strata. It does not mean that all 46 fit IDs
contributed eligible training forecast windows; 45 did. IDs define reporting
strata and balancing only; neither ID nor team enters the model. No athlete-
specific information is fitted from validation.

| Variant | Stratum | Windows / athletes | Primary MAE mean ± SD |
| --- | --- | ---: | ---: |
| Training + wellness | Known training athlete | 2,455 /43 | 0.571652 ± 0.001287 |
| Training + wellness | Newly appearing athlete | 152 /4 | 0.526383 ± 0.001205 |
| Strict wellness-only | Known training athlete | 2,455 /43 | 0.577974 ± 0.001690 |
| Strict wellness-only | Newly appearing athlete | 152 /4 | 0.533832 ± 0.004557 |

The four newly appearing athletes are too few for a broad transfer claim. Their
lower error may reflect a different case mix; it is not evidence that the model
generalizes better to unseen athletes. This remains the primary temporal study,
not a completed athlete-disjoint experiment.

## Limitations, failures and suspicious behavior

No GRU implementation failure, nonfinite loss/gradient, checkpoint inconsistency
or data-contract mismatch occurred in the focused tests or scientific runs.
All seeds converged and stopped before 100 epochs. Later validation scores
fluctuate or deteriorate; reporting the last epoch would be wrong. Restoring
the selected earlier checkpoints is confirmed independently.

The aggregate gain over smoothing is small and uncertain. The low seed spread
does not remove athlete uncertainty; repeated windows and seeds are not
independent experimental units. Intervals condition on trained models, selected
epochs and fixed normalization, are not adjusted for validation selection, and
do not fully account for shared team/calendar effects. All forecast results
remain conditional on a complete observed future questionnaire.

Strict complete-yesterday coverage remains 2,296/2,607 (88.07%). All primary
validation windows have an in-H7 reference per wellness variable in this local
export; fallback coverage is inherited unchanged from the verified baselines.

No new adjacent-change correlation metrics were produced in this stage. The
previous warning remains: subtracting yesterday from truth and prediction can
give fixed athlete means a positive change correlation. Level improvements do
not establish learned dynamics. Any later change analysis must retain athlete-
mean and persistence references, level MAE and changed/unchanged-day errors.

No normalization, split dates, H, target, hidden width or hyperparameter grid
was changed in response to these results. No sensor data was added. No final
test target was gathered or scored by the GRU path.

## Artifacts and reproduction

Results are under [analysis/supervised_gru_h7](../../analysis/supervised_gru_h7/).
Required artifacts are present:

- [protocol.json](../../analysis/supervised_gru_h7/protocol.json)
- [training_config.json](../../analysis/supervised_gru_h7/training_config.json)
- [model_summary.json](../../analysis/supervised_gru_h7/model_summary.json)
- [validation_metrics.csv](../../analysis/supervised_gru_h7/validation_metrics.csv)
- [per_variable_metrics.csv](../../analysis/supervised_gru_h7/per_variable_metrics.csv)
- [seed_summary.csv](../../analysis/supervised_gru_h7/seed_summary.csv)
- [predictions_validation.csv](../../analysis/supervised_gru_h7/predictions_validation.csv)
- [coverage.csv](../../analysis/supervised_gru_h7/coverage.csv)
- [checkpoint_manifest.json](../../analysis/supervised_gru_h7/checkpoint_manifest.json)
- [verification.json](../../analysis/supervised_gru_h7/verification.json)

Additional artifacts include per-seed scores and comparison directions, paired
seed-mean athlete intervals, raw-unit seed summaries, known/newly appearing
strata, identical normalization and train/validation manifests, independent
artifact validation and six directories with best checkpoints/training logs/
standardized and raw validation predictions. Forecast rows include athlete_id,
target_date, window_id, seed, model_name, truths and predictions.

From `F:/synth/synth` with the existing `F:/synth/.venv-mlp` CPU environment:

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru -v
python run_supervised_gru.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --out ../analysis/supervised_gru_h7
python tools/verify_gru_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --out ../analysis/supervised_gru_h7
```

Runtime: Python 3.12.14, torch 2.8.0+cpu, NumPy 2.3.5, pandas 3.0.1. Dependencies are
the existing `requirements-mlp.txt`; no new environment packages were required.
**Stop after the GRU review. No cross-attention, modality encoders, JEPA, EMA,
sensors or final-test evaluation were implemented or run.**
