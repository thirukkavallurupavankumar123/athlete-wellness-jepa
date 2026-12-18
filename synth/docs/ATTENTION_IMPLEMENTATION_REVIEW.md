# Supervised 16D modality fusion: implementation and validation review

This stage implements the fixed supervised cross-attention backbone and a
bounded encoded-concat control, each with training+wellness and strict
wellness-only inputs. It uses the frozen H7 data and training protocol. The
attention model averages 0.564456 MAE versus raw GRU 0.567799, but its paired
interval includes no gain. Encoded concat averages 0.563326 and has the best
learned point estimate. Training adds a modest positive increment. Attention-
specific superiority is not established; JEPA should await review.

## Exact architecture and parameter counts

Both backbones use:

```text
training [B,7,6] -> Linear(6,16), GELU, LayerNorm 16, Dropout 0.1, Linear(16,16)
wellness [B,7,14] -> Linear(14,16), GELU, LayerNorm 16, Dropout 0.1, Linear(16,16)
named learned modality identities -> tokens [B,7,K,16]
daily fusion -> [B,7,16]
+ Linear(6,16)(daily metadata) -> LayerNorm 16
GRU(16,16,1,batch_first=True) -> final hidden [B,16]
Linear(16,16), GELU, LayerNorm 16, Dropout 0.1, Linear(16,7)
standardized next-day wellness output [B,7]
```

Cross-attention uses a single shared learned state query, never an athlete ID.
For nonempty days it applies query LayerNorm, two-head MultiheadAttention 16
with dropout 0.1, dropout on its update and a query residual. Then a pre-LayerNorm
FFN 16→32→16 with GELU/dropout 0.1 and another residual, followed by LayerNorm.
There is one such block, with no extra transformer layers or input projection.
Keys and values are the available modality tokens; absent tokens are masked.

The concat control has exactly the same modality encoders, identity embeddings,
metadata projection, temporal GRU and supervised head. It concatenates masked
tokens, presence bits and six metadata fields. With the native two modalities,
this is 40→16→16 with GELU, LayerNorm 16 and dropout 0.1 between the linear layers.
It also adds the shared metadata projection and daily normalization. Its hidden
fusion width remains 16; its capacity was not expanded to match attention.

| Component | Cross-attention | Encoded concat |
| --- | ---: | ---: |
| Modality encoders and identity embeddings | 992 | 992 |
| Fusion, empty state, metadata projection and normalizations | 2,432 | 1,120 |
| One-layer GRU 16→16 | 1,632 | 1,632 |
| Supervised head | 423 | 423 |
| **Total trainable parameters** | **5,479** | **4,167** |

The simple raw-feature GRU has 2,231 parameters and a different prediction head.
Thus attention versus raw GRU changes encoders, fusion, head and capacity
together. The encoded-concat comparison holds more of those choices fixed,
but still differs in parameter count and dropout operations. Neither comparison
isolates a causal effect of attention.

## Registry and missingness handling

The [registry and fusion implementation](../synth_v0/supervised_attention.py)
accepts named encoders at construction; each returns 16D tokens. Learned modality
identities are registered by stable name. Canonical sorted names fix token
order, so changing input-dictionary order does not change identity or output.
Internal registration keys use a prefix because `training` is a reserved
PyTorch module attribute. `encoder_for(name)` and `identity_for(name)` retain
the external names. A dummy third modality proves both fusion controls support
variable K. The native SoccerMon adapter still supplies only training/wellness;
no real sensor/text/video encoder was added.

Presence comes from the existing observed-report flags, checked against the
saved presence arrays. Missing training remains unknown, with no inferred rest
token. Per-variable validity bits are retained within observed modality inputs.
Absent input features and tokens are zeroed before fusion. Training-only,
wellness-only and both-present days attend only to the permitted tokens.

Fully empty days bypass attention and concat. They use the learned EMPTY_DAY_STATE [16]
plus projected six-field metadata, followed by daily LayerNorm. They still
advance a GRU calendar step. All-masked attention calls are impossible because
only nonempty rows enter MultiheadAttention. Metadata remains visible on every
day, including days where a modality or both modalities are absent.

The following counts are repeated positions in H7 windows, not independent
observations or unique athlete-days:

| Presence case | Train positions | Validation positions |
| --- | ---: | ---: |
| Both reported | 54,841 | 11,160 |
| Training only | 5,275 | 715 |
| Wellness only | 15,982 | 4,609 |
| Both absent | 6,327 | 1,765 |
| Total positions | 82,425 | 18,249 |

Strict wellness-only has 11,602/2,480 empty training/validation positions after
removing training. Skipping empty attention rows is therefore important in the
actual study, not merely a synthetic edge case.

Strict wellness-only neutralizes training values and validity bits, removes
the training token, and zeroes training_observed/training_seen/training-gap
metadata. In the 26-feature daily input these are 0–5 and 20/22/24. The preparation function
and model enforce this isolation; perturbing those fields cannot change strict
predictions. The counterpart retains the identical architecture and target
keys. Unused training-encoder parameters do not contribute to its predictions.

## Frozen training and data protocol

The [runner](../run_supervised_attention.py) loads only the existing
verified train/validation packs: 11,775 training windows from 45 contributing
athletes and 2,607 validation windows from 47 athletes. The H7 history is oldest
to newest. Target dates retain the frozen training cutoff of June 30, 2021 and
validation July 8–September 30 after the seven-day purge. Complete seven-variable
future targets, missingness semantics and forecast keys remain unchanged.

Normalization is reused byte-for-byte from the MLP/GRU/baseline artifacts;
nothing is refitted. Existing references are read from their saved forecasts on
exactly matching keys, athlete IDs, dates and truths. Prior input artifacts are
hash-checked before and after execution. IDs and team labels are used only for
balancing or reporting; they never enter the model. No validation-specific
athlete information is fitted.

Training uses the shared MLP configuration: AdamW 1e-3, weight decay 1e-4,
batch 128, gradient clipping 1.0, maximum 100 epochs. The loss is seven-variable
standardized MSE with the exact mean-one inverse-athlete weight `N/(A*n_i)` and
an arithmetic batch mean. Windows shuffle without replacement; their internal
calendar order is preserved. Hidden state starts at zero for every window.

Seeds 0/1/2 run on deterministic CPU with one Torch thread. Within each fusion
kind, both input variants have identical initial parameters and row-shuffle
seeds. Presence patterns can change dropout draw consumption. There is no
architecture-independent matched initialization claim.

Validation runs each epoch. Only equal-athlete standardized MAE averaged over
seven variables selects checkpoints; patience 15 requires a strictly lower
score. Model, optimizer, seed/config, data fingerprint and Torch/shuffle RNG
states are saved. Best checkpoints are restored before reporting forecasts.
Predictions are not clipped or rounded. No hyperparameter, width or H sweeps
were run, and no test forecasts were gathered or scored.

## Software checks

**84 tests passed with no failures, errors or skips**: 67 prior checks plus 17
focused attention/concat checks. Combined assertions cover all requested tests:
encoder and metadata shapes; all four modality-presence cases; variable-K
registry and stable identity under ordering; no all-masked softmax; fused 16D,
hidden 16D and seven-output shapes; finite nonzero encoder/attention/GRU/head
gradients; optimizer updates; empty-state/metadata gradients; absent-feature
and strict-training isolation; no state carryover; temporal sensitivity;
explicit reproducible seeds; validation keys; forbidden test loading/scoring;
exact scaler reuse; best-primary-MAE checkpoint selection and reload.

The end-to-end I/O fixture runs all twelve configurations for one epoch and
independently verifies exports. Scientific runs use the fixed 100-epoch budget,
not the fixture's shortened budget. No permitted source files are modified by
test fixtures. Inactive branches can have absent/zero gradients; produced
gradients are checked for finiteness and recurrent gradients must exist.

## Completed validation results

All twelve scientific runs stopped on validation patience before 100 epochs.
The independent artifact verifier reloaded all twelve best checkpoints and
reproduced the saved standardized predictions exactly under the same CPU/batch
conditions. Independent pandas endpoint calculations differ by at most
**2.23e-16**; raw per-variable MAE/RMSE, keys, scaler and output hashes agree.

Primary score is equal-athlete standardized MAE; lower is better. Secondary
RMSE averages per-athlete roots before averaging variables. Sample-weighted
MAE does not select checkpoints. Means average individual-seed errors, not
predictions from an ensemble; SD is sample SD (`ddof=1`) across three seeds.

| Configuration | Seed | Primary MAE | Equal-athlete RMSE | Sample MAE | Best epoch / epochs run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention training + wellness | 0 | 0.566714 | 0.764728 | 0.547973 | 56 / 71 |
| Attention training + wellness | 1 | 0.560874 | 0.762548 | 0.539970 | 77 / 92 |
| Attention training + wellness | 2 | 0.565781 | 0.761941 | 0.546482 | 36 / 51 |
| Attention strict wellness-only | 0 | 0.576805 | 0.772299 | 0.559285 | 50 / 65 |
| Attention strict wellness-only | 1 | 0.571989 | 0.770906 | 0.551263 | 77 / 92 |
| Attention strict wellness-only | 2 | 0.573793 | 0.771860 | 0.555491 | 71 / 86 |
| Concat training + wellness | 0 | 0.560682 | 0.761075 | 0.540243 | 56 / 71 |
| Concat training + wellness | 1 | 0.564116 | 0.761532 | 0.545574 | 47 / 62 |
| Concat training + wellness | 2 | 0.565179 | 0.763758 | 0.546506 | 37 / 52 |
| Concat strict wellness-only | 0 | 0.572034 | 0.773727 | 0.552309 | 56 / 71 |
| Concat strict wellness-only | 1 | 0.574777 | 0.772716 | 0.555940 | 62 / 77 |
| Concat strict wellness-only | 2 | 0.574912 | 0.773335 | 0.558221 | 26 / 41 |

| Configuration | Primary MAE mean ± SD | Equal-athlete RMSE mean ± SD | Sample MAE mean ± SD |
| --- | ---: | ---: | ---: |
| Attention training + wellness | **0.564456 ± 0.003137** | 0.763072 ± 0.001466 | 0.544808 ± 0.004255 |
| Attention strict wellness-only | **0.574196 ± 0.002433** | 0.771688 ± 0.000712 | 0.555346 ± 0.004013 |
| Concat training + wellness | **0.563326 ± 0.002350** | 0.762122 ± 0.001435 | 0.544108 ± 0.003380 |
| Concat strict wellness-only | **0.573908 ± 0.001624** | 0.773259 ± 0.000510 | 0.555490 ± 0.002982 |

The primary gains do not extend uniformly to squared error: simple GRU
equal-athlete standardized RMSE is 0.761147, compared with attention 0.763072
and concat 0.762122. Checkpoint selection correctly remains based on MAE.
Raw aggregate ALL-row cells in the metrics CSV are intentionally empty because
questionnaire items and hours have different units; all per-variable raw errors
and all model predictions are finite.

## Matched comparisons and answers

Percentage improvement is `1 - model_MAE/reference_MAE`. Intervals resample
whole athletes jointly across predictions for 1,000 percentile draws with
seed 1729. They average seed-specific errors rather than ensemble predictions.
These exploratory intervals condition on the trained models and checkpoint
selection; they do not correct for successive validation-based model choices.

| Reference | Reference MAE | Attention minus reference | Attention improvement | Paired athlete 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Simple GRU training + wellness | 0.567799 | -0.003343 | +0.59% | -0.16% to 1.34% |
| Seven-day wellness mean | 0.573332 | -0.008876 | +1.55% | -1.49% to 4.00% |
| MLP training + wellness | 0.577964 | -0.013507 | +2.34% | 1.33% to 3.40% |
| Ridge training + wellness | 0.580501 | -0.016045 | +2.76% | 0.94% to 4.61% |
| Persistence | 0.607782 | -0.043325 | +7.13% | 3.23% to 10.73% |
| Encoded concat training + wellness | 0.563326 | +0.001130 | -0.20% | -0.64% to 0.25% |
| Attention strict wellness-only | 0.574196 | -0.009740 | +1.70% | 0.90% to 2.60% |

1. **Does cross-attention beat the simple GRU?** Its point estimate is lower
   by 0.003343, or 0.59%, but the interval spans -0.16% to 1.34%. Predictive
   superiority has not been established. Matched-seed improvements are 0.13%,
   1.45% and 0.18%; the direction agrees across seeds, but the magnitude varies.
2. **Does it beat the seven-day mean?** The point estimate improves 1.55%,
   but the interval -1.49% to 4.00% includes zero. It competes with smoothing;
   there is no confident superiority claim.
3. **Does it beat the MLP?** Yes within this conditional validation comparison:
   improvement 2.34%, interval 1.33% to 3.40%. It also improves on ridge by 2.76%
   (0.94% to 4.61%) and persistence by 7.13% (3.23% to 10.73%).
4. **Does explicit modality fusion add value over raw concatenated GRU input?**
   There is modest evidence for the encoded architecture, particularly concat.
   Concat improves over raw GRU by 0.004474, or 0.79%, interval 0.03% to 1.54%.
   The lower limit barely excludes zero and the comparison is not adjusted for
   selection. Attention is 0.001130 worse than concat on average (0.20% worse),
   interval -0.64% to 0.25% for attention skill. Attention beats concat in only
   one seed. Encoder/head/capacity changes remain confounded against raw GRU;
   the data do not identify attention as the source of predictive gains.
5. **Does training + wellness beat strict wellness-only?** Yes in aggregate:
   attention reduces score by 0.009740, or 1.70%, interval 0.90% to 2.60%. Reported
   training history provides incremental predictive information in this fitted
   input-set comparison. It is not a causal effect of training. Concat shows
   the same pattern: reduction 0.010582, or 1.84%, interval 1.09% to 2.70%.
6. **Are gains stable across seeds?** Training contribution is positive for
   attention in every seed: 1.75%, 1.94%, 1.40%; concat: 1.98%, 1.85%, 1.69%.
   Attention versus concat is mixed; attention seed SD 0.003137 exceeds simple
   GRU SD 0.001207. Its best seed should not define the architecture conclusion.

Attention strict wellness-only is essentially tied with the strict simple GRU
(0.574196 versus 0.574218; skill interval -0.66% to 0.70%). It improves over
strict MLP by 1.44% (0.51% to 2.41%) and is 0.15% worse than the seven-day mean
on average (-3.09% to 2.03% skill interval). Extra encoding/fusion complexity
has not established a wellness-only advantage over the recurrent control.

## Training increment by cohort

| Cohort | Windows / athletes | Attention MAE | Strict MAE | Training improvement | Athlete 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| inclusive | 2,607 / 47 | 0.564456 | 0.574196 | 1.70% | 0.90% to 2.60% |
| training_present | 2,523 / 46 | 0.565412 | 0.575397 | 1.74% | 0.89% to 2.58% |
| no_training_history | 84 / 21 | 0.618641 | 0.619497 | 0.14% | -1.35% to 2.02% |

In windows with no training report inside H7, the fitted models and earlier
reporting-gap/seen metadata can still differ. Their 0.14% point increment is
uncertain (-1.35% to 2.02%). It cannot be attributed to observed in-window
exposure values. The training-present cohort supports a small increment, not a
claim that every variable or athlete benefits. Strict controls share all keys.

## Raw-unit per-variable errors

Each cell is equal-athlete error mean ± sample SD over the three individual
seed models. Sleep duration retains hours; other variables retain questionnaire
units. Per-seed and sample-weighted errors are also saved in per_variable_metrics.csv.

### Attention raw-unit MAE/RMSE

| Variable | Training + wellness MAE | Training + wellness RMSE | Strict MAE | Strict RMSE |
| --- | ---: | ---: | ---: | ---: |
| readiness | 0.7647 ± 0.0077 | 1.0299 ± 0.0077 | 0.8056 ± 0.0118 | 1.0740 ± 0.0029 |
| fatigue | 0.3846 ± 0.0033 | 0.5005 ± 0.0023 | 0.3950 ± 0.0024 | 0.5109 ± 0.0019 |
| sleep duration | 0.7037 ± 0.0029 | 0.9992 ± 0.0005 | 0.7013 ± 0.0035 | 0.9978 ± 0.0013 |
| sleep quality | 0.4581 ± 0.0052 | 0.6130 ± 0.0022 | 0.4597 ± 0.0028 | 0.6132 ± 0.0019 |
| stress | 0.2170 ± 0.0028 | 0.3211 ± 0.0025 | 0.2166 ± 0.0004 | 0.3194 ± 0.0018 |
| soreness | 0.4422 ± 0.0039 | 0.5518 ± 0.0065 | 0.4627 ± 0.0013 | 0.5647 ± 0.0028 |
| mood | 0.2686 ± 0.0012 | 0.3704 ± 0.0032 | 0.2654 ± 0.0030 | 0.3693 ± 0.0024 |

### Concat raw-unit MAE/RMSE

| Variable | Training + wellness MAE | Training + wellness RMSE | Strict MAE | Strict RMSE |
| --- | ---: | ---: | ---: | ---: |
| readiness | 0.7653 ± 0.0197 | 1.0295 ± 0.0283 | 0.8064 ± 0.0053 | 1.0751 ± 0.0080 |
| fatigue | 0.3791 ± 0.0038 | 0.4960 ± 0.0012 | 0.3906 ± 0.0038 | 0.5125 ± 0.0032 |
| sleep duration | 0.7014 ± 0.0035 | 0.9988 ± 0.0033 | 0.7062 ± 0.0032 | 1.0001 ± 0.0007 |
| sleep quality | 0.4566 ± 0.0024 | 0.6109 ± 0.0033 | 0.4607 ± 0.0064 | 0.6135 ± 0.0015 |
| stress | 0.2195 ± 0.0021 | 0.3233 ± 0.0022 | 0.2163 ± 0.0022 | 0.3209 ± 0.0029 |
| soreness | 0.4430 ± 0.0025 | 0.5513 ± 0.0008 | 0.4638 ± 0.0033 | 0.5671 ± 0.0023 |
| mood | 0.2685 ± 0.0014 | 0.3714 ± 0.0017 | 0.2636 ± 0.0018 | 0.3687 ± 0.0011 |

Attention training-input MAE benefits concentrate in readiness, fatigue and
soreness, with a small sleep-quality benefit; sleep duration, stress and mood
are slightly worse than strict wellness-only. Aggregate training skill does not
imply a consistent benefit across all seven outcomes.

## Known and newly appearing athletes

Known uses the existing train-period normalizer/mean-reference fit IDs, not an
athlete embedding. Of 46 fit IDs, 45 contributed eligible training forecasts.
Validation contains 43 known athletes and four newly appearing athletes.

| Configuration | Stratum | Windows / athletes | Primary MAE mean ± SD |
| --- | --- | ---: | ---: |
| Attention training + wellness | Known | 2,455 / 43 | 0.568136 ± 0.002973 |
| Attention training + wellness | Newly appearing | 152 / 4 | 0.524901 ± 0.004985 |
| Attention strict wellness-only | Known | 2,455 / 43 | 0.577431 ± 0.002349 |
| Attention strict wellness-only | Newly appearing | 152 / 4 | 0.539418 ± 0.006227 |
| Concat training + wellness | Known | 2,455 / 43 | 0.568025 ± 0.002575 |
| Concat training + wellness | Newly appearing | 152 / 4 | 0.512812 ± 0.003970 |
| Concat strict wellness-only | Known | 2,455 / 43 | 0.577976 ± 0.001734 |
| Concat strict wellness-only | Newly appearing | 152 / 4 | 0.530174 ± 0.001602 |

Only four newly appearing athletes contribute this stratum. Their lower error
can reflect case mix; it does not establish improved transfer or an athlete-
disjoint generalization result. No athlete-specific validation information is fitted.

## Failures, uncertainty and JEPA recommendation

An initial implementation check found that `training` conflicts with a reserved
PyTorch ModuleDict attribute; stable prefixed registration keys fixed it before
tests and scientific training. No nonfinite loss/gradient, all-masked attention
call, checkpoint mismatch, scaler refit or forecast-key mismatch occurred in
the completed runs. All selected checkpoints precede the last training epoch.
The final epochs often deteriorate; results correctly use restored minima.

Whole-athlete intervals account for repeated windows within athlete, but not
all shared team/calendar dependence, training-set uncertainty or validation
model-selection effects. Three seeds are too few for precise optimization-
variance inference. All forecasts are conditional on a complete observed future
questionnaire. The small sample and repeated architecture decisions make
generalization claims premature. The earlier numerical continuation thresholds
are engineering heuristics, not scientific truths.

No new change-correlation diagnostic was used. The earlier warning remains:
subtracting yesterday from both truth and prediction can make even a fixed
athlete mean correlate with observed changes. Level gains do not prove learned
dynamics; any later change analysis needs athlete-mean and persistence controls
plus changed/unchanged-day errors.

**Recommendation: retain the reusable fusion interface, but defer JEPA pending
review.** The supervised backbone is competitive and training reports provide
a small incremental predictive benefit. However, this stage does not clearly
improve on simple GRU with attention, and the smaller encoded concat control
has the strongest learned primary point estimate. Current SoccerMon validation
does not establish attention-specific predictive benefit. There is no reason
here to widen the model or assume a JEPA objective will improve forecasting.

If JEPA is later authorized as a separate objective experiment, frozen raw GRU,
encoded concat and supervised attention must remain matched references. That
would test representation learning, rather than claim that these results have
already demonstrated the need for attention or JEPA.

**Stop here. No JEPA, EMA target encoder, sensor model, athlete embedding,
width/H sweep or final-test evaluation was implemented or run.**

## Artifacts and reproduction

Results are under [analysis/supervised_attention_h7](../../analysis/supervised_attention_h7/):
protocol.json, training_config.json, model_summary.json, parameter_counts.json,
validation_metrics.csv, per_variable_metrics.csv, seed_summary.csv,
predictions_validation.csv, coverage.csv, checkpoint_manifest.json and
verification.json. Additional files retain per-seed scores, raw-unit seed
summaries, paired athlete comparisons, known/new-athlete strata, exact scaler
and manifests, twelve best checkpoints and training histories, software test
results and independent artifact verification. Prediction rows contain forecast
key, athlete_id, target_date, seed, model_name, seven truths and predictions.

From `F:/synth/synth` in the existing CPU environment:

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru tests.test_supervised_attention -v
python run_supervised_attention.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --out ../analysis/supervised_attention_h7
python tools/verify_attention_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --out ../analysis/supervised_attention_h7
```

Dependencies remain the existing requirements-mlp.txt: Python 3.12.14,
PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 3.0.1. No new package installation was needed.
