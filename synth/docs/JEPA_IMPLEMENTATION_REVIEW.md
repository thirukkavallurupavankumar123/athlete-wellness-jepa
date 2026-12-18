# Fixed 16D attention JEPA: implementation and validation review

This stage adds only the requested JEPA objective, predictor, EMA wellness
target and frozen ridge probes to the existing validated attention context
backbone. It runs seeds 0/1/2 with training+wellness and strict wellness-only
inputs on identical forecast keys. Completed validation results and the V0
recommendation are reported below.

## Online and target architecture

The [JEPA implementation](../synth_v0/jepa_attention.py) constructs
the existing SupervisedFusion attention backbone and removes only its
supervised head. Registry, modality identities, training/wellness encoders,
cross-attention, empty-day state, metadata projection, daily normalization and
one-layer GRU are reused without a code or architecture change.

```text
training history [B,7,6] -> 6 -> 16 -> 16 encoder
wellness history [B,7,14] -> 14 -> 16 -> 16 encoder
named modality identities + available tokens
shared learned query, two-head 16D cross-attention block
+ daily metadata Linear(6,16), then daily LayerNorm16
seven fused states [B,7,16]
GRU(16,16,1,batch_first=True), fresh zero state per window
context h [B,16]
predictor: Linear(16,16), GELU, LayerNorm16, Dropout0.1, Linear(16,16)
predicted future latent [B,16]

actual future wellness [B,14]: seven standardized values + seven masks = 1
EMA copy of online wellness encoder:
Linear(14,16), GELU, LayerNorm16, Dropout0.1, Linear(16,16)
target future latent [B,16]; eval/no-grad/frozen optimizer-excluded
```

The unchanged encoders use GELU, LayerNorm16 and dropout 0.1 between their two
linear layers. Attention retains the validated learned common query, pre-LN
MHA/residual, pre-LN FFN16->32->16/residual and final LN. Absent tokens are
masked, all-empty days bypass attention, and every calendar day advances the
GRU. Metadata remains explicit and visible on empty days. No athlete or team
embedding, extra transformer layer, width change or sensor encoder was added.

| Component | Parameters |
| --- | ---: |
| Online modality encoders and identities | 992 |
| Online fusion, empty state and metadata operations | 2,432 |
| Online GRU | 1,632 |
| JEPA predictor | 576 |
| **Total online trainable** | **5,632** |
| **Frozen EMA target encoder** | **544** |
| Total stored neural parameters | 6,176 |

The seven-output supervised head is absent. Each fitted ridge probe has a
16x7 coefficient matrix and seven intercepts; these are fitted separately on
training representations and are not JEPA neural parameters. JEPA begins with
fresh seeded weights, not a warm start from supervised checkpoints. Same-seed
tests verify that context component initialization matches the existing
supervised constructor exactly before training.

## Loss, EMA and gradient-flow policy

The loss has exactly three terms with coefficients 1/1/1:

```text
p_unit = normalize(predicted future latent, dim=-1)
t_unit = normalize(stopgrad(EMA future latent), dim=-1)
L_align = mean_i [ N/(A*n_i) * (1 - dot(p_unit_i, t_unit_i)) ]

For either regularized online latent z [B,16]:
z_unit = normalize(z, dim=-1)
std_j = sqrt(var(z_unit[:,j], correction=0) + 1e-4)
L_var(z) = mean_j relu(0.125 - std_j)

L = L_align
  + L_var(predicted future latent)
  + L_var(online wellness encoder(actual TRAIN future wellness))
```

The align term uses the same mean-one inverse-athlete weights and arithmetic
batch mean as the supervised experiments. The two batch-level variance terms
retain the requested unweighted population-variance definition; they are not
renormalized into per-row losses. Uniform window shuffling is unchanged.
There is no covariance loss and no coefficient search. Normalized penalties
are invariant to multiplying all latent values by a positive scalar. Their
epsilon floor means a constant latent incurs 0.115 penalty, not zero.

Future observations enter only the permitted training loss: stop-gradient
EMA alignment target and online-future wellness variance regularizer. The
forecasting API takes only history, returns context/prediction, and has no
future-input argument. Validation future latents are computed under no-grad
only as retrospective collapse diagnostics. They are never probe features or
forecast inputs. Target masks are always complete bits = 1; no future gap or
metadata field is inserted into history.

The target starts as a deepcopy of the online wellness encoder; every state
tensor is asserted exactly equal. Target parameters have requires_grad=False,
are excluded from AdamW, and must retain grad=None. Overriding model.train
keeps the target and its dropout permanently in eval mode. After every online
optimizer step, each named target parameter becomes 0.99*target+0.01*online.
Named buffers are copied exactly, including integer buffers; the current
Linear/LayerNorm encoder has no buffers. No EMA update occurs during probe
evaluation. Target modality identities/fusion/GRU are not copied into the
wellness-only target branch.

Explicit tests verify nonzero gradient flow through the online training
encoder, wellness encoder, attention, GRU and predictor; frozen target gradients
remain None. Runtime checks enforce finite produced gradients and connected
GRU/predictor/wellness paths. Training modality or empty-day parameters may be
inactive for a batch or strict control. Optimizer updates precede EMA, and EMA
distance to online parameters decreases as expected.

## Frozen data, optimization and checkpoint selection

The [runner](../run_jepa_attention.py) reuses the verified H7 packs:
11,775 training windows and 2,607 validation windows. Fixed training targets
end June 30, 2021; validation targets are July8-September30 after the seven-day
purge. Scaler bytes and target/manifest keys match prior stages exactly. The
previous supervised attention source snapshot and all prior artifacts are
hash-checked; no prior implementation or saved result is modified.

AdamW uses lr 1e-3, weight decay 1e-4, clipping 1.0, batch 128 and max 100 epochs.
Seeds 0/1/2 use deterministic CPU, one Torch thread, explicit Python/NumPy/Torch
seeds and a separately seeded row-shuffle generator. Only windows shuffle;
calendar positions remain ordered. Hidden state never carries across windows.
Training+wellness and strict wellness-only begin with identical same-seed
weights; presence-dependent dropout consumption may differ thereafter.

Evaluation occurs every five epochs. The JEPA network is in eval/no-grad mode
while extracting training/validation representations; ridge fitting occurs in
NumPy and cannot update neural parameters. The primary probe uses **predicted
future latent**, with training raw wellness labels and inverse-athlete weights.
Latent feature mean/SD is fitted on train representations only, with weighted
population variance; coordinate SD below 1e-6 is replaced by 1. This is a
probe-only feature transform; original daily and target normalization is not
changed.

The existing alpha candidates 0.01/0.1/1/10/100/1000 are selected per variable
on equal-athlete standardized validation MAE. All candidate coefficients and
the unpenalized intercept are fitted on training data only. Validation labels
select alpha and checkpoint but do not enter ridge normal equations or neural
gradients. The primary endpoint remains equal-athlete standardized MAE averaged
over the seven wellness variables. Patience is six evaluations without a
strictly lower score, usually 30 epochs, not six epochs. Latent loss never
selects a checkpoint. The model, target EMA state, optimizer, seed/config,
data fingerprint, Torch/shuffle RNG and selected prediction probe are saved.
Best checkpoints and probes are reloaded before final artifacts are produced.

Strict wellness-only also uses the existing preparation and model-level
isolation: training numeric values and validity bits are zero, training token
is absent, and training_observed/seen/gap fields are zero. Wellness fields are
unchanged. Both variants have exactly the same future targets and forecast keys.

## Probe and collapse diagnostics

Secondary context and train-mean-demeaned probes are fitted at the checkpoint
selected by the primary predicted-future probe. They do not select alternative
checkpoints. The demeaned probe fits a **separate ridge to residual targets**
after subtracting existing unique-training-day athlete means; newly appearing
athletes use the training population mean. For level-error reporting those
same permitted means are added back to predictions. This is not the algebraic
exercise of subtracting the same mean from an existing prediction and truth,
which would leave its error unchanged. Diagnostic offsets use IDs for lookup;
IDs never enter the neural model, and validation outcomes never fit offsets.
This external mean offset makes residual-probe level forecasts a separate
diagnostic, not a substitute for the primary identity-free readout.

Train/validation representations save context, predicted future and actual
EMA target latents, forecast keys, IDs, dates, team and observed raw truths.
The target latent is retrospective ground truth and must not be used as a
future forecasting input. These arrays allow later identity analysis; no
athlete-identity classifier is trained in this stage.

For each of context/prediction/target, diagnostics at every evaluation include
mean raw L2 norm, raw and normalized coordinate population SDs, normalized
mean-std ratio `sqrt(16)*mean(std(unit_z))`, raw and normalized centered
covariance eigenvalue spectra, centered effective ranks, and mean off-diagonal
pairwise cosine. Pairwise cosine is computed exactly from vector sums in linear
time, without an NxN matrix. Effective rank is exp entropy of covariance
eigenvalue masses; centered normalized covariance trace<=1e-12 gives rank 0.
Raw rank is also saved to distinguish radial variation from angular collapse.
Neither rank > 2 nor positive change correlation proves useful physiology.

Online dropout is active during the training variance regularizers, while all
saved representation diagnostics use eval mode. Thus stochastic training
variance alone cannot demonstrate diverse deterministic forecasting latents;
the eval diagnostics and probe endpoint must be assessed together.

## Software checks

**104 tests passed; no failures, errors or skips.** This includes 84 previous
checks and 20 focused JEPA checks covering the requested shapes, identical
backbone, initial target equality, target freezing/eval/optimizer exclusion,
gradient paths, exact EMA rule and buffer policy, finite loss/representations,
variance formula and constant-latent response, rank 0 for constants, strict
isolation, future-value/mask/gap separation, forecast manifests, forbidden test
loading/scoring, train-only probe fitting, unchanged neural parameters during
probing, selected-checkpoint/probe/representation reloads, reproducible seeds
and evaluation-count early stopping independent of latent loss. The end-to-end
fixture runs all six configurations for one epoch and independently checks
their saved representations and refitted probes. Actual scientific runs use
the frozen 100-epoch budget and five-epoch evaluation cadence.

## Completed validation results

**The current JEPA objective does not retain comparable forecasting performance
under the prescribed frozen ridge readout. Keep it as an experimental research
control, not the primary V0 forecasting route.** Training adds a small,
consistent increment over the matched strict wellness-only JEPA control.
There is no constant collapse, numerical failure or verified backbone bug.
These results support Case C; they do not support Case D.

Primary results below are equal-athlete standardized MAE over seven variables
on exactly 2,607 validation windows from 47 athletes. Lower is better. SD is
the sample SD across three individual-seed errors, not a confidence interval
or an ensemble score.


| Input | Seed | Primary MAE | Best epoch | Epochs run | Stop |
| --- | --- | --- | --- | --- | --- |
| both | 0 | 0.589713 | 65 | 95 | 6 stale evaluations |
| both | 1 | 0.594856 | 95 | 100 | 100-epoch limit |
| both | 2 | 0.585305 | 80 | 100 | 100-epoch limit |
| wellness_only | 0 | 0.601701 | 65 | 95 | 6 stale evaluations |
| wellness_only | 1 | 0.602603 | 90 | 100 | 100-epoch limit |
| wellness_only | 2 | 0.592083 | 50 | 80 | 6 stale evaluations |


| Input | Primary MAE mean +/- SD | Equal-athlete standardized RMSE | Sample standardized MAE | Sample standardized RMSE |
| --- | --- | --- | --- | --- |
| both | 0.589958 +/- 0.004780 | 0.787853 +/- 0.005358 | 0.571888 +/- 0.005660 | 0.829501 +/- 0.004829 |
| wellness_only | 0.598796 +/- 0.005831 | 0.795802 +/- 0.005215 | 0.582120 +/- 0.004370 | 0.840210 +/- 0.002839 |


Three runs exhausted the fixed budget, including training+wellness seed 1 with
its best checkpoint at epoch 95. Three stopped for probe-MAE patience. This
leaves convergence uncertainty within the requested budget; epochs were not
extended. Every selected checkpoint restored all three train/validation
representations exactly, and its reloaded ridge probe reproduced predictions
exactly. The independent verifier refitted all saved probes from training data
and reproduced their coefficients and selected alphas exactly. Independent
primary-MAE recomputation differed by at most 1.11e-16.

An additional independent check recomputed all seven raw and standardized
MAE/RMSE vectors for all 18 seed/probe combinations and three cohorts. All 216
raw metric vectors matched within 4.44e-16, and every saved forecast truth/key
matched the validation representation arrays. Evidence is saved in
[secondary_metric_validation.json](../../analysis/jepa_attention_h7/secondary_metric_validation.json)
and [tests.json](../../analysis/jepa_attention_h7/tests.json).

## Comparisons and uncertainty

The intervals below use 1,000 paired whole-athlete bootstrap draws, seed 1729,
on average individual-seed errors. Positive relative improvement favors JEPA;
negative improvement means worse error. These are conditional validation
intervals, not selection-adjusted generalization intervals. They do not include
uncertainty from model fitting, alpha/checkpoint selection or shared team/calendar
effects. Three seeds and 47 validation athletes limit scientific certainty.


| Reference | Reference MAE | JEPA minus reference | Relative improvement | 95% athlete interval |
| --- | --- | --- | --- | --- |
| Persistence | 0.607782 | -0.017823 | +2.93% | -1.46% to +7.23% |
| 7-day wellness mean | 0.573332 | +0.016626 | -2.90% | -6.82% to -0.00% |
| Ridge training+wellness | 0.580501 | +0.009457 | -1.63% | -4.21% to +0.89% |
| Supervised MLP | 0.577964 | +0.011994 | -2.08% | -3.38% to -0.80% |
| Simple GRU | 0.567799 | +0.022159 | -3.90% | -5.49% to -2.42% |
| Supervised attention | 0.564456 | +0.025502 | -4.52% | -5.91% to -3.23% |
| Supervised attention strict wellness-only | 0.574196 | +0.015762 | -2.75% | -4.20% to -1.24% |
| Supervised concat | 0.563326 | +0.026632 | -4.73% | -6.18% to -3.30% |
| JEPA strict wellness-only | 0.598796 | -0.008838 | +1.48% | +0.51% to +2.49% |


JEPA is 4.52% worse than supervised attention (conditional interval 3.23%-5.91%
worse), 4.73% worse than concat and 3.90% worse than the simple GRU. All three
JEPA training+wellness seeds are worse than all three corresponding supervised
attention seeds. Every variable's mean raw MAE is worse than supervised
attention. The 7-day mean also has a better point estimate; its paired difference
interval just clears zero (0.000012 to 0.035164 standardized MAE), an essentially
boundary result that should not be promoted into a strong scientific threshold.
JEPA's 2.93% point improvement over persistence has an interval spanning zero.

The frozen readout contains forecasting signal, but it does not retain
**comparable usable information under this pre-specified linear-probe protocol**.
A weaker ridge readout does not prove the latent contains no useful information
for every possible nonlinear decoder. No alternative decoder was run.

## Training increment and cohort coverage


| Seed | MAE reduction with training | Relative reduction |
| --- | --- | --- |
| 0 | 0.011988 | 1.99% |
| 1 | 0.007747 | 1.29% |
| 2 | 0.006778 | 1.14% |


Across seeds the matched strict-control improvement is **0.008838 MAE / 1.48%**,
with a conditional athlete interval of 0.51%-2.49%. This is incremental
predictive evidence, not a causal effect of training. The benefit does not
restore supervised performance. Point improvements occur in readiness,
fatigue, sleep quality, stress and soreness; sleep duration and mood do not
improve relative to the strict JEPA control.


| Cohort | Windows | Training+wellness MAE | Strict wellness-only MAE |
| --- | --- | --- | --- |
| inclusive | 2607 | 0.589958 +/- 0.004780 | 0.598796 +/- 0.005831 |
| training_present | 2523 | 0.591128 +/- 0.004653 | 0.600599 +/- 0.005793 |
| no_training_history | 84 | 0.644771 +/- 0.003796 | 0.646695 +/- 0.009220 |


No-training-history results cover only 84 windows and a different athlete mix.
Although both models have no training token in these windows, their learned
weights were fitted on different histories in the full training cohort.
Different scores therefore do not imply leaked training information. Equal-
athlete subgroup means need not be a window-weighted decomposition of the
inclusive score. All subgroup keys are matched.

## Secondary readouts and athlete strata


| Input | Predicted-future probe | Context h probe | Separately fitted train-mean-demeaned probe |
| --- | --- | --- | --- |
| both | 0.589958 +/- 0.004780 | 0.594369 +/- 0.008310 | 0.612019 +/- 0.002269 |
| wellness_only | 0.598796 +/- 0.005831 | 0.599817 +/- 0.006131 | 0.613605 +/- 0.001632 |


The context probe does not recover supervised performance at the selected
checkpoint. The gap therefore cannot be attributed solely to the predictor
readout, although the experiment does not identify which objective, target or
EMA choice causes it. Separately fitted residual probes perform worse, offering
no compelling evidence of preserved within-athlete forecasting. Residual
fitting changes the prediction task and adds train-only mean offsets; it is
not proof that the primary representation is merely an identity lookup.


| Input | Stratum | Athletes / windows | Primary MAE |
| --- | --- | --- | --- |
| both | known_training_athlete | 43 / 2,455 | 0.593559 +/- 0.004427 |
| both | newly_appearing_athlete | 4 / 152 | 0.551245 +/- 0.008583 |
| wellness_only | known_training_athlete | 43 / 2,455 | 0.600743 +/- 0.005826 |
| wellness_only | newly_appearing_athlete | 4 / 152 | 0.577863 +/- 0.010296 |


Known means an athlete contributed eligible training forecast windows. New
athletes comprise only four validation IDs; their lower point error cannot
establish population transfer or defeat identity concerns. Representations
and ID keys are saved for later identity analysis, but no identity classifier
or dynamics claim is made here.

## Raw-unit errors

The following are equal-athlete raw MAE/RMSE, seed mean +/- sample SD.
Sleep duration is in hours; other variables retain their recorded score units.
RMSE is computed for each athlete and then averaged equally over athletes,
not the square root of a pooled population MSE. Full sample-weighted and
training-present/no-training results are in raw_unit_seed_summary.csv and
per_variable_metrics.csv.


| Variable | Training+wellness MAE | Training+wellness RMSE | Strict wellness-only MAE | Strict wellness-only RMSE |
| --- | --- | --- | --- | --- |
| readiness | 0.821971 +/- 0.005902 | 1.077155 +/- 0.007870 | 0.843432 +/- 0.016898 | 1.112186 +/- 0.013927 |
| fatigue | 0.396841 +/- 0.003706 | 0.505503 +/- 0.003774 | 0.405428 +/- 0.004747 | 0.514325 +/- 0.003516 |
| sleep_duration | 0.716309 +/- 0.011148 | 1.011116 +/- 0.009377 | 0.712761 +/- 0.001920 | 1.010009 +/- 0.000947 |
| sleep_quality | 0.470718 +/- 0.001316 | 0.621049 +/- 0.003506 | 0.471446 +/- 0.004065 | 0.623879 +/- 0.004936 |
| stress | 0.242272 +/- 0.001389 | 0.347318 +/- 0.001822 | 0.245823 +/- 0.006837 | 0.350409 +/- 0.006170 |
| soreness | 0.470108 +/- 0.020295 | 0.577883 +/- 0.015170 | 0.492282 +/- 0.016056 | 0.585956 +/- 0.010611 |
| mood | 0.273528 +/- 0.010003 | 0.388854 +/- 0.009755 | 0.273027 +/- 0.006469 | 0.387281 +/- 0.003524 |


## Latent stability and collapse

Selected validation checkpoints have the following diagnostics. Rank is the
entropy effective rank of **centered normalized covariance**, not a threshold
for meaningful physiology. Ratio is 4 times the average coordinate SD after
L2 normalization. Cosine is the exact average over distinct example pairs.


| Input / seed | Latent | Mean norm | Normalized SD ratio | Centered rank | Pair cosine |
| --- | --- | --- | --- | --- | --- |
| both / 0 | context | 2.0265 | 0.7057 | 7.4202 | 0.4730 |
| both / 0 | prediction | 4.6414 | 0.8963 | 3.6402 | 0.1483 |
| both / 0 | target | 4.2541 | 0.9538 | 5.2315 | 0.0716 |
| both / 1 | context | 2.2397 | 0.8520 | 6.0249 | 0.2391 |
| both / 1 | prediction | 5.3077 | 0.9263 | 2.9959 | 0.0848 |
| both / 1 | target | 4.6206 | 0.9668 | 4.5027 | 0.0343 |
| both / 2 | context | 2.1744 | 0.8796 | 6.8532 | 0.2034 |
| both / 2 | prediction | 4.2316 | 0.9175 | 3.5933 | 0.0796 |
| both / 2 | target | 4.3268 | 0.9571 | 5.1272 | 0.0277 |
| wellness_only / 0 | context | 2.0909 | 0.7097 | 6.2023 | 0.4649 |
| wellness_only / 0 | prediction | 4.6560 | 0.8981 | 3.3698 | 0.1391 |
| wellness_only / 0 | target | 4.1378 | 0.9535 | 5.1333 | 0.0660 |
| wellness_only / 1 | context | 2.3216 | 0.8401 | 5.7201 | 0.2407 |
| wellness_only / 1 | prediction | 5.1690 | 0.9323 | 3.2447 | 0.0666 |
| wellness_only / 1 | target | 4.3541 | 0.9647 | 4.9544 | 0.0286 |
| wellness_only / 2 | context | 2.1379 | 0.8935 | 5.8045 | 0.1754 |
| wellness_only / 2 | prediction | 4.0783 | 0.9267 | 3.6257 | 0.0677 |
| wellness_only / 2 | target | 3.8618 | 0.9619 | 5.1783 | 0.0211 |


All 684 train/validation diagnostic records across 114 checkpoint evaluations
have nonzero centered effective rank. **No constant collapse occurred.**
Selected predictions have rank about 3.00-3.64 and normalized SD ratios
0.896-0.932: variance is preserved, but covariance is concentrated in a few
directions. This anisotropy may restrict readout quality; it does not identify
a mechanism or justify changing the loss without a later controlled study.


| Latent | Minimum rank over all evaluated splits/checkpoints | Minimum normalized SD ratio |
| --- | --- | --- |
| context | 3.3583 | 0.5586 |
| prediction | 2.3232 | 0.6881 |
| target | 3.8999 | 0.8249 |


Every 16-coordinate raw SD vector, normalized SD vector, normalized covariance
eigenvalue spectrum and raw covariance spectrum is reported in
[latent_diagnostics.csv](../../analysis/jepa_attention_h7/latent_diagnostics.csv)
for context, prediction and target on both splits, with selected checkpoints
marked. Per-epoch alignment, both variance penalties, total loss, raw norms,
pre-clipping gradient norms and optimizer-step counts are retained in each
run's training_history.csv. No NaN/infinite loss, gradient, representation or
probe output occurred; the EMA encoder remained frozen/eval throughout.
Raw norm magnitude is unconstrained by the normalized objective and is not an
alignment success criterion. Rank and diversity do not establish forecasting
quality; the primary probe gives the unfavorable result despite stable latents.

## Recommendation and stopping point

Keep this implementation and its artifacts as an **experimental research
control only**. The current JEPA objective/target/EMA combination is not
justified as the main Synth V0 forecasting method. The validated supervised
concat/attention and simple GRU remain better forecasting references. Any next
JEPA study should investigate representation/readout and objective/EMA/target
mechanics before adding modalities, without assuming which component is at
fault. No loss coefficients, width, history, target, covariance penalty or
backbone were changed in response to these results.

The requested JEPA stage is complete and stopped. The final test remains
unscored. No sensor, coach text, force-curve or additional model work follows.


## Artifacts and reproduction

Results are under [analysis/jepa_attention_h7](../../analysis/jepa_attention_h7/).
Required files are protocol.json, training_config.json, model_summary.json,
parameter_counts.json, validation_metrics.csv, per_variable_metrics.csv,
seed_summary.csv, probe_metrics.csv, latent_diagnostics.csv,
predictions_validation.csv, representations_train.npz,
representations_validation.npz, checkpoint_manifest.json and verification.json.
Additional files preserve raw-unit and probe/stratum seed summaries, paired
athlete intervals, identical manifests/scaler, train-only demeaning offsets,
coverage, six checkpoints, per-epoch losses and per-seed arrays/probes. No test
predictions or representations are written.

From `F:/synth/synth` in the existing CPU environment:

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru tests.test_supervised_attention tests.test_jepa_attention -v
python run_jepa_attention.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --attention ../analysis/supervised_attention_h7 --out ../analysis/jepa_attention_h7
python tools/verify_jepa_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/jepa_attention_h7
```

Dependencies remain requirements-mlp.txt: Python 3.12.14, PyTorch 2.8.0+cpu,
NumPy 2.3.5 and pandas 3.0.1. No new packages were installed.
