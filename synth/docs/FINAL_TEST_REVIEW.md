# Synth SoccerMon V0: locked final test

**Final preflight passed. The one-time test is complete: 1,671 targets from
45 athletes, dated October 8 through December 31, 2021.** Thirty previously
selected neural checkpoints and seven frozen baselines produced 37 forecast
groups on identical keys. No model, scaler, probe or ridge component was fitted
or selected during this stage. The primary model remains supervised attention
with training + wellness.

JEPA future-latent prediction was the original Synth hypothesis. MLP, simple
GRU, supervised attention and encoded concat were added later as diagnostic
models and controls. Supervised attention is the locked scalable backbone
control; its role does not rewrite the original representation-learning goal.

The lowest **model-family mean** belongs to encoded concat, 0.585765. Attention
scores 0.589111 +/- 0.004739, versus 0.598357 for the seven-day mean. Attention's
1.55% point improvement over that baseline has an athlete interval crossing
zero. Reported training history improves attention by 1.06%, with a paired
interval excluding zero. Current JEPA forecasting remains worse than supervised
attention. No primary model or seed is changed in response to these results.

## Preflight, identity and execution

All checks completed before test inputs or predictions were generated:

- exact saved H7 keys and dates.
- no development overlap.
- purge/calendar/source-row integrity.
- pipeline/source/development/code hashes.
- unique-training-day scaler provenance.
- validation-selected checkpoints and ridge alphas.
- all selected inference reproduces validation.
- prior stages attest no final-test scoring.
- historical requires_grad flags preserved.
- all 24 supervised standardized validation arrays bitwise identical.
- runtime matches resolved diagnosis.
- eval/no-grad, shuffle=False, exact manifest order.

The exact H7 history is target day minus seven through minus one. Test
histories begin no earlier than October 1; October 1-7 targets are purged. There
is no overlap with train/validation window keys or athlete/date forecast keys.
All prior artifact, raw source, model source, configuration and manifest hashes
match. Each checkpoint is the already-recorded validation-best epoch; the
minimum-history check confirms that choice without performing selection again.
All 30 raw validation replays pass the predeclared standardized prediction
tolerance of 1e-6 and primary MAE tolerance of 1e-10. All 24 supervised float32
validation arrays reproduce bitwise. Maximum raw CSV replay difference is
1.78e-15.
Tolerance is unchanged from the validation-only diagnosis.

Normalization uses the saved mean/population SD on 18,613
unique permitted training calendar rows from 46 athletes,
ending 2021-06-30. Its fit-row fingerprint was verified, without
estimating means or SDs again. All model scalers and development manifests are
byte-identical. Frozen athlete/population means, ridge coefficients and selected
alphas, and JEPA probe coefficients/alphas were loaded from prior artifacts.

Execution: Python 3.12.14, PyTorch 2.8.0+cpu,
NumPy 2.3.5, pandas 3.0.1; CPU float32 neural
weights/inputs, float64 inverse scaling and probes. Torch compute threads =
1, interop threads = 20.
Deterministic algorithms are enabled, warn-only is false. Every module is in
eval mode and all inference runs inside torch.no_grad(). Historical parameter
requires_grad flags are preserved, including frozen JEPA target parameters.
No blanket freezing is applied. There is no DataLoader: shuffle=False, zero
workers, exact saved forecast-key order and contiguous batches of 128. Seeds
0/1/2 were reset before each checkpoint reload. No recurrent state is carried
between windows; no future wellness or EMA target branch enters JEPA forecasts.

Loaded tensor-state digests and checkpoint/probe/scaler/source hashes remain
unchanged after inference. No optimizer, backward, EMA update, training, refit,
clipping, averaging of checkpoints or seed ensemble occurred. The global
one-time marker prevents a second run even with a different output directory.

The previous stopped attempt and validation-only diagnosis are preserved in
[the reproducibility history](F:/synth/analysis/final_test_h7/reproducibility_history.md); the original
failure JSON remains unchanged. That earlier failure occurred before test
inference. The present run added the previously frozen strict concat, GRU and
MLP controls before any test scoring, without changing the original numerical
policy or model implementations.

| Identity | SHA-256 |
| --- | --- |
| Training normalization | 1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33 |
| Exact test manifest | 8d29b78b96ee118a01f23aa4bdf4599dd3abc289ef7caa6cf6a2941a9c3482b3 |
| Final protocol | a4f0d5d137c2d62d046d458a2ee4fba8ae6694547834e665a56d7664e2d8db6e |
| Final environment | c9b84c59227d6cb9ca1f79d707d1190f0129559ea9ed359631930f12d72ac318 |
| Validation-only resolution | 9bc17ea42887c64247ee58864fc1136c42697038fbcebf9f868ec68e84534f66 |
| Global one-time marker | 8e6a96080eb07355df81b451b253899980cc82e3ab60f84f8211ca2b5f945985 |
| pipeline protocol/config | 08bfad15a2e8b05d00c14d9042b77f02c223c15672e73f4c9f956345b3e16e5e |
| baselines protocol/config | 152ed4813ed95621f6904cf968717d61ef3abf33570da95bb1405d01d6c07926 |
| mlp protocol/config | 763f7ac108e0368d293e1d9237c69fe17dd1477bf1c9084fc406722e261b600e |
| gru protocol/config | a735b32cf6fc0f56d98d262e00a846739e8d4a8c4062b5fd40d60ec96f74b631 |
| attention protocol/config | a3f5fd5a8381f4f3e53516cc0e01dc711622d1b2f8082950d33b8a1c7ae4939a |
| jepa protocol/config | 266fd951ab4c60154d3f9d474d07648588727cd210d9cd8dc828c3ff15f01684 |

Git HEAD: `f2b5b4e56a42a5c7b46a13fa6cc1c6cdd4b6a73e`. Neural-stage and evaluation
files are uncommitted; exact per-file hashes identify the executed versions.
Git status, backend builds and runtime details are in [environment.json](F:/synth/analysis/final_test_h7/environment.json).
Complete artifact/source identity maps are in [input_identity.json](F:/synth/analysis/final_test_h7/input_identity.json),
[model_manifest.json](F:/synth/analysis/final_test_h7/model_manifest.json) and [checkpoint_manifest.json](F:/synth/analysis/final_test_h7/checkpoint_manifest.json).

## Primary and secondary standardized test metrics

Lower is better. The primary endpoint first computes MAE per athlete
and variable, averages athletes equally, divides by the frozen training SD,
then averages the seven variables. Equal-athlete RMSE first takes each athlete's
RMSE, then averages athletes; it is not square root of pooled athlete MSE.
Sample-weighted errors use all windows equally. Each neural entry is the mean
of three individual-fit scores; +/- is sample SD with ddof=1. Seeds are repeated
fits, not independent athletes. Deterministic baselines have no seed SD.

| Frozen configuration | Equal-athlete MAE (primary) | Equal-athlete RMSE | Sample MAE | Sample RMSE |
| --- | --- | --- | --- | --- |
| attention_both | 0.589111 +/- 0.004739 | 0.772888 | 0.582407 | 0.844584 |
| attention_wellness_only | 0.595419 +/- 0.000302 | 0.777049 | 0.588888 | 0.849455 |
| concat_both | 0.585765 +/- 0.000184 | 0.769948 | 0.579694 | 0.843882 |
| concat_wellness_only | 0.592602 +/- 0.003901 | 0.776434 | 0.586626 | 0.849700 |
| gru_both | 0.591781 +/- 0.004414 | 0.772105 | 0.581773 | 0.839831 |
| gru_wellness_only | 0.593600 +/- 0.000943 | 0.773608 | 0.585232 | 0.844513 |
| mlp_both | 0.605899 +/- 0.002657 | 0.785301 | 0.594828 | 0.850369 |
| mlp_wellness_only | 0.607325 +/- 0.002420 | 0.786168 | 0.595667 | 0.851347 |
| jepa_both | 0.615212 +/- 0.011427 | 0.797215 | 0.616420 | 0.880876 |
| jepa_wellness_only | 0.621183 +/- 0.006611 | 0.801667 | 0.620980 | 0.881940 |
| rolling_mean_7d | 0.598357 | 0.807790 | 0.569659 | 0.870775 |
| rolling_mean_3d | 0.614245 | 0.864236 | 0.580766 | 0.929725 |
| persistence | 0.617890 | 0.949788 | 0.583524 | 1.039507 |
| ridge_both | 0.598156 | 0.775472 | 0.583818 | 0.834939 |
| ridge_wellness_only | 0.601762 | 0.780103 | 0.587768 | 0.840111 |
| athlete_mean | 0.649203 | 0.824602 | 0.661572 | 0.952815 |
| population_mean | 0.793493 | 0.954711 | 0.829330 | 1.105891 |

## Seed-specific results and checkpoint identities

| Configuration | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD |
| --- | --- | --- | --- | --- | --- |
| attention_both | 0.588085 | 0.584970 | 0.594279 | 0.589111 | 0.004739 |
| attention_wellness_only | 0.595576 | 0.595611 | 0.595071 | 0.595419 | 0.000302 |
| concat_both | 0.585973 | 0.585700 | 0.585622 | 0.585765 | 0.000184 |
| concat_wellness_only | 0.588629 | 0.592749 | 0.596427 | 0.592602 | 0.003901 |
| gru_both | 0.586811 | 0.593284 | 0.595247 | 0.591781 | 0.004414 |
| gru_wellness_only | 0.592518 | 0.594037 | 0.594245 | 0.593600 | 0.000943 |
| mlp_both | 0.607155 | 0.602846 | 0.607695 | 0.605899 | 0.002657 |
| mlp_wellness_only | 0.610060 | 0.606453 | 0.605462 | 0.607325 | 0.002420 |
| jepa_both | 0.612172 | 0.627852 | 0.605612 | 0.615212 | 0.011427 |
| jepa_wellness_only | 0.625501 | 0.624476 | 0.613572 | 0.621183 | 0.006611 |

All epochs below were selected on validation before this run. Strict
wellness-only retains exact target keys and removes training values, validity
masks, training tokens and training observed/seen/gap metadata. No training
information enters the strict input. JEPA uses the saved selected prediction
ridge probe; neither representation nor probe was refitted.

| Configuration | Seed | Validation-selected epoch | Parameters (including frozen target) | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- |
| attention_both | 0 | 56 | 5479 | 6c339ad400a1df0827aa2050ff9621f21f06eb8dfca7ef0be86ab987e26fba23 |
| attention_both | 1 | 77 | 5479 | 4169a0b76048b9ae5c811c11ba2430fa9647b55dd234ef939212783970c95299 |
| attention_both | 2 | 36 | 5479 | 63eb1da00f5e46f3821f62d88b2fde619ad2b2208d0bec3ddc48a6b3869ef42e |
| attention_wellness_only | 0 | 50 | 5479 | 1acd6e3195d7984af2a6b87c6193228ab74dfecf83c919663a87fcacd178e6fb |
| attention_wellness_only | 1 | 77 | 5479 | 2cc15fa99048768651e931bab4c3e2d3f2a0211d2753ec8ae6d8af9aeccc70cf |
| attention_wellness_only | 2 | 71 | 5479 | d2636cac2e4f63c253452d220bcc80b194714b392ec1746a7ab2dea1ab77e6c2 |
| concat_both | 0 | 56 | 4167 | 693d412d62687510c5a7eaf4ea146e207cdb899a8357d5050d226c5a45ce752e |
| concat_both | 1 | 47 | 4167 | 8ff368cca5c2387accd622aa5c399e120ac86d8ba97dd8fde1a063937a947c97 |
| concat_both | 2 | 37 | 4167 | 97974c1c670b0a4bc1e228f37c7fbe592dc4c7d99d931c939a65b96a23a996da |
| concat_wellness_only | 0 | 56 | 4167 | 8db7cabd8e9608325db525c8f3ce9d676a1d868c7f193be28dc286e97b632698 |
| concat_wellness_only | 1 | 62 | 4167 | bcd93e6fbe86cea9921267d9c94c4fce919205ebbc3450d17004cae844dfb209 |
| concat_wellness_only | 2 | 26 | 4167 | 28e452ce4fd27a7ca83553f4ab7650ef4007a59cf620bf8fd6cb0f9feaa9db6d |
| gru_both | 0 | 23 | 2231 | ba7695353e646b4c6f6e15728f5860ddd54f00905281de7baef17a4dd9479d19 |
| gru_both | 1 | 25 | 2231 | 72ad9beb7460ea0f3e2a337ba2bf624d643fed6f39394ecbb7ae63a598a6a470 |
| gru_both | 2 | 40 | 2231 | 55020b8ce47b0095acf6bf4d2a5d0907d36861619774665e27c0c8f0fc156cf5 |
| gru_wellness_only | 0 | 27 | 2231 | b066240b312ef364f75b803787ecc114834af8a527d29479700d87669968f862 |
| gru_wellness_only | 1 | 25 | 2231 | a266d40be463a54b4b3f3686176a6708f0d6a52e471cfc12f75d91d9e39fdcbf |
| gru_wellness_only | 2 | 40 | 2231 | d1be02ffb1b9c239e722e7beb6a5a585889f7f95ebbd6480482a8d4501ce55e5 |
| mlp_both | 0 | 13 | 3079 | 1ecf6d3ee0bc77c54c13647dce57b6fc40dbba8e9d1cfa9b5211ae35042fc6a0 |
| mlp_both | 1 | 7 | 3079 | 79b433036810ed76cc3830155a6055728e60fd3c8fda0007bfadcbd58e0bd30a |
| mlp_both | 2 | 9 | 3079 | 00466cd183e682e137f4eee55b8eef696077ffd10c3f1d6d219e071094ff9e81 |
| mlp_wellness_only | 0 | 12 | 3079 | 1b4a431c6162b1839c09e5b2a2483adf5a51e8870053d13eee1b04ff2645072b |
| mlp_wellness_only | 1 | 25 | 3079 | 490b74c6430efe9a1b9b579f0bcea79be7c5f1fb5bde8751b918de01681619c2 |
| mlp_wellness_only | 2 | 19 | 3079 | f152639e27e1c82c04079f0a4f602d73da1b1430773c8a8f70a79e71db4f6f72 |
| jepa_both | 0 | 65 | 6176 | 1e6f4486255491f39f34de5083f4690fc97d5c8eb4c13656d18a1d2894c61f16 |
| jepa_both | 1 | 95 | 6176 | 3be9d6a7880f89aa8a02fc9d618741f991c5c3970f327944ec973c6e465612d9 |
| jepa_both | 2 | 80 | 6176 | db7638a583c16fa9d8ed3b67a88d51a48ed5d0a605bfd762af0daddc68b2a130 |
| jepa_wellness_only | 0 | 65 | 6176 | 6e92b9973ca64071c07ebd11628f84c82c30274fa1ce5207df99a5dae215f877 |
| jepa_wellness_only | 1 | 90 | 6176 | 18199a89944ca396f50091972d6a731749f346939504225179beed2263c7b571 |
| jepa_wellness_only | 2 | 50 | 6176 | 689812adad5b07fa5702bd072bf2dd4386509a717cd714712719cfa36ab7201d |

Full absolute checkpoint paths, JEPA probe hashes/alphas, historical
parameter flags and loaded state digests are recorded in the checkpoint
manifest. The model manifest also records all baseline artifact paths/hashes
and ridge alphas. MLP has 3,079 parameters; GRU 2,231; encoded concat 4,167;
supervised attention 5,479; JEPA 6,176 including its 544 frozen target parameters.

## Matched comparisons and athlete uncertainty

Every comparison uses identical keys. Delta is model minus reference
in standardized MAE; a negative value favors the left model. Relative delta is
100 * delta / reference. Absolute magnitude is |delta|. Each interval uses the
fixed 1,000 paired whole-athlete draws with seed 1729; an athlete's complete
trajectory is resampled together. Individual-seed errors are averaged before
athlete bootstrapping, without ensembling predictions. Seed directions are
shown separately and are not treated as additional subjects. Intervals are
conditional on these fitted models and this period; they do not include full
model-fitting uncertainty or correct for multiple comparisons.

| Comparison | Delta | Absolute magnitude | Relative delta | Paired athlete 95% interval | Seed directions |
| --- | --- | --- | --- | --- | --- |
| attention_both vs attention_wellness_only | -0.006308 | 0.006308 | -1.06% | [-0.011283, -0.001237] | 0: lower, 1: lower, 2: lower |
| attention_both vs concat_both | +0.003346 | 0.003346 | +0.57% | [-0.000111, +0.007330] | 0: higher, 1: lower, 2: higher |
| attention_both vs gru_both | -0.002670 | 0.002670 | -0.45% | [-0.007188, +0.002096] | 0: higher, 1: lower, 2: lower |
| attention_both vs rolling_mean_7d | -0.009245 | 0.009245 | -1.55% | [-0.038522, +0.022362] | 0: lower, 1: lower, 2: lower |
| attention_both vs persistence | -0.028779 | 0.028779 | -4.66% | [-0.072036, +0.011463] | 0: lower, 1: lower, 2: lower |
| attention_both vs jepa_both | -0.026101 | 0.026101 | -4.24% | [-0.037373, -0.014929] | 0: lower, 1: lower, 2: lower |
| concat_both vs gru_both | -0.006016 | 0.006016 | -1.02% | [-0.011154, -0.001434] | 0: lower, 1: lower, 2: lower |
| concat_both vs rolling_mean_7d | -0.012592 | 0.012592 | -2.10% | [-0.040972, +0.019743] | 0: lower, 1: lower, 2: lower |
| mlp_both vs gru_both | +0.014118 | 0.014118 | +2.39% | [+0.008038, +0.020740] | 0: higher, 1: higher, 2: higher |
| mlp_both vs attention_both | +0.016788 | 0.016788 | +2.85% | [+0.009483, +0.024410] | 0: higher, 1: higher, 2: higher |
| rolling_mean_7d vs persistence | -0.019533 | 0.019533 | -3.16% | [-0.044356, +0.006148] | baseline: lower |
| concat_both vs concat_wellness_only | -0.006836 | 0.006836 | -1.15% | [-0.011869, -0.002085] | 0: lower, 1: lower, 2: lower |
| gru_both vs gru_wellness_only | -0.001819 | 0.001819 | -0.31% | [-0.007433, +0.002958] | 0: lower, 1: lower, 2: higher |
| mlp_both vs mlp_wellness_only | -0.001426 | 0.001426 | -0.23% | [-0.005908, +0.002768] | 0: lower, 1: lower, 2: higher |
| jepa_both vs jepa_wellness_only | -0.005971 | 0.005971 | -0.96% | [-0.011464, +0.000498] | 0: lower, 1: higher, 2: lower |

Reported training history provides **incremental predictive information**
for attention: MAE decreases by 0.006308 (1.06%), interval [-0.011283, -0.001237],
and every seed improves. The training-present subgroup also improves over the
strict attention control by 0.007614 (1.32%), interval [-0.013042, -0.002611].
This is an association with reported training history, not a causal training
effect. The ablation jointly changes exposure values, report masks and reporting
metadata; it cannot attribute the gain solely to physiological training load.
Concat has a similar small training gain; GRU, MLP and JEPA training-gain
intervals include zero.

Attention does **not** beat concat: its family mean is 0.003346 higher (0.57%
worse), and it loses in seeds 0 and 2. The interval [-0.000111, 0.007330] crosses
zero, so it does not establish concat superiority either. Cross-attention remains
useful for scalable variable-modality architecture, but SoccerMon does not
establish predictive superiority over concat. This architectural rationale is
not an empirical sensor benefit. Attention's small mean advantage over GRU is
also uncertain; concat is lower than GRU in all seeds with a paired interval
below zero.

Attention beats the seven-day mean and persistence on the inclusive point
estimate in all seeds, but both paired intervals cross zero. MLP is worse than
the seven-day mean (0.605899 vs 0.598357), and worse than GRU and attention in
all seeds with intervals above zero. The flattened nonlinear baseline does not
show a forecasting improvement. The supervised temporal controls outperform
that MLP, without establishing a reliable gain over the strong rolling baseline.

JEPA remains worse than supervised attention in every seed. Attention minus
JEPA is -0.026101, interval [-0.037373, -0.014929]; JEPA MAE is 4.43% higher using
attention as denominator. Frozen probe forecasting is the relevant comparison.
Latent loss or absence of collapse does not reverse this result. The current
JEPA objective is not supported as the best V0 forecasting method.

Encoded concat has the lowest mean across prespecified model families. Attention
seed 1 has the lowest individual frozen-checkpoint score (0.584970); that fact
does not authorize selecting that seed or replacing the primary model. All
three seeds remain reported, and no test-driven ensemble or switch is made.

## Raw-unit errors for the seven variables

Entries are equal-athlete **MAE / RMSE**, averaged over individual seeds
for neural models. Sleep duration is in hours; other variables use their original
questionnaire units. Averaging raw errors across variables is avoided because
units differ. Every seed, sample-weighted raw MAE/RMSE, standardized per-variable
metrics and seed SDs remain in the linked CSV artifacts.

### Neural configurations

| Configuration | Readiness | Fatigue | Sleep hours | Sleep quality | Stress | Soreness | Mood |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attention_both | 0.8460 / 1.1002 | 0.4169 / 0.5349 | 0.7577 / 1.0378 | 0.4536 / 0.5924 | 0.2495 / 0.3367 | 0.4234 / 0.5270 | 0.2596 / 0.3458 |
| attention_wellness_only | 0.8680 / 1.1153 | 0.4262 / 0.5411 | 0.7631 / 1.0419 | 0.4568 / 0.5942 | 0.2470 / 0.3340 | 0.4348 / 0.5351 | 0.2545 / 0.3426 |
| concat_both | 0.8490 / 1.1039 | 0.4160 / 0.5344 | 0.7595 / 1.0405 | 0.4522 / 0.5897 | 0.2448 / 0.3316 | 0.4251 / 0.5274 | 0.2481 / 0.3374 |
| concat_wellness_only | 0.8688 / 1.1221 | 0.4246 / 0.5438 | 0.7583 / 1.0370 | 0.4554 / 0.5912 | 0.2472 / 0.3340 | 0.4344 / 0.5361 | 0.2479 / 0.3392 |
| gru_both | 0.8334 / 1.0943 | 0.4198 / 0.5313 | 0.7640 / 1.0432 | 0.4595 / 0.5924 | 0.2471 / 0.3326 | 0.4259 / 0.5276 | 0.2647 / 0.3487 |
| gru_wellness_only | 0.8628 / 1.1195 | 0.4195 / 0.5327 | 0.7587 / 1.0378 | 0.4569 / 0.5920 | 0.2438 / 0.3293 | 0.4383 / 0.5340 | 0.2585 / 0.3444 |
| mlp_both | 0.8796 / 1.1452 | 0.4265 / 0.5384 | 0.7730 / 1.0406 | 0.4738 / 0.6055 | 0.2601 / 0.3438 | 0.4378 / 0.5383 | 0.2575 / 0.3464 |
| mlp_wellness_only | 0.8950 / 1.1406 | 0.4266 / 0.5397 | 0.7712 / 1.0406 | 0.4704 / 0.6032 | 0.2536 / 0.3388 | 0.4467 / 0.5467 | 0.2598 / 0.3505 |
| jepa_both | 0.9120 / 1.1645 | 0.4317 / 0.5407 | 0.7677 / 1.0449 | 0.4708 / 0.6054 | 0.2710 / 0.3593 | 0.4552 / 0.5544 | 0.2589 / 0.3555 |
| jepa_wellness_only | 0.9270 / 1.1737 | 0.4325 / 0.5424 | 0.7707 / 1.0506 | 0.4610 / 0.6004 | 0.2751 / 0.3622 | 0.4751 / 0.5633 | 0.2631 / 0.3592 |

### Frozen non-neural baselines

| Configuration | Readiness | Fatigue | Sleep hours | Sleep quality | Stress | Soreness | Mood |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rolling_mean_7d | 0.8608 / 1.1389 | 0.4445 / 0.5675 | 0.8204 / 1.1024 | 0.4799 / 0.6316 | 0.2145 / 0.3195 | 0.4349 / 0.5815 | 0.2266 / 0.3415 |
| rolling_mean_3d | 0.8713 / 1.1955 | 0.4506 / 0.6173 | 0.8855 / 1.1876 | 0.4861 / 0.6718 | 0.2252 / 0.3470 | 0.4383 / 0.6156 | 0.2234 / 0.3638 |
| persistence | 0.8809 / 1.2943 | 0.4433 / 0.6742 | 0.9574 / 1.3505 | 0.4883 / 0.7478 | 0.2235 / 0.3835 | 0.4174 / 0.6571 | 0.2132 / 0.3893 |
| ridge_both | 0.8252 / 1.0756 | 0.4181 / 0.5316 | 0.7762 / 1.0468 | 0.4831 / 0.6102 | 0.2509 / 0.3309 | 0.4223 / 0.5289 | 0.2684 / 0.3538 |
| ridge_wellness_only | 0.8426 / 1.0968 | 0.4161 / 0.5324 | 0.7715 / 1.0431 | 0.4847 / 0.6132 | 0.2501 / 0.3310 | 0.4323 / 0.5374 | 0.2723 / 0.3562 |
| athlete_mean | 1.0322 / 1.2781 | 0.4118 / 0.5309 | 0.7654 / 1.0598 | 0.4676 / 0.6009 | 0.2819 / 0.3603 | 0.5056 / 0.5906 | 0.3234 / 0.3960 |
| population_mean | 1.2252 / 1.4405 | 0.4056 / 0.5939 | 0.8322 / 1.1016 | 0.6144 / 0.7037 | 0.4210 / 0.4811 | 0.5734 / 0.6530 | 0.5013 / 0.5335 |

Attention reduces MAE versus the seven-day mean for readiness, fatigue,
sleep duration, sleep quality and soreness, but has higher stress and mood MAE.
The aggregate result therefore does not imply improvement for every target.

## Subgroup support and results

| Frozen cohort | Windows | Athletes |
| --- | --- | --- |
| inclusive | 1671 | 45 |
| training_present | 1591 | 42 |
| no_training_history | 80 | 18 |
| known_training_athlete | 1486 | 40 |
| newly_appearing_athlete | 185 | 5 |

Subgroups keep the original definitions and weights. Eligible training
forecast windows involve 45 athletes, whereas normalization fit rows involve 46.
"Known training athlete" means an athlete contributed eligible training forecast
windows. "Newly appearing athlete" means no eligible training forecast windows;
it is not a claim of first appearance during the test period. Of its five
athletes, four first reported after the training cutoff and all four were already
present during validation. The fifth first reported in February 2020 and
contributed normalization fit rows but no eligible training forecast windows.
Thus this is not a five-athlete fully unseen or test-first-arrival cohort. The
predeclared subgroup was not redefined or rescored after observing results.

The no-training-history subgroup has only 80 windows across 18 athletes, and
the new-to-forecast-training subgroup has only five athletes. Sparse trajectories,
different athlete mixes and overlapping subgroup membership limit claims.
Subgroup means do not combine using window counts to recover the inclusive
equal-athlete metric.

| Configuration | inclusive | training_present | no_training_history | known_training_athlete | newly_appearing_athlete |
| --- | --- | --- | --- | --- | --- |
| attention_both | 0.589111 | 0.571121 | 0.625891 | 0.591330 | 0.571360 |
| attention_wellness_only | 0.595419 | 0.578735 | 0.629048 | 0.597357 | 0.579919 |
| concat_both | 0.585765 | 0.568917 | 0.606027 | 0.588481 | 0.564041 |
| concat_wellness_only | 0.592602 | 0.574887 | 0.626568 | 0.595268 | 0.571274 |
| gru_both | 0.591781 | 0.574377 | 0.623876 | 0.593939 | 0.574513 |
| gru_wellness_only | 0.593600 | 0.575706 | 0.630632 | 0.595687 | 0.576908 |
| mlp_both | 0.605899 | 0.588074 | 0.641144 | 0.608854 | 0.582263 |
| mlp_wellness_only | 0.607325 | 0.586066 | 0.662402 | 0.609814 | 0.587413 |
| jepa_both | 0.615212 | 0.601500 | 0.655340 | 0.617121 | 0.599942 |
| jepa_wellness_only | 0.621183 | 0.604730 | 0.658935 | 0.623540 | 0.602326 |
| rolling_mean_7d | 0.598357 | 0.562982 | 0.707301 | 0.600635 | 0.580130 |
| rolling_mean_3d | 0.614245 | 0.582079 | 0.717145 | 0.616222 | 0.598432 |
| persistence | 0.617890 | 0.585320 | 0.766432 | 0.620322 | 0.598430 |
| ridge_both | 0.598156 | 0.585460 | 0.604370 | 0.599408 | 0.588141 |
| ridge_wellness_only | 0.601762 | 0.586240 | 0.624352 | 0.602844 | 0.593105 |
| athlete_mean | 0.649203 | 0.643559 | 0.648915 | 0.645606 | 0.677983 |
| population_mean | 0.793493 | 0.788755 | 0.742509 | 0.810396 | 0.658273 |

Attention's advantage over the seven-day mean is not uniform: on
training-present histories it scores 0.571121 versus 0.562982, a 1.45% higher
MAE, with interval [-0.015868, 0.037734]. On no-training histories it scores
0.625891 versus 0.707301, but interval [-0.168152, 0.011565] includes zero.
These subgroup distributions and equal-athlete weights differ; they do not
establish a mechanism explaining the inclusive gain. Attention versus strict
attention on no-training histories also has an interval crossing zero. Distinct
fits can differ even when that subset carries no direct training observations.
All subgroup seed SDs, raw/standardized errors and paired intervals are saved;
there is no broad claim from the five-athlete subgroup.

## Validation versus test shift

Validation and test are separate periods and targets; their difference
is descriptive, not a paired performance test or a basis for further tuning.

| Configuration | Validation MAE | Test MAE | Test minus validation | Relative shift |
| --- | --- | --- | --- | --- |
| attention_both | 0.564456 | 0.589111 | +0.024655 | +4.37% |
| attention_wellness_only | 0.574196 | 0.595419 | +0.021223 | +3.70% |
| concat_both | 0.563326 | 0.585765 | +0.022439 | +3.98% |
| concat_wellness_only | 0.573908 | 0.592602 | +0.018694 | +3.26% |
| gru_both | 0.567799 | 0.591781 | +0.023982 | +4.22% |
| gru_wellness_only | 0.574218 | 0.593600 | +0.019382 | +3.38% |
| mlp_both | 0.577964 | 0.605899 | +0.027935 | +4.83% |
| mlp_wellness_only | 0.582601 | 0.607325 | +0.024723 | +4.24% |
| jepa_both | 0.589958 | 0.615212 | +0.025254 | +4.28% |
| jepa_wellness_only | 0.598796 | 0.621183 | +0.022387 | +3.74% |
| rolling_mean_7d | 0.573332 | 0.598357 | +0.025025 | +4.36% |
| rolling_mean_3d | 0.592138 | 0.614245 | +0.022107 | +3.73% |
| persistence | 0.607782 | 0.617890 | +0.010108 | +1.66% |
| ridge_both | 0.580501 | 0.598156 | +0.017655 | +3.04% |
| ridge_wellness_only | 0.585946 | 0.601762 | +0.015816 | +2.70% |
| athlete_mean | 0.628816 | 0.649203 | +0.020388 | +3.24% |
| population_mean | 0.779871 | 0.793493 | +0.013623 | +1.75% |

Every evaluated configuration has higher inclusive MAE on test. This
is consistent with a harder period or changed cohort/reporting distribution;
the experiment does not identify the cause. Validation involved 2,607 windows
and 47 athletes; test involves 1,671 windows and 45 athletes. Relative neural
rankings alone cannot establish transportability across seasons or clubs.

## Verification, artifacts and reproducibility

The 29 synthetic guard/reproducibility tests passed before the final
run, including the added historical-flag rejection test. They do not retrain
study models. The independent saved-artifact audit passed: 37
forecast groups, 61,827 saved rows, 740
raw metric vectors and 75 paired
athlete intervals independently reconstructed. Maximum raw metric roundoff was
1.29e-14, below the 1e-12 audit tolerance.
The audit used only saved forecasts and truth and performed no additional neural
inference or fitting. Hashes were checked before and after the locked run.

- [final_protocol.json](F:/synth/analysis/final_test_h7/final_protocol.json).
- [preflight.json](F:/synth/analysis/final_test_h7/preflight.json).
- [environment.json](F:/synth/analysis/final_test_h7/environment.json).
- [input_identity.json](F:/synth/analysis/final_test_h7/input_identity.json).
- [model_manifest.json](F:/synth/analysis/final_test_h7/model_manifest.json).
- [checkpoint_manifest.json](F:/synth/analysis/final_test_h7/checkpoint_manifest.json).
- [test_window_manifest.csv](F:/synth/analysis/final_test_h7/test_window_manifest.csv).
- [test_metrics.csv](F:/synth/analysis/final_test_h7/test_metrics.csv).
- [per_variable_test_metrics.csv](F:/synth/analysis/final_test_h7/per_variable_test_metrics.csv).
- [seed_test_summary.csv](F:/synth/analysis/final_test_h7/seed_test_summary.csv).
- [raw_unit_seed_summary.csv](F:/synth/analysis/final_test_h7/raw_unit_seed_summary.csv).
- [paired_athlete_intervals.csv](F:/synth/analysis/final_test_h7/paired_athlete_intervals.csv).
- [comparisons_per_seed.csv](F:/synth/analysis/final_test_h7/comparisons_per_seed.csv).
- [subgroup_metrics.csv](F:/synth/analysis/final_test_h7/subgroup_metrics.csv).
- [subgroup_seed_summary.csv](F:/synth/analysis/final_test_h7/subgroup_seed_summary.csv).
- [subgroup_identity_notes.json](F:/synth/analysis/final_test_h7/subgroup_identity_notes.json).
- [predictions_test.csv](F:/synth/analysis/final_test_h7/predictions_test.csv).
- [tests.json](F:/synth/analysis/final_test_h7/tests.json).
- [artifact_validation.json](F:/synth/analysis/final_test_h7/artifact_validation.json).
- [verification.json](F:/synth/analysis/final_test_h7/verification.json).

## Limits and the final Synth V0 conclusion

This is a small observational study with 45 test athletes, correlated
daily windows, overlapping histories and one held-out calendar period. Whole-
athlete resampling handles within-athlete dependence but does not account for
shared team/calendar shocks. The 1,000-draw percentile intervals are approximate;
multiple model/subgroup comparisons are descriptive and unadjusted. Seed SD
reflects only three fixed fits. Target completeness and past-wellness inclusion
restrict the evaluated population; missing reports remain unknown and reporting
availability can itself carry predictive information. Questionnaire targets are
ordinal/self-reported, with low-variation stress/mood variables and different
units. Numerical reproducibility does not prove scientific generalization.

No adjacent-change diagnostic was scored in this final stage. Positive adjacent-
change correlation alone does NOT prove learned dynamics. This test establishes
only level forecasting results under the frozen protocol.

The defensible V0 conclusion supports supervised direct forecasting over the
current JEPA objective with its selected frozen probe. Keep supervised attention
as the fixed scalable backbone control, with encoded concat and the seven-day
mean as mandatory comparators. Concat is the best observed family mean, but no
primary architecture or seed is changed on test. Attention-specific predictive
superiority and a reliable aggregate gain over the seven-day mean are not
established. Reported training history has a small predictive contribution for
attention; this provides no causal training-effect claim.

These data do **not** establish that sensor integration improves forecasting
or justifies a sensor deployment. A separate, preregistered sensor feasibility
study could test coverage, incremental prediction and the modular architecture,
but that is a new experiment requiring new held-out data and its own fixed
protocol. Do not automatically implement sensors, retrain, retune, choose a seed,
alter JEPA or reuse this test for model selection. This stage ends here.
