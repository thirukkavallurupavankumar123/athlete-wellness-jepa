# Synth V0: next-day wellness JEPA

## Current stage: locked final test complete

The explicitly authorized one-time H7 test passed preflight and was scored on
1,671 targets from 45 athletes, using 30 frozen neural checkpoints and seven
frozen baselines. No training, refitting or test-driven selection occurred.
Supervised attention remains the locked primary scalable backbone control:
**0.589111 +/- 0.004739** equal-athlete standardized MAE, versus **0.598357** for
the seven-day mean. That baseline comparison's paired athlete interval includes
zero. Encoded concat has the lowest model-family mean, **0.585765 +/- 0.000184**;
attention-specific superiority is not established. Reported training history
improves attention by 1.06%; the current JEPA forecasting objective remains worse.

JEPA future-latent prediction was the original Synth hypothesis. Supervised
MLP, GRU, attention and concat were added later as diagnostics and controls.
The [final test review](docs/FINAL_TEST_REVIEW.md) records all seeds, checkpoint
identities, raw-unit errors, uncertainty, subgroups and limits. Results are in
`../analysis/final_test_h7/`. The global one-time marker prevents another final
run. The independent artifact verifier operates on saved forecasts only.
**Stop here. No primary model/seed switch, retraining, retuning or sensor
integration follows automatically; any follow-up is a new experiment.**

## Development stages and frozen 16D study

The reviewed V0 architecture is frozen at **16D**. The native adapter, causal
daily table, exact H7 windows, purged splits, train-only normalization and
validation-only non-neural baselines, the small supervised tabular MLP and the
fixed supervised GRU control, supervised cross-attention and bounded encoded
concat controls and the fixed attention JEPA experiment are implemented. Unreported training stays
unknown. Inclusive and training-present cohorts share matched target keys.

```powershell
python -m pip install -r requirements-data.txt
python prepare_soccermon.py --data-root ../data/subjective/subjective --out ../analysis/pipeline_h7
python run_calendar_baselines.py --pipeline ../analysis/pipeline_h7 --out ../analysis/baselines_h7
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines -v
```

Use a Python environment containing NumPy and pandas. This pipeline does not
import the neural runner. Raw pipeline artifacts remain unscaled and hashed.
Local regression counts (train / validation / test):

| Cohort | Train | Validation | Test |
| --- | --- | --- | --- |
| Inclusive: some past wellness | 11,775 | 2,607 | 1,671 |
| Inclusive + training report in history | 11,635 | 2,523 | 1,591 |
| Inclusive + no training report in history | 140 | 84 | 80 |

`athlete_days.csv` stores raw values, validity masks and six metadata fields.
`window_manifest.csv` includes stable forecast keys, each history date/source
row, target row, both cohort flags and temporal/athlete-fold split labels.
Source hashes, quarantine, supplied-load discrepancies, cohort/fold counts,
configuration and output hashes are separate review artifacts. First evidence
is a computational start, not a claim of enrollment; calendars extend to the
export's final date. Every input remains in the preceding seven calendar days.

A strict wellness-only ablation must remove training tokens **and** neutralize
training observed/seen/gap metadata on the same target keys. A token-removal
control retaining that metadata must be labeled separately. Numerical
continuation thresholds are internal engineering rules; report effect sizes
and uncertainty before claiming utility.

`run_calendar_baselines.py` fits numerical means/SDs on unique permitted training
days through June 30, 2021. Missing values become zero after scaling; masks and
metadata retain their contract. It writes train/validation tensor packs, fitted
ridge references, coverage, raw-unit and equal-athlete errors, paired athlete
intervals, shared-calendar-week sensitivity, and adjacent-change diagnostics.
The fixed ridge alpha set is selected per variable on validation with equal
athlete weights. Wellness-only and metadata-only variants keep identical keys.
No predictions are clipped. Test tensors and scores are deliberately excluded.
Use `--fold 0` through `--fold 4` with separate output folders to apply the frozen
athlete/date intersections and refit transforms on training IDs only.

The first validation run gives the seven-day wellness average a lower primary
MAE than ridge. Training adds roughly 0.93% to ridge's inclusive score, with
uncertainty reported separately. Change correlation can be high even for fixed
train-mean forecasts because both changes subtract yesterday; these diagnostics
must include that reference. See the [baseline review](docs/BASELINE_IMPLEMENTATION_REVIEW.md)
and [pipeline review](docs/PIPELINE_IMPLEMENTATION_REVIEW.md).

The [implementation plan](docs/IMPLEMENTATION_PLAN.md), [data audit](docs/DATA_AUDIT.md),
[code audit](docs/CODEBASE_AUDIT.md) and [architecture review](docs/ARCHITECTURE_REVIEW.md)
record the scientific rationale. Raw data and generated artifacts are kept in
sibling directories. To compare local counts with the independent audit, add
`--audit-counts ../analysis/current_audit/splits.csv` when that file is available.
After running both the primary baseline protocol and `--fold 0` into their named
output directories, use `python tools/verify_baseline_artifacts.py` to independently
check saved hashes, forecast keys, fold separation and aggregate MAE.

### Supervised tabular MLP only

The new MLP is `Linear(182,16) → GELU → LayerNorm(16) → Dropout(0.1) → Linear(16,7)`:
3,079 parameters, standardized next-day targets and inverse-athlete weighted MSE.
It reuses the verified train/validation tensor packs and normalization, runs
seeds 0/1/2 for both modalities and strict wellness-only, and restores the best
validation-MAE checkpoint for each. AdamW uses lr 1e-3, weight decay 1e-4,
gradient clipping 1 and batch size 128. Maximum 100 epochs; patience 15 with
evaluation every epoch. The strict variant zeroes training6 and training metadata
observed/seen/gap fields. No test data loader is available in this entry point.

```powershell
python -m pip install -r requirements-mlp.txt
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp -v
python run_supervised_mlp.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/supervised_mlp_h7
python tools/verify_mlp_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/supervised_mlp_h7
```

The experiment ran on CPU PyTorch 2.8.0+cpu. There are 53 passing tests, including
14 MLP checks. Primary validation MAE is 0.577964 ± 0.001445 across seeds for both
modalities and 0.582601 ± 0.002050 for strict wellness-only (sample SD). The
seven-day mean remains better at 0.573332. Training's estimated 0.80% increment
has an athlete-cluster interval that includes zero; nonlinear improvement over
ridge is also uncertain. See the [MLP implementation review](docs/MLP_IMPLEMENTATION_REVIEW.md)
for per-seed results, seven raw-unit errors, paired intervals and checkpoint
verification. The MLP stage was completed before the supervised GRU control below.

### Supervised GRU control

The GRU consumes `[B,7,26]` in calendar order, uses one unidirectional layer with
16 hidden units, then `Dropout(0.1) → Linear(16,7)`: 2,231 trainable parameters.
It reuses the exact MLP scaler, train/validation keys, inverse-athlete weighted
MSE and optimization/early-stopping protocol. Independent windows start with
zero hidden state. Both modalities and strict wellness-only run seeds 0/1/2;
the latter also removes all training-derived masks and metadata.

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru -v
python run_supervised_gru.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --out ../analysis/supervised_gru_h7
python tools/verify_gru_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --out ../analysis/supervised_gru_h7
```

All 67 tests pass. Primary validation MAE is **0.567799 ± 0.001207** for training
+ wellness and **0.574218 ± 0.001158** for strict wellness-only (sample SD).
All six best checkpoint reloads reproduce predictions exactly. The GRU improves
over its corresponding MLP by 1.76% (paired athlete 95% interval 0.94%–2.54%).
Its 0.96% point improvement over the seven-day mean remains uncertain
(-2.25%–3.33%). Reported training history adds 1.12% (0.28%–1.98%) in this
validation comparison. The result supports testing bounded supervised fusion
with conservative expectations; recurrent gains do not isolate temporal order.
See the [GRU implementation review](docs/GRU_IMPLEMENTATION_REVIEW.md) for
per-seed and raw-unit results, known/new-athlete strata and limitations.
The GRU stage was reviewed before the fixed supervised fusion controls below.

### Supervised 16D cross-attention and encoded-concat control

Named training6 and wellness14 encoders produce 16D tokens with stable learned
modality identities. The registry and both fusion implementations support
variable K, verified with a dummy third modality. Cross-attention uses one
learned common query and two heads, residual/pre-LayerNorm operations and a
16→32→16 FFN. Encoded concat uses masked tokens, presence bits and metadata
through a 40→16→16 MLP. Both use explicit metadata projection, a one-layer
GRU16→16 and the same supervised 16→16→7 head. Parameter counts are 5,479 for
attention and 4,167 for concat.

Empty days bypass fusion, use a learned empty state plus projected metadata
and still advance the calendar sequence. Attention never receives an all-masked
row. Strict wellness-only removes the training token, training values/masks and
all training-derived metadata. All four configurations run seeds 0/1/2 under
the exact MLP/GRU training and validation-selection protocol.

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru tests.test_supervised_attention -v
python run_supervised_attention.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --out ../analysis/supervised_attention_h7
python tools/verify_attention_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --out ../analysis/supervised_attention_h7
```

All 84 tests pass and twelve best checkpoint reloads reproduce predictions
exactly. Attention primary MAE is **0.564456 ± 0.003137**, with strict wellness-only
at **0.574196 ± 0.002433**. Concat scores **0.563326 ± 0.002350**, with strict
wellness-only at **0.573908 ± 0.001624**. Attention's 0.59% point gain over raw GRU
has a paired athlete interval spanning zero (-0.16%–1.34%). Training adds 1.70%
(0.90%–2.60%) within attention. Concat has the best learned primary point estimate;
attention-specific predictive benefit remains unestablished. Defer JEPA pending
review. See the [attention implementation review](docs/ATTENTION_IMPLEMENTATION_REVIEW.md)
for raw-unit errors, matched comparisons and limitations.
The supervised fusion stage was completed before the separately requested JEPA
experiment below.

### Attention JEPA and strict wellness-only control

`AttentionJEPA` reuses the validated attention registry/fusion/metadata/GRU
unchanged and replaces only the supervised head with a 16→16→16 predictor.
Its online branch has 5,632 trainable parameters; the frozen EMA wellness
encoder has 544. The target starts as an exact copy, stays in eval/no-grad mode
outside AdamW, and updates with momentum 0.99 after every optimizer step.
Forecasting takes history only. Future wellness enters the permitted training
alignment/online-future variance losses and retrospective diagnostics.

The fixed loss is normalized cosine alignment with inverse-athlete weights,
plus normalized prediction and online-future-wellness variance penalties, each
coefficient 1. Population variance uses epsilon 1e-4 and minimum normalized SD
0.125. There is no covariance loss or coefficient search.

Every five epochs, frozen predicted-future latents feed a train-only ridge
probe with the existing six alpha candidates. Primary validation MAE selects
the checkpoint, with patience of six evaluations and max100 epochs. Context
and separately fitted train-mean-demeaned probes are secondary diagnostics.
All three representation types, spectra, centered effective ranks and norms
are saved. Constant representations have effective rank0. All daily/target
scalers and forecast keys remain unchanged; the final test is excluded.

```powershell
python -m unittest tests.test_calendar_pipeline tests.test_calendar_baselines tests.test_supervised_mlp tests.test_supervised_gru tests.test_supervised_attention tests.test_jepa_attention -v
python run_jepa_attention.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --mlp ../analysis/supervised_mlp_h7 --gru ../analysis/supervised_gru_h7 --attention ../analysis/supervised_attention_h7 --out ../analysis/jepa_attention_h7
python tools/verify_jepa_artifacts.py --baselines ../analysis/baselines_h7 --pipeline ../analysis/pipeline_h7 --out ../analysis/jepa_attention_h7
```

All 104 tests pass, and independent checkpoint/probe/representation verification
passes. JEPA primary validation MAE is **0.589958 +/- 0.004780** for training +
wellness and **0.598796 +/- 0.005831** for strict wellness-only. This is 4.52%
worse than supervised attention; training adds 1.48% over the strict control.
No constant collapse occurs. Keep JEPA as an experimental control, rather than
the primary V0 forecasting method. See the [JEPA implementation review](docs/JEPA_IMPLEMENTATION_REVIEW.md)
for probe scores, raw-unit errors, collapse diagnostics and the V0 recommendation.
The JEPA stage stopped after its review. Final evaluation subsequently required
explicit authorization and a validation-only reproducibility resolution; it is
now complete as documented above. Sensor integration remains unimplemented.

The following sections describe the **legacy 64D prototype**. Its runner,
rest-day inference and 5/15 input contract have not been migrated. The reviewed
pipeline's outputs are not ready for this runner. The new MLP, GRU, supervised
fusion and attention JEPA controls have separate verified entry points.

## Legacy prototype

Implementation of the Synth V0 handoff: 7 calendar days of training exposure + wellness → predicted
representation of wellness at t+1, trained with a JEPA objective against an EMA wellness encoder, evaluated by
frozen linear probes against mandatory baselines.

## Install and run

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # data + model tests

# smoke test (synthetic data, meaningless scientifically)
python run_v0.py --synthetic --epochs 20 --seeds 0 --out runs/smoke

# real run: forward-time split, JEPA (cross-attention + concat), supervised GRU, supervised same-backbone, 3 seeds
python run_v0.py --sessions sessions.csv --wellness wellness.csv --athletes athletes.csv --out runs/v0

# secondary: athlete-disjoint (5 team-stratified folds)
python run_v0.py ... --experiment athlete_disjoint
```

## Input contract (long format)

| file | columns | grain |
|---|---|---|
| `sessions.csv` | `athlete_id, date, duration_min, rpe` | one row per **session** |
| `wellness.csv` | `athlete_id, date, readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood` | one row per athlete-day |
| `athletes.csv` (optional) | `athlete_id, team` | one row per athlete; used only for fold stratification |

Out-of-range values become NaN and are counted in `data_quality.json` (assumed ranges: readiness 0–10, sleep
duration 0–24 h, other items 1–5, RPE 0–10, duration 0–600 min; edit `config.py` if the audit says otherwise).

## Pipeline

1. `build_athlete_day_table`: calendar-complete table per athlete (first→last record). Missing days stay as rows.
2. Features per day. Training (5): session count, total duration, duration-weighted mean RPE,
   training_available, days since last session. Wellness (15): 7 values standardised with train stats then
   NaN→0, 7 observed masks, days since previous report.
3. `build_windows`: target day t+1 with complete wellness; history t-6..t by calendar; left-padding with empty
   days before an athlete's first record; an assertion checks the last history day is exactly t = target−1.
4. Split by target date (train ≤ 2021-06-30, val Jul–Sep, test Oct–Dec 2021); the first 7 target days of val
   and test are purged, so no val/test input day is a train target day.
5. Baselines (athlete mean, persistence, 3- and 7-day rolling means, ridge), JEPA with cross-attention and concat
   fusion, supervised GRU, supervised same-backbone model, frozen ridge probes on `ŵ_{t+1}` and on `h_t`.
6. Model selection for JEPA uses the validation probe score, not the JEPA loss.

## Decisions where the handoff was ambiguous (all configurable)

- **Rest day vs missing training** (`rest_day_max_gap`, default 7). A no-session day within 7 days of the last
  session is a real rest day: token present, zero exposure, `training_available=0`. After a longer gap the token
  is masked as "genuinely unavailable". `0` reproduces the literal reading (mask every no-session day), which makes
  `training_available` and `days_since_last_training` near-constant whenever the token exists.
- **Wellness gap feature** is days since the *previous* report, so it is informative on days when the token is
  present. The EMA target gets a fixed canonical gap (1 day) so the target encodes wellness, not reporting habits.
- **Within-athlete performance**: demeaning prediction and truth by the same athlete mean leaves MAE unchanged,
  so it is reported as `within_r2` (vs the athlete's train mean) and `within_corr` (mean per-athlete correlation).
- **MAE and RMSE skill vs persistence** are both reported (see below).
- **Supervised same-backbone** model added: identical architecture trained directly on targets, to separate
  the value of the JEPA objective from the value of the architecture.
- Variance regulariser (off by default) acts on L2-normalised embeddings because the cosine loss is scale-invariant.
- Athlete-disjoint experiment: unseen athletes have no train mean, so the population mean is the reference.

## Metric caveat found in the smoke test

On sticky integer questionnaires, persistence is exactly right on most days. On synthetic data ridge beat
persistence on RMSE for all 7 items while losing on MAE for all 7. Decide the primary metric before looking at test.

## Verification status

- Data pipeline, windows, splits, baselines, probes, metrics: tested and run end-to-end on synthetic data.
- PyTorch models and training loops: written and covered by `tests/test_models_torch.py`, but **not executed in
  the build environment** (PyTorch unavailable offline). Run the tests first.

## Outputs (`--out`)

`config.json`, `data_quality.json`, `log.txt`, `<exp>_scaler.json`, `<exp>_metrics.csv` (per model × seed × split ×
variable), `<exp>_*_history.csv` (training curves incl. collapse stats), `<exp>_diagnostics.csv` (attention share
per modality, final collapse stats), `all_metrics.csv`.
