# Synth Athlete World Model codebase audit

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

Audit date: 30 September 2026. Reviewed source under `F:/synth/synth`, conversion code and all earlier analysis scripts. Existing model/data source was not edited or trained. Fresh reproductions are in `analysis/current_audit`.

## Repository map and execution status

The workspace root is not the model Git repository; the Git repository is `synth/.git`. Its working tree was clean at inspection using a command-scoped safe-directory exception. No global Git configuration was changed. Source and audit artifacts from an earlier machine are mixed at the workspace level.

| Path | Purpose | Dependencies | Actual use/status |
| --- | --- | --- | --- |
| `synth/run_v0.py` | CLI loads prepared data; runs baselines, JEPA, supervised models, metrics | NumPy, pandas, SciPy, sklearn; optional torch | Actual execution entry point; no local real-data adapter |
| `synth/synth_v0/config.py` | Feature widths, ranges, splits, model/training defaults | stdlib | Imported by all data/model components |
| `synth/synth_v0/data.py` | CSV loaders, calendar table, scaling, arrays, windows, splits/folds | NumPy, pandas | Actual data pipeline |
| `synth/synth_v0/models.py` | MLPs, fusion, GRU, JEPA, EMA, supervised models | torch | Neural implementation; no SensorEncoder |
| `synth/synth_v0/training.py` | In-memory tensor batches, optimizers, selection | torch, NumPy, probes | Called by runner when neural execution enabled |
| `synth/synth_v0/baselines.py` | Means, LOCF/persistence, rolling means, ridge | NumPy, pandas, probes | Always called |
| `synth/synth_v0/probes.py` | Standardized ridge features; per-variable alpha tuning | SciPy, sklearn, NumPy | Used for ridge baseline and frozen probes |
| `synth/synth_v0/metrics.py` | Variable metrics, equal-athlete MAE, within correlation/R² | NumPy, pandas | Called by runner on validation and test |
| `synth/synth_v0/synthetic.py` | Toy generative dataset | NumPy, pandas | Only `--synthetic`; no empirical scientific evidence |
| `synth/tests/test_data_baselines.py` | Calendar/scaling/mask/baseline metric tests | pytest and nonneural runtime | Synthetic fixtures; no native-export regression tests |
| `synth/tests/test_models_torch.py` | Forward/backward, masks and EMA tests | pytest, torch | Module skips when torch missing |
| `synth/conftest.py`, tests/package `__init__.py` | Import path setup/package markers | stdlib | Test plumbing |
| `synth/requirements.txt` | Lower bounds for NumPy/pandas/SciPy/sklearn/torch/pytest | pip | No lockfile or PyArrow dependency |
| `synth/README.md`, `.gitignore` | Usage, assumptions, output contract | — | README acknowledges neural tests were not executed in build environment |
| `data/subjective/subjective/` | Native subjective export | JSON/CSV | Not directly accepted by runner |
| `data/objective-TeamB-2020/2020/` | Canonical sensors + CSV conversions | PyArrow | Not read by V0 |
| `data/convert_parquet_to_csv.py` | Streaming, same-stem CSV conversion with atomic publish | PyArrow | Utility, outside model execution; redundant conversion for ML analysis |
| `analysis/audit_team_a.py`, `audit_team_b.py` | Previous subjective/sensor scans | NumPy, PyArrow | External analysis only; hard-coded `D:/SYNTH` paths |
| `analysis/audit_sampling.py`, `audit_derived.py` | Previous sampling/formula checks | NumPy, PyArrow | External analysis only; hard-coded paths |
| `analysis/finalize_audit.py`, `athlete_periods.py`, `classify_hr.py` | Previous joins/coverage/classification | stdlib/NumPy | Read old audit outputs; not model inputs |
| `analysis/make_figures.py`, `figures/`, older CSV/MD/log outputs | Prior figures and claims | matplotlib, NumPy | Historical reference; full filenames in current inventory |
| `Soccer MON PAPER.pdf` | Local published paper | PDF reader | Reference, not pipeline input |
| `analysis/recompute_audit.py`, `audit_supplement.py`, `assemble_evidence.py`, `write_audit_reports.py` | Current independent audit | bundled NumPy/pandas + local PyArrow | New analysis code only |
| Four root audit/review/plan documents | Requested deliverables | — | Review artifacts, outside nested model Git repository |

No notebooks, prepared long-format model dataset, model checkpoint, existing model run directory, pyproject, conda file, environment lockfile or encoder registry was found in the initial inventory. `__pycache__` is interpreter cache, not preprocessed athlete data. Old analysis CSVs are derived analysis caches, not proof that the runner ever trained on real SoccerMon. No independent obsolete model variant was found; duplication mainly consists of CSV sensor conversions and hard-coded previous audit scripts.

## Actual execution flow

```text
Native SoccerMon JSON + wide matrices
  -> [MISSING: versioned source adapter producing long tables]
Prepared sessions.csv + wellness.csv + optional athletes.csv
  -> build_athlete_day_table
  -> build_windows (all complete-target candidates, padded histories)
  -> assign_time_split OR athlete_disjoint_folds
  -> fit_scaler(day, train-day fit mask)
  -> make_day_features -> gather_windows (cohort selection)
  -> athlete/rolling/persistence/ridge baselines
  -> train_jepa OR train_supervised
  -> frozen ridge probes / direct supervised predictions
  -> evaluate -> CSV metrics/history/config/log
```

Source: runner lines 63–156 and 158–240, data lines 79–435. The default CLI trains 150 epochs with three seeds, two JEPA fusions and two supervised models. Do not run this default during an audit. There is no automatic native source conversion hidden elsewhere.

## Implemented components and tensor contract

Defaults: B samples, H=7, D=64. Training values `xt[B,H,5]`, wellness `xw[B,H,15]`, presence booleans `mt,mw[B,H]`, target input `xw_target[B,15]`, raw/standardized labels `[B,7]`.

| Component / source anchor | Current behavior, layers and dimensions | Masks/time/gradient | Finding |
| --- | --- | --- | --- |
| TrainingEncoder via MLPEncoder, `models.py:20,110` | 5→32 Linear, GELU, LN(32), dropout .1, 32→64 Linear; 2,368 parameters | Shared daily encoder; normal loss gradients through fusion | No explicit named TrainingEncoder class; 5 features include gap and a has-session flag. Per-feature training validity masks absent |
| WellnessEncoder via MLPEncoder, `models.py:111` | 15→32 Linear, GELU, LN(32), dropout .1, 32→64; 2,688 parameters | Seven z-values + seven raw binary masks + standardized previous-report gap | Encoder mixes physiology and reporting metadata; EMA receives canonical gap instead of an independent physiology-only contract |
| SensorEncoder | Absent | No raw sensor inputs/gradient | Correct to defer sensor modeling, but scalability interface absent |
| CrossAttentionFusion, `models.py:37` | Learned 64D query; 2×64 learned modality embeddings; four LN(64); MHA 4 heads; FFN64→128→64, GELU/dropout .1; query/attention and FFN residuals; output64 | Presence is key-padding mask; all-empty rows temporarily unmasked then overwritten with learned empty64; differentiable for present modalities | Finite handling is thoughtfully implemented. All-empty attention weights are meaningless. Exactly one present token has attention weight 1 at evaluation, not evidence of importance |
| ConcatFusion, `models.py:80` | Masked two64 vectors + two flags =130→128→64 MLP; GELU, LN128, dropout .1, output LN64; learned empty64 | Presence gates encoder tokens; all-empty overwrite | Appropriate ablation, but much larger than a simple raw concatenation baseline and tied to fixed modality count |
| ContextBackbone, `models.py:104` | Encoders evaluated on B×H; stack exactly two tokens; fusion gives `[B,H,64]`; GRU64→64, one layer; final `h[B,64]` | Daily sequence order is calendar order. Empty days still advance GRU. Gradients reach both online encoders | Fusion has an n_modalities argument but backbone forward takes fixed xt/mt/xw/mw and explicitly stacks two. Not a variable-modality architecture |
| JEPA predictor, `models.py:142` | h64→128 GELU LN128 dropout .1→64; 16,832 parameters | Forecast latent, not seven raw values; normal gradients | Larger than necessary for seven scalar targets; requires probe for raw prediction |
| EMA target, `models.py:149–173` | Exact deepcopy of online wellness encoder; 15→32→64; 2,688 frozen parameters | requires_grad false, no_grad forward, train override keeps eval; parameter EMA, buffer copy | Correct static target gradient exclusion and initialization |
| JEPA loss, `models.py:176` | Mean `1−cos(pred,target.detach())` | All online-path gradients; no target-path autograd | Constant aligned vectors give zero loss. EMA alone is not a collapse proof |
| Variance penalty, `models.py:180`, `training.py:96` | L2-normalize; hinge on batch per-dim std vs 1/√D, eps1e-4; sum penalties on predictions and online wellness encoder applied to target input | Default weight zero; target encoder stays frozen | Future training observations here are regularization inputs, not context leakage. Default anti-collapse protection absent. Batch-of-one variance uses correction=1 and can produce NaN |
| SupervisedGRU, `models.py:203` | 22 raw encoded-input features/flags→GRU64→dropout .1→Linear7 | No fusion; direct seven-value MSE gradients | Useful control, overly wide starting default |
| SupervisedBackbone, `models.py:219` | Same online backbone; 64→128→7 head, GELU/LN/dropout | Direct standardized target MSE | Good control separating latent objective from architecture; runner only uses attention for this model |
| WindowArrays/gather, `data.py:398` | Prebuilt NumPy arrays and flattened H×22 inputs | No Dataset/DataLoader or collate function; not a missing collate bug | Entire small subjective dataset is gathered in memory; suitable here, not raw-sensor-scale storage |
| Tensors/batching, `training.py:35–54` | All split arrays moved to chosen device; shuffled sample-index minibatches | Shuffling training minibatches after date splitting is safe | GPU memory scales with windows; raw modalities later require lazy loading. No athlete-balanced sampler |
| Training loop, `training.py:77–136` | AdamW1e-3/wd1e-4; batch256; clip1; EMA.99 after optimizer; optional cosine momentum schedule; validate every5; patience6 rounds | Normal loss.backward; best state deep-copied/restored | Probe-MAE selection is sample-weighted; no saved model checkpoint; diagnostics later come from last log row, not necessarily restored best model |
| Supervised loop, `training.py:143` | AdamW, standardized MSE, same clipping; validation MSE selection | Normal supervised gradients | Selection criterion differs from JEPA's validation probe MAE; comparisons need one declared endpoint |
| Baselines/probes, `baselines.py:23`, `probes.py:27` | Train-day athlete means; yesterday→LOCF→mean fallback; nanmean rolling3/7; ridge chosen per variable on validation | Raw/train stats used correctly in forward-time experiment | Rolling3/7 use only supplied H history, so shorter H silently truncates nominal windows; fallback persistence is not strict yesterday. No small tabular supervised baseline |
| Metrics, `metrics.py:31,51` | Per-variable MAE/RMSE, mean-variable standardized aggregate, equal-athlete MAE, skill, within corr, train-mean reference R² | ≥10 eval observations needed for per-athlete correlation; constant prediction scores0 | Good recognition that subtracting same mean does not change MAE. No equal-athlete RMSE, delta metrics, identity probes or clustered uncertainty |

Current attention JEPA has **80,832 trainable parameters + 2,688 frozen EMA parameters** (analytically counted with biases and LN affine terms). This has never been justified by local sample sizes. Only 45 training athletes contribute to the proposed seven-day primary cohort.

## Data behavior verified on actual local records

`audit_supplement.py implementation` constructs in-memory long tables from raw audit records solely to exercise the existing data functions. It does not publish a new model dataset or train a model.

- Exact calendar positions and same-athlete indexing passed for every non-padding history entry. Target is exactly next calendar day. This code does not substitute the last seven observations.
- Existing default calendar spans contain 25,529 athlete-days. It marks 21,225 days as training-token present although only 14,197 have a session: **7,028 unreported days become presumed rest tokens**. No local rest-day evidence supports that conversion.
- Default candidate count is 16,891 with complete targets, including 221 windows containing pre-first-record padding. Default training+wellness cohort count is 16,403 before purge. It yields train11,820 / val2,541 / test1,591; these differ from the plan because the plan explicitly disallows pre-start padding and uses the inclusive wellness-history cohort.
- All current standardized inputs are finite. Absent token arrays are zero with separate presence booleans. Replacing post-training readiness by 999 leaves training scaler statistics unchanged.
- Session duration/RPE missing-value pair handling was checked with a toy missing-duration record and gives the valid-pair weighted RPE5, as intended; no denominator bug was found. Local session fields have no missing values.

These are executed data assertions. PyTorch, pytest, SciPy and sklearn are not available in the selected local/bundled environments; existing pytest suites and neural forward/backward tests were **not executed**. Numerical neural correctness remains unverified. Static gradient review is not represented as a passed runtime test. Dependencies were not installed merely to run training.

## Gradient path: static code verification

```text
loss
  -> predictor
  -> final GRU hidden state
  -> fused daily states
  -> attention/FFN + present Training/Wellness encoder tokens

future wellness
  -> EMA WellnessEncoder [requires_grad=False, eval, no_grad]
  -> target.detach() in cosine loss

optimizer parameters = only p.requires_grad
optimizer.step()
EMA <- .99 * EMA + .01 * online WellnessEncoder
```

Neither online encoder is detached in the context path. Zero gradients for masked modalities or all-empty days are expected; tests should use a batch containing present tokens when asserting nonzero gradients. Target dropout is off and optimizer filtering excludes the frozen branch. EMA buffer copying is valid for the current LN/Linear encoder; revisit semantics if future encoders contain running statistics.

## Ranked problems

### Critical before scientific training

1. **Unsupported absence-to-rest conversion:** `data.py:145–155`, `config.py:59–65`. Creates observed exposure from non-observation; disable and replace with explicit unknown-report states.
2. **Native data contract absent:** loaders only accept long CSVs. No versioned export adapter, session source policy, ID checks or load discrepancy handling. Training on an unreviewed conversion would silently change definitions.
3. **Collapse can appear successful:** regularizer defaults to zero. Only prediction/target stats, not context h, are logged; no identity/change probes. A low cosine loss can certify nothing about wellness information.
4. **Secondary split is not forecasting:** runner lines225–232 fit/scales training athletes across 2020–2021 and train on dates after held-out validation/test samples. This is an athlete-disjoint interpolation protocol, not future unseen-athlete forecasting. Intersect folds with temporal boundaries.

### Important

- Gaps are erased when tokens are absent, exactly where missingness duration matters most. All-empty state has no time-gap metadata. Separate metadata from physiological encoders and make it available daily.
- Hard-coded two-modality signatures and positional modality embeddings prevent adding an encoder through registration alone.
- Pred/target64 with ~81k online parameters is unnecessarily large for seven tabular targets and ~12k train windows over 45 athletes. Smaller architectures must be the starting point.
- Pre-first-record padding is treated as an empty observed day rather than distinguished from pre-start status; change primary eligibility and preserve explicit calendar dates.
- Split purge is a configurable independent number; changing history length without changing purge creates boundary overlap. Assert `purge_days>=history_days`, date ordering and non-overlap.
- `require_complete_target=False` is exposed but targets with NaN flow into supervised losses/ridge/metrics without target masks. Disable that option until fully implemented.
- No per-feature training masks, no contradictory-duplicate quarantine, and wellness duplicates are silently averaged. The local export avoids these wellness duplicate errors, but adapters must reject or explicitly resolve conflicts.
- Sample-weighted optimization/probe selection overweights frequent reporters. Add equal-athlete selection and sampling/weighting.
- No tabular nonlinear baseline, delta forecast metrics, identity classifier, train-demeaned probe or cluster bootstrap. Persistence fallback coverage needs variable-level disclosure.
- No best checkpoint, prediction artifact, source hash in run config or restoreable training state. Final diagnostic row may describe a different epoch than the returned model.

### Minor / robustness

- `collapse_stats` effective rank uses singular-value entropy; document this definition. Exactly zero centered singular values return rank1 rather than0. Handle explicitly and report energy-based rank too if comparing literature conventions.
- Guard empty datasets, epochs<=0, invalid fusion/head divisibility, unknown supervised kind, zero-variance labels and minibatch size1 in variance calculations.
- `preds` is annotated as str-keyed although tuple keys are used; logging/file handles are not managed by context managers.
- Prior scripts hard-code another machine's root, making existing analysis unreproducible without edits. Use `Path(__file__).resolve()` or a root argument.
- Requirements are unpinned; the available bundled pandas3 differs from earlier claimed environment. Record Python/library versions with artifacts.

## Leakage assessment

Forward-time scaling and means use dates ≤2021-06-30, validation tuning never reads test labels, and purging the first H validation/test target days correctly prevents **input-window overlap** when H=purge. Shuffled training minibatches are not a random data split. Causal ffill of report timestamps is past-only. No existing raw rolling features enter the model, so supplied rolling-table inconsistencies are a source policy risk rather than an observed current rolling-leakage bug.

Daily session summaries at end of day t may forecast wellness t+1. They cannot support a morning-t forecast unless report availability times are established. Session RPE is a response measured after activity, not an exogenous planned action. Current data has dates, not submission timestamps; retrospective end-of-day forecasting is the defensible timing claim.

Purging windows does not make athlete samples independent, erase seasonal regime changes or prevent a causal report gap from referring to older history. That metadata is allowable past information; state the split's actual guarantee. Do not carry recurrent hidden states across split boundaries. Full-data descriptive auditing is not permission to fit preprocessing on held-out observations.
