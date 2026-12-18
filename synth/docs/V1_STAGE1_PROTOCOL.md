# Approved Stage-1 probe audit

Scope: train one fixed nonlinear probe on each saved, validation-selected V0
predicted-future representation. Ridge stays the reference. Stop after Stage-1
results and review; there is no Stage-2 entrypoint. No V0 file is modified.

## Frozen experiment

- Variants: both (primary), strict wellness_only (secondary); encoder seeds 0, 1, 2.
- Encoder epochs respectively: both 65/95/80; wellness_only 65/90/50.
- Training: 11,775 forecast windows, 45 athletes, targets 2020-01-16 through 2021-06-30.
- Development: 2,607 windows, 47 athletes, targets 2021-07-08 through 2021-09-30.
- Read only prediction [N,16], truth [N,7], and forecast keys from cached NPZ files.
  Context and EMA target members are not loaded. No athlete/team ID is an input.
- Reuse each Ridge probe's exact train-only weighted latent mean/scale, verified
  by recomputation on training latents. Reuse original unique-training-day target
  means/scales. Do not refit Ridge or change its selected alphas.
- Cached float32 latents are scaled in float64 and cast to float32 for the MLP.
  Target labels are standardized before training; inverse scaling and metrics
  use float64. No clipping or output transformation is added.

MLP: Linear(16,32), default GELU, Linear(32,7), 775 trainable parameters.
No normalization, dropout, learned embeddings, residuals, or temporal changes.
PyTorch Linear default initialization. AdamW: learning rate 0.001, weight decay
0.0001 on all parameters, betas (0.9,0.999), epsilon 1e-8, amsgrad false,
foreach false. Weighted standardized MSE, with global mean-one weights
w_i = N/(A*n_i). A minibatch averages w_i times the mean seven-variable squared
error; its weights are not renormalized. Batch size 128; clip gradient norm to 1;
maximum 100 epochs, validation every epoch, patience 15. No learning-rate schedule.
Select the earliest strictly minimum equal-athlete standardized validation MAE.
Restore the selected MLP and only then freeze its parameters. Encoder state never
enters a torch model or optimizer. No encoder checkpoint is reselected.

Single-thread deterministic CPU execution. Reset Python, NumPy, PyTorch and a
separate CPU shuffle generator to probe seed 0 independently for each encoder.
Training shuffles with torch.randperm; validation is evaluated in ordered chunks
of 128. Checkpoints include optimizer and RNG states at selection.

## Metrics, uncertainty and fixed sensitivity

Primary endpoint: average of the seven equal-athlete raw MAEs divided by their
unchanged target training SD. Each athlete receives equal weight, regardless of
window count. Report per-variable raw MAE, encoder-seed sample SD and paired
whole-athlete percentile intervals (1,000 draws, seed 1729). Use common draws
across methods, variables and fitted models; average errors, not predictions.
Encoder/probe fits do not increase the 47 independent athlete clusters.

The approved development promotion heuristic requires at least 1% mean relative
improvement, improvement for all three encoder seeds, paired delta interval
entirely below zero, and no variable's mean MAE more than 5% worse. This is not a
scientific success threshold. Report continuous effects even when it fails.

Before observing results: if either variant's probe-seed-0 mean improvement is
at least 1%, run exactly probe seeds 1 and 2 across all three encoder seeds for
that variant, regardless of the other heuristic conditions. Do not select a best
probe seed. Report the complete 3x3 matrix and pooled mean of individual-model
errors. A favorable sensitivity result means all three probe-seed aggregate
means improve and the pooled paired delta CI is wholly below zero. Describe this
only as stability across these tested seeds on development data. It does not
establish robustness across independent datasets or retrained encoder populations.

The validation period already selected V0 checkpoints/Ridge and now MLP epochs.
Intervals condition on those selections and fixed fits; they do not correct
selection bias or shared calendar/team shocks. No genuinely new test is used.
Consumed final-test paths have no allowed input route. Do not reopen them.

## Preservation and provenance

The JSON protocol pins all 64 permitted input/source files by SHA-256, including
the six selected checkpoint identities. Hashing checkpoint bytes does not load or
execute an encoder. Existing exact neural replay evidence is verified by identity;
no fresh neural replay is claimed. Current verification checks forecast keys,
labels, scalers and saved Ridge forecasts/metrics independently of model training.
Before and after training, compare frozen source/artifact hashes. Output must be
a previously nonexistent run directory under analysis/v1/stage1_probe_audit.
Changes are confined to new synth_v1 modules, a new runner/config/protocol/tests,
a new verifier, and new V1 output. Run Python with -B to avoid bytecode writes.

## Commands from F:\synth\synth

```powershell
F:\synth\.venv-mlp\Scripts\python.exe -B -m unittest discover -s tests -p 'test_v1_stage1_*.py' -v
F:\synth\.venv-mlp\Scripts\python.exe -B run_v1_probe_audit.py --preflight-only
F:\synth\.venv-mlp\Scripts\python.exe -B run_v1_probe_audit.py --output F:\synth\analysis\v1\stage1_probe_audit\run_001
F:\synth\.venv-mlp\Scripts\python.exe -B tools\verify_v1_stage1_artifacts.py --output F:\synth\analysis\v1\stage1_probe_audit\run_001 --write-report
```

For reproduction choose another new run directory, retaining the same protocol
and runtime. No installation is required in the existing .venv-mlp environment.
The independent verifier reloads only MLPs, exactly replays saved predictions,
recomputes scores with pandas groupby, checks earliest-minimum selection, and
recomputes intervals and sensitivity decisions. It writes only a new V1 report
when --write-report is supplied. Review STAGE1_REVIEW.md and summary.json before
any further experiment is authorized.
