# Approved Stage-3A covariance experiment

Stage 2 run_002 remains immutable. This experiment adds only prediction covariance
regularization at coefficient 0.01 to the exact 64D architecture. All historical
source/results are read-only; consumed final-test data must never be opened.

Six newly initialized encoders: both and strict wellness_only, seeds 0,1,2.
Ridge selects checkpoints every five epochs, patience six, cap100. The 18 MLPs
use probe seeds0,1,2 on those selected encoders, and never select an encoder.
No reference retraining, coefficient sweep, extra epochs, or architectural changes.

Covariance: float32 CPU predictor output [B,64]; row L2 normalization eps1e-12;
scale8; unweighted coordinate centering; C=Zc.T@Zc/(B-1); mean squared 4032
ordered off-diagonal entries. B<2 returns connected zero. Reject wrong shape or
nonfinite input. No covariance epsilon or athlete weights. Existing base loss
retains identical operations, variance correction0/eps1e-4/threshold.0625,
and globally inverse-athlete weighted alignment. Disabled mode returns the base
loss directly, with no second forward or extra dropout RNG.

Reuse immutable Stage-2 model/data/probe functions. Online72896, EMA2656,
total75552; covariance adds zero parameters. AdamW.001/.0001, batch128, clip1,
one deterministic CPU thread; same seeds/shuffle and backward/check/clip/step/EMA.
No fine-tuning of historical selected checkpoints. Data11775 train/2607 validation,
45/47 athletes; H7 calendar days; exact keys/masks/purge/train-only normalization.
Reference manifests are pinned in reference_lock.json, with all descendant hashes.

Primary forecast is equal-athlete standardized MAE across seven variables.
Pair whole athletes1000 times at seed1729; average individual-model errors, never
ensemble forecasts. Average three MLP seeds within encoder before seed SD.
Report raw/std MAE/RMSE, both weighting conventions, each seed and both cohorts.

Representation gate, primary both selected validation predictions: mean of three
matched effective-rank ratios>=1.20; mean covariance-MSE ratios<=.80; every seed
rank increases and covariance decreases; ratio of mean normalized covariance
trace(treatment)/mean trace(reference)>=.95; no unresolved instability/collapse.
Trace uses Stage-2 normalized-vector centered population covariance, not raw norms.
Preservation: both upper paired95% bounds<=+.002; every encoder contrast under
both probes<=+.002; every MLP probe-seed aggregate<=+.002; no variable>5% worse.
Promotion additionally: Ridge mean delta<=-.005, CI upper<0, all Ridge seed
deltas<0, MLP mean delta<=0, identity/replay/stability/budget/parameter checks pass.
All gates are development heuristics; report continuous effects even on failure.
Strict wellness_only is secondary and cannot rescue primary failure.

Retain Stage-2 spectral diagnostics (correction0). Separately calculate float64
full-split sample covariance of sqrt64-scaled normalized vectors (correction1).
Never pool coordinates across seeds or equate minibatch losses to full-split stats.
Prediction is primary; context/target are descriptive. Preserve raw/normalized
spectra, stds, effective rank/rank64, trace, cosine and norms. Compute reference
statistics from matched cached arrays into new output only.

Log epoch loss components, weighted covariance/total, maximum preclip gradient,
steps and actual batch sizes. Model-state-only snapshots at existing evaluations
enable separate-process offline gradient diagnostics: first128 frozen training
rows, eval mode, autograd.grad of base and weighted covariance; no optimizer/EMA.
Undefined ratio/cosine when either norm is zero; not a stochastic gradient audit.

Preflight proves identities; six reference neural and18 MLP replays; six selected
reference Ridge refits; data contract; mathematical tests; disabled loss/gradient/
loop parity; initialized parameters/RNG; EMA; and diagnostic-on/off parity.
Failure stops before science. Synthetic forbidden-path fixtures reject before open.
All new outputs go beneath analysis/v1/stage3_covariance in a new run directory.
Never overwrite failed evidence. Post-run independently reconstruct six new
encoders,18 MLPs, six selected Ridge refits, predictions/metrics/intervals/selection
and representation diagnostics, then hash/report. No automatically repeated fits.

Runtime pinned: Python3.12.14, torch2.8.0+cpu, numpy2.3.5,pandas3.0.1.
Use F:/synth/.venv-mlp/Scripts/python.exe -B from F:/synth/synth.
Entry: -m synth_v1.stage3_covariance.run --output <new approved run path>.
Offline diagnostics: -m synth_v1.stage3_covariance.diagnostics --output <run>.
Verification: -m synth_v1.stage3_covariance.verification --output <run>.
No final-test use or claim of fresh generalization. No Stage3B or automatic lambda
change. Stop after report for explicit user review.
