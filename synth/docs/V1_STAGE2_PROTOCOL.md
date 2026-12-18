# Approved Stage-2 capacity-configuration experiment

Only Stage 2 is authorized. V0 and Stage 1 are immutable. The consumed final
test is never opened. All evidence is development-only on the already exposed
validation period; no period is relabelled as a new held-out test.

## Fixed matrix and architecture

New matched 16D and minimal 64D JEPA; both and strict wellness-only; encoder
seeds 0,1,2 (12 JEPA fits). For every Ridge-selected encoder, MLP probe seeds
0,1,2 (36 fits). Never select a best seed or pool latent coordinates across fits.
Historical 16D repeats are provenance anchors, not additional independent seeds.

16D uses the original AttentionJEPA constructor and original train_jepa loop
through a protected wrapper. This preserves even initialization of the removed
supervised head. 64D encoders are input→32→64 with GELU, LayerNorm32 and dropout
0.1 between the two Linear layers. Modality identities have 64 coordinates.
The learned-query fusion has four heads, FFN64→128→64, original residual/norm
ordering, active-day masking, learned empty day, then metadata6→64 and daily
LayerNorm. GRU64→64 has one layer and uses only final hidden state. Predictor
64→64→64 preserves GELU, LayerNorm64 and dropout0.1. EMA copies the online
wellness encoder, remains frozen/eval/optimizer-excluded, and uses momentum .99.
The target is next-day wellness representation, not a complete future athlete.

Registered online/EMA counts: 16D 5,632/544; 64D 72,896/2,656. The online ratio
is 12.94. Strict wellness-only retains both registered slots but neutralizes
training values/masks and metadata indices0,2,4 before encoding. This preserves
V0's RNG/operation convention. No covariance, modality dropout, pooling,
residual/widened predictor, auxiliary supervision, sensors or other modalities.

## Data and loss

Only frozen separate train/validation packs/manifests are loaded. Do not call
V0's broad data loader or runners because they read a full-period manifest.
Training: 11,775 windows/45 athletes, actual targets2020-01-16..2021-06-30.
Validation: 2,607 windows/47 athletes, targets2021-07-08..2021-09-30. Purge
July1..7 target dates, retaining them as causal history for later targets.
H7; training6, wellness14, metadata6; seven complete next-day wellness targets.
Missing values are zero only after scaling with masks0; missing training is
unknown, never rest. No athlete/team identity enters the neural model.
Reuse normalization from18,613 unique training calendar rows/46 athletes.

Loss: minibatch mean of w_i(1−cos(prediction_i,EMA_target_i)) plus unweighted
variance penalties of normalized prediction and online future-wellness latents.
Weights are globally N/(A*n_i), not batch-renormalized. Both variance penalties
average relu(.5/sqrt(D)−sqrt(population_variance+1e-4)) over coordinates.
F.normalize retains default epsilon1e-12; correction0; all coefficients1.
Do not rescale epsilon for64D. Future online encoding is a training-only
regularizer; the target branch contributes no gradients. Final batch retained.

## Training and probes

AdamW lr.001, weight_decay.0001 with V0 defaults; batch128; clip norm1;
CPU, one compute thread, deterministic algorithms; Python/NumPy/Torch seeds
and independent torch.Generator for randperm reset per encoder fit. Max100
epochs, Ridge evaluation every5, patience6 unsuccessful evaluation rounds;
strict improvement, earlier checkpoint on ties, restore best at stopping/cap.
Order: backward→clip→optimizer.step→EMA update. No MLP selects an encoder.

Historical extraction retains online requires_grad flags, eval and no_grad;
changing flags can change numerical kernels. Probes receive detached arrays
only and cannot update an encoder. Identity checks surround fitting.

Ridge: training-only athlete-weighted mean/population SD of prediction latents,
SD<1e-6 replaced with1; raw labels; same weighted objective and unpenalized
intercept as V0; per-variable alpha from.01,.1,1,10,100,1000 by validation MAE.
MLP: D→32→7 with GELU, 775/2311 parameters, no normalization/dropout. Reuse
selected Ridge scaler; standardized labels; weighted MSE; AdamW .001/.0001,
betas(.9,.999),eps1e-8,amsgradFalse,foreachFalse; batch128, clip1, max100,
patience15, eval every epoch, earliest minimum primary MAE. Freeze only after
selection. Same Stage-1 algorithm; all three fixed probe seeds at every encoder.

## Metrics and decisions

Primary: seven-variable average of equal-athlete MAE divided by frozen target
training SD. Also equal-athlete RMSE (mean of individual athlete roots), sample
MAE/RMSE, seven raw-unit metrics, per-seed results, mean/sample SD across encoder
seeds after averaging probe errors, training-present/no-training-history cohorts.
Pair whole athletes1000 times using seed1729 and common draws; average errors,
not ensemble predictions. Seeds are not additional athlete samples. Diagnostics
include normalized/raw variance and covariance spectra, effective rank/rank-D,
norms, pairwise cosine and complete learning curves. No dynamics claim from
positive change correlation.

Main contrasts:64D vs16D separately under Ridge/MLP, MLP vsRidge at each D,
both vsstrict at each D/probe. Historical GRU,concat,attention,7-day mean and
persistence are unchanged contextual comparators, not retrained ablations.

Approved primary-both promotion heuristic: absolute standardized MAE improvement
at least.010 under both probes; all three encoder seed contrasts favorable;
both paired95% CIs below0; all three MLP probe-seed aggregate contrasts favorable;
no variable>5% worse; no nonfinite/collapse/parity failure and no unexplained
diagnostic instability. Always report continuous effects. This is a development
heuristic, not scientific/clinical success or proof of generalization. Coupled
encoder/attention/GRU capacity changes prohibit a latent-width-only causal claim.

## Gates and reproduction

The input lock pins approved source/provenance/reference files. A project file
open audit guard denies unlisted reads and all protected writes. New output
directories must not exist. Historical and fresh16 model/representation parity,
Stage1 MLP parity, controlled-loop parity, Ridge parity, EMA/masking/loss tests
must pass. Any failure stops training; never repair V0 or weaken tolerances.
Runtime pinned to Python3.12.14, torch2.8.0+cpu, numpy2.3.5,pandas3.0.1.

From F:\synth\synth, using the existing environment and -B:

```powershell
F:\synth\.venv-mlp\Scripts\python.exe -B -m unittest discover -s tests -p 'test_v1_stage2_*.py' -v
F:\synth\.venv-mlp\Scripts\python.exe -B -m synth_v1.stage2.run --output F:\synth\analysis\v1\stage2_capacity\run_001
F:\synth\.venv-mlp\Scripts\python.exe -B -m synth_v1.stage2.verification --output F:\synth\analysis\v1\stage2_capacity\run_001
```

The runner also executes the new tests before its scientific matrix. Verification
exactly reloads all encoders/probes, refits only the12 selected Ridge probes for
parity, independently recomputes metrics/bootstrap with pandas grouping, and
rechecks all protected hashes. After reviewing diagnostic evidence, write the
run's diagnostic_review.json and invoke the verifier with --finalize to produce
the full report and final hashes. No Stage3 or longer-budget work is automatic.
