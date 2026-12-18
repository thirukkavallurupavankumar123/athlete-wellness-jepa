# Development reproduction report

> Frozen-model inference (`confirmation/inference.py`, mode dev-reproduction) on the development VALIDATION period (2021-07-08..2021-09-30) only, compared with the SAVED Stage-2 predictions and saved baseline predictions. Pipeline reproduction only; not confirmation evidence.

**Result: PASSED** (metric tolerance 1e-06).

## Run

- Run directory: `confirmation_prep/inference_runs/dev_reproduction_001`; predictions sha256 `4893b761bb0f709d5e34f8a761bf260990a5047a45ff8c0acafc8009352a7304`
- Runtime: python 3.12.14, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1; threads 1 (interop 20); deterministic algorithms True; device cpu; `F:\synth\.venv-mlp\Scripts\python.exe`
- Inputs: 2607 windows, 47 athletes; calendar rows kept 23076, rows after 2021-09-30 discarded unparsed 4600, max date loaded 2021-09-30
- Rebuilt windows equal the frozen validation manifest: True; all 14 tensor fields equal the frozen validation pack: True
- Eval checks: no_grad True, optimizer objects 0; guard-denied opens 0
- Artifacts hashed before and after: 92; identical: True

## Per fit

| Fit | max abs pred diff | p99 abs pred diff | exactly equal | metric (new) | metric (saved) | abs diff | pass |
|---|---:|---:|---:|---:|---:|---:|---|
| d16_mlp_e0_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5783117781 | 0.5783117781 | 0.0e+00 | yes |
| d16_mlp_e0_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5799898723 | 0.5799898723 | 0.0e+00 | yes |
| d16_mlp_e0_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5798341971 | 0.5798341971 | 0.0e+00 | yes |
| d16_mlp_e1_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5870505703 | 0.5870505703 | 0.0e+00 | yes |
| d16_mlp_e1_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5876970962 | 0.5876970962 | 0.0e+00 | yes |
| d16_mlp_e1_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5873432653 | 0.5873432653 | 0.0e+00 | yes |
| d16_mlp_e2_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5775960695 | 0.5775960695 | 0.0e+00 | yes |
| d16_mlp_e2_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5786513164 | 0.5786513164 | 0.0e+00 | yes |
| d16_mlp_e2_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5790734948 | 0.5790734948 | 0.0e+00 | yes |
| d16_ridge_e0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5897134400 | 0.5897134400 | 0.0e+00 | yes |
| d16_ridge_e1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5948560893 | 0.5948560893 | 0.0e+00 | yes |
| d16_ridge_e2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5853048715 | 0.5853048715 | 0.0e+00 | yes |
| d64_mlp_e0_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5626098380 | 0.5626098380 | 0.0e+00 | yes |
| d64_mlp_e0_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5622392596 | 0.5622392596 | 0.0e+00 | yes |
| d64_mlp_e0_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5647540449 | 0.5647540449 | 0.0e+00 | yes |
| d64_mlp_e1_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5609510980 | 0.5609510980 | 0.0e+00 | yes |
| d64_mlp_e1_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5581983679 | 0.5581983679 | 0.0e+00 | yes |
| d64_mlp_e1_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5604259745 | 0.5604259745 | 0.0e+00 | yes |
| d64_mlp_e2_p0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5599885095 | 0.5599885095 | 0.0e+00 | yes |
| d64_mlp_e2_p1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5615024216 | 0.5615024216 | 0.0e+00 | yes |
| d64_mlp_e2_p2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5626413666 | 0.5626413666 | 0.0e+00 | yes |
| d64_ridge_e0 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5701130187 | 0.5701130187 | 0.0e+00 | yes |
| d64_ridge_e1 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5736746121 | 0.5736746121 | 0.0e+00 | yes |
| d64_ridge_e2 | 0.000e+00 | 0.000e+00 | 100.00% | 0.5728409657 | 0.5728409657 | 0.0e+00 | yes |
| persistence | 0.000e+00 | 0.000e+00 | 100.00% | 0.6077816246 | 0.6077816246 | 0.0e+00 | yes |
| rolling_mean_7d | 0.000e+00 | 0.000e+00 | 100.00% | 0.5733320466 | 0.5733320466 | 0.0e+00 | yes |

## Seed means

| Model | new | saved (handoff) | abs diff | pass |
|---|---:|---:|---:|---|
| d16_ridge | 0.5899581 | 0.589958 | 1.3e-07 | yes |
| d64_ridge | 0.5722095 | 0.572210 | 4.7e-07 | yes |
| d16_mlp | 0.5817275 | 0.581728 | 4.8e-07 | yes |
| d64_mlp | 0.5614790 | 0.561479 | 1.3e-08 | yes |

Saved references: per fit `analysis/v1/stage2_capacity/run_002/fit_scores.csv`; baselines `analysis/v1/stage2_capacity/run_002/historical_comparators.json`; predictions from the saved per-fit CSVs and `analysis/baselines_h7/validation_predictions.csv`.
