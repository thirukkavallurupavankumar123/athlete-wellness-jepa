# Environment lock vs recorded versions

| Env | python | torch | numpy | pandas | scipy | scikit-learn | pytest |
|---|---|---|---|---|---|---|---|
| main_codex_runtime | 3.12.14 | None | 2.3.5 | 3.0.1 | None | None | None |
| venv_mlp | 3.12.14 | 2.8.0+cpu | 2.3.5 | 3.0.1 | None | None | None |

64 version records scanned (consumed-test files excluded, unopened).

## Non-matching comparisons

| Record file | Key | Recorded | Env | Current | Status |
|---|---|---|---|---|---|
| `analysis/jepa_attention_h7/protocol.json` | `/runtime/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/supervised_attention_h7/protocol.json` | `/runtime/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/supervised_gru_h7/protocol.json` | `/runtime/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/supervised_mlp_h7/mlp_protocol.json` | `/runtime/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/fresh_data_source_identification/SOURCE_IDENTIFICATION_AUDIT.json` | `/environment/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/frozen_confirmation_preparation/FROZEN_ARTIFACT_READINESS.json` | `/environment_recorded/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/frozen_confirmation_preparation/FROZEN_ARTIFACT_READINESS.json` | `/environment_current/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/stage1_probe_audit/run_001/provenance.json` | `/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/stage1_probe_audit/run_002/provenance.json` | `/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/stage2_capacity/run_002/provenance.json` | `/environment/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/v1/stage3_covariance/run_001/provenance.json` | `/environment/torch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `analysis/validation_reproducibility_h7/environment.json` | `/pytorch` | 2.8.0+cpu | main_codex_runtime | None | ABSENT |
| `synth/requirements-mlp.txt` | `torch==2.8.0` | ==2.8.0 | main_codex_runtime | None | ABSENT |
| `synth/requirements-mlp.txt` | `torch==2.8.0` | ==2.8.0 | venv_mlp | 2.8.0+cpu | MATCH(local-tag differs) |
| `synth/requirements.txt` | `scipy>=1.10` | >=1.10 | main_codex_runtime | None | ABSENT |
| `synth/requirements.txt` | `scipy>=1.10` | >=1.10 | venv_mlp | None | ABSENT |
| `synth/requirements.txt` | `scikit-learn>=1.3` | >=1.3 | main_codex_runtime | None | ABSENT |
| `synth/requirements.txt` | `scikit-learn>=1.3` | >=1.3 | venv_mlp | None | ABSENT |
| `synth/requirements.txt` | `torch>=2.1` | >=2.1 | main_codex_runtime | None | ABSENT |
| `synth/requirements.txt` | `pytest>=7` | >=7 | main_codex_runtime | None | ABSENT |
| `synth/requirements.txt` | `pytest>=7` | >=7 | venv_mlp | None | ABSENT |

## Build-level checks

| Check | Result |
|---|---|
| `torch.__config__.show()` (venv_mlp) vs `analysis/validation_reproducibility_h7/environment.json` `torch_build` | identical |
| `numpy.show_config()` (both envs) vs recorded `numpy_blas` | identical (scipy-openblas 0.3.30) |

## Interpretation

- Every python / torch / numpy / pandas record in the Stage-1, Stage-2, Stage-3A and V0 run outputs matches `venv_mlp` (python 3.12.14, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1).
- `main_codex_runtime` has no torch. Every record that carries a torch version also records `F:\synth\.venv-mlp\Scripts\python.exe` as its executable, so this is expected, not a drift.
- `synth/requirements.txt` lists scipy>=1.10, scikit-learn>=1.3, pytest>=7 and torch>=2.1. scipy, scikit-learn and pytest are installed in NEITHER environment: `requirements.txt` does not describe the environment that produced the artifacts.
- `synth/requirements-mlp.txt` pins `torch==2.8.0`; the installed build is `2.8.0+cpu` (local build tag only).
- The PATH interpreter `C:\Users\GCET\AppData\Local\Programs\Python\Python312\python.exe` (3.12.10, no numpy) was not used for any artifact (all records say 3.12.14) and is not locked.
- Nothing was fixed, installed, upgraded or removed.
