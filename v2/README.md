# SYNTH V2

A separate model built from scratch on the SoccerMon development data (≤ 2021-09-30).
- V1 is frozen and read-only.
- Design rules: `AUDIT.md` (Step 0) and `DECISIONS.md` (binding).
- Branch: `v2-dev` only.

## Environment

```bash
VENV=.venv-v2 bash scripts/cloud_setup.sh && .venv-v2/bin/pip install -r v2/requirements.txt
.venv-v2/bin/python -B -m pytest -q -p no:cacheprovider v2/tests
```

## Layout

| Path | Content |
|---|---|
| `data/` | Folds, calendar, normaliser, windows |
| `tests/` | Unit and V1-equivalence tests |
| `protocols/` | One protocol per stage, committed before that stage runs and pinned by commit hash |
| `configs/` | Configuration files |
| `results/` | Summaries and logs only; never athlete-level predictions or keys |

The modules in `data/` are:
- `folds`: rolling quarters and the dev split, with a 7-day purge and inner slices as in robustness_dev.
- `calendar`: loads the calendar through `devdata` with its date guard, and re-derives the seen flags and the integer gaps.
- `normalize`: the training-fold normaliser, the target SDs and the V1 7-day mean with its fallbacks.
- `windows`: V1's eligible targets with 28-day histories, "not yet seen" positions and the personal baseline.
