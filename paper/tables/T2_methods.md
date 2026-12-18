# Table T2. Methods

| Method | Inputs | History | Parameters and grids | Configurations tried |
|---|---|---|---|---|
| V2-INC (final V2) | 7 wellness answers, training load, metadata (V1 daily front end) | 14 days | JEPA encoder (attention fusion per day → GRU → predictor; EMA target) + 0.3 forecast head; D0 readout; rounded to answer grids | 14 of a 15-configuration cap (stages T, A, B, D, RI, L, S) |
| V1 final | as V2-INC | 7 days | V1 recipe (frozen) | reference (R0) |
| M0 / M1 (PMData) | M0: as V2-INC; M1: + six daily Fitbit summaries | 14 days | V2 recipe refitted per fold | 2 learned |
| V3 | as V2 spec | 14 days | complete spec architecture trained end to end | 1 |
| 7-day median / mean | own past answers | 7 days | none (deterministic) | baselines |
| Persistence (PMData) | own past answers | last observed answer within the preceding seven calendar days, with the athlete's training mean as the fallback when no valid answer is available (population training mean if the athlete has none) | none (deterministic) | baseline |
| Personal-baseline members | own past answers | 28 days | rolling median windows (3, 7, 14, 28) days; EWM half-lives (3, 7, 14) days | 7 deterministic, descriptive |
| BPB | members | 28 days | per answer and fold, the member with the lowest inner-slice rounded MAE | 1 rule |
| Elastic Net (squared loss) | 420 features (V1 inputs, 14 days, + personal statistics) | 28 days | alpha ∈ {0.001, 0.003, 0.01, 0.03, 0.1}; l1_ratio ∈ {0.1, 0.5, 0.9}; inner-slice choice per answer and fold | 15 grid points per answer and fold |
| LightGBM (L1 objective) | 420 features | 28 days | num_leaves ∈ {7, 31}; min_data_in_leaf ∈ {20, 100}; ≤ 2000 rounds, early stopping patience 100; seeds 0/1/2 | 4 grid points per answer, fold and seed |
| V2 wellness-only | V2-INC without training-load inputs | 14 days | input ablation of V2-INC | 1 (3 seeds) |

Grids are read from the pinned code (`paper/supp_baselines/tabular.py`, `features.py`); the V2 count from `v2/results/s/results.json` configurations. Full ledger: supplement S3.
