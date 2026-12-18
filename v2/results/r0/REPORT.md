# R0 reference: V1 comparators retrained through V2's data harness

Protocol `v2/protocols/R0.md` (sha256 `6a3c1fa4e15843f8…`). Development data only (≤ 2021-09-30). Guard denials: 0. Tolerance 0.001 on every score difference. **All differences within tolerance.**

Equal-athlete standardized MAE on each quarter's evaluation block (primary population: all athletes with ≥ 1 window). Seed means over seeds 0, 1, 2 (7-day mean: one value).

## Scores

| Quarter | V1 final (aux_0.3 + blend) | per seed | concat + blend | per seed | 7-day mean |
|---|---:|---|---:|---|---:|
| 2020-Q4 | 0.548800 | 0.548549, 0.549257, 0.548594 | 0.552886 | 0.552919, 0.556057, 0.549682 | 0.560879 |
| 2021-Q1 | 0.535891 | 0.536285, 0.535337, 0.536052 | 0.539695 | 0.542714, 0.535394, 0.540976 | 0.527009 |
| 2021-Q2 | 0.500411 | 0.501373, 0.497735, 0.502126 | 0.501879 | 0.500626, 0.500248, 0.504763 | 0.503171 |
| 2021-Q3 | 0.558843 | 0.559932, 0.560272, 0.556326 | 0.561348 | 0.557376, 0.562107, 0.564561 | 0.571877 |
| **mean** | 0.535987 | 0.536535, 0.535650, 0.535774 | 0.538952 | 0.538409, 0.538452, 0.539996 | 0.540734 |

## Reproduction of experiments/robustness_dev (cloud-dev `2e35e48`)

Largest absolute difference over the three per-seed scores and the seed mean; largest absolute per-window prediction difference (raw units); selection fields (epochs, readout stop, blend weights) identical to the reference.

| Quarter | Arm | max abs score diff | max abs prediction diff | selection identical |
|---|---|---:|---:|---|
| 2020-Q4 | aux_0.3 | 2.22e-15 | 1.24e-13 | True |
| 2020-Q4 | concat_blend | 0 | 0 | True |
| 2020-Q4 | r7 | 0 | n/a (no training) | n/a |
| 2020-Q4 | concat | 0 | 0 | True |
| 2021-Q1 | aux_0.3 | 4.77e-15 | 1.85e-13 | True |
| 2021-Q1 | concat_blend | 0 | 0 | True |
| 2021-Q1 | r7 | 0 | n/a (no training) | n/a |
| 2021-Q1 | concat | 0 | 0 | True |
| 2021-Q1 | control | 8.88e-15 | 1.85e-13 | True |
| 2021-Q2 | aux_0.3 | 3.33e-15 | 4.09e-14 | True |
| 2021-Q2 | concat_blend | 0 | 0 | True |
| 2021-Q2 | r7 | 0 | n/a (no training) | n/a |
| 2021-Q2 | concat | 0 | 0 | True |
| 2021-Q3 | aux_0.3 | 3.22e-15 | 1.85e-13 | True |
| 2021-Q3 | concat_blend | 0 | 0 | True |
| 2021-Q3 | r7 | 0 | n/a (no training) | n/a |
| 2021-Q3 | concat | 0 | 0 | True |

## Eligible targets and athletes (identical for every arm of a quarter)

| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | Athletes ≥ 14 | Windows (≥ 14) | Eval targets |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2020-Q4 | 4672 | 3362 | 1114 | 1950 | 35 | 31 | 1933 | 2020-10-01..2020-12-31 |
| 2021-Q1 | 6759 | 5824 | 759 | 2556 | 41 | 39 | 2545 | 2021-01-01..2021-03-31 |
| 2021-Q2 | 9150 | 7657 | 1278 | 2397 | 42 | 39 | 2372 | 2021-04-01..2021-06-30 |
| 2021-Q3 | 11563 | 10261 | 1110 | 2830 | 47 | 44 | 2802 | 2021-07-01..2021-09-30 |

## Selection record

- 2020-Q4 aux_0.3 s0: {"encoder_best_epoch": 10, "readout_stop_epoch": 30, "blend_weights": [0.4, 0.3, 0.5, 0.6, 1.0, 1.0, 1.0]}
- 2020-Q4 aux_0.3 s1: {"encoder_best_epoch": 10, "readout_stop_epoch": 30, "blend_weights": [0.7, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0]}
- 2020-Q4 aux_0.3 s2: {"encoder_best_epoch": 15, "readout_stop_epoch": 30, "blend_weights": [0.3, 0.2, 0.7, 0.6, 1.0, 0.9, 1.0]}
- 2020-Q4 concat s0: {"best_epoch": 33}
- 2020-Q4 concat s1: {"best_epoch": 37}
- 2020-Q4 concat s2: {"best_epoch": 56}
- 2020-Q4 concat_blend s0: {"blend_weights": [0.6, 0.2, 0.4, 0.6, 1.0, 1.0, 1.0], "concat_best_epoch": 33}
- 2020-Q4 concat_blend s1: {"blend_weights": [0.7, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], "concat_best_epoch": 37}
- 2020-Q4 concat_blend s2: {"blend_weights": [0.6, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0], "concat_best_epoch": 56}
- 2021-Q1 aux_0.3 s0: {"encoder_best_epoch": 10, "readout_stop_epoch": 24, "blend_weights": [0.3, 0.2, 0.1, 0.3, 1.0, 0.1, 0.3]}
- 2021-Q1 aux_0.3 s1: {"encoder_best_epoch": 5, "readout_stop_epoch": 41, "blend_weights": [0.4, 0.3, 0.2, 0.7, 1.0, 0.0, 0.2]}
- 2021-Q1 aux_0.3 s2: {"encoder_best_epoch": 10, "readout_stop_epoch": 11, "blend_weights": [0.5, 0.2, 0.0, 0.4, 1.0, 0.0, 0.4]}
- 2021-Q1 concat s0: {"best_epoch": 35}
- 2021-Q1 concat s1: {"best_epoch": 36}
- 2021-Q1 concat s2: {"best_epoch": 43}
- 2021-Q1 concat_blend s0: {"blend_weights": [0.3, 0.2, 0.2, 1.0, 1.0, 0.0, 0.5], "concat_best_epoch": 35}
- 2021-Q1 concat_blend s1: {"blend_weights": [0.4, 0.4, 0.1, 0.5, 1.0, 0.0, 1.0], "concat_best_epoch": 36}
- 2021-Q1 concat_blend s2: {"blend_weights": [0.3, 0.4, 0.1, 0.4, 1.0, 0.0, 0.6], "concat_best_epoch": 43}
- 2021-Q1 control s0: {"encoder_best_epoch": 10, "readout_stop_epoch": 24, "blend_weights": null}
- 2021-Q1 control s1: {"encoder_best_epoch": 20, "readout_stop_epoch": 11, "blend_weights": null}
- 2021-Q1 control s2: {"encoder_best_epoch": 10, "readout_stop_epoch": 14, "blend_weights": null}
- 2021-Q2 aux_0.3 s0: {"encoder_best_epoch": 10, "readout_stop_epoch": 6, "blend_weights": [0.4, 1.0, 0.3, 0.7, 1.0, 1.0, 1.0]}
- 2021-Q2 aux_0.3 s1: {"encoder_best_epoch": 10, "readout_stop_epoch": 25, "blend_weights": [0.5, 0.6, 0.4, 0.6, 1.0, 0.8, 1.0]}
- 2021-Q2 aux_0.3 s2: {"encoder_best_epoch": 5, "readout_stop_epoch": 11, "blend_weights": [0.4, 0.6, 0.5, 0.4, 1.0, 1.0, 1.0]}
- 2021-Q2 concat s0: {"best_epoch": 43}
- 2021-Q2 concat s1: {"best_epoch": 58}
- 2021-Q2 concat s2: {"best_epoch": 49}
- 2021-Q2 concat_blend s0: {"blend_weights": [0.5, 1.0, 0.5, 0.7, 1.0, 1.0, 1.0], "concat_best_epoch": 43}
- 2021-Q2 concat_blend s1: {"blend_weights": [0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0], "concat_best_epoch": 58}
- 2021-Q2 concat_blend s2: {"blend_weights": [0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0], "concat_best_epoch": 49}
- 2021-Q3 aux_0.3 s0: {"encoder_best_epoch": 5, "readout_stop_epoch": 22, "blend_weights": [0.3, 0.1, 0.4, 1.0, 1.0, 0.5, 1.0]}
- 2021-Q3 aux_0.3 s1: {"encoder_best_epoch": 5, "readout_stop_epoch": 32, "blend_weights": [0.3, 0.0, 0.4, 1.0, 1.0, 0.4, 1.0]}
- 2021-Q3 aux_0.3 s2: {"encoder_best_epoch": 5, "readout_stop_epoch": 22, "blend_weights": [0.3, 0.0, 0.2, 1.0, 1.0, 0.6, 1.0]}
- 2021-Q3 concat s0: {"best_epoch": 27}
- 2021-Q3 concat s1: {"best_epoch": 37}
- 2021-Q3 concat s2: {"best_epoch": 32}
- 2021-Q3 concat_blend s0: {"blend_weights": [0.2, 0.2, 0.4, 1.0, 1.0, 0.8, 1.0], "concat_best_epoch": 27}
- 2021-Q3 concat_blend s1: {"blend_weights": [0.2, 0.3, 0.5, 1.0, 1.0, 1.0, 1.0], "concat_best_epoch": 37}
- 2021-Q3 concat_blend s2: {"blend_weights": [0.2, 0.2, 0.6, 1.0, 1.0, 1.0, 1.0], "concat_best_epoch": 32}
