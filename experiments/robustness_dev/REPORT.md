# Development robustness of the pre-chosen improved model: rolling-origin quarters

*Run 2026-10-14 in the cloud container (Linux, 4 vCPU, torch 2.8.0+cpu, 1 thread per worker, deterministic) under
`PROTOCOL.md` (committed before any training, commit `c97c776`, unchanged since; protocol sha256 recorded in `results.json`).
Development data only (<= 2021-09-30); no test-period data was loaded; write-guard denials 0. This is development
evidence, not confirmation.*

## Summary

- **Equivalence check 1: PASS.** The split-general code reproduces `experiments/improve` per seed within 1.2e-08
  (tolerance 1e-6), with identical encoder epochs, readout stopping epochs and blend weights.
- **Improved − refit control: robust.** Mean Δ across the 4 blocks −0.0174, combined 95% CI [−0.0245, −0.0102]; 4 of 4
  blocks favour the improved model.
- **Improved − supervised concat: robust.** Mean Δ −0.0246, combined CI [−0.0329, −0.0162]; 4 of 4 blocks.
- **Improved − 7-day mean: not robust.** Mean Δ −0.0047, combined CI [−0.0117, +0.0019], which includes zero; 3 of 4 blocks
  (2021-Q1 favours the 7-day mean, +0.0089 [−0.0022, +0.0208]).
- The sensitivity population (athletes with >= 14 targets in the block) gives the same picture (section 4).
- Configurations: 3 trained recipes plus 1 baseline on 4 blocks (plus the same 3 recipes on the development split as
  references). Nothing was chosen on block data; no other configuration was scored.

## 1. Equivalence check 1 (development split; must pass before any block)

| Configuration | Seed | `experiments/improve` | This run | Difference | Encoder epoch | Readout stop | Blend weights |
|---|---:|---:|---:|---:|---|---|---|
| aux_0.3 / L4 / blend / mlp | 0 | 0.5569599359 | 0.5569599303 | −5.6e-09 | 10 = 10 | 5 = 5 | identical |
| aux_0.3 / L4 / blend / mlp | 1 | 0.5563954370 | 0.5563954374 | +4.2e-10 | 10 = 10 | 22 = 22 | identical |
| aux_0.3 / L4 / blend / mlp | 2 | 0.5524564842 | 0.5524564959 | +1.2e-08 | 10 = 10 | 5 = 5 | identical |
| control / L4 / plain / mlp | 0 | 0.5713738631 | 0.5713738605 | −2.6e-09 | 15 = 15 | 17 = 17 | |
| control / L4 / plain / mlp | 1 | 0.5663579824 | 0.5663579885 | +6.1e-09 | 15 = 15 | 6 = 6 | |
| control / L4 / plain / mlp | 2 | 0.5707489650 | 0.5707489691 | +4.1e-09 | 10 = 10 | 5 = 5 | |

**Check 2.** The refitted development normalizer equals the frozen one bit-exactly, and the training and validation
windows equal the frozen packs. **Check 3.** Writes were confined to `experiments/robustness_dev/`, and the guard
denied 0 opens. **Concat wrapper:** in every concat fit (15 of 15) the refit wrapper reproduced `train_fusion`'s
selected predictions bit-exactly.

## 2. Honest-selection development references (descriptive only)

Development split: training ≤ 2021-06-30, validation 2021-07-08..09-30, 47 athletes. Every model below except the
frozen V0 concat was selected on the inner slice.

| Model | Validation | Per seed |
|---|---:|---|
| Improved (pre-chosen, aux_0.3 / L4 / blend / mlp) | **0.5553** | 0.5570 / 0.5564 / 0.5525 |
| Honest-selection refit control (plain MLP) | 0.5695 | 0.5714 / 0.5664 / 0.5707 |
| Honest-selection supervised concat (inner-slice epoch, refit) | 0.5715 | 0.5671 / 0.5761 / 0.5713 |
| Frozen V0 concat (epoch selected on validation) | 0.5633 | |
| 7-day mean | 0.5733 | |

Improved − honest control −0.0142 [−0.0222, −0.0066]; improved − honest concat −0.0162 [−0.0240, −0.0082]; improved −
7-day mean −0.0181 [−0.0284, −0.0080]. Honest selection costs concat about 0.008 relative to its frozen
validation-selected number, in line with the readout-selection optimism already found for the 64D model (0.006).

## 3. Blocks (primary population: all athletes with ≥ 1 eligible window)

Seed-mean equal-athlete standardized MAE, using each split's own training-side SDs (lower is better). Δ = improved −
comparator, with a paired whole-athlete bootstrap 95% CI (2,000 draws, seed 1729).

| Block | Windows (athletes) | Improved | Refit control | Concat | 7-day mean | Δ vs control | Δ vs concat | Δ vs 7-day mean |
|---|---|---:|---:|---:|---:|---|---|---|
| 2020-Q4 | 1,950 (35) | 0.5488 | 0.5698 | 0.5810 | 0.5609 | −0.0210 [−0.0381, −0.0062] | −0.0322 [−0.0501, −0.0153] | −0.0121 [−0.0213, −0.0035] |
| 2021-Q1 | 2,556 (41) | 0.5359 | 0.5537 | 0.5576 | 0.5270 | −0.0178 [−0.0229, −0.0127] | −0.0217 [−0.0297, −0.0128] | +0.0089 [−0.0022, +0.0208] |
| 2021-Q2 | 2,397 (42) | 0.5004 | 0.5226 | 0.5303 | 0.5032 | −0.0222 [−0.0327, −0.0113] | −0.0299 [−0.0432, −0.0173] | −0.0028 [−0.0089, +0.0037] |
| 2021-Q3 | 2,830 (47) | 0.5588 | 0.5674 | 0.5736 | 0.5719 | −0.0086 [−0.0159, −0.0015] | −0.0147 [−0.0226, −0.0068] | −0.0130 [−0.0220, −0.0037] |

Per-seed scores:

| Block | Improved | Refit control | Concat |
|---|---|---|---|
| 2020-Q4 | 0.5485 / 0.5493 / 0.5486 | 0.5687 / 0.5674 / 0.5734 | 0.5831 / 0.5894 / 0.5704 |
| 2021-Q1 | 0.5363 / 0.5353 / 0.5361 | 0.5542 / 0.5490 / 0.5578 | 0.5586 / 0.5533 / 0.5608 |
| 2021-Q2 | 0.5014 / 0.4977 / 0.5021 | 0.5277 / 0.5164 / 0.5236 | 0.5287 / 0.5250 / 0.5373 |
| 2021-Q3 | 0.5599 / 0.5603 / 0.5563 | 0.5673 / 0.5705 / 0.5645 | 0.5673 / 0.5746 / 0.5788 |

Selected settings, all on inner slices. Seeds are separated by "/"; blend weights are listed for readiness, fatigue,
sleep duration, sleep quality, stress, soreness and mood, in that order:

| Block | Improved: encoder epoch / readout stop | Improved: blend weights | Control: encoder epoch / readout stop | Concat epoch |
|---|---|---|---|---|
| 2020-Q4 | 10/30, 10/30, 15/30 | .4 .3 .5 .6 1 1 1; .7 .3 .3 .5 1 1 1; .3 .2 .7 .6 1 .9 1 | 10/20, 10/30, 20/30 | 33, 37, 56 |
| 2021-Q1 | 10/24, 5/41, 10/11 | .3 .2 .1 .3 1 .1 .3; .4 .3 .2 .7 1 0 .2; .5 .2 0 .4 1 0 .4 | 10/24, 20/11, 10/14 | 35, 36, 43 |
| 2021-Q2 | 10/6, 10/25, 5/11 | .4 1 .3 .7 1 1 1; .5 .6 .4 .6 1 .8 1; .4 .6 .5 .4 1 1 1 | 10/6, 10/61, 10/11 | 43, 58, 49 |
| 2021-Q3 | 5/22, 5/32, 5/22 | .3 .1 .4 1 1 .5 1; .3 0 .4 1 1 .4 1; .3 0 .2 1 1 .6 1 | 20/6, 20/23, 20/22 | 27, 37, 32 |

Descriptive observation, with no attribution: the blend gives stress weight 1.0 (pure 7-day mean) in all 12 improved
fits, and it often gives soreness and mood 1.0 as well. In 2021-Q1, the only block that favours the 7-day mean, the
inner slice chose low weights for soreness (0-0.1) and mood (0.2-0.4). In that block the improved model's per-target
error exceeds the 7-day mean's on soreness (0.613 vs 0.571) and mood (0.435 vs 0.408).

## 4. Across blocks (reading rule fixed in PROTOCOL.md section 6)

Combined CI: a paired bootstrap that resamples athletes jointly across the 4 blocks (one multiplicity matrix over the
union of athletes, 2,000 draws, seed 1729). Its statistic is the unweighted mean of the 4 per-block Δ. "Robust"
requires the combined CI to exclude zero AND Δ̂ < 0 in at least 3 of 4 blocks.

**Primary population** (50 athletes in the union):

| Comparison | Mean Δ | Combined 95% CI | Blocks favouring improved | Reading |
|---|---:|---|---:|---|
| Improved − refit control | −0.0174 | [−0.0245, −0.0102] | 4 / 4 | **robust** |
| Improved − supervised concat | −0.0246 | [−0.0329, −0.0162] | 4 / 4 | **robust** |
| Improved − 7-day mean | −0.0047 | [−0.0117, +0.0019] | 3 / 4 | **not robust** |

**Sensitivity population** (athletes with ≥ 14 targets in the block; 49 in the union; descriptive, no label):

| Comparison | 2020-Q4 | 2021-Q1 | 2021-Q2 | 2021-Q3 | Mean Δ | Combined CI | Count |
|---|---|---|---|---|---:|---|---:|
| vs control | −0.0135 [−0.0251, −0.0018] | −0.0175 [−0.0225, −0.0124] | −0.0266 [−0.0357, −0.0173] | −0.0079 [−0.0148, −0.0011] | −0.0164 | [−0.0219, −0.0106] | 4/4 |
| vs concat | −0.0271 [−0.0419, −0.0129] | −0.0222 [−0.0297, −0.0150] | −0.0345 [−0.0474, −0.0223] | −0.0141 [−0.0222, −0.0056] | −0.0245 | [−0.0317, −0.0168] | 4/4 |
| vs 7-day mean | −0.0118 [−0.0217, −0.0035] | +0.0043 [−0.0059, +0.0147] | −0.0014 [−0.0067, +0.0047] | −0.0133 [−0.0229, −0.0035] | −0.0055 | [−0.0118, +0.0005] | 3/4 |

**Least-exposed blocks (2020-Q4, 2021-Q1; descriptive only):** mean Δ vs control −0.0194 (signs −, −); vs concat −0.0269
(−, −); vs 7-day mean −0.0016 (−, +).

## 5. Exposure and limitations (from PROTOCOL.md section 7)

- 2021-Q3 contains the development validation period on which the recipe was judged and 62 configurations were
  scored. 2021-Q2 contains the inner slice used to pick λ and the readout. Their advantages are not independent of
  that selection.
- The expanding window confounds training size and season phase. 2020-Q4 trains on 4,672 windows, and the 2021-Q1
  inner slice has only 759. Differences between quarters, including 2021-Q1's result against the 7-day mean, must not
  be attributed to either cause after the fact.
- Development data were used throughout the project, and the comparators are retrained recipes, not the frozen
  models. This is not confirmation. The locked Phase-3 study, which includes 2021-Q4, remains on the local machine.

## 6. Files and run

- `PROTOCOL.md` was committed before training. `run.py` holds the code; one code version was used for all 45 fits.
- `fits/<split>/` holds per-fit predictions and settings.
- `blocks/<block>.json` holds per-block statistics with per-athlete composites. Each block was committed as soon as it
  finished.
- `dev_equivalence.json` holds the check 1 results and the development references.
- `results.json` holds the summary.
- `run_log_dev.txt` and `run_log_blocks.txt` are the run logs.
- Wall-clock time: development split 6.7 min, the 4 blocks 13.3 min (4 workers; 71 fit-minutes in total, below the
  45-60 min estimate). The smoke run was written outside the repository and is not reported.

## 7. Amendment 1: blend comparison arms (PROTOCOL.md section 9)

*Protocol amendment committed (`0a579f9`) before these arms ran. The improved arm and its cached fits are unchanged.
Outputs: `dev_amendment1.json`, `blocks_amendment1/`, `results_amendment1.json`, `run_log_amend1.txt`. Guard denials
0.*

**Concat wrapper test (section 3.1; asked about after the main study).** It ran in all 15 concat fits. The check
re-trains concat on the inner fit for the selected number of epochs with the wrapper and requires its inner-slice
predictions to equal `train_fusion`'s restored best-checkpoint predictions under `np.array_equal`; any difference raises
an error and stops the run. All 15 passed; the log lines read "concat wrapper reproduces train_fusion exactly at epoch
N", with N = 38/50/47 on the development split, 33/37/56 in 2020-Q4, 35/36/43 in 2021-Q1, 43/58/49 in 2021-Q2 and
27/37/32 in 2021-Q3. The refit on the whole training side then uses the same wrapper; `train_fusion` has no
no-validation mode, so that step cannot be compared against it directly. The amendment regenerated the 15 concat
selection models with the wrapper, and all 15 reproduced the cached inner scores exactly.

**Checks.**
- Control + blend on the development split reproduces `experiments/improve` `control|L4|blend|mlp` per seed:
  0.5580270552 / 0.5568395227 / 0.5577951340 (differences −1.0e-09, +1.3e-09, +6.0e-09; tolerance 1e-6), with identical
  readout stopping epochs and blend weights. **PASS.**
- In all 15 control + blend fits, the retrained control encoders' selected epochs equal the cached control fits'.

**Development split (descriptive):**

| Model | Validation |
|---|---:|
| Improved | 0.5553 |
| Control + blend | 0.5576 |
| Concat + blend | 0.5587 |
| 7-day mean | 0.5733 |

Improved − concat+blend −0.0034 [−0.0066, −0.0003]; improved − control+blend −0.0023 [−0.0050, −0.0001]; concat+blend − 7-day
mean −0.0146 [−0.0235, −0.0059].

**Blocks (primary population).** Seed-mean scores:

| Block | Improved | Concat + blend | Control + blend | 7-day mean |
|---|---:|---:|---:|---:|
| 2020-Q4 | 0.5488 | 0.5529 (0.5529 / 0.5561 / 0.5497) | 0.5507 (0.5485 / 0.5525 / 0.5513) | 0.5609 |
| 2021-Q1 | 0.5359 | 0.5397 (0.5427 / 0.5354 / 0.5410) | 0.5366 (0.5367 / 0.5337 / 0.5395) | 0.5270 |
| 2021-Q2 | 0.5004 | 0.5019 (0.5006 / 0.5002 / 0.5048) | 0.5014 (0.5025 / 0.5012 / 0.5006) | 0.5032 |
| 2021-Q3 | 0.5588 | 0.5613 (0.5574 / 0.5621 / 0.5646) | 0.5585 (0.5587 / 0.5590 / 0.5579) | 0.5719 |

Δ (first-named minus second), with paired athlete-bootstrap 95% CIs:

| Block | Improved − concat+blend | Improved − control+blend | Concat+blend − 7-day mean |
|---|---|---|---|
| 2020-Q4 | −0.0041 [−0.0077, −0.0009] | −0.0019 [−0.0037, +0.0001] | −0.0080 [−0.0188, +0.0021] |
| 2021-Q1 | −0.0038 [−0.0082, +0.0013] | −0.0007 [−0.0030, +0.0015] | +0.0127 [+0.0017, +0.0250] |
| 2021-Q2 | −0.0015 [−0.0041, +0.0010] | −0.0010 [−0.0023, +0.0004] | −0.0013 [−0.0063, +0.0041] |
| 2021-Q3 | −0.0025 [−0.0049, −0.0001] | +0.0003 [−0.0020, +0.0027] | −0.0105 [−0.0185, −0.0025] |

**Across blocks** (joint athlete bootstrap; 50 athletes in the union; section-6 rule applied to the first-named arm):

| Comparison | Mean Δ | Combined 95% CI | Blocks favouring first / second | Reading |
|---|---:|---|---|---|
| Improved − concat+blend | −0.0030 | [−0.0046, −0.0013] | 4 / 0 | **robust** |
| Improved − control+blend | −0.0008 | [−0.0019, +0.0003] | 3 / 1 | **not robust** |
| Concat+blend − 7-day mean | −0.0018 | [−0.0083, +0.0043] | 3 / 1 | **not robust** |

Sensitivity population (49 athletes; descriptive): improved − concat+blend −0.0029 [−0.0045, −0.0012], 4/4;
improved − control+blend −0.0007 [−0.0016, +0.0003], 3/4; concat+blend − 7-day mean −0.0026 [−0.0086, +0.0031], 3/4.

**All blend weights** (chosen on inner slices; per seed 0; 1; 2; targets in the order readiness, fatigue, sleep
duration, sleep quality, stress, soreness, mood):

| Split | Improved (aux_0.3) | Concat + blend | Control + blend |
|---|---|---|---|
| dev | .4 .3 .3 .6 1 .5 1; .2 0 .3 .3 1 .5 1; .4 0 .3 .4 1 .3 1 | .2 .2 .4 .5 1 1 1; .3 .2 .4 1 1 1 1; .3 .2 .4 .5 1 .7 1 | .4 .1 .3 .6 1 .6 1; .4 .2 .3 .5 1 .3 1; .4 .1 .4 .7 1 .3 1 |
| 2020-Q4 | .4 .3 .5 .6 1 1 1; .7 .3 .3 .5 1 1 1; .3 .2 .7 .6 1 .9 1 | .6 .2 .4 .6 1 1 1; .7 .5 .5 .5 1 1 1; .6 .4 .4 .4 1 1 1 | .6 .4 .5 .6 1 1 1; .7 .5 .4 .5 1 1 1; .5 .2 .7 .6 1 1 1 |
| 2021-Q1 | .3 .2 .1 .3 1 .1 .3; .4 .3 .2 .7 1 0 .2; .5 .2 0 .4 1 0 .4 | .3 .2 .2 1 1 0 .5; .4 .4 .1 .5 1 0 1; .3 .4 .1 .4 1 0 .6 | .3 .2 .1 .7 1 0 .5; .4 .4 .2 .8 1 0 .4; .4 .1 .1 .8 1 0 .5 |
| 2021-Q2 | .4 1 .3 .7 1 1 1; .5 .6 .4 .6 1 .8 1; .4 .6 .5 .4 1 1 1 | .5 1 .5 .7 1 1 1; .5 1 .5 .5 1 1 1; .5 1 .5 .5 1 1 1 | .3 1 .5 .7 1 1 1; .4 .7 .5 .4 1 1 1; .5 .9 .5 1 1 1 1 |
| 2021-Q3 | .3 .1 .4 1 1 .5 1; .3 0 .4 1 1 .4 1; .3 0 .2 1 1 .6 1 | .2 .2 .4 1 1 .8 1; .2 .3 .5 1 1 1 1; .2 .2 .6 1 1 1 1 | .5 0 .5 1 1 .6 1; .4 0 .4 1 1 .3 1; .3 0 .2 1 1 .5 1 |

**Configurations:** 5 trained recipes plus 1 baseline, on 4 blocks and the development split. Nothing was chosen on
block data. Exposure and limitations as in section 5 apply unchanged.
