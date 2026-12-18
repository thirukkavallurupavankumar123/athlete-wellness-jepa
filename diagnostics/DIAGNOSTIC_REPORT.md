# Diagnostic report: where the frozen Stage-2 64D JEPA + MLP pipeline loses information

*Diagnostics only, separate from the locked retrospective study (RETRO_PROTOCOL_v1.1). Development data only: probes fitted on training-period targets (<= 2021-06-30), evaluated on validation (2021-07-08..2021-09-30). The test period was not loaded. Nothing was fixed or retrained.*

## Lead

The frozen 64D + MLP pipeline (validation MAE 0.5615, 9 frozen fits) loses or misplaces accuracy in three places, in order of size.

1. **Errors concentrate on big-swing days.** On the third of validation days whose truth is furthest from the athlete's own 7-day mean, MAE is 0.865, against 0.322 on the most stable third. That tercile carries about 52% of the summed tercile error. The pipeline already beats the 7-day mean there (-0.058, 95% CI [-0.081, -0.033]) and ties supervised concat (-0.006, [-0.012, +0.001]). Within athletes, predictions are strongly under-dispersed: the within-athlete prediction-SD / truth-SD ratio ranges from 0.25 (sleep duration) to 0.54.
2. **Stable days are lost to the athlete's own baseline.** On the most stable third, 64D + MLP is worse than the 7-day mean by +0.071 (95% CI [+0.049, +0.098]), while concat behaves the same (-0.004, [-0.012, +0.004]). Athlete-level bias is 6.7% of MSE (95% CI [4.4%, 9.5%]), against 1.2% [0.6%, 1.9%] for the 7-day mean. Removing each athlete's own mean validation error would cut MAE from 0.5615 to 0.5475 (an in-sample oracle, for scale only).
3. **The frozen encoder adds little decodable information beyond the raw inputs, and the loss sits upstream of the predictor.** Under the same training-only probe recipe, raw 7-day inputs (L0) to predictor output (L4) improves Ridge by only -0.0059 (95% CI [-0.0207, +0.0083]) and MLP by -0.0230 [-0.0315, -0.0139]. No ladder stage reaches supervised concat (0.5633); the best is L4 + MLP at 0.5674. The predictor output is compressed to effective rank 4.3 of 64 (top-5 components 96% of variance), yet L3 to L4 still gains -0.0034 [-0.0060, -0.0009]. So the compression is not where information is lost. The JEPA target space itself keeps the answers: the L5 ceiling probe reaches 0.068.

Not a loss point: temporal reach. The GRU uses the whole week. Restricting it to D-3..D-1 costs +0.0143 [+0.0078, +0.0200], and blanking wellness D-7..D-2 costs +0.106 [+0.089, +0.124]. Blanking D-1 alone costs +0.024 [+0.019, +0.030]. The pipeline behaves largely as a learned multi-day level estimator.

## 0. Setup and checks

- **Runtime.** `retro_prep/env_archive/` does not exist. The runtime was verified with the frozen `confirmation.inference.runtime()` lock (python 3.12.14, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1; 1 thread; deterministic algorithms).
- **Data.** Calendar rows dated after 2021-09-30 were discarded as text before parsing (4600 rows; max date loaded 2021-09-30). Training windows: 11775 (2020-01-16..2021-06-30). Validation windows: 2607 over 47 athletes. Both packs are equal to the frozen development packs: True. Write guard: 0 denied opens.
- **Probes** (training-period fits only). Ridge: frozen fit_ridge; per-variable alpha on inner slice from (0.01, 0.1, 1, 10, 100, 1000, 1e4, 1e5); refit on all training targets. MLP: D->32->7, AdamW 1e-3/1e-4, batch 128, clip 1, athlete-weighted MSE; stopping epoch on inner slice (patience 15, max 100); retrained on all training targets for that epoch count; probe seed 0. Inner slice: inner validation 2021-05-20..06-30; inner fit <= 2021-05-12. The diagnostic alpha grid adds 1e4 and 1e5 to the frozen grid, because a one-seed smoke run put the high-dimensional stages on the frozen grid's edge (1000).
- **L4 reproduction check: PASSED.** The frozen Stage-2 readouts applied to freshly extracted L4 give 64D Ridge 0.572210 / MLP 0.561479 (refs 0.572210 / 0.561479) and 16D 0.589958 / 0.581728 (refs 0.589958 / 0.581728), all within 1e-4, with predictions bit-identical to the frozen inference layer. Those frozen readouts selected alpha/stopping on validation. Refitting at L4 with the inner-slice recipe gives 0.5737 / 0.5674; the difference is validation-selection optimism, not lost information.
- **References reproduced.** concat 0.563326 (0.563326) and 7-day mean 0.573332 (0.573332).
- **Uncertainty.** Paired whole-athlete percentile bootstrap: 2,000 draws, seed 1729, the same resamples for every comparison. MLP probe seed 0 only, per encoder seed. Frozen 64D + MLP anatomy uses all 9 frozen fits; metrics are averaged, predictions never.

## 1. Information ladder (main analysis)

Probes refitted per stage on training-period targets only (recipe in section 0). Validation equal-athlete standardized MAE; seed means over the three encoder seeds (L0 has no encoder). Lower is better.

| Stage | 64D Ridge seeds 0/1/2 | 64D Ridge mean | 64D MLP seeds 0/1/2 | 64D MLP mean | 16D Ridge mean | 16D MLP mean |
|---|---|---|---|---|---|---|
| L0 raw 7-day inputs (flattened) | 0.5795 | **0.5795** | 0.5904 | **0.5904** | 0.5795 | 0.5904 |
| L1 per-day encoder outputs (training, wellness, metadata) x 7 | 0.5847 / 0.5850 / 0.5880 | **0.5859** | 0.6055 / 0.5975 / 0.5995 | **0.6009** | 0.5911 | 0.5944 |
| L2 fused daily states x 7 | 0.5797 / 0.5827 / 0.5842 | **0.5822** | 0.5839 / 0.5834 / 0.5860 | **0.5844** | 0.5953 | 0.5931 |
| L2b fused state of D-1 only | 0.6112 / 0.6099 / 0.6158 | **0.6123** | 0.6153 / 0.6138 / 0.6162 | **0.6151** | 0.6284 | 0.6270 |
| L3 GRU final hidden | 0.5745 / 0.5732 / 0.5746 | **0.5741** | 0.5720 / 0.5708 / 0.5697 | **0.5708** | 0.5902 | 0.5854 |
| L4 predictor output | 0.5714 / 0.5756 / 0.5741 | **0.5737** | 0.5649 / 0.5695 / 0.5678 | **0.5674** | 0.5873 | 0.5817 |
| L5 ceiling: EMA target latent of TRUE next-day wellness | 0.1800 / 0.2097 / 0.2144 | **0.2014** | 0.0599 / 0.0677 / 0.0773 | **0.0683** | 0.2858 | 0.1747 |
| GRU run on D-3..D-1 only | 0.5859 / 0.5844 / 0.5866 | **0.5857** | 0.5860 / 0.5842 / 0.5851 | **0.5851** | 0.6026 | 0.5976 |
| GRU run on D-1 only | 0.6188 / 0.6141 / 0.6152 | **0.6160** | 0.6207 / 0.6155 / 0.6166 | **0.6176** | 0.6291 | 0.6245 |

Frozen Stage-2 readouts applied to the freshly extracted L4: 64D Ridge 0.572210 (ref 0.572210), 64D MLP 0.561479 (ref 0.561479), 16D Ridge 0.589958 (ref 0.589958), 16D MLP 0.581728 (ref 0.581728); predictions bit-identical to the frozen inference layer: True. These frozen readouts chose alpha/stopping on validation; the ladder's L4 row uses the inner-slice recipe, so the gap between the two is the optimism of validation-based readout selection.

![Information ladder](ladder.svg)

### Stage-to-stage jumps (Delta = later stage - earlier stage; negative = later stage better; paired athlete bootstrap, 2,000 draws, seed 1729)

| Jump (64D) | Ridge Delta | Ridge 95% CI | MLP Delta | MLP 95% CI |
|---|---|---|---|---|
| L0->L1 | +0.0064 | [-0.0020, +0.0147] | +0.0105 | [+0.0048, +0.0159] |
| L1->L2 | -0.0037 | [-0.0067, -0.0008] | -0.0164 | [-0.0229, -0.0104] |
| L2->L3 | -0.0081 | [-0.0163, -0.0009] | -0.0136 | [-0.0179, -0.0090] |
| L3->L4 | -0.0004 | [-0.0064, +0.0055] | -0.0034 | [-0.0060, -0.0009] |
| L2->L2b | +0.0301 | [+0.0207, +0.0396] | +0.0307 | [+0.0196, +0.0441] |
| L2b->L3 | -0.0382 | [-0.0510, -0.0266] | -0.0443 | [-0.0576, -0.0325] |
| L4->L5 | -0.3723 | [-0.4150, -0.3301] | -0.4991 | [-0.5498, -0.4505] |
| L3->G3 | +0.0116 | [+0.0034, +0.0202] | +0.0143 | [+0.0078, +0.0200] |
| L3->G1 | +0.0419 | [+0.0288, +0.0568] | +0.0468 | [+0.0340, +0.0614] |
| L0->L4 | -0.0059 | [-0.0207, +0.0083] | -0.0230 | [-0.0315, -0.0139] |

### 64D minus 16D at each stage (same probe recipe)

| Stage | Ridge 64-16 | 95% CI | MLP 64-16 | 95% CI |
|---|---|---|---|---|
| L1 | -0.0052 | [-0.0087, -0.0020] | +0.0065 | [+0.0011, +0.0119] |
| L2 | -0.0130 | [-0.0205, -0.0061] | -0.0087 | [-0.0137, -0.0037] |
| L2b | -0.0160 | [-0.0246, -0.0081] | -0.0119 | [-0.0169, -0.0070] |
| L3 | -0.0161 | [-0.0246, -0.0086] | -0.0146 | [-0.0192, -0.0100] |
| L4 | -0.0136 | [-0.0225, -0.0057] | -0.0143 | [-0.0205, -0.0081] |
| L5 | -0.0844 | [-0.0935, -0.0769] | -0.1064 | [-0.1229, -0.0928] |
| G3 | -0.0170 | [-0.0221, -0.0117] | -0.0125 | [-0.0168, -0.0083] |
| G1 | -0.0131 | [-0.0200, -0.0068] | -0.0069 | [-0.0117, -0.0020] |

## 2. Representation health (validation representations; seed means)

Effective rank = exp(entropy of the centered covariance spectrum). Near-dead = variance < 1e-4. Mean |corr| over live dimensions.

| Stage | Model | Dims | Eff. rank | Eff. rank / dims | Top-1 var | Top-3 var | Top-5 var | Near-dead dims | Mean |corr| |
|---|---|---|---|---|---|---|---|---|---|
| L0 | inputs | 182.0 | 46.0 | 0.253 | 0.177 | 0.283 | 0.336 | 12.0 | 0.134 |
| L1 | 64D | 1344.0 | 49.7 | 0.037 | 0.118 | 0.262 | 0.340 | 0.0 | 0.106 |
| L1 | 16D | 336.0 | 35.2 | 0.105 | 0.184 | 0.336 | 0.410 | 0.0 | 0.118 |
| L2 | 64D | 448.0 | 42.2 | 0.094 | 0.159 | 0.323 | 0.396 | 0.0 | 0.162 |
| L2 | 16D | 112.0 | 28.2 | 0.252 | 0.221 | 0.395 | 0.474 | 0.0 | 0.196 |
| L2b | 64D | 64.0 | 9.0 | 0.141 | 0.229 | 0.555 | 0.754 | 0.0 | 0.282 |
| L2b | 16D | 16.0 | 6.4 | 0.397 | 0.308 | 0.670 | 0.876 | 0.0 | 0.295 |
| L3 | 64D | 64.0 | 11.8 | 0.184 | 0.323 | 0.623 | 0.747 | 0.0 | 0.292 |
| L3 | 16D | 16.0 | 6.3 | 0.395 | 0.386 | 0.732 | 0.876 | 0.0 | 0.305 |
| L4 | 64D | 64.0 | 4.3 | 0.068 | 0.456 | 0.837 | 0.962 | 0.0 | 0.421 |
| L4 | 16D | 16.0 | 3.2 | 0.198 | 0.562 | 0.917 | 0.997 | 0.0 | 0.469 |
| L5 | 64D | 64.0 | 6.8 | 0.107 | 0.273 | 0.667 | 0.882 | 0.0 | 0.330 |
| L5 | 16D | 16.0 | 4.8 | 0.300 | 0.366 | 0.805 | 0.965 | 0.0 | 0.374 |
| G3 | 64D | 64.0 | 12.4 | 0.194 | 0.295 | 0.592 | 0.734 | 0.0 | 0.280 |
| G3 | 16D | 16.0 | 6.6 | 0.411 | 0.347 | 0.712 | 0.874 | 0.0 | 0.292 |
| G1 | 64D | 64.0 | 11.6 | 0.182 | 0.249 | 0.560 | 0.744 | 0.0 | 0.272 |
| G1 | 16D | 16.0 | 6.4 | 0.401 | 0.314 | 0.700 | 0.890 | 0.0 | 0.291 |

## 3. Per-target MAE / SD along the ladder (64D, seed means)

Bold marks, for each target and probe family, the information step (L0->L3 or L3->L4) with the larger MAE increase, when positive (a real loss). 'L4 - L5' is the remaining gap to the target-latent ceiling (not a loss step; mostly next-day unpredictability).

**RIDGE probes**

| Target | L0 | L3 | L4 | L5 ceiling | L0->L3 | L3->L4 | L4 - L5 |
|---|---|---|---|---|---|---|---|
| readiness | 0.5475 | 0.5533 | 0.5577 | 0.2344 | **+0.0058** | +0.0044 | +0.3233 |
| fatigue | 0.6183 | 0.6418 | 0.6370 | 0.1784 | **+0.0235** | -0.0048 | +0.4586 |
| sleep_duration | 0.7639 | 0.7373 | 0.7446 | 0.2483 | -0.0266 | **+0.0073** | +0.4963 |
| sleep_quality | 0.6776 | 0.6653 | 0.6624 | 0.2036 | -0.0123 | -0.0029 | +0.4588 |
| stress | 0.3788 | 0.3612 | 0.3611 | 0.1524 | -0.0175 | -0.0002 | +0.2087 |
| soreness | 0.5994 | 0.6001 | 0.6053 | 0.1805 | +0.0007 | **+0.0053** | +0.4248 |
| mood | 0.4714 | 0.4596 | 0.4477 | 0.2121 | -0.0118 | -0.0120 | +0.2355 |

**MLP probes**

| Target | L0 | L3 | L4 | L5 ceiling | L0->L3 | L3->L4 | L4 - L5 |
|---|---|---|---|---|---|---|---|
| readiness | 0.5536 | 0.5412 | 0.5473 | 0.0712 | -0.0124 | **+0.0061** | +0.4761 |
| fatigue | 0.6411 | 0.6274 | 0.6264 | 0.0714 | -0.0137 | -0.0010 | +0.5550 |
| sleep_duration | 0.7611 | 0.7413 | 0.7488 | 0.0817 | -0.0197 | **+0.0075** | +0.6671 |
| sleep_quality | 0.6825 | 0.6702 | 0.6609 | 0.0656 | -0.0123 | -0.0093 | +0.5953 |
| stress | 0.4079 | 0.3604 | 0.3489 | 0.0604 | -0.0475 | -0.0114 | +0.2885 |
| soreness | 0.6116 | 0.5992 | 0.5961 | 0.0640 | -0.0124 | -0.0032 | +0.5321 |
| mood | 0.4750 | 0.4560 | 0.4433 | 0.0637 | -0.0191 | -0.0127 | +0.3796 |


## 4. Error anatomy: frozen 64D + MLP (all 9 frozen fits, metrics averaged) vs 7-day mean and supervised concat

### 4a. Athlete-level bias vs within-athlete error

MSE decomposition in standardized units, per athlete and target: mean e^2 = bias^2 + within-athlete variance, averaged with equal athletes and targets. 'Oracle de-biased MAE' subtracts each athlete's own mean validation error (an in-sample oracle, for scale only).

| Model | Bias share of MSE | 95% CI | MAE | Oracle de-biased MAE | Per-athlete share min/q1/med/q3/max |
|---|---|---|---|---|---|
| 64D+MLP | 0.067 | [+0.044, +0.095] | 0.5615 | 0.5475 | 0.01 / 0.02 / 0.04 / 0.08 / 0.34 |
| 7-day mean | 0.012 | [+0.006, +0.019] | 0.5733 | 0.5783 | 0.00 / 0.00 / 0.00 / 0.01 / 0.07 |
| concat | 0.080 | [+0.052, +0.115] | 0.5633 | 0.5428 | 0.01 / 0.03 / 0.06 / 0.10 / 0.40 |

### 4b. Error by tercile of swing = mean_v |truth - 7-day mean| / SD (thresholds 0.352, 0.619)

| Bin | Windows | Athletes | 64D+MLP | 7-day mean | concat | 64D - 7-day (95% CI) | 64D - concat (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 stable | 869 | 45 | 0.3220 | 0.2510 | 0.3263 | +0.0710 [+0.049, +0.098] | -0.0043 [-0.012, +0.004] |
| 2 middle | 869 | 47 | 0.4917 | 0.4800 | 0.4903 | +0.0117 [-0.008, +0.035] | +0.0015 [-0.005, +0.009] |
| 3 big swing | 869 | 46 | 0.8652 | 0.9235 | 0.8710 | -0.0584 [-0.081, -0.033] | -0.0058 [-0.012, +0.001] |

![Error by swing tercile](swing.svg)

### 4c. Dispersion and calibration (pooled validation windows; raw units)

SD ratio = prediction SD / truth SD (pooled); within-athlete = after removing each athlete's mean. Calibration: OLS truth = a + b * prediction.

| Target | 64D SD ratio pooled / within | 64D slope (intercept); within-athlete slope | 7-day SD ratio | 7-day slope | concat SD ratio | concat slope |
|---|---|---|---|---|---|---|
| readiness | 0.73 / 0.54 | 1.02 (-0.21); within 0.74 | 0.82 / 0.56 | 0.86 (0.94); within 0.40 | 0.67 / 0.47 | 1.12 (-0.95); within 0.85 |
| fatigue | 0.59 / 0.38 | 0.98 (0.06); within 0.57 | 0.72 / 0.49 | 0.73 (0.84); within 0.15 | 0.56 / 0.32 | 1.04 (-0.14); within 0.70 |
| sleep_duration | 0.34 / 0.25 | 0.80 (1.62); within 0.19 | 0.52 / 0.41 | 0.46 (4.42); within -0.01 | 0.30 / 0.21 | 0.91 (0.74); within 0.20 |
| sleep_quality | 0.55 / 0.28 | 0.83 (0.51); within 0.22 | 0.65 / 0.45 | 0.67 (1.10); within 0.02 | 0.52 / 0.25 | 0.90 (0.28); within 0.26 |
| stress | 0.79 / 0.51 | 0.95 (0.15); within 0.48 | 0.85 / 0.60 | 0.88 (0.39); within 0.34 | 0.75 / 0.46 | 1.01 (-0.03); within 0.52 |
| soreness | 0.69 / 0.49 | 0.94 (0.15); within 0.52 | 0.76 / 0.52 | 0.78 (0.62); within 0.16 | 0.63 / 0.41 | 1.04 (-0.18); within 0.64 |
| mood | 0.76 / 0.43 | 0.96 (0.14); within 0.41 | 0.85 / 0.56 | 0.86 (0.46); within 0.27 | 0.75 / 0.40 | 0.99 (0.02); within 0.48 |

### 4d-i. By observed wellness days in D-7..D-1

| Bin | Windows | Athletes | 64D+MLP | 7-day mean | concat | 64D - 7-day (95% CI) | 64D - concat (95% CI) |
|---|---|---|---|---|---|---|---|
| 1-3 | 213 | 29 | 0.6266 | 0.6532 | 0.6286 | -0.0265 [-0.071, +0.016] | -0.0020 [-0.023, +0.019] |
| 4 | 159 | 29 | 0.6206 | 0.6498 | 0.6151 | -0.0293 [-0.055, -0.003] | +0.0055 [-0.007, +0.018] |
| 5 | 257 | 32 | 0.5505 | 0.5650 | 0.5551 | -0.0145 [-0.051, +0.014] | -0.0046 [-0.016, +0.007] |
| 6 | 466 | 39 | 0.5550 | 0.5653 | 0.5573 | -0.0103 [-0.032, +0.012] | -0.0023 [-0.009, +0.005] |
| 7 | 1512 | 38 | 0.5292 | 0.5515 | 0.5348 | -0.0223 [-0.049, +0.001] | -0.0056 [-0.012, +0.001] |

### 4d-ii. By training days in D-7..D-1

| Bin | Windows | Athletes | 64D+MLP | 7-day mean | concat | 64D - 7-day (95% CI) | 64D - concat (95% CI) |
|---|---|---|---|---|---|---|---|
| 0 | 84 | 21 | 0.6140 | 0.6575 | 0.6150 | -0.0435 [-0.112, +0.017] | -0.0010 [-0.031, +0.023] |
| 1-2 | 281 | 37 | 0.5673 | 0.5901 | 0.5725 | -0.0228 [-0.054, +0.006] | -0.0052 [-0.023, +0.013] |
| 3-4 | 790 | 43 | 0.5926 | 0.6056 | 0.5953 | -0.0130 [-0.036, +0.008] | -0.0027 [-0.009, +0.005] |
| 5-6 | 1056 | 41 | 0.5576 | 0.5683 | 0.5616 | -0.0107 [-0.030, +0.008] | -0.0040 [-0.010, +0.002] |
| 7 | 396 | 21 | 0.5329 | 0.5435 | 0.5343 | -0.0107 [-0.048, +0.024] | -0.0014 [-0.011, +0.008] |

### 4d-iii. By days since the last wellness report (as of D)

| Bin | Windows | Athletes | 64D+MLP | 7-day mean | concat | 64D - 7-day (95% CI) | 64D - concat (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 | 2300 | 47 | 0.5584 | 0.5630 | 0.5605 | -0.0046 [-0.021, +0.013] | -0.0021 [-0.007, +0.003] |
| 2 | 223 | 41 | 0.6202 | 0.6364 | 0.6207 | -0.0162 [-0.053, +0.014] | -0.0006 [-0.014, +0.012] |
| 3-7 | 84 | 28 | 0.5941 | 0.6113 | 0.6013 | -0.0172 [-0.072, +0.033] | -0.0072 [-0.034, +0.015] |

### 4e. By target day of week

| Bin | Windows | Athletes | 64D+MLP | 7-day mean | concat | 64D - 7-day (95% CI) | 64D - concat (95% CI) |
|---|---|---|---|---|---|---|---|
| Mon | 363 | 46 | 0.5511 | 0.5793 | 0.5477 | -0.0282 [-0.063, -0.001] | +0.0034 [-0.006, +0.014] |
| Tue | 393 | 47 | 0.5037 | 0.5086 | 0.5006 | -0.0049 [-0.028, +0.016] | +0.0031 [-0.003, +0.010] |
| Wed | 382 | 47 | 0.5624 | 0.5606 | 0.5665 | +0.0018 [-0.023, +0.030] | -0.0041 [-0.012, +0.004] |
| Thu | 391 | 45 | 0.5712 | 0.5832 | 0.5702 | -0.0121 [-0.033, +0.007] | +0.0009 [-0.007, +0.009] |
| Fri | 387 | 47 | 0.5287 | 0.5333 | 0.5384 | -0.0046 [-0.028, +0.022] | -0.0097 [-0.020, -0.001] |
| Sat | 350 | 45 | 0.5541 | 0.5778 | 0.5575 | -0.0236 [-0.046, -0.002] | -0.0034 [-0.010, +0.004] |
| Sun | 341 | 45 | 0.6456 | 0.6478 | 0.6469 | -0.0022 [-0.035, +0.029] | -0.0013 [-0.010, +0.007] |

## 5. Input ablation (inference only; frozen encoders and frozen readouts)

Each group is replaced by its frozen 'missing' encoding (standardized value 0, mask 0, presence flag 0; metadata: never-seen state, seen flags 0 and bounded gaps 1). Delta = ablated - intact MAE; positive = the group carried information the pipeline uses.

| Ablated group | Pipeline | Delta MAE | 95% CI | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---|---|---|---|---|---|---|---|---|---|
| metadata (seen flags, bounded gaps -> never-seen state) | 64D + mlp | +0.0211 | [+0.0163, +0.0263] | +0.0215 | +0.0358 | -0.0027 | +0.0085 | +0.0345 | +0.0296 | +0.0204 |
| metadata (seen flags, bounded gaps -> never-seen state) | 64D + ridge | +0.0205 | [+0.0154, +0.0260] | +0.0283 | +0.0313 | -0.0059 | +0.0030 | +0.0363 | +0.0299 | +0.0207 |
| metadata (seen flags, bounded gaps -> never-seen state) | 16D + mlp | +0.0319 | [+0.0260, +0.0379] | +0.0781 | +0.0268 | +0.0234 | +0.0131 | +0.0470 | +0.0229 | +0.0120 |
| training (values, masks, presence; all days) | 64D + mlp | +0.0092 | [+0.0039, +0.0150] | +0.0457 | +0.0147 | -0.0005 | -0.0012 | -0.0060 | +0.0186 | -0.0071 |
| training (values, masks, presence; all days) | 64D + ridge | +0.0086 | [+0.0030, +0.0147] | +0.0453 | +0.0099 | -0.0020 | -0.0023 | -0.0054 | +0.0199 | -0.0053 |
| training (values, masks, presence; all days) | 16D + mlp | +0.0087 | [+0.0040, +0.0136] | +0.0343 | +0.0043 | +0.0027 | +0.0024 | -0.0057 | +0.0246 | -0.0018 |
| wellness D-1 only (values, masks, presence) | 64D + mlp | +0.0244 | [+0.0195, +0.0295] | +0.0368 | +0.0227 | +0.0231 | +0.0045 | +0.0236 | +0.0440 | +0.0161 |
| wellness D-1 only (values, masks, presence) | 64D + ridge | +0.0264 | [+0.0219, +0.0310] | +0.0394 | +0.0322 | +0.0257 | +0.0054 | +0.0214 | +0.0442 | +0.0165 |
| wellness D-1 only (values, masks, presence) | 16D + mlp | +0.0138 | [+0.0091, +0.0189] | +0.0284 | +0.0029 | +0.0172 | +0.0000 | +0.0137 | +0.0214 | +0.0129 |
| wellness D-7..D-2 (values, masks, presence) | 64D + mlp | +0.1055 | [+0.0894, +0.1235] | +0.1108 | +0.0990 | +0.0935 | +0.0793 | +0.1171 | +0.1057 | +0.1333 |
| wellness D-7..D-2 (values, masks, presence) | 64D + ridge | +0.1163 | [+0.0976, +0.1368] | +0.1298 | +0.1147 | +0.1119 | +0.0778 | +0.1266 | +0.1133 | +0.1403 |
| wellness D-7..D-2 (values, masks, presence) | 16D + mlp | +0.1046 | [+0.0878, +0.1221] | +0.1234 | +0.0930 | +0.0951 | +0.0972 | +0.1049 | +0.0892 | +0.1295 |

![Ablation](ablation.svg)

## 6. Temporal reach

| Pipeline | L2b (D-1 state) | GRU on D-1 | GRU on D-3..D-1 | L3 GRU on D-7..D-1 | L3 - G3 (negative = D-7..D-4 adds information; 95% CI) |
|---|---|---|---|---|---|
| d64_ridge | 0.6123 | 0.6160 | 0.5857 | 0.5741 | -0.0116 [-0.0202, -0.0034] |
| d64_mlp | 0.6151 | 0.6176 | 0.5851 | 0.5708 | -0.0143 [-0.0200, -0.0078] |
| d16_ridge | 0.6284 | 0.6291 | 0.6026 | 0.5902 | -0.0125 [-0.0174, -0.0075] |
| d16_mlp | 0.6270 | 0.6245 | 0.5976 | 0.5854 | -0.0122 [-0.0170, -0.0067] |

## Ranked hypotheses (not implemented)

1. **Missing athlete anchoring (stable-day penalty +0.071; bias share 6.7%).**
   - *Likely cause:* inputs are population-standardized, the model has no explicit athlete level, and the probe maps the latent to a population-like level. The 7-day mean anchors to the athlete's own level by construction; concat shares the same weakness.
   - *Candidate fix family:* predict residuals around an athlete baseline (7-day mean or a shrinkage athlete mean); give the readout the baseline as an input or skip connection; per-athlete offset/calibration (hierarchical shrinkage); baseline-model blending.
2. **Weak within-athlete signal for changes (big-swing tercile MAE 0.865; within-athlete calibration slopes 0.19-0.74).**
   - *Likely cause:* the inputs carry little information about tomorrow's deviation. Training data are worth +0.009 [+0.004, +0.015]; Sunday targets are the hardest day for every model; the sleep targets are the most under-dispersed.
   - *Candidate fix family:* exogenous context (day of week, match/rest schedule, load ratios), target-specific heads for the sleep variables, and distributional/quantile objectives for swing days. Expected gains are bounded by real unpredictability.
3. **The JEPA objective extracts little beyond the raw inputs (L0->L4 Ridge -0.0059, CI includes 0).**
   - *Likely cause:* a cosine-normalized alignment to an EMA latent is scale-invariant, so the predictor output collapses to about 4 effective dimensions. The level/magnitude information the readout needs is only weakly encouraged; supervised concat, trained on the targets, does better.
   - *Candidate fix family:* auxiliary supervised or magnitude-preserving latent losses, covariance/variance regularization (VICReg-style), supervised fine-tuning of the frozen backbone, or hybrid JEPA + supervised heads.
4. **Readout-selection optimism (frozen MLP 0.5615 vs inner-slice refit 0.5674).**
   - *Likely cause:* the frozen readouts chose alpha and stopping on the same validation period they are scored on.
   - *Candidate fix family:* nested/inner-slice readout selection in all future development comparisons.
5. **Not a priority: temporal reach.** The full week already reaches the prediction (D-7..D-4 worth +0.0143 [+0.0078, +0.0200]), and the D-1-only fused state is far worse than the GRU state (+0.0443). Longer windows (> 7 days) are a separate, untested question.

