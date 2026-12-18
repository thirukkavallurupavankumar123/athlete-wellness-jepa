# V2 protocol RI: re-select the incumbent under the new evaluation frame

**Status:** written and committed **before** any stage-RI code or scoring. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§10), made before running.

## 1. Question

Under the evaluation frame of DECISIONS 19, which readout of the V2-T14 encoders should be the incumbent, and does it
beat the 7-day median? The frame scores **rounded** predictions as primary and **unrounded RMSE** as secondary.

## 2. Evaluation frame (DECISIONS 19), made exact

- **Answer grid per target**, from each quarter's training-side targets only:
  - the six integer scales (readiness, fatigue, sleep_quality, stress, soreness, mood): integers from the
    training-side minimum to the training-side maximum (step 1);
  - sleep_duration: the **1/12-hour grid** (DC-F1) from the training-side minimum to the training-side maximum.
- **Rounding:** each prediction goes to the nearest grid value of its target. **Ties go to the lower value.** Values
  outside the range go to the nearest end.
- **Primary metric:** equal-athlete standardized MAE (`confirmation.metric.score`) of the **rounded** predictions, with
  the quarter's training-side target SDs.
- **Secondary metric:** equal-athlete standardized **RMSE** of the **unrounded** predictions. Per athlete and target,
  sqrt(mean squared error) / SD; mean over the 7 targets (the athlete composite); mean over athletes, each weighted
  equally. Its bootstrap uses these athlete composites exactly as the primary uses the MAE composites.
- **Applied identically** to every arm and baseline, including the 7-day median and the 7-day mean.
- **Seeds:** each fit is scored separately on each metric, then the metrics are averaged. Predictions are never
  averaged.
- **"Representation-level" (DECISIONS 19 (4)):** a contrast earns this label only if its combined CI excludes 0 in
  the same direction on **both** the primary and the secondary metric.

## 3. Folds and data (unchanged)

- The four rolling quarters 2020-Q4..2021-Q3. Training side = targets ≤ S−8; 7-day purge; inner slice S−49..S−8;
  inner fit ≤ S−57.
- **Targets:** V1's eligible set; evaluation keys are identical to all earlier stages.

## 4. Candidates (simplicity order)

| Order | Candidate | Source |
|---|---|---|
| 1 | **RI-D0:** V2-T14 with the D0 readout (32-unit MLP on L4 + post-hoc 7-day blend), rounded | stage-T T-14 fits |
| 2 | **RI-D2:** V2-T14-MAE, the D2 readout (gated, MAE, E1–E4), rounded | stage-D D2 fits |

- **No refitting.** Both readouts are re-run on the stored stage-D latents (`v2/_work/d/latents`) only to recover their
  **inner-slice predictions**, which the stage-D caches did not store. The readout functions gain an option to return
  them; their outputs are otherwise unchanged.
- **Check (before any rounded score):** for all 12 fits of each candidate, the re-run evaluation predictions must be
  **bit-identical** to the cached ones (stage-T T-14 for D0, stage-D D2 for D2), and the unrounded inner scores must
  equal the cached inner scores exactly. **If not: STOP.**
- **Inner-slice predictions, defined:** for D0, the selection MLP (fitted on the inner fit, best epoch restored) on the
  inner slice, after its inner-slice blend weights; for D2, the selection gated readout on the inner slice. These are
  exactly the predictions whose scores were the stage-T and stage-D inner scores.

## 5. Selection of RI* (inner slice only)

- **Inner primary score per candidate:** the rounded MAE of its inner-slice predictions, using the quarter's answer grid
  and training-side SDs. Per quarter, the mean of the 3 seeds; then the mean over the 4 quarters.
- **Rule:** RI* = RI-D0, unless RI-D2's inner primary score is lower by **≥ 0.002**, in which case RI* = RI-D2.
- **No evaluation number is used.**
- Recorded in advance: the blend weights and stopping epochs of both readouts were chosen on the inner slice under the
  **unrounded** MAE. They are not re-chosen here; only the candidate is chosen.

## 6. Confirmatory contrast

- **Exactly one:** **RI* − 7-day median (rounded)** on the 4 quarters, primary metric.
- **Robust rule (DECISIONS 9):** the combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters.
  - Paired whole-athlete bootstrap, 2,000 draws, seed 1729; combined CI from one multiplicity matrix over the union of
    athletes, the mean of the quarter means (as every earlier stage).
- **Outcome:**
  - **RI* becomes the incumbent** in the new frame either way: it is the chosen readout.
  - **If robust:** the report states that the incumbent beats the 7-day median on the primary metric. The label
    "representation-level" is added only if RI* − 7-day median is also below 0 with a CI excluding 0 on the secondary
    metric.
  - **If not robust:** the report states that the incumbent does **not** beat the 7-day median in this frame. That is
    a result for the later stages to address, not a reason to change the incumbent.

## 7. Reporting (descriptive unless stated)

For **both metrics**, per quarter and the mean over quarters, seed means and per seed:

- RI-D0, RI-D2 (rounded for primary; unrounded for secondary);
- the 7-day median (C3) and the 7-day mean, rounded and unrounded;
- V1 final, rounded and unrounded;
- also, on the primary metric, the unrounded MAE of every arm, to show the rounding effect.

Contrasts, each on both metrics (per-quarter Δ with CI, mean Δ, combined CI, quarters with Δ < 0):

- **RI* − 7-day median** (confirmatory on the primary metric; descriptive on the secondary);
- the other candidate − 7-day median;
- RI-D2 − RI-D0;
- RI* − V1 final (rounded on primary);
- RI* − 7-day mean (rounded on primary);
- each contrast gets the "representation-level" yes/no of §2.

Also: per-target primary and secondary scores; the athlete-bias share of MSE (unrounded predictions); the rounding grids
per quarter; the §5 table.

**Configurations:** RI adds **1** (RI-D2 rounded, the new candidate under this frame); the **running total is 11/15**.
Nothing is chosen on evaluation-block data.

## 8. Code (after this protocol is pinned)

- `v2/models/readout.py`: `mlp_blend_readout(..., return_inner=False)` and `gated_readout(..., return_inner=False)`.
  With True, they also return the inner-slice predictions; every other output is unchanged (tested bit-for-bit).
- `v2/stage_ri/frame.py`: answer grids, rounding (ties down, clipping), equal-athlete standardized RMSE with athlete
  composites. Unit tests: hand-computed rounding, ties and clipping; RMSE against a direct computation; grids on the
  real quarters (integers, and the 1/12 grid for sleep_duration).
- `v2/stage_ri/run_ri.py`: re-runs of the 24 readouts with the §4 checks, §5 selection, §6–§7 analysis and report.
  Unit tests on stand-in fits; no athlete IDs in the outputs.
- Before the run: all `v2/tests` pass; `scripts/cloud_check.py` PASS. No smoke run is needed: no model is trained
  that has not already been trained identically, and the §4 check is bit-exact.

## 9. Outputs and privacy

- Re-run readout caches go to `v2/_work/ri/` (git-ignored). `v2/results/ri/` holds aggregates only (`REPORT.md`,
  `results.json`, `run_log.txt`, `precheck.json`), with no athlete IDs.

## 10. Amendments

None yet.
