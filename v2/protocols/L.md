# V2 protocol L: training objective (JEPA weight) under the decision-19 frame

**Status:** written and committed **before** any stage-L code or fit. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§11), made before running.
The two design choices the user's brief left open (L2's readout layer, L1's variance weight) were settled by the user
before this protocol was written; they are fixed in §3.

## 1. Question

With everything else held at the incumbent **V2-INC** (V2-T14, D0 readout, rounded; DECISIONS 19, RI), does shifting
the training objective from JEPA-first to forecast-first help, and how much does the JEPA objective add at all?

- **L1 (hybrid):** forecast-head MSE as the main loss, the JEPA terms down-weighted to 0.1.
- **L2 (supervised-only):** forecast-head MSE alone; no JEPA terms, no EMA target.
- **"JEPA value"** (pre-registered, descriptive): L2 − L0 on both metrics.

## 2. Frame (DECISIONS 19, as made exact in `v2/protocols/RI.md` §2)

- **Primary:** equal-athlete standardized MAE of predictions **rounded** to the nearest valid answer (training-side
  grids: integers for the six scales, 1/12 hour for sleep_duration; ties down; clipped to the range).
- **Secondary:** equal-athlete standardized **RMSE** of **unrounded** predictions.
- **Baselines:** the 7-day median, V2-INC, V1 final, the 7-day mean; each rounded (primary) and unrounded (secondary).
- **Reporting rule (user note on RI):** on the secondary metric, the contrasts cited as evidence are those **against
  V1 final and the 7-day mean**. Secondary contrasts against the 7-day median are kept but labelled
  "median is not RMSE-optimal".
- "Representation-level" = the CI excludes 0 in the same direction on both metrics.
- Code: `v2.stage_ri.frame` (grids, rounding, RMSE) unchanged.

## 3. Arms

Every arm: H = 14; the V1 front end exactly as V2-T14 (V1 modality encoders, cross-attention fusion, GRU final state →
context; V1 predictor; linear forecast head 64→7 on the context, the "aux head"); AdamW 1e-3/1e-4, batch 128, gradient
clip 1; seeds 0, 1, 2; the same module creation order, so every arm starts from **identical initial weights** per seed.

| Arm | Training loss (per batch; w = athlete weights) | EMA target | Probe + readout layer | Fits |
|---|---|---|---|---:|
| **L0** = V2-INC | V1 JEPA (alignment + 2 variance terms, 1:1:1) + **0.3** × forecast-head MSE | yes (0.99) | L4 (predictor output) | reused |
| **L1** hybrid | **1.0** × forecast-head MSE + **0.1** × (alignment + prediction variance + online-future variance), V1 formulation of each term | yes (0.99) | L4 | 12 |
| **L2** supervised-only | **1.0** × forecast-head MSE only | **no** (never used, never updated) | **L3** (context) | 12 |

- **Forecast-head MSE:** `losses.aux_mse`, athlete-weighted MSE of the linear head on standardized targets (as V2-T14's
  aux term). In L1 and L2 it is the main loss; the encoder and head are trained jointly.
- **L1's JEPA terms:** exactly `losses.jepa_v1`'s alignment (cosine, athlete-weighted, stop-gradient target from the
  EMA encoder of next-day wellness) and its two variance penalties (on L2-normalized predictor output and on the online
  wellness encoder of the future; threshold 0.5/√64, ε 1e-4). **All three scaled by 0.1** (user decision). EMA update
  after every step, as L0.
- **L2:** the predictor and the EMA target branch exist (same initialisation and forward pass as L0, so the dropout
  stream of the shared modules is unchanged) but receive no loss. The online future encoding is not computed.
  **L2's epoch probe and D0 readout read the context (L3, 64D)**, the layer its forecast head is trained on (user
  decision): an untrained predictor would make L4 a random projection. Recorded: the readout's input layer therefore
  differs between L2 (L3) and L0/L1 (L4).
- **Epochs (V1 procedure, DECISIONS 5):** Ridge probe on the arm's probe layer every 5 epochs (fit on the inner fit,
  alpha and score on the inner slice), patience 6 evaluations, maximum 100; then a fresh encoder (same seed) trained
  on the whole training side for that many epochs.
- **Readout (D0 procedure):** 32-unit MLP on the arm's readout layer, stopping epoch on the inner slice (patience 15,
  maximum 100), per-target 7-day blend chosen on the inner slice; refit on the whole training side; readout seed 0.
  Predictions are then **rounded** (primary) or left unrounded (secondary).
- All loss weights and modules are **fixed here**; nothing is tuned.

## 4. Reuse and checks (before any new fit)

1. **L0 = V2-INC:** the stage-T T-14 fits and the stage-RI re-run inner-slice predictions (`v2/_work/ri`). Its rounded
   primary scores, unrounded secondary scores (per quarter and seed) and rounded inner scores must equal
   `v2/results/ri/results.json` exactly.
2. **Recipe unchanged for L0:** the default objective must reproduce the cached T-14 fit bit-for-bit (2020-Q4, seed 0:
   predictions, selection fields, inner score, encoder history), through the stage-L runner.
3. Unit tests (§9) check the L1 and L2 objectives against hand computations.

**If any check fails: STOP**, report, change nothing. Also STOP on a non-finite loss, any guard denial, or evaluation
keys that differ from stage T.

## 5. Selection of L* (inner slice only)

- **Inner primary score per arm:** the rounded MAE of the arm's inner-slice predictions (selection encoder + selection
  readout with its blend), using the quarter's answer grid and training-side SDs; the mean of the 3 seeds per quarter,
  then the mean over the 4 quarters.
- **Simplicity rule:** start with L* = L0; in order L1, then L2, an arm replaces the current L* only if its inner
  primary score is lower by ≥ **0.002**. L2 is compared with L1 if L1 was accepted, otherwise with L0.
- **Gate:** a non-L0 winner must also beat V2-INC's inner primary score by ≥ 0.002 (implied, since L0 = V2-INC;
  checked).
- **If L\* = L0:** stage L is **null**; V2-INC remains the incumbent.
- Recorded: the readout's stopping epoch and blend weights are chosen on the **unrounded** inner MAE (D0 procedure);
  only the arm is chosen on the rounded inner score.

## 6. Confirmatory contrast

- **Exactly one, only when L* ≠ L0:** **L* − V2-INC** on the 4 quarters, **primary metric**.
- **Robust rule (DECISIONS 9):** combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters. Paired whole-athlete
  bootstrap, 2,000 draws, seed 1729; one multiplicity matrix over the union of athletes; mean of the quarter means.
- The secondary-metric version is reported beside it (descriptive), with the representation-level label.
- **If robust:** L* (with the D0 readout, rounded) becomes the incumbent. **Otherwise:** V2-INC stays.

## 7. Reporting (descriptive unless stated)

- **Scores:** both metrics (and the unrounded MAE), per quarter and the mean over quarters, seed means and per seed,
  for L0, L1, L2, the 7-day median, V1 final and the 7-day mean.
- **Pre-registered "JEPA value" contrast: L2 − L0**, both metrics, 4 quarters, combined CI, quarters with Δ < 0;
  reported **regardless of selection**. Positive Δ = the JEPA objective helps.
- **Other contrasts** (both metrics; per-quarter Δ and CI, mean Δ, combined CI, quarters < 0, representation-level):
  L* − V2-INC (confirmatory on primary if L* ≠ L0); L1 − L0; L2 − L1; each of L1, L2 − 7-day median (secondary
  labelled "median is not RMSE-optimal"); each of L1, L2 − V1 final; each of L1, L2 − 7-day mean.
- **Per-target** primary and secondary scores.
- **Swing vs stable**, the three rules of stage T (A4), on the rounded predictions (primary): bin MAE and share of
  error.
- **Athlete-bias share of MSE** and the **within-athlete prediction SD ratio** per target (unrounded predictions).
- **Learning curves:** training loss per epoch, inner probe every 5 epochs, selected epochs, readout stops, blend
  weights; the loss components at the last epoch for L1.
- **Configurations:** stage L adds **2** (L1, L2); the **running total is 13/15**. Nothing is chosen on
  evaluation-block data.

## 8. Fits and compute

24 new fits (L1, L2 × 4 quarters × 3 seeds), about 5 minutes each on 4 workers (about 30–40 minutes). Fit caches go to
`v2/_work/l/` (git-ignored); per-window predictions and inner-slice predictions are never committed.

## 9. Code (after this protocol is pinned)

- `v2/models/recipe.py`: an `objective` argument (`"v1"` default = unchanged; `"hybrid"` = L1; `"supervised"` = L2)
  and a `layer` argument (`"L4"` default; `"L3"` for L2) for the probe and readout; an optional hook receiving the
  inner-slice readout predictions. With the defaults, outputs are unchanged.
- `v2/models/losses.py`: the L1 and L2 objectives as functions.
- Unit tests:
  - L1 loss = 1.0 × head MSE + 0.1 × (alignment + both variance terms), by hand;
  - L2 loss = head MSE only; the EMA target is not updated and receives no gradient; the predictor receives no
    gradient;
  - all arms start from identical weights per seed;
  - the L3 layer feeds the probe and readout for L2 (shapes);
  - the default objective is bit-identical to the cached V2-T14 path on a reduced fold;
  - the inner hook returns predictions whose unrounded score equals the inner score.
- `v2/stage_l/run_l.py` and tests: §4 checks, fits, §5 selection, §6–§7 analysis and report, using
  `v2.stage_ri.frame` and `v2.stage_t.stats`; no athlete IDs in outputs.
- Before the run: all `v2/tests` pass; `scripts/cloud_check.py` PASS; a mechanics-only smoke run (3 epochs, 2020-Q4,
  seed 0, L1 and L2, scratch folder, not scored) with 0 guard denials.

## 10. Limitations fixed in advance

- L2's readout reads L3, L0/L1's read L4; the "JEPA value" contrast therefore also contains the layer difference.
- One weight setting per arm (0.1 for L1's JEPA terms); no weight sweep.
- The four evaluation quarters have been used in R0, T, A, B, D, DC and RI; the cumulative count (13/15) is reported.

## 11. Amendments

None yet.
