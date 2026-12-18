# V2 protocol S: the full V2 spec front end

**Status:** written and committed **before** any stage-S code or fit. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§11), made before running.

## 1. Question

With the history (H = 14), predictor, training objective and readout held at the incumbent **V2-INC** (V2-T14, D0
readout, rounded; DECISIONS 13, 19, 20), does replacing the V1 daily front end with the **V2 spec front end** (feature-wise
encoders with missing tokens, metadata encoder + FiLM, gated fusion) help?

This is the one configuration in which the spec's encoder and fusion blocks are evaluated (they were dropped as separate
stages E/F by DECISIONS 17). It is evaluated as **one bundle**: a difference cannot be attributed to any single block.

## 2. Frame (DECISIONS 19, as made exact in `v2/protocols/RI.md` §2)

- **Primary:** equal-athlete standardized MAE of predictions **rounded** to the nearest valid answer (training-side
  grids: integers for the six scales, 1/12 hour for sleep_duration; ties down; clipped to the range).
- **Secondary:** equal-athlete standardized **RMSE** of **unrounded** predictions.
- **Baselines:** the 7-day median, V2-INC, V1 final, the 7-day mean; each rounded (primary) and unrounded (secondary).
- **Reporting rule:** on the secondary metric, the contrasts cited as evidence are those against V1 final and the 7-day
  mean; secondary contrasts against the 7-day median are kept and labelled "median is not RMSE-optimal".
- "Representation-level" = the CI excludes 0 in the same direction on both metrics.
- Code: `v2.stage_ri.frame` unchanged.

## 3. Arms

| Arm | Daily front end | Temporal | Predictor, head, objective | EMA target | Readout | Fits |
|---|---|---|---|---|---|---:|
| **S0** = V2-INC | V1: modality MLPs (LayerNorm, dropout) + identity vectors, cross-attention fusion, metadata projection | GRU 64, final state, H = 14 | V1 predictor (L4), aux head 64→7 on the context, V1 JEPA + 0.3 × aux MSE | EMA of the V1 online wellness encoder | D0 on L4 | reused |
| **S1** = V2 spec front end | V2 spec blocks (below) | same | **same** | EMA of the **spec** online wellness encoder | D0 on L4 | 12 |

**S1 daily front end** (the existing, unit-tested `v2/models/blocks.py` blocks, assembled as in `V2Model.daily`):

- **Feature-wise encoders:** training (3 features) and wellness (7 features). Per feature an independent 1→8→8 MLP
  (GELU) and a learned 8D **missing token** used where the feature is missing; the mask is appended; concat → Linear
  9F→32 → GELU → Linear 32→64.
- **Metadata encoder:** the 4 binary flags (training/wellness observed, training/wellness seen) plus two gap embeddings
  (log1p of the integer days-since, capped at 28, DECISIONS 7; Linear 1→4, GELU; multiplied by the seen flag) → Linear
  12→16 → GELU = context c (16D).
- **FiLM** per modality: 16 → 64 scale + 64 shift; **identity at init** (zero weights, scale bias 1, shift bias 0).
- **Gated fusion:** hard modality masks after FiLM; gate g = 1 + tanh(MLP(146→16→2)), last layer zero-initialised so
  **g = 1 at init**; interaction MLP 146→64→64 = daily state.
- **Temporal:** GRU 64→64, final state (no aggregation module); the not-yet-seen prefix is skipped (`temporal.run_gru`).
- **Unchanged from S0:** the V1 predictor (Linear, GELU, LayerNorm, Dropout 0.1, Linear) giving L4; the aux head 64→7 on
  the context; the loss V1 JEPA (alignment + two variance terms 1:1:1, DECISIONS 6) + 0.3 × athlete-weighted aux MSE.
  The JEPA target is the EMA (0.99, after every step) of S1's **own online wellness encoder** (the feature-wise encoder,
  unconditioned: no FiLM, no metadata), applied to day-u wellness with complete masks; the online-future variance term
  uses the same online encoder. This mirrors V1, whose target is the EMA of its own online wellness encoder.
- **Not used:** the spec's projected residual predictor, multi-scale aggregation and residual decoders (the readout is
  D0, as for the incumbent).
- **Module creation order (fixes the initial weights per seed):** training encoder, wellness encoder, metadata encoder,
  FiLM training, FiLM wellness, gated fusion, GRU, predictor, aux head; then the EMA target is a copy of the online
  wellness encoder. `torch.manual_seed(seed)` immediately before construction, as for S0.
- **Inputs:** the V2 `WindowSet` (H = 14): training and wellness values and masks, the 4 flags, `gap_log`, the
  not-yet-seen flag. Missing values carry the placeholder 0 and are replaced by the missing token. No personal-baseline
  inputs (stage B null).
- **Training, epochs, readout** exactly as S0 (V1 procedure, DECISIONS 5): AdamW 1e-3/1e-4, batch 128, gradient clip 1,
  seeds 0/1/2; Ridge probe on L4 every 5 epochs (fit on the inner fit, alpha and score on the inner slice), patience 6
  evaluations, maximum 100; then a fresh encoder (same seed) on the whole training side for that many epochs. D0
  readout: 32-unit MLP on L4, stopping epoch on the inner slice (patience 15, maximum 100), per-target 7-day blend chosen
  on the inner slice, refit on the whole training side, readout seed 0. Predictions rounded (primary) or unrounded
  (secondary).
- **Recorded differences** besides the blocks themselves: the spec blocks have no dropout and no LayerNorm (S0's front
  end has both); the spec gap input is log1p(days) (DECISIONS 7), S0's is log1p(days)/log1p(28).
- Every setting is **fixed here**; nothing is tuned.

## 4. Checks (before any scored fit)

1. **Default path unchanged:** S0 retrained through the stage-S runner reproduces the cached T-14 fit bit-for-bit
   (2020-Q4, seed 0: predictions, selection fields, inner score, encoder history).
2. **S0 reuse:** its rounded primary, unrounded secondary (per quarter and seed) and rounded inner scores equal
   `v2/results/ri/results.json` exactly.
3. **Identity / zero at init, on real data** (2020-Q4 training-side windows, seed 0 S1 before training):
   both FiLM layers return their input exactly; both fusion gates equal 1 exactly; the EMA target equals the online
   wellness encoder exactly.
4. **Unit tests (§9)**, including frozen-at-identity equivalence.

**If any check fails: STOP**, report, change nothing. Also STOP on a non-finite loss, any guard denial, or evaluation
keys that differ from stage T.

## 5. Selection of S* (inner slice only)

- **Inner primary score per arm:** the rounded MAE of the arm's inner-slice predictions (selection encoder + selection
  readout with its blend), quarter answer grid and training-side SDs; mean of the 3 seeds per quarter, then mean over the
  4 quarters.
- **Rule:** S* = S0, unless S1's inner primary score is lower by **≥ 0.002** (the incumbent gate is the same comparison,
  since S0 = V2-INC; checked).
- **If S* = S0:** stage S is **null**; V2-INC remains the incumbent.
- Recorded: the readout's stopping epoch and blend weights are chosen on the unrounded inner MAE (D0 procedure); only the
  arm is chosen on the rounded inner score.

## 6. Confirmatory contrast

- **Exactly one, only when S* = S1:** **S1 − V2-INC** on the 4 quarters, primary metric.
- **Robust rule (DECISIONS 9):** combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters. Paired whole-athlete
  bootstrap, 2,000 draws, seed 1729; one multiplicity matrix over the union of athletes; mean of the quarter means.
- The secondary-metric version is reported beside it, with the representation-level label.
- **If robust:** S1 (D0 readout, rounded) becomes the incumbent. **Otherwise:** V2-INC stays.

## 7. Reporting (descriptive unless stated)

- **Scores:** both metrics (and the unrounded MAE), per quarter and mean over quarters, seed means and per seed, for S0,
  S1, the 7-day median, V1 final and the 7-day mean.
- **Contrasts** (both metrics; per-quarter Δ and CI, mean Δ, combined CI, quarters < 0, representation-level):
  **S1 − V2-INC** (reported regardless of selection; confirmatory on primary only if S* = S1); S1 − 7-day median
  (secondary labelled); S1 − V1 final; S1 − 7-day mean.
- Per-target primary and secondary scores; swing vs stable (the three stage-T rules, rounded predictions); athlete-bias
  share of MSE and within-athlete prediction SD ratio (unrounded).
- **Block usage** (S1 final encoders, evaluation windows, seed means): FiLM scale deviation mean |γ − 1| and mean |β| per
  modality; mean and SD of the two fusion gates; share of missing-token positions per modality.
- Learning curves (training loss, inner probe every 5 epochs), selected epochs, readout stops, blend weights; parameter
  counts of S0 and S1.
- **Configurations:** stage S adds **1** (S1); the **running total is 14/15**. Nothing is chosen on evaluation-block data.

## 8. Fits and compute

1 check fit (S0, 2020-Q4, seed 0) + 12 S1 fits (4 quarters × 3 seeds) on 4 workers. Fit caches go to `v2/_work/s/`
(git-ignored); per-window and inner-slice predictions are never committed.

## 9. Code (after this protocol is pinned)

- `v2/models/spec_front.py`: `SpecArm` (S1) with the S0 interface (`model.predictor`, `model.target_encoder`,
  `model.encode_target`, `model.online_wellness_encoder`, `model.update_ema`, `head`, `parameters_to_train`), and
  `spec_inputs` (WindowSet → `[N,H,27]`: train values 3, train masks 3, wellness values 7, wellness masks 7, flags 4,
  gap_log 2, not-yet-seen 1).
- `v2/models/recipe.py`: a `front` argument (`"v1"` default = unchanged; `"spec"` = S1) to `train_encoder` and
  `fit_v1_final`. With the default, outputs are unchanged.
- Unit tests:
  - FiLM identity and gate = 1 at init (exact); EMA target = online wellness encoder at init; target gets no gradient;
  - **frozen-at-identity equivalence:** S1 with FiLM and the gate frozen at init trains bit-identically to S1 without
    FiLM and without the gate (shared weights copied), for several optimizer steps;
  - values at masked positions, inputs on not-yet-seen days and gap values of unseen modalities do not change the output;
  - a missing feature uses its token (output changes when the token changes);
  - parameter counts recomputed by hand;
  - `spec_inputs` layout; `front="v1"` bit-identical to the existing path on a reduced fold;
  - a reduced-fold `fit_v1_final(front="spec")` runs end to end and the inner hook's unrounded score equals the inner
    score.
- `v2/stage_s/run_s.py` and tests: §4 checks, fits, §5 selection, §6–§7 analysis and report, using `v2.stage_ri.frame`
  and `v2.stage_t.stats`; no athlete IDs in outputs.
- Before the run: all `v2/tests` pass; `scripts/cloud_check.py` PASS; a mechanics-only smoke run (3 epochs, 2020-Q4,
  seed 0, S1, scratch folder, not scored) with 0 guard denials.

## 10. Limitations fixed in advance

- One bundle: encoders, missing tokens, metadata + FiLM and gated fusion change together; no per-block attribution.
- One setting per block (the spec's widths); no sweep. No dropout in the spec blocks.
- The spec's predictor, aggregation and decoders are not part of S1 (held at the incumbent's choices).
- The four evaluation quarters have been used in R0, T, A, B, D, DC, RI and L; the cumulative count (14/15) is reported.

## 11. Amendments

None yet.
