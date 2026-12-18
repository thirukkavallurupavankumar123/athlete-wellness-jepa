# V2 protocol D: readout / decoder on frozen V2-T14 encoders

**Status:** written and committed **before** any stage-D code or fit. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§11), made before running,
each with its reason.

## 1. Question

Does a learned gated residual decoder improve on the incumbent's readout? The incumbent **V2-T14** (DECISIONS 13, 15,
16) reads its forecast from L4 with a 32-unit MLP and then blends each target toward the 7-day mean with a weight
picked from a grid on the inner slice. Stage D replaces that two-step readout with one trained module:

ŷ_k = b_k + α_k · (direct_k − b_k), with b = the V1 7-day mean (with fallbacks) and α_k learned per target.

The encoders are **frozen**. This is a **readout-only comparison on identical latents**: every arm reads exactly the same
L4 vectors, so any difference comes from the readout alone.

The post-hoc blend is the special case α_k = 1 − w_k with direct fitted separately. Stage D asks whether learning α_k
jointly with direct, and training with MAE instead of MSE, does better.

## 2. Data and folds (unchanged from stages T, A and B)

- **Folds:** the four rolling quarters 2020-Q4, 2021-Q1, 2021-Q2 and 2021-Q3:
  - training side = targets ≤ S−8;
  - 7-day purge;
  - inner slice S−49..S−8;
  - inner fit ≤ S−57.
- **Targets:** V1's eligible set (DECISIONS 2). The keys are identical to R0, T, A and B.
- **History:** H = 14, as V2-T14.
- **b:** `WindowSet.baseline_raw`, the V1 7-day mean with fallbacks. This is the same b the incumbent's blend uses,
  already checked against the frozen V1 builder in `v2/tests`.
- **SD:** the quarter's training-side target SDs (`fd.scaler.wellness_scale`), used both for the metric and for the
  training-SD units of D2's loss.

## 3. Frozen latents (shared by every arm)

The stage-T fit caches hold predictions only, not encoder weights. So the 12 V2-T14 encoder pairs (4 quarters × seeds 0,
1, 2) are **regenerated** with the stage-T recipe, unchanged:
`v2.models.recipe.fit_v1_final(fd, history=14, seed, aggregation="final", in_sample=True)`.

- Training is deterministic, and stage B already showed a bit-identical retrain of this fit (B0, 2020-Q4, seed 0).
- A capture hook (§9) stores the readout inputs that `fit_v1_final` already builds, without changing any output:
  - **selection latents:** L4 of the selection encoder (trained on the inner fit, epoch chosen on the inner slice) on
    the inner-fit and inner-slice windows;
  - **final latents:** L4 of the final encoder (refit on the whole training side) on the training-side and evaluation
    windows;
  - the matching targets, athlete IDs, b and window IDs.
- The latents go to `v2/_work/d/latents/`, git-ignored and never committed.
- These are **not new configurations**: they are the stage-T T-14 encoders, re-created.

## 4. Arms (in order of complexity)

All three arms read the same frozen latents (§3). The readout seed is **0** for every arm, as in the incumbent.

Shared readout settings, identical to the incumbent's MLP (`v2.models.readout`):

- **Inputs:** L4 (64D), standardised with the athlete-weighted mean and SD of the fitting windows.
- **Target space:** y_s = (y − m) / SD, where m is the athlete-weighted mean of the fitting targets. b is mapped the
  same way: b_s = (b − m) / SD.
- **Training:** AdamW (lr 1e-3, weight decay 1e-4, applied to every parameter including α), batch 128, gradient clip 1,
  athlete weights (inverse frequency, mean 1).
- **Stopping:**
  - evaluated every epoch on the inner slice with the equal-athlete standardised MAE;
  - patience 15, maximum 100 epochs;
  - the best state is restored for the selection readout.
- **Refit:** a new readout is trained on **all training-side windows** (final latents) for the chosen epoch count, with
  no restore (the V1 procedure). That readout produces the evaluation predictions.

| Arm | Readout | Loss | Post-hoc blend | New params | Fits |
|---|---|---|---|---:|---:|
| **D0** | incumbent: MLP 64→32→7 on L4 (`mlp_blend_readout`) | athlete-weighted MSE | **yes**: per target, w_k ∈ {0, 0.1, …, 1} chosen on the inner slice | 0 | reused (§5 check) |
| **D1** | gated residual decoder ŷ_s,k = b_s,k + α_k (direct_k − b_s,k); direct = MLP 64→32→7 (GELU) | athlete-weighted **MSE** | no | 7 (α) | 12 readouts |
| **D2** | D1 | athlete-weighted **MAE** in training-SD units: mean_i w_i · mean_k abs(ŷ_s,ik − y_s,ik) | no | 7 (α) | 12 readouts |

Details of D1 and D2:

- **Module:** `v2.models.blocks.GatedResidualDecoder` (the V2 default decoder, DECISIONS standing items). It is applied
  to the standardised L4 latents and works in standardised target space, as the incumbent's MLP does.
- **Initialisation:**
  - α = 0 (7 values, unconstrained), so ŷ = b exactly at the start.
  - direct is created under the same seed and in the same order as the incumbent's MLP, so its starting weights equal
    D0's MLP starting weights. The batch order is also identical.
- **Known property:** at α = 0 the gradient reaching direct is zero. direct only starts learning once α has moved away
  from 0. This is how the decoder is defined. It is not changed, and the epoch at which each α first exceeds 0.05 in
  absolute value is reported.
- **α is unconstrained.** Values outside [0, 1] are allowed and reported.
- **D2's loss:** the per-window mean of the absolute errors in training-SD units, weighted by the athlete weights. That
  is the metric's own unit and athlete balance, up to the batch.
- **No grid blend** is applied on top of D1 or D2. α plays its role.

**Comparators.** None is retrained.

| Comparator | Source |
|---|---|
| **V2-T14** (= D0; incumbent, confirmatory comparator) | stage-T T-14 fits, `v2/_work/t` |
| V1 final | R0 fits, `v2/_work/r0` |
| 7-day mean | |

## 5. Reuse and equivalence checks (before any D1 or D2 readout)

1. **Encoders regenerated:** for **all 12** regenerated T-14 fits, the evaluation predictions must be **bit-identical**
   to the cached stage-T predictions. The same applies to the window IDs, the selection fields (encoder best epoch,
   readout stop epoch, blend weights), the inner score, the in-sample scores and the encoder history.
2. **D0 on stored latents:** `mlp_blend_readout` re-run on the stored latents must reproduce those predictions
   bit-for-bit for all 12 fits.
3. **Reused scores:**
   - the D0 / V2-T14 per-quarter evaluation scores, V1 final and the 7-day mean must equal `v2/results/t/results.json`
     exactly;
   - the V2-T14 inner score must equal **0.522683**.

**If any check fails: STOP**, report, and change nothing.

**Other stop conditions:**

- a non-finite loss, or any guard denial;
- evaluation keys that differ from stage T.

## 6. Selection of D* (inner slice only)

- **Inner score per arm:** the inner-slice score of the selection readout (fitted on the inner fit, best epoch
  restored; for D0, also after its blend). For each quarter, the mean of the 3 encoder seeds; then the mean over the 4
  quarters.
- **Simplicity rule:**
  1. Start with D* = D0.
  2. In order D1, then D2: an arm replaces the current D* only if its inner score is lower than the current D*'s by
     ≥ **0.002**.
  3. D2 is compared with D1 if D1 was accepted, and with D0 otherwise.
- **Gate against the incumbent:** a non-D0 winner must also beat V2-T14's inner score by ≥ 0.002. D0 = V2-T14, so this
  is implied by step 2. It is stated anyway, and checked.
- **If D\* = D0:** stage D is **null**. No confirmatory test is run, and V2-T14 remains the incumbent.
- **No evaluation number is used.**
- **Asymmetry, recorded in advance:** D0 uses the inner slice twice (stopping epoch and blend weights), while D1 and D2
  use it once (stopping). D0's inner score is therefore slightly more optimistic. This biases the rule toward keeping
  the incumbent.

## 7. Confirmatory contrast and promotion

- **Exactly one confirmatory contrast:** **D* − V2-T14** on the 4 quarters, and only when D* ≠ D0.
- **Robust rule (DECISIONS 9):** the combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters.
  - Statistics: paired whole-athlete bootstrap, 2,000 draws, seed 1729.
  - Combined CI: one multiplicity matrix over the sorted union of athletes; per quarter, the multiplicity-weighted
    equal-athlete mean of the athlete deltas; the draw statistic is the unweighted mean over quarters (as stages T, A
    and B).
  - Per-quarter paired CIs are also reported.
- **Promotion:**
  - **If robust:** V2-T14 with readout D* becomes the incumbent.
  - **Otherwise:** V2-T14 stays.
  - No additional margin.

## 8. Scoring and reporting (descriptive unless stated)

- **Metric:** equal-athlete standardised MAE (`confirmation.metric.score`) with each quarter's training-side target SDs.
- **Population:** primary, i.e. all athletes with ≥ 1 evaluation window.
- **Seed handling:** every fit is scored separately, then the seed scores are averaged. Predictions are never averaged.
- **Scores:** per quarter and the mean over quarters, for D0, D1, D2, V1 final and the 7-day mean; seed means and per
  seed.
- **Contrasts.** Each has per-quarter Δ̂ with CI, the mean Δ, the combined CI and the count of quarters with Δ̂ < 0.
  Only the §7 contrast can carry a robust / not-robust label.
  - D* − V2-T14 (**confirmatory**, only if D* ≠ D0);
  - D1 − V2-T14 and D2 − V2-T14 (descriptive, apart from the confirmatory one);
  - D2 − D1;
  - each of D1 and D2 − V1 final;
  - each of D1 and D2 − 7-day mean.
- **α vs the post-hoc blend:**
  - per target, the learned α_k of D1 and D2 (final readouts; mean over seeds, per quarter and the mean, plus the range);
  - set beside **1 − w_k** of D0's blend, the equivalent α;
  - also the selection readouts' α, and the epoch at which |α_k| first exceeds 0.05.
- **Per-target MAE / SD:** every arm and comparator, with **stress** and **mood** discussed explicitly. D0 puts all the
  stress weight on the 7-day mean (w = 1.0), and on mood the 7-day mean beats both V2-T14 and V1 final.
- **Swing vs stable**, all three rules (stage T amendment A4):
  - rule 1: |y − 7-day mean| ≥ 1 training SD;
  - rule 2: per-target terciles with training-side thresholds;
  - rule 3: V1's window-level diagnostic rule.
  - For each: bin MAE, share of total error, cell and athlete counts.
- **Prediction spread vs actual spread, per target** (`diagnostics/run_diagnostics.py` §4c, as stage B):
  - the **within-athlete** SD ratio, after removing each athlete's mean from both;
  - the overall SD ratio;
  - the within-athlete calibration slope.
- **Athlete-bias share of error** and the MAE after an oracle per-athlete debias (§4a, as stage B).
- **Readout learning curves:** inner-slice score per epoch (seed means), stop epoch per fit.
- **Selection record:** per fit, readout stop epoch, α or blend weights, and inner score; plus the §6 table and D*.
- **Configurations:** stage D adds **2 new configurations** (D1, D2), so the **running total is 10/15** (T-7, T-14,
  T-28, A1, A2, A3, B1, B2, D1, D2). D0 = T-14 is not counted again. Nothing is chosen on evaluation-block data.

## 9. Code to be written (after this protocol is pinned and reviewed, before any fit)

- **`v2/models/recipe.py`:** an optional `capture` argument on `fit_v1_final`. It receives the `sel` and `fin` readout
  inputs (latents, targets, IDs, b) that the function already builds. Outputs and metadata are unchanged when it is
  given.
- **`v2/models/readout.py`:** `gated_readout(sel, fin, sd, seed=0, loss="mse" | "mae", max_epochs=100)`. It returns
  the inner score, a dict (stop epoch, α of the selection and final readouts, the per-epoch inner curve, the α
  trajectory) and the evaluation predictions. It follows the shared settings of §4.
- **Unit tests:**
  - at initialisation, predictions equal b exactly;
  - direct's starting weights equal D0's MLP starting weights under the same seed;
  - with α frozen at 1, D1 matches D0's MLP without blend (numerically, to float tolerance);
  - the MSE and MAE losses match hand calculations, including the athlete weights;
  - no evaluation target is read by either readout;
  - rows are independent at prediction time;
  - the capture hook leaves predictions and metadata of `fit_v1_final` bit-identical (reduced fold).
- **`v2/stage_d/run_d.py` and tests:**
  - latent regeneration with the §5 checks;
  - D0 / D1 / D2 readouts;
  - §6 selection;
  - analysis and report, reusing `v2.stage_t.stats`.
- **Before the run:**
  - all `v2/tests` pass;
  - `scripts/cloud_check.py` PASS;
  - a mechanics-only smoke run (3 encoder epochs, 2020-Q4, seed 0, D1 and D2 readouts, scratch folder, not scored)
    with 0 guard denials.
- **V1 imports:** only `devdata`, `confirmation.metric` and `confirmation.bootstrap`.

**Compute:** 12 encoder regenerations, about 5 minutes each on 4 workers (about 20 minutes in all); 24 new readouts of
under a minute each.

## 10. Limitations fixed in advance

- **Frozen encoders:** the decoder is trained after the encoder, not end to end. A decoder that helps only when trained
  jointly with the encoder would not show up here. That question belongs with the training loss (stage L).
- **One readout seed:** readout seed 0 only, as the incumbent. Readout-seed variance is not estimated.
- **Inner-slice asymmetry:** see §6.
- **Reused evaluation data:** the 4 evaluation quarters have now been used in R0, T, A and B. The cumulative count
  (10/15) is reported for that reason.

## 11. Amendments

All three were made on 2026-12-06, **before any stage-D code or fit**, at the user's request after reviewing this
protocol. Where an amendment conflicts with §1–§10, the amendment wins. Everything else in §1–§10 stays as written:
the frozen rebuilt T-14 encoders, the bit-exact reuse checks, D0 → D1 → D2 selection with the 0.002 margin and the
V2-T14 gate, and the count of 10/15.

### E1. Gate parameterisation for D1 and D2 (replaces "α = 0 (7 values, unconstrained)" and the "Known property" in §4)

- α_k = **sigmoid(s_k)**, one s_k per target, **s_k initialised to 0**, so α_k = 0.5 at the start and α_k ∈ (0, 1)
  always.
- The direct head is initialised exactly as D0's MLP (same seed, same creation order, same batch order), as in §4.
- **Reason:** under α = 0 the direct head receives no gradient at the start.
- **Consequence, recorded:** the forecast **does not start exactly at b**. At initialisation
  ŷ_s = b_s + 0.5 (direct_s − b_s) = 0.5 b_s + 0.5 direct_s, where direct_s is the untrained MLP's output.
- The "New params" column of §4 is unchanged: 7 (the s_k).
- Unit tests (replacing "predictions equal b exactly" and "α frozen at 1" in §9):
  - at initialisation, ŷ_s = 0.5 b_s + 0.5 direct_s;
  - **gradients reach both s_k and the direct head at step 1** (all non-zero);
  - D1's prediction equals b_s + sigmoid(s)(direct_s − b_s) for arbitrary s.

### E2. s_k excluded from weight decay

- AdamW has two parameter groups: the direct head with weight decay 1e-4, and **s with weight decay 0**. Every other
  readout setting is as D0's (lr 1e-3, betas (0.9, 0.999), eps 1e-8, batch 128, gradient clip 1 over all readout
  parameters).
- Replaces "weight decay 1e-4, applied to every parameter including α" in §4 for D1 and D2. D0 is unchanged.
- Unit test: the optimizer's group holding s has weight_decay 0, and the direct head's group has 1e-4.

### E3. α reporting (replaces the α bullets of §8)

- Per target: the **final α_k for seed 0, per quarter**, beside **D0's post-hoc blend weight w_k** for the same quarter
  and seed (and the equivalent 1 − w_k), for D1 and D2.
- The **learning curve of α_k over epochs**, per target: for seed 0 and each quarter, both for the selection readout
  (inner fit; up to its stop epoch plus patience) and for the final refit.
- Also, descriptively: final α_k as mean and range over seeds.
- The "epoch at which |α_k| first exceeds 0.05" is dropped (α starts at 0.5).

### E4. Separate learning rate for the gate parameters s_k (added 2026-12-06, before any scored stage-D readout)

- **Change:** in D1 and D2, the AdamW group that holds s has its own learning rate, **3e-2**. Everything else stays as
  pinned: s has weight decay 0 (E2); the direct head keeps lr 1e-3 and weight decay 1e-4; betas, eps, batch, clip and
  stopping are unchanged. D0 is unchanged.
- **Reason:** in the mechanics-only smoke run (3 encoder epochs, 2020-Q4, seed 0, scratch folder, nothing scored on
  evaluation data), s_k moved at most about 0.02 per epoch at lr 1e-3. With stop epochs of about 10–30, α_k would stay
  within about 0.43–0.57, and within about 0.12–0.88 even at 100 epochs. D0's post-hoc blend reaches w = 1.0 (α = 0),
  for example on stress. Without this change D1/D2 would test a near-fixed 50/50 gate rather than a learned per-target
  blend.
- **How the value was set:** fixed by the user's decision, not tuned. No inner-slice or evaluation score was used to
  choose it, and no other value is tried.
- **Unit test:** the s group has lr 3e-2 and weight decay 0; the direct head's group has lr 1e-3 and weight decay 1e-4.
- The configuration count is unchanged (10/15).
