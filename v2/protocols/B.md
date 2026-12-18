# V2 protocol B: personal-baseline inputs on the incumbent V2-T14

**Status:** written and committed **before** any stage-B code or fit. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§11), made before running,
each with its reason.

## 1. Question

Does telling the model where each athlete usually sits improve next-day forecasts over the incumbent **V2-T14**
(DECISIONS 13, 15)? "Where each athlete usually sits" means their own recent mean and spread of every feature
(DECISIONS 3), which stage T deliberately left out (DECISIONS 10).

Two routes are tested:

- **B1:** per-window baseline summaries added to the context;
- **B2:** per-day deviations from that baseline added to each day's fused state.

## 2. Data and folds (unchanged from stages T and A)

- **Folds:** the four rolling quarters 2020-Q4, 2021-Q1, 2021-Q2 and 2021-Q3:
  - training side = targets ≤ S−8;
  - 7-day purge;
  - inner slice S−49..S−8;
  - inner fit ≤ S−57.
- **Targets:** V1's eligible set (DECISIONS 2). The keys are identical to R0, T and A.
- **Model history:** H = **14** for every arm, as V2-T14. The model reads days u−14..u−1.
- **Baseline statistics** (DECISIONS 3; already built by `v2.data.windows.build` and **not** recomputed):
  - computed over **u−28..u−1**, whatever H is;
  - per feature: the 3 training + 7 wellness values, in fold-standardized units;
  - masked mean, and masked SD with a **floor of 0.25**;
  - observed-day count;
  - **population fallback** (mean 0, SD 1) when fewer than 7 days are observed.
- **Fields used** (`WindowSet`):
  - `pb_mean` [N,10], `pb_sd` [N,10] and `pb_count` [N,10] for B1;
  - `pb_dev` [N,H,10] for B2: (x_d − mean) / SD per feature, **0 where the feature is missing or the day is
    not-yet-seen**.

  No clipping. On the 2020-Q4 training side, the absolute deviations have a median of 0.52, a 99th percentile of 2.8
  and a maximum of 8.2. This was a one-off read of input statistics; no target was involved.
- **No leakage:** every baseline statistic uses days ≤ u−1 only. A test must confirm that changing day u and every
  later day changes no B input and no B output.

## 3. Arms (in order of complexity)

Every arm is the V2-T14 recipe exactly: `v2.models.recipe.fit_v1_final(fd, history=14, seed, aggregation="final")`.

- **Encoder:**
  - V1 modality encoders and cross-attention fusion → GRU → final state → context;
  - V1 predictor on the context (L4);
  - JEPA loss + 0.3 × aux MSE head on the context;
  - AdamW (lr 1e-3, weight decay 1e-4), batch 128, gradient clip 1, EMA 0.99.
- **Epochs:** chosen on the inner slice (Ridge probe every 5 epochs, patience 6, maximum 100), then the encoder is
  refit on the whole training side.
- **Readout:** a 32-unit MLP on L4, plus the per-target 7-day blend chosen on the inner slice.

Only the input path below differs:

| Arm | Addition | New module | New params | Online total | Fits |
|---|---|---|---:|---:|---:|
| **B0** | none (= V2-T14) | – | 0 | 73,351 | **reused**: the 12 stage-T T-14 fits |
| **B1** | **per-window baseline → context.** For each of the 10 features: [mean, SD, count/28], giving 30 inputs. context = h_last + P_B1(baseline) | P_B1 = Linear 30→64, **zero-initialised** | 1,984 | 75,335 | 12 |
| **B2** | **per-day deviations → daily state.** For each day d of the 14: z_d ← z_d + P_B2(pb_dev_d). z_d is the day's fused state after LayerNorm, before the GRU; pb_dev_d has 10 inputs. | P_B2 = Linear 10→64, **zero-initialised** | 704 | 74,055 | 12 |

- **Where the B1 addition goes:**
  - B1 changes the context, and the aux head and the predictor both read the context. So the baseline reaches L4
    through the predictor and also feeds the aux head.
  - That is what "added to the GRU final state before the predictor" implies.
- **Where the B2 addition goes:**
  - B2 adds to the fused state of every non-NYS day, before the GRU.
  - On NYS days and missing features `pb_dev` is 0, so they add only the bias of P_B2.
  - The bias is also zero-initialised, but it is trainable.
- **Model inputs:**
  - The EMA target branch is unchanged in every arm. The target encoder sees only day-u wellness, never baseline
    inputs.
  - The aux targets, the JEPA loss, the 7-day blend and the readout are unchanged.
- **Initialisation and seeds (stage-A rule B3):**
  - P_B1 and P_B2 are created after every V1 module, inside `torch.random.fork_rng()`, from the fixed separate
    generator (`AGG_INIT_SEED`).
  - So the V1-part initialisation and the dropout stream are identical to B0 for each encoder seed.
  - Because the projections start at zero, every arm starts as exactly B0.
- **Seeds:** 0, 1, 2.
- **Determinism:** `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU, a spawn pool of 4
  workers.
- **New fits:** 24.

**Comparators.** None is retrained.

| Comparator | Source |
|---|---|
| **V2-T14** (= B0; incumbent, confirmatory comparator) | stage-T T-14 fits, `v2/_work/t` |
| V1 final | R0 fits, `v2/_work/r0` |
| 7-day mean | |

If a git-ignored cache is lost, its stage regenerates it, and the regenerated scores must equal that stage's
committed `results.json` exactly.

## 4. Reuse and equivalence checks (before any new fit)

1. **B0 retrained:** B0 = V2-T14 for 2020-Q4, seed 0, retrained through the stage-B runner, must be **bit-identical**
   to the cached stage-T T-14 fit. That covers predictions, selection fields, inner score and encoder history.
2. **B1 frozen at zero:** B1 with P_B1 frozen at zero (out of the optimizer) must be bit-identical to the same cached
   fit (2020-Q4, seed 0).
3. **B2 frozen at zero:** the same check for B2.
4. **Reused scores:** every reused score (B0 / V2-T14, V1 final, 7-day mean) must reproduce
   `v2/results/t/results.json` exactly, and the V2-T14 inner score must reproduce stage T's 0.522683.

**If any check fails: STOP**, report, and change nothing.

Unit tests (§9) also check B1 and B2 frozen at zero against B0 bit-for-bit **on a reduced fold**.

**Other stop conditions:**

- a non-finite loss, or any guard denial;
- evaluation keys that differ from stage T.

## 5. Selection of B* (inner slice only)

- **Inner score per arm:** for each quarter, the mean of the 3 per-seed `inner_score`s; then the mean over the 4
  quarters.
- **Simplicity rule:**
  1. Start with B* = B0.
  2. In order B1, then B2: an arm replaces the current B* only if its inner score is lower than the current B*'s by
     ≥ **0.002**.
  3. B2 is compared with B1 if B1 was accepted, and with B0 otherwise.
- **Gate against the incumbent:** a non-B0 winner must also beat V2-T14's inner score by ≥ 0.002. B0 = V2-T14, so this
  is implied by step 2. It is stated anyway, and checked.
- **If B\* = B0:** stage B is **null**. No confirmatory test is run, and V2-T14 remains the incumbent.
- **No evaluation number is used.**

## 6. Confirmatory contrast and promotion

- **Exactly one confirmatory contrast:** **B* − V2-T14** on the 4 quarters, and only when B* ≠ B0.
- **Robust rule (DECISIONS 9):** the combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters.
  - Statistics: paired whole-athlete bootstrap, 2,000 draws, seed 1729.
  - Combined CI: one multiplicity matrix over the sorted union of athletes; per quarter, the multiplicity-weighted
    equal-athlete mean of the athlete deltas; the draw statistic is the unweighted mean over quarters (as stages T
    and A).
  - Per-quarter paired CIs are also reported.
- **Promotion:**
  - **If robust:** B* (with H = 14) becomes the incumbent.
  - **Otherwise:** V2-T14 stays.
  - No additional margin.

## 7. Scoring and reporting (descriptive unless stated)

- **Metric:** equal-athlete standardized MAE (`confirmation.metric.score`) with each quarter's training-side target SDs.
- **Population:** primary, i.e. all athletes with ≥ 1 evaluation window.
- **Seed handling:** every fit is scored separately, then the seed scores are averaged. Predictions are never averaged.
- **Scores:** per quarter and the mean over quarters, for B0, B1, B2, V1 final and the 7-day mean; seed means and per
  seed.
- **Contrasts.** Each has per-quarter Δ̂ with CI, the mean Δ, the combined CI and the count of quarters with Δ̂ < 0.
  Only the §6 contrast can carry a robust / not-robust label.
  - B* − V2-T14 (**confirmatory**, only if B* ≠ B0);
  - B1 − V2-T14 and B2 − V2-T14 (descriptive, apart from the confirmatory one);
  - B2 − B1;
  - each of B1 and B2 − V1 final;
  - each of B1 and B2 − 7-day mean.
- **Per-target MAE / SD:** every arm and comparator.
- **Swing vs stable**, all three rules (stage T amendment A4):
  - rule 1: |y − 7-day mean| ≥ 1 training SD;
  - rule 2: per-target terciles with training-side thresholds;
  - rule 3: V1's window-level diagnostic rule.
  - For each: bin MAE, share of total error, cell and athlete counts.
- **Athlete-bias share of error**, as in `diagnostics/run_diagnostics.py` §4a, per arm, per quarter, mean over seeds:
  - E = (prediction − truth) / SD;
  - per athlete: bias_a = the mean of E over their windows, per target;
  - share = mean_a mean_v bias² ÷ mean_a mean_v E² (equal athletes);
  - also the MAE after an oracle per-athlete debias, mean_a mean_v |E − bias_a|.
  - A personal baseline is expected to lower the bias share, so this is the mechanism check.
- **Prediction spread vs actual spread, per target**, as in `diagnostics/run_diagnostics.py` §4c:
  - the overall SD ratio, SD(prediction) / SD(truth);
  - the **within-athlete** SD ratio, after removing each athlete's mean from both;
  - the within-athlete calibration slope;
  - per arm, mean over seeds, per quarter and the mean.
- **Learning curves** (selection runs): training loss per epoch, inner-slice probe every 5 epochs, selected epoch and
  epochs run.
- **Train–inner gap:** inner-slice score minus the in-sample inner-fit score of the selection chain; also the final
  refit's in-sample training-side score.
- **Projection summaries** (descriptive), from the final encoders:
  - P_B1: Frobenius norm per block (means, SDs, counts) and per feature group (training, wellness);
  - P_B2: Frobenius norm and bias norm.
- **Input description:**
  - per quarter: the share of windows and features on population fallback (< 7 observed days);
  - the distribution of |pb_dev| on observed days (median, 99th percentile, maximum).
- **Selection record:** per fit, encoder best epoch, readout stop, blend weights and inner score; plus the §5 table and
  B*.
- **Configurations:** stage B adds **2 new configurations** (B1, B2), so the **running total is 8/15** (T-7, T-14, T-28,
  A1, A2, A3, B1, B2). B0 = T-14 is not counted again. Nothing is chosen on evaluation-block data.

## 8. Outputs and privacy

- **Fit caches:** per-window predictions and window IDs go to `v2/_work/b/`, git-ignored and never committed.
- **Committed outputs:** `v2/results/b/` (`REPORT.md`, `results.json`, `run_log.txt`, `precheck.json`). These are
  aggregates only, with no athlete IDs and no per-window values.

## 9. Code to be written (after this protocol is pinned and reviewed, before any fit)

- **`v2/models/v1_front.py`:**
  - optional `baseline` modes, `None` / `"window"` (B1) / `"daily"` (B2), on `V1FinalArm`, created with the fixed
    separate generator and freezable;
  - `to_inputs(ws, H, baseline=…)` appends the 10 `pb_dev` channels per day (B2), or the 30 window statistics
    broadcast over the days (B1, read from the last day).
  - With `baseline=None`, inputs and outputs are unchanged.
- **Unit tests:**
  - identity at initialisation;
  - B1 and B2 frozen at zero reproduce B0 bit-for-bit on a reduced fold;
  - NYS and missing positions act only through their flags, and `pb_dev` is 0 there;
  - no day-u leakage end to end;
  - rows are independent;
  - parameter counts (75,335 and 74,055);
  - the EMA target's parameters and inputs are unchanged.
- **`v2/stage_b/run_b.py` and tests:**
  - the §4 checks;
  - fits;
  - §5 selection;
  - analysis, adding athlete-bias share, spread and calibration, and projection summaries;
  - report;
  - reusing `v2.stage_t.stats`.
- **Before the run:**
  - all `v2/tests` pass;
  - `scripts/cloud_check.py` PASS;
  - a mechanics-only smoke run (3 epochs, 2020-Q4, seed 0, B1/B2 and both frozen variants, scratch folder, not scored)
    with 0 guard denials.
- **V1 imports:** only `devdata`, `confirmation.metric` and `confirmation.bootstrap`.

## 10. Limitations fixed in advance

- **Short histories:** athletes with short histories fall back to the population baseline, so the stage-B arms matter
  least for new athletes. The fallback share is reported.
- **Overlap with the blend:** the 7-day blend already pulls the forecast toward a personal level. The added value of a
  28-day baseline may be small, and it may show up mainly in the bias share rather than the score.
- **Training features:** training-load baselines rest on "session recorded" masks (DECISIONS 8). Rest days and
  unreported days are not distinguished.
- **Reused evaluation data:** the 4 evaluation quarters have now been used in R0, T and A. The cumulative count (8/15)
  is reported for that reason.

## 11. Amendments

All three were made on 2026-12-06, **before any stage-B code or fit**, at the user's request after reviewing this
protocol. Where an amendment conflicts with §1–§10, the amendment wins.

### C1. B1 kept as written

- P_B1's output is added to the GRU final state, so the context feeds both the predictor and the aux head, as in the V1
  final recipe.
- The 30-input design (mean, SD and count/28 per feature) stays, with **no separate fallback flag**.

### C2. B2 deviations are clipped to [−5, +5] (replaces "No clipping" in §2)

- `pb_dev` is clipped to [−5, +5] before P_B2.
- **How the threshold was set:** after a **single inspection** of the 2020-Q4 training-side input distribution of |pb_dev| on
  observed days (median 0.52, 99th percentile 2.8, maximum 8.2). No targets were read, and this was before any fit.
- The share of observed deviations that the clip changes is reported per quarter.

### C3. P_B2 has no bias (replaces the B2 row of §3)

- P_B2 = Linear 10→64 with **bias=False**, zero-initialised.
- Its contribution is therefore exactly zero on every not-yet-seen day and every day with no observed feature, where
  `pb_dev` is all zeros. On partially observed days, missing features contribute exactly zero.
- **Parameter counts:** B2 adds **640** new parameters, for an online total of **73,991**. B1 is unchanged at 1,984 new,
  75,335 total.
- **Added unit test:** B2's contribution is exactly zero on missing and not-yet-seen days, even with a non-zero P_B2.
