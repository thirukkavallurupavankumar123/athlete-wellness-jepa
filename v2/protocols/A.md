# V2 protocol A: aggregation of the 28-day history (V1 final recipe)

**Status:** written and committed **before** any stage-A fit. Its commit hash is recorded in `v2/protocols/PINS.md` in
the next commit. Changes are allowed only as logged amendments (§11), made before running, each with its reason.

## 1. Question

At H = 28, does pooling the history better than the GRU final state improve next-day forecasts over the incumbent
**V2-T14** (DECISIONS 13)? Per stage-T amendment A3, every A arm uses H = 28, and the comparator is V2-T14 whatever the
aggregation outcome.

## 2. Data and folds (unchanged from stage T)

- **Folds:** the four rolling quarters 2020-Q4, 2021-Q1, 2021-Q2 and 2021-Q3, as in stage T §2:
  - training side = targets ≤ S−8;
  - 7-day purge;
  - inner slice S−49..S−8;
  - inner fit ≤ S−57.
- **Targets:** V1's eligible set (DECISIONS 2). The keys are identical to R0 and stage T.
- **Inputs:** `v2.models.v1_front.to_inputs(ws, 28)`, i.e. `[N, 28, 27]`, with not-yet-seen (NYS) days marked. No
  personal-baseline inputs (DECISIONS 10).

## 3. Arms (in order of complexity)

Every arm is `v2.models.recipe.fit_v1_final(fd, history=28, seed, aggregation=…)`. The recipe is the stage-T recipe
unchanged: V1 encoders and cross-attention fusion, GRU, V1 predictor on the context, JEPA + 0.3 · aux head on the
context, inner-slice epoch selection, MLP readout on L4, and a per-target 7-day blend. **Only the aggregation module
between the GRU and the predictor differs.**

| Arm | Aggregation: context = | Module (`v2/models/temporal.py`) | Online params | Fits |
|---|---|---|---:|---:|
| **A0** | GRU final state h_last (= stage-T T-28) | `final` | 73,351 | **reused**: the 12 stage-T T-28 fits |
| **A1** | h_last + Linear 260→64 [m28, m3−m28, m7−m28, m14−m28, 4 observed fractions]. The m_s are masked means of the **daily fused states** over the observed, non-NYS days of the last s days. | `means` | 90,055 | 12 |
| **A2** | h_last + Linear 256→64 [4 attention pools of the GRU states over the last 3/7/14/28 days]. Shared keys tanh(Linear 64→16); one query per slice; NYS days excluded, real missing days included. | `attention` | 90,903 | 12 |
| **A3** | h_last + the A1 projection + the A2 projection (two residual terms) | `means+attention` (to be added, §9) | 107,607 | 12 |

- **Initialisation:**
  - Each projection is zero-initialised, so every arm starts with context = h_last.
  - Attention queries start at zero, so attention starts uniform over valid days.
  - The aggregation module is created after every V1 module, so the V1 initial weights are identical across arms
    (tested).
  - Its creation does advance the global RNG, so dropout masks differ between arms. This is inherent to adding a
    module, and it is reported.
- **Seeds:** 0, 1, 2.
- **Determinism:** `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU. A spawn pool of 4
  workers runs one fit per process.
- **New fits:** 36 (A1, A2 and A3, 4 quarters × 3 seeds each).

**Comparators.** No comparator is retrained.

| Comparator | Source |
|---|---|
| **V2-T14** (incumbent, confirmatory comparator) | stage-T T-14 fits, `v2/_work/t` |
| A0 | stage-T T-28 fits |
| V1 final | R0 fits, `v2/_work/r0` |
| 7-day mean | |

If a git-ignored cache is lost, its stage regenerates it, and the regenerated scores must equal that stage's
committed `results.json` exactly.

## 4. Reuse check (before any new fit)

1. A0 is reused, so one A0 fit (2020-Q4, seed 0) is retrained from scratch through the stage-A runner.
2. Its predictions, selection fields and inner score must be **bit-identical** to the cached stage-T T-28 fit.
3. All A0 / T-14 / V1-final / 7-day-mean scores read by stage A must reproduce `v2/results/t/results.json` and
   `v2/results/r0/results.json` exactly.
4. **If either check fails: STOP**, report, and change nothing.

**Other stop conditions:**

- a non-finite loss, or any guard denial;
- evaluation keys that differ from stage T.

## 5. Selection of A* (inner slice only)

- **Inner score per arm:** for each quarter, the mean of the 3 per-seed `inner_score`s (the selection chain's
  equal-athlete standardized MAE on the inner slice); then the mean over the 4 quarters.
- **Simplicity rule:**
  1. Start with A* = A0.
  2. In order A1, A2, A3: an arm replaces the current A* only if its inner score is lower than the current A*'s by
     ≥ **0.002**. Otherwise the current choice is kept.
- **Sequential comparison:** A2 is compared with A1 if A1 was accepted, and with A0 otherwise. A3 is compared with the
  current choice.
- **No evaluation number is used.**

## 6. Confirmatory contrast and promotion

- **Exactly one confirmatory contrast:** **A* − V2-T14** on the 4 quarters. If A* = A0, it is A0 − V2-T14, tested the
  same way.
- **Robust rule (DECISIONS 9):** the combined 95% CI excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters.
  - Statistics: paired whole-athlete bootstrap, 2,000 draws, seed 1729.
  - Combined CI: one multiplicity matrix over the sorted union of athletes; each quarter's multiplicity-weighted
    equal-athlete mean of the athlete deltas; the draw statistic is the unweighted mean over the 4 quarters (as stage T
    and robustness_dev §6 [A5]).
  - Per-quarter paired CIs are also reported.
- **Promotion:**
  - **If robust:** A* (at H = 28) replaces V2-T14 as the incumbent.
  - **Otherwise:** V2-T14 stays (the simpler design), and the result is reported as "not robust", with the numbers.
  - No additional margin.

## 7. Scoring and reporting (descriptive unless stated)

- **Metric:** equal-athlete standardized MAE (`confirmation.metric.score`) with each quarter's training-side target SDs.
- **Population:** primary, i.e. all athletes with ≥ 1 evaluation window.
- **Seed handling:** every fit is scored separately, then the seed scores are averaged. Predictions are never averaged.
- **Scores:** per quarter and the mean over quarters, for A0, A1, A2, A3, V2-T14, V1 final and the 7-day mean; seed
  means and per seed.
- **Contrasts.** Each has per-quarter Δ̂ with CI, the mean Δ, the combined CI and the count of quarters with Δ̂ < 0.
  Only the §6 contrast gets a robust / not-robust label; all others are labelled descriptive.
  - A* − V2-T14 (**confirmatory**);
  - A* − A0 (the aggregation effect at fixed H = 28);
  - each of A0..A3 − V1 final;
  - each of A0..A3 − 7-day mean;
  - each of A1..A3 − V2-T14 other than A*.
- **Per-target MAE / SD:** every arm and comparator, per quarter and the mean.
- **Swing vs stable**, as stage T amendment A4:
  - rule 1: |y − 7-day mean| ≥ 1 training SD;
  - rule 2: per-target terciles with training-side thresholds;
  - rule 3, V1's window-level diagnostic rule: also reported, for continuity.
  - For each: bin MAE, share of total error, and cell and athlete counts.
- **Learning curves** (selection runs): training loss per epoch, inner-slice probe every 5 epochs, selected epoch and
  epochs run.
- **Train–inner gap:** inner-slice score minus the in-sample inner-fit score of the selection chain; also the final
  refit's in-sample training-side score.
- **Attention weights summary** (A2 and A3 only, descriptive). From the final encoders on the evaluation windows, per
  quarter, mean over seeds, for each slice (3/7/14/28):
  - the mean weight by lag (u−1 … u−28);
  - normalised entropy (entropy / log(number of valid days in the slice); 1 = uniform);
  - the share of weight on days with no observed modality vs those days' share of valid days.
- **Window-means projection summary** (A1 and A3, descriptive): the Frobenius norm of each of the projection's four
  feature blocks (m28, the three contrasts, the fractions).
- **Selection record:** per fit, encoder best epoch, readout stop epoch, blend weights and inner score; plus the §5
  table, each step's gain and A*.
- **Counts:** windows, athletes and NYS shares per quarter.

**Configurations:**

- **Stage A scores 4 arms** (A0–A3), of which 3 are new configurations (A0 = the stage-T T-28 arm).
- **Cumulative V2 configurations scored on the development quarters:** 6 (T-7, T-14, T-28, A1, A2, A3).
- Nothing is chosen on evaluation-block data.

## 8. Outputs and privacy

- **Fit caches:** per-window predictions and window IDs go to `v2/_work/a/`, git-ignored and never committed.
- **Committed outputs:** `v2/results/a/` (`REPORT.md`, `results.json`, `run_log.txt`). These are aggregates only, with no
  athlete IDs and no per-window values.

## 9. Code still to be written (after this protocol is pinned, before any fit)

- **`v2/models/temporal.py`:** a `MeansAndAttention` module (`means+attention`), i.e. h_last + the `WindowMeans`
  projection + the `MultiScaleAttention` projection, both zero-initialised. Unit tests cover:
  - identity at initialisation;
  - NYS and missing masking;
  - its parameter count equals the sum of the two (107,607 online in the V1 arm);
  - no day-u leakage and row independence (extending `test_models_blocks.py`).
- **Attention-weight recording:** an optional recorder in `MultiScaleAttention`, used only by the analysis. A test
  checks that it leaves every output bit-identical.
- **`v2/stage_a/run_a.py` and tests:**
  - reuse check (§4);
  - fits;
  - A1-style sequential selection with arm order A0 → A1 → A2 → A3;
  - analysis and report, reusing `v2.stage_t.stats`.
- **Before the run:**
  - all `v2/tests` pass;
  - `scripts/cloud_check.py` PASS;
  - a mechanics-only smoke run (3 epochs, 2020-Q4, seed 0, A1/A2/A3, scratch folder, not scored) with 0 guard denials.
- **V1 imports:** only `devdata`, `confirmation.metric` and `confirmation.bootstrap`.

## 10. Limitations fixed in advance

- **Fit-to-fit variation:** at H = 28, three seeds per quarter give a few thousandths of seed-to-seed spread per
  quarter (stage T: up to about 0.006).
- **Margin:** the 0.002 inner-slice margin is of that order, so the simplicity rule will often keep the simpler arm.
- **Reused evaluation data:** the 4 evaluation quarters are the ones used in R0 and stage T. Repeated stages on the same
  quarters raise the risk of selection drift, even with inner-slice selection. The cumulative configuration count (§7)
  is reported for that reason.

## 11. Amendments

All four were made on 2026-12-06, **before any stage-A code or fit**, at the user's request after reviewing this
protocol. Where an amendment conflicts with §1–§10, the amendment wins.

### B1. A* = A0 makes stage A null (replaces the A0 case of §6)

- **If A* = A0:** stage A is **null**. No confirmatory test is run, and V2-T14 remains the incumbent.
- **Reason:** A0 is the stage-T T-28 arm, which stage T's inner-slice rule already rejected against T-14. It must not
  be promoted through stage A.
- This corrects the earlier instruction "if A* = A0, test A0 − V2-T14".
- A0 − V2-T14 is then reported as descriptive only.

### B2. An extra inner-slice gate against the incumbent (adds to §5–§6)

- A non-A0 winner A* goes on to the confirmatory test (§6) only if its inner score (seed mean per quarter, mean over
  quarters, as §5) is also lower than **V2-T14's by ≥ 0.002**.
- V2-T14's inner score is the stage-T T-14 value, read from the cached fits; it must equal `v2/results/t/results.json`.
- **Otherwise:** stage A is **null**, V2-T14 remains the incumbent, and every evaluation contrast is descriptive.
- At most one confirmatory contrast exists, A* − V2-T14, and only when A* ≠ A0 and the B2 gate is passed.

### B3. Matched seeds across arms (replaces the seed paragraph of §3)

- **Separate generator:** every new aggregation module is initialised inside `torch.random.fork_rng()` from a
  separate, fixed generator seed (`v2.models.v1_front.AGG_INIT_SEED`). The global RNG state is restored afterwards.
- **Effect:** the V1-part initialisation **and the dropout stream** are therefore identical across A0–A3 for a given
  encoder seed. The arms differ only through the aggregation module.
- **Test:** A1 with its new projection **frozen at zero** (excluded from the optimizer, so it does not enter gradient
  clipping) must reproduce the cached A0 fit **bit-for-bit** on 2020-Q4, seed 0. That covers predictions, selection
  fields and inner score.
  - It runs as part of the §4 reuse check, before any new fit. If it fails: STOP.
  - A reduced-fold version is also a unit test.

### B4. Configuration cap and cross-team check (recorded; DECISIONS 14)

- **Margin:** the 0.002 margin is unchanged.
- **Cap:** project-wide, at most **15 scored V2 configurations** on the four development quarters.
  - Used so far: 6, counting stage A's arms (T-7, T-14, T-28, A1, A2, A3).
  - Every stage report states the running count.
- **Cross-team check:** the final locked V2 will also be evaluated on the **cross-team folds (Team A ↔ Team B)** as a
  separate check, pre-registered before it runs.
