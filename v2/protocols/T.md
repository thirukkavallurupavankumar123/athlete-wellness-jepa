# V2 protocol T: history length (7 / 14 / 28 days) with the V1 final recipe

**Status:** written and committed **before** any stage-T fit. Its commit hash is recorded in `v2/protocols/PINS.md`
in the next commit. Changes are allowed only as logged amendments (§10), made before running, each with its reason.

## 1. Question

Does a longer history (14 or 28 days instead of 7) improve next-day forecasts when **everything else is the V1 final
recipe**? This follows DECISIONS 10 and 11. Stage T changes nothing but the number of history days the encoder
reads. It adds no personal-baseline inputs, no aggregation module and no spec block.

## 2. Data and folds (unchanged from R0)

- **Folds:** the four rolling quarters 2020-Q4, 2021-Q1, 2021-Q2 and 2021-Q3 (`v2.data.folds`):
  - training side = targets ≤ S−8;
  - 7-day purge;
  - inner slice S−49..S−8;
  - inner fit ≤ S−57.
- **Targets:** V1's eligible set (DECISIONS 2). The keys are identical for every arm and equal R0's keys. The history
  length does **not** change eligibility.
- **Inputs:** `v2.data.load_fold(day, fold, history=28)`, then `v2.models.v1_front.to_inputs(ws, H)` gives the last H
  days as `[N, H, 27]`: V1's 26 daily channels plus the not-yet-seen (NYS) flag.
  - Days before an athlete's first record are NYS (DECISIONS 2), and the GRU skips them (`temporal.run_gru`).
  - At H = 7 there are no NYS days.
- **Normaliser, target SDs and the 7-day-mean fallback:** fitted per quarter on the training side only.
- **Not used in stage T:** personal-baseline fields (DECISIONS 10). The 7-day mean is used only by the blend readout,
  as in V1.

## 3. Arms

| Arm | Recipe | History H | Fits |
|---|---|---:|---:|
| **T-7** | `v2.models.recipe.fit_v1_final(fd, history=7, seed, aggregation="final")` | 7 | 4 quarters × 3 seeds = 12 |
| **T-14** | same, `history=14` | 14 | 12 |
| **T-28** | same, `history=28` | 28 | 12 |

The recipe is V1 final, re-implemented in `v2/models` and proven bit-identical to frozen V1 at H = 7
(`v2/tests/test_models_v1_fidelity.py`, 8 tests). It is identical for all arms:

- **Encoder** (73,351 online parameters, independent of H):
  - V1 modality encoders + cross-attention fusion → GRU → **final state** → V1 predictor;
  - loss: JEPA (alignment + 2 variance terms, 1:1:1) + 0.3 × athlete-weighted MSE of a linear aux head on the context;
  - training: AdamW (lr 1e-3, weight decay 1e-4), batch 128, gradient clip 1, EMA 0.99 after every step.
- **Epochs:** a selection encoder is trained on the inner fit, with a Ridge probe on L4 every 5 epochs.
  - The probe is fitted on the inner fit; its alpha (from 0.01..1000) and its score come from the inner slice.
  - Patience is 6 evaluations; the maximum is 100 epochs.
  - Then a fresh encoder (same seed) is trained on the whole training side for the chosen number of epochs.
- **Readout:** a 32-unit MLP on standardized L4, using the athlete-weighted MSE of standardized targets.
  - Readout seed 0, patience 15; its stop epoch is chosen on the inner slice with the selection encoder.
  - Per-target blend toward the 7-day mean: w ∈ {0, 0.1, …, 1}, chosen on the inner slice by equal-athlete MAE.
  - The readout is refit on the final encoder's training-side representations, then the blend is applied.
- **Seeds:** encoder seeds 0, 1, 2. Every fit is scored separately; predictions are never averaged.
- **Determinism:** `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU. A spawn pool of 4
  workers runs one fit per process.

**Comparators.** These are the R0 fits (`v2/results/r0`, fit caches in `v2/_work/r0`); none is retrained. If the
git-ignored caches are lost, `v2.r0.run_r0 run` regenerates them, and the regenerated scores must equal
`v2/results/r0/results.json` exactly. The comparators are:

- **V1 final** (the promotion comparator, DECISIONS 9);
- concat + blend;
- the 7-day mean.

**Not in stage T.** Aggregation variants (multi-scale attention; masked window means with short−long contrasts) are
implemented and unit-tested (`v2/models/temporal.py`) but **not run here**. They need their own protocol, pinned
before they run.

## 4. Order of execution and fidelity gate (DECISIONS 12)

1. **Phase 1: T-7 only** (12 fits).
2. **Fidelity gate.** For every quarter, |seed-mean score(T-7) − seed-mean score(R0 V1 final)| ≤ **0.002**.
   - Also reported: the per-seed score differences, the largest per-window prediction difference, and whether the
     selected encoder epoch, readout stop epoch and blend weights are identical to R0's.
   - The gate is checked on all four quarters before anything else is scored or compared.
3. **If the gate fails on any quarter: STOP.** This is an implementation bug, not a result.
   - Nothing else runs; T-14 and T-28 are not trained.
   - The run is reported as is, and nothing is adjusted.
4. **Phase 2: T-14 and T-28** (24 fits), only after the gate passes.
5. **Analysis** (§6–§7).

**Other stop conditions:**

- a non-finite loss, or any guard denial;
- a fit whose evaluation keys differ from R0's.

Each of these stops the run, which is reported as is.

## 5. Selection of the history length (inner slice only)

The history length to test is chosen **before** any evaluation-block comparison, from inner-slice numbers only:

- **Inner score:** for each fit, `inner_score` is the equal-athlete standardized MAE of the selection chain
  (selection encoder + MLP readout + blend) on the inner slice.
- **Choice:** H* = the history length with the lowest mean inner score over 4 quarters × 3 seeds, among {7, 14, 28}.
- **Ties:** if two lengths are within 1e-4 of each other, the shorter one wins.
- **If H* = 7:** stage T promotes nothing. H = 7 is kept, and the contrasts of §6 are reported descriptively.
- **If H* ∈ {14, 28}:** exactly one confirmatory contrast is tested, **T-H* − V1 final** (§6).
  - **Promotion (DECISIONS 9):** T-H* is promoted only if that contrast is **robust**: the combined 95% CI excludes 0,
    **and** Δ̂ < 0 in ≥ 3 of 4 quarters.
  - There is no additional margin.
  - If it is not robust, H = 7 is kept (the simpler design).

The other history length's contrast is reported **descriptively**, labelled "not selected on the inner slice; not used
for promotion".

## 6. Scoring and statistics

- **Metric:** equal-athlete standardized MAE (`confirmation.metric.score`) with each quarter's training-side target SDs.
- **Population:** primary, i.e. all athletes with ≥ 1 evaluation window (as R0).
- **Seed handling:** an arm's quarter score is the mean of its 3 per-seed scores. Per-athlete composites
  (`metric.athlete_composites`) are averaged over seeds within each arm.
- **Δ:** arm − comparator; negative favours the stage-T arm.
- **Per quarter:** Δ̂ with a paired whole-athlete bootstrap 95% percentile CI (`confirmation.bootstrap`, 2,000 draws,
  seed 1729).
- **Combined:** one paired bootstrap that resamples athletes **jointly across all 4 quarters**, exactly as
  robustness_dev PROTOCOL §6 [A5]:
  - one multiplicity matrix (2,000 draws, seed 1729) over the sorted union of athletes in the 4 quarters' populations;
  - each quarter's Δ is the multiplicity-weighted equal-athlete mean;
  - each draw's statistic is the unweighted mean over the 4 quarters;
  - 95% percentile interval.
- **Also reported:** the number of quarters with Δ̂ < 0, out of 4.
- **Contrasts**, each kept separate and never pooled:
  - T-14 − V1 final;
  - T-28 − V1 final (only the H* one is confirmatory, §5);
  - T-7 − V1 final (fidelity, §4).
  - Descriptive only: each of T-14 and T-28 against concat + blend and against the 7-day mean.

## 7. Reported (descriptive unless stated)

- **Scores:** per quarter and the mean over quarters, for T-7, T-14, T-28 and the R0 comparators; seed means and per
  seed.
- **Per-target MAE / SD:** for every arm, per quarter and the mean.
- **Swing vs stable days.** A (window, target) cell is a **swing** cell if |y − 7-day mean| ≥ 1 training-side SD of
  that target; otherwise it is **stable**.
  - For each arm: the equal-athlete standardized MAE over swing cells and over stable cells, per quarter and the mean.
    Each uses the athletes with ≥ 1 such cell.
  - Also reported: the share of swing cells.
- **Learning curves** (selection runs):
  - training loss per epoch;
  - inner-slice Ridge-probe score every 5 epochs;
  - the selected epoch and the epochs run;
  - per arm, quarter and seed (in `results.json`, summarised in the report).
- **Train–inner gap:** the inner-slice score minus the in-sample inner-fit score of the same selection chain
  (selection encoder + readout + blend), per fit.
  - Also: the final refit's in-sample training-side score.
  - The in-sample predictions come from the same fitted readout; obtaining them must leave the reported outputs
    bit-identical (tested before running).
- **Selection record:** per fit, the encoder best epoch, readout stop epoch, blend weights and inner score; plus the §5
  inner-slice table and H*.
- **Counts:**
  - per quarter: windows (train, inner fit, inner slice, eval), eval athletes;
  - per H: the share of windows with ≥ 1 NYS day and the mean number of NYS days.
- **Parameter counts:** 73,351 online + 2,656 EMA, the same for every H (`v2/models/README.md`).
- **Number of configurations:** **3 history lengths scored** (T-7, T-14, T-28).
  - Within each fit, the recipe's own inner-slice choices (epochs, readout stop, blend weights) are made as in V1.
  - Nothing is chosen on evaluation-block data.
  - No other configuration is scored.

## 8. Outputs and privacy

- **Fit caches:** per-window predictions and metadata go to `v2/_work/t/` (git-ignored, never committed).
- **Committed outputs:** `v2/results/t/` (`REPORT.md`, `results.json`, `run_log.txt`). These are aggregates only, with
  no athlete IDs and no per-window values.

## 9. Code and pre-run verification

- **Environment:** `.venv-v2`.
- **Code:** `v2/models/` (commit `52e988c`) and `v2/data/`. The runner `v2/stage_t/run_t.py` is written after this
  protocol is pinned, before any fit.
- **Imports from V1:** only `devdata`, `confirmation.metric` and `confirmation.bootstrap` (DECISIONS standing items).
  The R0 comparator fits are read from `v2/_work/r0`.
- **Before the run:**
  - all `v2/tests` pass (69 at commit `52e988c`, plus the runner's tests);
  - `scripts/cloud_check.py` PASS;
  - a mechanics-only smoke run: 2–3 epochs, 2020-Q4, seed 0, H = 28, scratch folder, not scored, 0 guard denials.

## 10. Amendments

All four were made on 2026-12-05, **before any stage-T fit**, at the user's request after reviewing this protocol.
Where an amendment conflicts with §1–§9, the amendment wins.

### A1. Choosing H\* includes T-7, with a margin (replaces the choice rule in §5)

- **Inner score per arm:** for each quarter, the mean of the 3 per-seed `inner_score`s; then the mean over the 4
  quarters.
- **Procedure:** start with H\* = 7. Then, in order, H = 14 and then H = 28: a longer H replaces the current H\* only if
  inner(H) ≤ inner(H\*) − **0.002**. Otherwise the shorter one is kept.
  - "The next shorter candidate" is read as **the current H\***. So T-28 is compared with T-14 if T-14 was accepted,
    and with T-7 otherwise. A longer history therefore never wins without beating the length it would replace by
    ≥ 0.002.
- **If H\* = 7:** stage T is reported as **null**. No evaluation contrast is tested; every evaluation contrast is
  descriptive only.

### A2. Contrasts (replaces the testing part of §5 and the contrast list of §6)

- **If H\* ∈ {14, 28}:** only **T-H\* − V1 final** is tested on the evaluation quarters, using the robust rule (combined CI
  excludes 0 **and** Δ̂ < 0 in ≥ 3 of 4 quarters). This is the only result that can promote anything.
- **Descriptive only:**
  - T-14 − V1 final and T-28 − V1 final (apart from the one confirmatory contrast);
  - T-28 − T-14;
  - each of T-14 and T-28 against concat + blend and against the 7-day mean.
- **Fidelity:** T-7 − V1 final stays the fidelity check of §4.

### A3. Recorded now for the later aggregation stage

The aggregation stage (multi-scale attention; window means with short−long contrasts) runs at **H = 28**, and its
comparator is **T-H\***, whatever H\* turns out to be. Its own protocol will be pinned before it runs.

### A4. Swing vs stable reporting (replaces the swing item of §7)

Each rule is reported for every arm, per quarter and as the mean over quarters. All of it is descriptive.

**Shared definitions:**
- s = |y − 7-day mean| / SD, where SD is the quarter's training-side target SD.
- **Bin MAE:** equal-athlete standardized MAE over a bin's cells. For each athlete, the mean of |error| / SD over their
  cells in the bin; then the mean over the athletes with ≥ 1 cell in the bin. Each seed is computed separately, then
  the seeds are averaged.
- **Share of total error:** the sum of |error| / SD over the bin's cells divided by the sum over all cells, per seed,
  then averaged over seeds.
- Every rule also reports its cell counts and athlete counts.

**The rules:**
1. **SD rule:** a (window, target) cell is **swing** if s ≥ 1, otherwise **stable**.
2. **Tercile rule** (per target, training-side thresholds):
   - for each target, the 1/3 and 2/3 quantiles of s over the quarter's training-side windows are the thresholds;
   - evaluation cells are binned as **stable** (≤ q1/3), **middle**, or **big swing** (> q2/3, the top third);
   - the thresholds are reported.
3. **V1 diagnostic rule** (as in `diagnostics/run_diagnostics.py` §4b, for comparability with
   `diagnostics/DIAGNOSTIC_REPORT.md`):
   - window-level swing = the mean over the 7 targets of s;
   - terciles at the 1/3 and 2/3 quantiles of the **evaluation** windows' swing.

   This is how V1's own diagnostic was defined. It differs from rule 2, which is per target with training-side
   thresholds.

### Implementation note for the train–inner gap (§7)

`v2.models.readout.mlp_blend_readout` and `v2.models.recipe.fit_v1_final` gain an optional `in_sample` flag. It applies
the already-fitted readouts and blend weights to their own fitting windows. A test checks that every output stays
bit-identical with and without the flag.
