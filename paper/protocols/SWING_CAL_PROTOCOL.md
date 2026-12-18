# PAPER: swing-day flagging and calibration of V2-INC on SoccerMon

Status: **approved by the owner on 2026-12-07** with the changes recorded in §9. It is pinned by the commit and SHA-256
in `paper/protocols/PINS.md`. At approval nothing had been run: no V2-INC forecast had been regenerated, and no swing
label, AUROC or coverage had been computed. Changes after the pin go in §11 (Amendments) with a date and reason.

This is **the last analysis planned on SoccerMon**. It trains no new model and changes nothing in V2-INC.

## 1. Questions

- **(a) Swing-day flagging.** Can V2-INC's forecast flag the days on which an answer departs strongly from the athlete's
  recent level? Does it flag them better than a simple volatility score (the athlete's 7-day SD)?
- **(b) Calibration.** Do split-conformal prediction intervals built around V2-INC's forecasts reach their nominal
  coverage (80%, 90%) on later quarters? How much does coverage vary across athletes?

Both are **descriptive analyses of the locked model**. Neither selects or changes a model.

## 2. Data, splits and model (all unchanged)

- **Data:** the SoccerMon development calendar through `devdata`. The date guard stays in force (nothing dated
  ≥ 2021-10-01). This session holds no Q4 data, and none is read.
- **Splits:** the four rolling development quarters of `v2/protocols/FINAL.md` §2 (`v2.data.fold(q)`), loaded exactly
  as stage T loaded them (`v2.data.load_fold(day, fold, history=28)`; the recipe uses the last 14 days of each window).
  - Training side: targets ≤ S−8.
  - Inner slice: S−49..S−8.
  - Inner fit: targets ≤ S−57.
  - Training starts 2020-01-01.
- **Model:** V2-INC exactly as FINAL.md: `recipe.fit_v1_final(fd, 14, seed)` with defaults, seeds 0, 1 and 2. The
  FINAL §7 code-pin SHA-256s are checked before any fit; a mismatch stops the run.
- **Window counts** (computed from the data layer only; no labels or forecasts):

| Quarter | Evaluation | Train | Inner fit | Inner slice (calibration set) | Eval athletes (≥ 10 targets) | Inner-slice athletes |
|---|---|---:|---:|---:|---:|---:|
| 2020-Q4 | 2020-10-01..12-31 | 4,672 | 3,362 | 1,114 | 35 (31) | 34 |
| 2021-Q1 | 2021-01-01..03-31 | 6,759 | 5,824 | 759 | 41 (39) | 33 |
| 2021-Q2 | 2021-04-01..06-30 | 9,150 | 7,657 | 1,278 | 42 (40) | 40 |
| 2021-Q3 | 2021-07-01..09-30 | 11,563 | 10,261 | 1,110 | 47 (45) | 41 |
| All | | | | | 9,733 windows; 50 athletes in the union | |

## 3. Forecasts: regeneration and verification gate

- **No stored forecasts.** V2-INC's per-window forecasts are not in this session: `v2/_work/` (the stage-T fit cache) is
  not in the repository, and `v2/results/ri/results.json` holds scores only.
- **Regeneration.** The forecasts are regenerated deterministically:
  - 12 fits (4 quarters × seeds 0, 1, 2) with the pinned recipe;
  - `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU;
  - each fit called once with `inner_hook` to capture the inner-slice predictions (§5). Its docstring says this leaves
    every output unchanged, and the gate below checks it.
- **Storage.** The fits are cached outside the repository. Only aggregates are committed.
- **Gate (all must hold, or STOP and report):**
  1. The FINAL §7 code-pin SHA-256s match.
  2. For every quarter and seed, the regenerated **primary and secondary per-seed scores equal**
     `v2/results/ri/results.json` → `quarters[q].arms.D0.primary_per_seed` / `secondary_per_seed` (absolute
     difference ≤ 1e-12; they come from the same deterministic code).
  3. Their means reproduce FINAL.md §1: **0.4722** primary and **0.7204** secondary (4 decimals).
- **Note on FINAL §7.** FINAL's bit-for-bit check (2020-Q4 seed 0 against the stage-T fit) cannot be run, because that
  fit is not stored. Check 2 is the available equivalent: per-seed scores at full floating-point precision on all
  12 fits.

## 4. (a) Swing-day flagging

### 4.1 Label (per answer v, per window u)

- m7 = the athlete's **7-day median** of answer v: median of the observed raw values in u−7..u−1; if none is observed,
  the athlete's training mean, else the population training mean (`v2.stage_dc.run_dc.rolling_median_7d`, unchanged).
- s = |y − m7| in raw units.
- Threshold τ_v = the **2/3 quantile** of s over the fold's **training-side windows** (`np.quantile`, linear), so it is
  fixed per quarter from data before the quarter. It uses the training side only, never evaluation targets.
- **Swing** = s > τ_v (strictly above, as V2's tercile rule). Ties at τ_v are not swings.
  - The answers are discrete (integers; sleep in 1/12 h), so the realised share of swings can be well below one third.
  - The realised prevalence per answer and quarter is reported.
  - **An answer-quarter cell with < 5% swings among its evaluation windows is reported (with its share) but excluded
    from every pooled mean** (owner answer 2). The same applies to a cell with > 95% swings.

### 4.2 Scores (pre-specified, nothing fitted)

| Score | Definition (per answer v, window u) |
|---|---|
| **S1: V2 predicted departure** | \|ŷ − m7\| ÷ SD_v, with ŷ = V2-INC's **unrounded** forecast of v for u (one per seed) |
| **S2: 7-day SD** | SD (ddof 0) of the athlete's observed raw values of v in u−7..u−1, ÷ SD_v |

- **S2 fallback:** with fewer than 2 observed values, S2 uses the athlete's SD of v over training-side calendar rows;
  failing that, the population training SD (= SD_v, so S2 = 1).
- **SD_v** = the fold scaler's wellness SD (training calendar rows; V2's definition). Dividing by SD_v changes no
  per-answer AUROC; it only puts the answers on one scale for the stacked secondary summary.
- S1 is computed **per seed**; each seed's AUROC is computed separately and the seed AUROCs are averaged.
- S2 is deterministic.

### 4.3 Metric and inference

**Primary metric: within-athlete AUROC** (owner answer 4). It asks *when* an athlete swings, not *who* swings.

- **Per athlete.** For each answer-quarter cell (v, q) and each athlete, the AUROC is computed on that athlete's
  evaluation windows only (Mann-Whitney; ties counted ½).
  - An athlete is **eligible** in the cell if they have **≥ 5 swing and ≥ 5 non-swing** evaluation targets there.
  - The number of eligible athletes is reported per cell.
- **Cell value:** the mean over eligible athletes, athletes weighted equally. A cell with no eligible athlete is n/a.
- **Quarter value:** the mean over the included cells of that quarter (cells kept by the § 4.1 rule and not n/a).
- **Pooled value:** the mean over the quarters with a value (the unweighted mean over quarters, as in V2's combined
  statistic).
- **Seeds:** S1 is computed per seed. The per-athlete S1 AUROCs are averaged over the three seeds before any mean
  (each seed is scored separately; forecasts are never averaged).
- **Primary contrast A1 (per athlete and cell):** within-athlete AUROC(S1) − AUROC(S2), then the cell, quarter and
  pooled means.
- **Bootstrap.** One athlete multiplicity matrix over the union of evaluation athletes (2,000 draws, seed 1729,
  `v2.stage_t.stats.multiplicities`). In each draw a cell value is the multiplicity-weighted mean of its eligible
  athletes' values, then quarter and pooled means as above; percentile 95% CIs. The same draws serve both scores and
  their difference (paired).

**Secondary metric: pooled AUROC** (the draft's primary).

- Per answer, the evaluation windows of the included cells are stacked over the four quarters, each labelled with its
  own quarter's threshold; AUROC is computed over all athletes together.
- Pooled = the mean of the 7 per-answer values. A micro summary over all stacked (window, answer) pairs, in SD units,
  is also given.
- Bootstrap: the same draws, with windows weighted by their athlete's multiplicity.
- This summary mixes *who* and *when*. It is reported, but it does not decide.

**Decision rule (A1, primary within-athlete contrast).**

| Label | Condition |
|---|---|
| **"V2 flags swings better than the 7-day SD (robust)"** | pooled Δ CI excludes 0 with Δ > 0 **and** ≥ 3/4 quarters have quarter Δ > 0 |
| "7-day SD better (robust)" | the mirror image |
| "favourable, not robust" | CI excludes 0 but fewer than 3/4 quarters agree |
| "inconclusive" | CI includes 0 |

A score is "better than chance (within athletes)" if the lower CI bound of its pooled within-athlete AUROC exceeds 0.5.
The same rule applied to the pooled AUROC is reported as secondary.

## 5. (b) Calibration by split conformal

### 5.1 Which model produces the calibration residuals (exactly)

- **Source:** for quarter q and seed s, the calibration residuals come from **V2-INC's own selection pipeline for that
  quarter and seed**:
  - the **selection encoder**: trained on the inner fit (targets ≤ S−57) for the probe-chosen epoch count;
  - its **D0 readout**: the MLP fitted on the inner fit, early-stopped on the inner slice, with per-target blend
    weights w chosen on the inner slice;
  - **predicting the inner-slice windows S−49..S−8.**

  These are the blended predictions `p_in` returned through `recipe.fit_v1_final(..., inner_hook=...)`
  (`readout.mlp_blend_readout(return_inner=True)`).
- **Timing:** every calibration target is dated ≤ S−8, strictly before the quarter. The 7-day purge separates them from
  the evaluation targets.
- **Not the same model as the forecasts:**
  - The evaluated forecasts come from the **refit** encoder and readout, trained on the whole training side.
  - The calibration model saw less data (it stops at S−57 rather than S−8), so its residuals may be somewhat larger,
    which would make the intervals conservative.
  - Its readout stop epoch and blend weights were chosen on the same inner slice, so its residuals are slightly
    optimistic: 2 choices per answer, against hundreds of windows.

  Both effects are reported as limitations. No other residual source is used: this is one configuration.
- **Alternative not used:** the previous quarter's out-of-sample errors. They do not exist for 2020-Q4, and they would
  come from a model fitted to a different origin.

### 5.2 Intervals

- Per answer v, quarter q, seed s:
  - residuals r_i = |y_i − p_in,i| on the n inner-slice windows (unrounded predictions, raw units);
  - q̂_α = the ⌈(n + 1)(1 − α)⌉-th smallest r_i (+∞ if that rank exceeds n);
  - interval for an evaluation window: [ŷ − q̂_α, ŷ + q̂_α], with ŷ the unrounded V2-INC forecast.
- Levels: **α = 0.20 (80%) and α = 0.10 (90%).**
- **Interval (owner answer 5), exactly:** for answer v, **[ŷ − q̂_α, ŷ + q̂_α]**.
  - ŷ = V2-INC's **unrounded** forecast of v.
  - q̂_α = the split-conformal quantile above, of the **absolute residuals** |y − p_in| of that answer on the inner slice.
- Coverage is judged against the **observed answer as recorded**: integers on the six scales, and sleep_duration on
  its recorded grid (whole 1/12 h). A window is covered if y lies in the closed interval, in raw units. The interval is
  not rounded.
- Each seed is computed separately (own residuals, own intervals); coverages and widths are averaged over seeds.

### 5.3 Reporting

- **Overall coverage** at each level:
  - **window-level:** the share of evaluation (window, answer) pairs covered. This is the quantity split conformal
    targets.
  - **equal-athlete:** each athlete's coverage, then averaged.

  Both are given per quarter, pooled over the four quarters, and per answer.
- **Spread across athletes** (athletes with ≥ 10 evaluation windows over the four quarters; all answers pooled, and per
  answer):
  - the 10th, 25th, 50th, 75th and 90th percentiles and the minimum of per-athlete coverage;
  - the **share of athletes below nominal − 10 points**.
- **Interval width:** mean 2·q̂ in raw units and ÷ SD_v, per answer.
- **CIs:** the athlete bootstrap of §4.3 (same multiplicities) for the pooled window-level and equal-athlete coverage.

**Decision rule (b)**, per level, on the pooled window-level coverage (seed mean):

| Label | Condition |
|---|---|
| **"calibrated"** | \|coverage − nominal\| ≤ 3 percentage points |
| **"under-covers"** | coverage < nominal − 3 points and the CI upper bound < nominal |
| **"over-covers"** | coverage > nominal + 3 points and the CI lower bound > nominal |
| "inconclusive" | otherwise |

Across athletes, the label is **"heterogeneous across athletes"** if more than 20% of athletes are below nominal − 10
points (descriptive).

## 6. Configuration count

- **Trained configurations: 0 new.** V2-INC is regenerated as locked (12 fits; verified by the §3 gate).
- **(a)** 1 label definition × **2 scores** (S1, S2), pre-specified. Primary metric: within-athlete AUROC; secondary:
  pooled AUROC. No thresholds, weights or combinations are fitted.
  The only data-dependent quantity is τ_v, from training-side windows.
- **(b)** **1 conformal procedure** (global per answer, inner-slice residuals, absolute residual) at **2 levels** (80%,
  90%). No per-athlete, per-team or adaptive variant.
- Nothing else will be computed for the paper. Any extra analysis would be labelled exploratory and kept out of the
  results.

## 7. Expected outcome (stated before any computation)

- **(a)**
  - V2-INC's forecasts are partly blended with the 7-day mean (D0 readout) and are known to be under-dispersed, so S1
    is expected to be only modestly informative (AUROC perhaps 0.55-0.65).
  - The 7-day SD may do as well or better, since volatile athletes swing more often.
  - **"Inconclusive" or "7-day SD better" are plausible, and will be reported as found.**
- **(b)**
  - Global split-conformal intervals should come near their nominal **marginal** coverage, but not exactly:
    - the calibration model is weaker than the evaluated model (pushes coverage up);
    - the inner slice is only 6 weeks and is seasonally different from the next quarter (it can push either way);
    - exchangeability across time is not guaranteed.
  - Coverage is expected to vary widely across athletes: stable athletes over-covered, volatile ones under-covered.
    That is a limitation of a single global interval, not a failure of the procedure.

## 8. Guards and outputs

- **Guards:**
  - `devdata` guard on every read (nothing ≥ 2021-10-01);
  - no Q4 data and no test data;
  - V1, V2 and V3 files are imported read-only;
  - the stage-T cache path (`v2/_work`) is not written; the fit cache lives outside the repository.
- **Code:** `paper/swing_cal/` (runner, scoring and AUROC/conformal functions with unit tests), written only after the
  pin.
  - The code SHA-256s are recorded in `PINS.md` after its tests pass and before the first fit, as for PMData.
  - The runner refuses on any mismatch, and if `paper/results/swing_cal/REPORT.md` exists (one run).
- **Results:** `paper/results/swing_cal/` (REPORT.md, results.json, checks.json): aggregates only, with no athlete IDs
  and no per-window rows.
- **Runtime:** 12 V2-INC fits on the development quarters, 4 workers; about 15-30 minutes, estimated from the stage-T
  run times.

## 9. Owner answers (2026-12-07, before the pin)

1. **V2 swing score:** the unrounded forecast (as drafted).
2. **Swing threshold:** strictly above the training 2/3 quantile, pooled over the fold's training windows (as drafted).
   The realised swing share is reported per answer and quarter; an answer-quarter with < 5% swings is reported but
   excluded from pooled means (§4.1).
3. **Calibration source:** the selection-pipeline inner slice, with both biases stated (as drafted, §5.1).
4. **Change:** the primary swing metric is the **within-athlete AUROC**, with athletes weighted equally and eligibility
   ≥ 5 swing and ≥ 5 non-swing targets per quarter and answer. The pooled AUROC becomes secondary. Primary contrast:
   within-athlete AUROC(V2) − AUROC(7-day SD), paired athlete bootstrap; robust = CI excludes 0 and ≥ 3/4 quarters agree.
   Eligible-athlete counts are reported (§4.3).
5. **Calibration interval:** stated exactly as unrounded forecast ± the conformal quantile of the absolute residuals
   (per answer), with coverage judged against the observed answer (§5.2).

## 10. Relation to earlier results

These quarters were used across V2's 14 scored configurations, so all numbers here are **development estimates** of the
locked model. Nothing here changes V2-INC, its FINAL pin, or any earlier verdict.

## 11. Amendments

None.
