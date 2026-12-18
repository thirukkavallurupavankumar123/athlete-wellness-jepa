# V2 protocol XTEAM: cross-team check of the final V2

**Status:** written and committed **before** any XTEAM code or fit; its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Pre-registers the cross-team check of DECISIONS 14, the descriptive question
of DECISIONS 15 and the confirmatory question of DECISIONS 16. Changes only as logged amendments (§12), made before
running. **No selection happens in XTEAM;** every arm and setting is fixed by earlier protocols.

## 1. Question

Does the locked final V2 (V2-INC, `v2/protocols/FINAL.md`) keep its advantage when it is trained on **one team's
athletes only** and scored on the **other team's athletes**, i.e. on people it has never seen?

## 2. Folds

- **Teams:** Team A and Team B, from the athlete identifier prefix. Every athlete belongs to exactly one team.
- **Directions:** A→B (train on Team A, score Team B) and B→A (train on Team B, score Team A).
- **Quarters:** the four rolling quarters 2020-Q4..2021-Q3 with the usual chronological split (training side ≤ S−8,
  7-day purge, inner slice S−49..S−8, inner fit ≤ S−57).
- **Team-quarter fold** (8 in total: 2 directions × 4 quarters), for training team X and target team Y:
  - **training side, inner fit, inner slice:** the usual windows restricted to team X athletes;
  - **normalizer:** a `FoldScaler` fitted on team X's training-side calendar rows only (team Y rows never enter it);
  - **evaluation:** the usual evaluation-block windows of team Y athletes only (keys = the stage-T evaluation keys of
    team Y in that quarter);
  - **answer grids and metric SDs:** from team X's training side (the only training-side information the model has);
  - inputs of team Y windows (their own history u−H..u−1, flags, gaps) are standardized with team X's normalizer;
    the 7-day mean's fallback (athlete training mean, else population mean) uses team X's normalizer, so for team Y it
    is the team X population mean. Team Y targets are never used for fitting, selection, normalization or grids.
- Approximate sizes (training windows / athletes; evaluation windows / athletes), from the stage-T folds:
  Team A trains on 2,650–7,270 windows (23–26 athletes), Team B on 2,022–4,293 (13–19); Team B is scored on 569–918
  windows (12–21 athletes), Team A on 1,381–1,912 (23–26).

## 3. Arms (all fixed by earlier protocols; H, recipe and readout exactly as defined there)

| Arm | Definition | Role |
|---|---|---|
| **V2-INC** | FINAL.md (T-14, V1 JEPA + 0.3 aux, D0 readout, rounded) | final V2 |
| **V1 final** | T-7, same recipe at H = 7 (bit-identical to R0 V1 final, stage-T fidelity gate), D0, rounded | comparator |
| **7-day median** | stage DC C3, rounded | comparator |
| 7-day mean | rounded / unrounded | reported |
| **N** | T-28 + B2 (DECISIONS 16; `T.md`, `B.md`: per-day personal-baseline deviations clipped to ±5, Linear 10→64 without bias, zero-initialised), D0, rounded | decision 16 |
| T-28 | stage-T arm T-28, D0, rounded | decision 15 |
| L2 | stage-L supervised-only (forecast-head MSE, no JEPA terms, no EMA update; probe and readout on L3), D0, rounded | descriptive |
| S1 | stage-S spec front end, D0, rounded | descriptive |

- Every trained arm: seeds 0, 1, 2 (each scored separately, metrics averaged; predictions never averaged); readout
  seed 0; epochs by the V1 procedure on team X's inner slice; refit on team X's whole training side.
- **"V2-T14" in DECISIONS 16** is read as V2-INC (the same T-14 encoders with the D0 readout; decision 19 adds only the
  rounding), so N − V2-T14 is scored as **N − V2-INC** in the decision-19 frame. Recorded here before running.
- **Fits:** 6 trained arms × 8 folds × 3 seeds = **144**. No XTEAM fit counts toward the 15-configuration cap (no
  arm is new and nothing is selected; DECISIONS 14, 16).

## 4. Frame (DECISIONS 19)

- **Primary:** equal-athlete standardized MAE of rounded predictions (team X grids and SDs).
- **Secondary:** equal-athlete standardized RMSE of unrounded predictions.
- Paired whole-athlete bootstrap, 2,000 draws, seed 1729. **Pooled CI:** one multiplicity matrix over the union of
  evaluated athletes (all athletes of both teams); per draw, each fold's multiplicity-weighted equal-athlete mean of
  the athlete Δ; the statistic is the **unweighted mean of the 8 fold means** (equal to the mean of the two direction
  means). Each athlete is evaluated in one direction only (as a member of team Y).
- "Representation-level" = the pooled CI excludes 0 in the same direction on both metrics.

## 5. Pre-registered confirmatory contrasts (primary metric)

| # | Contrast | Robust rule |
|---|---|---|
| X1 | **V2-INC − V1 final** | pooled 95% CI excludes 0 **and** Δ̂ < 0 in **≥ 6 of 8** team-quarter folds |
| X2 | **V2-INC − 7-day median** | pooled 95% CI excludes 0 **and** Δ̂ < 0 in **≥ 6 of 8** team-quarter folds |
| X3 | **N − V2-INC** (DECISIONS 16) | Δ̂ < 0 in **both directions** (direction Δ = mean of its 4 fold means) **and** the pooled 95% CI excludes 0 |

- X1 and X2 are the cross-team check of the final V2 (DECISIONS 14). Each is answered on its own; no multiplicity
  adjustment across X1–X3 (stated in the report).
- X3 is reported as **weaker evidence** (the cross-team dates overlap the four development quarters on which T-28 and B2
  were already seen) and **does not change the final model** (FINAL.md is locked).
- For each, the secondary-metric version is reported beside it (descriptive), with the representation-level label.
- If X1 or X2 is not robust, the report states that the advantage does not carry across teams; nothing is changed.

## 6. Descriptive (pre-registered, cannot change anything)

- **D15: T-28 − V2-INC** (DECISIONS 15), both metrics.
- **L2 − L0** (= L2 − V2-INC; the "JEPA value", positive = JEPA helps), both metrics.
- **S1 − V2-INC**, both metrics.
- Also: V2-INC − 7-day mean; V1 final − 7-day median; N − T-28 (the B2 part of N); the secondary versions of X1–X3.
- For every contrast: per-fold Δ with its CI, per-direction mean Δ, mean over the 8 folds, pooled CI, folds with
  Δ < 0, representation-level.
- **Transfer cost of V2-INC and V1 final:** on the same team-Y evaluation windows, the cross-team score minus the score
  of the standard (both-teams) stage-T fit of that quarter (T-14 / T-7 predictions restricted to team Y, rescored with
  the cross-team fold's grids and SDs); per fold, per direction and pooled, with CIs. Descriptive only.
- Scores of every arm per fold, per direction and pooled (seed means and per seed); per-target primary and secondary;
  athlete-bias share of MSE; within-athlete prediction SD ratio; swing vs stable (the three stage-T rules); selected
  encoder epochs, readout stops, blend weights.

## 7. Checks (before any team fit)

1. **Data invariants** for all 8 folds: training-side, inner-fit and inner-slice windows are all team X; evaluation
   windows are all team Y; the evaluation keys equal the stage-T evaluation keys of team Y; the normalizer equals one
   fitted directly on team X's training-side calendar rows; no date ≥ 2021-10-01; the inner slice and purge dates are
   those of the standard fold.
2. **Transparency:** the XTEAM fold builder with "both teams" (no restriction) reproduces the standard 2020-Q4 fold
   exactly (windows, masks, normalizer), and the XTEAM fitting path on it reproduces the cached stage-T T-14 fit
   (2020-Q4, seed 0) bit-for-bit (predictions, selection fields, encoder history).
3. FINAL.md code pin: the SHA-256 of the locked files match.
4. Unit tests (§10).

**If any check fails: STOP**, report, change nothing. Also STOP on a non-finite loss, any guard denial, or a fold with
no training athlete with an inner-slice window.

## 8. Outputs and privacy

- Fit caches: `v2/_work/xteam/` (git-ignored). Per-window predictions and athlete-level values are never committed.
- `v2/results/xteam/`: `REPORT.md`, `results.json`, `run_log.txt`, `precheck.json`; aggregates only, no athlete IDs
  (athlete counts per fold are reported).

## 9. Compute

144 fits at about 1–5 minutes each (team training sides are 30–60% of the standard ones; T-28 arms are slowest) on 4
workers: roughly 1.5–3 hours, plus the transparency check fit.

## 10. Code (after this protocol is pinned and reviewed)

- `v2/xteam/folds.py`: `team_fold(day, quarter, train_team, eval_team, history)` → FoldData built through
  `v2.data` (devdata loader and `guard_dates` unchanged), with the team restrictions and team-X normalizer of §2;
  `both` = no restriction.
- `v2/xteam/run_xteam.py`: §7 checks, the 144 fits (each arm through its existing code path: `recipe.fit_v1_final` with
  the arm's history, baseline, objective, layer or front), §4–§6 analysis and report, using `v2.stage_ri.frame` and
  `v2.stage_t.stats` (the 6/8 and 2-direction rules implemented and unit-tested).
- Unit tests: team restriction and normalizer on synthetic and real data; `both` transparency; robust rules X1–X3 on
  hand-made inputs (including boundary cases 5/8, 6/8 and one direction ≥ 0); pooled statistic = mean of the two
  direction means; no athlete IDs in outputs.
- Before the run: all `v2/tests` pass; `scripts/cloud_check.py` PASS; a mechanics-only smoke run (3 epochs, 2020-Q4,
  both directions, seed 0, every arm, scratch folder, not scored) with 0 guard denials. **Then stop for review before
  the full run** (user instruction).

## 11. Limitations fixed in advance

- Two teams only; each direction has a small number of evaluated athletes (12–26 per fold), so CIs are wide and Team B
  as a training team has 13–19 athletes.
- The cross-team folds use the same dates as the development quarters, on which every arm was developed; X1–X3 test
  transfer across athletes, not across time. X3 is weaker evidence (DECISIONS 16).
- Answer grids and SDs come from the training team; a target-team answer outside the training-team range is clipped.
- The 7-day mean fallback for team Y uses team X's population mean (rarely needed: eligibility requires a wellness day in
  u−7..u−1, but a single target can still be missing in all seven days).

## 12. Amendments

Logged 2026-12-06 on the user's approval of FINAL.md and XTEAM.md, **before any XTEAM code or fit**:

- **X-a (decision 16).** "V2-T14" in DECISIONS 16 = V2-INC in the decision-19 frame. X3 = **N − V2-INC** (primary,
  rounded); the 2-fold rule of DECISIONS 16 is applied **per direction** (direction Δ = mean of its 4 fold means; both
  directions < 0) together with the pooled CI over the 8 folds (as §5).
- **X-b (grids and SDs).** Metric SDs and answer grids come from the training team (as §2). **Added pre-fit check
  (§7):** for every quarter, the answer grids derived from Team A's and Team B's training sides must be **identical**
  for all 7 targets (the six integer scales and sleep_duration on the 1/12-hour grid). **If not: STOP and report**
  before any fit.
- **X-c (multiplicity).** X1–X3 are reported **unadjusted**, as pre-registered, and the report states this. One added
  line gives the **Holm-adjusted** outcomes (family X1–X3, α = 0.05) using, for each contrast, the smallest two-sided
  level at which its pooled bootstrap percentile CI excludes 0 (the bootstrap p-value, 2 × min(share of draws ≥ 0,
  share ≤ 0)); the fold-agreement / direction parts of each rule are unchanged. Descriptive only; the pre-registered
  labels stand.
- **X-d (scored-team baselines and inputs).** The scored team's 7-day mean and 7-day median (and therefore the 7-day
  mean used by the D0 blend) use the **V1 fallback order**: (1) the athlete's own observed values in u−7..u−1;
  (2) else the **scored athlete's own mean** over their calendar rows dated **≤ the fold's training end (S−8)**, the
  same pre-evaluation-block period that defines V1's "athlete training mean"; (3) else the **training team's**
  population mean. This replaces the §2 / §11 sentence that the fallback is the training team's population mean.
  **Model inputs** (values, personal-baseline features) are standardized with the **training team's normalizer**
  (unchanged). Implementation: the evaluation windows are built with the training team's normalizer whose per-athlete
  means are those of the scored athletes (rows ≤ S−8); the transparency check (§7.2) is unaffected (both teams → the
  standard scaler).

Logged 2026-12-06 after the X-b pre-fit check failed (`v2/results/xteam/precheck.json`, commit `270070c`: sleep_duration
training-side range differs between the teams in all four quarters; the other six grids are identical), **before any
XTEAM fit**, on the user's decision:

- **X-e (answer grids).** All XTEAM arms are rounded with the **standard fold's answer grids**: per quarter, the grids of
  `v2.stage_ri.frame.answer_grids` on **both teams'** training-side answers (dated ≤ S−8, before the evaluation block).
  For sleep_duration this is the 1/12-hour grid over 2–12 h in 2020-Q4 and 1–12 h from 2021-Q1; the six integer scales
  are identical for both teams (checked). Reason: the grid is a property of the questionnaire, and this matches the
  scoring of every development stage; only range end-points of pre-evaluation answers are used (same spirit as X-d).
  **Metric SDs stay from the training team.** The X-b check is replaced by: the six integer-scale grids must be
  identical for both teams (STOP if not), and the grids used must equal the standard fold's grids.
- **Sensitivity (descriptive):** per arm and fold, the number of sleep_duration predictions that would round
  differently under the **training team's own grid**, and the resulting change of the primary score (training-team
  grid − standard grid) per arm, per fold and pooled.
