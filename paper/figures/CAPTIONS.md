# Figure captions (supplied separately from the artwork)

Each figure file carries no title and no footnote. Each caption gives a brief title, a description, every abbreviation used in
the artwork, and the label key. All numbers in the artwork come from committed results (see `INDEX.md`, `registry.json`).
The artwork uses one typeface (Courier 10 Pitch, an approved Courier family; see `REPRODUCE.md`) at 7 pt at the final width:
175 mm for every figure.

Common definitions (all figures):

- **SD units**: each answer's absolute (or squared) error is divided by that answer's frozen training-period standard deviation.
  The result is averaged within each athlete (participant), athletes are weighted equally, and the seven answers are averaged.
- **Rounded MAE** (primary metric): the forecast is first rounded to the nearest valid answer value, then the mean absolute
  error is taken in SD units.
- **RMSE** (secondary metric): root mean squared error in SD units, without rounding.
- **Seeds**: learned models are fitted with seeds 0, 1 and 2. Each fit is scored separately and the scores are averaged;
  predictions are never averaged.
- **95% CI**: unadjusted, paired whole-athlete (participant) bootstrap, 2,000 draws, seed 1729. 95% CIs are committed
  for contrasts, not for absolute scores.
- **Inconclusive** means no detectable difference; it does not mean the methods are equivalent.

---

## Figure 1

**Title.** Study design and data counts.

**Description.**

- **a**, SoccerMon development folds: four rolling evaluation quarters, 2020-Q4 to 2021-Q3.
  - Each fold trains on all earlier days from 2020-01-01.
  - The last 42 days of the training side form the inner slice. Hyperparameters, epochs and readout settings are
    selected on it, after fitting on the inner fit, which ends 7 days before the inner slice (the unshaded gap).
  - A 7-day purge separates the training side from the evaluation quarter.
  - After selection, every model is refit on the whole training side with the chosen settings. The evaluation quarter
    is used for scoring only.
  - Not drawn: the cross-team check uses the same quarters, training on one team and evaluating on the other
    (A->B and B->A).
- **b**, PMData design A, an external replication by refitting:
  - monthly folds (January, February and March 2020), each training on all earlier days of the study period (from
    2019-11-01);
  - a 21-day inner slice whose inner fit ends 7 days before it (the unshaded gap);
  - a 7-day purge before the evaluation month.
  - Not drawn: design B (leave-participants-out, 4 groups × 4 participants; descriptive).
  - The SoccerMon 2021-Q4 retrospective scoring is also not drawn. It is a previously seen quarter, scored
    descriptively.
- **c**, aggregate counts from the descriptive missing-data audit (paper DECISIONS row 9; `paper/audit/MISSING_DATA.md`).
  - SoccerMon: the development calendar up to 2021-09-30, 50 athletes, under the frozen SoccerMon validity rule.
  - PMData: the study calendar 2019-11-01 to 2020-03-31, 16 participants, under validity rule R1.
  - The evaluation windows equal the committed results: SoccerMon, the sum over the four quarters; PMData, fold A
    under rule R1.

**Abbreviations and label key.**

- person-days: calendar rows (athlete-days or participant-days) built by the pinned loaders.
- report days: days with a wellness report.
- complete days: days with all seven answers valid.
- eligible targets: days that can be forecast under the committed window rules.
- eval. windows: evaluation windows.
- R1: the PMData validity rule that treats a readiness answer of 0, and 0 on a 1-5 scale, as invalid.
- Inner fit: the fitting part of the training side, used only for selection.
- Inner slice (selection): the selection data.
- Evaluation (scoring): the scoring data.
- Purge: the excluded days between the training side and evaluation.

## Figure 2

**Title.** Forecast error of every method on both datasets and both metrics.

**Description.**

- **a**, SoccerMon, rounded MAE. **b**, SoccerMon, RMSE. Each is the mean over the four evaluation quarters.
- **c**, PMData, rounded MAE. **d**, PMData, RMSE. Each is fold A under rule R1, pooled over the three months.
- Open diamonds are seed means. Small dots are individual seeds: three per learned model. Deterministic methods (the
  7-day median and mean, persistence, BPB and Elastic Net) have one value.
- The panels show absolute scores, which carry no committed CIs. Contrasts with 95% CIs are in Figure 4.

**Abbreviations.**

- V2-INC: the locked final V2 model. V1 final: the frozen V1 recipe. V3: the complete V2 specification architecture
  trained end to end.
- M0 (V2 recipe): the V2 recipe refitted on PMData. M1 (+Fitbit): M0 plus six daily Fitbit summaries.
- 7-day median / 7-day mean: the athlete's own answers over the preceding seven days.
- Persistence: the last observed answer within the preceding seven calendar days. The fallback when no valid answer is
  available is the athlete's training mean, or the population training mean if the athlete has none.
- BPB: best personal baseline. Per answer and fold, the personal-baseline member (rolling median or EWM) with the lowest
  inner-slice rounded MAE.
- Elastic Net: squared-loss linear model.
- LightGBM: gradient-boosted trees.
- Wellness-only: V2 with wellness inputs only.
- RMSE: root mean squared error. MAE: mean absolute error. SD: standard deviation.

## Figure 3

**Title.** Personal-baseline forecasts by window length and half-life.

**Description.**

- Descriptive, supplementary (pinned after freeze). Each dataset and metric has one pair of axes:
  - the left axis of a pair shows the rolling median of the athlete's own answers against the window (3, 7, 14 or 28 days);
  - the right axis shows the EWM against the half-life (3, 7 or 14 days).
  - Both axes of a pair share one error scale.
- **a**, SoccerMon, rounded MAE. **b**, PMData, rounded MAE. **c**, SoccerMon, RMSE. **d**, PMData, RMSE.
- SoccerMon values are means over the four evaluation quarters. PMData values are fold A under rule R1, pooled.
- Horizontal reference lines on each axis of a pair:
  - V2 (SoccerMon: V2-INC; PMData: M0), the seed mean;
  - Elastic Net;
  - BPB.
- The members are deterministic.

**Abbreviations.**

- EWM: exponentially weighted mean.
- V2 / M0: the V2 model on SoccerMon and its refitted recipe on PMData.
- BPB: best personal baseline (the inner-slice-selected member per answer and fold).
- RMSE: root mean squared error. MAE: mean absolute error. SD: standard deviation.

## Figure 4

**Title.** Pre-specified and supplementary contrasts with their protocol verdicts.

**Description.**

- Each row is a difference, first-named method minus second, in SD units. Negative values mean lower error for the
  first-named method.
- Filled circles: rounded MAE (primary). Open squares: RMSE (secondary). Bars: unadjusted 95% CIs.
- The verdict marker shows the committed protocol verdict of the primary metric. The direction is read from the estimate;
  for example, V3 − V2 final is "not robust (comparator better)" and supplementary S2 on SoccerMon is "robust:
  comparator better". Secondary-metric contrasts carry no verdict.
- The numbers are given in Table 4.
- Notes:
  - X2 keeps its protocol verdict "not robust". Its primary CI spans zero, so there is no detectable difference.
  - PMData C1 under rule R0 (sensitivity) is "favourable to second, not robust".
- The bottom axis (SWING_CAL A1) is a difference in within-athlete swing AUROC, V2 minus the SD7 score, on its own scale.
- Rows are grouped by study stage. The supplementary contrasts (S1-S4, pinned after freeze) are shown separately for
  SoccerMon and PMData.

**Verdict markers.**

- filled circle = robust (in the direction of the estimate);
- X = not robust;
- open circle = inconclusive (no detectable difference);
- dash = descriptive (pre-registered without a verdict).

**Label key** (protocol timing · purpose · data relation):

- B: pinned before run. F: pinned after freeze.
- P: pre-specified contrast. Ps: pre-specified contrast (sensitivity). Pr: pre-specified contrast (pre-registered; no
  promotion). PS: pre-specified contrast, supplementary.
- D: development quarters reused. U: unseen athletes. I: independent dataset, recipe refitted. I*: independent dataset
  relative to SoccerMon, recipe refitted, previously evaluated fold A reused.

**Abbreviations.**

- RI: V2 confirmatory stage. L: V2 stage L.
- L2 − L0: supervised-only model minus the JEPA model (L0 = V2-INC).
- XTEAM: cross-team check (train on one team, evaluate on the other; A->B and B->A).
- X1-X3: cross-team contrasts.
- N: the near-miss candidate of v2 DECISIONS 16. It is the stage-T arm T-28 (28-day history) with the stage-B B2 input
  path (per-day personal-baseline deviations).
- V2-INC: the locked final V2 model. V2 final: V2-INC as V3's comparator. V1 final: the frozen V1 recipe. V3: the
  complete V2 specification architecture trained end to end.
- PMData C1-C3: pre-specified PMData contrasts, fold A.
- M0: the V2 recipe refitted on PMData. M1: M0 plus Fitbit summaries.
- R1 / R0: PMData validity rules. Under R1 a readiness answer of 0 is invalid; under R0 it is valid (sensitivity).
- S1-S4: supplementary contrasts. BPB: best personal baseline.
- SWING_CAL: the swing-flagging and calibration study.
- A1: its pre-specified contrast.
- SD7: the athlete's 7-day standard deviation, used as a variability score.
- AUROC: area under the receiver operating characteristic curve.
- JEPA: joint-embedding predictive architecture.
- MAE: mean absolute error. RMSE: root mean squared error. SD: standard deviation.

## Figure 5

**Title.** Error on swing days, swing anticipation and interval coverage (SoccerMon development quarters).

**Description.**

- **a**, rounded MAE by deviation tercile (stage L, rule 2), mean over the four quarters.
  - Deviation is |answer − athlete's 7-day median|. Per answer, the tercile thresholds come from the training side.
  - Stable is at most the 1/3 quantile; big swing is above the 2/3 quantile.
- **b**, within-athlete swing AUROC (SWING_CAL part a), V2 against the SD7 score.
  - A swing is a deviation strictly above the 2/3 quantile of the training windows.
  - Per answer, each value is the mean over the quarters that met the inclusion rule. The per-answer intervals are
    descriptive only (not pre-registered; no inference).
  - "Not estimable": in every quarter, soreness had fewer than 5% swings, so no quarter was included.
  - The pooled row shows the pre-specified scores with 95% CIs (their difference is A1 in Figure 4).
  - The dotted line is chance (0.5).
- **c**, coverage of split-conformal forecast intervals at the nominal 80% and 90% levels (SWING_CAL part b).
  - Box: per-athlete coverage across all answers, 25th to 75th percentile, with the median line (50 athletes with at
    least 10 windows).
  - Whiskers: 10th to 90th percentile. Triangle: minimum.
  - Diamond: window-level coverage with its 95% CI.
  - Dashed line: nominal level.

**Abbreviations.**

- V2-INC: the locked final V2 model. V1 final: the frozen V1 recipe.
- 7-day median / 7-day mean: the athlete's own answers over the preceding seven days.
- V2 (panel b): V2-INC's predicted |forecast − 7-day median|.
- SD7 score: the athlete's 7-day standard deviation.
- AUROC: area under the receiver operating characteristic curve.
- SWING_CAL: the swing-flagging and calibration study.
- MAE: mean absolute error. SD: standard deviation.

## Supplementary Figure S1

**Title.** Contrasts by evaluation unit (quarter, cross-team fold or month).

**Description.**

- Per evaluation unit: the primary-metric (rounded MAE) difference, first-named method minus second, in SD units, with a
  its committed per-unit 95% CI.
- Rows:
  1. stage RI, stage L and the V3 rule (SoccerMon quarters);
  2. cross-team contrasts X1-X3 (folds);
  3. PMData C1-C3 under rule R1 (months of fold A);
  4. PMData C1-C3 under rule R0 (sensitivity);
  5. supplementary S1-S4 on SoccerMon;
  6. supplementary S1-S4 on PMData.
- Panels in a row share the x-axis limits. The pooled estimates and verdicts are in Figure 4 and Table 4.

**Abbreviations.**

- As in Figure 4.
- A->B / B->A: train on team A and evaluate on team B, or the reverse, within the named quarter.
- Jan, Feb, Mar: PMData fold A months, 2020.

## Supplementary Figure S2

**Title.** Error against length of training history (SoccerMon).

**Description.**

- Descriptive, supplementary (pinned after freeze); no CIs and no verdict.
- Training targets are restricted to the most recent 25, 50, 75 or 100% of each quarter's training days. The evaluation
  windows stay the same.
- This shortens the span of past days. It does not add athletes and is not a test of more data.
- **a**, rounded MAE. **b**, RMSE. Values are seed means per evaluation quarter.
- Colour identifies the quarter (labelled at the line ends). Solid lines with circles: V2. Dashed lines with squares:
  LightGBM.

**Abbreviations.**

- V2: V2-INC, the locked final V2 model.
- LightGBM: gradient-boosted trees (L1 loss).
- RMSE: root mean squared error. MAE: mean absolute error. SD: standard deviation.
