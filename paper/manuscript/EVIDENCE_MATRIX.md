# Evidence matrix (copy of the owner's planning doc, 8 Dec 2026)

Every major claim the manuscript may make, the result that supports it, the committed file it comes from, its three
labels (protocol timing · purpose · data relation), the literature it sits beside, and the allowed wording.
Δ = model − comparator in standardised MAE units; negative favours the model. Primary metric: equal-athlete
standardised MAE of rounded forecasts; secondary: unrounded RMSE. Values were checked by hand against the files on
paper-dev 34ad1e0, v2-dev and v3-dev; the code session's NUMBER_AUDIT.md re-checks each one by script.

**Numerical reporting rule (owner, 8 Dec 2026).** Every statistic is computed from full-precision committed values and
rounded once, at presentation. No statistic is derived from previously rounded values. Audit bc9f5e3 found two
violations in an earlier version of this matrix (A1 PMData percentage; E2 readiness CI upper limit); both are
corrected below.

dev = SoccerMon development quarters 2020-Q4..2021-Q3; BPB = best personal baseline chosen on the inner slice;
EN = Elastic Net; robust = CI excludes 0 and >= 3/4 quarters (SoccerMon) or >= 2/3 months and sign count >= 12/16
(PMData) agree.

## A. The comparator decides the conclusion

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| A1 | The deep model beats the 7-day median on both datasets | SoccerMon V2 0.4722 vs 0.4930 (−4.2%); Δ −0.0208 [−0.0290, −0.0135], 4/4. PMData M0 0.5341 vs 0.5578 (−4.3%); Δ −0.0237 [−0.0356, −0.0123], 15/16, 3/3 | v2/results/ri/REPORT.md; paper/results/pmdata/REPORT.md C2 | SoccerMon: pinned · confirmatory stage contrast · dev reused. PMData: pinned · pre-specified · independent dataset, recipe refitted | "improved on the 7-day median by 4.2% on SoccerMon and 4.3% on PMData" |
| A2 | Against a tuned personal baseline, no difference is detectable | SoccerMon Δ +0.0042 [−0.0012, +0.0094]; PMData +0.0158 [−0.0023, +0.0354]; both inconclusive | paper/results/supp_baselines/REPORT.md S1 | pinned after freeze · pre-specified contrast, supplementary · SoccerMon: dev reused; PMData: independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused | "no detectable difference"; never "equivalent" |
| A3 | Longer or exponentially weighted personal averages close the gap | med28 0.4716, ewm14 0.4701, ewm7 0.4703 vs V2 0.4722 (SoccerMon); ewm14 0.5095 vs M0 0.5341 (PMData); BPB chose med7 in 2 of 49 answer-fold cells | supp REPORT, Scores, Inner-slice choices | descriptive | no CI-based claim for single members |
| A4 | EWM-14 had the lowest RMSE on both datasets | SoccerMon 0.7142 (V2 0.7204, EN 0.7174); PMData 0.7519 (M0 0.7723, EN 0.7668) | supp REPORT, Scores | descriptive | "lowest RMSE point estimate" |

## B. Model families

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| B1 | EN beat V2 on rounded MAE on SoccerMon | V2 − EN +0.0125 [+0.0058, +0.0185], 0/4 quarters favour V2, robust | supp S2 | pinned after freeze · pre-specified contrast, supplementary · dev reused | "robustly lower rounded MAE on SoccerMon" |
| B2 | EN advantage not shown on RMSE or on PMData | SoccerMon RMSE +0.0030 [−0.0054, +0.0115]; PMData MAE +0.0151 [−0.0002, +0.0318], RMSE +0.0056 [−0.0087, +0.0198] | supp S2 | as A2 | always state B1 and B2 together |
| B3 | LightGBM: no detectable difference; collapsed on PMData | SoccerMon +0.0067 [−0.0035, +0.0151]; PMData +0.0020 [−0.0230, +0.0270]; <= 2 rounds in 33 of 63 PMData fits | supp S3, LightGBM table | pinned after freeze · pre-specified contrast, supplementary · as A2 | not evidence about tree models generally |
| B4 | JEPA added no detectable benefit over a supervised twin | supervised-only − JEPA (L2 − L0) −0.0012 [−0.0036, +0.0011], 3/4 favour supervised; RMSE −0.0002 [−0.0017, +0.0014] | v2/results/l/REPORT.md; v2 DECISIONS 20 | pinned · pre-registered descriptive · dev reused | contrast also differs in readout layer |
| B5 | V3 had higher error than V2 on both metrics | +0.0107 [+0.0046, +0.0171], V3 better 1/4; RMSE +0.0216 [+0.0154, +0.0283], 0/4 | v3/DECISIONS.md row 9 (v3-dev) | pinned · confirmatory replacement contrast, exploratory design · dev reused | "V3 had higher error than V2 on both metrics, with confidence intervals excluding zero, and was not adopted"; committed verdict "not robust (comparator better)"; never "robustly"; no attribution to one component |
| B6 | History length helped V2 over V1 | V2 − V1 final −0.0048 [−0.0067, −0.0028], 4/4 | v2/results/ri/REPORT.md | pinned · descriptive · dev reused | supplement only |

## C. Inputs

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| C1 | Training load added information on SoccerMon | V2 − wellness-only −0.0075 [−0.0104, −0.0047], 4/4; RMSE −0.0087 [−0.0117, −0.0061] | supp S4 | pinned after freeze · pre-specified contrast, supplementary · dev reused | small in absolute size |
| C2 | No detectable effect of training load on PMData | +0.0026 [−0.0040, +0.0088], 5/11 | supp S4 | pinned after freeze · pre-specified contrast, supplementary · independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused | "no detectable difference" |
| C3 | Daily Fitbit summaries gave no reliable gain | M1 − M0 −0.0016 [−0.0053, +0.0017], 9/7, 1/3 months; gains above about 1% of M0's error excluded | pmdata REPORT C1; paper DECISIONS 3 | pinned · pre-specified · independent dataset | six features, 16 people |
| C4 | Readiness-0 sensitivity slightly favours M0 | +0.0043 [+0.0014, +0.0072], 5/11, not robust | pmdata REPORT A-R0 | pinned sensitivity | supplement |

## D. Generalisation and replication

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| D1 | The recipe replicated when refitted on an independent dataset | PMData M0 and M1 both beat the 7-day median robustly | pmdata REPORT | pinned · pre-specified · external replication by refitting | never "externally validated" |
| D2 | No advantage for athletes absent from training | cross-team V2 − median −0.0006 [−0.0101, +0.0085], 3/8 folds; PMData design B M0 − median −0.0048 [−0.0245, +0.0159] (descriptive) | v2 DECISIONS 22; pmdata REPORT design B | pinned · test of locked model / descriptive · unseen athletes | "no detectable advantage for unseen athletes"; X2 keeps its protocol verdict "not robust" in tables, but the text says "no detectable difference" (CI spans zero) |
| D3 | On 2021-Q4 V2 beat the 7-day median | −0.0544 [−0.0800, −0.0318] | v2/results/q4_local/run_20261207T043123Z/REPORT.md | pinned, run once · retrospective, descriptive · previously seen quarter (V0/V1) | supplement only; no BPB, EN or LightGBM in that run |
| D4 | Persistence is far worse than personal averages | PMData M0 − persistence −0.0964 [−0.1314, −0.0620] | pmdata REPORT D2 | descriptive | "persistence is a weak reference" |

## E. Error structure and uncertainty

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| E1 | Swings poorly anticipated by V2 and by a simple variability score | within-athlete AUROC 0.568 [0.554, 0.580] vs 0.569 [0.557, 0.581]; Δ −0.0011 [−0.0147, +0.0126], 2/4 | swing_cal REPORT (a) | pinned · pre-specified A1 · dev reused | "weakly above chance; no detectable difference" |
| E2 | Per-answer swing differences | readiness +0.084 [0.049, 0.116]; stress −0.071; mood −0.078 | swing_cal REPORT | descriptive, not pre-registered | supplement; no inference |
| E3 | Conformal intervals calibrated on average | 80%: 0.808 [0.778, 0.836]; 90%: 0.908 [0.889, 0.924] | swing_cal REPORT (b) | pinned · pre-specified label · dev reused | "calibrated on average" |
| E4 | Coverage uneven across athletes | 80%: min 0.53, p10 0.66, median 0.80, p90 0.92; 20.0% more than 10 points short (rule > 20%, label not met) | swing_cal REPORT (b) | as E3 | "a boundary case" |
| E5 | Interval widths in answer units | 80%: 0.97 (mood) to 2.10 (readiness); 90%: 1.66 to 2.98 | swing_cal REPORT per-answer tables | descriptive | sleep duration width is in hours |

## F. Process

| # | Claim | Evidence | Source | Allowed wording |
|---|---|---|---|---|
| F1 | Stages reproduced exactly | V2-INC per-seed identical (max diff 0.0); PMData M0 identical (1.1e-16) | supp REPORT; swing_cal REPORT | "reproduced to numerical identity" |
| F2 | Leakage test with positive control | 1,400/1,400 targets unchanged by future sentinels; positive control changed 200/200 per fold | supp REPORT Guards | describe the test; do not call the design "leak-free" |
| F3 | Configurations tried | V2: 14 of a 15-configuration cap; PMData: 2 learned + 3 baselines, 60 fits; supplementary: 78 V2 fits, 1,995 LightGBM trainings, 784 Elastic Net fits, 8 contrasts unadjusted | v2 DECISIONS 21; pmdata REPORT; supp REPORT | report every count |

## G. Table 5 (questionnaire units; DECISIONS row 8, verified 8 Dec)

Relative change everywhere: 100 × (model error / reference error − 1); negative = lower error (SoccerMon −4.2%,
PMData −4.3%). RMSE against the 7-day median is not against an RMSE-optimal reference: the median is not the optimal
point forecast under squared-error loss, so RMSE gains against it overstate gains against a squared-loss-optimal
baseline. Points differences are descriptive (no CIs, verdicts or ranking). Example: on SoccerMon's 1-5 items V2 differs
from the 7-day median by at most 0.032 points (fatigue); readiness by 0.050 points on 1-10.

## H. Missing data (DECISIONS row 9 audit, paper/audit/MISSING_DATA.md, commit b631cd1; descriptive)

Categories per answer and calendar row: valid; invalid (non-blank, outside the validity rule); item missing (report
that day, answer blank); no report. Denominators: all calendar rows, or report days.

| # | Claim | Evidence | Source | Labels | Allowed wording |
|---|---|---|---|---|---|
| H1 | SoccerMon development calendar | 50 athletes; 23,076 athlete-days (first record to 2021-09-30); 15,072 report days (65.3%); 8,004 days without a report (34.7%); 14,998 complete days (99.5% of report days); item missing 9-24 per answer (<= 0.2% of report days); invalid 0; 14,605 eligible targets; 9,733 evaluation windows | MISSING_DATA.md; T1 | pinned after freeze · descriptive · same data | "about one day in three had no report; when a report was made, answers were almost always complete" |
| H2 | SoccerMon per quarter | report days 56.0% (2020-Q4), 69.9% (2021-Q1), 61.6% (2021-Q2), 64.9% (2021-Q3) of calendar rows | MISSING_DATA.md | as H1 | descriptive |
| H3 | PMData calendar, rule R1 | 16 participants; 2,299 participant-days; 1,724 report days (75.0%); 575 without a report (25.0%); 1,651 complete days (95.8% of report days); readiness invalid 71 (4.1% of report days; all are reports of 0); other answers invalid 0-3; item missing 0; 1,546 eligible targets; 995 fold-A evaluation windows | MISSING_DATA.md; T1 | as H1 | "readiness reports of 0 were treated as missing (rule R1); a sensitivity analysis kept them (R0)" |
| H4 | PMData rule R0 | complete days 1,720; readiness invalid 0 | MISSING_DATA.md | as H1 | sensitivity only |

Whole-release counts (17,008 days with any wellness answer, 16,931 complete days; synth/docs/DATA_AUDIT.md) use a
different date range and counting unit and are not quoted. SoccerMon's paper reports 17,002 wellness reports, a third
counting unit.
