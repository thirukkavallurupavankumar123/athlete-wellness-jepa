# Table 5 derivation

Every cell is computed at full precision and rounded once in `paper/table5/build_table5.py`. Answers are indexed k = 0..6 in the order readiness, fatigue, sleep_duration, sleep_quality, stress, soreness, mood.

## SoccerMon

SD_(k,q) = `FoldScaler.wellness_scale` of quarter q (`common.sm_fold(q)`, history 28, devdata date guard on; identical to the stage-RI history-14 folds): paper/table5/soccermon.py:40.

| q | readiness | fatigue | sleep_duration | sleep_quality | stress | soreness | mood |
|---|---|---|---|---|---|---|---|
| 2020-Q4 | 1.465564364261493 | 0.6240713738403089 | 1.0012497686523858 | 0.7188517556900809 | 0.641258561493733 | 0.7265968781467977 | 0.5974723333287679 |
| 2021-Q1 | 1.418404241602592 | 0.6176503346336689 | 1.0055251576173805 | 0.7149848144571923 | 0.6323173575265314 | 0.7226037382258529 | 0.602095182036776 |
| 2021-Q2 | 1.3856466497732693 | 0.6123122668421466 | 0.9816777940499609 | 0.7152696355605472 | 0.6319110285850407 | 0.7319970594601044 | 0.6116333211020119 |
| 2021-Q3 | 1.403034779625663 | 0.6102292044838893 | 0.9526043442914993 | 0.709314778931646 | 0.6292410988283897 | 0.7301684783518063 | 0.6125879690578314 |

| Cell (block, column) | Source file and key | SD | Formula | Script line |
|---|---|---|---|---|
| MAE, 7-day median, answer k | `paper/results/supp_baselines/results.json` results.soccermon.scores.med7.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) | paper/table5/soccermon.py:69; paper/table5/build_table5.py:54 |
| MAE, V2, answer k | `paper/results/supp_baselines/results.json` results.soccermon.scores.V2.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) | paper/table5/soccermon.py:69; paper/table5/build_table5.py:54 |
| MAE, BPB (in V2 - BPB), answer k | `paper/results/supp_baselines/results.json` results.soccermon.scores.BPB.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) | paper/table5/soccermon.py:69; paper/table5/build_table5.py:54 |
| MAE, EN (in V2 - EN), answer k | `paper/results/supp_baselines/results.json` results.soccermon.scores.EN.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) | paper/table5/soccermon.py:69; paper/table5/build_table5.py:54 |
| MAE, wellness-only (in V2 - wellness-only), answer k | `paper/results/supp_baselines/results.json` results.soccermon.scores.WO.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) | paper/table5/soccermon.py:69; paper/table5/build_table5.py:54 |
| RMSE, 7-day median, answer k | `v2/results/ri/results.json` quarters.<q>.arms.median.secondary_per_variable[k] | SD_(k,q) | mean_q(secondary_per_variable × SD_(k,q)) | paper/table5/soccermon.py:75; paper/table5/build_table5.py:57 |
| RMSE, V2, answer k | `v2/results/ri/results.json` quarters.<q>.arms.D0.secondary_per_variable[k] | SD_(k,q) | mean_q(secondary_per_variable × SD_(k,q)) | paper/table5/soccermon.py:75; paper/table5/build_table5.py:57 |
| differences, answer k | the two cells above | — | V2 − comparator | paper/table5/build_table5.py:66 |
| MAE relative change, answer k | results.soccermon.scores.{V2,med7}.per_answer[k] | none | 100 × (V2/med7 − 1) | paper/table5/build_table5.py:67 |
| MAE relative change, composite | results.soccermon.scores.{V2,med7}.primary_mean | none | 100 × (V2/med7 − 1) | paper/table5/build_table5.py:79 |
| RMSE relative change, composite | `v2/results/ri/results.json` mean_over_quarters.{D0,median}.secondary | none | 100 × (D0/median − 1) | paper/table5/build_table5.py:83 |

## PMData (fold A, rule R1; re-run under DECISIONS 8)

No SD is used: errors are computed in raw units from re-run forecasts (`paper/table5/pmdata_points.json` points.<arm>). Forecasts were reproduced within the gates of `REPRODUCTION.md`.

| Cell | Source | SD | Formula | Script line |
|---|---|---|---|---|
| MAE, any arm, answer k | pmdata_points.json points.<arm>.mae_points[k] | none | mean over participants of the per-participant mean of abs(round(p) − y) over all fold-A windows; seeds averaged | paper/table5/pm_tab.py:46; paper/table5/pm_tab.py:49 |
| RMSE, any arm, answer k | pmdata_points.json points.<arm>.rmse_points[k] | none | mean over participants of sqrt(mean (p − y)²); seeds averaged | paper/table5/pm_tab.py:50 |
| differences | the cells above | — | V2 − comparator | paper/table5/build_table5.py:66 |
| MAE relative change, answer k | points.{V2,median}.std_per_answer[k] (pinned standardised scoring) | fold SDs (pinned `score.std_errors`) | 100 × (V2/median − 1) | paper/table5/pm_tab.py:60; paper/table5/build_table5.py:67 |
| relative change, composites | points.{V2,median}.std_primary / std_secondary | fold SDs | 100 × (V2/median − 1) | paper/table5/build_table5.py:79 |

Arms: V2 = M0 (pinned `recipe.fit_v1_final`, history 14); 7-day median = pinned `score.baselines`; BPB = pinned `tabular.bpb`; EN = pinned `tabular.en_answer`; wellness-only = pinned `ablation.wellness_only`.
