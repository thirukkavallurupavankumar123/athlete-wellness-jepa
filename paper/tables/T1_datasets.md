# Table T1. Datasets

| Item | SoccerMon | PMData |
|---|---|---|
| Participants | 50 (27 team A, 23 team B); evaluation athletes per quarter 2020-Q4 35, 2021-Q1 41, 2021-Q2 42, 2021-Q3 47; union 50 | 16 |
| Period | training from 2020-01-01; development data ≤ 2021-09-30; evaluation quarters 2020-Q4..2021-Q3 | 2019-11-01..2020-03-31; fold A evaluation months Jan, Feb, Mar 2020 |
| Calendar rows (person-days)ᵃ | 23,076 athlete-days (first evidence .. 2021-09-30) | 2,299 participant-days (first record .. 2020-03-31) |
| Wellness report daysᵇ | 15,072 (65.3% of calendar rows) | 1,724 (75.0% of calendar rows) |
| Complete days (all seven answers valid) | 14,998 (99.5% of report days) | 1,651 (95.8% of report days) under R1; 1,720 under R0 (readiness 0 valid) |
| Eligible targets / evaluation windows | 14,605 eligible; evaluation windows 2020-Q4 1,950, 2021-Q1 2,556, 2021-Q2 2,397, 2021-Q3 2,830 (sum 9,733) | 1,546 eligible (rule R1); fold A evaluation 995 |
| Readiness: valid / invalid / item missing / no reportᶜ | 15,061 / 0 / 11 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,653 / 71 / 0 / 575; item missing 0.0%, invalid 4.1% of report days (R1: the 71 invalid values are reports of 0; R0: 0 invalid) |
| Fatigue: valid / invalid / item missing / no reportᶜ | 15,056 / 0 / 16 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,722 / 2 / 0 / 575; item missing 0.0%, invalid 0.1% of report days |
| Sleep duration: valid / invalid / item missing / no reportᶜ | 15,048 / 0 / 24 / 8,004; item missing 0.2%, invalid 0.0% of report days | 1,724 / 0 / 0 / 575; item missing 0.0%, invalid 0.0% of report days |
| Sleep quality: valid / invalid / item missing / no reportᶜ | 15,058 / 0 / 14 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,722 / 2 / 0 / 575; item missing 0.0%, invalid 0.1% of report days |
| Stress: valid / invalid / item missing / no reportᶜ | 15,061 / 0 / 11 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,721 / 3 / 0 / 575; item missing 0.0%, invalid 0.2% of report days |
| Soreness: valid / invalid / item missing / no reportᶜ | 15,063 / 0 / 9 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,722 / 2 / 0 / 575; item missing 0.0%, invalid 0.1% of report days |
| Mood: valid / invalid / item missing / no reportᶜ | 15,063 / 0 / 9 / 8,004; item missing 0.1%, invalid 0.0% of report days | 1,721 / 3 / 0 / 575; item missing 0.0%, invalid 0.2% of report days |
| Scales and units | readiness 1–10; fatigue, sleep quality, stress, soreness, mood 1–5; sleep duration hours (answer grid 1/12 h) | readiness 0–10 (0 = missing under R1); other ratings 1–5; sleep duration whole hours |

Counts from the descriptive missing-data audit (`paper/audit/MISSING_DATA.md`, `missing_data.csv`; paper DECISIONS row 9); development period only for SoccerMon (≤ 2021-09-30). Whole-release counts are not used.
ᵃ Calendar rows: one row per athlete (participant) per day from the first record to the end of the data, as built by the pinned loaders; the denominator of "% of calendar rows".
ᵇ Report day: SoccerMon, a day with at least one non-blank wellness answer; PMData, a date with a wellness report (the last report kept when there are several). The denominator of "% of report days".
ᶜ Every calendar row is exactly one of: valid; invalid (non-blank, outside the validity rule: SoccerMon adapter ranges, PMData rule R1); item missing (report that day, answer blank); no report. The four counts sum to the calendar rows; the percentages are of report days, for which "no report" is not applicable.
Per evaluation quarter (SoccerMon) and under PMData rule R0: `paper/audit/MISSING_DATA.md`. Sources and keys: `paper/figures/INDEX.md`.
