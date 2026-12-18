# Missing-data audit (descriptive; paper/DECISIONS.md row 9)

Script `paper/audit/missing_data.py`; aggregate CSV `paper/audit/missing_data.csv` (SHA-256 `f6ce78fc473a79cc964af5b8041ed16928c1d2c6eb1a280e3eb2eeb94a3b16c3`). No model was trained, refitted or evaluated and no forecast was computed. Aggregates only; no participant or athlete identifiers.

## Definitions

- **Calendar row.** One athlete-day (SoccerMon) or participant-day (PMData) built by the pinned loaders: SoccerMon `v2.data.load()` via `devdata` (date guard on; first evidence .. 2021-09-30); PMData `paper/pmdata/calendar.py::build` (first PMSys record .. study end 2020-03-31, local dates Europe/Oslo).
- **Report day.** SoccerMon: a day with at least one non-blank wellness cell (frozen adapter `synth_v0.soccermon`, `wellness_reported`). PMData: a local date with a row in `pmsys/wellness.csv`; where a date has several rows the pinned per-column last() is used (23 superseded same-day rows).
- **Per answer, each calendar row is exactly one of:**
  - *valid*: observed and valid (the value the pinned loader keeps);
  - *invalid*: non-blank but rejected by the validity rule. SoccerMon: the adapter's quarantine (outside readiness 1-10, the 1-5 scales or sleep 0-24 h; non-integer ordinal; non-numeric). PMData rule R1: outside readiness 1-10, 1-5 or sleep 0-24 h (so readiness 0 and 0 on a 1-5 scale are invalid); rule R0: readiness 0-10;
  - *item missing*: a report exists that day but this answer is blank;
  - *no report*: no wellness report that day.
- **Denominators.** `% of calendar rows` divides by all calendar rows of the scope; `% of report days` divides by the report days of the scope, so *no report* is not applicable (n/a) there.
- **Complete day:** all seven answers valid. **Eligible targets** (`v2.data.windows.eligible_targets`) and **evaluation windows** are the committed definitions, recounted only to cross-check (below). SoccerMon evaluation windows are the eligible targets dated inside each evaluation quarter; PMData evaluation windows are fold A (Jan, Feb, Mar 2020), rule R1; neither is defined under R0 (n/a).

## SoccerMon, development calendar (first evidence .. 2021-09-30), validity rule SoccerMon adapter

Participants 50; calendar rows 23,076; report days 15,072 (65.3% of calendar rows); complete days 14,998; eligible targets 14,605; evaluation windows 9,733.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 15,061 | 0 | 11 | 8,004 | 65.3 | 0.0 | 0.0 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |
| Fatigue | 15,056 | 0 | 16 | 8,004 | 65.2 | 0.0 | 0.1 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |
| Sleep duration | 15,048 | 0 | 24 | 8,004 | 65.2 | 0.0 | 0.1 | 34.7 | 99.8 | 0.0 | 0.2 | n/a |
| Sleep quality | 15,058 | 0 | 14 | 8,004 | 65.3 | 0.0 | 0.1 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |
| Stress | 15,061 | 0 | 11 | 8,004 | 65.3 | 0.0 | 0.0 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |
| Soreness | 15,063 | 0 | 9 | 8,004 | 65.3 | 0.0 | 0.0 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |
| Mood | 15,063 | 0 | 9 | 8,004 | 65.3 | 0.0 | 0.0 | 34.7 | 99.9 | 0.0 | 0.1 | n/a |

## SoccerMon, evaluation quarter 2020-Q4, validity rule SoccerMon adapter

Participants 38; calendar rows 3,496; report days 1,958 (56.0% of calendar rows); complete days 1,956; eligible targets 1,950; evaluation windows 1,950.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Fatigue | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Sleep duration | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Sleep quality | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Stress | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Soreness | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |
| Mood | 1,957 | 0 | 1 | 1,538 | 56.0 | 0.0 | 0.0 | 44.0 | 99.9 | 0.0 | 0.1 | n/a |

## SoccerMon, evaluation quarter 2021-Q1, validity rule SoccerMon adapter

Participants 43; calendar rows 3,767; report days 2,633 (69.9% of calendar rows); complete days 2,607; eligible targets 2,556; evaluation windows 2,556.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 2,630 | 0 | 3 | 1,134 | 69.8 | 0.0 | 0.1 | 30.1 | 99.9 | 0.0 | 0.1 | n/a |
| Fatigue | 2,627 | 0 | 6 | 1,134 | 69.7 | 0.0 | 0.2 | 30.1 | 99.8 | 0.0 | 0.2 | n/a |
| Sleep duration | 2,624 | 0 | 9 | 1,134 | 69.7 | 0.0 | 0.2 | 30.1 | 99.7 | 0.0 | 0.3 | n/a |
| Sleep quality | 2,629 | 0 | 4 | 1,134 | 69.8 | 0.0 | 0.1 | 30.1 | 99.8 | 0.0 | 0.2 | n/a |
| Stress | 2,630 | 0 | 3 | 1,134 | 69.8 | 0.0 | 0.1 | 30.1 | 99.9 | 0.0 | 0.1 | n/a |
| Soreness | 2,630 | 0 | 3 | 1,134 | 69.8 | 0.0 | 0.1 | 30.1 | 99.9 | 0.0 | 0.1 | n/a |
| Mood | 2,631 | 0 | 2 | 1,134 | 69.8 | 0.0 | 0.1 | 30.1 | 99.9 | 0.0 | 0.1 | n/a |

## SoccerMon, evaluation quarter 2021-Q2, validity rule SoccerMon adapter

Participants 46; calendar rows 3,986; report days 2,456 (61.6% of calendar rows); complete days 2,438; eligible targets 2,397; evaluation windows 2,397.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 2,456 | 0 | 0 | 1,530 | 61.6 | 0.0 | 0.0 | 38.4 | 100.0 | 0.0 | 0.0 | n/a |
| Fatigue | 2,453 | 0 | 3 | 1,530 | 61.5 | 0.0 | 0.1 | 38.4 | 99.9 | 0.0 | 0.1 | n/a |
| Sleep duration | 2,450 | 0 | 6 | 1,530 | 61.5 | 0.0 | 0.2 | 38.4 | 99.8 | 0.0 | 0.2 | n/a |
| Sleep quality | 2,454 | 0 | 2 | 1,530 | 61.6 | 0.0 | 0.1 | 38.4 | 99.9 | 0.0 | 0.1 | n/a |
| Stress | 2,454 | 0 | 2 | 1,530 | 61.6 | 0.0 | 0.1 | 38.4 | 99.9 | 0.0 | 0.1 | n/a |
| Soreness | 2,453 | 0 | 3 | 1,530 | 61.5 | 0.0 | 0.1 | 38.4 | 99.9 | 0.0 | 0.1 | n/a |
| Mood | 2,454 | 0 | 2 | 1,530 | 61.6 | 0.0 | 0.1 | 38.4 | 99.9 | 0.0 | 0.1 | n/a |

## SoccerMon, evaluation quarter 2021-Q3, validity rule SoccerMon adapter

Participants 50; calendar rows 4,463; report days 2,898 (64.9% of calendar rows); complete days 2,893; eligible targets 2,830; evaluation windows 2,830.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |
| Fatigue | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |
| Sleep duration | 2,893 | 0 | 5 | 1,565 | 64.8 | 0.0 | 0.1 | 35.1 | 99.8 | 0.0 | 0.2 | n/a |
| Sleep quality | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |
| Stress | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |
| Soreness | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |
| Mood | 2,898 | 0 | 0 | 1,565 | 64.9 | 0.0 | 0.0 | 35.1 | 100.0 | 0.0 | 0.0 | n/a |

## PMData, study calendar 2019-11-01..2020-03-31, validity rule R1

Participants 16; calendar rows 2,299; report days 1,724 (75.0% of calendar rows); complete days 1,651; eligible targets 1,546; evaluation windows 995.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 1,653 | 71 | 0 | 575 | 71.9 | 3.1 | 0.0 | 25.0 | 95.9 | 4.1 | 0.0 | n/a |
| Fatigue | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Sleep duration | 1,724 | 0 | 0 | 575 | 75.0 | 0.0 | 0.0 | 25.0 | 100.0 | 0.0 | 0.0 | n/a |
| Sleep quality | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Stress | 1,721 | 3 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.8 | 0.2 | 0.0 | n/a |
| Soreness | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Mood | 1,721 | 3 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.8 | 0.2 | 0.0 | n/a |

## PMData, study calendar 2019-11-01..2020-03-31, validity rule R0

Participants 16; calendar rows 2,299; report days 1,724 (75.0% of calendar rows); complete days 1,720; eligible targets n/a; evaluation windows n/a.

| Answer | Valid | Invalid | Item missing | No report | Valid % of calendar rows | Invalid % of calendar rows | Item missing % of calendar rows | No report % of calendar rows | Valid % of report days | Invalid % of report days | Item missing % of report days | No report % of report days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Readiness | 1,724 | 0 | 0 | 575 | 75.0 | 0.0 | 0.0 | 25.0 | 100.0 | 0.0 | 0.0 | n/a |
| Fatigue | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Sleep duration | 1,724 | 0 | 0 | 575 | 75.0 | 0.0 | 0.0 | 25.0 | 100.0 | 0.0 | 0.0 | n/a |
| Sleep quality | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Stress | 1,721 | 3 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.8 | 0.2 | 0.0 | n/a |
| Soreness | 1,722 | 2 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.9 | 0.1 | 0.0 | n/a |
| Mood | 1,721 | 3 | 0 | 575 | 74.9 | 0.1 | 0.0 | 25.0 | 99.8 | 0.2 | 0.0 | n/a |

## SoccerMon invalid values by reason (development calendar, adapter quarantine)

| Answer | Reason | Cells |
|---|---|---:|
| all seven | none | 0 |

The quarantine covers the whole development export grid; the per-answer tables count only calendar rows.

## Cross-checks against committed counts (same date range, eligibility rule and counting unit)

| Check | Recounted | Committed | Result |
|---|---|---|---|
| SoccerMon eligible targets 2020-Q4 = committed evaluation windows (STEP1, protocol check 8) | 1950 | 1950 | PASS |
| SoccerMon eligible targets 2021-Q1 = committed evaluation windows (STEP1, protocol check 8) | 2556 | 2556 | PASS |
| SoccerMon eligible targets 2021-Q2 = committed evaluation windows (STEP1, protocol check 8) | 2397 | 2397 | PASS |
| SoccerMon eligible targets 2021-Q3 = committed evaluation windows (STEP1, protocol check 8) | 2830 | 2830 | PASS |
| SoccerMon participants (calendar) | 50 | 50 | PASS |
| SoccerMon evaluation athletes per quarter (STEP1) | [35, 41, 42, 47] | [35, 41, 42, 47] | PASS |
| PMData fold A A-Jan evaluation windows (run_pmdata EXPECTED) | 369 | 369 | PASS |
| PMData fold A A-Feb evaluation windows (run_pmdata EXPECTED) | 359 | 359 | PASS |
| PMData fold A A-Mar evaluation windows (run_pmdata EXPECTED) | 267 | 267 | PASS |
| PMData readiness reports of 0 (PMDATA_AUDIT §3) | 71 | 71 | PASS |
| PMData participants | 16 | 16 | PASS |
| PMData calendar rows (PMDATA_AUDIT §2) | 2299 | 2299 | PASS |
| PMData report days (PMDATA_AUDIT §2) | 1724 | 1724 | PASS |
| PMData eligible targets R1 (PMDATA_AUDIT §4) | 1546 | 1546 | PASS |
| PMData fold A evaluation windows (results A-R1 eval_targets) | 995 | 995 | PASS |
| PMData complete days R1 (PMDATA_AUDIT §2) | 1651 | 1651 | PASS |
| PMData complete days R0 (PMDATA_AUDIT §2) | 1720 | 1720 | PASS |
| PMData R1 readiness invalid = reports of 0 (R0 readiness invalid = 0) | (71, 0) | (71, 0) | PASS |
| SoccerMon complete days = calendar wellness_complete | 14998 | 14998 | PASS |

Not compared: `synth/docs/DATA_AUDIT.md` counts (36,550 grid cells, 17,008 days with any wellness answer, 16,931 complete days). They cover the whole public subjective release, 2020-01-01..2021-12-31, on the full 50-athlete x 731-date grid (a matrix row is not evidence of a report), not the development calendar (first evidence .. 2021-09-30), so their date range and counting unit differ.
