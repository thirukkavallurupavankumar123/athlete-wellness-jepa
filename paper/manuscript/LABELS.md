# Result labels

Every result in the figures, tables and supplement carries three labels, in separate columns. The vocabulary is fixed
by `paper/manuscript/CODE_SESSION_PROMPT.md`:

- **Protocol timing:** pinned before run · pinned after freeze · retrospective.
- **Purpose:** selection · pre-specified contrast · descriptive · supplementary · reproduction (several may apply).
- **Data relation:** development quarters reused · unseen athletes · independent dataset, recipe refitted · previously seen quarter.

Sources: `v2/DECISIONS.md` rows 1-24; `v2/protocols/PINS.md`; `v3/DECISIONS.md` rows 1-9 and `v3/protocols/PINS.md`
(branch `v3-dev`); `paper/DECISIONS.md` rows 1-8; `paper/protocols/PINS.md`. Approved owner classifications
(2026-12-08): supplementary contrasts S1-S4 = pre-specified contrast, supplementary; PMData in the supplementary study
= independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused; SoccerMon 2021-Q4 =
retrospective, descriptive, previously seen quarter.

Wording rules that go with the labels: PMData is "external replication by refitting", never "external validation". An
inconclusive contrast is "no detectable difference", never "equivalent".

## V2 development (SoccerMon, four rolling quarters 2020-Q4..2021-Q3)

| Item | Protocol (pin) | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|---|
| R0 reference comparators (V1 final, 7-day mean/median) | R0 (2c93e1e) | pinned before run | reproduction | development quarters reused | v2 PINS; v2/results/r0 |
| Stage T history length 7/14/28 | T (675b709; A1-A4 0a3618c) | pinned before run | selection | development quarters reused | v2 DECISIONS 13 |
| Stage A history aggregation | A (907bf5d; B1-B4 5f96c64) | pinned before run | selection | development quarters reused | v2 DECISIONS 15 |
| Stage B personal-baseline inputs | B (a371ab4; C1-C3 f670a89) | pinned before run | selection | development quarters reused | v2 DECISIONS 16 |
| Stage D readout / decoder | D (ac48c76; E1-E4 6a83938, dd9b2f2) | pinned before run | selection | development quarters reused | v2 DECISIONS 18 |
| Stage DC fairness controls | DC (1939da2; F1 4385789) | pinned before run | descriptive | development quarters reused | v2 DECISIONS 19 |
| Stage RI incumbent re-selection (D0/D2/v1_final/median/r7) | RI (72c19c0) | pinned before run | selection | development quarters reused | v2 DECISIONS 19 |
| RI* (V2-INC) − 7-day median, primary and secondary | RI (72c19c0) | pinned before run | pre-specified contrast | development quarters reused | v2/results/ri; matrix A1 |
| V2-INC − V1 final (history-length effect) | RI (72c19c0) | pinned before run | descriptive | development quarters reused | v2/results/ri; matrix B6 |
| Stage L training objective (selection L0/L1/L2) | L (259b443) | pinned before run | selection | development quarters reused | v2 DECISIONS 20 |
| Stage L JEPA value L2 − L0 | L (259b443) | pinned before run | pre-specified contrast (pre-registered; no promotion) | development quarters reused | v2 DECISIONS 20; matrix B4 |
| Stage S spec front end | S (61e1d0d) | pinned before run | selection | development quarters reused | v2 DECISIONS 21 |
| Final model V2-INC (lock) | FINAL (94f9131) | pinned before run | reproduction (locked identity; no selection) | development quarters reused | v2 DECISIONS 21 |
| Configuration ledger (14 of 15 used) | T..S | pinned before run | selection | development quarters reused | v2 DECISIONS 14, 21 |

## Cross-team, V3 and 2021-Q4 (SoccerMon)

| Item | Protocol (pin) | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|---|
| XTEAM X1 V2-INC − V1 final, X2/X3 vs baselines (A→B, B→A) | XTEAM (94f9131; X-a..X-d 7d51576, X-e 41e8db1) | pinned before run | pre-specified contrast | unseen athletes | v2 DECISIONS 22; matrix D2 |
| XTEAM descriptive arms | XTEAM | pinned before run | descriptive | unseen athletes | v2 DECISIONS 22 |
| V3 − V2 final (replacement rule), primary and secondary | V3 (3220830, branch v3-dev) | pinned before run | pre-specified contrast | development quarters reused | v3 DECISIONS 8-9; matrix B5 |
| 2021-Q4 retrospective scoring (V2-INC, V1 final, baselines) | Q4_LOCAL (ed12d14) | retrospective | descriptive | previously seen quarter | v2 DECISIONS 23-24; matrix D3 |

## PMData (paper/protocols/PMDATA.md, pin a7b24ee)

| Item | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|
| Design A, rule R1: C1-C3 (M1 − M0, M0 − 7-day median, M1 − 7-day median) | pinned before run | pre-specified contrast | independent dataset, recipe refitted | paper DECISIONS 3; matrix A1, C3, D1 |
| Design A, rule R0 (readiness-0 sensitivity) C1-C3 | pinned before run | pre-specified contrast (sensitivity) | independent dataset, recipe refitted | matrix C4 |
| Design B (leave-participants-out), pooled only | pinned before run | descriptive | independent dataset, recipe refitted; unseen athletes | paper DECISIONS 2-3; matrix D2 |
| D-contrasts and per-answer scores | pinned before run | descriptive | independent dataset, recipe refitted | pmdata REPORT |

## SWING_CAL (paper/protocols/SWING_CAL.md, pin 76b8007)

| Item | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|
| (a) A1 within-athlete swing AUROC, V2 − SD7 score | pinned before run | pre-specified contrast | development quarters reused | paper DECISIONS 4; matrix E1 |
| (a) per-answer, pooled, deviation-tercile cells | pinned before run | descriptive | development quarters reused | matrix E2 |
| (b) conformal coverage label 80% / 90% | pinned before run | pre-specified contrast (pre-registered label) | development quarters reused | matrix E3 |
| (b) per-athlete spread, widths, per-answer coverage | pinned before run | descriptive | development quarters reused | matrix E4-E5 |
| V2-INC regeneration (12 fits) | pinned before run | reproduction | development quarters reused | paper DECISIONS 4 |

## SUPP_BASELINES (paper/protocols/SUPP_BASELINES.md, pin b6015ea; amendments a798e21, 803b509)

SoccerMon data relation: development quarters reused. PMData data relation: independent dataset relative to
SoccerMon, recipe refitted, previously evaluated fold A reused.

| Item | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|
| S1 V2 − BPB (both datasets, both metrics) | pinned after freeze | pre-specified contrast, supplementary | as above per dataset | paper DECISIONS 6-7; matrix A2 |
| S2 V2 − Elastic Net | pinned after freeze | pre-specified contrast, supplementary | as above per dataset | matrix B1-B2 |
| S3 V2 − LightGBM | pinned after freeze | pre-specified contrast, supplementary | as above per dataset | matrix B3 |
| S4 V2 − wellness-only | pinned after freeze | pre-specified contrast, supplementary | as above per dataset | matrix C1-C2 |
| BPB members (med3/7/14/28, ewm3/7/14) and selections | pinned after freeze | descriptive, supplementary | as above per dataset | supp REPORT |
| History-length (learning) curves 25/50/75/100% | pinned after freeze | descriptive, supplementary | development quarters reused | supp REPORT |
| LightGBM boosting rounds | pinned after freeze | descriptive, supplementary | as above per dataset | matrix B3 |
| V2-INC (12) and M0 (9) reproductions | pinned after freeze | reproduction | as above per dataset | supp checks.json |

## Table 5 (paper DECISIONS 8)

| Item | Protocol timing | Purpose | Data relation | Source |
|---|---|---|---|---|
| Errors in questionnaire units (SoccerMon conversion, PMData rerun) | pinned after freeze | reproduction; supplementary, descriptive | same folds, seeds and data as the committed runs | paper DECISIONS 8 |

## Unclear labels

None. Every item above maps to a DECISIONS row, a protocol pin and an owner-approved classification.
