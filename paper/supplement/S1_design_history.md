# Supplement S1. Design history

| Stage | Protocol | Protocol commit | Pin commit | Pinned | Protocol timing | Purpose | Data relation | Configurations |
|---|---|---|---|---|---|---|---|---|
| R0 | v2/protocols/R0.md | 2c93e1e | 3e79459 | 2026-12-05T06:35Z | pinned before run | reproduction | development quarters reused | — |
| T | v2/protocols/T.md | 675b709 | c2eb423 | 2026-12-05T07:09Z | pinned before run | selection | development quarters reused | 3 (T-7, T-14, T-28) |
| T (amendments A1-A4) | v2/protocols/T.md | 0a3618c | 53885fe | 2026-12-05T07:20Z | pinned before run | selection | development quarters reused | — |
| A | v2/protocols/A.md | 907bf5d | 5bd01dd | 2026-12-06T05:04Z | pinned before run | selection | development quarters reused | 3 new (cumulative 6/15) |
| A (amendments B1-B4) | v2/protocols/A.md | 5f96c64 | c7809ba | 2026-12-06T05:09Z | pinned before run | selection | development quarters reused | — |
| B | v2/protocols/B.md | a371ab4 | c37c154 | 2026-12-06T06:11Z | pinned before run | selection | development quarters reused | 2 new (cumulative 8/15) |
| B (amendments C1-C3) | v2/protocols/B.md | f670a89 | 39f0d85 | 2026-12-06T06:24Z | pinned before run | selection | development quarters reused | — |
| D | v2/protocols/D.md | ac48c76 | 5edc7bb | 2026-12-06T07:08Z | pinned before run | selection | development quarters reused | 2 new (cumulative 10/15) |
| D (amendments E1-E3) | v2/protocols/D.md | 6a83938 | 75c41a1 | 2026-12-06T07:26Z | pinned before run | selection | development quarters reused | — |
| D (amendment E4) | v2/protocols/D.md | dd9b2f2 | 3d94d9f | 2026-12-06T07:46Z | pinned before run | selection | development quarters reused | — |
| DC | v2/protocols/DC.md | 1939da2 | 54ffaf4 | 2026-12-06T08:13Z | pinned before run | descriptive | development quarters reused | descriptive, not counted |
| DC (amendment F1) | v2/protocols/DC.md | 4385789 | 74c0494 | 2026-12-06T08:16Z | pinned before run | descriptive | development quarters reused | — |
| RI | v2/protocols/RI.md | 72c19c0 | ed1c902 | 2026-12-06T08:35Z | pinned before run | selection; pre-specified contrast | development quarters reused | 1 new (cumulative 11/15) |
| L | v2/protocols/L.md | 259b443 | df47b2a | 2026-12-06T08:56Z | pinned before run | selection; pre-specified contrast | development quarters reused | 2 new (cumulative 13/15) |
| S | v2/protocols/S.md | 61e1d0d | 609159c | 2026-12-06T09:42Z | pinned before run | selection | development quarters reused | 1 new (cumulative 14/15) |
| FINAL | v2/protocols/FINAL.md | 94f9131 | 1fb6a2a | 2026-12-06T10:05Z | pinned before run | reproduction (lock) | development quarters reused | none new |
| XTEAM | v2/protocols/XTEAM.md | 94f9131 | 1fb6a2a | 2026-12-06T10:05Z | pinned before run | pre-specified contrast | unseen athletes | none new |
| XTEAM (amendments X-a..X-d) | v2/protocols/XTEAM.md | 7d51576 | c046cb7 | 2026-12-06T10:55Z | pinned before run | pre-specified contrast | unseen athletes | — |
| XTEAM (amendment X-e) | v2/protocols/XTEAM.md | 41e8db1 | 31a0956 | 2026-12-06T11:05Z | pinned before run | pre-specified contrast | unseen athletes | — |
| Q4_LOCAL | v2/protocols/Q4_LOCAL.md | ed12d14 | 1f5c555 | 2026-12-06T12:33Z | retrospective | descriptive | previously seen quarter | — |
| V3 | v3/protocols/V3.md | 3220830 | daaf6d2 | 2026-12-07T05:45:54+00:00 | pinned before run | pre-specified contrast | development quarters reused | 1 |
| PMDATA | paper/protocols/PMDATA_PROTOCOL.md | a7b24ee | 76b9347 | 2026-12-07 | pinned before run | pre-specified contrast; descriptive (design B) | independent dataset, recipe refitted | 2 learned + 3 baselines |
| SWING_CAL | paper/protocols/SWING_CAL_PROTOCOL.md | 76b8007 | 2d92b92 | 2026-12-07 | pinned before run | pre-specified contrast; descriptive | development quarters reused | none new (V2-INC regenerated) |
| SUPP_BASELINES | paper/protocols/SUPP_BASELINES_PROTOCOL.md | b6015ea | 878b031 | 2026-12-07 | pinned after freeze | pre-specified contrast, supplementary; descriptive; reproduction | SoccerMon: development quarters reused; PMData: independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused | see S3 |
| SUPP_BASELINES (amendment 1) | paper/protocols/SUPP_BASELINES_PROTOCOL.md | a798e21 | f7246f8 | 2026-12-07 | pinned after freeze | pre-specified contrast, supplementary; descriptive; reproduction | SoccerMon: development quarters reused; PMData: independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused | — |
| SUPP_BASELINES (amendment 2) | paper/protocols/SUPP_BASELINES_PROTOCOL.md | 803b509 | 30031e8 | 2026-12-07 | pinned after freeze | pre-specified contrast, supplementary; descriptive; reproduction | SoccerMon: development quarters reused; PMData: independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused | — |
| TABLE5 (paper DECISIONS 8) | paper/DECISIONS.md row 8 | d6b4daf | d6b4daf | 2026-12-08 | pinned after freeze | reproduction; supplementary, descriptive | same folds, seeds and data | none new |

Pin commit = the commit that first recorded the protocol hash in its PINS.md (git history). V2 stage pins: `v2/protocols/PINS.md`; V3: `v3/protocols/PINS.md` (branch v3-dev); PAPER: `paper/protocols/PINS.md`.
