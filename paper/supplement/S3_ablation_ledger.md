# Supplement S3. Complete configuration and ablation ledger

| Study | Stage / arm | Configurations | Role |
|---|---|---|---|
| V2 | T history length | 3 | selection |
| V2 | A | 3 | selection |
| V2 | B | 2 | selection |
| V2 | D | 2 | selection |
| V2 | RI | 1 | selection |
| V2 | L | 2 | selection |
| V2 | S | 1 | selection |
| V2 | DC fairness controls | 0 | descriptive, not counted |
| V2 | XTEAM | 0 | no selection |
| V3 | complete spec architecture | 1 | pre-specified replacement rule |
| PMDATA | M0, M1 (+3 deterministic baselines) | 2 | pre-specified contrasts |
| SWING_CAL | V2-INC regenerated | 0 | no new configuration |
| SUPP_BASELINES | 1 Personal baselines | 7 deterministic members; BPB = 1 rule (per answer and fold) | BPB; 7 members descriptive |
| SUPP_BASELINES | 2 Elastic Net (squared loss) | 15 grid points per answer and fold | 1 |
| SUPP_BASELINES | 3 LightGBM (`regression_l1`) | 4 grid points per answer, fold and seed, early stopping | 1 (3 seeds) |
| SUPP_BASELINES | 4 V2 wellness-only | 1 | 1 (3 seeds) |
| SUPP_BASELINES | 5 Error vs length of training history | 2 models × 3 fractions | descriptive |

Learned configurations scored (V2 stages, V3, PMData M0/M1): **17**. V2: 14 of a 15-configuration cap.
Supplementary study: Fits: V2 encoders 78 (SoccerMon 12 reproduction + 12 wellness-only + 36 history-length; PMData 9 + 9); LightGBM trainings 1995; Elastic Net fits 784. 8 supplementary contrasts (S1-S4 × 2 datasets), unadjusted, all reported.
