# Table T3. Results by method and dataset (equal-athlete standardised error, training-SD units)

| Dataset | Method | Rounded MAE | RMSE | Rounded MAE per seed (0, 1, 2) | RMSE per seed (0, 1, 2) |
|---|---|---|---|---|---|
| SoccerMon (4 quarters) | V2-INC | 0.4722 | 0.7204 | 0.4702, 0.4763, 0.4700 | 0.7173, 0.7249, 0.7191 |
| SoccerMon (4 quarters) | V1 final | 0.4770 | 0.7267 | 0.4779, 0.4764, 0.4768 | 0.7274, 0.7265, 0.7263 |
| SoccerMon (4 quarters) | 7-day median | 0.4930 | 0.7880 | deterministic | deterministic |
| SoccerMon (4 quarters) | 7-day mean | 0.4986 | 0.7493 | deterministic | deterministic |
| SoccerMon (4 quarters) | V3 | 0.4829 | 0.7421 | 0.4827, 0.4839, 0.4821 | 0.7406, 0.7428, 0.7428 |
| SoccerMon (4 quarters) | BPB | 0.4680 | 0.7338 | deterministic | deterministic |
| SoccerMon (4 quarters) | Elastic Net | 0.4597 | 0.7174 | deterministic | deterministic |
| SoccerMon (4 quarters) | LightGBM | 0.4654 | 0.7276 | 0.4678, 0.4655, 0.4630 | 0.7297, 0.7266, 0.7264 |
| SoccerMon (4 quarters) | Wellness-only | 0.4797 | 0.7292 | 0.4805, 0.4808, 0.4778 | 0.7308, 0.7304, 0.7263 |
| SoccerMon (4 quarters) | member med3 | 0.5329 | 0.8276 | deterministic | deterministic |
| SoccerMon (4 quarters) | member med7 | 0.4930 | 0.7880 | deterministic | deterministic |
| SoccerMon (4 quarters) | member med14 | 0.4753 | 0.7708 | deterministic | deterministic |
| SoccerMon (4 quarters) | member med28 | 0.4716 | 0.7679 | deterministic | deterministic |
| SoccerMon (4 quarters) | member ewm3 | 0.4748 | 0.7271 | deterministic | deterministic |
| SoccerMon (4 quarters) | member ewm7 | 0.4703 | 0.7143 | deterministic | deterministic |
| SoccerMon (4 quarters) | member ewm14 | 0.4701 | 0.7142 | deterministic | deterministic |
| PMData fold A (R1) | M0 (V2 recipe) | 0.5341 | 0.7723 | 0.5335, 0.5366, 0.5321 | 0.7722, 0.7693, 0.7754 |
| PMData fold A (R1) | M1 (+Fitbit) | 0.5325 | 0.7714 | 0.5284, 0.5322, 0.5369 | 0.7703, 0.7677, 0.7764 |
| PMData fold A (R1) | 7-day median | 0.5578 | 0.8435 | deterministic | deterministic |
| PMData fold A (R1) | 7-day mean | 0.5518 | 0.8001 | deterministic | deterministic |
| PMData fold A (R1) | Persistence | 0.6305 | 0.9682 | deterministic | deterministic |
| PMData fold A (R1) | BPB | 0.5183 | 0.7805 | deterministic | deterministic |
| PMData fold A (R1) | Elastic Net | 0.5190 | 0.7668 | deterministic | deterministic |
| PMData fold A (R1) | LightGBM | 0.5321 | 0.7978 | 0.5339, 0.5330, 0.5294 | 0.7976, 0.7985, 0.7972 |
| PMData fold A (R1) | Wellness-only | 0.5315 | 0.7700 | 0.5301, 0.5315, 0.5330 | 0.7676, 0.7695, 0.7728 |
| PMData fold A (R1) | member med3 | 0.5813 | 0.8683 | deterministic | deterministic |
| PMData fold A (R1) | member med7 | 0.5578 | 0.8435 | deterministic | deterministic |
| PMData fold A (R1) | member med14 | 0.5245 | 0.8151 | deterministic | deterministic |
| PMData fold A (R1) | member med28 | 0.5187 | 0.8087 | deterministic | deterministic |
| PMData fold A (R1) | member ewm3 | 0.5199 | 0.7693 | deterministic | deterministic |
| PMData fold A (R1) | member ewm7 | 0.5101 | 0.7520 | deterministic | deterministic |
| PMData fold A (R1) | member ewm14 | 0.5095 | 0.7519 | deterministic | deterministic |
| SoccerMon cross-team (8 folds; unseen athletes) | V2-INC | 0.5041 | 0.7680 | 0.5050, 0.5025, 0.5048 | 0.7669, 0.7684, 0.7685 |
| SoccerMon cross-team (8 folds; unseen athletes) | V1 final | 0.5082 | 0.7725 | 0.5058, 0.5095, 0.5092 | 0.7720, 0.7740, 0.7716 |
| SoccerMon cross-team (8 folds; unseen athletes) | 7-day median | 0.5048 | 0.8138 | deterministic | deterministic |
| SoccerMon cross-team (8 folds; unseen athletes) | 7-day mean | 0.5117 | 0.7757 | deterministic | deterministic |
| PMData design B (descriptive; unseen participants) | M0 | 0.6159 | 0.8800 | 0.6156, 0.6206, 0.6116 | 0.8803, 0.8842, 0.8754 |
| PMData design B (descriptive; unseen participants) | M1 | 0.6123 | 0.8813 | 0.6156, 0.6108, 0.6104 | 0.8838, 0.8825, 0.8776 |
| PMData design B (descriptive; unseen participants) | 7-day median | 0.6208 | 0.9394 | deterministic | deterministic |
| PMData design B (descriptive; unseen participants) | 7-day mean | 0.6095 | 0.8832 | deterministic | deterministic |
| PMData design B (descriptive; unseen participants) | Persistence | 0.7005 | 1.0749 | deterministic | deterministic |

Seeds are scored separately and averaged. The 2021-Q4 retrospective scores are in supplement S5. Questionnaire units: Table 5.
