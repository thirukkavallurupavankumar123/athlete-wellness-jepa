"""Synthetic SoccerMon-like data for smoke tests ONLY.

Mimics the structure that matters for the pipeline: 2 teams x 25 athletes,
2020-2021, weekly training/match rhythm, an off-season break, per-athlete
wellness baselines, AR(1) wellness dynamics with a lagged load effect,
integer-valued questionnaires, uneven compliance, dropout streaks, partial
questionnaires, and sessions that were trained but not logged.
Nothing produced from this data says anything about real athletes.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def make_synthetic(n_athletes: int = 50, start: str = "2020-01-01", end: str = "2021-12-31",
                   seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    sess_rows, well_rows, ath_rows = [], [], []
    for a in range(n_athletes):
        aid = f"{'AB'[a % 2]}{a:03d}"
        team = f"Team{'AB'[a % 2]}"
        ath_rows.append({"athlete_id": aid, "team": team})
        base = {
            "readiness": rng.uniform(4, 8), "fatigue": rng.uniform(2, 4), "sleep_duration": rng.uniform(6.5, 8.5),
            "sleep_quality": rng.uniform(2.5, 4), "stress": rng.uniform(2, 3.5), "soreness": rng.uniform(2, 3.5),
            "mood": rng.uniform(2.8, 4),
        }
        sens = rng.uniform(0.3, 1.2)              # athlete-specific load sensitivity
        compliance = rng.uniform(0.55, 0.95)
        log_rate = rng.uniform(0.7, 0.95)
        join = dates[0] + pd.Timedelta(days=int(rng.integers(0, 200))) if rng.random() < 0.2 else dates[0]
        leave = dates[-1] - pd.Timedelta(days=int(rng.integers(0, 200))) if rng.random() < 0.1 else dates[-1]
        state = np.zeros(7)
        acute = 0.0
        dropout_left = 0
        for d in dates:
            if d < join or d > leave:
                continue
            offseason = (d.month == 12 and d.day >= 5) or (d.month == 1 and d.day <= 10)
            dow = d.dayofweek
            load = 0.0
            if not offseason and dow != 6 and rng.random() < 0.92:
                is_match = dow == 5
                dur = rng.normal(95 if is_match else 80, 10)
                rpe = np.clip(rng.normal(8 if is_match else 5 + (dow == 2), 1.2), 1, 10)
                load = dur * rpe
                if rng.random() < log_rate:
                    sess_rows.append({"athlete_id": aid, "date": d, "duration_min": round(dur), "rpe": round(rpe)})
                if not is_match and rng.random() < 0.08:  # occasional second session (gym)
                    d2, r2 = rng.normal(45, 8), np.clip(rng.normal(4, 1), 1, 10)
                    load += d2 * r2
                    if rng.random() < log_rate:
                        sess_rows.append({"athlete_id": aid, "date": d, "duration_min": round(d2), "rpe": round(r2)})
            prev_acute = acute
            acute = 0.75 * acute + 0.25 * load / 400.0
            effect = sens * (prev_acute - 0.8)
            noise = rng.normal(0, 1, 7) * np.array([0.8, 0.45, 0.5, 0.45, 0.4, 0.45, 0.35])
            state = 0.6 * state + noise
            vals = {
                "readiness": base["readiness"] + state[0] - 1.2 * effect,
                "fatigue": base["fatigue"] + state[1] + 0.6 * effect,
                "sleep_duration": base["sleep_duration"] + state[2] - 0.2 * effect,
                "sleep_quality": base["sleep_quality"] + state[3] - 0.2 * effect,
                "stress": base["stress"] + state[4] + 0.1 * effect,
                "soreness": base["soreness"] + state[5] + 0.7 * effect,
                "mood": base["mood"] + state[6] - 0.3 * effect,
            }
            if dropout_left > 0:
                dropout_left -= 1
                continue
            if rng.random() < 0.01:
                dropout_left = int(rng.integers(3, 20))
            if rng.random() > compliance * (0.5 if offseason else 1.0):
                continue
            row = {"athlete_id": aid, "date": d}
            for k, v in vals.items():
                if k == "readiness":
                    row[k] = float(np.clip(np.round(v), 0, 10))
                elif k == "sleep_duration":
                    row[k] = float(np.clip(np.round(v * 2) / 2, 3, 12))
                else:
                    row[k] = float(np.clip(np.round(v), 1, 5))
            if rng.random() < 0.02:
                row[rng.choice(list(vals))] = np.nan
            well_rows.append(row)
    return pd.DataFrame(sess_rows), pd.DataFrame(well_rows), pd.DataFrame(ath_rows)
