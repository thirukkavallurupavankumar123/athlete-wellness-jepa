"""Step-0 audit counts (no training). Development data only, through devdata."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "synth")]
import numpy as np, pandas as pd
import devdata
from experiments.robustness_dev import run
from synth_v0.calendar_pipeline import CalendarConfig, build_window_manifest

day, info = devdata.load_calendar()
devdata.guard_dates(day.date, "calendar")
out = {"calendar_rows": len(day), "athletes": int(day.athlete_id.nunique()),
       "athletes_per_team": day.groupby("team").athlete_id.nunique().to_dict(),
       "date_range": [str(day.date.min().date()), str(day.date.max().date())]}

# first-record position: calendar rows exist only from an athlete's first evidence
first = day.groupby("athlete_id").date.min()
out["first_record_dates"] = {"min": str(first.min().date()), "max": str(first.max().date()),
                             "n_after_2020_03_31": int((first > "2020-03-31").sum())}

splits = ["2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3", "dev"]
res = {}
for sp in splits:
    cfg = run.split_cfg(sp) if sp != "dev" else run.split_cfg(run.DEV)
    m7 = build_window_manifest(day, cfg)
    m7 = m7[m7.cohort_inclusive]
    r = {}
    # (a) H=28 through the frozen builder: CalendarConfig forces purge >= H
    try:
        c28 = CalendarConfig(**{**{k: getattr(cfg, k) for k in ("train_start", "train_end", "val_start", "val_end", "test_start", "test_end")}, "history_days": 28})
        r["frozen_builder_H28"] = "ok"
    except ValueError as e:
        r["frozen_builder_H28"] = f"refused: {e}"
    # (b) eligibility per segment
    td = m7.target_date.to_numpy().astype("datetime64[D]")
    tr = m7.split.eq("train").to_numpy(); ev = m7.split.eq("val").to_numpy()
    it, iv = run.inner_masks(td[tr], cfg.train_end)
    # preceding calendar rows per window (H=7 set): position within athlete calendar
    pos = day.groupby("athlete_id").cumcount().to_numpy()[m7.target_day_index.to_numpy()]
    short = pos < 28
    # windows with >=28 preceding rows AND >=1 wellness in D-28..D-1
    wo = day.wellness_observed.to_numpy()
    def any_well(idx, H):
        return np.array([wo[i - H:i].any() if p >= H else False for i, p in zip(idx, pos)])
    # all complete-target days with >=1 wellness in D-28..D-1 and >=28 rows (frozen-style H=28 eligibility)
    allt = day.index[day.wellness_complete].to_numpy()
    allpos = day.groupby("athlete_id").cumcount().to_numpy()[allt]
    d_all = day.date.to_numpy().astype("datetime64[D]")[allt]
    ok28 = np.array([p >= 28 and wo[i - 28:i].any() for i, p in zip(allt, allpos)])
    seg = {}
    for name, mask in [("train", tr), ("eval", ev)]:
        seg[name] = {"H7": int(mask.sum()), "H7_with_<28_preceding_rows": int((short & mask).sum())}
    tr_idx = m7.target_day_index.to_numpy()[tr]
    seg["inner_fit"] = {"H7": int(it.sum()), "H7_with_<28_preceding_rows": int(short[tr][it].sum())}
    seg["inner_slice"] = {"H7": int(iv.sum()), "H7_with_<28_preceding_rows": int(short[tr][iv].sum())}
    # strict H=28 (no padding) count over the same target-date ranges, 7-day purge
    tr_end = np.datetime64(cfg.train_end); vs = np.datetime64(cfg.val_start) + np.timedelta64(7, "D"); ve = np.datetime64(cfg.val_end)
    in_tr = (d_all >= np.datetime64("2020-01-01")) & (d_all <= tr_end); in_ev = (d_all >= vs) & (d_all <= ve)
    seg["train"]["strict_H28_no_padding"] = int((ok28 & in_tr).sum())
    seg["eval"]["strict_H28_no_padding"] = int((ok28 & in_ev).sum())
    seg["eval"]["strict_H28_athletes"] = int(len(set(day.athlete_id.to_numpy()[allt][ok28 & in_ev])))
    seg["eval"]["H7_athletes"] = int(m7.athlete_id[ev].nunique())
    # padded-28 (history padded with 'not yet seen' days) on the H7 target set: same counts as H7 by construction
    # extra targets a 28-day wellness requirement would add (wellness only in D-28..D-8)
    extra = np.array([p >= 7 and (not wo[i - 7:i].any()) and wo[max(i - 28, i - p):i].any() for i, p in zip(allt, allpos)])
    seg["train"]["extra_if_cohort_used_28d_wellness"] = int((extra & in_tr).sum())
    seg["eval"]["extra_if_cohort_used_28d_wellness"] = int((extra & in_ev).sum())
    # purge 28 instead of 7 on eval
    vs28 = np.datetime64(cfg.val_start) + np.timedelta64(28, "D")
    seg["eval"]["H7_lost_if_purge_28"] = int(((td[ev] < vs28)).sum())
    r["segments"] = seg
    res[sp] = r
out["splits"] = res

# game-performance coverage
g = pd.read_csv(devdata.RAW / "game-performance" / "game-performance.csv")
g["date"] = pd.to_datetime(g.timestamp, format="%d.%m.%Y")
devdata.guard_dates(g.date.to_numpy(), "game dates")
g["team"] = g.player_name.str.split("-").str[0]
gc = {"rows": len(g), "players": int(g.player_name.nunique()),
      "players_in_calendar": int(g.player_name.isin(set(day.athlete_id)).sum())}
for t, gg in g.groupby("team"):
    dates = np.sort(gg.date.unique())
    dt = day[day.team == t]
    wel = dt[dt.wellness_observed]
    # team 'season' proxy: months with >=1 training session reported
    months_active = sorted(dt[dt.training_observed].date.dt.to_period("M").astype(str).unique())
    gaps = np.diff(dates).astype("timedelta64[D]").astype(int)
    per_match = gg.groupby("date").size()
    gc[t] = {"rows": len(gg), "players": int(gg.player_name.nunique()),
             "roster_in_calendar": int(dt.athlete_id.nunique()),
             "match_dates": int(len(dates)), "first": str(pd.Timestamp(dates[0]).date()), "last": str(pd.Timestamp(dates[-1]).date()),
             "reports_per_match": {"min": int(per_match.min()), "median": float(per_match.median()), "max": int(per_match.max())},
             "match_dates_by_month": gg.drop_duplicates("date").date.dt.to_period("M").astype(str).value_counts().sort_index().to_dict(),
             "gap_days": {"median": float(np.median(gaps)) if len(gaps) else None, "max": int(gaps.max()) if len(gaps) else None},
             "training_active_months": len(months_active), "training_months": [months_active[0], months_active[-1]],
             "training_days_athlete": int(dt.training_observed.sum()),
             "wellness_dates": [str(wel.date.min().date()), str(wel.date.max().date())]}
    # crude season check: high-load days (team median duration_weighted_rpe top decile) not in match list
out["game_performance"] = gc
print(json.dumps(out, indent=1, default=str))
