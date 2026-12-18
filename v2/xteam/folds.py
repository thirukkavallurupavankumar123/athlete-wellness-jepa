"""XTEAM team-quarter folds (protocol v2/protocols/XTEAM.md §2, amendments X-b, X-d).

team_fold(day, quarter, train_team, eval_team): the usual chronological split of `quarter`, with the training side
(inner fit, inner slice) restricted to `train_team` athletes, the normalizer fitted on `train_team`'s training-side
calendar rows only, and the evaluation restricted to `eval_team` athletes. Evaluation windows are standardized with the
training team's normalizer; their 7-day-mean fallback (X-d) is the scored athlete's own mean over rows <= the training end,
else the training team's population mean. train_team = eval_team = "both" reproduces v2.data.load_fold exactly.
Data are loaded through devdata (v2.data.load) and every date passes devdata.guard_dates inside v2.data.
"""
import dataclasses

import numpy as np

from v2.data import WELLNESS, FoldData, FoldScaler, build, eligible_targets, fold
from v2.stage_ri import frame as F

TEAMS = ("TeamA", "TeamB")
DIRECTIONS = (("TeamA", "TeamB"), ("TeamB", "TeamA"))


def direction_name(train_team, eval_team):
    return f"{train_team[-1]}->{eval_team[-1]}"


def team_fold(day, quarter, train_team, eval_team, history=28, with_eval_scaler=False):
    """FoldData (scaler = training normalizer); with_eval_scaler=True also returns the evaluation scaler (X-d)."""
    f = fold(quarter)
    rows = eligible_targets(day)
    seg = f.segments(day["date"].to_numpy()[rows])
    team = day["team"].to_numpy(str)
    if train_team == "both":
        if eval_team != "both":
            raise ValueError("both -> both only")
        scaler = eval_scaler = FoldScaler.fit(day, f.train_end)
        tr_rows, ev_rows = rows[seg["train"]], rows[seg["eval"]]
    else:
        if {train_team, eval_team} != set(TEAMS):
            raise ValueError((train_team, eval_team))
        scaler = FoldScaler.fit(day.loc[team == train_team], f.train_end)
        own = FoldScaler.fit(day.loc[team == eval_team], f.train_end).athlete_means      # X-d: rows <= S-8
        eval_scaler = dataclasses.replace(scaler, athlete_means=own)
        tr_rows = rows[seg["train"] & (team[rows] == train_team)]
        ev_rows = rows[seg["eval"] & (team[rows] == eval_team)]
    tr = build(day, tr_rows, scaler, history)
    ev = build(day, ev_rows, eval_scaler, history)
    s2 = f.segments(tr.target_date)
    fd = FoldData(f, scaler, tr, ev, s2["inner_fit"], s2["inner_slice"])
    return (fd, eval_scaler) if with_eval_scaler else fd


def grid_check(day, quarter):
    """X-b / X-e: answer grids of Team A's, Team B's and both teams' training sides (standard split). X-e requires the six
    integer scales to be identical for both teams; sleep_duration uses the both-teams (standard) grid."""
    f = fold(quarter)
    rows = eligible_targets(day)
    seg = f.segments(day["date"].to_numpy()[rows])
    team = day["team"].to_numpy(str)[rows]
    y = day[list(WELLNESS)].to_numpy(float)[rows]
    g = {t: F.answer_grids(y[seg["train"] & (team == t)]) for t in TEAMS}
    std = F.answer_grids(y[seg["train"]])
    out = {}
    for k, name in enumerate(F.TARGETS):
        a, b = g["TeamA"][k], g["TeamB"][k]
        out[name] = {"identical": bool(np.array_equal(a, b)), "TeamA_range": [float(a[0]), float(a[-1])],
                     "TeamB_range": [float(b[0]), float(b[-1])], "TeamA_points": len(a), "TeamB_points": len(b),
                     "standard_range": [float(std[k][0]), float(std[k][-1])]}
    integer_ok = all(v["identical"] for n, v in out.items() if n != "sleep_duration")
    return {"targets": out, "identical": all(v["identical"] for v in out.values()), "integer_scales_identical": integer_ok}


def invariants(fd, train_team, eval_team, day, reference):
    """§7.1 for one team fold; `reference` = the standard FoldData of the quarter."""
    from v2.stage_t.run_t import window_ids
    team = day["team"].to_numpy(str)
    ref_ids = window_ids(reference.eval)
    ref_team = reference.eval.team.astype(str)
    direct = FoldScaler.fit(day.loc[team == train_team], fd.fold.train_end)
    std = reference.fold
    c = {"train_all_train_team": bool((fd.train.team.astype(str) == train_team).all()),
         "eval_all_eval_team": bool((fd.eval.team.astype(str) == eval_team).all()),
         "eval_keys_equal_standard_eval_team": bool(np.array_equal(window_ids(fd.eval), ref_ids[ref_team == eval_team])),
         "train_keys_equal_standard_train_team": bool(np.array_equal(window_ids(fd.train),
                                                                       window_ids(reference.train)[reference.train.team.astype(str) == train_team])),
         "normalizer_equals_direct_fit": bool(np.array_equal(fd.scaler.mean, direct.mean) and np.array_equal(fd.scaler.scale, direct.scale)),
         "dates_before_2021_10_01": bool((fd.eval.target_date < np.datetime64("2021-10-01")).all()
                                         and (fd.train.target_date < np.datetime64("2021-10-01")).all()),
         "split_dates_standard": bool(fd.fold == std),
         "inner_slice_nonempty": bool(fd.inner_slice.sum() > 0 and fd.inner_fit.sum() > 0),
         "n_train": int(len(fd.train)), "n_eval": int(len(fd.eval)),
         "train_athletes": int(len(np.unique(fd.train.athlete_id))), "eval_athletes": int(len(np.unique(fd.eval.athlete_id)))}
    c["passed"] = all(v for k, v in c.items() if isinstance(v, bool))
    return c


def same_fold(a, b):
    """Exact equality of two FoldData (windows, masks, normalizer)."""
    if not (np.array_equal(a.inner_fit, b.inner_fit) and np.array_equal(a.inner_slice, b.inner_slice) and a.fold == b.fold):
        return False
    if not (np.array_equal(a.scaler.mean, b.scaler.mean) and np.array_equal(a.scaler.scale, b.scaler.scale)
            and a.scaler.athlete_means.equals(b.scaler.athlete_means)):
        return False
    for x, y in ((a.train, b.train), (a.eval, b.eval)):
        for fld in dataclasses.fields(x):
            u, v = getattr(x, fld.name), getattr(y, fld.name)
            if not np.array_equal(u, v, equal_nan=u.dtype.kind == "f"):
                return False
    return True
