"""Convert V2 fold data into the inputs the frozen V1 trainers take (R0 only).

The frozen trainers (experiments.improve encoders/readouts, V0 train_fusion via experiments.robustness_dev.run) expect
the dict produced by run.load_split. This builds the same dict from v2.data.load_fold: the last 7 history days in V1's
[N,7,26] layout (float64 -> float32 exactly as V1), raw and standardized targets, the 14D future target, athlete IDs,
inner masks, target SDs and baselines [7-day mean, persistence (NaN: unused by the plain/blend readouts), athlete mean].
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd


def v1_inputs(ws):
    w = ws.last(7)
    gaps = (np.log1p(w.gap_days.astype(np.float64)) / np.log1p(28)).astype(np.float32)
    x = np.concatenate([w.train_val, w.train_mask, w.well_val, w.well_mask, w.flags, gaps], -1).astype(np.float32)
    if x.shape[1:] != (7, 26) or not np.isfinite(x).all():
        raise ValueError("bad V1 inputs")
    return x                            # [N, 7, 26], as V1 diagnostics.lib.inputs


def windows_ns(ws):
    return SimpleNamespace(
        y_raw=ws.y_raw, y_standardized=ws.y_std, target_wellness=np.concatenate([ws.y_std, np.ones_like(ws.y_std)], 1),
        athlete_id=ws.athlete_id, target_date=ws.target_date,
        window_id=np.array([f"{a}|{d}|H7" for a, d in zip(ws.athlete_id, ws.target_date.astype(str))]))


def baselines(ws, scaler):
    return np.hstack([ws.baseline_raw, np.full_like(ws.baseline_raw, np.nan), scaler.fallback(ws.athlete_id)])


def to_v1_dict(fd, split):
    tr, ev = windows_ns(fd.train), windows_ns(fd.eval)
    idtr, idev = fd.train.athlete_id.astype(str), fd.eval.athlete_id.astype(str)
    counts = pd.Series(idev).value_counts()
    ath14 = np.array(sorted(counts.index[counts >= 14]), str)
    sc = SimpleNamespace(wellness_scale=fd.scaler.wellness_scale, wellness_mean=fd.scaler.wellness_mean)
    checks = dict(train=len(idtr), inner_fit=int(fd.inner_fit.sum()), inner_slice=int(fd.inner_slice.sum()), eval=len(idev),
                  eval_athletes=int(len(counts)), ath14=int(len(ath14)), eval14=int(np.isin(idev, ath14).sum()),
                  source="v2.data.load_fold")
    return dict(split=split, cfg=None, train=tr, ev=ev, scaler=sc, sd=np.asarray(fd.scaler.wellness_scale, float),
                it=fd.inner_fit, iv=fd.inner_slice, idtr=idtr, idev=idev, Btr=baselines(fd.train, fd.scaler),
                Bev=baselines(fd.eval, fd.scaler), ath14=ath14, checks=checks, xtr=v1_inputs(fd.train), xev=v1_inputs(fd.eval))
