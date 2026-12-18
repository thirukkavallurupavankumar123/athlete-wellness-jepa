"""Matched-target metrics and paired uncertainty for baseline development.

Primary score = average over variables of equal-athlete MAE / training SD.
Equal-athlete RMSE = mean of each athlete's RMSE, not root of their mean MSE.
Intervals are exploratory validation intervals, not post-selection test claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .soccermon import WELLNESS


def _ratio_skill(model, reference):
    return np.divide(reference - model, reference, out=np.full_like(np.asarray(model, float), np.nan), where=reference > 0)


def athlete_errors(y, pred, ids):
    athletes = np.unique(ids)
    err = pred - y
    mae = np.array([np.abs(err[ids == a]).mean(0) for a in athletes])
    rmse = np.array([np.sqrt(np.square(err[ids == a]).mean(0)) for a in athletes])
    return athletes, mae, rmse


def level_metrics(y, pred, ids, scale, reference):
    if not len(y) or y.shape != pred.shape or y.shape != reference.shape or y.shape[1] != 7:
        raise ValueError("Metrics require matching nonempty seven-variable targets")
    if not all(np.isfinite(v).all() for v in [y, pred, reference, scale]) or (scale <= 0).any():
        raise ValueError("Metrics require finite observations and positive train scales")
    athletes, mae_a, rmse_a = athlete_errors(y, pred, ids)
    _, ref_mae_a, ref_rmse_a = athlete_errors(y, reference, ids)
    mae, rmse = np.abs(pred-y).mean(0), np.sqrt(np.square(pred-y).mean(0))
    ref_mae, ref_rmse = np.abs(reference-y).mean(0), np.sqrt(np.square(reference-y).mean(0))
    eq_mae, eq_rmse = mae_a.mean(0), rmse_a.mean(0)
    eq_ref_mae, eq_ref_rmse = ref_mae_a.mean(0), ref_rmse_a.mean(0)
    rows = []
    for i, name in enumerate(WELLNESS):
        rows.append({"variable": name, "windows": len(y), "athletes": len(athletes),
                     "sample_MAE_raw": mae[i], "sample_RMSE_raw": rmse[i],
                     "equal_athlete_MAE_raw": eq_mae[i], "equal_athlete_RMSE_raw": eq_rmse[i],
                     "sample_MAE_std": mae[i]/scale[i], "sample_RMSE_std": rmse[i]/scale[i],
                     "equal_athlete_MAE_std": eq_mae[i]/scale[i], "equal_athlete_RMSE_std": eq_rmse[i]/scale[i],
                     "equal_athlete_MAE_skill": _ratio_skill(eq_mae[i], eq_ref_mae[i]).item(),
                     "equal_athlete_RMSE_skill": _ratio_skill(eq_rmse[i], eq_ref_rmse[i]).item(),
                     "sample_MAE_skill": _ratio_skill(mae[i], ref_mae[i]).item(),
                     "sample_RMSE_skill": _ratio_skill(rmse[i], ref_rmse[i]).item()})
    # Raw units differ: do not average raw hours and ordinal scores together.
    allrow = {"variable": "ALL", "windows": len(y), "athletes": len(athletes),
              "sample_MAE_raw": np.nan, "sample_RMSE_raw": np.nan,
              "equal_athlete_MAE_raw": np.nan, "equal_athlete_RMSE_raw": np.nan,
              "sample_MAE_std": (mae/scale).mean(), "sample_RMSE_std": (rmse/scale).mean(),
              "equal_athlete_MAE_std": (eq_mae/scale).mean(), "equal_athlete_RMSE_std": (eq_rmse/scale).mean(),
              "equal_athlete_MAE_skill": _ratio_skill((eq_mae/scale).mean(), (eq_ref_mae/scale).mean()).item(),
              "equal_athlete_RMSE_skill": _ratio_skill((eq_rmse/scale).mean(), (eq_ref_rmse/scale).mean()).item(),
              "sample_MAE_skill": _ratio_skill((mae/scale).mean(), (ref_mae/scale).mean()).item(),
              "sample_RMSE_skill": _ratio_skill((rmse/scale).mean(), (ref_rmse/scale).mean()).item()}
    return pd.DataFrame([*rows, allrow])


def paired_athlete_intervals(y, pred, reference, ids, scale, replicates=1000, seed=1729):
    athletes, mae, rmse = athlete_errors(y, pred, ids)
    _, ref_mae, ref_rmse = athlete_errors(y, reference, ids)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(athletes), size=(replicates, len(athletes)))
    rows = []
    for metric, model, ref in [("MAE", mae, ref_mae), ("RMSE", rmse, ref_rmse)]:
        model = np.column_stack([model, (model/scale).mean(1)])
        ref = np.column_stack([ref, (ref/scale).mean(1)])
        sampled_model, sampled_ref = model[draws].mean(1), ref[draws].mean(1)
        diff = sampled_model - sampled_ref
        skill = _ratio_skill(sampled_model, sampled_ref)
        for i, variable in enumerate([*WELLNESS, "ALL"]):
            valid = np.isfinite(skill[:, i])
            point_model, point_ref = model[:, i].mean(), ref[:, i].mean()
            row = {"variable": variable, "metric": metric, "athletes": len(athletes),
                   "units": "training_SD" if variable == "ALL" else "raw",
                   "difference_model_minus_reference": point_model - point_ref,
                   "difference_ci_low": np.quantile(diff[:, i], .025),
                   "difference_ci_high": np.quantile(diff[:, i], .975),
                   "skill": _ratio_skill(point_model, point_ref).item(),
                   "skill_ci_low": np.quantile(skill[valid, i], .025) if valid.any() else np.nan,
                   "skill_ci_high": np.quantile(skill[valid, i], .975) if valid.any() else np.nan,
                   "finite_skill_replicates": int(valid.sum()), "replicates": replicates,
                   "cluster": "athlete", "seed": seed}
            rows.append(row)
    return pd.DataFrame(rows)


def paired_calendar_block_interval(y, pred, reference, ids, dates, scale, replicates=1000, seed=1729):
    """Resample whole calendar weeks shared by ALL athletes and teams.

    Preserve the equal-athlete endpoint in each draw; this is a dependence
    sensitivity, not a substitute for a crossed athlete/time bootstrap.
    """
    date = pd.to_datetime(dates)
    monday = date - pd.to_timedelta(date.dayofweek, unit="D")
    weeks, block = np.unique(monday.to_numpy(dtype="datetime64[D]"), return_inverse=True)
    athletes, athlete = np.unique(ids, return_inverse=True)
    count = np.zeros((len(weeks), len(athletes)), dtype=float)
    errors = np.zeros((2, len(weeks), len(athletes), 7), dtype=float)
    np.add.at(count, (block, athlete), 1.)
    for i, p in enumerate([pred, reference]):
        np.add.at(errors[i], (block, athlete), np.abs(p-y)/scale)
    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(len(weeks), np.full(len(weeks), 1./len(weeks)), size=replicates)
    counts = multiplicity @ count
    sums = np.einsum("rb,mbav->mrav", multiplicity, errors)
    per_athlete = np.divide(sums, counts[None, :, :, None], out=np.zeros_like(sums), where=counts[None, :, :, None] > 0)
    present = counts > 0
    scores = per_athlete.sum(axis=(2, 3)) / (present.sum(1)[None, :] * 7)
    difference, skill = scores[0]-scores[1], _ratio_skill(scores[0], scores[1])
    finite = np.isfinite(skill)
    return {"variable": "ALL", "metric": "MAE", "cluster": "shared_calendar_week",
            "weeks": len(weeks), "athletes": len(athletes), "units": "training_SD",
            "difference_ci_low": np.quantile(difference, .025), "difference_ci_high": np.quantile(difference, .975),
            "skill_ci_low": np.quantile(skill[finite], .025) if finite.any() else np.nan,
            "skill_ci_high": np.quantile(skill[finite], .975) if finite.any() else np.nan,
            "finite_skill_replicates": int(finite.sum()), "replicates": replicates, "seed": seed}


def coverage_table(windows, gaps, means):
    yesterday = np.isfinite(windows.history_raw[:, -1])
    mean_available = np.isfinite(means.athlete_means.reindex(windows.athlete_id).to_numpy(float))
    rows = []
    for i, v in enumerate(WELLNESS):
        rows.append({"variable": v, "windows": len(yesterday), "strict_yesterday_count": int(yesterday[:, i].sum()),
                     "strict_yesterday_fraction": yesterday[:, i].mean(),
                     "last_in_window_count": int(np.isfinite(gaps[:, i]).sum()),
                     "athlete_mean_fallback_count": int((np.isnan(gaps[:, i]) & mean_available[:, i]).sum()),
                     "population_mean_fallback_count": int((np.isnan(gaps[:, i]) & ~mean_available[:, i]).sum()),
                     "gap_1": int((gaps[:, i] == 1).sum()),
                     "gap_2_3": int(((gaps[:, i] >= 2) & (gaps[:, i] <= 3)).sum()),
                     "gap_4_7": int((gaps[:, i] >= 4).sum()),
                     "no_in_window_reference": int(np.isnan(gaps[:, i]).sum())})
    rows.append({"variable": "ALL", "windows": len(yesterday),
                 "strict_yesterday_count": int(yesterday.all(1).sum()),
                 "strict_yesterday_fraction": yesterday.all(1).mean(),
                 "last_in_window_count": int(np.isfinite(gaps).all(1).sum())})
    return pd.DataFrame(rows)


def change_metrics(y, pred, history, ids, min_pairs=10):
    """Adjacent actual reports only. Delta MAE equals level MAE on these keys."""
    rows = []
    yesterday = history[:, -1]
    for i, variable in enumerate(WELLNESS):
        eligible = np.isfinite(yesterday[:, i])
        truth = y[eligible, i] - yesterday[eligible, i]
        prediction = pred[eligible, i] - yesterday[eligible, i]
        athlete = ids[eligible]
        correlations, insufficient, constant_truth, constant_prediction = [], 0, 0, 0
        for a in np.unique(athlete):
            take = athlete == a
            if take.sum() < min_pairs:
                insufficient += 1
            elif truth[take].std() < 1e-9:
                constant_truth += 1
            elif prediction[take].std() < 1e-9:
                constant_prediction += 1
                correlations.append(0.)
            else:
                correlations.append(float(np.corrcoef(truth[take], prediction[take])[0, 1]))
        true_direction = np.sign(truth)
        pred_direction = np.sign(np.where(np.abs(prediction) < 1e-8, 0., prediction))
        classes = np.unique(true_direction)
        balanced = [np.mean(pred_direction[true_direction == c] == c) for c in classes]
        row = {"variable": variable, "adjacent_pairs": int(eligible.sum()),
               "adjacent_athletes": len(np.unique(athlete)), "correlation_support_athletes": len(correlations),
               "excluded_insufficient_pairs": insufficient, "excluded_constant_true_change": constant_truth,
               "constant_predicted_change_scored_zero": constant_prediction,
               "equal_athlete_change_correlation": np.mean(correlations) if correlations else np.nan,
               "sample_direction_accuracy": np.mean(pred_direction == true_direction) if len(truth) else np.nan,
               "sample_balanced_direction_accuracy": np.mean(balanced) if balanced else np.nan,
               "supported_direction_classes": len(classes)}
        error = prediction - truth
        for name, take in [("changed", truth != 0), ("unchanged", truth == 0)]:
            row[f"{name}_pairs"] = int(take.sum())
            row[f"{name}_sample_MAE_raw"] = np.abs(error[take]).mean() if take.any() else np.nan
            row[f"{name}_sample_RMSE_raw"] = np.sqrt(np.square(error[take]).mean()) if take.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_change_correlation_intervals(y, pred, reference, history, ids, replicates=1000, seed=1729, min_pairs=10):
    """Whole-athlete paired delta-correlation intervals, common truth support.

    Both deltas subtract the same yesterday. This shared reference can induce
    correlation even for a constant level forecast; compare train means too.
    """
    athletes = np.unique(ids)
    correlation = np.full((2, len(athletes), 7), np.nan)
    yesterday = history[:, -1]
    for a, athlete in enumerate(athletes):
        for v in range(7):
            take = (ids == athlete) & np.isfinite(yesterday[:, v])
            true = y[take, v] - yesterday[take, v]
            if len(true) < min_pairs or true.std() < 1e-9:
                continue
            for m, p in enumerate([pred, reference]):
                change = p[take, v] - yesterday[take, v]
                correlation[m, a, v] = 0. if change.std() < 1e-9 else np.corrcoef(true, change)[0, 1]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(athletes), size=(replicates, len(athletes)))
    sampled = correlation[:, draws, :]
    valid = np.isfinite(sampled)
    sums = np.where(valid, sampled, 0.).sum(2)
    counts = valid.sum(2)
    averages = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    supported = np.isfinite(correlation[0]).sum(0)
    points = np.divide(np.nansum(correlation, axis=1), supported[None, :],
                       out=np.full((2, 7), np.nan), where=supported[None, :] > 0)
    difference = averages[0] - averages[1]
    rows = []
    for v, name in enumerate(WELLNESS):
        finite = np.isfinite(difference[:, v])
        rows.append({"variable": name, "support_athletes": int(supported[v]),
                     "model_change_correlation": points[0, v], "reference_change_correlation": points[1, v],
                     "difference": points[0, v]-points[1, v],
                     "difference_ci_low": np.quantile(difference[finite, v], .025) if finite.any() else np.nan,
                     "difference_ci_high": np.quantile(difference[finite, v], .975) if finite.any() else np.nan,
                     "replicates": replicates, "finite_replicates": int(finite.sum()), "seed": seed})
    # Aggregate endpoint requires support for ALL seven variables in a draw.
    finite = np.isfinite(difference).all(1)
    aggregate = difference[finite].mean(1)
    rows.append({"variable": "ALL", "support_athletes": int(supported.min()),
                 "support_convention": "minimum per-variable support; see seven variable rows",
                 "model_change_correlation": points[0].mean(), "reference_change_correlation": points[1].mean(),
                 "difference": (points[0]-points[1]).mean(),
                 "difference_ci_low": np.quantile(aggregate, .025) if len(aggregate) else np.nan,
                 "difference_ci_high": np.quantile(aggregate, .975) if len(aggregate) else np.nan,
                 "replicates": replicates, "finite_replicates": int(finite.sum()), "seed": seed})
    return pd.DataFrame(rows)
