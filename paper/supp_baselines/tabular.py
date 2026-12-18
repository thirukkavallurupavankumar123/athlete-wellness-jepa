"""Arms 1-3 (protocol §3, §5, §6): BPB selection, Elastic Net (squared loss) and LightGBM (regression_l1).
Runs in the supplementary environment only. Every choice is made on the inner slice; refits use the whole training side.
"""
import warnings

import numpy as np

from v2.models.readout import athlete_weights

from . import common as C
from . import features as FT

EN_ALPHAS = (0.001, 0.003, 0.01, 0.03, 0.1)
EN_L1 = (0.1, 0.5, 0.9)
LGB_LEAVES = (7, 31)
LGB_MIN_DATA = (20, 100)
LGB_MAX_ROUNDS, LGB_PATIENCE = 2000, 100


def answer_score(y, p, ids, sd, grid):
    """Selection criterion for one answer: equal-athlete mean of per-athlete mean |round(p) - y| / SD."""
    return float(C.answer_scores(np.asarray(y, float)[:, None], np.asarray(p, float)[:, None], ids, [sd], [grid])[0])


# ---------------------------------------------------------------- arm 1: BPB
def bpb(fd, dataset, ws_in, mem_in, mem_eval):
    """Per answer, the member with the lowest inner-slice score (ties: first in MEMBERS order). -> (pred, choice, scores)."""
    g = C.grids(fd, dataset)
    sd = np.asarray(fd.scaler.wellness_scale, float)
    y, ids = ws_in.y_raw.astype(float), ws_in.athlete_id.astype(str)
    sc = {m: C.answer_scores(y, mem_in[m], ids, sd, g) for m in FT.MEMBERS}
    pred, choice = np.empty_like(mem_eval[FT.MEMBERS[0]]), []
    for v in range(7):
        best = min(FT.MEMBERS, key=lambda m: (sc[m][v], FT.MEMBERS.index(m)))
        choice.append(best)
        pred[:, v] = mem_eval[best][:, v]
    return pred, choice, {m: s.tolist() for m, s in sc.items()}


# ---------------------------------------------------------------- arm 2: Elastic Net
def zscore_fit(X):
    mu, sd = X.mean(0), X.std(0)
    return mu, np.where(sd < 1e-6, 1.0, sd)


def en_fit_predict(X, y, w, Xp, alpha, l1):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet
    mu, sd = zscore_fit(X)
    m = ElasticNet(alpha=alpha, l1_ratio=l1, fit_intercept=True, max_iter=10000, tol=1e-4, selection="cyclic")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        m.fit((X - mu) / sd, y, sample_weight=w)
    n_warn = sum(issubclass(r.category, ConvergenceWarning) for r in rec)
    return m.predict((Xp - mu) / sd), n_warn


def en_answer(job):
    """One answer of one fold: 15 inner fits, choose, refit. -> dict with eval predictions (raw units)."""
    X_tr, X_ev, fd, dataset, v = job
    it, iv = fd.inner_fit, fd.inner_slice
    ytr = fd.train.y_std[:, v].astype(float)
    ids = fd.train.athlete_id.astype(str)
    sc = fd.scaler
    sd, mean = float(sc.wellness_scale[v]), float(sc.wellness_mean[v])
    g = C.grids(fd, dataset)[v]
    w_in, w_all = athlete_weights(ids[it]), athlete_weights(ids)
    scores, warn = {}, 0
    for a in EN_ALPHAS:
        for l1 in EN_L1:
            p, nw = en_fit_predict(X_tr[it], ytr[it], w_in, X_tr[iv], a, l1)
            warn += nw
            scores[(a, l1)] = answer_score(fd.train.y_raw[iv, v], p * sd + mean, ids[iv], sd, g)
    a, l1 = min(scores, key=lambda k: (scores[k], -k[0], -k[1]))
    p, nw = en_fit_predict(X_tr, ytr, w_all, X_ev, a, l1)
    return {"pred": p * sd + mean, "alpha": a, "l1_ratio": l1, "inner_score": scores[(a, l1)],
            "convergence_warnings_inner": warn, "convergence_warnings_refit": nw, "fits": len(scores) + 1}


# ---------------------------------------------------------------- arm 3: LightGBM
def lgb_params(seed, leaves, min_data):
    return {"objective": "regression_l1", "metric": "l1", "learning_rate": 0.05, "feature_fraction": 0.8,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 255, "num_threads": 1,
            "deterministic": True, "force_row_wise": True, "seed": seed, "verbose": -1,
            "num_leaves": leaves, "min_data_in_leaf": min_data}


def lgb_inner(X, y, w, Xv, yv, wv, params):
    import lightgbm as lgb
    dtr = lgb.Dataset(X, y, weight=w, params=params, free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, weight=wv, reference=dtr, params=params, free_raw_data=True)
    b = lgb.train(params, dtr, LGB_MAX_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(LGB_PATIENCE, verbose=False)])
    best = int(b.best_iteration)
    return b.predict(Xv, num_iteration=best), best


def lgb_refit(X, y, w, Xp, params, rounds):
    import lightgbm as lgb
    b = lgb.train(params, lgb.Dataset(X, y, weight=w, params=params, free_raw_data=True), rounds)
    return b.predict(Xp), int(b.current_iteration())


def lgb_answer(job):
    """One answer, one fold, one seed: 4 inner fits with early stopping, choose, refit for best_iter rounds."""
    X_tr, X_ev, fd, dataset, v, seed = job
    it, iv = fd.inner_fit, fd.inner_slice
    ytr = fd.train.y_std[:, v].astype(float)
    ids = fd.train.athlete_id.astype(str)
    sc = fd.scaler
    sd, mean = float(sc.wellness_scale[v]), float(sc.wellness_mean[v])
    g = C.grids(fd, dataset)[v]
    res = {}
    for leaves in LGB_LEAVES:
        for md in LGB_MIN_DATA:
            p, best = lgb_inner(X_tr[it], ytr[it], athlete_weights(ids[it]), X_tr[iv], ytr[iv], athlete_weights(ids[iv]),
                                lgb_params(seed, leaves, md))
            res[(leaves, md)] = (answer_score(fd.train.y_raw[iv, v], p * sd + mean, ids[iv], sd, g), best)
    leaves, md = min(res, key=lambda k: (res[k][0], k[0], -k[1]))
    rounds = res[(leaves, md)][1]
    p, done = lgb_refit(X_tr, ytr, athlete_weights(ids), X_ev, lgb_params(seed, leaves, md), rounds)
    if done != rounds:
        raise RuntimeError("refit did not run the chosen number of rounds")
    return {"pred": p * sd + mean, "num_leaves": leaves, "min_data_in_leaf": md, "best_iter": rounds,
            "inner_score": res[(leaves, md)][0], "grid_best_iters": {f"{k[0]}/{k[1]}": r[1] for k, r in res.items()},
            "fits": len(res) + 1}
