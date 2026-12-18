"""Idea 1: baseline-anchored readouts. Hyperparameters chosen on the inner slice, then refit on all training targets.

Variants (Ridge and 32-unit MLP families unless stated)
  plain      readout on the representation (diagnostics recipe)
  residual   target = y - 7-day mean (frozen calendar_baselines definition); prediction + 7-day mean
  baseline   representation + [7-day mean, persistence, athlete training mean] (21 columns) as inputs
  blend      (1 - w_v) * plain + w_v * 7-day mean, w_v in {0, 0.1, ..., 1} per target chosen on the inner slice
  offset     plain + per-athlete offset sum(residual) / (n_a + k), k in {0, 5, 20, 50, 100, 200, inf} chosen on the
             inner slice; residuals are the readout's own fit-set residuals; athletes without fit data get 0
Selection: fit on inner-train, choose on the inner slice ("inner score" = the chosen setting's inner-slice MAE).
Final: refit on all training targets with the chosen settings (encoder representations of the final encoder).
"""
import numpy as np

from confirmation import metric
from diagnostics.lib import Standardizer, _predict, _train_mlp
from synth_v0.calendar_baselines import athlete_weights, fit_ridge

GRID_A = (0.01, 0.1, 1., 10., 100., 1000., 1e4, 1e5)
GRID_W = np.round(np.arange(0, 1.01, 0.1), 2)
GRID_K = (0., 5., 20., 50., 100., 200., np.inf)
VARIANTS = ("plain", "residual", "baseline", "blend", "offset")


def _ridge_select(X, y, ids, Xv, yv, idv, sd):
    st = Standardizer(X, ids)
    r = fit_ridge(st(X), y, ids, st(Xv), yv, idv, sd, alphas=GRID_A)
    return r.alphas, st, r


def _ridge_fit(X, y, ids, alphas, sd):
    st = Standardizer(X, ids)
    xs, coef, icpt = st(X), np.zeros((X.shape[1], 7)), np.zeros(7)
    for a in np.unique(alphas):
        r = fit_ridge(xs, y, ids, xs[:2], y[:2], ids[:2], sd, alphas=[a])
        cols = alphas == a
        coef[:, cols], icpt[cols] = r.coefficients[:, cols], r.intercept[cols]
    return lambda Z: st(Z) @ coef + icpt


def _mlp_select(X, y, ids, Xv, yv, idv, sd, seed=0, max_epochs=100):
    st = Standardizer(X, ids)
    tm, ts = np.average(y, 0, weights=athlete_weights(ids)), sd
    model, ep = _train_mlp(st(X), (y - tm) / ts, athlete_weights(ids), seed, max_epochs, monitor=(st(Xv), yv, idv, tm, ts))
    return ep, (lambda Z: _predict(model, st(Z), tm, ts))


def _mlp_fit(X, y, ids, epochs, sd, seed=0):
    st = Standardizer(X, ids)
    tm, ts = np.average(y, 0, weights=athlete_weights(ids)), sd
    model, _ = _train_mlp(st(X), (y - tm) / ts, athlete_weights(ids), seed, epochs)
    return lambda Z: _predict(model, st(Z), tm, ts)


def _offsets(res, ids, k):
    ids = np.asarray(ids, str)
    if np.isinf(k):
        return {}
    return {a: res[ids == a].sum(0) / ((ids == a).sum() + k) for a in np.unique(ids)}


def _apply_offsets(p, ids, off):
    return p + np.array([off.get(a, np.zeros(7)) for a in np.asarray(ids, str)])


def _base_fit(family, X, y, ids, Xv, yv, idv, sd):
    """Select on (X, Xv); returns (hp, predictor fitted on X)."""
    if family == "ridge":
        alphas, _, _ = _ridge_select(X, y, ids, Xv, yv, idv, sd)
        return alphas, _ridge_fit(X, y, ids, alphas, sd)
    ep, fn = _mlp_select(X, y, ids, Xv, yv, idv, sd)
    return ep, fn


def _final(family, hp, X, y, ids, sd):
    return _ridge_fit(X, y, ids, hp, sd) if family == "ridge" else _mlp_fit(X, y, ids, hp, sd)


def run_variant(variant, family, sel, fin, sd):
    """sel/fin: dicts with Z_fit, Z_eval, y_fit, y_eval, ids_fit, ids_eval, B_fit, B_eval (B = [r7, persistence, ath mean]).
    sel = inner-train -> inner slice (selection encoder); fin = all training -> validation (final encoder).
    Returns (inner score, hyperparameters, validation predictions)."""
    def X(d, part):
        return np.hstack([d[f"Z_{part}"], d[f"B_{part}"]]) if variant == "baseline" else d[f"Z_{part}"]

    def r7(d, part):
        return d[f"B_{part}"][:, :7]
    off_y = variant == "residual"
    ys = sel["y_fit"] - (r7(sel, "fit") if off_y else 0)
    yv = sel["y_eval"] - (r7(sel, "eval") if off_y else 0)
    hp, fn = _base_fit(family, X(sel, "fit"), ys, sel["ids_fit"], X(sel, "eval"), yv, sel["ids_eval"], sd)
    p_in = fn(X(sel, "eval")) + (r7(sel, "eval") if off_y else 0)
    extra = None
    if variant == "blend":
        w = np.zeros(7)
        for v in range(7):
            errs = [np.mean([np.abs(((1 - g) * p_in[:, v] + g * r7(sel, "eval")[:, v] - sel["y_eval"][:, v])[sel["ids_eval"] == a]).mean()
                             for a in np.unique(sel["ids_eval"])]) for g in GRID_W]
            w[v] = GRID_W[int(np.argmin(errs))]
        p_in, extra = (1 - w) * p_in + w * r7(sel, "eval"), w.tolist()
    if variant == "offset":
        res = sel["y_fit"] - fn(X(sel, "fit"))
        scores = [metric.score(sel["y_eval"], _apply_offsets(p_in, sel["ids_eval"], _offsets(res, sel["ids_fit"], k)), sel["ids_eval"], sd) for k in GRID_K]
        k = GRID_K[int(np.argmin(scores))]
        p_in, extra = _apply_offsets(p_in, sel["ids_eval"], _offsets(res, sel["ids_fit"], k)), float(k)
    inner = float(metric.score(sel["y_eval"], p_in, sel["ids_eval"], sd))
    # Final fit on all training targets with the chosen settings.
    yf = fin["y_fit"] - (r7(fin, "fit") if off_y else 0)
    fnf = _final(family, hp, X(fin, "fit"), yf, fin["ids_fit"], sd)
    p = fnf(X(fin, "eval")) + (r7(fin, "eval") if off_y else 0)
    if variant == "blend":
        p = (1 - np.array(extra)) * p + np.array(extra) * r7(fin, "eval")
    if variant == "offset":
        p = _apply_offsets(p, fin["ids_eval"], _offsets(fin["y_fit"] - fnf(X(fin, "fit")), fin["ids_fit"], extra))
    hp_out = hp.tolist() if hasattr(hp, "tolist") else hp
    return inner, {"base": hp_out, "extra": extra}, p
