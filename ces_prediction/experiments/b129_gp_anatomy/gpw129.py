"""B129 mathematical core: the causal-GP posterior mean written as weights on the visible values.

The causal GP of baselines_interpolation.predict_gp_causal keeps the 16 nearest past values (t_i, v_i), standardizes
them within the set (mu = mean v, sd = std v), and selects per sample one (ls, noise) from the 5 x 4 grid by exact log
marginal likelihood (strict '>' argmax, first maximum wins). Its posterior mean is

    pred = mu + sd * k*^T (K + (noise + jitter) I)^-1 (v - mu) / sd
         = mu + sum_i w_i (v_i - mu),        w = (K + (noise + jitter) I)^-1 k*
         = (1 - sumw) mu + sum_i w_i v_i,    sumw = sum_i w_i.

The weights depend on the times only (and on the selected ls, noise), not on the values. With the neighbours ordered
by time, H the most recent value, v2 the second most recent and w1, w2 their weights:

    pred = H + R_c + S_c + Q_c
    a = w1 + w2,  b = -w2
    R_c = -(1 - a)(H - mu)                 reversion of the level towards the 16-point mean
    S_c = b (H - v2)                       slope carried from the last two values
    Q_c = sum_{i >= 3} w_i (v_i - mu)      the remaining neighbours

(pred = mu + w1(H - mu) + w2(v2 - mu) + Q_c; expanding H + R_c + S_c gives the same first three terms).

The part (1 - sumw) of the weight that the neighbours do not take goes to the constant mu. Two deterministic causal
variants put it on another constant, with the same selected (ls, noise) and the same w (no new fit, no selection):

    pred_hprior = H     + sum_i w_i (v_i - H)      = (1 - sumw) H     + sum_i w_i v_i    (prior mean = last value)
    pred_ok     = m_gls + sum_i w_i (v_i - m_gls)  = (1 - sumw) m_gls + sum_i w_i v_i    (ordinary kriging)
    m_gls = 1^T A^-1 v / 1^T A^-1 1,  A = K + (noise + jitter) I

Both write the prediction as weights that sum to one.
No data access; pure functions only.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ces_prediction/
import baselines_interpolation as B  # noqa: E402

try:
    from scipy.linalg import cho_factor, cho_solve
except ImportError:  # pragma: no cover - B._HAVE_GP is False then, and callers refuse to run
    cho_factor = cho_solve = None

GRID = tuple((ls, noise) for ls in B._GP_LS_GRID for noise in B._GP_NOISE_GRID)  # loop order of _gp_fit_predict
CASES = ('gp', 'constant', 'fallback_single', 'fallback_nonfinite', 'no_past')
VARIANTS = ('hprior', 'ok')        # pred_hprior, pred_ok of mean_variants


def _matern_parts(t, target_time, ls):
    dist = np.abs(t[:, None] - t[None, :])
    dist_star = np.abs(t - target_time)
    return B._matern32(dist, ls), B._matern32(dist_star, ls)


def solve_fixed(t, target_time, ls, noise):
    """(w, u1) with w = A^-1 k* and u1 = A^-1 1, A = K + (noise + jitter) I, for fixed (ls, noise), aligned to the
    order of t (unit signal variance; one Cholesky factorization)."""
    t = np.asarray(t, dtype=np.float64)
    k0, k_star = _matern_parts(t, target_time, ls)
    c, low = cho_factor(k0 + (noise + B._GP_JITTER) * np.eye(len(t)), lower=True)
    return cho_solve((c, low), k_star), cho_solve((c, low), np.ones(len(t)))


def weights_fixed(t, target_time, ls, noise):
    """w = (K + (noise + jitter) I)^-1 k* for fixed (ls, noise), aligned to the order of t (unit signal variance)."""
    return solve_fixed(t, target_time, ls, noise)[0]


def _record(case, n, mu=float('nan'), sd=float('nan')):
    return {'case': case, 'mu': mu, 'sd': sd, 'ls': float('nan'), 'noise': float('nan'), 'lml': float('nan'),
            'grid_index': -1, 'w': np.zeros(n), 'u1': np.full(n, np.nan), 'pred_selected': float('nan'),
            'pred_w': float('nan'), 'pred_grid': np.full(len(GRID), np.nan), 'grid': [list(g) for g in GRID]}


def _last_weight(t):
    w = np.zeros(len(t))
    if len(t):
        w[int(np.argsort(t, kind='stable')[-1])] = 1.0
    return w


def gp_weights(t, v, target_time):
    """Mirror of baselines_interpolation._gp_fit_predict that also returns the weights of the selected fit.

    pred_selected equals _gp_fit_predict(t, v, target_time); pred_w = mu + w @ (v - mu) is the same mean written as
    weights; pred_grid holds mu + sd * k*^T alpha of every grid point (physical units, NaN where the factorization
    failed), in the order GRID. case 'constant' when sd <= 0 (pred = mu), 'fallback_nonfinite' when no grid point
    gives a finite prediction (the frozen code then returns NaN and its caller falls back to persistence).
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = len(t)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd <= 0.0:
        rec = _record('constant', n, mu, sd)
        rec['w'] = _last_weight(t)
        rec['pred_selected'] = mu
        rec['pred_w'] = mu
        return rec
    y = (v - mu) / sd
    dist = np.abs(t[:, None] - t[None, :])
    dist_star = np.abs(t - target_time)
    eye = np.eye(n)
    best_lml = -np.inf
    best_pred = np.nan
    best = None
    pred_grid = np.full(len(GRID), np.nan)
    g = 0
    for ls in B._GP_LS_GRID:
        k0 = B._matern32(dist, ls)
        k_star = B._matern32(dist_star, ls)
        for noise in B._GP_NOISE_GRID:
            try:
                c, low = cho_factor(k0 + (noise + B._GP_JITTER) * eye, lower=True)
            except np.linalg.LinAlgError:  # pragma: no cover - jitter guards this
                g += 1
                continue
            alpha = cho_solve((c, low), y)
            lml = (-0.5 * float(y @ alpha)
                   - float(np.sum(np.log(np.diag(c))))
                   - 0.5 * n * np.log(2.0 * np.pi))
            p = float(k_star @ alpha)
            pred_grid[g] = mu + sd * p
            if lml > best_lml:
                best_lml = lml
                best_pred = p
                best = (ls, noise, g)
            g += 1
    if not np.isfinite(best_pred):
        rec = _record('fallback_nonfinite', n, mu, sd)
        rec['w'] = _last_weight(t)
        rec['pred_grid'] = pred_grid
        return rec
    ls, noise, gsel = best
    w, u1 = solve_fixed(t, target_time, ls, noise)
    rec = _record('gp', n, mu, sd)
    rec.update({'ls': float(ls), 'noise': float(noise), 'lml': float(best_lml), 'grid_index': int(gsel), 'w': w,
                'u1': u1,
                'pred_selected': mu + sd * best_pred, 'pred_w': mu + float(w @ (v - mu)), 'pred_grid': pred_grid})
    return rec


def causal_weights(times, values, target_time):
    """Mirror of baselines_interpolation.predict_gp_causal with weights.

    Same neighbour selection (past = times < target; the 16 nearest past by target-time distance, argsort as the
    frozen code). Returns the gp_weights record plus 'keep' (positions in the input), 't', 'v' (the kept set, in the
    order the GP sees it) and 'pred' (equal to predict_gp_causal). Cases: 'no_past' (pred NaN), 'fallback_single'
    (one past value, pred = persistence), 'constant', 'fallback_nonfinite' (pred = persistence), 'gp'.
    """
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    past = times < target_time
    if not np.any(past):
        rec = _record('no_past', 0)
        rec.update({'keep': np.zeros(0, dtype=np.int64), 't': np.zeros(0), 'v': np.zeros(0), 'pred': float('nan')})
        return rec
    p_idx = np.flatnonzero(past)
    keep = p_idx[np.argsort(target_time - times[p_idx])[:B._GP_MAX_SIDE]]
    t = times[keep]
    v = values[keep]
    if len(t) < 2:
        pers = B.predict_persistence(times, values, target_time)
        rec = _record('fallback_single', len(t), float(v[0]), 0.0)
        rec.update({'w': _last_weight(t), 'pred_selected': pers, 'pred_w': pers})
        rec.update({'keep': keep, 't': t, 'v': v, 'pred': pers})
        return rec
    rec = gp_weights(t, v, target_time)
    if rec['case'] == 'fallback_nonfinite':
        pers = B.predict_persistence(times, values, target_time)
        rec['pred_selected'] = pers
        rec['pred_w'] = pers
        rec['pred'] = pers
    else:
        rec['pred'] = rec['pred_selected']
    rec.update({'keep': keep, 't': t, 'v': v})
    return rec


def components(t, v, w, mu, pred, case='gp'):
    """Level/slope/remainder split of pred with the neighbours ordered by time.

    Identity (case 'gp'): pred = H + R_c + S_c + Q_c and pred = (1 - sumw) mu + sum w_i v_i, where pred is the
    weight form mu + w @ (v - mu). For 'constant' and the fallbacks the prediction is the last value: w1 = 1, the
    other weights 0, components 0; sumw = 1 for the fallbacks and NaN for 'constant'.
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    nan = float('nan')
    if len(t) == 0:
        return {'H': nan, 'v2': nan, 'sumw': nan, 'w1': nan, 'w2': nan, 'a': nan, 'b': nan,
                'R_c': nan, 'S_c': nan, 'Q_c': nan, 'identity_residual': nan}
    order = np.argsort(t, kind='stable')
    tt, vv, ww = t[order], v[order], w[order]
    H = float(vv[-1])
    if case != 'gp':
        return {'H': H, 'v2': float(vv[-2]) if len(vv) >= 2 else nan,
                'sumw': nan if case == 'constant' else 1.0, 'w1': 1.0, 'w2': 0.0, 'a': 1.0, 'b': 0.0,
                'R_c': 0.0, 'S_c': 0.0, 'Q_c': 0.0, 'identity_residual': float(pred) - H}
    v2 = float(vv[-2])
    w1, w2 = float(ww[-1]), float(ww[-2])
    a = w1 + w2
    b = -w2
    R_c = -(1.0 - a) * (H - mu)
    S_c = b * (H - v2)
    Q_c = float(np.sum(ww[:-2] * (vv[:-2] - mu)))
    return {'H': H, 'v2': v2, 'sumw': float(np.sum(w)), 'w1': w1, 'w2': w2, 'a': a, 'b': b,
            'R_c': R_c, 'S_c': S_c, 'Q_c': Q_c, 'identity_residual': float(pred) - (H + R_c + S_c + Q_c)}


def mean_variants(t, v, w, u1, pred, case='gp'):
    """The two deterministic causal variants of the module docstring, from the same w (and u1 = A^-1 1).

    pred_hprior = H + w @ (v - H) and pred_ok = m_gls + w @ (v - m_gls), m_gls = u1 @ v / sum(u1). For any case other
    than 'gp' both equal pred (the frozen prediction) and m_gls is NaN. No fit and no selection: the (ls, noise) and
    w are those the frozen causal GP selected.
    """
    nan = float('nan')
    t = np.asarray(t, dtype=np.float64)
    if case != 'gp' or len(t) < 2:
        return {'pred_hprior': float(pred), 'pred_ok': float(pred), 'm_gls': nan}
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    H = float(v[int(np.argsort(t, kind='stable')[-1])])
    m_gls = float(u1 @ v) / float(np.sum(u1))
    return {'pred_hprior': H + float(w @ (v - H)), 'pred_ok': m_gls + float(w @ (v - m_gls)), 'm_gls': m_gls}
