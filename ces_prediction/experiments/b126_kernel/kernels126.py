"""B126 causal-GP kernel arms: Matern 3/2 (current) vs Matern 5/2 vs 3/2+5/2 sum.

Three past-only (causal) Gaussian-process arms that share the EXACT local-fit
contract of `baselines_interpolation.predict_gp_causal` (PREREGISTRATION_W2.md
section 5): only the `_GP_MAX_SIDE` nearest PAST observed neighbors enter the
fit, values are standardized within the neighbor set (signal variance fixed at 1
in that space for the single-component arms), hyperparameters are chosen PER
SAMPLE by exact log marginal likelihood over a fixed grid using scipy
cho_factor/cho_solve with a `_GP_JITTER` guard, and the whole thing is
deterministic. The arms differ ONLY in the covariance kernel.

- Arm A (matern32): the CURRENT causal-GP kernel. It reuses
  `baselines_interpolation._matern32` by import (no copy, no modification) and
  the frozen grids `_GP_LS_GRID x _GP_NOISE_GRID`, so it reproduces
  `predict_gp_causal` numerically. `run126.py` spot-checks this equality as an
  internal consistency check.
- Arm B (matern52): k = (1 + a + a^2/3) * exp(-a) with a = sqrt(5)/ls * dist.
  Same grids as arm A.
- Arm C (matern32_plus_matern52): a sum of a Matern-3/2 component and a
  Matern-5/2 component, EACH with its own length scale and its own signal
  variance (a sum of PSD kernels is PSD). Because each component carries its own
  signal variance, the sum arm does NOT fix total signal variance at 1; the two
  variances are selected from an explicit grid defined in this module
  (`_SUM_SV32_GRID`, `_SUM_SV52_GRID`) together with the two length scales
  (`_SUM_LS32_GRID`, `_SUM_LS52_GRID`) and the noise (`_SUM_NOISE_GRID`). That
  grid is written verbatim into PREREGISTRATION_B126.md -- an open grid choice
  belongs in the registration, not discovered at readout.

All three arms keep the same NaN / fallback behaviour as `predict_gp_causal`:
NaN when no past observation exists (the `ar_local`/`persistence` condition, so
these arms never shrink the scored population), and a single past neighbor falls
back to persistence (which equals that value). CPU-only: the fit is a sequence
of small scipy Cholesky solves; nothing here touches torch or CUDA.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

# Reuse the frozen causal-GP building blocks WITHOUT modifying them. The B126
# arms import predict_gp_causal/_matern32/the grids/constants so the shared fit
# definition cannot drift from baselines_interpolation.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ces_prediction/
import baselines_interpolation as B  # noqa: E402
from baselines_interpolation import (  # noqa: E402
    _GP_JITTER,
    _GP_LS_GRID,
    _GP_MAX_SIDE,
    _GP_NOISE_GRID,
    _matern32,
    predict_gp_causal,
    predict_persistence,
)

# --- Sum-kernel (arm C) hyperparameter grid (explicit; mirrored verbatim into
# --- PREREGISTRATION_B126.md). Each component has its own length scale and its
# --- own signal variance; one shared white-noise variance. Lengths are the two
# --- shortest and two longest of the frozen _GP_LS_GRID so the 3/2 component can
# --- stay short-range while the 5/2 component captures a smoother trend; the
# --- signal-variance grid brackets unit variance (the single-component arms'
# --- fixed value) above and below. The product is
# --- 3 * 3 * 2 * 2 * 4 = 144 points evaluated by exact LML per sample.
_SUM_LS32_GRID = (0.005, 0.01, 0.02)        # Matern-3/2 component length scales [s]
_SUM_LS52_GRID = (0.02, 0.04, 0.08)         # Matern-5/2 component length scales [s]
_SUM_SV32_GRID = (0.5, 1.0)                 # Matern-3/2 component signal variance
_SUM_SV52_GRID = (0.5, 1.0)                 # Matern-5/2 component signal variance
_SUM_NOISE_GRID = _GP_NOISE_GRID            # white-noise variance (shared with arms A/B)


def _matern52(dist, length_scale):
    """Matern-5/2 correlation: k = (1 + a + a^2/3) exp(-a), a = sqrt(5)/ls * dist."""
    a = (np.sqrt(5.0) / length_scale) * dist
    return (1.0 + a + (a * a) / 3.0) * np.exp(-a)


def _lml_and_pred(kmat, k_star, y, n):
    """Exact log marginal likelihood and posterior mean for a standardized target
    `y` given the noisy kernel matrix `kmat` (= K + noise*I, already jittered by
    the caller) and the cross-covariance row `k_star`. Returns (lml, pred) or
    (None, None) when the Cholesky fails (jitter guards this on real data)."""
    try:
        c, low = cho_factor(kmat, lower=True)
    except np.linalg.LinAlgError:  # pragma: no cover - jitter guards this
        return None, None
    alpha = cho_solve((c, low), y)
    lml = (-0.5 * float(y @ alpha)
           - float(np.sum(np.log(np.diag(c))))
           - 0.5 * n * np.log(2.0 * np.pi))
    pred = float(k_star @ alpha)
    return lml, pred


def _past_neighbors(times, values, target_time):
    """The `_GP_MAX_SIDE` nearest PAST observed neighbors, mirroring
    predict_gp_causal. Returns (t, v) or None when there is no past observation
    (so the caller returns NaN exactly as predict_gp_causal does)."""
    past = times < target_time
    if not np.any(past):
        return None
    p_idx = np.flatnonzero(past)
    keep = p_idx[np.argsort(target_time - times[p_idx])[:_GP_MAX_SIDE]]
    return times[keep], values[keep]


def _fit_single(t, v, target_time, corr_fn, ls_grid, noise_grid):
    """Standardized single-component GP (signal variance fixed at 1 in the
    standardized space, exactly as _gp_fit_predict) selected per sample by exact
    LML over `ls_grid x noise_grid`. `corr_fn(dist, ls)` is the correlation
    function (_matern32 or _matern52). Returns the physical-space posterior mean,
    or NaN when every grid point fails."""
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd <= 0.0:  # constant neighborhood: posterior mean is that value
        return mu
    y = (v - mu) / sd
    n = len(t)
    dist = np.abs(t[:, None] - t[None, :])
    dist_star = np.abs(t - target_time)
    eye = np.eye(n)
    best_lml = -np.inf
    best_pred = np.nan
    for ls in ls_grid:
        k0 = corr_fn(dist, ls)
        k_star = corr_fn(dist_star, ls)
        for noise in noise_grid:
            lml, pred = _lml_and_pred(k0 + (noise + _GP_JITTER) * eye, k_star, y, n)
            if lml is not None and lml > best_lml:
                best_lml = lml
                best_pred = pred
    if not np.isfinite(best_pred):
        return np.nan
    return mu + sd * best_pred


def _fit_sum(t, v, target_time):
    """Standardized sum-kernel GP (Matern-3/2 + Matern-5/2). Each component has
    its own length scale and its own signal variance; one shared white-noise
    variance. Standardization matches the single-component arms (mean/std of the
    neighbor values); the two signal variances scale the two PSD components in
    the standardized space. Per-sample exact-LML selection over the explicit
    module grid. Returns the physical-space posterior mean, or NaN on failure."""
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd <= 0.0:
        return mu
    y = (v - mu) / sd
    n = len(t)
    dist = np.abs(t[:, None] - t[None, :])
    dist_star = np.abs(t - target_time)
    eye = np.eye(n)
    # Precompute the correlation matrices per length scale (reused across the
    # signal-variance / noise loops) so the 144-point grid stays cheap.
    corr32 = {ls: _matern32(dist, ls) for ls in _SUM_LS32_GRID}
    corr32_star = {ls: _matern32(dist_star, ls) for ls in _SUM_LS32_GRID}
    corr52 = {ls: _matern52(dist, ls) for ls in _SUM_LS52_GRID}
    corr52_star = {ls: _matern52(dist_star, ls) for ls in _SUM_LS52_GRID}
    best_lml = -np.inf
    best_pred = np.nan
    for ls32 in _SUM_LS32_GRID:
        k32 = corr32[ls32]
        k32_star = corr32_star[ls32]
        for ls52 in _SUM_LS52_GRID:
            k52 = corr52[ls52]
            k52_star = corr52_star[ls52]
            for sv32 in _SUM_SV32_GRID:
                for sv52 in _SUM_SV52_GRID:
                    k0 = sv32 * k32 + sv52 * k52
                    k_star = sv32 * k32_star + sv52 * k52_star
                    for noise in _SUM_NOISE_GRID:
                        lml, pred = _lml_and_pred(
                            k0 + (noise + _GP_JITTER) * eye, k_star, y, n
                        )
                        if lml is not None and lml > best_lml:
                            best_lml = lml
                            best_pred = pred
    if not np.isfinite(best_pred):
        return np.nan
    return mu + sd * best_pred


def predict_gp_causal_matern32(times, values, target_time):
    """Arm A -- the CURRENT causal-GP kernel (Matern 3/2 + white noise).

    Reuses _matern32 and the frozen _GP_LS_GRID x _GP_NOISE_GRID, so it
    reproduces baselines_interpolation.predict_gp_causal numerically (verified by
    run126.py's spot check). Kept as a separate callable only so the three arms
    share one dispatch surface in this module."""
    if not B._HAVE_GP:
        return np.nan
    nb = _past_neighbors(times, values, target_time)
    if nb is None:
        return np.nan
    t, v = nb
    if len(t) < 2:
        return predict_persistence(times, values, target_time)
    pred = _fit_single(t, v, target_time, _matern32, _GP_LS_GRID, _GP_NOISE_GRID)
    if not np.isfinite(pred):
        return predict_persistence(times, values, target_time)
    return pred


def predict_gp_causal_matern52(times, values, target_time):
    """Arm B -- Matern 5/2 + white noise, same causal contract and grids as arm A."""
    if not B._HAVE_GP:
        return np.nan
    nb = _past_neighbors(times, values, target_time)
    if nb is None:
        return np.nan
    t, v = nb
    if len(t) < 2:
        return predict_persistence(times, values, target_time)
    pred = _fit_single(t, v, target_time, _matern52, _GP_LS_GRID, _GP_NOISE_GRID)
    if not np.isfinite(pred):
        return predict_persistence(times, values, target_time)
    return pred


def predict_gp_causal_sum(times, values, target_time):
    """Arm C -- Matern 3/2 + Matern 5/2 sum (own length scale AND signal variance
    per component) + white noise, same causal contract; grid = the explicit
    module constants (mirrored in PREREGISTRATION_B126.md)."""
    if not B._HAVE_GP:
        return np.nan
    nb = _past_neighbors(times, values, target_time)
    if nb is None:
        return np.nan
    t, v = nb
    if len(t) < 2:
        return predict_persistence(times, values, target_time)
    pred = _fit_sum(t, v, target_time)
    if not np.isfinite(pred):
        return predict_persistence(times, values, target_time)
    return pred


# Arm name -> predictor. All three target the causal GP (gp_causal) only;
# acausal gp / offline GP / PCHIP and the other baselines are untouched.
ARMS = {
    "matern32": predict_gp_causal_matern32,
    "matern52": predict_gp_causal_matern52,
    "matern32_plus_matern52": predict_gp_causal_sum,
}

# The reference callable the matern32 arm must reproduce (internal consistency).
REFERENCE_MATERN32 = predict_gp_causal
