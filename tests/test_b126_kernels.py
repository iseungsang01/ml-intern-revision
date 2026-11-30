"""B126 kernel arms (kernels126.py) and readout logic (report126.py).

Formula-level checks only; no shot data is read. The neighbor sets below are
small hand-built arrays in the style of test_baselines_interpolation.py.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "ces_prediction"))
sys.path.insert(0, str(_ROOT / "ces_prediction" / "experiments" / "b126_kernel"))

import baselines_interpolation as B  # noqa: E402
import kernels126 as K  # noqa: E402
import report126 as R  # noqa: E402

needs_gp = pytest.mark.skipif(not B._HAVE_GP, reason="scipy GP helpers unavailable")


def test_matern52_closed_form_values():
    ls = 0.02
    dist = np.array([0.0, ls, 2.5 * ls])
    a = np.sqrt(5.0) * np.array([0.0, 1.0, 2.5])
    expected = (1.0 + a + a * a / 3.0) * np.exp(-a)
    got = K._matern52(dist, ls)
    assert got[0] == pytest.approx(1.0, abs=1e-15)
    # (1 + sqrt5 + 5/3) * exp(-sqrt5) at dist == ls
    assert got[1] == pytest.approx((1.0 + np.sqrt(5.0) + 5.0 / 3.0) * np.exp(-np.sqrt(5.0)), rel=1e-12)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_matern52_smoother_than_matern32_near_zero():
    # Matern 5/2 is twice differentiable at 0: its decay at small distance is
    # quadratic, so it stays above Matern 3/2 for the same length scale.
    ls = 0.04
    d = np.array([1e-4, 1e-3, 5e-3])
    assert np.all(K._matern52(d, ls) > B._matern32(d, ls))


def test_sum_kernel_gram_is_psd():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 0.2, size=16))
    dist = np.abs(t[:, None] - t[None, :])
    for ls32 in K._SUM_LS32_GRID:
        for ls52 in K._SUM_LS52_GRID:
            for sv32 in K._SUM_SV32_GRID:
                for sv52 in K._SUM_SV52_GRID:
                    g = sv32 * B._matern32(dist, ls32) + sv52 * K._matern52(dist, ls52)
                    np.testing.assert_allclose(g, g.T, atol=0.0)
                    assert np.linalg.eigvalsh(g).min() > -1e-10


def test_sum_grid_matches_registration():
    assert K._SUM_LS32_GRID == (0.005, 0.01, 0.02)
    assert K._SUM_LS52_GRID == (0.02, 0.04, 0.08)
    assert K._SUM_SV32_GRID == (0.5, 1.0)
    assert K._SUM_SV52_GRID == (0.5, 1.0)
    assert K._SUM_NOISE_GRID == B._GP_NOISE_GRID == (1e-4, 1e-3, 1e-2, 1e-1)
    n = (len(K._SUM_LS32_GRID) * len(K._SUM_LS52_GRID) * len(K._SUM_SV32_GRID)
         * len(K._SUM_SV52_GRID) * len(K._SUM_NOISE_GRID))
    assert n == 144


def _neighbor_sets():
    """(times, values, target_time) cases: smooth ramp, noisy, >16 past points
    (exercises the _GP_MAX_SIDE cut), past+future mix, constant values."""
    rng = np.random.default_rng(1)
    t = np.arange(0.0, 0.25, 0.01)
    cases = [
        (t[:10], 1000.0 + 50.0 * t[:10], 0.105),
        (t[:10], 1000.0 + rng.normal(0.0, 20.0, 10), 0.095),
        (t, 800.0 + 30.0 * np.sin(40.0 * t), 0.2505),
        (t, 900.0 + 10.0 * t, 0.123),           # future points present; arms must ignore them
        (t[:5], np.full(5, 1234.0), 0.06),       # constant neighborhood
    ]
    return cases


@needs_gp
def test_matern32_arm_equals_predict_gp_causal():
    for times, values, tt in _neighbor_sets():
        a = K.predict_gp_causal_matern32(times, values, tt)
        r = B.predict_gp_causal(times, values, tt)
        assert np.isfinite(a)
        assert a == pytest.approx(r, abs=1e-9)
    assert K.ARMS["matern32"] is K.predict_gp_causal_matern32
    assert K.REFERENCE_MATERN32 is B.predict_gp_causal


@needs_gp
@pytest.mark.parametrize("arm", ["matern32", "matern52", "matern32_plus_matern52"])
def test_arms_nan_without_past_and_persistence_with_one(arm):
    f = K.ARMS[arm]
    times = np.array([0.02, 0.03])
    values = np.array([5.0, 6.0])
    assert np.isnan(f(times, values, 0.01))                # no past observation
    one = f(np.array([0.0, 0.03]), np.array([7.0, 9.0]), 0.01)
    assert one == pytest.approx(7.0)                      # single past -> persistence


@needs_gp
@pytest.mark.parametrize("arm", ["matern52", "matern32_plus_matern52"])
def test_variant_arms_causal_and_finite(arm):
    f = K.ARMS[arm]
    for times, values, tt in _neighbor_sets():
        p = f(times, values, tt)
        assert np.isfinite(p)
        # Future points must not change the prediction.
        past = times < tt
        assert p == pytest.approx(f(times[past], values[past], tt), abs=1e-12)
    # Constant neighborhood returns that value.
    assert f(np.arange(5) * 0.01, np.full(5, 1234.0), 0.06) == pytest.approx(1234.0)


def _contrast(point, lo, hi):
    return {"skill_point": point, "skill_ci95": [lo, hi]}


def _report(ti, vt):
    """Minimal B126-shaped dict for the readout logic (no data values)."""
    def pt(c):
        return {"n": 1, "rmse": {a: 1.0 for a in ("matern32",) + R.VARIANTS},
                "contrasts": {"matern52_vs_matern32": c[0],
                              "matern32_plus_matern52_vs_matern32": c[1],
                              "matern32_plus_matern52_vs_matern52": c[2]}}
    return {"batch": "B126", "split": "val", "note": "x",
            "consistency_matern32_vs_predict_gp_causal": {"ok": True},
            "per_target": {"CES_TI": pt(ti), "CES_VT": pt(vt)}}


def test_report_judgement_rules():
    null = _contrast(0.001, -0.01, 0.01)
    pos = _contrast(0.02, 0.005, 0.03)
    neg = _contrast(-0.02, -0.03, -0.004)
    rep = _report((pos, neg, pos), (null, null, pos))
    R.validate(rep)
    j = R.judge(rep)
    assert j["targets"]["CES_TI"]["status"] == "SUPPORTED"
    assert j["targets"]["CES_TI"]["arms"]["matern52"]["reading"] == "variant_lower_error"
    assert j["targets"]["CES_TI"]["arms"]["matern32_plus_matern52"]["reading"] == "baseline_lower_error"
    # The sum-vs-5/2 contrast does not decide S2 or the branch.
    assert j["targets"]["CES_VT"]["status"] == "NOT SUPPORTED"
    assert j["branch"] == "POSITIVE"
    assert j["max_abs_point_vs_matern32"] == pytest.approx(0.02)

    j2 = R.judge(_report((null, pos, null), (null, null, pos)))
    assert j2["targets"]["CES_TI"]["status"] == "PARTIAL"
    j3 = R.judge(_report((null, null, pos), (null, null, neg)))
    assert j3["branch"] == "NEGATIVE"
    assert "overturn" in R.render_judgement(_report((null, null, pos), (null, null, neg)))


def test_report_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        R.load_report(tmp_path / "missing.json")
    bad = _report((_contrast(0, -1, 1),) * 3, (_contrast(0, -1, 1),) * 3)
    bad["consistency_matern32_vs_predict_gp_causal"]["ok"] = False
    with pytest.raises(SystemExit):
        R.validate(bad)
    bad2 = _report((_contrast(0, -1, 1),) * 3, (_contrast(0, -1, 1),) * 3)
    del bad2["per_target"]["CES_VT"]["contrasts"]["matern52_vs_matern32"]
    with pytest.raises(SystemExit):
        R.validate(bad2)
