"""B129 GP-mean anatomy (gpw129.py), helpers (common129.py), readout (report129.py) and wiring (wire129.py).

Formula-level checks only; no shot data is read. Hand-built arrays in the style of tests/test_b126_kernels.py.
Moved to tests/test_b129_gp_anatomy.py by the author's first command block (docs/paper/b129_plan.md).
"""

import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "ces_prediction"))
sys.path.insert(0, str(_ROOT / "ces_prediction" / "experiments" / "b129_gp_anatomy"))
sys.path.insert(0, str(_ROOT / "ces_prediction" / "experiments" / "b129_gp_anatomy" / "lead_checks"))

import baselines_interpolation as B  # noqa: E402
import common129 as C  # noqa: E402
import gpw129 as W  # noqa: E402
import anatomy129 as AN  # noqa: E402  (no data access on import)
import kernel_dt129 as KD  # noqa: E402  (no data access on import)
import report129 as RP  # noqa: E402
import verify129 as VF  # noqa: E402  (no data access on import)
import wire129 as WR  # noqa: E402

needs_gp = pytest.mark.skipif(not B._HAVE_GP, reason="scipy GP helpers unavailable")


def _neighbor_sets():
    """Same five cases as tests/test_b126_kernels.py::_neighbor_sets, plus a >16-past case with noise."""
    rng = np.random.default_rng(1)
    t = np.arange(0.0, 0.25, 0.01)
    cases = [
        (t[:10], 1000.0 + 50.0 * t[:10], 0.105),
        (t[:10], 1000.0 + rng.normal(0.0, 20.0, 10), 0.095),
        (t, 800.0 + 30.0 * np.sin(40.0 * t), 0.2505),
        (t, 900.0 + 10.0 * t, 0.123),
        (t[:5], np.full(5, 1234.0), 0.06),
    ]
    t2 = np.sort(np.random.default_rng(2).uniform(0.0, 0.4, 30))
    cases.append((t2, 1500.0 + 200.0 * np.sin(8.0 * t2) + np.random.default_rng(3).normal(0.0, 15.0, 30), 0.41))
    return cases


def _scale(x):
    return 1e-9 * max(1.0, abs(float(x)))


@needs_gp
def test_weights_reproduce_frozen_gp():
    for times, values, tt in _neighbor_sets():
        cw = W.causal_weights(times, values, tt)
        ref = B.predict_gp_causal(times, values, tt)
        assert np.isfinite(ref)
        assert cw["pred"] == pytest.approx(ref, abs=1e-9)
        if cw["case"] == "gp":
            direct = W.gp_weights(cw["t"], cw["v"], tt)
            assert direct["pred_selected"] == pytest.approx(B._gp_fit_predict(cw["t"], cw["v"], tt), abs=1e-9)
            assert len(cw["t"]) == min(B._GP_MAX_SIDE, int(np.sum(times < tt)))
            assert np.all(cw["t"] < tt)


@needs_gp
def test_weight_form_equals_posterior_mean():
    for times, values, tt in _neighbor_sets():
        cw = W.causal_weights(times, values, tt)
        if cw["case"] != "gp":
            continue
        # Same mean computed through w = A^-1 k* instead of alpha = A^-1 y: equal up to the rounding of two solves.
        assert cw["pred_w"] == pytest.approx(cw["pred_selected"], abs=_scale(cw["pred_selected"]))
        sumw = float(np.sum(cw["w"]))
        alt = (1.0 - sumw) * cw["mu"] + float(np.sum(cw["w"] * cw["v"]))
        assert alt == pytest.approx(cw["pred_w"], abs=_scale(cw["pred_w"]))
        assert cw["pred_grid"][cw["grid_index"]] == cw["pred_selected"]
        assert len(cw["pred_grid"]) == len(W.GRID) == 20


@needs_gp
def test_decomposition_identity():
    for times, values, tt in _neighbor_sets():
        cw = W.causal_weights(times, values, tt)
        pred = cw["pred_w"] if cw["case"] == "gp" else cw["pred"]
        comp = W.components(cw["t"], cw["v"], cw["w"], cw["mu"], pred, case=cw["case"])
        total = comp["H"] + comp["R_c"] + comp["S_c"] + comp["Q_c"]
        assert total == pytest.approx(pred, abs=1e-9)
        assert abs(comp["identity_residual"]) <= 1e-9
        past = times < tt
        assert comp["H"] == values[past][np.argmax(times[past])]


@needs_gp
def test_weights_depend_on_times_only_and_permutation():
    t = np.array([-0.05, -0.03, -0.02, -0.01, -0.004])
    w = W.weights_fixed(t, 0.0, 0.02, 1e-3)
    v1 = np.array([1.0, 2.0, 3.0, 2.5, 4.0])
    v2 = np.array([900.0, -5.0, 3.0, 700.0, 12.0])
    r1 = W.gp_weights(t, v1, 0.0)
    r2 = W.gp_weights(t, v2, 0.0)
    if r1["ls"] == r2["ls"] and r1["noise"] == r2["noise"]:
        np.testing.assert_allclose(r1["w"], r2["w"], atol=1e-12)
    np.testing.assert_allclose(W.weights_fixed(t, 0.0, 0.02, 1e-3), w, atol=0.0)
    perm = np.array([3, 0, 4, 1, 2])
    np.testing.assert_allclose(W.weights_fixed(t[perm], 0.0, 0.02, 1e-3), w[perm], atol=1e-9)


@needs_gp
def test_worked_example_three_points():
    t = np.array([-0.03, -0.02, -0.01])
    w = W.weights_fixed(t, 0.0, 0.02, 0.01)
    np.testing.assert_allclose(w, [0.06, -0.38, 1.04], atol=0.02)
    assert float(np.sum(w)) == pytest.approx(0.72, abs=0.02)
    v = np.array([10.0, 20.0, 40.0])
    mu = float(np.mean(v))
    pred = mu + float(w @ (v - mu))
    comp = W.components(t, v, w, mu, pred)
    assert comp["a"] == pytest.approx(0.66, abs=0.02)
    assert comp["b"] == pytest.approx(0.38, abs=0.02)
    assert comp["H"] + comp["R_c"] + comp["S_c"] + comp["Q_c"] == pytest.approx(pred, abs=1e-9)


@needs_gp
def test_fallbacks():
    one = W.causal_weights(np.array([0.0, 0.03]), np.array([7.0, 9.0]), 0.01)
    assert one["case"] == "fallback_single" and one["pred"] == pytest.approx(7.0)
    comp = W.components(one["t"], one["v"], one["w"], one["mu"], one["pred"], case=one["case"])
    assert comp["sumw"] == 1.0 and comp["w1"] == 1.0 and comp["R_c"] == 0.0 and comp["identity_residual"] == 0.0
    const = W.causal_weights(np.arange(5) * 0.01, np.full(5, 1234.0), 0.06)
    assert const["case"] == "constant" and const["pred"] == pytest.approx(1234.0)
    assert const["pred"] == pytest.approx(B.predict_gp_causal(np.arange(5) * 0.01, np.full(5, 1234.0), 0.06))
    comp = W.components(const["t"], const["v"], const["w"], const["mu"], const["pred"], case=const["case"])
    assert np.isnan(comp["sumw"]) and comp["R_c"] == comp["S_c"] == comp["Q_c"] == 0.0
    none = W.causal_weights(np.array([0.02, 0.03]), np.array([5.0, 6.0]), 0.01)
    assert none["case"] == "no_past" and np.isnan(none["pred"])


def test_bin_index_right_closed():
    x = np.array([15.0, 15.0001, 105.0, 105.5, 0.0, 3.0])
    idx, labels = C.bin_index(x, C.K_BIN_EDGES_MS)
    assert idx.tolist() == [0, 1, 4, 5, -1, 0]
    assert labels == ["(0,15]", "(15,25]", "(25,35]", "(35,55]", "(55,105]", "(105,inf)"]
    idx, labels = C.bin_index(np.array([0.0, 10.0, 10.5, 30.0, 101.0]), C.COMP_EDGES_EV, lo=0.0, lowest_closed_at=0.0)
    assert idx.tolist() == [0, 0, 1, 1, 3]
    assert labels[0] == "[0,10]" and labels[-1] == "(100,inf)"
    idx, labels = C.bin_index(np.array([-3.0, 0.25, 1.0, 1.2, np.nan]), C.SUMW_EDGES, lo=float("-inf"))
    assert idx.tolist() == [0, 0, 4, 5, -1]
    assert labels[0] == "(-inf,0.25]"


def test_cluster_helpers():
    shot = np.repeat(np.arange(6), 4)
    rng = np.random.default_rng(0)
    num = rng.uniform(1.0, 2.0, len(shot))
    den = rng.uniform(2.0, 3.0, len(shot))
    a = C.ratio_ci(shot, num, den, C.cluster_draws(6, 500, C.rng_for("x")))
    b = C.ratio_ci(shot, num, den, C.cluster_draws(6, 500, C.rng_for("x")))
    assert a == b
    assert a["point"] == pytest.approx(1.0 - num.sum() / den.sum(), abs=1e-15)
    assert a["n_shots"] == 6 and a["n_rows"] == len(shot)
    same = C.ratio_ci(shot, np.ones(len(shot)), np.full(len(shot), 2.0), C.cluster_draws(6, 500, C.rng_for("y")))
    assert same["ci95"][0] == pytest.approx(same["point"]) and same["ci95"][1] == pytest.approx(same["point"])
    m = C.mean_ci(shot, np.full(len(shot), -3.0), C.cluster_draws(6, 200, C.rng_for("z")))
    assert m["point"] == pytest.approx(-3.0) and m["ci95"] == [pytest.approx(-3.0), pytest.approx(-3.0)]
    assert m["excludes_zero"] is True
    d = C.dual_ci(C.mean_ci, "q", shot, shot, np.full(len(shot), 1.0), B=100)
    assert d["n_clusters"] == 6 and d["n_discharges"] == 6 and d["rng"] == "q"
    first = np.arange(len(shot)) % 2 == 0
    pd = C.paired_bin_diff(shot, num, den, first, ~first, np.random.default_rng(1), 300)
    expect = (1.0 - num[~first].sum() / den[~first].sum()) - (1.0 - num[first].sum() / den[first].sum())
    assert pd["point"] == pytest.approx(expect, abs=1e-12)


def test_registered_constants():
    assert C.UNITS == ("V1_r2_k0", "V2_s1_k0", "V3_q3", "V4a")
    assert C.RULES == ("D10", "D50", "D100", "D300", "D650", "D1000", "S")
    assert C.STATEMENT_RULE == "D10"
    assert C.VARIANT_RULES == ("D10", "D300")
    assert AN.VARIANT_KEYS == RP.VARIANT_STATEMENTS == ("C5", "C6", "C5_D300", "C6_D300")
    assert RP.A_STATEMENTS == ("C1", "C2", "C3", "C4", "C5", "C6", "C5_D300", "C6_D300")
    assert tuple(AN.STATEMENT_DEFS) == RP.A_STATEMENTS
    assert AN.STATEMENT_DEFS["C5_D300"]["rule"] == "D300" and AN.STATEMENT_DEFS["C5"]["rule"] == "D10"
    assert AN.STATEMENT_DEFS["C6_D300"]["definition"].startswith("all D300 rows")
    assert all(AN.STATEMENT_DEFS[k]["rule"] == "D10" for k in ("C1", "C2", "C3", "C4", "C5", "C6"))
    assert tuple(VF.variant_key(k, r) for r in C.VARIANT_RULES for k in ("C5", "C6")) == AN.VARIANT_KEYS
    assert "D10, D300" in VF.SCOPE and "over GP and over TX" in VF.SCOPE
    assert list(C.K_BIN_EDGES_MS) == [15.0, 25.0, 35.0, 55.0, 105.0] == C.analyze_gap_edges()
    assert C.AGE_EDGES_MS == (15.0, 25.0, 35.0, 55.0, 105.0, 305.0, 655.0, 1005.0)
    assert C.SUMW_EDGES == (0.25, 0.5, 0.75, 0.9, 1.0)
    assert C.COMP_EDGES_EV == (10.0, 30.0, 100.0)
    assert C.C_THRESHOLD_EV == 30.0
    assert (C.A_BOOT_B, C.A_SEED, C.K_DIFF_SEED) == (20000, 129, 12346)
    assert (C.K_MIN_ROWS, C.K_MIN_SHOTS, C.A_MIN_ROWS, C.A_MIN_CLUSTERS) == (200, 20, 200, 20)
    assert not hasattr(C, "A_MIN_DISCHARGES")
    assert (C.K_BOOT_B, C.K_BOOT_SEED) == (10000, 12345)
    assert (C.REPLAY_ATOL_EV, C.WEIGHT_ATOL_EV) == (1e-9, 1e-6)
    assert C.ENV_K == {"CES_WINDOW_SIZE": "2", "CES_DROP_STUCK_TARGETS": "1", "CES_TI_SPIKE_CUT_EV": "3000",
                       "CES_MAX_SAMPLES_PER_FILE": "500", "CES_PER_SHOT_NORM": "0", "CES_SEED": "42",
                       "CES_MAX_VAL_SAMPLES": "40000", "CES_SPLIT_TAG": "val", "CES_B129_PART": "K"}
    assert C.ENV_A == {"CES_DATA_DIR": str(_ROOT / "data"), "CES_DROP_STUCK_TARGETS": "1",
                       "CES_TI_SPIKE_CUT_EV": "3000", "CES_PER_SHOT_NORM": "0", "CES_B129_PART": "A",
                       "CES_B129_TARGET": "F", "CES_B129_SPLIT": "val"}
    assert C.ENV_EXTRA == {"CUDA_VISIBLE_DEVICES": "-1"}
    assert C.LSTM_UNIT == "V1_r2_k0" and AN.LSTM_ARMS == ("B119_anchor_lstm", "B117_direct_lstm")
    assert C.LSTM_MODELS == (("B119_anchor_lstm", "data/.b119"), ("B117_direct_lstm", "data/.b117_focused"))
    assert C.LSTM_KEYS == ("idx", "truth", "cluster", "discharge", "gp", "prediction")
    assert "NOT RUN" in C.LABEL_LSTM_DESIGNS and "V1_r2_k0 only" in VF.SCOPE
    assert W.GRID[0] == (0.005, 1e-4) and W.GRID[-1] == (0.08, 1e-1)


def test_configure_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("CES_"):
            monkeypatch.delenv(k)
    for k, v in {**C.ENV_K, **C.ENV_EXTRA}.items():
        monkeypatch.setenv(k, v)
    got = C.configure_env(C.ENV_K)
    assert got["CES_B129_PART"] == "K" and got["CUDA_VISIBLE_DEVICES"] == "-1"
    monkeypatch.setenv("CES_STRAY_B129", "1")
    with pytest.raises(SystemExit):
        C.configure_env(C.ENV_K)
    monkeypatch.delenv("CES_STRAY_B129")
    monkeypatch.delenv("CES_SEED")
    with pytest.raises(SystemExit):
        C.configure_env(C.ENV_K)


def _mini_report():
    st = {"target": "CES_TI", "contrast": "matern52_vs_matern32", "point": -0.01, "ci95": [-0.02, -0.001],
          "status": "HOLDS", "last_bin": "(105,inf)"}
    row = {"bin_ms": "(0,15]", "n_rows": 300, "n_shots": 30, "readable": True,
           "bootstrap": {"skill_point": -0.01, "skill_ci95": [-0.02, 0.0]}}
    kd = {"batch": "B129", "part": "K", "label": C.LABEL_K, "validation_designs": C.LABEL_K_DESIGNS, "env": {},
          "inputs_sha256": {}, "gate": {}, "bins": {},
          "per_target": {"CES_TI": {"n": 300, "bins": ["(0,15]"], "contrasts": {"matern52_vs_matern32": [row]}}},
          "statements": {k: dict(st) for k in RP.K_STATEMENTS}}
    rec = {"point": 1.0, "ci95": [0.5, 1.5], "status": "HOLDS", "n_rows": 10}
    skill = {"point": 0.1, "ci95": [0.0, 0.2]}
    mv = {"mse": {"hprior": 1.0, "ok": 1.0}, "skill_hprior_over_gp": skill, "skill_ok_over_gp": skill,
          "skill_hprior_over_tx": skill, "skill_ok_over_tx": skill}
    fg = [{"grid_index": g, "ls": ls, "noise": nz, "mse": 1.0, "skill_over_gp": skill, "skill_over_tx": skill}
          for g, (ls, nz) in enumerate(W.GRID)]
    res = {"n_rows": 10, "n_clusters": 3, "n_discharges": 4, "mse": {"H": 1.0, "GP": 1.0, "TX": 1.0, "oracle": 1.0},
           "skill_tx_over_gp": skill, "skill_oracle_over_gp": skill, "skill_gp_over_h": skill, "strata": {},
           "mean_variants": mv, "fixed_grid": fg}

    def per(k):
        r = dict(rec)
        if k in RP.VARIANT_STATEMENTS:
            r["over_tx"] = {"point": -0.2, "ci95": [-0.3, -0.1], "status": "HIGHER_MSE_THAN_TX"}
        return {"V4a": r}

    an = {"batch": "B129", "part": "A", "label": C.LABEL_A, "validation_designs": C.LABEL_A_DESIGNS, "env": {},
          "inputs_sha256": {}, "replay_gates": {"D10": {"passed": True}}, "units": ["V4a"], "rules": ["D10"],
          "results": {"V4a": {"D10": res}},
          "statements": {k: {"definition": "|R_c| > 30", "per_design": per(k), "holds_in_k_of_4": 1}
                         for k in RP.A_STATEMENTS}}
    an["statements"]["C2"]["designs_where_C1_holds"] = ["V4a"]
    models = list(AN.LSTM_ARMS)
    stratum = {"label": "(0,15]", "n_rows": 300, "n_clusters": 25, "mse_gp": 2.0, "mse_tx": 1.0,
               "models": {m: {"mse": 3.0, "share_se_minus_tx_se": 0.5, "skill_over_tx": skill} for m in models}}
    signed = {"point": 4.0, "ci95": [1.0, 7.0]}
    an["lstm"] = {"label": C.LABEL_LSTM, "validation_designs": C.LABEL_LSTM_DESIGNS, "unit": C.LSTM_UNIT,
                  "models": models, "row_alignment": "aligned",
                  "per_rule": {"D10": {
                      "n_rows": 10, "n_clusters": 3, "mse": {"GP": 2.0, "TX": 1.0, **{m: 3.0 for m in models}},
                      "models": {m: {"skill_over_tx": skill, "skill_over_gp": skill} for m in models},
                      "alignment": {m: {"rows_sha256": "ab" * 32,
                                        "gp_in_file_vs_stored_G": {"max_abs_diff_eV": 0.0, "n_rows_above_tol": 0},
                                        "GP_fast_boost_vs_stored_TX": "not possible: no GP_fast_boost"}
                                    for m in models},
                      "strata": {"age_ms": [stratum]},
                      "statement_rows": {"C1_rows": {"n_rows": 240, "n_clusters": 24,
                                                     "arms": {"TX": {"e": signed, "minus_gp": "statement C2"},
                                                              **{m: {"e": signed, "minus_gp": signed}
                                                                 for m in models}}}}}}}
    return {"kernel_dt": kd, "anatomy": an}


def test_report_validate_and_judge():
    rep = _mini_report()
    assert RP.validate(rep) is True
    text = RP.render(rep)
    assert RP.FOOTER in text and "\\|R_c\\|" in text
    assert "every fixed grid point (all 20 reported; no point is selected)" in text
    assert text.count("| 0.08 | 0.1 |") == 1 and "HIGHER_MSE_THAN_TX" in text
    assert "| C5_D300 | V4a |" in text and "pick after the fact" in text and "judged on D10, D300 only" in text
    assert "On D10 and D300 the interval of record is that of C5/C6" in text
    assert "(interval of record: C5)" in text and "(interval of record: C6 over TX)" in text
    assert "holds in k of the 1 designs where C1 holds (read only where C1 holds)" in text
    assert "## LSTM beside GP+fast (TX) and the causal GP on the same rows (descriptive, no judgement)" in text
    assert "V2_s1_k0, V3_q3, V4a: NOT RUN" in text and "| C1_rows (240 rows, 24 clusters) | TX |" in text
    assert "see C2" in text and "LSTM strata by age_ms" in text
    for word in ("wins", "beats", "outperforms", "novel", "best"):
        assert word not in text.lower()
    bad5 = _mini_report()
    del bad5["anatomy"]["lstm"]
    with pytest.raises(SystemExit):
        RP.validate(bad5)
    bad6 = _mini_report()
    bad6["anatomy"]["lstm"]["validation_designs"] = "LSTM readout: V1_r2_k0 only"
    with pytest.raises(SystemExit):
        RP.validate(bad6)
    bad = _mini_report()
    del bad["anatomy"]["statements"]["C3"]["per_design"]["V4a"]["ci95"]
    with pytest.raises(SystemExit):
        RP.validate(bad)
    bad2 = _mini_report()
    del bad2["kernel_dt"]["statements"]["K2"]
    with pytest.raises(SystemExit):
        RP.validate(bad2)
    bad3 = _mini_report()
    del bad3["anatomy"]["statements"]["C6"]["per_design"]["V4a"]["over_tx"]
    with pytest.raises(SystemExit):
        RP.validate(bad3)
    bad4 = _mini_report()
    del bad4["anatomy"]["results"]["V4a"]["D10"]["fixed_grid"]
    with pytest.raises(SystemExit):
        RP.validate(bad4)
    assert RP.judge([-0.3, -0.1], "negative") == "HOLDS"
    assert RP.judge([0.1, 0.3], "negative") == "DOES NOT HOLD"
    assert RP.judge([-0.1, 0.3], "negative") == "NULL"
    assert RP.judge(None, "negative") == "NOT READ"
    assert RP.judge([float("nan"), 1.0], "positive") == "NOT READ"
    assert RP.judge([0.1, 0.3], "positive") == "HOLDS"
    assert RP.judge([0.1, 0.3], "positive", ("TX_BEYOND_GRID", "GRID_BEYOND_TX", "NULL")) == "TX_BEYOND_GRID"
    assert RP.judge([-0.3, -0.1], "positive", ("TX_BEYOND_GRID", "GRID_BEYOND_TX", "NULL")) == "GRID_BEYOND_TX"


def test_wire_insert_idempotent_and_newlines():
    for nl in ("\n", "\r\n"):
        text = nl.join(["# Title", "", "old paragraph", "", "## 2", "", "| a | b |", "|---|---|", "| x | y |", ""])
        once = WR.insert_paragraph(text, "# Title", "B129 PREPARED new", "B129 PREPARED")
        assert once.split(nl)[:4] == ["# Title", "", "B129 PREPARED new", ""]
        assert once.count("B129 PREPARED") == 1
        assert WR.insert_paragraph(once, "# Title", "B129 PREPARED new", "B129 PREPARED") == once
        row = WR.insert_row(once, "| a | b |", "| new | row |")
        lines = row.split(nl)
        assert lines[lines.index("|---|---|") + 1] == "| new | row |"
        assert WR.insert_row(row, "| a | b |", "| new | row |") == row
        if nl == "\n":
            assert "\r" not in row
        else:
            assert row.count("\r\n") == row.count("\n")
    with pytest.raises(SystemExit):
        WR.insert_paragraph("# T\n", "# missing", "p")
    for nl in ("\n", "\r\n"):
        text = nl.join(["# Title", "", WR.PARAGRAPH_PREPARED, "", "B128 PREPARED other. Not yet run.", ""])
        done = WR.mark_prepared_run(text)
        lines = done.split(nl)
        assert WR.NOT_RUN not in lines[2] and lines[2].endswith(WR.RUN_DONE)
        assert lines[4] == "B128 PREPARED other. Not yet run."
        assert WR.mark_prepared_run(done) == done
        assert done.count(nl) == text.count(nl)
    for name in ("PREREGISTRATION_B129.md", "common129", "gpw129", "kernel_dt129", "anatomy129", "report129",
                 "wire129", "verify129.py", "tests/test_b129_gp_anatomy.py", "docs/paper/b129_plan.md",
                 "b129_kernel_dt.json", "b129_anatomy.json", "b129_gp_anatomy.md", "b129_lead_checks.md",
                 "data/.b129/", "data/.b119/val", "data/.b117_focused/val", "data/colab_b111/private_map.json"):
        assert name in WR.PARAGRAPH_PREPARED + WR.WIRING_ROW
    assert "NOT RUN" in WR.PARAGRAPH_COMPLETE


@needs_gp
def test_mean_variants_are_weights_summing_to_one():
    seen_gp = 0
    for times, values, tt in _neighbor_sets():
        cw = W.causal_weights(times, values, tt)
        pred = cw["pred_w"] if cw["case"] == "gp" else cw["pred"]
        mv = W.mean_variants(cw["t"], cw["v"], cw["w"], cw["u1"], pred, case=cw["case"])
        if cw["case"] != "gp":
            assert mv["pred_hprior"] == pred and mv["pred_ok"] == pred and np.isnan(mv["m_gls"])
            continue
        seen_gp += 1
        w, u1, v = cw["w"], cw["u1"], cw["v"]
        w_ref, u_ref = W.solve_fixed(cw["t"], tt, cw["ls"], cw["noise"])
        np.testing.assert_array_equal(w, w_ref)
        np.testing.assert_array_equal(u1, u_ref)
        sumw = float(np.sum(w))
        H = v[int(np.argmax(cw["t"]))]
        tol = 10.0 * _scale(pred)
        # Only the constant that takes the weight (1 - sumw) changes: mu -> H, mu -> m_gls.
        assert mv["pred_hprior"] - pred == pytest.approx((1.0 - sumw) * (H - cw["mu"]), abs=tol)
        lam = w + (1.0 - sumw) * u1 / np.sum(u1)          # ordinary-kriging weights
        assert float(np.sum(lam)) == pytest.approx(1.0, abs=1e-9)
        assert float(lam @ v) == pytest.approx(mv["pred_ok"], abs=tol)
        assert mv["pred_ok"] - pred == pytest.approx((1.0 - sumw) * (mv["m_gls"] - cw["mu"]), abs=tol)
        shifted = W.mean_variants(cw["t"], v + 100.0, w, u1, pred + 100.0)
        assert shifted["pred_hprior"] == pytest.approx(mv["pred_hprior"] + 100.0, abs=1e-6)
        assert shifted["pred_ok"] == pytest.approx(mv["pred_ok"] + 100.0, abs=1e-6)
    assert seen_gp >= 3


def _import_common75():
    """common75 imports b73_targets/common.py, which sets thread and CUDA variables on import; restore them."""
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        import common75 as K
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return K


def _one_file():
    """One hand-built file: 5 ms rows, a CES value every 4th row, two blocks."""
    rng = np.random.default_rng(5)
    n = 160
    tm = np.arange(n) * 0.005
    seg = np.where(np.arange(n) < 90, 0, 1).astype(np.int64)
    ti = np.full(n, np.nan)
    obs = np.arange(0, n, 4)
    ti[obs] = 1200.0 + 80.0 * np.sin(6.0 * tm[obs]) + rng.normal(0.0, 10.0, len(obs))
    rows = np.arange(5, n, 3)
    return tm, ti, seg, rows


@needs_gp
def test_file_weights_reproduce_common75_file_inputs():
    K = _import_common75()
    tm, ti, seg, rows = _one_file()
    for rule in ("D10", "D50"):
        ref = K.file_inputs(tm, ti, seg, rows, rule)
        got = AN.file_weights(tm, ti, seg, rows, rule)
        np.testing.assert_array_equal(got["pred"], ref["G"])
        np.testing.assert_array_equal(got["H"], ref["H"])
        np.testing.assert_array_equal(got["age_ms"], ref["age"])
        np.testing.assert_array_equal(got["nvis"], ref["nvis"])
        gp = got["case"] == AN.CASE_CODES["gp"]
        assert gp.sum() >= 10 and (~np.isfinite(ref["G"])).sum() >= 1
        assert np.all(np.abs(got["pred_w"][gp] - got["pred"][gp]) <= C.WEIGHT_ATOL_EV)
        assert np.all(np.abs(got["identity"][gp]) <= C.WEIGHT_ATOL_EV)
        assert np.isfinite(got["pred_hprior"][gp]).all() and np.isfinite(got["pred_ok"][gp]).all()
        for q in np.flatnonzero(gp):
            nb = got["nbr"][q][got["nbr"][q] >= 0]
            assert np.all(nb < rows[q]) and np.isfinite(ti[nb]).all() and np.all(seg[nb] == seg[rows[q]])
            assert ti[nb[np.argmax(tm[nb])]] == got["H"][q]
        stored = {"G": ref["G"], "H": ref["H"], "age": ref["age"]}
        g = AN.replay_gates(got, stored, rule, 0, rows)
        assert g["max_abs_replay_eV"] == 0.0 and g["max_abs_H_eV"] == 0.0 and g["max_abs_age_ms"] == 0.0
        for key in ("G", "H", "age"):
            bad = {k: v.copy() for k, v in stored.items()}
            bad[key][np.flatnonzero(np.isfinite(bad[key]))[0]] += 1.0
            with pytest.raises(SystemExit):
                AN.replay_gates(got, bad, rule, 0, rows)


def _statement_X(n_clusters=30, per=10, excluded_from=24):
    """Rows of clusters < excluded_from pull down (R_c < 0, a < 1) and carry a slope (b > 0); the others have a > 1
    and b < 0, so C1-C3 must exclude them (their error would flip every mean)."""
    clus = np.repeat(np.arange(n_clusters), per)
    keep = clus < excluded_from
    n = len(clus)
    return {"clus": clus, "dis": clus.copy(),
            "R_c": np.where(keep, -50.0, 50.0), "a": np.where(keep, 0.6, 1.5),
            "S_c": np.full(n, -40.0), "b": np.where(keep, 0.3, -0.2),
            "e_gp": np.where(keep, -5.0, -100.0), "e_tx": np.where(keep, -2.0, -100.0),
            "se_gp": np.full(n, 4.0), "se_tx": np.full(n, 1.0), "se_or": np.full(n, 2.0),
            "se_hprior": np.full(n, 2.0), "se_ok": np.full(n, 4.0)}


def test_statements_sign_convention_and_readability():
    out = AN.statements_for("V4a", _statement_X())
    assert out["C1"]["point"] == pytest.approx(5.0) and out["C1"]["status"] == "HOLDS"
    assert out["C1"]["n_rows"] == 240 and out["C1"]["n_rows_excluded"] == 60
    assert out["C1"]["share_excluded"] == pytest.approx(0.2)
    assert out["C2"]["point"] == pytest.approx(-3.0) and out["C2"]["status"] == "HOLDS"
    assert out["C3"]["point"] == pytest.approx(5.0) and out["C3"]["status"] == "HOLDS"
    assert out["C3"]["excluded_condition"] == "b <= 0" and out["C3"]["n_rows_excluded"] == 60
    assert out["C4"]["point"] == pytest.approx(0.25) and out["C4"]["status"] == "TX_BEYOND_GRID"
    assert out["C5"]["point"] == pytest.approx(0.5) and out["C5"]["status"] == "HOLDS"
    assert out["C5"]["over_tx"]["point"] == pytest.approx(-1.0)
    assert out["C5"]["over_tx"]["status"] == "HIGHER_MSE_THAN_TX"
    assert out["C6"]["point"] == pytest.approx(0.0) and out["C6"]["status"] == "NULL"
    assert out["C1"]["rng"] == "V4a|D10|C1" and out["C5"]["over_tx"]["rng"] == "V4a|D10|C5|over_tx"
    assert set(out) == {"C1", "C2", "C3", "C4", "C5", "C6"}
    stale = AN.variant_statements_for("V4a", "D300", _statement_X())
    assert set(stale) == {"C5_D300", "C6_D300"}
    assert stale["C5_D300"]["rng"] == "V4a|D300|C5" and stale["C6_D300"]["over_tx"]["rng"] == "V4a|D300|C6|over_tx"
    assert stale["C5_D300"]["point"] == pytest.approx(0.5) and stale["C5_D300"]["status"] == "HOLDS"
    assert stale["C5_D300"]["over_tx"]["status"] == "HIGHER_MSE_THAN_TX" and stale["C5_D300"]["rule"] == "D300"
    X = _statement_X()
    ref = C.dual_ci(C.ratio_ci, "V4a|D300|C5", X["clus"], X["dis"], X["se_hprior"], X["se_gp"])
    assert stale["C5_D300"]["ci95"] == ref["ci95"] and stale["C5_D300"]["B"] == C.A_BOOT_B
    with pytest.raises(ValueError):
        AN.variant_statements_for("V4a", "D650", _statement_X())
    few = AN.statements_for("V4a", _statement_X(n_clusters=15, excluded_from=15))   # 150 rows, 15 clusters
    for key in ("C1", "C2", "C3"):
        assert few[key]["status"] == "NOT READ" and few[key]["point"] is None
    assert few["C4"]["status"] == "TX_BEYOND_GRID"
    assert AN.readable(200, 20) and not AN.readable(199, 20) and not AN.readable(500, 19)


def test_readout_oracle_and_variants_fall_back_to_G():
    n = 6
    A = {k: np.zeros(n) for k in AN.SCALARS}
    A["U"] = np.arange(n)
    A["case"] = np.array([0, 0, 0, 0, 0, AN.CASE_CODES["constant"]], dtype=np.int8)
    A["grid_index"] = np.zeros(n, dtype=np.int8)
    A["pred_grid"] = np.tile(100.0 + np.linspace(-10.0, 10.0, 20), (n, 1))
    A["H"] = np.full(n, 100.0)
    A["age_ms"] = np.full(n, 10.0)
    A["sumw"] = np.full(n, 0.8)
    A["pred_hprior"] = np.array([101.0, 101.0, 101.0, 101.0, 101.0, 999.0])
    A["pred_ok"] = np.array([99.0, 99.0, 99.0, 99.0, 99.0, 999.0])
    y = np.array([103.0, 95.0, 100.0, 112.0, 88.0, 100.0])
    G = np.full(n, 100.5)
    R = {"tg_F": y, "clus": np.arange(n), "fidx": np.arange(n)}
    tx = {"idx": np.arange(n), "est": np.full(n, 100.2), "file": "x", "sha256": "y"}
    res, X = AN.readout("V4a", "D10", tx, A, R, G)
    se_or = (G - y) ** 2
    se_or[:5] = np.min((A["pred_grid"][:5] - y[:5, None]) ** 2, axis=1)
    assert res["mse"]["oracle"] == pytest.approx(se_or.mean())
    hp = np.where(A["case"] == 0, A["pred_hprior"], G)
    assert res["mean_variants"]["mse"]["hprior"] == pytest.approx(np.mean((hp - y) ** 2))
    assert X["se_ok"][5] == pytest.approx((100.5 - 100.0) ** 2)
    fg = res["fixed_grid"]
    assert [g["grid_index"] for g in fg] == list(range(20))
    se0 = np.where(A["case"] == 0, A["pred_grid"][:, 0], G)
    assert fg[0]["mse"] == pytest.approx(np.mean((se0 - y) ** 2))
    assert "fixed_grid" not in AN.readout("V4a", "D50", tx, A, R, G)[0]


def test_c2_counted_only_where_c1_holds():
    su = {u: {"C1": {"status": "NULL"}, "C2": {"status": "HOLDS"}} for u in C.UNITS}
    su["V4a"]["C1"]["status"] = "HOLDS"
    rec = AN.c2_count(su)
    assert rec["holds_in_k_of_4"] == 1 and rec["designs_where_C1_holds"] == ["V4a"]
    su["V4a"]["C2"]["status"] = "NULL"
    assert AN.c2_count(su)["holds_in_k_of_4"] == 0


def _lstm_fixture(n=60):
    rng = np.random.default_rng(11)
    tx_idx = np.sort(rng.choice(500, n, replace=False))
    R = {"tg_F": rng.normal(1000.0, 50.0, 500), "clus": np.arange(500) // 7, "fidx": np.arange(500) // 3}
    perm = rng.permutation(n)
    L = {"model": "B119_anchor_lstm", "rows": tx_idx[perm], "truth": R["tg_F"][tx_idx[perm]],
         "cluster": 1000 + R["clus"][tx_idx[perm]] * 5, "discharge": 77 - R["fidx"][tx_idx[perm]],
         "prediction": R["tg_F"][tx_idx[perm]] + 3.0, "gp": R["tg_F"][tx_idx[perm]] + 1.0, "keys": list(C.LSTM_KEYS)}
    return tx_idx, R, L


def test_lstm_alignment_gates():
    tx_idx, R, L = _lstm_fixture()
    pos, h1, h2 = AN.lstm_positions("D10", tx_idx, L, R)
    assert np.array_equal(L["rows"][pos], tx_idx) and h1 == h2 == AN.row_hash(np.sort(tx_idx))
    G = R["tg_F"] + 1.0
    pos2, checks = AN.align_lstm("D10", tx_idx, L, R, G, R["tg_F"][tx_idx])
    assert np.array_equal(pos, pos2) and checks["gp_in_file_vs_stored_G"]["n_rows_above_tol"] == 0
    assert isinstance(checks["GP_fast_boost_vs_stored_TX"], str)
    off = dict(L, gp=L["gp"] + 5.0)
    rec = AN.align_lstm("D10", tx_idx, off, R, G, R["tg_F"][tx_idx])[1]["gp_in_file_vs_stored_G"]
    assert rec["n_rows_above_tol"] == len(tx_idx) and "mse_in_lstm_file" in rec and "mse_b129_reference" in rec
    for bad in (dict(L, rows=L["rows"][:-1], truth=L["truth"][:-1]),
                dict(L, truth=L["truth"] + 1e-6),
                dict(L, cluster=np.zeros(len(tx_idx), dtype=np.int64)),
                dict(L, discharge=np.zeros(len(tx_idx), dtype=np.int64))):
        with pytest.raises(SystemExit):
            AN.lstm_positions("D10", tx_idx, bad, R)
    assert AN._same_partition(np.array([1, 1, 2]), np.array([9, 9, 4]))
    assert not AN._same_partition(np.array([1, 1, 2]), np.array([9, 4, 4]))


def test_lstm_statement_rows_signs():
    X = _statement_X()
    E = {m: X["e_gp"] + 2.0 for m in AN.LSTM_ARMS}       # 2 eV above GP on every row
    out = AN.lstm_statement_rows(X, E, "V1_r2_k0|D10|lstm")
    c1 = out["C1_rows"]
    assert c1["n_rows"] == 240 and c1["arms"]["TX"]["minus_gp"] == "statement C2"
    m = AN.LSTM_ARMS[0]
    # C1 rows have R_c < 0 and e_gp = -5: e * sign = +3, (e - e_gp) * sign = -2
    assert c1["arms"][m]["e"]["point"] == pytest.approx(3.0)
    assert c1["arms"][m]["minus_gp"]["point"] == pytest.approx(-2.0)
    assert c1["arms"][m]["e"]["rng"] == "V1_r2_k0|D10|lstm|C1_rows|%s|e" % m
    c3 = out["C3_rows"]
    assert c3["arms"]["TX"]["minus_gp"]["point"] == pytest.approx(-3.0)     # S_c < 0, e_tx - e_gp = +3
    small_X = _statement_X(n_clusters=15, excluded_from=15)
    small_E = {arm: small_X["e_gp"] + 2.0 for arm in AN.LSTM_ARMS}
    few = AN.lstm_statement_rows(small_X, small_E, "x")
    assert few["C1_rows"]["arms"][m]["e"]["status"] == "NOT READ"


def test_kernel_statement_uses_longest_readable_bin_and_registered_seed():
    rng = np.random.default_rng(7)
    shot = np.repeat(np.arange(40), 30)
    dt = rng.uniform(1.0, 200.0, len(shot))
    idx, labels = C.bin_index(dt, C.K_BIN_EDGES_MS)
    se_b = rng.uniform(1.0, 2.0, len(shot))
    se_v = se_b * rng.uniform(0.8, 1.3, len(shot))
    d = {"shot": shot, "se": {"matern52": se_v, "matern32": se_b}}

    def rows(flags):
        return [{"readable": f} for f in flags]

    rec = KD.read_statement("CES_TI", "matern52", "matern32", rows((True, False, True, False, True, False)),
                            idx, labels, d, B=300)
    assert rec["last_bin"] == labels[4] == "(55,105]"
    seed = [12346, zlib.crc32(b"CES_TImatern52_vs_matern32")]
    assert rec["rng"] == seed and rec["B"] == 300
    ref = C.paired_bin_diff(shot, se_v, se_b, idx == 0, idx == 4, np.random.default_rng(seed), 300)
    assert rec["point"] == ref["point"] and rec["ci95"] == ref["ci95"]
    expect = (1.0 - se_v[idx == 4].sum() / se_b[idx == 4].sum()) - (1.0 - se_v[idx == 0].sum() / se_b[idx == 0].sum())
    assert rec["point"] == pytest.approx(expect, abs=1e-12)
    assert rec["status"] == C.judge(rec["ci95"], "negative")
    r0 = KD.read_statement("CES_TI", "matern52", "matern32", rows((False,) + (True,) * 5), idx, labels, d, B=300)
    assert r0["status"] == "NOT READ" and r0["point"] is None
    r1 = KD.read_statement("CES_TI", "matern52", "matern32", rows((True,) + (False,) * 5), idx, labels, d, B=300)
    assert r1["status"] == "NOT READ" and r1["last_bin"] is None


@needs_gp
def test_verify_recomputation_matches_gpw129():
    t = np.array([[-0.05, -0.03, -0.02, -0.01, -0.004], [-0.04, -0.035, -0.02, -0.012, -0.002]])
    v = np.array([[1000.0, 1020.0, 1030.0, 1025.0, 1040.0], [900.0, 912.0, 890.0, 911.0, 950.0]])
    ls = np.array([0.02, 0.08])
    noise = np.array([1e-3, 1e-1])
    w, u1, mu, pg = VF.recompute_weights(t, v, np.zeros(2), ls, noise)
    for i in range(2):
        w_ref, u_ref = W.solve_fixed(t[i], 0.0, ls[i], noise[i])
        np.testing.assert_allclose(w[i], w_ref, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(u1[i], u_ref, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(pg[i], W.gp_weights(t[i], v[i], 0.0)["pred_grid"], rtol=0.0, atol=1e-6)
    clus = np.repeat(np.arange(12), 5)
    r = np.random.default_rng(4)
    num, den = r.normal(0.0, 1.0, len(clus)), r.uniform(1.0, 2.0, len(clus))
    rec = C.dual_ci(C.ratio_ci, "V4a|D10|C4", clus, clus, num, den, one_minus=False)
    lo, hi = VF.cluster_ratio_interval(clus, num, den, "V4a|D10|C4")
    assert lo == pytest.approx(rec["ci95"][0], rel=1e-9, abs=1e-12)
    assert hi == pytest.approx(rec["ci95"][1], rel=1e-9, abs=1e-12)
