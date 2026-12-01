"""B128 helpers: ETA arithmetic, branch rule, stop rule, scheduler replay, zero-init anchor identity of models128,
the NumPy LSTM of audit128 against torch, the paired cluster bootstrap and the anchor merge/cache check of data128.

No shot data is read; inputs are small seeded tensors and hand-built histories.
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "ces_prediction" / "experiments" / "b128_gp_residual"))

import common128 as C  # noqa: E402

torch = pytest.importorskip("torch")

import audit128 as AU  # noqa: E402
import models116 as M116  # noqa: E402
import models128 as M  # noqa: E402


def test_eta_seconds():
    assert C.eta_seconds(0, 10, 5.0) is None
    assert C.eta_seconds(2, 10, 4.0) == pytest.approx(16.0)
    assert C.eta_seconds(10, 10, 7.0) == 0.0


def test_epoch_etas():
    e = C.epoch_etas(10, 100.0, 100.0, 21600.0)
    assert e["mean_epoch_s"] == pytest.approx(10.0)
    assert e["eta_min_epochs_s"] == pytest.approx(400.0)
    assert e["eta_cap_s"] == pytest.approx(1900.0)
    capped = C.epoch_etas(10, 1000.0, 21000.0, 21600.0)
    assert capped["eta_cap_s"] == pytest.approx(600.0)
    assert C.epoch_etas(0, 0.0, 0.0, 21600.0)["eta_cap_s"] is None


def test_branch_rule_boundary():
    assert C.BRANCH_THRESHOLD == 0.80
    assert C.branch_from_ratio(0.80) == "regularized"
    assert C.branch_from_ratio(0.5) == "regularized"
    assert C.branch_from_ratio(0.8001) == "base"
    assert C.branch_from_ratio(1.2) == "base"
    assert C.BRANCHES["regularized"] == {"dropout": 0.2, "weight_decay": 1e-3}
    assert C.BRANCHES["base"] == {"dropout": 0.0, "weight_decay": 1e-4}
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            C.branch_from_ratio(bad)


def _history(n=60, improve_until=10, low_from=41):
    scores = [100.0 - e if e <= improve_until else 100.0 - improve_until for e in range(1, n + 1)]
    lrs = [1e-3 if e < low_from else 1e-5 for e in range(1, n + 1)]
    return scores, lrs


def test_stop_rule_fires_at_registered_epoch():
    scores, lrs = _history()
    rows = C.stop_counters(scores, lrs)
    first = [r["epoch"] for r in rows if r["converged"]][0]
    assert first == 50
    assert rows[48]["low_lr_streak"] == 9 and not rows[48]["converged"]
    assert rows[49]["last_significant_epoch"] == 10 and rows[49]["epochs_since_significant"] == 40
    # Minimum epochs bind even when lr is low and improvements stopped early.
    rows = C.stop_counters(*_history(low_from=1))
    assert [r["epoch"] for r in rows if r["converged"]][0] == 50
    # Late improvement resets the patience counter.
    scores, lrs = _history()
    scores[54] = scores[53] * 0.99
    rows = C.stop_counters(scores, lrs)
    assert rows[54]["last_significant_epoch"] == 55 and not rows[54]["converged"]


def test_stop_rule_significance_threshold():
    rows = C.stop_counters([100.0, 99.95, 99.8], [1e-3] * 3)
    assert [r["last_significant_epoch"] for r in rows] == [1, 1, 3]


def test_audit_stop_arithmetic_matches_common():
    scores, lrs = _history()
    scores[30] = scores[29] * 0.9985
    rows = C.stop_counters(scores, lrs)
    independent = AU.stop_arithmetic(scores, lrs)
    for r, t in zip(rows, independent):
        assert (r["significant_best"], r["last_significant_epoch"], r["low_lr_streak"],
                r["epochs_since_significant"], r["converged"]) == t


def test_scheduler_replay_matches_torch():
    rng = np.random.default_rng(3)
    scores = list(np.concatenate([np.linspace(100, 90, 8), 90 + rng.uniform(0, 0.5, 120)]))
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5, min_lr=1e-5)
    used, following = [], []
    for s in scores:
        used.append(opt.param_groups[0]["lr"])
        sched.step(float(s))
        following.append(opt.param_groups[0]["lr"])
    u, f, best, bad = AU.scheduler_lrs([float(s) for s in scores])
    np.testing.assert_allclose(u, used, rtol=0, atol=1e-14)
    np.testing.assert_allclose(f, following, rtol=0, atol=1e-14)
    assert best == sched.state_dict()["best"] and bad == sched.state_dict()["num_bad_epochs"]
    assert min(following) == pytest.approx(1e-5)


def _inputs(seed=0, b=2, t=12):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, t, M116.WIDTH, generator=g), torch.randn(b, t, generator=g)


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_initialized_output_is_exactly_the_anchor(dropout):
    model = M.make_model(1701, dropout).eval()
    x, a = _inputs()
    with torch.no_grad():
        assert torch.equal(model(x, a), a)
        state, steps = None, []
        for t in range(x.shape[1]):
            v, state = model.forward_step(x[:, t], a[:, t], state)
            steps.append(v)
        assert torch.equal(torch.stack(steps, 1), a)
    assert torch.count_nonzero(model.readout[3].weight) == 0 and torch.count_nonzero(model.readout[3].bias) == 0


def test_core_equals_seeded_b116_lstm():
    reference = M116.make_model("lstm", 1701).state_dict()
    model = M.make_model(1701, 0.2).state_dict()
    assert set(model) == set(reference)
    for key, value in model.items():
        if key in M.HEAD:
            assert torch.count_nonzero(value) == 0
        else:
            assert torch.equal(value, reference[key]), key


def _randomize_head(model, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.readout[3].weight.copy_(torch.randn(model.readout[3].weight.shape, generator=g) * 0.3)
        model.readout[3].bias.copy_(torch.randn(model.readout[3].bias.shape, generator=g) * 0.3)


def test_step_full_causality_and_output_only_anchor():
    model = M.make_model(1701, 0.2).eval()
    _randomize_head(model)
    x, a = _inputs(1, b=3, t=20)
    with torch.no_grad():
        full = model(x, a)
        state, steps = None, []
        for t in range(x.shape[1]):
            v, state = model.forward_step(x[:, t], a[:, t], state)
            steps.append(v)
        assert (torch.stack(steps, 1) - full).abs().max().item() <= 2e-5
        k = 7
        assert (model(x[:, :k], a[:, :k]) - full[:, :k]).abs().max().item() <= 2e-6
        changed, changed_a = x.clone(), a.clone()
        changed[:, k:] = torch.flip(changed[:, k:], [1])
        changed_a[:, k:] += 3.0
        assert (model(changed, changed_a)[:, :k] - full[:, :k]).abs().max().item() <= 2e-6
        # The anchor is additive on the output: shifting it never changes the recurrent part.
        shifted = model(x, a + 1.5)
        torch.testing.assert_close(shifted - full, torch.full_like(full, 1.5), rtol=0, atol=1e-5)
        assert not torch.equal(full, a)


def test_dropout_only_in_train_mode():
    model = M.make_model(1701, 0.2)
    _randomize_head(model)
    x, a = _inputs(2)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x, a), model(x, a))
    assert model.dropout_p == 0.2 and M.make_model(1701, 0.0).dropout_p == 0.0


def test_numpy_lstm_matches_torch():
    model = M116.make_model("lstm", 1701).eval()
    _randomize_head(model, seed=9)
    x, _ = _inputs(4, b=3, t=15)
    with torch.no_grad():
        expected = model(x).numpy().astype(np.float64)
    weights = {"model." + k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    got = AU.lstm_delta(weights, x.numpy())
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)
    # A swapped gate order must not pass.
    broken = dict(weights)
    w = broken["model.recurrent.weight_ih_l0"].copy()
    broken["model.recurrent.weight_ih_l0"] = np.concatenate([w[64:128], w[:64], w[128:]])
    assert np.max(np.abs(AU.lstm_delta(broken, x.numpy()) - expected)) > 1e-3


def test_gelu_and_layer_norm_match_torch():
    v = torch.linspace(-4, 4, 33, dtype=torch.float64)
    np.testing.assert_allclose(AU.gelu(v.numpy()), torch.nn.functional.gelu(v).numpy(), rtol=0, atol=1e-12)
    x = torch.randn(4, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    w, b = torch.rand(64, dtype=torch.float64), torch.rand(64, dtype=torch.float64)
    ref = torch.nn.functional.layer_norm(x, (64,), w, b, 1e-5).numpy()
    np.testing.assert_allclose(AU.layer_norm(x.numpy(), w.numpy(), b.numpy()), ref, rtol=0, atol=1e-12)


def _cells(factor, seed=0, rules=3):
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(rules):
        cluster = rng.integers(0, 12, 200)
        ref = rng.uniform(1.0, 5.0, 200)
        cells.append((cluster, ref * factor, ref))
    return cells


def test_paired_bootstrap_identities():
    same = AU.paired_bootstrap(_cells(1.0), seed=20261201, draws=300)
    assert same["point_percent"] == pytest.approx(0.0, abs=1e-12)
    assert same["ci95_percent"] == pytest.approx([0.0, 0.0], abs=1e-10)
    assert not same["excludes_zero"] and same["reading"] == "no_difference_established"
    half = AU.paired_bootstrap(_cells(0.5), seed=20261201, draws=300)
    assert half["point_percent"] == pytest.approx(-50.0)
    assert half["ci95_percent"] == pytest.approx([-50.0, -50.0])
    assert half["excludes_zero"] and half["reading"] == "lower_error_established"
    again = AU.paired_bootstrap(_cells(0.5), seed=20261201, draws=300)
    assert again == half
    worse = AU.paired_bootstrap(_cells(1.2), seed=1, draws=300)
    assert worse["reading"] == "higher_error_established"
    assert math.isclose(worse["point_percent"], 20.0, rel_tol=1e-12)
    assert same["zero_support_redraws"] == 0 and same["generated"] == 300


def _sparse_cells():
    cells = _cells(0.8, seed=4)
    rng = np.random.default_rng(7)
    ref = rng.uniform(1.0, 5.0, 30)
    cells.append((np.full(30, 3), ref * 0.8, ref))  # this rule covers one of the 12 clusters
    return cells


def test_paired_bootstrap_redraws_draws_that_empty_a_rule():
    result = AU.paired_bootstrap(_sparse_cells(), seed=20261201, draws=400, chunk=64)
    assert result["draws"] == 400 and result["zero_support_redraws"] > 0
    assert result["generated"] == 400 + result["zero_support_redraws"]
    assert result["point_percent"] == pytest.approx(-20.0)
    assert result["ci95_percent"] == pytest.approx([-20.0, -20.0])
    assert AU.paired_bootstrap(_sparse_cells(), seed=20261201, draws=400, chunk=64) == result
    with pytest.raises(AssertionError):
        AU.paired_bootstrap(_sparse_cells(), seed=20261201, draws=400, chunk=64, max_generated=400)


def _statement(reading, point):
    return {"reading": reading, "point_percent": point, "ci95_percent": [point - 1.0, point + 1.0],
            "excludes_zero": reading != "no_difference_established"}


def test_paper_sentence_follows_number_of_lower_designs():
    lower, none = "lower_error_established", "no_difference_established"
    done = {u: "CONVERGED" for u in C.UNITS}
    r1 = {u: _statement(lower, -5.0) for u in C.UNITS}
    assert "in each of four designs" in AU.paper_sentence(r1, done)
    assert "not converged" not in AU.paper_sentence(r1, done)
    r1[C.UNITS[1]] = _statement(none, -0.5)
    r1[C.UNITS[3]] = _statement("higher_error_established", 4.0)
    mixed = AU.paper_sentence(r1, done)
    assert "established a lower error than GP+fast in " + C.UNITS[0] + ", " + C.UNITS[2] in mixed
    assert "did not in " + C.UNITS[1] + ", " + C.UNITS[3] in mixed
    assert all(u in mixed for u in C.UNITS) and "did not establish" not in mixed
    negative = AU.paper_sentence({u: _statement(none, 0.0) for u in C.UNITS}, done)
    assert negative.startswith("A recurrent residual on the causal GP did not establish a lower error")
    assert "in any of the four designs under" in negative


def test_paper_sentence_labels_non_converged_designs():
    lower, none = "lower_error_established", "no_difference_established"
    capped = {u: "CONVERGED" for u in C.UNITS}
    capped[C.UNITS[2]] = "SAFETY_CAPPED_NOT_CONVERGED"
    tag = C.UNITS[2] + " (not converged)"
    r1 = {u: _statement(lower, -5.0) for u in C.UNITS}
    every = AU.paper_sentence(r1, capped)
    assert tag + " -5.00 %" in every and every.count("(not converged)") == 1
    r1[C.UNITS[1]] = _statement(none, -0.5)
    mixed = AU.paper_sentence(r1, capped)
    assert "GP+fast in " + C.UNITS[0] + ", " + tag + ", " + C.UNITS[3] + " and did not in " + C.UNITS[1] in mixed
    negative = AU.paper_sentence({u: _statement(none, 0.0) for u in C.UNITS}, capped)
    assert "in any of the four designs (not converged: " + C.UNITS[2] + ") under" in negative
    with pytest.raises(AssertionError):
        AU.paper_sentence(r1, {u: "UNKNOWN" for u in C.UNITS})


def test_dropout_active_in_train_mode():
    model = M.make_model(1701, 0.2)
    _randomize_head(model)
    x, a = _inputs(3, b=2, t=10)
    model.train()
    torch.manual_seed(0)
    with torch.no_grad():
        first, second = model(x, a), model(x, a)
    assert not torch.equal(first, second)
    plain = M.make_model(1701, 0.0)
    _randomize_head(plain)
    plain.train()
    with torch.no_grad():
        assert torch.equal(plain(x, a), plain(x, a))


def test_queue_lock_single_instance(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    import queue128 as Q
    lock = tmp_path / "queue.lock"
    monkeypatch.setattr(Q, "LOCK", lock)
    Q.acquire_lock()
    assert json.loads(lock.read_text())["pid"] == os.getpid()
    # A live queue128.py holder refuses a second launch.
    monkeypatch.setattr(Q, "_cmdline", lambda pid: ["py", "ces_prediction/experiments/b128_gp_residual/queue128.py"])
    with pytest.raises(SystemExit):
        Q.acquire_lock()
    # A holder that no longer runs queue128.py is stale and is replaced.
    lock.write_text(json.dumps({"pid": 999999999, "created": 0}))
    monkeypatch.setattr(Q, "_cmdline", lambda pid: [])
    Q.acquire_lock()
    assert json.loads(lock.read_text())["pid"] == os.getpid()
    Q.release_lock()
    assert not lock.exists()
    lock.write_text(json.dumps({"pid": 999999999, "created": 0}))
    Q.release_lock()
    assert lock.exists()


def _data128():
    # Lazy: data128 imports data116 and its frozen chain; skip instead of failing if that chain needs local files.
    try:
        import data128
    except (FileNotFoundError, OSError) as exc:
        pytest.skip("data128 import needs local files: " + type(exc).__name__)
    return data128


def _anchor_part(rule, nan_at=None):
    values = {}
    for split in ("train", "val"):
        v = np.arange(4, dtype=np.float64) + (0.5 if split == "val" else 0.0)
        if nan_at is not None:
            v[nan_at] = np.nan
        values[split + "__" + rule + "__3__0"] = v
    counts = {s + "/" + rule: {"segment_rows": 4} for s in ("train", "val")}
    diff = {s + "/" + rule: {"compared_rows": 4, "max_abs_eV": 0.0} for s in ("train", "val")}
    return values, counts, diff


def test_merge_joins_rule_anchors_in_rule_order():
    A = _data128()
    parts = {rule: _anchor_part(rule, nan_at=1) for rule in reversed(C.TRAIN_RULES)}
    values, counts, diff = A._merge(parts)
    assert list(values) == [s + "__" + r + "__3__0" for r in C.TRAIN_RULES for s in ("train", "val")]
    assert list(counts) == [s + "/" + r for r in C.TRAIN_RULES for s in ("train", "val")] == list(diff)
    assert np.isnan(values["val__" + C.TRAIN_RULES[0] + "__3__0"][1])
    with pytest.raises(AssertionError):
        A._merge({rule: parts[rule] for rule in C.TRAIN_RULES[1:]})
    clash = dict(parts)
    clash[C.TRAIN_RULES[1]] = parts[C.TRAIN_RULES[0]]
    with pytest.raises(AssertionError):
        A._merge(clash)


def test_same_anchors_treats_nan_as_equal_and_flags_any_change():
    A = _data128()
    parts = {rule: _anchor_part(rule, nan_at=2) for rule in C.TRAIN_RULES}
    given = A._merge(parts)[0]
    cached = {k: v.copy() for k, v in given.items()}
    assert A._same_anchors(given, cached)
    key = next(iter(cached))
    cached[key][0] += 1e-12
    assert not A._same_anchors(given, cached)
    cached = {k: v.copy() for k, v in given.items()}
    cached[key][2] = 0.0
    assert not A._same_anchors(given, cached)
    cached = {k: v.copy() for k, v in given.items()}
    cached.pop(key)
    assert not A._same_anchors(given, cached)


def test_b125_yield_reads_only_fresh_waiting_status(tmp_path, monkeypatch):
    import time
    import queue128 as Q
    monkeypatch.setattr(Q.C, "ROOT", tmp_path)
    fresh, stale, running = tmp_path / "fresh.json", tmp_path / "stale.json", tmp_path / "running.json"
    fresh.write_text(json.dumps({"state": "waiting_for_gpu", "updated": time.time()}))
    stale.write_text(json.dumps({"state": "waiting_for_gpu", "updated": time.time() - 301}))
    running.write_text(json.dumps({"state": "running", "updated": time.time()}))
    monkeypatch.setattr(Q, "B125_STATUS", (stale, running, tmp_path / "missing.json"))
    assert Q.b125_waiting() == []
    monkeypatch.setattr(Q, "B125_STATUS", (stale, fresh))
    found = Q.b125_waiting()
    assert [f["file"] for f in found] == ["fresh.json"]
