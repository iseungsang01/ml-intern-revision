"""Independent CPU readout of completed KSTAR controls on Elice."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audited(folder, receipt):
    status = read(folder / receipt)
    path = folder / "report.json"
    assert status.get("all_pass") or status.get("phase") == "complete"
    assert status["report_sha256"] == sha(path)
    return read(path)


def checked_archive(folder, name, digest):
    path = folder / name
    assert digest == sha(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def interval(point, draws):
    lo, hi = np.quantile(draws, [.025, .975])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}


def matched(result, reference, key):
    np.testing.assert_allclose(result["point"], reference[key], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(result["ci95"], reference["ci95"], rtol=1e-7, atol=1e-8)
    assert result["excludes_zero"] == reference["excludes_zero"]


def compute(root):
    b155 = root / "validation_b155/artifacts"
    b156 = root / "current_tcn_b156/artifacts"
    b166 = root / "registered_166_167/b166"
    b169 = root / "loss_b169/artifacts"
    base, current = (audited(path, "checks.json") for path in (b155, b156))
    order, loss = (audited(path, "status.json") for path in (b166, b169))
    assert all(read(path / "qualification.json")["all_pass"] for path in (b166, b169))
    for folder, report in ((b166.parent, order), (b169.parent, loss)):
        for relative_path, expected in report["manifest"]["sha256"].items():
            assert sha(folder / relative_path) == expected, relative_path
    assert current["support_sha256"] == base["support_sha256"]
    support = checked_archive(b155, "TEST_support.npz", base["support_sha256"])
    truth, group = support["truth"], support["group"]
    references = checked_archive(b155, "TEST_predictions.npz", base["prediction_sha256"])
    current_pred = checked_archive(b156, "predictions.npz", current["prediction_sha256"])
    order_pred = checked_archive(b166, "predictions.npz", order["predictions_sha256"])
    loss_pred = checked_archive(b169, "predictions.npz", loss["prediction_sha256"])
    for key in ("TCN", "TCN_BES"):
        np.testing.assert_array_equal(references[key], order_pred[key])
    np.testing.assert_array_equal(current_pred["TCN_current"], order_pred["TCN_current"])
    np.testing.assert_array_equal(references["TCN_BES"], loss_pred["original"])
    unique, inverse = np.unique(group, return_inverse=True)
    groups, rows = len(unique), len(truth)
    assert len(np.unique(support["gi"])) == rows == loss["rows"] == order["contrasts"]["all"]["rows"]
    assert groups == order["contrasts"]["all"]["groups"]
    counts = np.bincount(inverse)

    def weights(seed, repetitions):
        return np.random.default_rng(seed).multinomial(groups, np.full(groups, 1 / groups), repetitions)

    def errors(pred):
        assert pred.shape == truth.shape and np.isfinite(pred).all()
        return abs(truth - pred)

    ratio_weights = weights(166, 2000)
    squared = {name: errors(pred)**2 for name, pred in order_pred.items()}

    def ratio(a, b):
        grouped = [np.bincount(inverse, weights=value) for value in (a, b)]
        return interval(100 * (a.mean() / b.mean() - 1),
                        100 * ((ratio_weights @ grouped[0]) / (ratio_weights @ grouped[1]) - 1))

    order_out = {}
    for key, expected in order["contrasts"]["all"]["comparisons"].items():
        a, b = key.split("/")
        order_out[key] = ratio(squared[a], squared[b])
        matched(order_out[key], expected, "mse_change_pct")
    order_out["ORDER_MEAN/ORDER_SHUFFLE"] = ratio(squared["ORDER_MEAN"], squared["ORDER_SHUFFLE"])

    loss_weights = weights(169, 5000)
    tail_weights = weights(178, 2000)
    tail_rank = np.ceil(.99 * (tail_weights @ counts)).astype(int)
    absolute = {name: errors(pred) for name, pred in loss_pred.items()}
    tails = {}
    for name, error in absolute.items():
        index = np.argsort(error, kind="stable")
        sorted_errors, sorted_groups = error[index], inverse[index]
        draws = np.empty(len(tail_weights))
        for i, w in enumerate(tail_weights):
            cumulative = np.cumsum(w[sorted_groups])
            draws[i] = sorted_errors[np.searchsorted(cumulative, tail_rank[i])]
        tails[name] = (float(sorted_errors[int(np.ceil(.99 * rows)) - 1]), draws)

    def diff(a, b):
        delta = a - b
        return interval(delta.mean(), (loss_weights @ np.bincount(inverse, weights=delta)) / (loss_weights @ counts))

    loss_out = {}
    for key, comparison in loss["comparisons"].items():
        a, b = key.split("/")
        ea, eb = absolute[a], absolute[b]
        metrics = {"mae": diff(ea, eb), "mse": diff(ea**2, eb**2),
                   "tail": diff((ea > 400).astype(float), (eb > 400).astype(float))}
        for name, observed in metrics.items():
            matched(observed, comparison["all"][name], "difference")
        va, da = tails[a]
        vb, db = tails[b]
        metrics["p99"] = interval(va - vb, da - db)
        loss_out[key] = metrics
    return {"batch": "B178", "rows": rows, "groups": groups, "exploratory_reused_test": True,
            "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
            "source_report_sha256": {label: sha(folder / "report.json") for label, folder in (
                ("B155", b155), ("B156", b156), ("B166", b166), ("B169", b169))},
            "order_mse_percent": order_out, "loss_differences": loss_out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.out / "report.json"
    result = compute(args.root)
    if args.verify:
        assert read(path) == result
        (args.out / "checks.json").write_text(json.dumps(
            {"all_pass": True, "report_sha256": sha(path)}, indent=2) + "\n", encoding="utf-8")
        print("B178 VERIFIED")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("B178 COMPLETE")
