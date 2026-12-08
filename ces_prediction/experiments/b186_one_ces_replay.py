"""Replay exactly one current-shot CES anchor over frozen model trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TAUS = (.1, .5, 1., 3.)
ANCHORS = (0., .5, 1.)
ELAPSED_BINS = (0., .1, .5, 1., 3., np.inf)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verified(folder):
    report = folder / "report.json"
    assert load(folder / "checks.json") == {"all_pass": True, "report_sha256": sha(report)}
    archive = folder / "test_predictions.npz"
    expected = load(report)["prediction_sha256"]
    assert sha(archive) == expected
    with np.load(archive, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}, expected


def pairs(support, lag):
    discharge, time = support[:, 1:3].T
    first, last = [], []
    for shot in np.unique(discharge):
        mask = np.flatnonzero(discharge == shot)
        tick = time[mask]
        preceding = np.searchsorted(tick, tick - lag - .0005)
        eligible = (preceding < len(tick)) & (abs(tick[preceding.clip(max=len(tick)-1)] - (tick - lag)) <= .0005)
        first.extend(mask[preceding[eligible]])
        last.extend(mask[eligible])
    return np.asarray(first, dtype=int), np.asarray(last, dtype=int)


def losses(y, pred, mask):
    residual = pred[mask] - y[mask]
    return {"rows": len(residual), "mse_eV2": float(np.mean(residual**2)),
            "rmse_eV": float(np.sqrt(np.mean(residual**2))),
            "mae_eV": float(np.mean(abs(residual))), "bias_eV": float(np.mean(residual))}


def score(support, baseline, prediction, cells, lags, rapid_threshold):
    truth = support[:, 3]
    differences = {}
    residual = truth - baseline
    correction = prediction - baseline
    baseline_sq = residual**2
    anchored_sq = (truth - prediction)**2
    gain = baseline_sq - anchored_sq
    wrong_sign = (residual * correction < 0) & (gain < -1e-10)
    overshoot = (residual * correction >= 0) & (gain < -1e-10)
    for name, mask in cells.items():
        if not mask.any():
            continue
        result = losses(truth, prediction, mask)
        before_mse = float(baseline_sq[mask].mean())
        differences[name] = {
            **result, "mse_change_pct": 100 * (result["mse_eV2"] / before_mse - 1),
            "wrong_sign_rows": int((wrong_sign & mask).sum()),
            "overshoot_rows": int((overshoot & mask).sum()),
            "improved_rows": int(((gain > 1e-10) & mask).sum()),
            "unchanged_rows": int(((abs(gain) <= 1e-10) & mask).sum()),
        }
    changes = {}
    for lag, (left, right) in lags.items():
        y, p = truth[right] - truth[left], prediction[right] - prediction[left]
        rises, calls = y >= rapid_threshold, p >= rapid_threshold
        hits = int(np.count_nonzero(rises & calls))
        changes[lag] = {"pairs": len(y), "change_mae_eV": float(abs(p - y).mean()),
                        "rise_pairs": int(rises.sum()), "called_rises": int(calls.sum()), "captured": hits,
                        "false_rise_rate": float((calls & ~rises).sum() / (~rises).sum())}
    return {"levels": differences, "changes": changes}


def replay(support, predictions, delay, cutoff, rapid_threshold):
    discharge, times = support[:, 1:3].T
    anchors, rows, elapsed, anchor_rows = {}, [], [], []
    for shot in np.unique(discharge):
        frame = np.flatnonzero(discharge == shot)
        valid = frame[times[frame] >= times[frame[0]] + delay - 1e-7]
        anchor = valid[0]
        remaining = valid[times[valid] > times[anchor]]
        assert remaining.size
        anchors[str(int(shot))] = {"time_s": float(times[anchor]), "truth_eV": float(support[anchor, 3]),
                                  "row": int(support[anchor, 0])}
        rows.extend(remaining)
        elapsed.extend(times[remaining] - times[anchor])
        anchor_rows.extend(np.full(len(remaining), anchor, dtype=int))
    rows, elapsed, anchor_rows = np.asarray(rows), np.asarray(elapsed), np.asarray(anchor_rows)
    assert np.all(elapsed > 0) and np.array_equal(discharge[rows], discharge[anchor_rows])
    target_support = support[rows]
    masks = {"all": np.ones(len(rows), dtype=bool),
             **{f"shot_{int(s)}": discharge[rows] == s for s in np.unique(discharge)},
             "strong_BES": target_support[:, 4] >= cutoff, "other_BES": target_support[:, 4] < cutoff}
    for lo, hi in zip(ELAPSED_BINS[:-1], ELAPSED_BINS[1:], strict=True):
        masks[f"elapsed_{lo:g}_{hi:g}"] = (elapsed >= lo) & (elapsed < hi)
    lags = {str(ms): pairs(target_support, ms / 1000) for ms in (10, 30)}
    output = {}
    for model, original in predictions.items():
        baseline, observed_anchor = original[rows], support[anchor_rows, 3]
        residual = observed_anchor - original[anchor_rows]
        variants = {"zero": baseline, "hold": observed_anchor, "offset": np.maximum(baseline + residual, 0)}
        variants.update({f"decay_{tau:g}": np.maximum(baseline + residual * np.exp(-elapsed / tau), 0)
                         for tau in TAUS})
        output[model] = {
            "anchor_residual_eV": {f"shot_{int(shot)}": float(residual[discharge[rows] == shot][0])
                                   for shot in np.unique(discharge)},
            "variants": {key: score(target_support, baseline, pred, masks, lags, rapid_threshold)
                         for key, pred in variants.items()},
        }
    return {"anchors": anchors, "scored_rows": len(rows), "models": output}


def compute(root):
    old, h1 = verified(root / "b182_matrix/input")
    new, h2 = verified(root / "b183_multisensor/input")
    receipt = load(root / "b182_matrix/input/cache_receipt.json")
    assert sha(root / "b182_matrix/input/cache.npz") == receipt["cache_sha256"]
    support = new["support"]
    assert np.array_equal(old["support"], support)
    assert np.array_equal(old["SNAP"], new["SNAP"])
    assert np.isfinite(support).all() and (support[:, 3] >= 0).all()
    models = {"SNAP": np.maximum(old["SNAP"], 0)}
    models.update({"B182/" + key: np.maximum(value, 0) for key, value in old.items()
                   if key.endswith("_ENVELOPE_CHANGE")})
    models.update({"B183/" + key: np.maximum(value, 0) for key, value in new.items()
                   if "_BES" in key})
    assert all(len(value) == len(support) and np.isfinite(value).all() for value in models.values())
    return {"batch": "B186", "prediction_sources": {"B182": h1, "B183": h2},
            "primary": "B183/TCN_BES", "primary_anchor": "0", "primary_variant": "decay_0.5",
            "replays": {f"{delay:g}": replay(support, models, delay, receipt["cutoff"], receipt["threshold_eV"])
                        for delay in ANCHORS},
            "exploratory_reused_test": True, "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.out / "report.json"
    result = compute(args.root)
    if args.verify:
        assert load(path) == result
        save(args.out / "checks.json", {"all_pass": True, "report_sha256": sha(path)})
        print("B186 VERIFIED")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        save(path, result)
        print("B186 COMPLETE")
