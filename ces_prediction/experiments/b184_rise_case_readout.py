"""Outcome-selected illustration under strict, matched rise and accuracy criteria."""

import argparse

import numpy as np

from b179_dynamic_bes_case import DATA, read, save, sha

OUT = DATA / "b184_rise_case"
SOURCES = ("b180_native_bes_uprise", "b181_native_bes_gru", "b182_native_bes_models", "b183_native_sensor_factorial")
REFERENCES = ("TRAIN_mean", "SNAP")


def load(name):
    folder = DATA / name
    path = folder / "report.json"
    report = read(path)
    assert read(folder / "checks.json") == {"all_pass": True, "report_sha256": sha(path)}
    predictions = folder / "test_predictions.npz"
    assert sha(predictions) == report["prediction_sha256"]
    with np.load(predictions, allow_pickle=False) as data:
        return report, {key: data[key] for key in data.files}


def compute():
    sources = [load(name) for name in SOURCES]
    threshold = sources[0][0]["threshold_eV"]
    support = sources[0][1]["support"]
    _, shots, time, truth, _, _ = support.T
    ref = {key: sources[0][1][key] for key in REFERENCES}
    matrix = sources[2][1]
    candidates = {}
    for (report, arrays) in sources:
        assert np.array_equal(arrays["support"], support)
        batch = report["batch"]
        options = [key for key in arrays if key.startswith("ENVELOPE") and not key[-1].isdigit()] if batch == "B180" else []
        if batch == "B181":
            options = ["GRU_CHANGE"]
        elif batch == "B182":
            options = [key for key in arrays if key.split("_")[0] in ("GRU", "LSTM", "Mixer", "MLP", "Attention")
                       and not key.endswith("_SNAP")]
        elif batch == "B183":
            options = [key for key in arrays if "_BES" in key]
        for key in options:
            model = key.split("_")[0]
            checks = dict(ref)
            if batch in ("B181", "B182"):
                checks[model + "_SNAP"] = matrix[model + "_SNAP"]
            elif batch == "B183" and not key.endswith("_BES"):
                checks[model + "_BES"] = arrays[model + "_BES"]
            candidates[batch + "/" + key] = (arrays[key], checks)
    best = None
    counts = {key: 0 for key in candidates}
    eligible = 0
    for shot in np.unique(shots):
        indices = np.flatnonzero(shots == shot)
        splits = np.flatnonzero(abs(np.diff(time[indices]) - .010) > .0005) + 1
        for segment in np.split(indices, splits):
            for start in range(len(segment) - 49):
                ix = segment[start:start + 50]
                y = truth[ix]
                dy = y[3:] - y[:-3]
                up = dy >= threshold
                if up.sum() < 5:
                    continue
                eligible += 1
                lo, hi = np.percentile(y, [10, 90])
                for label, (prediction, checks) in candidates.items():
                    curve = prediction[ix]
                    guess = (curve[3:] - curve[:-3]) >= threshold
                    captured = int(np.count_nonzero(up & guess))
                    if captured < 3 or captured / guess.sum() < .60:
                        continue
                    errors = np.column_stack([curve - y, *[ref[ix] - y for ref in checks.values()]])
                    rmse = np.sqrt((errors**2).mean(axis=0))
                    delta_mae = abs(errors[3:] - errors[:-3]).mean(axis=0)
                    if rmse[0] > .90 * min(rmse[1:]) or delta_mae[0] > .90 * min(delta_mae[1:]):
                        continue
                    counts[label] += 1
                    ranking = (hi - lo, min(delta_mae[1:]) - delta_mae[0])
                    if best is not None and ranking <= tuple(best["ranking"]):
                        continue
                    best = {"model": label, "shot": int(shot), "start_s": float(time[ix[0]]),
                            "end_s": float(time[ix[-1]]), "ranking": list(map(float, ranking)),
                            "threshold_eV": threshold, "rise_pairs": int(up.sum()), "captured": captured,
                            "called": int(guess.sum()), "rmse_eV": dict(zip((label, *checks), map(float, rmse))),
                            "change30_mae_eV": dict(zip((label, *checks), map(float, delta_mae))),
                            "time": time[ix].tolist(), "truth": y.tolist(), "prediction": curve.tolist(),
                            "references": {key: ref[ix].tolist() for key, ref in checks.items()}}
    return {"batch": "B184", "eligible_windows": eligible, "qualified_by_model": counts,
            "chosen": best, "illustration_only": True,
            "sources": {report["batch"]: report["prediction_sha256"] for report, _ in sources},
            "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    path = OUT / "report.json"
    result = compute()
    if parser.parse_args().verify:
        assert read(path) == result
        save(OUT / "checks.json", {"all_pass": True, "report_sha256": sha(path)})
        print("B184 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        save(path, result)
        print("B184 COMPLETE")
