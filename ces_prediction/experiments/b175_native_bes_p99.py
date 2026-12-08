"""Compare point-error tails and 99%-target intervals on frozen BES estimates."""

import argparse
import math

import numpy as np

from b174_native_bes_nonnegative import ARMS, OUT as PHYSICAL, PRIOR, base, fit_offsets, measure, prior, reference

OUT = PRIOR.parent / "b175_native_bes_p99"


def checked(folder):
    path = folder / "report.json"
    assert prior.read(folder / "checks.json") == {
        "all_pass": True, "report_sha256": base.sha(path)}
    return prior.read(path)


def tail(error):
    ordered = np.sort(abs(error))
    return {
        "p99_eV": float(ordered[math.ceil(.99 * len(ordered)) - 1]),
        "worst_1pct_mean_eV": float(ordered[-math.ceil(.01 * len(ordered)):].mean()),
        "rows": len(ordered),
    }


def readout():
    frozen, saved = reference()
    calibrated = checked(PRIOR)
    physical = checked(PHYSICAL)
    calibration_path = PRIOR / "calibration.npz"
    test_path = PHYSICAL / "test_predictions.npz"
    assert physical["prediction_sha256"] == base.sha(test_path)
    assert physical["b172_report_sha256"] == base.sha(PRIOR / "report.json")
    assert calibrated["calibration_sha256"] == base.sha(calibration_path)
    models = {}
    with np.load(calibration_path, allow_pickle=False) as val, np.load(test_path, allow_pickle=False) as test:
        assert np.array_equal(test["support"], saved["support"])
        _, shots, time, truth, _, _ = test["support"].T
        _, val_shots, _, val_truth, _, _ = val["support"].T
        assert len(val_truth) == frozen["rows"]["val"]
        right = np.flatnonzero((shots[1:] == shots[:-1]) & (abs(np.diff(time) - .01) < .0005)) + 1
        assert len(right) == frozen["changes"]["10"]["pairs"]
        left = right - 1
        actual_change = truth[right] - truth[left]
        val_rank = math.ceil(.99 * (len(val_truth) + 1))
        test_rank = math.ceil(.99 * len(truth))
        for arm in ARMS:
            predicted = test[f"{arm}_estimate"]
            assert np.array_equal(predicted, np.maximum(saved[arm], 0))
            val_predicted = np.maximum(val[arm], 0)
            intervals = {}
            for name, offsets in fit_offsets(val_predicted, val_truth, val_rank).items():
                calibration = measure(val_predicted, val_truth, val_shots, offsets)
                assert calibration["coverage"] >= val_rank / len(val_truth)
                intervals[name] = {"offsets_eV": list(map(float, offsets)), "val": calibration,
                                   "test": measure(predicted, truth, shots, offsets)}
            matched = {
                name: measure(predicted, truth, shots, offsets)
                for name, offsets in fit_offsets(predicted, truth, test_rank).items()
            }
            delta = predicted[right] - predicted[left]
            modeled_error = predicted - truth
            models[arm] = {
                "level": tail(modeled_error),
                "level_by_shot": {str(int(s)): tail(modeled_error[shots == s]) for s in np.unique(shots)},
                "change10": tail(delta - actual_change),
                "val_fitted_intervals": intervals,
                "test_only_matched_intervals": matched,
            }
    for model in models.values():
        for metric in ("level", "change10"):
            model[metric]["p99_difference_vs_persistence_eV"] = (
                model[metric]["p99_eV"] - models["TRAIN_mean"][metric]["p99_eV"])
    return {"batch": "B175", "rows": frozen["rows"], "legacy_designs": physical["legacy_designs"],
            "exploratory_reused_test": True, "b174_prediction_sha256": base.sha(test_path),
            "nominal_coverage": .99, "models": models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    output = OUT / "report.json"
    if parser.parse_args().verify:
        assert prior.read(output) == readout()
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(output)})
        print("B175 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        base.save(output, readout())
        print("B175 COMPLETE")
