"""Assemble verified relative-error results for the HWP thesis."""

import json
from statistics import mean, median

import numpy as np

from build_baseline_figures import ROOT, audited, read, sha, trace_data
from build_native_bes_figure import verified_report

CURRENT = ROOT / "data/current"
MAINTENANCE = ROOT / "data/maintenance"
MODELS = {
    "b171_bes_attribution": ("SNAP", "WINDOW_MEAN", "MAX_ONLY", "TIME_ONLY", "PEAK"),
    "b180_native_bes_uprise": ("SNAP", "TIME_ONLY", "ENVELOPE", "TRAIN_mean"),
    "b183_native_sensor_factorial": ("TCN_BES", "TCN_BES_ECEI", "TCN_BES_MC", "TCN_BES_ECEI_MC"),
    "b188_native_nbi": ("BES", "NBI", "NBI_BES"),
}


def metrics(actual, prediction):
    assert np.isfinite(prediction).all() and np.all(actual > 0)
    error = prediction - actual
    return {"median_percent": float(np.median(100 * abs(error) / actual)),
            "rmse_eV": float(np.sqrt(np.mean(error**2))), "mae_eV": float(np.mean(abs(error)))}


def generate():
    primary = audited("b155_validation.json", "b155_checks.json")
    _, _, truth, prediction = trace_data(primary)
    results = {"larger_cohort": {name: metrics(truth, est) for name, est in prediction.items()}}
    original = None
    for batch, arms in MODELS.items():
        folder = CURRENT / batch
        report = verified_report(folder)
        path = folder / "test_predictions.npz"
        key = "predictions_sha256" if batch == "b188_native_nbi" else "prediction_sha256"
        assert sha(path) == report[key]
        means = report["results"]["all"] if batch == "b188_native_nbi" else report["levels"]["all"]
        with np.load(path, allow_pickle=False) as data:
            support = data["support"]
            if original is None:
                original = support
            assert np.array_equal(support, original)
            overall = {}
            for arm in arms:
                values = metrics(support[:, 3], data[arm])
                assert np.isclose(values["rmse_eV"], means["models"][arm]["rmse_eV"])
                values["by_shot"] = {}
                for shot in np.unique(support[:, 1]):
                    rows = support[:, 1] == shot
                    values["by_shot"][str(int(shot))] = metrics(support[rows, 3], data[arm][rows])
                if "changes" in report:
                    values["change_mae_eV"] = report["changes"]["10"]["models"][arm]["change_mae_eV"]
                overall[arm] = values
            results[batch] = {"rows": len(support), "models": overall}
    matched = read(MAINTENANCE / "b192_matched_interpolation/report.json")
    assert matched["all_checks_passed"] and matched["pooled"]["rows"] == 1511
    entries = {shot: {key: v["median_ape_percent"] for key, v in row["models"].items()}
               for shot, row in matched["discharges"].items()}
    pooled = {key: val["median_ape_percent"] for key, val in matched["pooled"]["models"].items()}
    results["common"] = {"pooled": pooled, "shots": entries,
        "rows": {shot: row["rows"] for shot, row in matched["discharges"].items()},
        "mean_of_shots": {key: mean(row[key] for row in entries.values()) for key in pooled},
        "median_of_shots": {key: median(row[key] for row in entries.values()) for key in pooled}}
    results["beam_control"] = read(ROOT / "docs/paper/evidence/extended_chronological.json")["auxiliary"][
        "contrasts"]["NBI_BES_vs_NBI"]
    return results


if __name__ == "__main__":
    target = MAINTENANCE / "b195_thesis_percentage/report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(generate(), indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(target.relative_to(ROOT).as_posix())
