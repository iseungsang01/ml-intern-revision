"""Compare 99%-target relative and additive native BES intervals."""

import argparse
import math

import numpy as np

from b175_native_bes_p99 import ARMS, OUT as P99, PHYSICAL, PRIOR, base, checked, fit_offsets, prior

OUT = PRIOR.parent / "b176_native_bes_relative_intervals"


def fit_ratio(prediction, truth, rank):
    ratios = np.sort(truth / np.maximum(prediction, 1.0))
    assert np.isfinite(ratios).all() and (ratios > 0).all()
    radius = np.sort(abs(np.log(ratios)))[rank - 1]
    lo, hi = ratios[:len(ratios) - rank + 1], ratios[rank - 1:]
    i = int(np.argmin(hi - lo))
    return {"log_symmetric": np.exp([-radius, radius]), "relative_asymmetric": (lo[i], hi[i])}


def score(lower, upper, truth, shots):
    assert np.isfinite(upper).all() and np.all((lower >= 0) & (upper >= lower))
    hit = (truth >= lower - 1e-10) & (truth <= upper + 1e-10)
    widths = upper - lower

    def summary(mask):
        count = int(mask.sum())
        return {"rows": count, "coverage": float(hit[mask].mean()) if count else None,
                "mean_width_eV": float(widths[mask].mean()) if count else None}

    return {
        **summary(np.ones(len(truth), dtype=bool)),
        "lower_min_eV": float(lower.min()), "zero_lower_rows": int((lower == 0).sum()),
        "by_shot": {str(int(s)): summary(shots == s) for s in np.unique(shots)},
        "truth_below_500_eV": summary(truth < 500), "truth_at_least_500_eV": summary(truth >= 500),
    }


def endpoints(prediction, parameters, relative):
    if relative:
        positive = np.maximum(prediction, 1.0)
        return tuple(positive * value for value in parameters)
    return tuple(np.maximum(prediction + value, 0.0) for value in parameters)


def compute():
    previous, cal, physical = map(checked, (P99, PRIOR, PHYSICAL))
    val_path, test_path = PRIOR / "calibration.npz", PHYSICAL / "test_predictions.npz"
    assert cal["calibration_sha256"] == base.sha(val_path)
    assert previous["b174_prediction_sha256"] == physical["prediction_sha256"] == base.sha(test_path)
    models = {}
    with np.load(val_path, allow_pickle=False) as val, np.load(test_path, allow_pickle=False) as test:
        val_shots, val_truth = val["support"][:, 1], val["support"][:, 3]
        test_shots, truth = test["support"][:, 1], test["support"][:, 3]
        assert len(val_truth) == previous["rows"]["val"] and len(truth) == previous["rows"]["test"]
        assert (val_truth > 0).all() and (truth > 0).all()
        val_rank = math.ceil(.99 * (len(val_truth) + 1))
        test_rank = math.ceil(.99 * len(truth))
        for arm in ARMS:
            v, p = np.maximum(val[arm], 0), test[f"{arm}_estimate"]
            val_parameters = fit_ratio(v, val_truth, val_rank)
            additive = previous["models"][arm]["val_fitted_intervals"]["asymmetric"]
            val_parameters["additive_asymmetric"] = additive["offsets_eV"]
            operational = {}
            for name, params in val_parameters.items():
                relative = name != "additive_asymmetric"
                validation = score(*endpoints(v, params, relative), val_truth, val_shots)
                assert validation["coverage"] >= val_rank / len(val_truth)
                measured = score(*endpoints(p, params, relative), truth, test_shots)
                if not relative:
                    assert measured["coverage"] == additive["test"]["coverage"]
                    assert measured["mean_width_eV"] == additive["test"]["mean_width_eV"]
                operational[name] = {"val": validation, "test": measured, "parameters": list(map(float, params))}
            ratios = fit_ratio(p, truth, test_rank)["relative_asymmetric"]
            offsets = fit_offsets(p, truth, test_rank)["asymmetric"]
            models[arm] = {
                "val_fitted": operational,
                "test_only_matched": {
                    "relative": score(*endpoints(p, ratios, True), truth, test_shots),
                    "additive": score(*endpoints(p, offsets, False), truth, test_shots),
                },
            }
    return {"batch": "B176", "rows": previous["rows"], "legacy_designs": previous["legacy_designs"],
            "exploratory_reused_test": True, "b175_report_sha256": base.sha(P99 / "report.json"),
            "nominal_coverage": .99, "models": models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    path = OUT / "report.json"
    if parser.parse_args().verify:
        assert prior.read(path) == compute()
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
        print("B176 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        base.save(path, compute())
        print("B176 COMPLETE")
