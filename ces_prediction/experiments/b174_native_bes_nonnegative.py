"""Calibrate physically non-negative intervals on frozen native BES predictions."""

import argparse

import numpy as np

from b172_native_bes_intervals import ARMS, OUT as PRIOR, base, prior, reference


OUT = PRIOR.parent / "b174_native_bes_nonnegative"


def physical_output(prediction, offsets):
    estimate = np.maximum(prediction, 0.0)
    lower, upper = (np.maximum(estimate + offset, 0.0) for offset in offsets)
    return estimate, lower, upper


def fit_offsets(prediction, truth, rank):
    residual = truth - prediction
    radius = np.sort(abs(residual))[rank - 1]
    ordered = np.sort(residual)
    pairs = zip(ordered[:len(ordered) - rank + 1], ordered[rank - 1:], strict=True)

    def projected_width(offsets):
        _, lower, upper = physical_output(prediction, offsets)
        return float((upper - lower).mean())

    return {"symmetric": (-radius, radius), "asymmetric": min(pairs, key=projected_width)}


def measure(p, truth, shots, offsets):
    estimate, lower, upper = physical_output(p, offsets)
    assert np.isfinite(upper).all() and np.all((lower >= 0) & (upper >= lower))
    hits = (truth >= lower - 1e-10) & (truth <= upper + 1e-10)
    return {
        "mean_width_eV": float((upper - lower).mean()),
        "coverage": float(hits.mean()),
        "lowest_endpoint_eV": float(lower.min()),
        "lower_clipped_rows": int((estimate + offsets[0] < 0).sum()),
        "coverage_by_shot": {str(int(s)): float(hits[shots == s].mean()) for s in np.unique(shots)},
    }


def compute():
    _, test = reference()
    path = PRIOR / "report.json"
    source = prior.read(path)
    assert prior.read(PRIOR / "checks.json") == {"all_pass": True, "report_sha256": base.sha(path)}
    assert source["b171_report_sha256"] == base.sha(prior.OUT / "report.json")
    assert source["calibration_sha256"] == base.sha(PRIOR / "calibration.npz")
    results = {}
    support = test["support"]
    curves = {"support": support}
    estimates = {arm: np.maximum(test[arm], 0.0) for arm in ARMS}
    with np.load(PRIOR / "calibration.npz", allow_pickle=False) as val:
        truth = val["support"][:, 3]
        assert len(truth) == source["rows"]["val"] and set(val["support"][:, 1]) == set(base.SPLITS["val"])
        assert (truth >= 0).all() and (support[:, 3] >= 0).all()
        for arm in ARMS:
            v = np.maximum(val[arm], 0.0)
            assert np.isfinite(v).all() and np.isfinite(test[arm]).all()
            fitted = fit_offsets(v, truth, source["rank"])
            variants = {}
            for name, offsets in fitted.items():
                calibration = measure(v, truth, val["support"][:, 1], offsets)
                assert calibration["coverage"] >= source["rank"] / len(truth)
                variants[name] = {
                    "offsets_eV": list(map(float, offsets)),
                    "val": calibration,
                    "test": measure(test[arm], support[:, 3], support[:, 1], offsets),
                }
            p, lower, upper = physical_output(test[arm], fitted["asymmetric"])
            curves[f"{arm}_estimate"] = p
            curves[f"{arm}_lower"] = lower
            curves[f"{arm}_upper"] = upper
            results[arm] = {
                "intervals": variants, "original_unprojected": source["models"][arm],
                "val_point_clipped_rows": int((val[arm] < 0).sum()),
                "test_point_clipped_rows": int((test[arm] < 0).sum()),
            }
    cutoff = prior.read(prior.OUT / "seal.json")["burst_cutoff"]
    points = prior.assess(support, estimates, cutoff)
    report = {"batch": "B174", "exploratory_reused_test": True, "rows": source["rows"],
              "legacy_designs": source["legacy_designs"], "b172_report_sha256": base.sha(path),
              "b171_report_sha256": source["b171_report_sha256"], "models": results, **points}
    return report, curves


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    verify = parser.parse_args().verify
    archive = OUT / "test_predictions.npz"
    output = OUT / "report.json"
    if not verify:
        OUT.mkdir(parents=True, exist_ok=False)
    report, curves = compute()
    if verify:
        with np.load(archive, allow_pickle=False) as stored:
            assert set(stored.files) == set(curves)
            assert all(np.array_equal(stored[key], value) for key, value in curves.items())
        assert prior.read(output) == {**report, "prediction_sha256": base.sha(archive)}
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(output)})
        print("B174 VERIFIED")
    else:
        np.savez_compressed(archive, **curves)
        base.save(output, {**report, "prediction_sha256": base.sha(archive)})
        print("B174 COMPLETE")
