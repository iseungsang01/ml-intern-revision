"""Read out the fixed half-to-double tolerance on frozen predictions."""

import argparse

import numpy as np

from b176_native_bes_relative_intervals import ARMS, PHYSICAL, PRIOR, base, checked, prior

OUT = PRIOR.parent / "b177_native_bes_tolerance"


def readout(data, suffix):
    _, shot, _, truth, _, _ = data["support"].T
    assert np.isfinite(truth).all() and (truth >= 0).all()
    masks = {
        "all": np.ones(len(truth), dtype=bool),
        "truth_below_500_eV": truth < 500,
        "truth_at_least_500_eV": truth >= 500,
        **{str(int(s)): shot == s for s in np.unique(shot)},
    }
    output = {}
    for arm in ARMS:
        estimate = np.maximum(data[arm + suffix], 0.0)
        assert np.isfinite(estimate).all()
        low, high = truth < .5 * estimate, truth > 2 * estimate
        width = 1.5 * estimate
        counts = {}
        for label, mask in masks.items():
            n = int(mask.sum())
            assert n
            below, above = int(low[mask].sum()), int(high[mask].sum())
            counts[label] = {"rows": n, "below": below, "above": above,
                             "coverage": (n - below - above) / n,
                             "mean_width_eV": float(width[mask].mean())}
        output[arm] = counts
    return output


def compute():
    calibration, physical = map(checked, (PRIOR, PHYSICAL))
    val_path, test_path = PRIOR / "calibration.npz", PHYSICAL / "test_predictions.npz"
    assert calibration["calibration_sha256"] == base.sha(val_path)
    assert physical["prediction_sha256"] == base.sha(test_path)
    assert physical["b172_report_sha256"] == base.sha(PRIOR / "report.json")
    with np.load(val_path, allow_pickle=False) as val, np.load(test_path, allow_pickle=False) as test:
        assert [len(x["support"]) for x in (val, test)] == [physical["rows"][k] for k in ("val", "test")]
        return {"batch": "B177", "band_multipliers": [.5, 2], "legacy_designs": physical["legacy_designs"],
                "exploratory_reused_test": True, "val": readout(val, ""), "test": readout(test, "_estimate")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    path = OUT / "report.json"
    if parser.parse_args().verify:
        assert prior.read(path) == compute()
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
        print("B177 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        base.save(path, compute())
        print("B177 COMPLETE")
