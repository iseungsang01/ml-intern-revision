"""Read out interval width and observed coverage from frozen residuals."""

import argparse
import math

import numpy as np

from b172_native_bes_intervals import ARMS, OUT as PRIOR, base, prior, reference


OUT = PRIOR.parent / "b173_native_bes_width"


def score(residual, shots, lower, upper):
    hits = (residual >= lower) & (residual <= upper)
    return {
        "lower_offset_eV": float(lower), "upper_offset_eV": float(upper),
        "width_eV": float(upper - lower), "coverage": float(hits.mean()),
        "coverage_by_shot": {str(int(s)): float(hits[shots == s].mean()) for s in np.unique(shots)},
    }


def compute():
    _, test = reference()
    report_path = PRIOR / "report.json"
    report = prior.read(report_path)
    assert prior.read(PRIOR / "checks.json") == {"all_pass": True, "report_sha256": base.sha(report_path)}
    assert report["b171_report_sha256"] == base.sha(prior.OUT / "report.json")
    assert report["calibration_sha256"] == base.sha(PRIOR / "calibration.npz")
    results = {}
    with np.load(PRIOR / "calibration.npz", allow_pickle=False) as val:
        assert len(val["support"]) == report["rows"]["val"]
        assert len(test["support"]) == report["rows"]["test"]
        for arm in ARMS:
            cal_error = val["support"][:, 3] - val[arm]
            test_error = test["support"][:, 3] - test[arm]
            assert np.isfinite(cal_error).all() and np.isfinite(test_error).all()
            signed = np.sort(cal_error)
            absolute = np.sort(abs(cal_error))
            sweeps = {}
            for pct in (95, 94, 93, 92):
                rank = math.ceil((len(signed) + 1) * pct / 100)
                radius = absolute[rank - 1]
                mid = (len(signed) - rank) // 2
                first = int(np.argmin(signed[rank - 1:] - signed[:len(signed) - rank + 1]))
                bounds = {
                    "symmetric": (-radius, radius),
                    "central_signed": (signed[mid], signed[mid + rank - 1]),
                    "shortest_signed": (signed[first], signed[first + rank - 1]),
                }
                sweeps[str(pct)] = {
                    name: score(test_error, test["support"][:, 1], lower, upper)
                    for name, (lower, upper) in bounds.items()
                }
            assert sweeps["95"]["symmetric"]["width_eV"] == report["models"][arm]["width_eV"]
            assert sweeps["95"]["symmetric"]["coverage"] == report["models"][arm]["test_coverage"]
            diagnostic_radius = np.sort(abs(test_error))[math.ceil(.95 * len(test_error)) - 1]
            summary = {"sweep": sweeps, "test_only_symmetric_95_diagnostic": score(
                test_error, test["support"][:, 1], -diagnostic_radius, diagnostic_radius)}
            if arm in ("SNAP", "TIME_ONLY"):
                radius = absolute[report["rank"] - 1]
                tail = {}
                for shot in base.SPLITS["val"]:
                    errors = cal_error[val["support"][:, 1] == shot]
                    p90, p95 = np.quantile(abs(errors), [.90, .95])
                    tail[str(shot)] = {
                        "rows": len(errors), "median_eV": float(np.median(errors)),
                        "p90_abs_eV": float(p90), "p95_abs_eV": float(p95),
                        "below_bound": int((errors < -radius).sum()),
                        "above_bound": int((errors > radius).sum()),
                        "outside_800_eV": int((abs(errors) > 800).sum()),
                    }
                summary["calibration_shot_tail"] = tail
            results[arm] = summary
    return {"batch": "B173", "exploratory_reused_test": True, "rows": report["rows"],
            "legacy_designs": report["legacy_designs"], "b172_report_sha256": base.sha(report_path),
            "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    output = OUT / "report.json"
    if parser.parse_args().verify:
        assert prior.read(output) == compute()
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(output)})
        print("B173 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        base.save(output, compute())
        print("B173 COMPLETE")
