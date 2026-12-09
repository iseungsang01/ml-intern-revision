"""Independently recompute B189 scores from archived arrays."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/current/b189_reconstructed_supervision"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    path = OUT / "report.json"
    report = json.loads(path.read_bytes())
    assert sha(OUT / "predictions.npz") == report["predictions_sha256"]
    with np.load(OUT / "predictions.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    y, groups = arrays["measured"], arrays["group"]
    assert len(y) == report["scoring_rows"] and np.isfinite(y).all()
    assert len(np.unique(arrays["grid_row"])) == len(y)
    for name, metrics in report["metrics"].items():
        estimate = arrays[name]
        if name != "TCN":
            assert np.array_equal(estimate, np.mean([
                arrays[f"{name}_{seed}"] for seed in (15501, 15502, 15503)
            ], axis=0))
        residual = estimate - y
        assert np.isclose(float(np.linalg.norm(residual) / np.sqrt(len(y))), metrics["rmse_eV"])
        assert np.isclose(float(np.linalg.norm(residual, ord=1) / len(y)), metrics["mae_eV"])

    units = np.unique(groups)
    rng = np.random.default_rng(16020261208)
    resampled = rng.multinomial(len(units), np.repeat(1 / len(units), len(units)), size=20_000)
    for contrast, result in report["contrasts"].items():
        candidate, reference = contrast.split("_vs_")
        a, b = ((arrays[key] - y)**2 for key in (candidate, reference))
        totals = np.array([[x[groups == unit].sum() for unit in units] for x in (a, b)])
        samples = resampled @ totals.T
        lo, hi = np.percentile(100 * (samples[:, 0] / samples[:, 1] - 1), [2.5, 97.5])
        assert result["rows"] == len(y) and result["groups"] == len(units)
        assert np.isclose(100 * (a.sum() / b.sum() - 1), result["MSE_change_percent"])
        assert np.allclose([lo, hi], result["ci95"])
        assert result["excludes_zero"] == bool(lo > 0 or hi < 0)
    (OUT / "checks.json").write_text(json.dumps({
        "all_pass": True, "report_sha256": sha(path), "verified_seed_means": True,
        "independent_paired_metrics": True,
    }, indent=2) + "\n", encoding="utf-8")
    print("B189 INDEPENDENT CHECKS PASS")


if __name__ == "__main__":
    main()
