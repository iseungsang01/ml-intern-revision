"""Read out a reproducible illustrative window from saved B171 predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data/current"
SOURCE = DATA / "b171_bes_attribution"
OUT = DATA / "b179_dynamic_bes_case"
KEYS = ("TRAIN_mean", "SNAP", "TIME_ONLY")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def compute():
    report = SOURCE / "report.json"
    audit = read(report)
    assert read(SOURCE / "checks.json") == {"all_pass": True, "report_sha256": sha(report)}
    path = SOURCE / "test_predictions.npz"
    assert sha(path) == audit["prediction_sha256"]
    with np.load(path, allow_pickle=False) as data:
        _, shots, time, truth, _, _ = data["support"].T
        estimates = np.column_stack([data[key] for key in KEYS])
    assert len(time) == audit["rows"]["test"]
    level_candidates, joint_candidates = [], []
    n_windows = 0
    for shot in np.unique(shots):
        indexes = np.flatnonzero(shots == shot)
        breaks = np.flatnonzero(abs(np.diff(time[indexes]) - .010) > .0005) + 1
        for segment in np.split(indexes, breaks):
            for start in range(len(segment) - 49):
                ix = segment[start:start + 50]
                n_windows += 1
                residual = estimates[ix] - truth[ix, None]
                level = np.sqrt((residual**2).mean(axis=0))
                if level[2] >= min(level[:2]):
                    continue
                change = abs(np.diff(residual, axis=0)).mean(axis=0)
                lo, hi = np.percentile(truth[ix], [10, 90])
                entry = {"shot": int(shot), "start_s": float(time[ix[0]]), "end_s": float(time[ix[-1]]),
                         "ces_interdecile_eV": float(hi - lo), "indices": ix.tolist(),
                         "level_rmse_eV": dict(zip(KEYS, map(float, level), strict=True)),
                         "change_mae_eV": dict(zip(KEYS, map(float, change), strict=True))}
                level_candidates.append(entry)
                if change[2] < min(change[:2]):
                    joint_candidates.append(entry)
    chosen = max(joint_candidates or level_candidates, key=lambda entry: entry["ces_interdecile_eV"], default=None)
    return {"batch": "B179", "windows": n_windows, "level_candidates": len(level_candidates),
            "joint_candidates": len(joint_candidates), "chosen": chosen, "b171_prediction_sha256": sha(path),
            "status": "outcome-selected illustrative window",
            "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    result = compute()
    path = OUT / "report.json"
    if parser.parse_args().verify:
        assert read(path) == result
        save(OUT / "checks.json", {"all_pass": True, "report_sha256": sha(path)})
        print("B179 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        save(path, result)
        print("B179 COMPLETE")
