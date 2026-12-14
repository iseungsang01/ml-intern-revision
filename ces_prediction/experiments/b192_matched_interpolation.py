"""Compare frozen high-rate TCN and archived CES estimates on common frames."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARCHIVE = DATA / "archive/runs"
CURRENT = DATA / "current"
SHOTS = (32027, 32092, 32097)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recorded_predictions(batch, arms, sources):
    folder = CURRENT / batch
    report = folder / "report.json"
    checks = folder / "checks.json"
    predictions = folder / "test_predictions.npz"
    check_data = json.loads(checks.read_bytes())
    assert check_data["all_pass"] and check_data["report_sha256"] == digest(report)
    assert json.loads(report.read_bytes())["prediction_sha256"] == digest(predictions)
    for path in (report, checks, predictions):
        sources[str(path.relative_to(ROOT))] = digest(path)
    with np.load(predictions, allow_pickle=False) as archive:
        return archive["support"], {arm: archive[arm] for arm in arms}


def linear_errors(rows, references, index, truth, sources):
    folds = []
    for fold in range(5):
        path = ARCHIVE / "b70_rescore" / f"b39p_v2h_cut_r2_f{fold}" / "comparison_errors_test.npz"
        sources[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path, allow_pickle=False) as f:
            folds.append(np.column_stack((f["CES_TI_shot"] * 1_000_000 + f["CES_TI_row"],
                                          f["CES_TI_y_true"], f["CES_TI_se_linear"],
                                          f["CES_TI_se_pchip"], f["CES_TI_se_gp"])))
    ordered = np.concatenate(folds)
    ordered = ordered[np.argsort(ordered[:, 0])]
    assert len(ordered) == len(np.unique(ordered[:, 0])) == len(rows["gi"])
    keys = rows["fidx"][index] * 1_000_000 + references["drow"][index]
    matched = np.searchsorted(ordered[:, 0], keys)
    assert np.all(matched < len(ordered))
    matched = ordered[matched]
    assert np.array_equal(matched[:, 0], keys) and np.array_equal(matched[:, 1], truth)
    assert np.allclose(matched[:, 3], (references["P"][index] - truth) ** 2)
    assert np.allclose(matched[:, 4], (references["O"][index] - truth) ** 2)
    return matched[:, 2]


def rolling_tx(rows, references, index, sources):
    estimates = np.full(len(rows["gi"]), np.nan)
    for q in range(1, 5):
        path = CURRENT / "runs/b73/trees" / f"V3_q{q}__TX__F.npz"
        sources[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            assert np.isnan(estimates[data["idx"]]).all()
            estimates[data["idx"]] = data["est"]
    path = ROOT / "archive/legacy_docs/paper/b83_interp.json"
    sources[str(path.relative_to(ROOT))] = digest(path)
    report = json.loads(path.read_bytes())
    assert all(report["checks"].values())
    all_v3 = references["formed"] & np.isfinite(estimates)
    assert all_v3.sum() == report["counts"]["V3"]["reference_rows"]
    rmse = np.sqrt(np.mean((estimates[all_v3] - rows["y"][all_v3]) ** 2))
    assert np.isclose(rmse, report["estimators"]["V3"]["TX"]["RMSE"]["point"])
    return estimates[index]


def summarize(truth, squared_errors):
    mean = float(truth.mean())
    values = {}
    for model, errors in squared_errors.items():
        assert errors.shape == truth.shape and np.all(errors >= 0) and np.isfinite(errors).all()
        rmse = float(np.sqrt(errors.mean()))
        values[model] = {"rmse_eV": rmse, "nrmse_percent": 100 * rmse / mean,
                         "median_ape_percent": float(np.median(100 * np.sqrt(errors) / truth))}
    return {"rows": len(truth), "mean_ces_eV": mean, "models": values}


def main():
    sources = {}
    support, b180 = recorded_predictions("b180_native_bes_uprise", ("SNAP", "ENVELOPE"), sources)
    other, b183 = recorded_predictions("b183_native_sensor_factorial", ("TCN_BES",), sources)
    assert np.array_equal(support, other)
    gid = support[:, 0].astype(np.int64)
    shot = support[:, 1].astype(np.int64)
    assert np.array_equal(gid, support[:, 0]) and len(np.unique(gid)) == len(gid)
    assert tuple(np.unique(shot)) == SHOTS
    paths = (CURRENT / "runs/b73/rows.npz", ARCHIVE / "b83/refs.npz",
             DATA / "maintenance/b159_local_runtime/inputs/.b73/grid.npz")
    for path in paths:
        sources[str(path.relative_to(ROOT))] = digest(path)
    with np.load(paths[0], allow_pickle=False) as packed:
        rows = {key: packed[key] for key in ("gi", "shot", "y", "fidx")}
    with np.load(paths[1], allow_pickle=False) as packed:
        references = {key: packed[key] for key in ("formed", "drow", "P", "O")}
    with np.load(paths[2], allow_pickle=False) as grid:
        assert np.array_equal(grid["time"][gid], support[:, 2])
        assert np.array_equal(grid["ti"][gid], support[:, 3])
        assert np.array_equal(grid["shot"][grid["fidx"][gid]], shot)

    assert np.all(np.diff(rows["gi"]) > 0)
    position = np.searchsorted(rows["gi"], gid)
    position = np.minimum(position, len(rows["gi"]) - 1)
    matched = rows["gi"][position] == gid
    assert np.array_equal(rows["shot"][position[matched]], shot[matched])
    target_error = float(np.max(np.abs(rows["y"][position[matched]] - support[matched, 3])))
    assert target_error <= 0.001
    retained = matched & references["formed"][position]
    index = position[retained]
    truth = rows["y"][index]
    assert np.all(truth > 0)
    tx = rolling_tx(rows, references, index, sources)
    errors = {
        "B180_10ms_BES": (b180["SNAP"][retained] - truth) ** 2,
        "B180_1ms_BES": (b180["ENVELOPE"][retained] - truth) ** 2,
        "B183_1ms_BES": (b183["TCN_BES"][retained] - truth) ** 2,
        "linear": linear_errors(rows, references, index, truth, sources),
        "PCHIP": (references["P"][index] - truth) ** 2,
        "offline_GP": (references["O"][index] - truth) ** 2,
        "rolling_TX": (tx - truth) ** 2,
    }
    report = {"batch": "B192", "all_checks_passed": True, "sources_sha256": sources,
              "candidate_rows": len(support), "missing_b73_rows": int((~matched).sum()),
              "missing_brackets": int((matched & ~retained).sum()), "max_ces_difference_eV": target_error,
              "pooled": summarize(truth, errors), "discharges": {}}
    for discharge in SHOTS:
        mask = shot[retained] == discharge
        report["discharges"][str(discharge)] = summarize(truth[mask], {k: v[mask] for k, v in errors.items()})
    folder = DATA / "maintenance/b192_matched_interpolation"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "report.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("pooled", "discharges")}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
