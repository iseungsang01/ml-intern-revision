"""Fit matched native-BES and NBI TCN controls from checked archived features."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

import b185_elice_rolling as rolling

root = Path(__file__).resolve().parents[2]
base, matrix, old = rolling.base, rolling.matrix, rolling.old
fixed = root / "data/maintenance/b183_deploy/input"
native = root / "data/maintenance/b185_deploy/input"
pins = {
    "CES_DROP_STUCK_TARGETS": "1", "CES_TI_SPIKE_CUT_EV": "3000", "CES_PER_SHOT_NORM": "0",
    "CES_SEQ_ZERO_MC": "1", "CES_SEQ_ZERO_VT_HISTORY": "1",
    "CES_B155_SCOPE": "FRESH_COMMON_CHRONO_NESTED_DEVELOPMENT", "CES_B170_SCOPE": "NATIVE_BES_ZERO_CES",
}
columns = ("PNB_tot", "NB1B_P", "NB1C_P", "NB2A_P", "NB2B_P", "NB2C_P")
arms = ("BES", "NBI", "NBI_BES")


def power_at(shot, time):
    path = root / "data/raw/nbi" / f"s{shot}_NBI.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [(float(row["time"]), *(float(row[key]) if row[key].strip() else np.nan for key in columns))
                for row in csv.DictReader(stream)]
    values = np.asarray(rows)
    assert not np.isinf(values).any() and (np.diff(values[:, 0]) > 0).all()
    index = np.searchsorted(values[:, 0], time + .55e-6, side="right") - 1
    age = time - values[index, 0]
    assert (index >= 0).all() and ((age >= -.55e-6) & (age <= .0105)).all(), shot
    return np.maximum(values[index, 1:], 0), base.sha(path)


def prepare():
    receipt, arrays = matrix.array_cache(fixed)
    grids_receipt, grids = matrix.array_cache(native)
    split = old.read(root / "data/current/b170_native_bes/input_receipt.json")
    assert all(split["pins"][key] == value for key, value in pins.items())
    windows, retained, hashes, ages = {}, {}, {}, {}
    for stage in ("train", "test"):
        support = arrays[stage + "_support"]
        history = arrays[stage + "_length"]
        windows[stage] = np.zeros((*arrays[stage + "_x"].shape[:2], len(columns)), dtype=np.float32)
        retained[stage] = []
        ages[stage] = np.zeros(len(support))
        for shot in split["splits"][stage]:
            grid = grids[str(shot)]
            rows = np.flatnonzero(support[:, 1] == shot)
            query = np.searchsorted(grid[:, 0], support[rows, 0])
            assert np.array_equal(grid[query, :3], support[rows][:, [0, 2, 3]])
            assert np.array_equal(history[rows], np.minimum(query + 1, history.max()))
            power, hashes[str(shot)] = power_at(shot, grid[:, 1])
            offsets = np.arange(windows[stage].shape[1])
            valid = offsets < history[rows, None]
            indices = query[:, None] - history[rows, None] + 1 + offsets
            windows[stage][rows] = power[np.where(valid, indices, 0)]
            ages[stage][rows] = support[rows, 2] - grid[0, 1]
            retained[stage].append(power[np.unique(indices[valid])])
    training = np.concatenate(retained["train"])
    center, spread = np.nanmean(training, axis=0), np.nanstd(training, axis=0)
    assert np.isfinite(center).all() and np.isfinite(spread).all()
    for stage, values in windows.items():
        valid = np.arange(values.shape[1]) < arrays[stage + "_length"][:, None]
        available = valid[..., None] & np.isfinite(values)
        normalized = np.where(available, (values - center) / np.where(spread > 0, spread, 1), 0)
        windows[stage] = np.concatenate((normalized, available), axis=-1).astype(np.float32)
    manifest = {"pins": pins, "b183_cache_sha256": receipt["cache_sha256"],
                "b185_cache_sha256": grids_receipt["cache_sha256"], "raw_sha256": hashes,
                "training_mean": center.tolist(), "training_sd": spread.tolist()}
    return receipt, arrays, windows, ages["test"], manifest


def summary(support, age, predictions):
    shots = support[:, 1].astype(int)
    masks = {"all": np.ones(len(age), dtype=bool), "0_to_100_ms": age < .1,
             "100_to_500_ms": (.1 <= age) & (age < .5), "at_least_500_ms": age >= .5}
    masks.update({f"shot_{shot}": shots == shot for shot in np.unique(shots)})
    output = {}
    for key, mask in masks.items():
        errors = {arm: estimate[mask] - support[mask, 3] for arm, estimate in predictions.items()}
        metrics = {arm: {"rmse_eV": float(np.sqrt(np.mean(e**2))), "mae_eV": float(np.mean(abs(e))),
                         "bias_eV": float(np.mean(e))} for arm, e in errors.items() if len(e)}
        output[key] = {"rows": int(mask.sum()), "shots": int(len(set(shots[mask]))), "models": metrics,
                       "rmse_change_eV": {ref: metrics["NBI_BES"]["rmse_eV"] - metrics[ref]["rmse_eV"]
                                          for ref in ("BES", "NBI")} if metrics else {}}
    return output


def run(out, device):
    receipt, arrays, windows, age, inputs = prepare()
    out.mkdir(parents=True, exist_ok=False)
    base.save(out / "input_receipt.json", inputs)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    lengths = {k: torch.as_tensor(arrays[k + "_length"], device=device) for k in windows}
    station = arrays["train_support"]
    mu, sd = receipt["mu"], receipt["sd"]
    target = torch.as_tensor((station[:, 3] - mu) / sd, dtype=torch.float32, device=device)
    valid = old.previous_pairs(station)
    output, hashes = {}, {}
    for arm in arms:
        parts = {}
        for name, nbi in windows.items():
            x = arrays[name + "_x"].copy()
            x[..., 39:99] = 0
            if arm == "NBI":
                x[..., :9] = 0
                x[..., 11:39] = 0
            nbi_values = nbi.copy()
            if arm == "BES":
                nbi_values[..., :len(columns)] = 0
            parts[name] = torch.as_tensor(np.concatenate((x, nbi_values), axis=-1), device=device)
        members = []
        for seed in base.SEEDS:
            torch.manual_seed(seed)
            model = base.TCN()
            model.stem = nn.Linear(parts["train"].shape[-1], 32)
            model.to(device)
            matrix.fit(model, parts["train"], lengths["train"], target, valid,
                       True, receipt["threshold_eV"] / sd, seed)
            file = out / f"{arm}_{seed}.pt"
            torch.save(model.state_dict(), file)
            hashes[file.name] = base.sha(file)
            members.append(matrix.predict(model, parts["test"], lengths["test"], mu, sd))
            print("B188 COMPLETE", arm, seed, flush=True)
        output[arm] = np.mean(members, axis=0)
    support = arrays["test_support"]
    archive = out / "test_predictions.npz"
    np.savez_compressed(archive, support=support, age_s=age, **output)
    result = {"batch": "B188", "predictions_sha256": base.sha(archive), "weights_sha256": hashes,
              "input_receipt_sha256": base.sha(out / "input_receipt.json"), "intervals": "NOT READ",
              "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}, "results": summary(support, age, output)}
    report = out / "report.json"
    base.save(report, result)
    with np.load(archive, allow_pickle=False) as saved:
        assert summary(saved["support"], saved["age_s"], {arm: saved[arm] for arm in arms}) == result["results"]
    assert all(base.sha(out / name) == digest for name, digest in hashes.items())
    base.save(out / "checks.json", {"all_pass": True, "report_sha256": base.sha(report)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cfg = parser.parse_args()
    run(cfg.out, cfg.device)
