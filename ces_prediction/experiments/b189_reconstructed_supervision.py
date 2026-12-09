"""Train and audit the registered single-channel B189 comparison."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Use the same cleaned dataset and treatment as the frozen snapshot protocol.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "b155_validation/config.json"
CONFIG = json.loads(CONFIG_PATH.read_bytes())
for name in tuple(os.environ):
    if name.startswith("CES_"):
        del os.environ[name]
os.environ.update(CONFIG["pins"])
os.environ["CES_B189_SCOPE"] = "RECONSTRUCTED_SUPERVISION_ZERO_CES"
sys.path.insert(0, str(HERE / "b155_validation"))
sys.path.insert(0, str(HERE / "b160_support"))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common160 import paired_mse
from data155 import Archive


GRID = ROOT / "data/current/runs/b73/grid.npz"
GP = ROOT / "data/archive/runs/b68_aux/aux_ti_offline_gp.npz"
GP_META = GP.with_name("meta.json")
FROZEN = ROOT / "data/current/b160_support/features.npz"
FROZEN_CHECK = ROOT / "docs/paper/evidence/b160_checks.json"
EXPECTED_GP = "9b9e6e49e5e8e501bbb588645bf1c47da298f57c2d831b02d4b69d12516638d2"
EXPECTED_GP_META = "5424f8372debd31ea41c016b52189ede93f4e4f8db80988a9496df1e2a200ec0"
OUT = ROOT / "data/current/b189_reconstructed_supervision"
ARMS = ("REAL", "RECON", "AUGMENT")
HISTORY = 16
OUTPUT = 8
BATCH = 1024
EPOCHS = 6


class TrajectoryDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(11, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.fusion = nn.Sequential(nn.Linear(32 * 4 + 11, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv1d(8, 16, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, windows):
        context = self.encoder(windows).flatten(1)
        latent = self.fusion(torch.cat((context, windows[:, :, -1]), dim=1))
        return self.decoder(latent.view(-1, 8, 2)).squeeze(1)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_registration(commit):
    files = (
        Path(__file__), HERE / "PREREGISTRATION_B189.md", CONFIG_PATH,
        HERE / "verify_b189_reconstructed_supervision.py",
        CONFIG_PATH.with_name("data155.py"), HERE / "b160_support/common160.py",
    )
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        committed = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{name}"])
        assert committed.replace(b"\r\n", b"\n") == path.read_bytes().replace(b"\r\n", b"\n"), name
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in files}


def train_labels(archive, dev):
    assert digest(GP) == EXPECTED_GP and digest(GP_META) == EXPECTED_GP_META
    meta = json.loads(GP_META.read_bytes())
    assert meta["drop_stuck"] and meta["spike_cut_ev"] == 3000
    with np.load(GRID, allow_pickle=False) as grid, np.load(GP, allow_pickle=False) as cached:
        for grid_key, cache_key in (("names", "names"), ("off", "offsets")):
            assert np.array_equal(grid[grid_key], cached[cache_key]), cache_key
        grid_rows = archive.gi[dev]
        assert np.array_equal(grid["time"][grid_rows].astype("float32"), cached["time"][grid_rows])
        real = archive.y[dev]
        assert np.array_equal(real.astype("float32"), cached["ti"][grid_rows], equal_nan=True)
        recon = cached["aux"][grid_rows]
        both_sides = cached["past"][grid_rows] & cached["future"][grid_rows]
    reconstructed = np.isfinite(recon)
    assert not np.isinf(recon).any()
    observed = np.isfinite(real)
    assert observed.any() and (reconstructed & ~observed).any()
    return {
        "REAL": real, "RECON": recon, "AUGMENT": np.where(observed, real, recon),
    }, {
        "measured": int(observed.sum()), "reconstructed": int(reconstructed.sum()),
        "reconstructed_without_both_sides": int((reconstructed & ~both_sides).sum()),
        "filled_missing": int((reconstructed & ~observed).sum()),
    }


def lookback(archive, queries, width):
    indexes = queries[:, None] - np.arange(width - 1, -1, -1)
    valid = indexes >= archive.start[queries, None]
    return np.maximum(indexes, archive.start[queries, None]), valid


def input_windows(archive, queries, stats):
    indexes, valid = lookback(archive, queries, HISTORY)
    assert np.all(archive.file[indexes] == archive.file[queries, None])
    assert np.all(archive.t[indexes] <= archive.t[queries, None])
    mu = np.asarray(stats["sensor_mu"][:9])
    sigma = np.asarray(stats["sensor_sd"][:9])
    bes = np.nan_to_num((archive.fast[:, :9] - mu) / sigma)
    row = np.column_stack((bes, np.log1p(archive.dt), np.ones(len(archive.y))))[indexes]
    row[~valid] = 0
    assert np.isfinite(row).all()
    return torch.from_numpy(row.transpose(0, 2, 1).astype(np.float32).copy())


def output_labels(archive, queries, labels, stats):
    indexes, valid = lookback(archive, queries, OUTPUT)
    backmap = np.full(len(archive.y), -1, dtype=np.int64)
    backmap[queries] = np.arange(len(queries))
    assert (backmap[indexes] >= 0).all(), "Decoder target must never use an evaluation row"
    rows = labels[backmap[indexes]]
    mask = np.isfinite(rows) & valid
    normalized = np.where(mask, (rows - stats["target_mu"]) / stats["target_sd"], 0)
    return torch.from_numpy(normalized.astype(np.float32)), torch.from_numpy(mask)


def loss_at(model, windows, truth, mask):
    residual = (model(windows) - truth).square()
    return (residual * mask).sum() / mask.sum().clamp_min(1)


def frozen_reference(archive):
    checked = json.loads(FROZEN_CHECK.read_bytes())
    assert checked["all_pass"] and digest(FROZEN) == checked["original_pack_sha256"]
    q = archive.test_q
    with np.load(FROZEN, allow_pickle=False) as saved:
        eligible = np.isfinite(saved["truth"])
        for key, expected in (
            ("shot", archive.shots[archive.file[q]]), ("time", archive.t[q]),
            ("group", archive.group[q]), ("truth", archive.y[q]),
        ):
            assert np.array_equal(saved[key][eligible], expected), key
        reference = saved["point"][eligible]
    assert np.isfinite(reference).all()
    return reference


@torch.inference_mode()
def predict(model, windows, stats):
    model.eval()
    values = torch.cat([model(x)[:, -1] for x in windows.split(BATCH)]).numpy().astype(np.float64)
    return values * stats["target_sd"] + stats["target_mu"]


def fit(windows, targets, valid, seed):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = TrajectoryDecoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(windows), generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_at(model, windows[indices], targets[indices], valid[indices])
            loss.backward()
            optimizer.step()
        assert torch.isfinite(loss)
    return model


def aggregate(predictions, truth, group):
    rmse_mae = {}
    for name, prediction in predictions.items():
        error = prediction - truth
        rmse_mae[name] = {"rmse_eV": float(np.sqrt(np.mean(error**2))), "mae_eV": float(np.mean(abs(error)))}
    pairs = (("TCN", "RECON"), ("RECON", "REAL"), ("AUGMENT", "REAL"))
    contrasts = {
        f"{a}_vs_{b}": paired_mse(predictions[a], predictions[b], truth, group) for a, b in pairs
    }
    return rmse_mae, contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--qualify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    sources = check_registration(args.commit)
    archive = Archive(ROOT / "data", CONFIG)
    dev = np.flatnonzero(np.isin(archive.group, archive.dev_groups))
    stats = archive.stats(archive.dev_groups)
    labels, coverage = train_labels(archive, dev)
    windows = input_windows(archive, dev, stats)
    targets = {arm: output_labels(archive, dev, values, stats) for arm, values in labels.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    if args.qualify:
        frozen_reference(archive)
        n = min(BATCH, len(windows))
        for y, mask in targets.values():
            model = TrajectoryDecoder()
            loss = loss_at(model, windows[:n], y[:n], mask[:n])
            loss.backward()
            assert mask[:n].any() and torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        write_json(OUT / "qualification.json", {"all_pass": True, "commit": args.commit, "coverage": coverage})
        print("B189 QUALIFICATION PASS", flush=True)
        return
    qualification = json.loads((OUT / "qualification.json").read_bytes())
    assert qualification["all_pass"] and qualification["commit"] == args.commit
    assert qualification["coverage"] == coverage
    test_windows = input_windows(archive, archive.test_q, stats)
    members = {}
    for arm in ARMS:
        for seed in CONFIG["seeds"]:
            key = f"{arm}_{seed}"
            began = time.monotonic()
            print(f"B189 FIT {key}", flush=True)
            model = fit(windows, *targets[arm], seed)
            torch.save(model.state_dict(), OUT / f"{key}.pt")
            members[key] = predict(model, test_windows, stats)
            print(f"B189 DONE {key} {time.monotonic()-began:.1f}s", flush=True)
    compare = {arm: np.mean([members[f"{arm}_{seed}"] for seed in CONFIG["seeds"]], axis=0) for arm in ARMS}
    compare["TCN"] = frozen_reference(archive)
    q = archive.test_q
    truth, group = archive.y[q], archive.group[q]
    np.savez_compressed(OUT / "predictions.npz", measured=truth, group=group, grid_row=archive.gi[q], **compare, **members)
    metrics, contrasts = aggregate(compare, truth, group)
    write_json(OUT / "report.json", {
        "batch": "B189", "commit": args.commit, "coverage": coverage, "scoring_rows": len(q),
        "metrics": metrics, "contrasts": contrasts, "source_hashes": sources,
        "input_hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in (GRID, GP, GP_META, FROZEN)},
        "predictions_sha256": digest(OUT / "predictions.npz"),
        "legacy_designs": {key: "NOT RUN" for key in ("V1", "V2", "V3", "V4")},
    })
    print("B189 REPORT WRITTEN", flush=True)


if __name__ == "__main__":
    main()
