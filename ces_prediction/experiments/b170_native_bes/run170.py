"""Timestamp-bounded native BES features and a matched CPU TCN comparison."""
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw/fast_diagnostics"
GRID = DATA / "maintenance/b159_local_runtime/inputs/.b73/grid.npz"
OUT = DATA / "current/b170_native_bes"
CONFIG = Path(__file__).resolve().parents[1] / "b155_validation/config.json"
SPLITS = {
    "train": (31097, 31114, 31357, 31359, 31747, 31873, 31902),
    "val": (31921, 31923),
    "test": (32027, 32092, 32097),
}
CHANNELS = [f"BES_{row:02d}{col:02d}" for row in (1, 2, 3) for col in (5, 6, 7)]
ARMS = {"SNAP": 11, "PEAK": 29, "PEAK_DIR": 39}
SEEDS = (17001, 17002, 17003)
EPOCHS = (8, 16, 24)
CONTEXT = 31


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def raw_features(shot, query):
    path = RAW / ".cache" / f"s{shot}_BES.npz"
    with np.load(path, allow_pickle=False) as data:
        raw = data["x"]
        meta = json.loads(data["meta"].item())
    csv_path = RAW / f"s{shot}_BES.csv"
    rate, t0, t1 = (float(meta[key]) for key in ("fs_hz", "t0", "t1"))
    assert meta["shot"] == shot and meta["diag"] == "BES" and meta["channels"] == CHANNELS
    assert meta["csv"] == csv_path.name and csv_path.stat().st_size == int(meta["csv_signature"].split(":")[0])
    assert raw.shape == (meta["n"], 9) and np.isfinite(raw).all()
    assert rate in (500000, 1000000) and abs(float(meta["fs_est_hz"]) / rate - 1) < .0001
    assert abs(t0 + (len(raw) - 1) / rate - t1) < 2e-6
    margin = float(meta["max_clock_dev_s"]) + float(meta["print_quantum_s"]) / 2 + 2e-7
    assert 0 < margin < 20e-6
    lo = np.floor((query - .010 + margin - t0) * rate).astype(int) + 1
    hi = np.floor((query - margin - t0) * rate).astype(int) + 1
    keep = (lo >= 0) & (hi <= len(raw)) & (query - .010 >= t0) & (query <= t1 + margin)
    assert np.count_nonzero(keep) >= 100, shot
    nedge = int(rate * .001)
    feature, score, peak_age = [], [], []
    for t, a, b in zip(query[keep], lo[keep], hi[keep]):
        assert t0 + a / rate - margin > t - .010 - 1e-12
        assert t0 + (b - 1) / rate + margin <= t + 1e-12
        window = raw[a:b]
        assert len(window) >= int(.0099 * rate)
        peaks = window.argmax(axis=0)
        absolute = window[peaks, np.arange(9)]
        ages = 1000 * (t - (t0 + (a + peaks) / rate))
        trend = window[-nedge:].mean(axis=0) - window[:nedge].mean(axis=0)
        common = window.mean(axis=1)
        peak = int(common.argmax())
        coherence = np.mean(abs(peaks - peak) <= .0002 * rate)
        feature.append(np.r_[absolute, ages, trend, coherence])
        score.append(float(common[peak] - common[:nedge].mean()))
        peak_age.append(1000 * (t - (t0 + (a + peak) / rate)))
    return keep, np.asarray(feature), np.asarray(score), np.asarray(peak_age), {
        "sha256": sha(path), "rate_hz": rate, "clock_margin_s": margin, "native_rows": len(raw),
        "sensor_rows": int(keep.sum()),
    }


def prepare():
    cfg = json.loads(CONFIG.read_bytes())
    for key in tuple(os.environ):
        if key.startswith("CES_"):
            del os.environ[key]
    pins = {**cfg["pins"], "CES_B170_SCOPE": "NATIVE_BES_ZERO_CES"}
    os.environ.update(pins)
    grid_sha = sha(GRID)
    assert grid_sha == cfg["grid_sha256"]
    packets, receipt = [], {}
    with np.load(GRID, allow_pickle=False) as grid:
        shot_numbers, offsets = grid["shot"], grid["off"]
        times, truth, snapshots = grid["time"], grid["ti"], grid["fast"]
        for block, shots in SPLITS.items():
            for shot in shots:
                file, = np.flatnonzero(shot_numbers == shot)
                start, stop = offsets[file:file+2]
                assert np.isnan(truth[[start, stop-1]]).all() and np.allclose(times[[start, stop-1]], (0, 30))
                rows = np.arange(start + 1, stop - 1)
                assert np.all(np.diff(times[rows]) > 0)
                keep, feature, score, age, receipt[shot] = raw_features(shot, times[rows])
                rows = rows[keep]
                time = times[rows]
                x = np.column_stack((snapshots[rows, :9], np.log1p(np.diff(time, prepend=time[0])),
                                     np.ones(len(rows)), feature))
                y = truth[rows]
                assert not np.isinf(x).any() and not np.isinf(y).any()
                receipt[shot]["labelled_rows"] = int(np.isfinite(y).sum())
                assert receipt[shot]["labelled_rows"] >= 30, shot
                packets.append((block, shot, rows, time, x, y, score, age))
                print("PREP", shot, receipt[shot], flush=True)
    for left, right in zip(tuple(SPLITS.values()), tuple(SPLITS.values())[1:]):
        assert min(right) - max(left) > 3
    save(OUT / "input_receipt.json", {"grid_sha256": grid_sha, "pins": pins, "splits": SPLITS,
                                     "shot_sources": receipt, "runner_sha256": sha(Path(__file__))})
    return packets


def tensors(packets):
    x_train = np.concatenate([p[4] for p in packets if p[0] == "train"])
    y_train = np.concatenate([p[5] for p in packets if p[0] == "train"])
    center, scale = np.nanmean(x_train, axis=0), np.nanstd(x_train, axis=0)
    assert np.isfinite(center).all()
    center[10], scale[10] = 0, 1
    scale[scale < 1e-8] = 1
    mu, sd = float(np.nanmean(y_train)), float(np.nanstd(y_train))
    assert sd > 0
    cutoff = float(np.quantile(np.concatenate([p[6] for p in packets if p[0] == "train"]), .9))
    blocks = {}
    for block in SPLITS:
        windows, lens, data = [], [], []
        for key, shot, rows, time, x, y, score, age in packets:
            if key != block:
                continue
            x = np.nan_to_num((x - center) / scale, nan=0).astype("float32")
            query = np.flatnonzero(np.isfinite(y))
            n = np.minimum(query + 1, CONTEXT)
            offsets = np.arange(CONTEXT)[None, :]
            index = query[:, None] - n[:, None] + 1 + offsets
            available = offsets < n[:, None]
            window = x[np.where(available, index, 0)]
            window[~available] = 0
            assert np.all(index[available] <= np.broadcast_to(query[:, None], index.shape)[available])
            windows.append(window)
            lens.append(n)
            data.append(np.column_stack((rows[query], np.full(len(query), shot), time[query],
                                         y[query], score[query], age[query])))
        blocks[block] = (torch.from_numpy(np.concatenate(windows)), torch.from_numpy(np.concatenate(lens)),
                         np.concatenate(data))
    return blocks, mu, sd, cutoff, center, scale


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(39, 32)
        self.dilations = (1, 2, 4, 8)
        self.convs = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=d) for d in self.dilations)
        self.norms = nn.ModuleList(nn.LayerNorm(32) for _ in self.dilations)
        self.dropout = nn.Dropout(.1)
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, lengths):
        x = F.gelu(self.stem(x))
        for d, conv, norm in zip(self.dilations, self.convs, self.norms):
            features = norm(x).transpose(1, 2)
            x = x + self.dropout(F.gelu(conv(F.pad(features, (2*d, 0))).transpose(1, 2)))
        return self.head(x[torch.arange(len(x)), lengths-1]).squeeze(-1)


def masked(data, width):
    x, lengths, meta = data
    x = x.clone()
    x[..., width:] = 0
    return x, lengths, meta[:, 3]


@torch.inference_mode()
def predict(model, x, n, mu, sd):
    model.eval()
    return np.concatenate([model(xx, ll).numpy().astype(float) * sd + mu
                           for xx, ll in zip(x.split(128), n.split(128))])


def fit(arm, seed, train, val, mu, sd):
    torch.manual_seed(seed)
    model = TCN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS[-1], eta_min=.00001)
    x, n, y = train
    normalized = torch.from_numpy(((y-mu)/sd).astype("float32"))
    rng = torch.Generator().manual_seed(seed)
    val_errors = {}
    for epoch in range(1, EPOCHS[-1]+1):
        model.train()
        for indices in torch.randperm(len(y), generator=rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[indices], n[indices]), normalized[indices])
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        save(OUT / "status.json", {"phase": "train", "arm": arm, "seed": seed, "epoch": epoch})
        if epoch in EPOCHS:
            xv, nv, yv = val
            val_errors[epoch] = float(np.sum((predict(model, xv, nv, mu, sd)-yv)**2))
            torch.save(model.state_dict(), OUT / f"{arm}_{seed}_{epoch}.pt")
            print("VAL", arm, seed, epoch, val_errors[epoch], flush=True)
    return val_errors


def score(meta, preds, cutoff):
    shots, times, truth, strength, age = meta[:, 1:].T
    masks = {"all": np.ones(len(truth), dtype=bool), "strong_peak": strength >= cutoff,
             "strong_earlier_peak": (strength >= cutoff) & (age >= 1),
             "below_peak_cutoff": strength < cutoff}
    masks.update({f"shot_{int(s)}": shots == s for s in np.unique(shots)})
    out = {}
    for name, mask in masks.items():
        cells = {}
        for arm, pred in preds.items():
            e = pred[mask] - truth[mask]
            if e.size:
                mse = float(np.dot(e, e) / len(e))
                cells[arm] = {"mse_eV2": mse, "rmse_eV": float(np.sqrt(mse)), "mae_eV": float(np.mean(abs(e)))}
        if cells:
            ref = cells["SNAP"]["mse_eV2"]
            for cell in cells.values():
                cell["mse_change_percent_vs_snap"] = 100 * (cell["mse_eV2"] / ref - 1)
        out[name] = {"rows": int(mask.sum()), "shots": int(len(np.unique(shots[mask]))), "models": cells}
    changes = {}
    for lag in (.010, .020):
        right, left = [], []
        for shot in np.unique(shots):
            ix = np.flatnonzero(shots == shot)
            for i in ix:
                candidates = ix[np.abs(times[ix] - (times[i] - lag)) < .0005]
                assert len(candidates) <= 1
                if len(candidates):
                    left.append(candidates[0])
                    right.append(i)
        target = truth[right] - truth[left]
        assert target.size
        directions = abs(target) >= 100
        vals = {}
        for name, pred in preds.items():
            delta = pred[right] - pred[left]
            vals[name] = {"change_mae_eV": float(np.mean(abs(delta - target))),
                          "direction_accuracy_percent": 100 * float(np.mean(np.sign(delta[directions]) == np.sign(target[directions]))) if directions.any() else None}
        changes[str(round(lag*1000))] = {"pairs": len(target), "directional_pairs": int(directions.sum()), "models": vals}
    return {"levels": out, "changes": changes}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    save(OUT / "status.json", {"phase": "read_inputs"})
    blocks, mu, sd, cutoff, center, scale = tensors(prepare())
    val_errors = {}
    for arm, width in ARMS.items():
        train, val = (masked(blocks[block], width) for block in ("train", "val"))
        for seed in SEEDS:
            val_errors[f"{arm}_{seed}"] = fit(arm, seed, train, val, mu, sd)
    pooled = {epoch: sum(e[epoch] for e in val_errors.values()) for epoch in EPOCHS}
    selected = min(EPOCHS, key=lambda e: (pooled[e], e))
    seal = {f"{arm}_{seed}": sha(OUT / f"{arm}_{seed}_{selected}.pt") for arm in ARMS for seed in SEEDS}
    save(OUT / "selection.json", {"epoch": selected, "pooled_val_sse_eV2": pooled, "val_sse_eV2": val_errors,
                                 "weights_sha256": seal, "target_mean": mu, "target_sd": sd,
                                 "input_mean": center.tolist(), "input_sd": scale.tolist(), "burst_cutoff": cutoff})
    predictions = {}
    for arm, width in ARMS.items():
        x, lengths, y = masked(blocks["test"], width)
        for seed in SEEDS:
            member = f"{arm}_{seed}"
            path = OUT / f"{member}_{selected}.pt"
            assert sha(path) == seal[member]
            model = TCN()
            model.load_state_dict(torch.load(path, weights_only=True))
            predictions[member] = predict(model, x, lengths, mu, sd)
        predictions[arm] = np.mean([predictions[f"{arm}_{seed}"] for seed in SEEDS], axis=0)
    assert all(np.isfinite(p).all() for p in predictions.values())
    predictions["TRAIN_mean"] = np.full_like(y, mu)
    support = blocks["test"][2]
    np.savez_compressed(OUT / "test_predictions.npz", support=support, **predictions)
    report = {"batch": "B170", "selected_epoch": selected, "prediction_sha256": sha(OUT / "test_predictions.npz"),
              "selection_sha256": sha(OUT / "selection.json"), "input_receipt_sha256": sha(OUT / "input_receipt.json"),
              "rows": {name: len(block[2]) for name,block in blocks.items()}, "intervals": "NOT READ: three test groups",
              "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
              **score(support, {name: predictions[name] for name in (*ARMS, "TRAIN_mean")}, cutoff)}
    save(OUT / "report.json", report)
    save(OUT / "status.json", {"phase": "complete", "epoch": selected})
    print("COMPLETE", report["rows"], selected, flush=True)


def verify():
    report = json.loads((OUT / "report.json").read_bytes())
    assert sha(OUT / "test_predictions.npz") == report["prediction_sha256"]
    assert sha(OUT / "selection.json") == report["selection_sha256"]
    assert sha(OUT / "input_receipt.json") == report["input_receipt_sha256"]
    selection = json.loads((OUT / "selection.json").read_bytes())
    with np.load(OUT / "test_predictions.npz") as p:
        support = p["support"]
        truth = support[:, 3]
        assert len(set(support[:, 0])) == len(truth) and set(support[:, 1]) == set(SPLITS["test"])
        assert len(truth) == report["rows"]["test"]
        for arm in (*ARMS, "TRAIN_mean"):
            errors = p[arm] - truth
            assert np.isfinite(errors).all()
            if arm in ARMS:
                assert np.array_equal(p[arm], np.mean([p[f"{arm}_{seed}"] for seed in SEEDS], axis=0))
            else:
                assert np.all(p[arm] == selection["target_mean"])
            assert np.isclose(np.mean(errors**2), report["levels"]["all"]["models"][arm]["mse_eV2"])
            assert np.isclose(np.mean(abs(errors)), report["levels"]["all"]["models"][arm]["mae_eV"])
        expected = score(support, {k: p[k] for k in (*ARMS, "TRAIN_mean")}, selection["burst_cutoff"])
        assert expected == {k: report[k] for k in expected}
    save(OUT / "checks.json", {"all_pass": True, "report_sha256": sha(OUT / "report.json")})
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    if cli.parse_args().verify:
        verify()
    else:
        main()
