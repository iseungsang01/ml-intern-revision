"""Matched native BES subwindow features and rapid-change loss."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "b171_bes_attribution"))
import run171 as old

base = old.base
OUT = base.DATA / "current/b180_native_bes_uprise"
ARMS = ("ENVELOPE", "ENVELOPE_CHANGE")
FIXED = ("SNAP", "TRAIN_mean", "TIME_ONLY", "PEAK_CHANGE")


def save_status(path, payload):
    for attempt in range(8):
        try:
            base.save(path, payload)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.05 * (attempt + 1))


def subwindows(packets, receipt):
    replaced = []
    for block, shot, row, time, x, y, strength, age in packets:
        source = base.RAW / ".cache" / f"s{shot}_BES.npz"
        info = receipt["shot_sources"][str(shot)]
        assert base.sha(source) == info["sha256"]
        with np.load(source, allow_pickle=False) as archive:
            signal = archive["x"].mean(axis=1, dtype=np.float64)
            origin = json.loads(archive["meta"].item())["t0"]
        margin, rate = info["clock_margin_s"], info["rate_hz"]
        edge = time[:, None] + (np.arange(11) - 10) * .001
        edge[:, 0] += margin
        edge[:, -1] -= margin
        index = np.floor((edge - origin) * rate).astype(int) + 1
        assert np.all(index[:, 0] >= 0) and np.all(index[:, -1] <= len(signal))
        assert np.all(np.diff(index, axis=1) > 0)
        assert np.all(origin + index[:, 0] / rate - margin > time - .010 - 1e-12)
        assert np.all(origin + (index[:, -1] - 1) / rate + margin <= time + 1e-12)
        prefix = np.r_[0., np.cumsum(signal)]
        means = np.diff(prefix[index], axis=1) / np.diff(index, axis=1)
        features = x.copy()
        features[:, 29:39] = means - means[:, :1]
        replaced.append((block, shot, row, time, features, y, strength, age))
    return base.tensors(replaced)


def fit_rapid(seed, train, val, valid, threshold, mu, sd):
    torch.manual_seed(seed)
    model = base.TCN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=24, eta_min=.00001)
    x, n, labels = train
    normalized = torch.from_numpy(((labels - mu) / sd).astype("float32"))
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, 25):
        model.train()
        for indices in torch.randperm(len(labels), generator=rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            paired = valid[indices]
            preceding = indices[paired] - 1
            both = torch.cat((indices, preceding))
            predicted = model(x[both], n[both])
            current = predicted[:len(indices)]
            loss = F.mse_loss(current, normalized[indices])
            if len(preceding):
                observed = normalized[indices[paired]] - normalized[preceding]
                delta = current[paired] - predicted[len(indices):]
                weight = 1 + 2 * (observed.abs() >= threshold / sd)
                loss = loss + (weight * abs(delta - observed)).sum() / weight.sum()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        save_status(OUT / "status.json", {"phase": "train", "arm": "ENVELOPE_CHANGE", "seed": seed, "epoch": epoch})
        if epoch in base.EPOCHS:
            torch.save(model.state_dict(), OUT / f"ENVELOPE_CHANGE_{seed}_{epoch}.pt")
            xv, nv, yv = val
            print("VAL", "ENVELOPE_CHANGE", seed, epoch, float(np.sum((base.predict(model, xv, nv, mu, sd)-yv)**2)), flush=True)


def pairs(support, lag):
    shots, time = support[:, 1], support[:, 2]
    left, right = [], []
    for shot in np.unique(shots):
        rows = np.flatnonzero(shots == shot)
        for row in rows:
            candidates = rows[abs(time[rows] - (time[row] - lag)) < .0005]
            assert len(candidates) <= 1
            if len(candidates):
                left.append(candidates[0])
                right.append(row)
    return np.array(left), np.array(right)


def score(support, predictions, cutoff, threshold):
    out = base.score(support, predictions, cutoff)
    for lag in (.01, .03):
        left, right = pairs(support, lag)
        measured = support[right, 3] - support[left, 3]
        up, down = measured >= threshold, measured <= -threshold
        assert up.any() and down.any()
        results = {}
        for name, pred in predictions.items():
            delta = pred[right] - pred[left]
            call = delta >= threshold
            results[name] = {"rise_recall": float(call[up].mean()),
                             "rise_precision": float(up[call].mean()) if call.any() else None,
                             "false_rise_rate": float(call[~up].mean()),
                             "rise_change_mae_eV": float(abs(delta[up] - measured[up]).mean()),
                             "fall_change_mae_eV": float(abs(delta[down] - measured[down]).mean())}
        out.setdefault("rapid_changes", {})[str(round(lag * 1000))] = {
            "pairs": len(left), "rise_pairs": int(up.sum()), "fall_pairs": int(down.sum()), "models": results}
    return out


def fixed_predictions():
    report_path = old.OUT / "report.json"
    report = old.read(report_path)
    assert old.read(old.OUT / "checks.json") == {"all_pass": True, "report_sha256": base.sha(report_path)}
    path = old.OUT / "test_predictions.npz"
    assert report["prediction_sha256"] == base.sha(path)
    with np.load(path, allow_pickle=False) as arrays:
        return arrays["support"], {name: arrays[name] for name in FIXED}


def main(recover_from=None):
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    support, estimates = fixed_predictions()
    base.OUT = OUT
    packets = base.prepare()
    receipt = old.read(OUT / "input_receipt.json")
    assert receipt == old.read(old.ORIGINAL / "input_receipt.json")
    if recover_from is not None:
        assert receipt == old.read(recover_from / "input_receipt.json")
    blocks, mu, sd, cutoff, center, scale = subwindows(packets, receipt)
    selected = old.read(old.ORIGINAL / "selection.json")
    assert (mu, sd, cutoff) == tuple(selected[key] for key in ("target_mean", "target_sd", "burst_cutoff"))
    assert np.array_equal(center[:29], selected["input_mean"][:29]) and np.array_equal(scale[:29], selected["input_sd"][:29])
    assert np.array_equal(support, blocks["test"][2])
    train, val, test = (old.keep(blocks[key], 20, 39) for key in ("train", "val", "test"))
    valid = old.previous_pairs(blocks["train"][2])
    threshold = float(np.quantile(abs(np.diff(train[2]))[valid.numpy()[1:]], .9))
    hashes = {}
    reused = {}
    for arm in ARMS:
        seeded = []
        for seed in base.SEEDS:
            member = f"{arm}_{seed}_24.pt"
            path = OUT / member
            previous = recover_from / member if recover_from is not None else None
            if previous is not None and previous.is_file():
                digest = base.sha(previous)
                shutil.copyfile(previous, path)
                assert base.sha(path) == digest
                reused[member] = digest
                print("REUSED", member, flush=True)
            elif arm == "ENVELOPE":
                base.fit(arm, seed, train, val, mu, sd)
            else:
                fit_rapid(seed, train, val, valid, threshold, mu, sd)
            hashes[member] = base.sha(path)
            model = base.TCN()
            model.load_state_dict(torch.load(path, weights_only=True))
            seeded.append(base.predict(model, test[0], test[1], mu, sd))
            estimates[f"{arm}_{seed}"] = seeded[-1]
        estimates[arm] = np.mean(seeded, axis=0)
    prediction = OUT / "test_predictions.npz"
    np.savez_compressed(prediction, support=support, **estimates)
    base.save(OUT / "report.json", {"batch": "B180", "prediction_sha256": base.sha(prediction),
              "input_receipt_sha256": base.sha(OUT / "input_receipt.json"),
              "weights_sha256": hashes, "reused_weights_sha256": reused, "threshold_eV": threshold, "cutoff": cutoff,
              "exploratory_reused_test": True, "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
              **score(support, {name: estimates[name] for name in (*FIXED, *ARMS)}, cutoff, threshold)})
    save_status(OUT / "status.json", {"phase": "complete"})
    print("B180 COMPLETE")


def verify():
    path = OUT / "report.json"
    report = old.read(path)
    predictions = OUT / "test_predictions.npz"
    assert base.sha(predictions) == report["prediction_sha256"]
    assert base.sha(OUT / "input_receipt.json") == report["input_receipt_sha256"]
    for member, h in report["weights_sha256"].items():
        assert base.sha(OUT / member) == h
    support, fixed = fixed_predictions()
    with np.load(predictions, allow_pickle=False) as arrays:
        assert np.array_equal(arrays["support"], support)
        assert all(np.array_equal(arrays[name], value) for name, value in fixed.items())
        for arm in ARMS:
            assert np.array_equal(arrays[arm], np.mean([arrays[f"{arm}_{s}"] for s in base.SEEDS], axis=0))
        expected = score(support, {name: arrays[name] for name in (*FIXED, *ARMS)}, report["cutoff"], report["threshold_eV"])
        assert expected == {name: report[name] for name in expected}
    base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B180 VERIFIED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--recover-from", type=Path)
    args = parser.parse_args()
    verify() if args.verify else main(args.recover_from)
