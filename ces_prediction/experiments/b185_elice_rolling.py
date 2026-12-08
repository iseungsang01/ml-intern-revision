"""Time-budgeted five-hour chronological native-diagnostic comparisons."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b183_native_sensor_factorial as prior

base, old, matrix = prior.base, prior.old, prior.matrix
SYSTEMS = ("TCN", *matrix.ARCHES)
ARMS = prior.ARMS
BUDGET = 5 * 3600
STEPS = {0.5: 1, 1: 2, 2: 4, 5: 10}
FAMILIES = {"BES": (29, 49, 1, 0), "ECEI": (49, 129, 4, 1), "MC": (129, 169, 2, 2)}
WIDTH = 172


class BudgetElapsed(Exception):
    pass


def bins(shot, time_s, kind):
    path = base.RAW / ".cache" / f"s{shot}_{kind}.npz"
    csv = base.RAW / f"s{shot}_{kind}.csv"
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["meta"].item())
        raw = archive["x"]
    expected = base.CHANNELS if kind == "BES" else list(prior.DIAGNOSTICS[kind][1])
    valid_rates = (500000, 1000000) if kind == "BES" else (prior.DIAGNOSTICS[kind][0],)
    assert metadata["fs_hz"] in valid_rates
    assert metadata["shot"] == shot and metadata["diag"] == kind and metadata["channels"] == expected
    assert csv.stat().st_size == int(metadata["csv_signature"].split(":")[0])
    assert raw.shape == (metadata["n"], len(expected)) and np.isfinite(raw).all()
    rate, origin = metadata["fs_hz"], metadata["t0"]
    assert abs(origin + (len(raw) - 1) / rate - metadata["t1"]) < 2e-6
    margin = metadata["max_clock_dev_s"] + metadata["print_quantum_s"] / 2 + 2e-7
    assert 0 < margin < 20e-6
    edges = time_s[:, None] + (np.arange(21) - 20) * .0005
    edges[:, 0] += margin
    edges[:, -1] -= margin
    index = np.floor((edges - origin) * rate).astype(int) + 1
    available = (index[:, 0] >= 0) & (index[:, -1] <= len(raw))
    index = index[available]
    assert np.all(origin + index[:, 0] / rate - margin > time_s[available] - .01 - 1e-12)
    assert np.all(origin + (index[:, -1] - 1) / rate + margin <= time_s[available] + 1e-12)
    count = np.diff(index, axis=1)
    assert np.all(count > 0)
    series = [raw.mean(axis=1, dtype=np.float64)] if kind == "BES" else raw.T
    features = np.full((len(time_s), 20 * len(series)), np.nan)
    for ch, signal in enumerate(series):
        values = signal.astype(np.float64, copy=False)
        moments = np.r_[0., np.cumsum(values if kind != "MC" else values**2)]
        features[available, ch*20:(ch+1)*20] = np.diff(moments[index], axis=1) / count
    return features, available, base.sha(path)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=False)
    base.OUT = directory
    packets = base.prepare()
    assert old.read(directory / "input_receipt.json") == old.read(old.ORIGINAL / "input_receipt.json")
    cache, provenance = {}, {}
    for _, shot, ids, time_s, x, truth, _, _ in packets:
        features, avail, hashes = zip(*(bins(shot, time_s, kind) for kind in FAMILIES), strict=True)
        joined = np.column_stack((x[:, :29], *features, *avail))
        assert joined.shape[1] == WIDTH
        cache[str(shot)] = np.column_stack((ids, time_s, truth, joined))
        provenance[str(shot)] = dict(zip(FAMILIES, hashes, strict=True))
        print("B185 NATIVE", shot, int(np.count_nonzero(np.all(avail, axis=0) & np.isfinite(truth))), flush=True)
    path = directory / "cache.npz"
    np.savez_compressed(path, **cache)
    base.save(directory / "cache_receipt.json", {"cache_sha256": base.sha(path), "source_cache_sha256": provenance,
              "bes_receipt_sha256": base.sha(directory / "input_receipt.json")})


def model_for(system):
    model = prior.model_for(system)
    if system == "GRU":
        model.recurrent = nn.GRU(WIDTH, 50, batch_first=True)
    elif system == "LSTM":
        model.network = nn.LSTM(WIDTH, 42, batch_first=True)
    elif system == "MLP":
        model.network[0] = nn.Linear(WIDTH, 76)
    else:
        model.stem = nn.Linear(WIDTH, 36 if system == "Attention" else 32)
    return model


def features(raw, arm, resolution):
    x = raw.copy()
    x[:, 11:20] = np.nan
    size = STEPS[resolution]
    for kind, (lo, hi, channels, _) in FAMILIES.items():
        original = x[:, lo:hi].copy()
        x[:, lo:hi] = np.nan
        if kind not in arm:
            continue
        chunk = original.reshape(len(x), channels, 20 // size, size).mean(axis=-1)
        if kind == "MC":
            chunk = np.sqrt(np.maximum(chunk, 0))
        if kind == "BES":
            chunk = chunk - chunk[:, :, :1]
        x[:, lo:lo + channels * (20 // size)] = chunk.reshape(len(x), -1)
    return x


def fold(cache, past, test, arm, resolution, device):
    rows = {shot: features(payload[:, 3:], arm, resolution) for shot, payload in cache.items()
            if shot in (*past, test)}
    raw = np.concatenate([rows[s] for s in past])
    available = np.isfinite(raw)
    n = available.sum(axis=0).clip(min=1)
    mean = np.nansum(raw, axis=0) / n
    scale = np.sqrt(np.nansum((raw - mean)**2, axis=0) / n)
    scale[scale < 1e-8] = 1
    mean[-3:], scale[-3:] = 0, 1

    def examples(shots):
        windows, lengths, support = [], [], []
        for s in shots:
            raw, x = cache[s], rows[s]
            query = np.flatnonzero(np.isfinite(raw[:, 2]) & (x[:, -3:] > 0).all(axis=1))
            assert len(query) >= 30
            length = np.minimum(query + 1, 31)
            offsets = np.arange(31)[None, :]
            position = query[:, None] - length[:, None] + 1 + offsets
            real = offsets < length[:, None]
            x = np.nan_to_num((x - mean) / scale, nan=0).astype(np.float32)
            window = x[np.where(real, position, 0)]
            window[~real] = 0
            windows.append(window)
            lengths.append(length)
            support.append(np.column_stack((raw[query, 0], np.full(len(query), s), raw[query, 1:3])))
        inputs = torch.from_numpy(np.concatenate(windows)).to(device)
        return inputs, torch.tensor(np.concatenate(lengths), device=device), np.concatenate(support)

    return examples(past), examples([test])


def fit(system, seed, loss_mode, training, stop):
    x, length, support = training
    mu, scale = float(support[:, 3].mean()), float(support[:, 3].std())
    device = x.device
    targets = torch.tensor((support[:, 3] - mu) / scale, device=device, dtype=torch.float32)
    table = {}
    for lag in (.01, .03):
        first, last = prior.rapid.pairs(support, lag)
        reverse = np.full(len(targets), -1)
        reverse[last] = first
        table[lag] = reverse
    valid = table[.01] >= 0
    threshold = float(np.quantile(abs(support[valid, 3] - support[table[.01][valid], 3]), .9))
    torch.manual_seed(seed)
    model = model_for(system).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=96, eta_min=.00001)
    rng = torch.Generator().manual_seed(seed)
    lags = {"POINT": (), "RAPID10": (.01,), "JOINT": (.01, .03)}[loss_mode]
    for _ in range(96):
        if time.monotonic() >= stop:
            raise BudgetElapsed
        model.train()
        for cpu in torch.randperm(len(targets), generator=rng).split(128):
            ids = cpu.to(device)
            starts, masks, slices, offset = [], [], [], len(ids)
            for lag in lags:
                before = table[lag][cpu.numpy()]
                mask = before >= 0
                indices = torch.tensor(before[mask], device=device)
                slices.append(slice(offset, offset + len(indices)))
                offset += len(indices)
                starts.append(indices)
                masks.append(torch.tensor(mask, device=device))
            combined = torch.cat((ids, *starts))
            optimizer.zero_grad(set_to_none=True)
            value = model(x[combined], length[combined])
            loss = F.mse_loss(value[:len(ids)], targets[ids])
            for lag, previous, mask, sl in zip(lags, starts, masks, slices, strict=True):
                if len(previous):
                    observed = targets[ids[mask]] - targets[previous]
                    model_delta = value[:len(ids)][mask] - value[sl]
                    weight = 1 + 2 * (abs(observed) >= threshold / scale)
                    loss = loss + (1. if lag == .01 else .5) * (weight * abs(model_delta - observed)).sum() / weight.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    return model, mu, scale, threshold


def configs():
    core = product(SYSTEMS, ARMS, (1,), ("JOINT",))
    resolution = product(("GRU", "LSTM", "Attention"), ("BES", "BES_MC"), (.5, 2, 5), ("JOINT",))
    loss = product(SYSTEMS, ("BES", "BES_MC"), (1,), ("POINT", "RAPID10"))
    more = product(SYSTEMS, ARMS, (.5, 2, 5), ("JOINT",))
    seen = set()
    for block, combinations in enumerate((core, resolution, loss, more), start=1):
        for value in combinations:
            if value not in seen:
                yield block, *value
                seen.add(value)


def metrics(support, predictions, threshold):
    results = {}
    y = support[:, 3]
    for name, estimate in predictions.items():
        record = {"level_rmse_eV": float(np.sqrt(np.mean((estimate - y)**2)))}
        for lag in (.01, .03):
            left, right = prior.rapid.pairs(support, lag)
            assert len(left)
            truth, delta = y[right] - y[left], estimate[right] - estimate[left]
            up, called = truth >= threshold, delta >= threshold
            hit = int((up & called).sum())
            record[str(round(lag*1000))] = {"pairs": len(left), "observed_rises": int(up.sum()),
                "called_rises": int(called.sum()), "matched_rises": hit,
                "rise_recall": float(hit / up.sum()) if up.any() else None,
                "rise_precision": float(hit / called.sum()) if called.any() else None,
                "false_rise_rate": float((called & ~up).sum() / (~up).sum()) if (~up).any() else None,
                "rise_magnitude_mae_eV": float(abs(delta[up] - truth[up]).mean()) if up.any() else None,
                "change_mae_eV": float(abs(delta - truth).mean())}
        results[name] = record
    return results


def train(directory):
    receipt, arrays = matrix.array_cache(directory)
    now = time.monotonic()
    stop = now + BUDGET
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    device = torch.device("cuda")
    cache = {int(shot): payload for shot, payload in arrays.items()}
    shots = sorted(cache)
    assert len(shots) == 12
    output = directory / "cells"
    output.mkdir(exist_ok=True)
    completed = 0
    final = None
    try:
        for phase, system, arm, resolution, loss in configs():
            for i, test in enumerate(shots[6:], start=6):
                x, y = fold(cache, shots[:i], test, arm, resolution, device)
                for seed in base.SEEDS:
                    label = f"{system}_{arm}_{resolution}ms_{loss}_{test}_{seed}"
                    final = (phase, label)
                    if time.monotonic() >= stop:
                        raise BudgetElapsed
                    manifest = output / (label + ".json")
                    if manifest.is_file():
                        assert old.read(manifest)["cache_sha256"] == receipt["cache_sha256"]
                        continue
                    model, mu, sd, threshold = fit(system, seed, loss, x, stop)
                    estimates = np.maximum(matrix.predict(model, y[0], y[1], mu, sd), 0)
                    assert np.isfinite(estimates).all()
                    path = output / (label + ".npz")
                    np.savez_compressed(path, support=y[2], estimate=estimates, mean=np.full(len(estimates), mu))
                    weight_path = output / (label + ".pt")
                    torch.save(model.state_dict(), weight_path)
                    base.save(manifest, {"configuration": label, "phase": phase, "model": system, "sensor": arm,
                              "resolution_ms": resolution, "loss": loss, "shot": test, "seed": seed,
                              "cache_sha256": receipt["cache_sha256"], "prediction_sha256": base.sha(path),
                              "threshold_eV": threshold, "weights_sha256": base.sha(weight_path),
                              "metrics": metrics(y[2], {"model": estimates, "persistence": np.full(len(estimates), mu)}, threshold)})
                    completed += 1
                    base.save(directory / "progress.json", {"new_completed": completed, "phase": phase, "last": label,
                              "elapsed_seconds": round(time.monotonic() - now), "budget_seconds": BUDGET})
                    print("B185 COMPLETE_CELL", completed, label, flush=True)
    except BudgetElapsed:
        print("B185 BUDGET ELAPSED", completed, final, flush=True)
    base.save(directory / "stop.json", {"new_completed": completed, "elapsed_seconds": round(time.monotonic() - now),
              "last": final, "budget_seconds": BUDGET})


def verify(directory):
    receipt, _ = matrix.array_cache(directory)
    completed = []
    for path in sorted((directory / "cells").glob("*.json")):
        row = old.read(path)
        prediction = path.with_suffix(".npz")
        assert row["cache_sha256"] == receipt["cache_sha256"]
        assert row["prediction_sha256"] == base.sha(prediction)
        assert row["weights_sha256"] == base.sha(path.with_suffix(".pt"))
        with np.load(prediction, allow_pickle=False) as archive:
            assert row["metrics"] == metrics(archive["support"], {"model": archive["estimate"],
                                              "persistence": archive["mean"]}, row["threshold_eV"])
        completed.append(row)
    assert completed
    report = directory / "report.json"
    base.save(report, {"batch": "B185", "rows": completed, "stop": old.read(directory / "stop.json"),
              "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}, "exploratory_same_campaign": True})
    base.save(directory / "checks.json", {"all_pass": True, "report_sha256": base.sha(report)})
    print("B185 VERIFIED", len(completed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "train", "verify"), required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "verify": verify}[args.stage](args.directory)
