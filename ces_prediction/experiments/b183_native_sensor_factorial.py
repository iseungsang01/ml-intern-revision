"""Factorial inclusion of guarded native ECEI and magnetic subwindow summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import b182_native_bes_models as matrix

base, old, rapid = matrix.base, matrix.old, matrix.rapid
ARMS = ("BES", "BES_ECEI", "BES_MC", "BES_ECEI_MC")
WIDTH = 101
DIAGNOSTICS = {"ECEI": (500000, ("ECEI_GT1103", "ECEI_GT1203", "ECEI_GT1303", "ECEI_GT1403")),
               "MC": (2000000, ("MC1T03", "MC1T16"))}


def diagnostic(shot, time, kind):
    rate, channels = DIAGNOSTICS[kind]
    path = base.RAW / ".cache" / f"s{shot}_{kind}.npz"
    csv = base.RAW / f"s{shot}_{kind}.csv"
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        signal = archive["x"]
    assert meta["shot"] == shot and meta["diag"] == kind
    assert meta["fs_hz"] == rate and tuple(meta["channels"]) == channels
    assert csv.stat().st_size == int(meta["csv_signature"].split(":")[0])
    assert signal.shape == (meta["n"], len(channels)) and np.isfinite(signal).all()
    origin = meta["t0"]
    assert abs(origin + (len(signal) - 1) / rate - meta["t1"]) < 2e-6
    margin = meta["max_clock_dev_s"] + meta["print_quantum_s"] / 2 + 2e-7
    assert 0 < margin < 20e-6
    edge = time[:, None] + (np.arange(11) - 10) * .001
    edge[:, 0] += margin
    edge[:, -1] -= margin
    indices = np.floor((edge - origin) * rate).astype(int) + 1
    mask = (indices[:, 0] >= 0) & (indices[:, -1] <= len(signal))
    ix = indices[mask]
    count = np.diff(ix, axis=1)
    assert np.all(count > 0)
    assert np.all(origin + ix[:, 0] / rate - margin > time[mask] - .01 - 1e-12)
    assert np.all(origin + (ix[:, -1] - 1) / rate + margin <= time[mask] + 1e-12)
    features = np.full((len(time), 10 * len(channels)), np.nan)
    for j in range(len(channels)):
        series = signal[:, j].astype(np.float64)
        prefix = np.r_[0., np.cumsum(series)]
        mean = np.diff(prefix[ix], axis=1) / count
        if kind == "MC":
            power = np.r_[0., np.cumsum(series**2)]
            mean = np.sqrt(np.maximum(np.diff(power[ix], axis=1) / count - mean**2, 0))
        features[mask, j * 10:(j + 1) * 10] = mean
    return features, mask, {"cache_sha256": base.sha(path), "rate_hz": rate, "available": int(mask.sum())}


def prepare(directory, bes_cache):
    receipt, base_cache = matrix.array_cache(bes_cache)
    directory.mkdir(parents=True, exist_ok=False)
    base.OUT = directory
    packets = base.prepare()
    assert base.sha(directory / "input_receipt.json") == receipt["input_receipt_sha256"]
    sensor_packets, provenance, availability = [], {}, {}
    for split, shot, ids, time, _, target, strength, age in packets:
        e, em, eh = diagnostic(shot, time, "ECEI")
        m, mm, mh = diagnostic(shot, time, "MC")
        features = np.column_stack((np.zeros((len(ids), 11)), e, m, em, mm))
        sensor_packets.append((split, shot, ids, time, features, target, strength, age))
        provenance[str(shot)] = {"ECEI": eh, "MC": mh}
        availability.update(zip(ids, em & mm, strict=True))
    blocks, _, _, _, _, _ = base.tensors(sensor_packets)
    joined, counts = {}, {}
    for split in ("train", "test"):
        other, lengths, support = blocks[split]
        assert np.array_equal(support, base_cache[split + "_support"])
        assert np.array_equal(lengths.numpy(), base_cache[split + "_length"])
        original = base_cache[split + "_x"].copy()
        original[..., 11:20] = 0
        original[..., 29:39] = base_cache[split + "_envelope"]
        sensor = other.numpy()[..., 11:]
        assert sensor.shape[2] == WIDTH - 39
        keep = np.array([availability[int(row)] for row in support[:, 0]])
        counts[split] = {str(int(s)): int(np.count_nonzero(keep & (support[:, 1] == s)))
                         for s in np.unique(support[:, 1])}
        assert min(counts[split].values()) >= 30
        joined.update({split + "_x": np.concatenate((original, sensor), axis=2)[keep],
                       split + "_length": lengths.numpy()[keep], split + "_support": support[keep]})
        if split == "test":
            for name in ("SNAP", "TRAIN_mean"):
                joined[name] = base_cache["TCN_" + name][keep]
    out = directory / "cache.npz"
    np.savez_compressed(out, **joined)
    base.save(directory / "cache_receipt.json", {**receipt, "cache_sha256": base.sha(out),
              "by_shot_rows": counts, "extra_input_provenance": provenance})
    print("B183 CACHE VERIFIED", counts, flush=True)


def model_for(system):
    if system == "TCN":
        model = base.TCN()
        model.stem = nn.Linear(WIDTH, 32)
    elif system == "GRU":
        model = matrix.GRU()
        model.recurrent = nn.GRU(WIDTH, 50, batch_first=True)
    elif system == "LSTM":
        model = matrix.Recurrent()
        model.network = nn.LSTM(WIDTH, 42, batch_first=True)
    elif system == "MLP":
        model = matrix.Instantaneous()
        model.network[0] = nn.Linear(WIDTH, 76)
    else:
        model = matrix.Mixer() if system == "Mixer" else matrix.Attention()
        model.stem = nn.Linear(WIDTH, 32 if system == "Mixer" else 36)
    return model


def train(directory):
    receipt, data = matrix.array_cache(directory)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    mu, sd, cutoff, threshold = (receipt[key] for key in ("mu", "sd", "cutoff", "threshold_eV"))
    groups = {part: torch.tensor(data[part + "_length"], device=device) for part in ("train", "test")}
    target = torch.tensor((data["train_support"][:, 3] - mu) / sd, device=device, dtype=torch.float32)
    valid = old.previous_pairs(data["train_support"])
    results = {key: data[key] for key in ("SNAP", "TRAIN_mean")}
    folder = directory / "weights"
    folder.mkdir(exist_ok=True)
    pins = {"cache_sha256": receipt["cache_sha256"], "runner_sha256": base.sha(Path(__file__))}
    hashes = {}
    for arm in ARMS:
        features = {}
        for part in groups:
            x = data[part + "_x"].copy()
            if "ECEI" not in arm:
                x[..., 39:79] = 0
            if "MC" not in arm:
                x[..., 79:99] = 0
            features[part] = torch.from_numpy(x).to(device)
        for system in ("TCN", *matrix.ARCHES):
            members = []
            for seed in base.SEEDS:
                name = f"{system}_{arm}_{seed}"
                path, done = folder / f"{name}.pt", folder / f"{name}.json"
                torch.manual_seed(seed)
                model = model_for(system).to(device)
                if done.is_file():
                    assert old.read(done) == {**pins, "weights_sha256": base.sha(path)}
                    model.load_state_dict(torch.load(path, weights_only=True))
                else:
                    matrix.fit(model, features["train"], groups["train"], target, valid, True, threshold / sd, seed)
                    torch.save(model.state_dict(), path)
                    base.save(done, {**pins, "weights_sha256": base.sha(path)})
                hashes[name] = base.sha(path)
                members.append(matrix.predict(model, features["test"], groups["test"], mu, sd))
                assert np.isfinite(members[-1]).all()
                base.save(directory / "progress.json", {"completed": len(hashes), "last": name, "total": 72})
                print("B183 COMPLETE_CELL", len(hashes), name, flush=True)
            results[f"{system}_{arm}"] = np.mean(members, axis=0)
    archive = directory / "test_predictions.npz"
    support = data["test_support"]
    np.savez_compressed(archive, support=support, **results)
    base.save(directory / "report.json", {"batch": "B183", **pins, "rows_by_shot": receipt["by_shot_rows"],
              "prediction_sha256": base.sha(archive), "weights_sha256": hashes,
              "exploratory_reused_test": True, "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
              **rapid.score(support, results, cutoff, threshold)})
    print("B183 COMPLETE")


def verify(directory):
    receipt, data = matrix.array_cache(directory)
    path = directory / "report.json"
    report = old.read(path)
    archive = directory / "test_predictions.npz"
    assert report["cache_sha256"] == receipt["cache_sha256"]
    assert report["prediction_sha256"] == base.sha(archive)
    for member, digest in report["weights_sha256"].items():
        assert base.sha(directory / "weights" / (member + ".pt")) == digest
    with np.load(archive, allow_pickle=False) as preds:
        assert np.array_equal(preds["support"], data["test_support"])
        assert all(np.array_equal(preds[key], data[key]) for key in ("SNAP", "TRAIN_mean"))
        output = {key: preds[key] for key in preds.files if key != "support"}
    expected = rapid.score(data["test_support"], output, receipt["cutoff"], receipt["threshold_eV"])
    assert expected == {key: report[key] for key in expected}
    base.save(directory / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B183 VERIFIED")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stage", choices=("prepare", "train", "verify"), required=True)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--bes-cache", type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.directory, args.bes_cache)
    else:
        {"train": train, "verify": verify}[args.stage](args.directory)
