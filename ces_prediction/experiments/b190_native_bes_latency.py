"""Prepare and time a frame-wise replay of the frozen B180 ENVELOPE estimator."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "b170_native_bes"))
import run170 as base


def prepare(packet):
    import b180_native_bes_uprise as reference

    report_path = reference.OUT / "report.json"
    report = reference.old.read(report_path)
    assert reference.old.read(reference.OUT / "checks.json") == {
        "all_pass": True, "report_sha256": base.sha(report_path)}
    source = reference.OUT / "test_predictions.npz"
    assert base.sha(source) == report["prediction_sha256"]
    receipt_path = reference.OUT / "input_receipt.json"
    assert base.sha(receipt_path) == report["input_receipt_sha256"]
    receipt = reference.old.read(receipt_path)
    packet.mkdir(parents=True, exist_ok=False)
    base.OUT = packet
    packets = base.prepare()
    assert reference.old.read(packet / "input_receipt.json") == receipt
    blocks, mu, sd, _, center, scale = reference.subwindows(packets, receipt)
    with np.load(source, allow_pickle=False) as original:
        support, expected = original["support"], original["ENVELOPE"]
    assert np.array_equal(support, blocks["test"][2])
    expected_features, _, _ = reference.old.keep(blocks["test"], 20, 39)
    files = {}
    for split, shot, rows, times, features, *rest in packets:
        if split != "test":
            continue
        meta = receipt["shot_sources"][str(shot)]
        with np.load(base.RAW / ".cache" / f"s{shot}_BES.npz", allow_pickle=False) as archive:
            origin = json.loads(archive["meta"].item())["t0"]
            rate, margin = meta["rate_hz"], meta["clock_margin_s"]
            start = int(np.floor((times[0] - .010 + margin - origin) * rate)) + 1
            stop = int(np.floor((times[-1] - margin - origin) * rate)) + 1
            waveform = archive["x"][start:stop]
        mask = support[:, 1] == shot
        indices = np.searchsorted(rows, support[mask, 0])
        assert np.array_equal(rows[indices], support[mask, 0])
        path = packet / f"shot_{shot}.npz"
        np.savez_compressed(path, waveform=waveform, origin=origin, start=start, rate=rate,
                            margin=margin, times=times, snapshots=features[:, :9], scored=indices,
                            expected=expected[mask], features=expected_features[mask].numpy())
        files[path.name] = base.sha(path)
    weights = [f"ENVELOPE_{seed}_24.pt" for seed in base.SEEDS]
    for member in weights:
        target = packet / member
        shutil.copyfile(reference.OUT / member, target)
        files[member] = base.sha(target)
        assert files[member] == report["weights_sha256"][member]
    base.save(packet / "manifest.json", {"files": files, "weights": weights, "center": center.tolist(),
             "scale": scale.tolist(), "mu": mu, "sd": sd, "reference_report_sha256": base.sha(report_path),
             "source_model_sha256": base.sha(Path(base.__file__)), "prepare_script_sha256": base.sha(Path(__file__))})
    print("PACKET READY", flush=True)


def feature_row(waveform, query, snapshot, elapsed, origin, start, rate, margin, center, scale):
    edges = query + (np.arange(11) - 10) * .001
    edges[0] += margin
    edges[-1] -= margin
    indices = np.floor((edges - origin) * rate).astype(int) + 1 - start
    assert 0 <= indices[0] < indices[-1] <= len(waveform)
    window = waveform[indices[0]:indices[-1]]
    boundaries = indices - indices[0]
    peaks = window.argmax(axis=0) + indices[0] + start
    common = window.mean(axis=1, dtype=np.float64)
    means = np.add.reduceat(common, boundaries[:-1]) / np.diff(boundaries)
    row = np.r_[snapshot, np.log1p(elapsed), 1., np.zeros(9),
                1000 * (query - (origin + peaks / rate)), means - means[0]]
    row = np.nan_to_num((row - center) / scale, nan=0).astype(np.float32)
    row[11:20] = 0
    return row


def summarize(samples):
    return {**{f"p{q}_ms": float(np.percentile(samples, q)) for q in (50, 95, 99)},
            "max_ms": float(np.max(samples)), "over_10_ms": int(np.count_nonzero(samples > 10))}


@torch.inference_mode()
def measure(packet):
    manifest_path = packet / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert base.sha(Path(base.__file__)) == manifest["source_model_sha256"]
    assert base.sha(Path(__file__)) == manifest["prepare_script_sha256"]
    for name, digest in manifest["files"].items():
        assert base.sha(packet / name) == digest, name
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = []
    for filename in manifest["weights"]:
        model = base.TCN()
        model.load_state_dict(torch.load(packet / filename, weights_only=True, map_location="cpu"))
        models.append(model.to(device).eval())
    center, scale = (np.asarray(manifest[key]) for key in ("center", "scale"))
    shots = []
    for shot in base.SPLITS["test"]:
        with np.load(packet / f"shot_{shot}.npz", allow_pickle=False) as values:
            shots.append(dict(values))

    def predict(window, length):
        x = torch.from_numpy(window[None, ...]).to(device)
        n = torch.tensor([length], dtype=torch.long, device=device)
        return (torch.stack([model(x, n) for model in models]).mean() * manifest["sd"] + manifest["mu"]).item()

    for _ in range(128):
        warmup = shots[0]["features"][0]
        predict(warmup, min(int(shots[0]["scored"][0]) + 1, base.CONTEXT))
    torch.cuda.synchronize()

    timings = []
    max_error = 0.
    for repeat in range(3):
        for shot in shots:
            waveform = shot["waveform"]
            clock = [shot[key].item() for key in ("origin", "start", "rate", "margin")]
            history = np.zeros((base.CONTEXT, 39), dtype=np.float32)
            window = np.empty_like(history)
            scored = {frame: index for index, frame in enumerate(shot["scored"])}
            previous = shot["times"][0]
            for frame, (query, snapshot) in enumerate(zip(shot["times"], shot["snapshots"])):
                start_ns = perf_counter_ns()
                history[frame % base.CONTEXT] = feature_row(waveform, query, snapshot, float(query - previous),
                                                            *clock, center, scale)
                previous = query
                length = min(frame + 1, base.CONTEXT)
                first = (frame + 1 - length) % base.CONTEXT
                tail = min(base.CONTEXT - first, length)
                window[:tail] = history[first:first + tail]
                window[tail:length] = history[:length - tail]
                window[length:] = 0
                feature_ns = perf_counter_ns()
                estimated = predict(window, length)
                end_ns = perf_counter_ns()
                if frame in scored:
                    index = scored[frame]
                    if repeat == 0:
                        np.testing.assert_allclose(window, shot["features"][index], rtol=2e-5, atol=2e-5)
                    max_error = max(max_error, abs(estimated - shot["expected"][index]))
                    timings.append((feature_ns - start_ns, end_ns - feature_ns, end_ns - start_ns))
        print("PASS", repeat + 1, flush=True)
    assert max_error <= .25, max_error
    samples = np.asarray(timings, dtype=np.int64)
    assert np.array_equal(samples[:, 0] + samples[:, 1], samples[:, 2])
    result = packet / "timings.npz"
    np.savez_compressed(result, timings_ns=samples)
    base.save(packet / "latency.json", {
        "batch": "B190", "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "platform": platform.system(), "passes": 3, "warmup_calls": 128,
        "checkpoint_count": len(models), "rows_per_pass": len(samples) // 3, "measurements": len(samples),
        "max_prediction_difference_eV": float(max_error), "packet_sha256": base.sha(manifest_path),
        "timing_samples_sha256": base.sha(result), "b180_report_sha256": manifest["reference_report_sha256"],
        "weights_sha256": {name: manifest["files"][name] for name in manifest["weights"]},
        "stages": {name: summarize(samples[:, i] / 1e6)
                   for i, name in enumerate(("host_features", "gpu_prediction", "combined"))},
        "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "measure"))
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "measure": measure}[args.mode](args.packet)
