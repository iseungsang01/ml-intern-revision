"""Benchmark the frozen snapshot TCN on the same replay packet as B190."""

import argparse
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter_ns

import numpy as np
import torch

from b190_native_bes_latency import base, summarize


def prepare(packet):
    import b180_native_bes_uprise as reference

    prior = reference.old.read(reference.old.ORIGINAL / "selection.json")
    report = reference.OUT / "report.json"
    assert reference.old.read(reference.OUT / "checks.json") == {"all_pass": True, "report_sha256": base.sha(report)}
    manifest = json.loads((packet / "manifest.json").read_bytes())
    assert base.sha(report) == manifest["reference_report_sha256"]
    assert manifest["center"][:11] == prior["input_mean"][:11]
    assert manifest["scale"][:11] == prior["input_sd"][:11]
    assert (manifest["mu"], manifest["sd"]) == (prior["target_mean"], prior["target_sd"])
    source = reference.OUT / "test_predictions.npz"
    assert base.sha(source) == reference.old.read(report)["prediction_sha256"]
    with np.load(source, allow_pickle=False) as saved:
        expected = {str(shot): saved["SNAP"][saved["support"][:, 1] == shot].tolist()
                    for shot in base.SPLITS["test"]}
    weights = {}
    for seed in base.SEEDS:
        filename = f"SNAP_{seed}_24.pt"
        source = reference.old.ORIGINAL / filename
        weights[filename] = base.sha(source)
        assert weights[filename] == prior["weights_sha256"][f"SNAP_{seed}"]
        shutil.copyfile(source, packet / filename)
    base.save(packet / "snapshot_manifest.json", {"packet_sha256": base.sha(packet / "manifest.json"),
              "weights_sha256": weights, "expected": expected, "runner_sha256": base.sha(Path(__file__))})


@torch.inference_mode()
def measure(packet):
    manifest_path = packet / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    snapshot_path = packet / "snapshot_manifest.json"
    snapshot = json.loads(snapshot_path.read_bytes())
    assert base.sha(Path(__file__)) == snapshot["runner_sha256"]
    assert base.sha(Path(base.__file__)) == manifest["source_model_sha256"]
    assert base.sha(manifest_path) == snapshot["packet_sha256"]
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = []
    for filename, digest in snapshot["weights_sha256"].items():
        assert base.sha(packet / filename) == digest
        model = base.TCN()
        model.load_state_dict(torch.load(packet / filename, weights_only=True, map_location="cpu"))
        models.append(model.to(device).eval())
    center, scale = (np.asarray(manifest[key][:11]) for key in ("center", "scale"))
    shots = []
    for shot in base.SPLITS["test"]:
        name = f"shot_{shot}.npz"
        assert base.sha(packet / name) == manifest["files"][name]
        with np.load(packet / name, allow_pickle=False) as values:
            shots.append((values["times"], values["snapshots"], dict(zip(values["scored"], snapshot["expected"][str(shot)]))))

    def predict(window, length):
        x = torch.from_numpy(window[None, ...]).to(device)
        n = torch.tensor([length], dtype=torch.long, device=device)
        return (torch.stack([model(x, n) for model in models]).mean() * manifest["sd"] + manifest["mu"]).item()

    window = np.zeros((base.CONTEXT, 39), dtype=np.float32)
    for _ in range(128):
        predict(window, 1)
    torch.cuda.synchronize()
    timings = []
    max_error = 0.
    for repeat in range(3):
        for times, snapshots, scored in shots:
            history = np.zeros((base.CONTEXT, 39), dtype=np.float32)
            previous = times[0]
            for frame, (query, values) in enumerate(zip(times, snapshots)):
                start_ns = perf_counter_ns()
                row = np.r_[values, np.log1p(float(query - previous)), 1.]
                history[frame % base.CONTEXT, :11] = np.nan_to_num((row - center) / scale, nan=0)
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
                    max_error = max(max_error, abs(estimated - scored[frame]))
                    timings.append((feature_ns - start_ns, end_ns - feature_ns, end_ns - start_ns))
        print("PASS", repeat + 1, flush=True)
    assert max_error <= .25, max_error
    samples = np.asarray(timings, dtype=np.int64)
    result = packet / "snapshot_timings.npz"
    np.savez_compressed(result, timings_ns=samples)
    base.save(packet / "snapshot_latency.json", {
        "batch": "B191", "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "platform": platform.system(), "passes": 3, "warmup_calls": 128,
        "checkpoint_count": len(models), "rows_per_pass": len(samples) // 3, "measurements": len(samples),
        "max_prediction_difference_eV": float(max_error), "packet_sha256": base.sha(manifest_path),
        "timing_samples_sha256": base.sha(result), "b180_report_sha256": manifest["reference_report_sha256"],
        "weights_sha256": snapshot["weights_sha256"],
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
