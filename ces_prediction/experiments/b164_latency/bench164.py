"""Measure single-frame computation on retained sensor rows."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"
WORK = DATA / "maintenance/b164_latency"
BASE = DATA / "maintenance/local_162_163/base"
FROZEN = DATA / "maintenance/local_162_163/src/ces_prediction/experiments/b155_validation"
sys.path[:0] = [str(FROZEN), str(HERE.parent / "b160_support")]
import data155 as D
import models155 as M
import run155 as R
from common160 import summaries


def read(path):
    return json.loads(path.read_bytes())


def checked_report(path):
    report = path / "report.json"
    checks = read(path / "checks.json")
    assert checks["all_pass"] and checks["report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    return read(report)


def describe(values):
    return dict(zip(("median", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist()))


def main():
    torch.set_num_threads(1)
    R.precision(False)
    cfg = read(FROZEN / "config.json")
    for key in list(os.environ):
        if key.startswith("CES_"):
            del os.environ[key]
    os.environ.update(cfg["pins"])
    a = D.Archive(DATA / "maintenance/b159_local_runtime/inputs", cfg)
    assert R.plan(a, cfg) == read(BASE / "split.json")
    stats = a.stats(a.dev_groups)
    pack_root = DATA / "current/b160_support"
    source = checked_report(pack_root)
    intervals = DATA / "current/b163_tcn_first"
    checked_report(intervals)
    pack_file = pack_root / "features.npz"
    assert D.sha(pack_file) == source["pack_sha256"]
    pack = dict(np.load(pack_file, allow_pickle=False))
    bounds_path = intervals / "intervals.npz"
    assert D.sha(bounds_path) == read(intervals / "report.json")["intervals_sha256"]
    with np.load(bounds_path, allow_pickle=False) as stored:
        published_radius = stored["TCN_BES__neighbour_scale_high"] - pack["point"]
    outer = np.flatnonzero(np.isin(a.group, a.test_groups))
    assert np.array_equal(a.t[outer], pack["time"])
    assert np.array_equal(a.y[outer], pack["truth"], equal_nan=True)
    assert np.array_equal(a.group[outer], pack["group"])
    assert np.array_equal(a.y[a.dev_q], pack["dev_truth"])
    valid = np.isfinite(a.fast[:, :9])
    mu = np.array(stats["sensor_mu"][:9])
    sd = np.array(stats["sensor_sd"][:9])
    normalized = np.where(valid, (a.fast[:, :9] - mu) / sd, 0.)
    feats = summaries(normalized, valid, a.start, a.t)
    mean = feats[a.dev_q].mean(0)
    std = feats[a.dev_q].std(0)
    std[std <= 1e-8] = 1
    reference = (feats[a.dev_q] - mean) / std
    outcomes = pack["dev_truth"][pack["neighbour_dev_position"]]
    raw_scale = np.maximum(np.sqrt(np.mean((outcomes - pack["point"][:, None])**2, axis=1)), .01 * source["target_sd"])
    partitions = source["partitions"]
    fit = np.isfinite(pack["truth"]) & np.isin(pack["group"], partitions["scale_fit"])
    cal = np.isfinite(pack["truth"]) & np.isin(pack["group"], partitions["calibration"])
    low, high = np.quantile(raw_scale[fit], [.25, .75])
    scores = np.sort(np.abs(pack["truth"][cal] - pack["point"][cal]) / np.clip(raw_scale[cal], low, high))
    factor = scores[min(len(scores), int(np.ceil((len(scores)+1)*.95))) - 1]
    assert np.allclose(published_radius, factor*np.clip(raw_scale, low, high), atol=1e-8, rtol=1e-10)
    eval_rows = np.flatnonzero(np.isin(pack["group"], partitions["evaluation"]))
    replay = eval_rows[np.linspace(0, len(eval_rows)-1, 144, dtype=int)]
    result = {"rows": 128, "warmup": 16, "reference_rows": len(reference),
              "reference_mib": reference.nbytes / 2**20, "host": platform.platform(), "torch": torch.__version__, "devices": {}}
    for device in ("cpu", "cuda"):
        bank = torch.as_tensor(reference, device=device)
        files = torch.as_tensor(a.file[a.dev_q], device=device)
        norms = (bank * bank).sum(1)
        models = []
        for seed in cfg["seeds"]:
            folder = WORK / "weights" / f"TCN_BES_s{seed}"
            path = folder / "model.pt"
            assert D.sha(path) == read(folder / "complete.json")["weights_sha256"]
            model = M.create("TCN_BES", seed, cfg, M.dimensions(cfg["dropout"]))
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models.append(model.to(device).eval())
        cache = D.Cache(a, stats, a.dev_groups, device)
        times = []
        maximum_feature_difference = 0.0
        for j, packet_row in enumerate(replay):
            row = outer[packet_row]
            with torch.inference_mode():
                start = perf_counter_ns()
                left = max(int(a.start[row]), row-126)
                t = a.t[left:row+1]
                frame = (summaries(normalized[left:row+1], valid[left:row+1], np.zeros(len(t), dtype=int), t)[-1] - mean)/std
                after_features = perf_counter_ns()
                q = torch.as_tensor(frame, device=device)
                distance = ((q*q).sum() + norms - 2 * (bank @ q)).clamp_min_(0)
                indices = []
                for _ in range(5):
                    position = distance.argmin()
                    indices.append(position)
                    distance.masked_fill_(files == files.gather(0, position.view(1)), float("inf"))
                chosen = torch.stack(indices).cpu().numpy()
                after_search = perf_counter_ns()
                x, length = cache.windows([row])
                x = M.mask_modality(x, "TCN_BES")
                pred = float(torch.stack([model(x, length) for model in models]).mean().cpu())
                point = pred * stats["target_sd"] + stats["target_mu"]
                after_point = perf_counter_ns()
                scale = max(.01 * source["target_sd"], np.sqrt(np.mean((pack["dev_truth"][chosen] - point)**2)))
                radius = factor * np.clip(scale, low, high)
                lower, upper = point - radius, point + radius
                end = perf_counter_ns()
            expected = pack["neighbour_dev_position"][packet_row]
            maximum_feature_difference = max(maximum_feature_difference, float(np.max(np.abs(frame - (feats[row] - mean)/std))))
            assert np.array_equal(chosen, expected), (device, j, chosen, expected)
            actual_dist = np.linalg.norm(frame - reference[chosen[0]]) / np.sqrt(56)
            assert np.isclose(actual_dist, pack["distance"][packet_row], atol=1e-7, rtol=1e-7)
            assert abs(point - pack["point"][packet_row]) < .1
            assert max(abs(lower - (pack["point"][packet_row]-published_radius[packet_row])),
                       abs(upper - (pack["point"][packet_row]+published_radius[packet_row]))) < .25
            if j >= 16:
                times.append(np.array([after_features-start, after_search-after_features, after_point-after_search, end-after_point, end-start])/1e6)
        result["devices"][device] = {name: describe(values) for name, values in zip(
            ("features_ms", "search_ms", "point_ms", "bounds_ms", "total_ms"), np.asarray(times).T)}
        result["devices"][device]["maximum_feature_difference"] = maximum_feature_difference
        del bank, files, norms, models, cache
    (WORK / "report.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
