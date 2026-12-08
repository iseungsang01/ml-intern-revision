"""Paired attribution of native BES summaries and a within-discharge change loss."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b170_native_bes"))
import run170 as base

ORIGINAL = base.OUT
OUT = base.DATA / "current/b171_bes_attribution"
STATIC = {"WINDOW_MEAN": (11, 20), "MAX_ONLY": (11, 20), "TIME_ONLY": (20, 29)}
NEW = (*STATIC, "PEAK_CHANGE")
FIXED = ("SNAP", "PEAK", "PEAK_DIR", "TRAIN_mean")


def read(path):
    return json.loads(path.read_bytes())


def reference():
    report = read(ORIGINAL / "report.json")
    assert read(ORIGINAL / "checks.json") == {
        "all_pass": True, "report_sha256": base.sha(ORIGINAL / "report.json")}
    for file, key in (("test_predictions.npz", "prediction_sha256"), ("selection.json", "selection_sha256"),
                      ("input_receipt.json", "input_receipt_sha256")):
        assert base.sha(ORIGINAL / file) == report[key]
    selection = read(ORIGINAL / "selection.json")
    assert selection["epoch"] == report["selected_epoch"] == 24
    for member, digest in selection["weights_sha256"].items():
        assert base.sha(ORIGINAL / f"{member}_24.pt") == digest
    with np.load(ORIGINAL / "test_predictions.npz", allow_pickle=False) as saved:
        return selection, saved["support"], {key: saved[key] for key in FIXED}


def window_mean(packets, receipt):
    transformed = []
    for block, shot, rows, time, x, y, score, age in packets:
        path = base.RAW / ".cache" / f"s{shot}_BES.npz"
        record = receipt["shot_sources"][str(shot)]
        assert base.sha(path) == record["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["x"]
            meta = json.loads(archive["meta"].item())
        rate, origin, margin = record["rate_hz"], meta["t0"], record["clock_margin_s"]
        start = np.floor((time - .010 + margin - origin) * rate).astype(int) + 1
        stop = np.floor((time - margin - origin) * rate).astype(int) + 1
        assert np.all(start >= 0) and np.all(stop <= len(raw))
        assert np.all(origin + start / rate - margin > time - .010 - 1e-12)
        assert np.all(origin + (stop - 1) / rate + margin <= time + 1e-12)
        x = x.copy()
        x[:, 11:20] = np.array([raw[a:b].mean(axis=0) for a, b in zip(start, stop)])
        transformed.append((block, shot, rows, time, x, y, score, age))
    return base.tensors(transformed)


def keep(data, first, last):
    x, lengths, target = base.masked(data, last)
    x[..., 11:first] = 0
    return x, lengths, target


def previous_pairs(meta):
    step = np.diff(meta[:, 2])
    same = meta[1:, 1] == meta[:-1, 1]
    return torch.from_numpy(np.r_[False, same & (abs(step-.010) < .0005)])


def fit_change(seed, train, valid, val, mu, sd):
    torch.manual_seed(seed)
    model = base.TCN()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24, eta_min=.00001)
    x, n, y = train
    normalized = torch.from_numpy(((y-mu)/sd).astype("float32"))
    rng = torch.Generator().manual_seed(seed)
    trajectory = {}
    for epoch in range(1, 25):
        model.train()
        for indices in torch.randperm(len(y), generator=rng).split(128):
            opt.zero_grad(set_to_none=True)
            paired = valid[indices]
            preceding = indices[paired] - 1
            both = torch.cat((indices, preceding))
            estimates = model(x[both], n[both])
            current = estimates[:len(indices)]
            loss = F.mse_loss(current, normalized[indices])
            if len(preceding):
                delta = current[paired] - estimates[len(indices):]
                target = normalized[indices[paired]] - normalized[preceding]
                loss = loss + .25 * F.mse_loss(delta, target)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        base.save(OUT / "status.json", {"phase": "train", "arm": "PEAK_CHANGE", "seed": seed, "epoch": epoch})
        if epoch in base.EPOCHS:
            xv, nv, yv = val
            trajectory[epoch] = float(np.sum((base.predict(model, xv, nv, mu, sd)-yv)**2))
            torch.save(model.state_dict(), OUT / f"PEAK_CHANGE_{seed}_{epoch}.pt")
            print("VAL", "PEAK_CHANGE", seed, epoch, trajectory[epoch], flush=True)
    return trajectory


def assess(support, predictions, cutoff):
    result = base.score(support, {key: predictions[key] for key in (*FIXED, *NEW)}, cutoff)
    for cell in result["levels"].values():
        models = cell["models"]
        if models:
            reference_mse = models["PEAK"]["mse_eV2"]
            for data in models.values():
                data["mse_change_percent_vs_peak"] = 100*(data["mse_eV2"]/reference_mse - 1)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    selection, support, predictions = reference()
    base.OUT = OUT
    base.save(OUT / "status.json", {"phase": "read_inputs"})
    packets = base.prepare()
    receipt = read(OUT / "input_receipt.json")
    assert receipt == read(ORIGINAL / "input_receipt.json")
    blocks, mu, sd, cutoff, center, scale = base.tensors(packets)
    assert mu == selection["target_mean"] and sd == selection["target_sd"] and cutoff == selection["burst_cutoff"]
    assert np.array_equal(center, selection["input_mean"]) and np.array_equal(scale, selection["input_sd"])
    assert np.array_equal(support, blocks["test"][2])
    mean_blocks, mean_mu, mean_sd, mean_cut, mean_center, mean_scale = window_mean(packets, receipt)
    assert (mu, sd, cutoff) == (mean_mu, mean_sd, mean_cut)
    assert all(np.array_equal(blocks[part][2], mean_blocks[part][2]) for part in blocks)
    assert np.array_equal(center[:11], mean_center[:11]) and np.array_equal(scale[:11], mean_scale[:11])
    valid = previous_pairs(blocks["train"][2])
    assert valid.any()
    val_sse = {}
    for arm in NEW:
        bounds = STATIC.get(arm, (11, 29))
        data = mean_blocks if arm == "WINDOW_MEAN" else blocks
        train, val = (keep(data[part], *bounds) for part in ("train", "val"))
        for seed in base.SEEDS:
            member = f"{arm}_{seed}"
            val_sse[member] = (fit_change(seed, train, valid, val, mu, sd) if arm == "PEAK_CHANGE"
                               else base.fit(arm, seed, train, val, mu, sd))
    seal = {member: base.sha(OUT / f"{member}_24.pt") for member in val_sse}
    base.save(OUT / "seal.json", {"val_sse_eV2": val_sse, "weights_sha256": seal, "epoch": 24,
                                  "change_training_pairs": int(valid.sum()), "burst_cutoff": cutoff,
                                  "window_mean_center": mean_center[11:20].tolist(),
                                  "window_mean_sd": mean_scale[11:20].tolist()})
    for arm in NEW:
        data = mean_blocks if arm == "WINDOW_MEAN" else blocks
        x, n, _ = keep(data["test"], *STATIC.get(arm, (11, 29)))
        for seed in base.SEEDS:
            member = f"{arm}_{seed}"
            path = OUT / f"{member}_24.pt"
            assert base.sha(path) == seal[member]
            model = base.TCN()
            model.load_state_dict(torch.load(path, weights_only=True))
            predictions[member] = base.predict(model, x, n, mu, sd)
        predictions[arm] = np.mean([predictions[f"{arm}_{seed}"] for seed in base.SEEDS], axis=0)
    assert all(np.isfinite(v).all() for v in predictions.values())
    np.savez_compressed(OUT / "test_predictions.npz", support=support, **predictions)
    report = {"batch": "B171", "exploratory_reused_test": True,
              "intervals": "NOT READ: three groups", "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
              "prediction_sha256": base.sha(OUT / "test_predictions.npz"), "seal_sha256": base.sha(OUT / "seal.json"),
              "base_report_sha256": base.sha(ORIGINAL / "report.json"), "runner_sha256": base.sha(Path(__file__)),
              "rows": {k: len(block[2]) for k, block in blocks.items()}, **assess(support, predictions, cutoff)}
    base.save(OUT / "report.json", report)
    base.save(OUT / "status.json", {"phase": "complete"})
    print("COMPLETE", report["rows"], flush=True)


def verify():
    selection, support, fixed = reference()
    report = read(OUT / "report.json")
    assert report["base_report_sha256"] == base.sha(ORIGINAL / "report.json")
    assert report["prediction_sha256"] == base.sha(OUT / "test_predictions.npz")
    assert report["seal_sha256"] == base.sha(OUT / "seal.json")
    with np.load(OUT / "test_predictions.npz", allow_pickle=False) as p:
        assert np.array_equal(p["support"], support)
        assert all(np.array_equal(p[k], v) for k, v in fixed.items())
        for arm in NEW:
            assert np.array_equal(p[arm], np.mean([p[f"{arm}_{seed}"] for seed in base.SEEDS], axis=0))
            assert np.isclose(np.mean((p[arm] - support[:, 3])**2), report["levels"]["all"]["models"][arm]["mse_eV2"])
        expected = assess(support, p, selection["burst_cutoff"])
        assert expected == {key: report[key] for key in expected}
    base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(OUT / "report.json")})
    print("VERIFIED")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    if cli.parse_args().verify:
        verify()
    else:
        main()
