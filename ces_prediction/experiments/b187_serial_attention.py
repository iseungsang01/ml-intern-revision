"""Matched serial causal TCN-attention readout on B185's six discharges."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b185_elice_rolling as rolling

base, matrix = rolling.base, rolling.matrix
ORIGINAL = rolling.model_for


class SerialAttention(matrix.Attention):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(rolling.WIDTH, 36)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(36, 36, 3, dilation=d, groups=36) for d in (1, 2)
        )

    def forward(self, x, lengths):
        h = self.stem(x)
        for dilation, conv in zip((1, 2), self.convolutions, strict=True):
            z = conv(F.pad(h.transpose(1, 2), (2 * dilation, 0))).transpose(1, 2)
            h = h + F.gelu(z)
        padding = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        states = self.layer(h + self.position, src_key_padding_mask=padding)
        return self.head(matrix.last(states, lengths)).squeeze(-1)


def preflight(parent):
    receipt, arrays = matrix.array_cache(parent)
    cache = {int(key): value for key, value in arrays.items()}
    assert len(cache) == 12
    shots = sorted(cache)
    _, (x, lengths, _) = rolling.fold(cache, shots[:6], shots[6], "BES_MC", 1, "cpu")
    with torch.inference_mode():
        model = SerialAttention().eval()
        prefix = x[:1].clone()
        n = lengths[:1].clamp(max=15)
        original = model(prefix, n)
        prefix[:, n.item():] = 100
        torch.testing.assert_close(model(prefix, n), original)
    assert np.isfinite(x.numpy()).all()
    result = {"cache_sha256": receipt["cache_sha256"], "padding_causal": True}
    print("B187 PREFLIGHT OK", result["cache_sha256"], flush=True)
    return result


def reference(parent, prefix):
    predictions = []
    for seed in base.SEEDS:
        path = parent / "cells" / f"{prefix}_{seed}.npz"
        rec = rolling.old.read(path.with_suffix(".json"))
        assert rec["prediction_sha256"] == base.sha(path)
        with np.load(path, allow_pickle=False) as archive:
            predictions.append((archive["support"], archive["estimate"], archive["mean"]))
    support, mean = predictions[0][0], predictions[0][2]
    assert all(np.array_equal(value[0], support) and np.array_equal(value[2], mean) for value in predictions)
    return support, mean, np.mean([value[1] for value in predictions], axis=0), rec["threshold_eV"]


def train(parent, out):
    common = preflight(parent)
    report = parent / "report.json"
    assert rolling.old.read(parent / "checks.json") == {"all_pass": True, "report_sha256": base.sha(report)}
    receipt, arrays = matrix.array_cache(parent)
    cache = {int(key): value for key, value in arrays.items()}
    shots = sorted(cache)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    rolling.model_for = lambda system: SerialAttention() if system == "Serial" else ORIGINAL(system)
    try:
        for arm in ("BES", "BES_MC"):
            for i, shot in enumerate(shots[6:], start=6):
                trains, test = rolling.fold(cache, shots[:i], shot, arm, 1, "cuda")
                support, mean, attention, threshold = reference(parent, f"Attention_{arm}_1ms_JOINT_{shot}")
                t_support, t_mean, tcn, t_threshold = reference(parent, f"TCN_{arm}_1ms_JOINT_{shot}")
                assert np.array_equal(support, test[2]) and np.array_equal(support, t_support)
                assert np.array_equal(mean, t_mean) and threshold == t_threshold
                seed_preds = []
                for seed in base.SEEDS:
                    model, mu, sd, cutoff = rolling.fit("Serial", seed, "JOINT", trains, time.monotonic() + 86400)
                    assert cutoff == threshold
                    prediction = np.maximum(matrix.predict(model, *test[:2], mu, sd), 0)
                    seed_preds.append(prediction)
                    np.save(out / f"{arm}_{shot}_{seed}.npy", prediction)
                    torch.save(model.state_dict(), out / f"{arm}_{shot}_{seed}.pt")
                    print("B187 COMPLETE_CELL", arm, shot, seed, flush=True)
                groups = {"Serial": np.mean(seed_preds, axis=0), "Attention": attention,
                          "TCN": tcn, "TRAIN_mean": mean}
                path = out / f"{arm}_{shot}.npz"
                np.savez_compressed(path, support=support, **groups)
                base.save(path.with_suffix(".json"), {**common, "prediction_sha256": base.sha(path),
                          "arm": arm, "shot": shot, "threshold_eV": threshold,
                          "model_parameters": sum(p.numel() for p in model.parameters()),
                          "weights_sha256": {str(s): base.sha(out / f"{arm}_{shot}_{s}.pt") for s in base.SEEDS},
                          "metrics": rolling.metrics(support, groups, threshold)})
    finally:
        rolling.model_for = ORIGINAL


def verify(parent, out):
    receipt, _ = matrix.array_cache(parent)
    reports = []
    for path in sorted(out.glob("BES*.npz")):
        row = rolling.old.read(path.with_suffix(".json"))
        assert row["cache_sha256"] == receipt["cache_sha256"] and row["prediction_sha256"] == base.sha(path)
        ids = (row["arm"], row["shot"])
        for seed, digest in row["weights_sha256"].items():
            assert base.sha(out / f"{ids[0]}_{ids[1]}_{seed}.pt") == digest
        with np.load(path, allow_pickle=False) as archive:
            groups = {key: archive[key] for key in ("Serial", "Attention", "TCN", "TRAIN_mean")}
            assert np.array_equal(groups["Serial"], np.mean(
                [np.load(out / f"{ids[0]}_{ids[1]}_{seed}.npy", allow_pickle=False) for seed in base.SEEDS], axis=0))
            assert rolling.metrics(archive["support"], groups, row["threshold_eV"]) == row["metrics"]
        metrics = row["metrics"]
        row["serial_minus_reference_eV"] = {
            ref: {
                "level_rmse": metrics["Serial"]["level_rmse_eV"] - metrics[ref]["level_rmse_eV"],
                **{f"change_mae_{lag}ms": metrics["Serial"][lag]["change_mae_eV"]
                   - metrics[ref][lag]["change_mae_eV"] for lag in ("10", "30")},
            } for ref in ("Attention", "TCN")
        }
        reports.append(row)
    assert len(reports) == 12
    report = out / "report.json"
    base.save(report, {"batch": "B187", "folds": reports, "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}})
    base.save(out / "checks.json", {"all_pass": True, "report_sha256": base.sha(report)})
    print("B187 VERIFIED")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stage", choices=("preflight", "train", "verify"), required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.stage == "preflight":
        preflight(args.parent)
    else:
        {"train": train, "verify": verify}[args.stage](args.parent, args.out)
