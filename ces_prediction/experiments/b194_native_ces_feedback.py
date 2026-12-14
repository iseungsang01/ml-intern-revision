"""Use every valid native CES frame as the next-query Ti update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b193_bes_history as history

b180, base, read = history.b180, history.base, history.read
OUT = base.DATA / "maintenance/b194_native_ces_feedback"


def envelope_features(shot, time, x, receipt):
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
    x = x.copy()
    x[:, 29:39] = means - means[:, :1]
    return x


def inputs(packets, receipt):
    features = [(split, shot, rows, time, envelope_features(shot, time, x, receipt), y, score, age)
                for split, shot, rows, time, x, y, score, age in packets if split != "val"]
    train_x = np.concatenate([p[4] for p in features if p[0] == "train"])
    train_y = np.concatenate([p[5] for p in features if p[0] == "train"])
    center, scale = np.nanmean(train_x, axis=0), np.nanstd(train_x, axis=0)
    center[10], scale[10] = 0, 1
    scale[scale < 1e-8] = 1
    mu, sd = float(np.nanmean(train_y)), float(np.nanstd(train_y))
    selection = read(b180.old.ORIGINAL / "selection.json")
    assert (mu, sd) == (selection["target_mean"], selection["target_sd"])
    assert np.array_equal(center[:29], selection["input_mean"][:29])
    assert np.array_equal(scale[:29], selection["input_sd"][:29])
    blocks = {}
    for split in ("train", "test"):
        windows, lens, support = [], [], []
        for key, shot, rows, time, x, y, score, age in features:
            if key != split:
                continue
            x = np.nan_to_num((x-center)/scale, nan=0).astype("float32")
            query = np.arange(len(x))
            n = np.minimum(query+1, base.CONTEXT)
            offsets = np.arange(base.CONTEXT)[None, :]
            index = query[:, None] - n[:, None] + 1 + offsets
            valid = offsets < n[:, None]
            window = x[np.where(valid, index, 0)]
            window[~valid] = 0
            windows.append(window)
            lens.append(n)
            support.append(np.column_stack((rows, np.full(len(rows), shot), time, y, score, age)))
        blocks[split] = (torch.from_numpy(np.concatenate(windows)), torch.from_numpy(np.concatenate(lens)),
                         np.concatenate(support))
    return blocks, mu, sd


def gpu(values):
    return torch.as_tensor(values, dtype=torch.float32, device="cuda")


def fit(train, bes, floor):
    rows = np.flatnonzero(np.isfinite(train[:, 3]))
    observed = np.isfinite(train[:, 3])
    target = gpu(train[rows, 3])
    model = history.HistoryTCN().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator().manual_seed(history.SEED)
    losses = []
    for epoch in range(1, 13):
        _, past = history.replay(model, train, bes, observed, floor, capture=True)
        past = past[rows]
        fit_bes = bes[rows]
        model.train()
        total = 0.
        for batch in torch.randperm(len(rows), generator=rng).split(128):
            loss = F.mse_loss(fit_bes[batch] + model(past[batch]), target[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(rows))
        print("EPOCH", epoch, losses[-1], flush=True)
    return model, losses


def prior_ces(support, baseline):
    hold = baseline.copy()
    for rows in history.shot_indices(support):
        y = support[rows, 3]
        prior = np.r_[-1, np.maximum.accumulate(np.where(np.isfinite(y[:-1]), rows[:-1], -1))]
        available = prior >= 0
        hold[rows[available]] = support[prior[available], 3]
    return hold


def summary(support, forecasts):
    obs = np.isfinite(support[:, 3])
    cells = history.summarize(support[obs], {name: pred[obs] for name, pred in forecasts.items()},
                              np.zeros(int(obs.sum()), dtype=bool))["models"]
    counts = {}
    for rows in history.shot_indices(support):
        counts[str(int(support[rows[0], 1]))] = {"measured": int(obs[rows].sum()),
                                                "missing": int((~obs[rows]).sum())}
    return {"observed_rows": int(obs.sum()), "missing_rows": int((~obs).sum()),
            "feedback_counts_by_shot": counts, "models": cells}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("B194 requires local CUDA")
    OUT.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(history.SEED)
    torch.set_num_threads(4)
    base.OUT = OUT
    packets = base.prepare()
    receipt = OUT / "input_receipt.json"
    assert read(receipt) == read(b180.OUT / receipt.name)
    blocks, mu, sd = inputs(packets, read(receipt))
    source = b180.OUT / "report.json"
    old = read(source)
    assert read(b180.OUT / "checks.json") == {"all_pass": True, "report_sha256": base.sha(source)}
    old_predictions = b180.OUT / "test_predictions.npz"
    assert base.sha(old_predictions) == old["prediction_sha256"]
    pred = history.frozen_predictions(blocks, old, "cpu")
    support = blocks["test"][2]
    obs = np.isfinite(support[:, 3])
    baseline = pred["test"] * sd + mu
    with np.load(old_predictions, allow_pickle=False) as saved:
        assert obs.sum() == 1517 and np.array_equal(support[obs], saved["support"])
        discrepancy = float(np.max(abs(baseline[obs] - saved["ENVELOPE"])))
        assert discrepancy <= .05, discrepancy
        baseline[obs] = saved["ENVELOPE"]
    train, test = (blocks[key][2].copy() for key in ("train", "test"))
    for block in (train, test):
        block[:, 3] = (block[:, 3]-mu)/sd
    floor = -mu/sd
    model, losses = fit(train, gpu(pred["train"]), floor)
    checkpoint = OUT / "history.pt"
    torch.save(model.state_dict(), checkpoint)
    bes = gpu((baseline-mu)/sd)
    refreshed, _ = history.replay(model, test, bes, obs, floor)
    zero, _ = history.replay(model, test, bes, np.zeros_like(obs), floor)
    forecasts = {"B180": baseline, "native_feedback": refreshed.cpu().numpy().astype(float)*sd+mu,
                 "hold_last": prior_ces(support, baseline),
                 "zero_update_history": zero.cpu().numpy().astype(float)*sd+mu}
    arrays = OUT / "predictions.npz"
    np.savez_compressed(arrays, support=support, **forecasts)
    base.save(OUT / "report.json", {
        "batch": "B194", "nominal_grid_ms": 10, "cuda": torch.cuda.get_device_name(),
        "train_losses": losses, "b180_rebuild_max_difference_eV": discrepancy,
        "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
        "runner_sha256": base.sha(Path(__file__)), "b193_runner_sha256": base.sha(Path(history.__file__)),
        "b180_report_sha256": base.sha(source), "input_receipt_sha256": base.sha(receipt),
        "checkpoint_sha256": base.sha(checkpoint), "predictions_sha256": base.sha(arrays),
        **summary(support, forecasts),
    })
    verify()


def verify():
    path = OUT / "report.json"
    report = read(path)
    arrays = OUT / "predictions.npz"
    for file, key in ((arrays, "predictions"), (OUT / "history.pt", "checkpoint"),
                      (OUT / "input_receipt.json", "input_receipt"), (Path(__file__), "runner"),
                      (Path(history.__file__), "b193_runner"), (b180.OUT / "report.json", "b180_report")):
        assert base.sha(file) == report[f"{key}_sha256"]
    with np.load(arrays, allow_pickle=False) as saved:
        support = saved["support"]
        obs = np.isfinite(support[:, 3])
        forecasts = {key: saved[key] for key in saved.files if key != "support"}
        with np.load(b180.OUT / "test_predictions.npz", allow_pickle=False) as original:
            assert np.array_equal(support[obs], original["support"])
            assert np.array_equal(forecasts["B180"][obs], original["ENVELOPE"])
        assert np.array_equal(prior_ces(support, forecasts["B180"]), forecasts["hold_last"])
        expected = summary(support, forecasts)
        assert all(report[key] == value for key, value in expected.items())
    base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B194 VERIFIED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    verify() if parser.parse_args().verify else main()
