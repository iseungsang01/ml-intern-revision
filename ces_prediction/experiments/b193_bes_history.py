"""Replay measured/estimated Ti updates using a frozen BES TCN and fitted history TCN."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b180_native_bes_uprise as b180

base = b180.base
read = b180.old.read
OUT = base.DATA / "maintenance/b193_bes_history"
PERIODS = (100, 300, 500)
HISTORY = 128
SEED = 19301


class HistoryTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(3, 8, 1)
        self.convs = nn.ModuleList(nn.Conv1d(8, 8, 2, dilation=2**i) for i in range(7))
        self.head = nn.Linear(8, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history):
        # The receptive field is exactly 128. Discard only intermediate positions
        # that cannot reach the final activation to avoid unnecessary left padding.
        x = self.stem(history)
        for conv in self.convs:
            x = x[..., conv.dilation[0]:] + F.gelu(conv(x))
        return self.head(x.squeeze(-1)).squeeze(-1)


def shot_indices(support):
    return [np.flatnonzero(support[:, 1] == shot) for shot in np.unique(support[:, 1])]


def scheduled_updates(support, period_ms):
    update = np.zeros(len(support), dtype=bool)
    if period_ms is not None:
        for rows in shot_indices(support):
            time = support[rows, 2]
            assert np.all(np.diff(time) > 0)
            bucket = np.floor(((time - time[0]) * 1000 + 1e-6) / period_ms)
            update[rows] = np.r_[True, np.diff(bucket) > 0]
    return update


@torch.no_grad()
def replay(model, support, bes, update, floor, capture=False):
    model.eval()
    device = bes.device
    groups = shot_indices(support)
    steps = np.full((max(map(len, groups)), len(groups)), -1, dtype=np.int64)
    for column, rows in enumerate(groups):
        steps[:len(rows), column] = rows
    # Only available measurements are transferred to the rollout.
    observed = torch.zeros_like(bes)
    observed[update] = torch.as_tensor(support[update, 3], device=device, dtype=bes.dtype)
    flags = torch.as_tensor(update, device=device)
    row_steps = torch.as_tensor(steps.clip(min=0), device=device)
    active_steps = torch.as_tensor(steps >= 0, device=device)
    state = bes.new_zeros((len(groups), 3, HISTORY))
    padding = bes.new_zeros((1, 3, HISTORY))
    pred = bes.new_empty(len(support) + 1)
    prior = bes.new_empty((len(support) + 1, 3, HISTORY)) if capture else None
    for rows, active in zip(row_steps, active_steps):
        destination = torch.where(active, rows, len(support))
        if capture:
            prior[destination] = torch.where(active[:, None, None], state, padding)
        current = (bes[rows] + model(state)).clamp_min(floor)
        pred[destination] = current
        has_update = flags[rows]
        appended = torch.stack((torch.where(has_update, observed[rows], current),
                                has_update, active), dim=1).unsqueeze(-1)
        state = torch.cat((state[..., 1:], appended), dim=-1)
    return pred[:-1], prior[:-1] if capture else None


@torch.inference_mode()
def frozen_predictions(blocks, report, device):
    parts = {key: [] for key in ("train", "test")}
    for seed in base.SEEDS:
        filename = f"ENVELOPE_{seed}_24.pt"
        path = b180.OUT / filename
        assert base.sha(path) == report["weights_sha256"][filename]
        model = base.TCN().to(device).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        for key in parts:
            x, n, _ = b180.old.keep(blocks[key], 20, 39)
            parts[key].append(torch.cat([
                model(xx.to(device), lengths.to(device)).cpu()
                for xx, lengths in zip(x.split(128), n.split(128))
            ]).numpy().astype(float))
    return {key: np.mean(values, axis=0) for key, values in parts.items()}


def summarize(support, forecasts, update):
    target = support[:, 3]
    groups = shot_indices(support)
    report = {"updates": int(update.sum()), "models": {}}
    score = ~update
    base_squared = (forecasts["B180"] - target)**2
    draws = np.asarray(list(product(range(len(groups)), repeat=len(groups))))
    reference = np.asarray([base_squared[g][score[g]].sum() for g in groups])
    for name, pred in forecasts.items():
        assert np.isfinite(pred[score]).all()
        squared = (pred - target)**2

        def metrics(rows):
            rows = rows[score[rows]]
            rmse = float(np.sqrt(squared[rows].mean()))
            return {"rows": len(rows), "rmse_eV": rmse,
                    "nrmse_percent": 100 * rmse / float(target[rows].mean()),
                    "median_ape_percent": float(100 * np.median(abs((pred[rows]-target[rows])/target[rows])))}

        assert np.all(target[score] > 0)
        by_shot = {str(int(support[g[0], 1])): metrics(g) for g in groups}
        pooled = metrics(np.arange(len(target)))
        shot_errors = [cell["nrmse_percent"] for cell in by_shot.values()]
        totals = np.asarray([squared[g][score[g]].sum() for g in groups])
        changes = 100 * (totals[draws].sum(axis=1) / reference[draws].sum(axis=1) - 1)
        low, high = np.quantile(changes, [.025, .975])
        report["models"][name] = {
            "pooled": pooled, "shots": by_shot,
            "mean_shot_nrmse_percent": float(np.mean(shot_errors)),
            "median_shot_nrmse_percent": float(np.median(shot_errors)),
            "mse_change_percent_vs_b180": float(100 * (totals.sum()/reference.sum()-1)),
            "paired_three_shot_interval_percent": [float(low), float(high)],
            "zero_excluded": bool(low > 0 or high < 0),
        }
    return report


def main(frozen_device):
    if not torch.cuda.is_available():
        raise RuntimeError("B193 requires local CUDA")
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    base.OUT = OUT
    packets = base.prepare()
    receipt_path = OUT / "input_receipt.json"
    assert read(receipt_path) == read(b180.OUT / receipt_path.name)
    blocks, mu, sd, _, _, _ = b180.subwindows(packets, read(receipt_path))
    report_path = b180.OUT / "report.json"
    report = read(report_path)
    assert read(b180.OUT / "checks.json") == {"all_pass": True, "report_sha256": base.sha(report_path)}
    prediction_path = b180.OUT / "test_predictions.npz"
    assert base.sha(prediction_path) == report["prediction_sha256"]
    with np.load(prediction_path, allow_pickle=False) as archive:
        support, baseline = archive["support"], archive["ENVELOPE"]
    assert np.array_equal(support, blocks["test"][2])
    frozen = frozen_predictions(blocks, report, frozen_device)
    exact_difference = float(np.max(abs(frozen["test"] * sd + mu - baseline)))
    assert exact_difference <= .05, exact_difference

    train = blocks["train"][2].copy()
    train[:, 3] = (train[:, 3] - mu) / sd
    y = torch.as_tensor(train[:, 3], dtype=torch.float32, device="cuda")
    bes_train = torch.as_tensor(frozen["train"], dtype=torch.float32, device="cuda")
    train_updates = [scheduled_updates(train, period) for period in PERIODS]
    floor = -mu / sd
    model = HistoryTCN().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator().manual_seed(SEED)
    losses = []
    for epoch in range(1, 13):
        history = []
        train_rows = []
        for update in train_updates:
            _, prior = replay(model, train, bes_train, update, floor, capture=True)
            history.append(prior[~update])
            train_rows.append(np.flatnonzero(~update))
        histories = torch.cat(history)
        rows = torch.as_tensor(np.concatenate(train_rows), device="cuda")
        model.train()
        loss_sum = 0.
        for sample in torch.randperm(len(rows), generator=rng).split(128):
            source = rows[sample]
            pred = bes_train[source] + model(histories[sample])
            loss = F.mse_loss(pred, y[source])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(sample)
        losses.append(loss_sum / len(rows))
        print("EPOCH", epoch, losses[-1], flush=True)
    checkpoint = OUT / "history.pt"
    torch.save(model.state_dict(), checkpoint)

    test = support.copy()
    test[:, 3] = (support[:, 3] - mu) / sd
    bes_test = torch.as_tensor((baseline - mu) / sd, dtype=torch.float32, device="cuda")
    zero, _ = replay(model, test, bes_test, scheduled_updates(test, None), floor)
    zero = zero.cpu().numpy().astype(float) * sd + mu
    results = {}
    arrays = {"support": support, "B180": baseline, "zero_update_history": zero}
    for period in PERIODS:
        update = scheduled_updates(support, period)
        current, _ = replay(model, test, bes_test, update, floor)
        current = current.cpu().numpy().astype(float) * sd + mu
        hold = np.empty_like(baseline)
        for rows in shot_indices(support):
            anchors = np.maximum.accumulate(np.where(update[rows], rows, -1))
            assert np.all(anchors >= rows[0])
            hold[rows] = support[anchors, 3]
        forecasts = {"B180": baseline, "refreshed_history": current,
                     "hold_last": hold, "zero_update_history": zero}
        results[str(period)] = summarize(support, forecasts, update)
        arrays.update({f"history_{period}": current, f"update_{period}": update, f"hold_{period}": hold})
    predictions = OUT / "predictions.npz"
    np.savez_compressed(predictions, **arrays)
    base.save(OUT / "report.json", {
        "batch": "B193", "test_shots": list(base.SPLITS["test"]), "train_losses": losses,
        "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
        "cuda": torch.cuda.get_device_name(), "torch": torch.__version__,
        "runner_sha256": base.sha(Path(__file__)), "b180_report_sha256": base.sha(report_path),
        "input_receipt_sha256": base.sha(receipt_path), "checkpoint_sha256": base.sha(checkpoint),
        "predictions_sha256": base.sha(predictions), "b180_rebuild_device": frozen_device,
        "b180_rebuild_max_difference_eV": exact_difference,
        "period_ms": results,
    })
    verify()


def verify():
    path = OUT / "report.json"
    report = read(path)
    predictions = OUT / "predictions.npz"
    for file, key in ((predictions, "predictions"), (OUT / "history.pt", "checkpoint"),
                      (OUT / "input_receipt.json", "input_receipt"), (Path(__file__), "runner"),
                      (b180.OUT / "report.json", "b180_report")):
        assert base.sha(file) == report[f"{key}_sha256"]
    with np.load(predictions, allow_pickle=False) as arrays:
        support = arrays["support"]
        with np.load(b180.OUT / "test_predictions.npz", allow_pickle=False) as original:
            assert np.array_equal(support, original["support"])
            assert np.array_equal(arrays["B180"], original["ENVELOPE"])
        for period in PERIODS:
            update = scheduled_updates(support, period)
            assert np.array_equal(update, arrays[f"update_{period}"])
            forecasts = {"B180": arrays["B180"], "refreshed_history": arrays[f"history_{period}"],
                         "hold_last": arrays[f"hold_{period}"], "zero_update_history": arrays["zero_update_history"]}
            assert summarize(support, forecasts, update) == report["period_ms"][str(period)]
    base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B193 VERIFIED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--recover-cpu-base", action="store_true")
    args = parser.parse_args()
    if args.recover_cpu_base:
        OUT = OUT / "recovery_a1"
    verify() if args.verify else main("cpu" if args.recover_cpu_base else "cuda")
