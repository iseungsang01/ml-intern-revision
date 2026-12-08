"""Fixed-budget causal GRU comparison with the B180 rapid-change TCN."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b180_native_bes_uprise as rapid

base = rapid.base
old = rapid.old
OUT = base.DATA / "current/b181_native_bes_gru"


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(39, 50, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(50), nn.Linear(50, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, lengths):
        sequence, _ = self.recurrent(x)
        return self.head(sequence[torch.arange(len(x)), lengths - 1]).squeeze(-1)


def fit(seed, train, valid, threshold, mu, sd):
    torch.manual_seed(seed)
    model = GRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=24, eta_min=.00001)
    x, n, labels = train
    targets = torch.from_numpy(((labels - mu) / sd).astype("float32"))
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, 25):
        model.train()
        for indices in torch.randperm(len(labels), generator=rng).split(128):
            optimizer.zero_grad(set_to_none=True)
            paired = valid[indices]
            previous = indices[paired] - 1
            both = torch.cat((indices, previous))
            estimated = model(x[both], n[both])
            current = estimated[:len(indices)]
            loss = F.mse_loss(current, targets[indices])
            if len(previous):
                observed = targets[indices[paired]] - targets[previous]
                delta = current[paired] - estimated[len(indices):]
                weight = 1 + 2 * (observed.abs() >= threshold / sd)
                loss = loss + (weight * abs(delta - observed)).sum() / weight.sum()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        rapid.save_status(OUT / "status.json", {"phase": "train", "arm": "GRU_CHANGE", "seed": seed, "epoch": epoch})
    return model


def reference():
    path = rapid.OUT / "report.json"
    source = old.read(path)
    assert old.read(rapid.OUT / "checks.json") == {"all_pass": True, "report_sha256": base.sha(path)}
    prediction = rapid.OUT / "test_predictions.npz"
    assert source["prediction_sha256"] == base.sha(prediction)
    with np.load(prediction, allow_pickle=False) as archive:
        return source, archive["support"], {key: archive[key] for key in (*rapid.FIXED, *rapid.ARMS)}


def main():
    source, support, preds = reference()
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    base.OUT = OUT
    packets = base.prepare()
    receipt_path = OUT / "input_receipt.json"
    assert base.sha(receipt_path) == source["input_receipt_sha256"]
    blocks, mu, sd, cutoff, _, _ = rapid.subwindows(packets, old.read(receipt_path))
    assert cutoff == source["cutoff"] and np.array_equal(blocks["test"][2], support)
    train, test = (old.keep(blocks[key], 20, 39) for key in ("train", "test"))
    valid = old.previous_pairs(blocks["train"][2])
    threshold = float(np.quantile(abs(np.diff(train[2]))[valid.numpy()[1:]], .9))
    assert threshold == source["threshold_eV"]
    weights = {}
    members = {}
    for seed in base.SEEDS:
        model = fit(seed, train, valid, threshold, mu, sd)
        path = OUT / f"gru_{seed}.pt"
        torch.save(model.state_dict(), path)
        weights[path.name] = base.sha(path)
        members[f"seed_{seed}"] = base.predict(model, test[0], test[1], mu, sd)
    preds["GRU_CHANGE"] = np.mean(list(members.values()), axis=0)
    archive = OUT / "test_predictions.npz"
    np.savez_compressed(archive, support=support, **preds, **members)
    base.save(OUT / "report.json", {
        "batch": "B181", "prediction_sha256": base.sha(archive), "weights_sha256": weights,
        "b180_report_sha256": base.sha(rapid.OUT / "report.json"), "exploratory_reused_test": True,
        "legacy_designs": source["legacy_designs"],
        "parameters": {"GRU": sum(p.numel() for p in model.parameters()),
                       "TCN": sum(p.numel() for p in base.TCN().parameters())},
        **rapid.score(support, preds, cutoff, threshold)})
    rapid.save_status(OUT / "status.json", {"phase": "complete"})
    print("B181 COMPLETE")


def verify():
    source, support, preds = reference()
    path = OUT / "report.json"
    report = old.read(path)
    archive = OUT / "test_predictions.npz"
    assert report["prediction_sha256"] == base.sha(archive)
    assert report["b180_report_sha256"] == base.sha(rapid.OUT / "report.json")
    for member, digest in report["weights_sha256"].items():
        assert base.sha(OUT / member) == digest
    with np.load(archive, allow_pickle=False) as stored:
        assert np.array_equal(stored["support"], support)
        assert all(np.array_equal(stored[key], value) for key, value in preds.items())
        preds["GRU_CHANGE"] = stored["GRU_CHANGE"]
        assert np.array_equal(preds["GRU_CHANGE"], np.mean([stored[f"seed_{s}"] for s in base.SEEDS], axis=0))
    expected = rapid.score(support, preds, source["cutoff"], source["threshold_eV"])
    assert expected == {key: report[key] for key in expected}
    base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B181 VERIFIED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    verify() if parser.parse_args().verify else main()
