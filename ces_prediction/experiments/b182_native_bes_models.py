"""Matched multi-architecture BES input comparison, using a checked feature cache."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import b180_native_bes_uprise as rapid
from b181_native_bes_gru import GRU

base = rapid.base
old = rapid.old
ARCHES = ("GRU", "LSTM", "Mixer", "MLP", "Attention")
INPUTS = ("SNAP", "MAX_ONLY", "TIME_ONLY", "PEAK", "ENVELOPE", "ENVELOPE_CHANGE")
SLOTS = {"SNAP": slice(11, 11), "MAX_ONLY": slice(11, 20), "TIME_ONLY": slice(20, 29),
         "PEAK": slice(11, 29), "ENVELOPE": slice(20, 39), "ENVELOPE_CHANGE": slice(20, 39)}
TCN_REFS = ("SNAP", "MAX_ONLY", "TIME_ONLY", "PEAK", "PEAK_CHANGE", "TRAIN_mean")
REFERENCE_NAMES = {key: key if key in ("SNAP", "TRAIN_mean") else "TCN_" + key for key in TCN_REFS}


def last(x, lengths):
    return x[torch.arange(len(x), device=x.device), lengths - 1]


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.LSTM(39, 42, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(42), nn.Linear(42, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, lengths):
        states, _ = self.network(x)
        return self.head(last(states, lengths)).squeeze(-1)


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(39, 32)
        self.time = nn.ModuleList(nn.Sequential(nn.Linear(31, 32), nn.GELU(), nn.Dropout(.1),
                                               nn.Linear(32, 31)) for _ in range(2))
        self.channel = nn.ModuleList(nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(),
                                                  nn.Dropout(.1), nn.Linear(64, 32)) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, lengths):
        x = self.stem(x)
        for time, channel in zip(self.time, self.channel, strict=True):
            x = x + time(x.transpose(1, 2)).transpose(1, 2)
            x = x + channel(x)
        return self.head(last(x, lengths)).squeeze(-1)


class Instantaneous(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Linear(39, 76), nn.GELU(), nn.Dropout(.1)]
        for _ in range(2):
            layers.extend((nn.Linear(76, 76), nn.GELU(), nn.Dropout(.1)))
        self.network = nn.Sequential(*layers, nn.Linear(76, 1))

    def forward(self, x, lengths):
        return self.network(last(x, lengths)).squeeze(-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(39, 36)
        self.position = nn.Parameter(torch.zeros(31, 36))
        self.layer = nn.TransformerEncoderLayer(36, 4, 72, .1, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.LayerNorm(36), nn.Linear(36, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, lengths):
        padding = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        states = self.layer(self.stem(x) + self.position, src_key_padding_mask=padding)
        return self.head(last(states, lengths)).squeeze(-1)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=False)
    base.OUT = directory
    packets = base.prepare()
    receipt = old.read(directory / "input_receipt.json")
    assert receipt == old.read(old.ORIGINAL / "input_receipt.json")
    blocks, _, _, _, _, _ = base.tensors(packets)
    enriched, mu, sd, cutoff, _, _ = rapid.subwindows(packets, receipt)
    fixed_report = old.OUT / "report.json"
    fixed = old.OUT / "test_predictions.npz"
    assert old.read(old.OUT / "checks.json") == {
        "all_pass": True, "report_sha256": base.sha(fixed_report)}
    assert base.sha(fixed) == old.read(fixed_report)["prediction_sha256"]
    with np.load(fixed, allow_pickle=False) as data:
        assert np.array_equal(data["support"], blocks["test"][2])
        reference = {"TCN_" + name: data[name] for name in TCN_REFS}
    arrays = {}
    for part in ("train", "test"):
        features, lengths, support = blocks[part]
        assert np.array_equal(enriched[part][2], support)
        arrays.update({part + "_x": features.numpy(), part + "_length": lengths.numpy(),
                       part + "_support": support,
                       part + "_envelope": enriched[part][0][..., 29:39].numpy()})
    valid = old.previous_pairs(blocks["train"][2])
    threshold = float(np.quantile(abs(np.diff(blocks["train"][2][:, 3]))[valid.numpy()[1:]], .9))
    cache = directory / "cache.npz"
    np.savez_compressed(cache, **arrays, **reference)
    base.save(directory / "cache_receipt.json", {"cache_sha256": base.sha(cache), "mu": mu, "sd": sd,
              "cutoff": cutoff, "threshold_eV": threshold, "b171_reference_sha256": base.sha(fixed),
              "input_receipt_sha256": base.sha(directory / "input_receipt.json")})
    print("B182 CACHE VERIFIED", cache.stat().st_size)


def array_cache(directory):
    receipt = old.read(directory / "cache_receipt.json")
    path = directory / "cache.npz"
    assert base.sha(path) == receipt["cache_sha256"]
    with np.load(path, allow_pickle=False) as arrays:
        return receipt, {key: arrays[key] for key in arrays.files}


def masked_inputs(arrays, part, arm, device):
    x = arrays[part + "_x"]
    chosen = SLOTS[arm]
    output = np.zeros_like(x)
    output[..., :11] = x[..., :11]
    output[..., chosen.start:min(chosen.stop, 29)] = x[..., chosen.start:min(chosen.stop, 29)]
    if chosen.stop > 29:
        output[..., 29:39] = arrays[part + "_envelope"]
    return torch.from_numpy(output).to(device), torch.tensor(arrays[part + "_length"], device=device)


def fit(model, x, n, target, valid, rapid_loss, threshold, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=24, eta_min=.00001)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(24):
        model.train()
        for cpu_ids in torch.randperm(len(target), generator=rng).split(128):
            ids = cpu_ids.to(x.device)
            optimizer.zero_grad(set_to_none=True)
            if rapid_loss:
                paired = valid[cpu_ids].to(x.device)
                previous = ids[paired] - 1
                ordered = torch.cat((ids, previous))
            else:
                ordered = ids
            y = model(x[ordered], n[ordered])
            current = y[:len(ids)]
            loss = F.mse_loss(current, target[ids])
            if rapid_loss and len(previous):
                measured = target[ids[paired]] - target[previous]
                delta = current[paired] - y[len(ids):]
                weights = 1 + 2 * (abs(measured) >= threshold)
                loss = loss + (weights * abs(delta - measured)).sum() / weights.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()


@torch.inference_mode()
def predict(model, x, n, mu, sd):
    model.eval()
    return np.concatenate([model(a, b).cpu().numpy().astype(float) * sd + mu
                           for a, b in zip(x.split(128), n.split(128), strict=True)])


def train(directory):
    receipt, arrays = array_cache(directory)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    params = {"cache_sha256": receipt["cache_sha256"], "runner_sha256": base.sha(Path(__file__))}
    folder = directory / "weights"
    folder.mkdir(exist_ok=True)
    mu, sd, cutoff, threshold = (receipt[key] for key in ("mu", "sd", "cutoff", "threshold_eV"))
    train_support, test_support = (arrays[key + "_support"] for key in ("train", "test"))
    target = torch.tensor((train_support[:, 3] - mu) / sd, device=device, dtype=torch.float32)
    valid = old.previous_pairs(train_support)
    constructors = dict(zip(ARCHES, (GRU, Recurrent, Mixer, Instantaneous, Attention), strict=True))
    results = {REFERENCE_NAMES[key]: arrays["TCN_" + key] for key in TCN_REFS}
    counts, hashes = {}, {}
    completed = 0
    for system, create in constructors.items():
        for arm in INPUTS:
            train_data = masked_inputs(arrays, "train", arm, device)
            test_data = masked_inputs(arrays, "test", arm, device)
            members = []
            for seed in base.SEEDS:
                key = f"{system}_{arm}_{seed}"
                weight = folder / (key + ".pt")
                done = folder / (key + ".json")
                torch.manual_seed(seed)
                model = create().to(device)
                counts[system] = sum(p.numel() for p in model.parameters())
                if done.is_file():
                    assert old.read(done) == {**params, "weights_sha256": base.sha(weight)}
                    model.load_state_dict(torch.load(weight, weights_only=True))
                else:
                    fit(model, *train_data, target, valid, arm == "ENVELOPE_CHANGE", threshold / sd, seed)
                    torch.save(model.state_dict(), weight)
                    base.save(done, {**params, "weights_sha256": base.sha(weight)})
                hashes[key] = base.sha(weight)
                members.append(predict(model, *test_data, mu, sd))
                assert np.isfinite(members[-1]).all()
                completed += 1
                base.save(directory / "progress.json", {"completed": completed, "last": key, "total": 90})
                print("B182 COMPLETE_CELL", completed, key, flush=True)
            results[f"{system}_{arm}"] = np.mean(members, axis=0)
    output = directory / "test_predictions.npz"
    np.savez_compressed(output, support=test_support, **results)
    base.save(directory / "report.json", {
        "batch": "B182", **params, "prediction_sha256": base.sha(output), "weights_sha256": hashes,
        "parameters": counts, "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)},
        "exploratory_reused_test": True, **rapid.score(test_support, results, cutoff, threshold)})
    print("B182 COMPLETE")


def verify(directory):
    receipt, arrays = array_cache(directory)
    path = directory / "report.json"
    report = old.read(path)
    archive = directory / "test_predictions.npz"
    assert report["cache_sha256"] == receipt["cache_sha256"]
    assert report["prediction_sha256"] == base.sha(archive)
    for key, digest in report["weights_sha256"].items():
        assert base.sha(directory / "weights" / (key + ".pt")) == digest
    with np.load(archive, allow_pickle=False) as data:
        assert np.array_equal(data["support"], arrays["test_support"])
        for name in TCN_REFS:
            assert np.array_equal(data[REFERENCE_NAMES[name]], arrays["TCN_" + name])
        preds = {name: data[name] for name in data.files if name != "support"}
    expected = rapid.score(arrays["test_support"], preds, receipt["cutoff"], receipt["threshold_eV"])
    assert expected == {key: report[key] for key in expected}
    base.save(directory / "checks.json", {"all_pass": True, "report_sha256": base.sha(path)})
    print("B182 VERIFIED")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stage", choices=("prepare", "train", "verify"), required=True)
    cli.add_argument("--directory", required=True, type=Path)
    args = cli.parse_args()
    {"prepare": prepare, "train": train, "verify": verify}[args.stage](args.directory)
