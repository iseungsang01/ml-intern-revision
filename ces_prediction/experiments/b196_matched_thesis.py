"""Fit the thesis input comparisons with one TCN and common scoring rows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import b188_native_nbi as prior


BASE, MATRIX, OLD = prior.base, prior.matrix, prior.old
DATA = BASE.DATA
BES = (slice(0, 9), slice(20, 39))
ECEI = (slice(39, 79), 99)
MIRNOV = (slice(79, 99), 100)
NBI = (slice(101, 113),)
ARMS = {
    "BES_10MS": (slice(0, 9),),
    "BES_PEAK_TIME": (slice(0, 9), slice(20, 29)),
    "BES_PEAK_TIME_AMPLITUDE": (slice(0, 9), slice(11, 29)),
    "BES_1MS": BES,
    "NBI": NBI,
    "BES_1MS_NBI": BES + NBI,
    "BES_1MS_ECEI": BES + ECEI,
    "BES_1MS_MIRNOV": BES + MIRNOV,
    "BES_1MS_ECEI_MIRNOV": BES + ECEI + MIRNOV,
    "BES_1MS_CHANGE": BES,
}
CONTRASTS = (
    ("BES_PEAK_TIME", "BES_10MS"),
    ("BES_PEAK_TIME_AMPLITUDE", "BES_10MS"),
    ("BES_PEAK_TIME_AMPLITUDE", "BES_PEAK_TIME"),
    ("BES_1MS", "BES_10MS"),
    ("BES_1MS", "BES_PEAK_TIME"),
    ("BES_1MS_NBI", "BES_1MS"),
    ("BES_1MS_NBI", "NBI"),
    ("BES_1MS_ECEI", "BES_1MS"),
    ("BES_1MS_MIRNOV", "BES_1MS"),
    ("BES_1MS_ECEI_MIRNOV", "BES_1MS"),
    ("BES_1MS_CHANGE", "BES_1MS"),
)


def checked_report(folder):
    report = folder / "report.json"
    checks = OLD.read(folder / "checks.json")
    assert checks["all_pass"] and checks["report_sha256"] == BASE.sha(report)
    return OLD.read(report)


def scoring_subset(support):
    archived = OLD.read(DATA / "maintenance/b192_matched_interpolation/report.json")
    assert archived["all_checks_passed"]
    sources = {str(Path(name).as_posix()): digest for name, digest in archived["sources_sha256"].items()}
    paths = ("data/current/runs/b73/rows.npz", "data/archive/runs/b83/refs.npz")
    for path in paths:
        assert BASE.sha(BASE.ROOT / path) == sources[path]
    with np.load(BASE.ROOT / paths[0], allow_pickle=False) as rows, np.load(
        BASE.ROOT / paths[1], allow_pickle=False
    ) as refs:
        index = np.minimum(np.searchsorted(rows["gi"], support[:, 0]), len(rows["gi"]) - 1)
        hit = rows["gi"][index] == support[:, 0]
        keep = hit & refs["formed"][index]
        assert np.array_equal(rows["shot"][index[keep]], support[keep, 1])
        assert np.max(abs(rows["y"][index[keep]] - support[keep, 3])) <= .001
    assert keep.sum() == archived["pooled"]["rows"] == 1511
    return keep, {path: sources[path] for path in paths}


def prepare():
    receipt, cache, nbi, _, inputs = prior.prepare()
    reference = DATA / "current/b188_native_nbi"
    original = checked_report(reference)
    saved_receipt = reference / "input_receipt.json"
    assert BASE.sha(saved_receipt) == original["input_receipt_sha256"]
    assert inputs == OLD.read(saved_receipt)
    bes_dir = DATA / "maintenance/b182_deploy/input"
    bes_receipt, extra = MATRIX.array_cache(bes_dir)
    assert BASE.sha(bes_dir / "input_receipt.json") == receipt["input_receipt_sha256"]
    assert BASE.sha(prior.fixed / "input_receipt.json") == receipt["input_receipt_sha256"]
    assert all(receipt[k] == bes_receipt[k] for k in ("mu", "sd", "threshold_eV"))
    split = OLD.read(bes_dir / "input_receipt.json")
    assert split["pins"] == prior.pins
    master = {}
    for stage in ("train", "test"):
        query = cache[stage + "_support"]
        assert np.all(np.diff(query[:, 0]) > 0) and (query[:, 3] > 0).all()
        assert tuple(np.unique(query[:, 1])) == tuple(split["splits"][stage])
        bes_query = extra[stage + "_support"]
        take = np.searchsorted(bes_query[:, 0], query[:, 0])
        assert np.array_equal(bes_query[take], query)
        assert np.array_equal(extra[stage + "_length"][take], cache[stage + "_length"])
        waveform = cache[stage + "_x"].copy()
        assert np.array_equal(waveform[..., 20:29], extra[stage + "_x"][take, :, 20:29])
        waveform[..., 11:20] = extra[stage + "_x"][take, :, 11:20]
        master[stage] = np.concatenate((waveform, nbi[stage]), axis=2)
        assert master[stage].shape == (len(query), 31, 113) and np.isfinite(master[stage]).all()
    saved = reference / "test_predictions.npz"
    assert BASE.sha(saved) == original["predictions_sha256"]
    with np.load(saved, allow_pickle=False) as predictions:
        assert np.array_equal(predictions["support"], cache["test_support"])
    common, sources = scoring_subset(cache["test_support"])
    inputs.update({"b182_cache_sha256": bes_receipt["cache_sha256"], "splits": split["splits"],
                   "ces_pins": split["pins"], "target_scaling": {k: receipt[k] for k in ("mu", "sd")},
                   "threshold_eV": receipt["threshold_eV"], "common_subset_sources": sources})
    return master, cache, common, inputs


def masked(x, slots, device):
    preserving = np.zeros_like(x)
    for slot in (slice(9, 11), *slots):
        preserving[..., slot] = x[..., slot]
    return torch.as_tensor(preserving, device=device)


def summarize(support, predictions):
    truth = support[:, 3]
    left, right = MATRIX.rapid.pairs(support, .01)
    assert len(left)
    result = {}
    for name, estimate in predictions.items():
        assert estimate.shape == truth.shape and np.isfinite(estimate).all()
        residual = estimate - truth
        mse = float(np.mean(residual ** 2))
        change = float(np.mean(abs(residual[right] - residual[left])))
        result[name] = {"mse_eV2": mse, "normalized_rmse_percent": float(100 * np.sqrt(mse) / truth.mean()),
                        "mdape_percent": float(np.median(100 * abs(residual) / truth)),
                        "change_mae_eV": change, "normalized_change_mae_percent": float(100 * change / truth.mean())}
    contrasts = {
        f"{arm}_vs_{ref}": {
            "relative_mse_percent": 100 * (result[arm]["mse_eV2"] / result[ref]["mse_eV2"] - 1),
            **{metric + "_difference_pp": result[arm][metric] - result[ref][metric]
               for metric in ("normalized_rmse_percent", "mdape_percent", "normalized_change_mae_percent")},
        }
        for arm, ref in CONTRASTS
    }
    return {"rows": len(truth), "10ms_pairs": len(left), "models": result, "paired": contrasts}


def all_scores(support, common, predictions):
    cohorts = {"full": np.ones(len(support), dtype=bool), "b192_common": common}
    return {key: {"pooled": summarize(support[mask], {arm: p[mask] for arm, p in predictions.items()}),
                  "by_shot": {str(int(shot)): summarize(support[part], {arm: p[part] for arm, p in predictions.items()})
                              for shot in np.unique(support[mask, 1])
                              if (part := mask & (support[:, 1] == shot)).any()}}
            for key, mask in cohorts.items()}


def train(out, master, cache, common, receipt):
    out.mkdir(parents=True, exist_ok=False)
    BASE.save(out / "input_receipt.json", receipt)
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train_support, test_support = (cache[stage + "_support"] for stage in ("train", "test"))
    mu, sd = (receipt["target_scaling"][field] for field in ("mu", "sd"))
    target = torch.as_tensor((train_support[:, 3] - mu) / sd, dtype=torch.float32, device=device)
    valid = OLD.previous_pairs(train_support)
    lengths = {s: torch.as_tensor(cache[s + "_length"], device=device) for s in master}
    members, seeds, weights = {}, {}, {}
    for arm, slots in ARMS.items():
        inputs = {s: masked(x, slots, device) for s, x in master.items()}
        members[arm] = []
        for seed in BASE.SEEDS:
            print("B196 START", arm, seed, flush=True)
            torch.manual_seed(seed)
            model = BASE.TCN()
            model.stem = nn.Linear(113, 32)
            model.to(device)
            MATRIX.fit(model, inputs["train"], lengths["train"], target, valid, arm == "BES_1MS_CHANGE",
                       receipt["threshold_eV"] / sd, seed)
            path = out / f"{arm}_{seed}.pt"
            torch.save(model.state_dict(), path)
            weights[path.name] = BASE.sha(path)
            estimate = MATRIX.predict(model, inputs["test"], lengths["test"], mu, sd)
            assert len(estimate) == len(test_support) and np.isfinite(estimate).all()
            pred_path = out / f"{arm}_{seed}.npy"
            np.save(pred_path, estimate, allow_pickle=False)
            seeds[pred_path.name] = BASE.sha(pred_path)
            members[arm].append(estimate)
            print("B196 COMPLETE", arm, seed, flush=True)
    predictions = {arm: np.mean(estimates, axis=0) for arm, estimates in members.items()}
    path = out / "test_predictions.npz"
    np.savez_compressed(path, support=test_support, b192_common=common, **predictions)
    report = {"batch": "B196", "exploratory_reused_test": True,
              "legacy_designs": {f"V{i}": "NOT RUN" for i in range(1, 5)}, "intervals": "NOT READ",
              "zero_exclusion": "NOT READ", "runner_sha256": BASE.sha(Path(__file__)),
              "input_receipt_sha256": BASE.sha(out / "input_receipt.json"),
              "prediction_sha256": BASE.sha(path), "weights_sha256": weights, "seed_prediction_sha256": seeds,
              "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "results": all_scores(test_support, common, predictions)}
    BASE.save(out / "report.json", report)
    with np.load(path, allow_pickle=False) as saved:
        assert np.array_equal(test_support, saved["support"]) and np.array_equal(common, saved["b192_common"])
        assert all_scores(saved["support"], saved["b192_common"], {arm: saved[arm] for arm in ARMS}) == report["results"]
        for arm in ARMS:
            recomputed = np.mean([np.load(out / f"{arm}_{seed}.npy", allow_pickle=False) for seed in BASE.SEEDS], axis=0)
            assert np.array_equal(recomputed, saved[arm])
    assert all(BASE.sha(out / name) == sha for name, sha in (weights | seeds).items())
    BASE.save(out / "checks.json", {"all_pass": True, "report_sha256": BASE.sha(out / "report.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--preflight", action="store_true")
    task.add_argument("--out", type=Path)
    cfg = parser.parse_args()
    assert torch.cuda.is_available(), "B196 requires CUDA"
    master, cache, common, receipt = prepare()
    print("B196 VERIFIED", {s: x.shape for s, x in master.items()}, "common", int(common.sum()), flush=True)
    if cfg.out is not None:
        train(cfg.out, master, cache, common, receipt)
