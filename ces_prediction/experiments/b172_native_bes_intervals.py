"""VAL-calibrated interval comparison for the frozen B170/B171 predictions."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "b171_bes_attribution"))
import run171 as prior

base = prior.base
OUT = base.DATA / "current/b172_native_bes_intervals"
ARMS = (*prior.FIXED, *prior.NEW)


def reference():
    report_path = prior.OUT / "report.json"
    report = prior.read(report_path)
    assert prior.read(prior.OUT / "checks.json") == {
        "all_pass": True, "report_sha256": base.sha(report_path)}
    assert report["seal_sha256"] == base.sha(prior.OUT / "seal.json")
    predictions = prior.OUT / "test_predictions.npz"
    assert report["prediction_sha256"] == base.sha(predictions)
    with np.load(predictions, allow_pickle=False) as data:
        return report, {name: data[name] for name in ("support", *ARMS)}


def replay():
    selected, support, _ = prior.reference()
    report, test = reference()
    assert np.array_equal(support, test["support"])
    base.OUT = OUT
    packets = base.prepare()
    receipt = prior.read(OUT / "input_receipt.json")
    assert receipt == prior.read(prior.ORIGINAL / "input_receipt.json")
    blocks, mu, sd, cutoff, center, scale = base.tensors(packets)
    assert (mu, sd, cutoff) == tuple(selected[k] for k in ("target_mean", "target_sd", "burst_cutoff"))
    assert np.array_equal(center, selected["input_mean"]) and np.array_equal(scale, selected["input_sd"])
    assert np.array_equal(blocks["test"][2], support)
    seal = prior.read(prior.OUT / "seal.json")
    mean_blocks, _, _, _, mean_center, mean_scale = prior.window_mean(packets, receipt)
    assert np.array_equal(mean_center[11:20], seal["window_mean_center"])
    assert np.array_equal(mean_scale[11:20], seal["window_mean_sd"])
    val_support = blocks["val"][2]
    assert np.array_equal(mean_blocks["val"][2], val_support)
    val = {"TRAIN_mean": np.full(len(val_support), mu)}
    for arm in ("SNAP", "PEAK", "PEAK_DIR", *prior.NEW):
        original = arm in base.ARMS
        if original:
            x, length, _ = base.masked(blocks["val"], base.ARMS[arm])
        else:
            arm_blocks = mean_blocks if arm == "WINDOW_MEAN" else blocks
            x, length, _ = prior.keep(arm_blocks["val"], *prior.STATIC.get(arm, (11, 29)))
        members = []
        for seed in base.SEEDS:
            member = f"{arm}_{seed}"
            folder, source = (prior.ORIGINAL, selected) if original else (prior.OUT, seal)
            path = folder / f"{member}_24.pt"
            assert base.sha(path) == source["weights_sha256"][member]
            model = base.TCN()
            model.load_state_dict(torch.load(path, weights_only=True))
            members.append(base.predict(model, x, length, mu, sd))
        val[arm] = np.mean(members, axis=0)
        print("CALIBRATION_REPLAY", arm, flush=True)
    assert len(val_support) == report["rows"]["val"]
    np.savez_compressed(OUT / "calibration.npz", support=val_support, **val)


def assess():
    prior_report, test = reference()
    path = OUT / "calibration.npz"
    with np.load(path, allow_pickle=False) as calibration:
        val_truth = calibration["support"][:, 3]
        assert set(calibration["support"][:, 1]) == set(base.SPLITS["val"])
        rank = math.ceil((len(val_truth) + 1) * .95)
        truth = test["support"][:, 3]
        shots = test["support"][:, 1]
        models, hits = {}, {}
        for arm in ARMS:
            err = abs(calibration[arm] - val_truth)
            assert np.isfinite(err).all() and len(err) >= rank
            radius = float(np.sort(err)[rank - 1])
            hits[arm] = abs(test[arm] - truth) <= radius
            models[arm] = {"half_width_eV": radius, "width_eV": 2 * radius,
                           "val_coverage": float(np.mean(err <= radius)),
                           "test_coverage": float(hits[arm].mean()),
                           "test_by_shot": {str(shot): float(hits[arm][shots == shot].mean())
                                            for shot in base.SPLITS["test"]}}
        for arm in ARMS:
            models[arm]["test_coverage_difference_pp_vs_snap"] = float(
                100 * (hits[arm].mean() - hits["SNAP"].mean()))
    return {"batch": "B172", "nominal_coverage": .95,
            "exploratory_reused_test": True, "rows": prior_report["rows"],
            "legacy_designs": prior_report["legacy_designs"], "rank": rank,
            "b171_report_sha256": base.sha(prior.OUT / "report.json"),
            "calibration_sha256": base.sha(path), "models": models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    report_path = OUT / "report.json"
    if parser.parse_args().verify:
        assert prior.read(report_path) == assess()
        base.save(OUT / "checks.json", {"all_pass": True, "report_sha256": base.sha(report_path)})
        print("B172 VERIFIED")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(4)
        replay()
        base.save(report_path, assess())
        print("B172 COMPLETE")
