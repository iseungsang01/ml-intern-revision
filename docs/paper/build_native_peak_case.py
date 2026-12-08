"""Render a descriptive #32097 case using saved predictions and clock-guarded BES samples."""

import argparse
import json

import matplotlib
import numpy as np

from build_native_bes_figure import verified_report
from build_rolling_case_figure import ROOT, load, read_case, sha

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHOT = 32097
RUN = ROOT / f"data/current/b185_case_{SHOT}"
NATIVE = ROOT / "data/current/b171_bes_attribution"
OUT = ROOT / "data/current/figures/b185_rolling"
RECEIPT = OUT / "shot_32097_native.json"
EXAMPLES = (4.332, 4.522)
TCN_RECEIPT = OUT / "shot_32097_native_tcn.json"
LEVEL_RECEIPT = OUT / "shot_32027_tcn_progression.json"
FIXED = ROOT / "data/current/b183_native_sensor_factorial"
TRAIN_CACHES = {name: ROOT / f"data/maintenance/{batch}_deploy/input"
                for name, batch in (("snapshot", "b182"), ("native", "b183"))}


def build_level_comparison():
    shot = 32027
    timing = verified_report(NATIVE)
    fixed = verified_report(FIXED)
    timing_path, fixed_path = (folder / "test_predictions.npz" for folder in (NATIVE, FIXED))
    assert sha(timing_path) == timing["prediction_sha256"]
    assert sha(fixed_path) == fixed["prediction_sha256"]
    with np.load(timing_path, allow_pickle=False) as before, np.load(fixed_path, allow_pickle=False) as after:
        assert np.array_equal(before["support"], after["support"])
        rows = before["support"][:, 1] == shot
        time_s, truth = before["support"][rows, 2:4].T
        curves = {key: archive[key][rows] for key, archive in (
            ("TRAIN_mean", before), ("SNAP", before), ("TIME_ONLY", before), ("TCN_BES", after))}
    rmse = {key: float(np.sqrt(np.mean((values - truth)**2))) for key, values in curves.items()}
    training = {}
    for key, directory in TRAIN_CACHES.items():
        path = directory / "cache.npz"
        digest = sha(path)
        assert digest == load(directory / "cache_receipt.json")["cache_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            train = archive["train_support"][:, 3]
        training[key] = {"rows": len(train), "mean_eV": float(train.mean()), "cache_sha256": digest}
    assert np.allclose(curves["TRAIN_mean"], training["snapshot"]["mean_eV"], atol=1e-8, rtol=0)
    test_mean = {key: float(np.mean(values)) for key, values in {"CES": truth, **curves}.items()}
    for record, keys in ((timing, ("TRAIN_mean", "SNAP", "TIME_ONLY")), (fixed, ("TCN_BES",))):
        models = record["levels"][f"shot_{shot}"]["models"]
        assert all(np.isclose(rmse[key], models[key]["rmse_eV"], atol=1e-8) for key in keys)
    breaks = np.flatnonzero(np.diff(time_s) > .015) + 1
    segments = np.split(np.arange(len(time_s)), breaks)
    images = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "ko"):
        ko = lang == "ko"
        plt.rcParams.update({"font.family": "Malgun Gothic" if ko else "DejaVu Sans", "font.size": 9,
                             "pdf.fonttype": 42, "axes.unicode_minus": not ko, "axes.spines.top": False,
                             "axes.spines.right": False})
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 4.3), sharex=True, sharey=True,
                                 layout="constrained")
        styles = (
            ("TRAIN_mean", "학습 평균 persistence" if ko else "Training-mean persistence", "#686868", ":"),
            ("SNAP", "스냅샷 TCN" if ko else "Snapshot TCN", "#a26630", "--"),
            ("TIME_ONLY", "피크 시각 TCN" if ko else "Peak-time TCN", "#77699b", "-."),
            ("TCN_BES", "1 ms BES TCN", "#006e9f", "-"),
        )
        for ax, (key, label, color, line) in zip(axes.flat, styles, strict=True):
            ax.scatter(time_s, truth / 1000, s=7, color="#29333c", alpha=.56, label="CES", zorder=4)
            for i, group in enumerate(segments):
                t, pred = time_s[group], curves[key][group] / 1000
                ax.plot(t, pred, color=color, ls=line, lw=1.4, label=label if i == 0 else None)
            ax.set_title(f"{label}  |  RMSE {rmse[key]:.1f} eV", loc="left", fontsize=9)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#dfe7ec", lw=.6)
            ax.set_axisbelow(True)
        axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$T_i$ (keV)")
        for ax in axes[1, :]:
            ax.set_xlabel("방전 시간 (s)" if ko else "Discharge time (s)")
        for ext in (".png", ".pdf"):
            path = OUT / f"shot_{shot}_tcn_progression_{lang}{ext}"
            fig.savefig(path, dpi=220)
            images[path.name] = sha(path)
        plt.close(fig)
    LEVEL_RECEIPT.write_text(json.dumps({"shot": shot, "rows": int(rows.sum()), "rmse_eV": rmse,
                                        "predictions": {"timing": sha(timing_path), "fixed": sha(fixed_path)},
                                        "training": training, "test_mean_eV": test_mean,
                                        "images": images}, indent=2, allow_nan=False) + "\n", encoding="utf8")


def build(tcn=False):
    if tcn:
        report = verified_report(NATIVE)
        path = NATIVE / "test_predictions.npz"
        assert sha(path) == report["prediction_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            mask = archive["support"][:, 1] == SHOT
            support = archive["support"][mask]
            models = {name: archive[name][mask] for name in ("SNAP", "TIME_ONLY", "PEAK")}
        predictions = {path.name: report["prediction_sha256"]}
        raw_hash = load(ROOT / "data/current/b170_native_bes/input_receipt.json")["shot_sources"][str(SHOT)]["sha256"]
        examples = (4.442, 4.522)
        receipt = TCN_RECEIPT
    else:
        support, models, _, predictions = read_case(SHOT, RUN)
        raw_hash = load(RUN / "cache_receipt.json")["source_cache_sha256"][str(SHOT)]["BES"]
        examples = EXAMPLES
        receipt = RECEIPT
    time_s, truth = support[:, 2:4].T
    cache = ROOT / f"data/raw/fast_diagnostics/.cache/s{SHOT}_BES.npz"
    digest = sha(cache)
    assert digest == raw_hash
    with np.load(cache, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        raw = archive["x"]
    rate = meta["fs_hz"]
    origin = meta["t0"]
    margin = meta["max_clock_dev_s"] + meta["print_quantum_s"] / 2 + 2e-7
    assert raw.shape == (meta["n"], 9) and meta["shot"] == SHOT and meta["diag"] == "BES"
    assert 0 < margin < 20e-6
    signal = raw.mean(axis=1, dtype=np.float64)
    events = []
    for center in examples:
        index = int(np.argmin(abs(time_s - center)))
        query = time_s[index]
        assert abs(query - center) < .0005 and abs(query - time_s[index - 1] - .01) < .0005
        lo, hi = np.floor((np.array([query - .01 + margin, query - margin]) - origin) * rate).astype(int) + 1
        assert 0 <= lo < hi <= len(signal)
        relative_s = origin + np.arange(lo, hi) / rate - query
        assert relative_s[0] - margin > -.01 and relative_s[-1] + margin <= 1e-12
        window = signal[lo:hi]
        relative = window - window[:int(rate / 1000)].mean()
        peak = int(relative.argmax())
        assert relative[peak] > 0
        delta = {name: float(values[index] - values[index - 1]) for name, values in models.items()}
        events.append((relative_s * 1000, relative, peak, {
            "query_s": float(query), "peak_age_ms": float(-1000 * relative_s[peak]),
            "end_over_peak": float(relative[-1] / relative[peak]),
            "peak_amplitude": float(relative[peak]),
            "ces_change_eV": float(truth[index] - truth[index - 1]),
            "prediction_change_eV": delta,
        }))
        if not tcn:
            events[-1][3]["attention_change_eV"] = delta["BES_MC"]

    OUT.mkdir(parents=True, exist_ok=True)
    images = {}
    for lang in ("en", "ko"):
        ko = lang == "ko"
        plt.rcParams.update({"font.family": "Malgun Gothic" if ko else "DejaVu Sans", "font.size": 9,
                             "pdf.fonttype": 42, "axes.unicode_minus": not ko,
                             "axes.spines.top": False, "axes.spines.right": False})
        fig = plt.figure(figsize=(8.5, 6.3), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(1.5, 1, 1.6), hspace=.10)
        temperature = fig.add_subplot(grid[0, :])
        errors = fig.add_subplot(grid[1, :], sharex=temperature)
        window = (time_s >= 4.235) & (time_s <= 4.73)
        t, y = time_s[window], truth[window] / 1000
        temperature.scatter(t, y, s=15, color="#29333c", label="CES", zorder=4)
        styles = (
            ("TRAIN_mean", "학습 평균" if ko else "Training mean", "#816e60", ":"),
            ("BES", "BES Attention", "#647a91", "--"),
            ("BES_MC", "BES+Mirnov Attention", "#126e9f", "-"),
        ) if not tcn else (
            ("SNAP", "스냅샷 TCN" if ko else "Snapshot TCN", "#816e60", ":"),
            ("TIME_ONLY", "+ 피크 시각" if ko else "+ Peak time", "#126e9f", "-"),
            ("PEAK", "+ 크기·시각" if ko else "+ Peak amplitude and time", "#647a91", "--"),
        )
        for name, label, color, style in styles:
            estimate = models[name][window] / 1000
            pieces = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > .015) + 1)
            for i, rows in enumerate(pieces):
                temperature.plot(t[rows], estimate[rows], ls=style, color=color, lw=1.4,
                                 label=label if i == 0 else None)
                errors.plot(t[rows], abs(estimate[rows] - y[rows]), ls=style, color=color, lw=1.15)
        temperature.set(title=f"(a)  KSTAR #{SHOT}", ylabel=r"$T_i$ (keV)", xlim=(4.235, 4.73))
        temperature.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
        temperature.tick_params(labelbottom=False)
        errors.set(xlabel="방전 시간 (s)" if ko else "Discharge time (s)",
                   ylabel="절대오차 (keV)" if ko else "Absolute error (keV)")
        for col, (dt, amplitude, peak, event) in enumerate(events):
            ax = fig.add_subplot(grid[2, col])
            for upper in (temperature, errors):
                upper.axvline(event["query_s"], color="#a65d36", lw=.9, alpha=.7)
            ax.plot(dt, amplitude, lw=.75, color="#284c66")
            ax.axhline(0, lw=.65, color="#9ba7ae")
            ax.scatter(dt[peak], amplitude[peak], color="#a65d36", s=24, zorder=5,
                       label="피크" if ko else "Peak")
            ax.scatter(dt[-1], amplitude[-1], facecolors="white", edgecolors="#126e9f", s=28,
                       zorder=5, label="마지막 표본" if ko else "Last sample")
            ax.set(title=f"({'b' if col == 0 else 'c'})  {event['query_s']:.3f} s",
                   xlabel="CES 채점 시각 기준 (ms)" if ko else "Time relative to CES grid (ms)",
                   ylabel="평균 BES 변화 (원 신호 단위)" if ko else "Mean BES excursion (native units)",
                   xlim=(-10.2, .3))
            ax.legend(frameon=False, loc="upper left", fontsize=8)
        variant = "_tcn" if tcn else ""
        destination = OUT / f"shot_{SHOT}_native{variant}_{lang}"
        for ext in (".png", ".pdf"):
            path = destination.with_suffix(ext)
            fig.savefig(path, dpi=200)
            images[path.name] = sha(path)
        plt.close(fig)

    attribution = verified_report(NATIVE)
    levels = attribution["levels"]["all"]["models"]
    keys = ("SNAP", "WINDOW_MEAN", "MAX_ONLY", "TIME_ONLY", "PEAK")
    result = {"shot": SHOT, "rate_hz": rate, "raw_sha256": digest, "prediction_sha256": predictions,
              "illustration_only": True, "events": [event for _, _, _, event in events],
              "attribution_rows": attribution["rows"]["test"],
              "attribution_rmse_eV": {key: levels[key]["rmse_eV"] for key in keys},
              "attribution_report_sha256": sha(NATIVE / "report.json"), "images": images}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--tcn", action="store_true")
    modes.add_argument("--comparison", action="store_true")
    args = cli.parse_args()
    if args.comparison:
        build_level_comparison()
    else:
        build(args.tcn)
