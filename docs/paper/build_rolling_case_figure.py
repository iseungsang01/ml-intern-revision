"""Plot the matched B185 held-out #32027 waveforms from saved predictions."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/current/b185_case_32027"
FIGURE = ROOT / "data/current/figures/b185_rolling/shot_32027_ko"
SHOT = 32027


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read_case(shot=SHOT, run=RUN):
    receipt = load(run / "cache_receipt.json")
    source = {}
    estimates = {}
    common = None
    for sensor in ("BES", "BES_MC"):
        seeds = []
        for seed in (17001, 17002, 17003):
            label = f"Attention_{sensor}_1ms_JOINT_{shot}_{seed}"
            metadata = load(run / f"{label}.json")
            path = run / f"{label}.npz"
            assert metadata["configuration"] == label
            assert metadata["cache_sha256"] == receipt["cache_sha256"]
            assert metadata["prediction_sha256"] == sha(path)
            source[label] = metadata["prediction_sha256"]
            with np.load(path, allow_pickle=False) as data:
                support, mean, prediction = (data[key] for key in ("support", "mean", "estimate"))
            threshold = metadata["threshold_eV"]
            if common is None:
                common = support, mean, threshold
            assert np.array_equal(support, common[0]) and np.array_equal(mean, common[1])
            assert threshold == common[2] and np.isfinite(prediction).all()
            seeds.append(prediction)
        estimates[sensor] = np.mean(seeds, axis=0)
    support, mean, threshold = common
    assert (support[:, 1] == shot).all() and np.all(np.diff(support[:, 2]) > 0)
    return support, {"TRAIN_mean": mean, **estimates}, threshold, source


def main():
    support, estimates, threshold, source = read_case()
    time, observed = support[:, 2:4].T
    summary = {}
    for name, pred in estimates.items():
        residual = pred - observed
        changes = {}
        for lag in (.01, .03):
            target = time - lag
            left = np.searchsorted(time, target - .0005)
            right = np.flatnonzero((left < len(time)) &
                                   (np.abs(time[np.minimum(left, len(time) - 1)] - target) < .0005))
            left = left[right]
            rises = observed[right] - observed[left] >= threshold
            called = pred[right] - pred[left] >= threshold
            changes[str(round(lag * 1000))] = {"rises": int(rises.sum()), "captures": int((rises & called).sum())}
        summary[name] = {"rmse_eV": float(np.sqrt(np.mean(residual**2))), "changes": changes}
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    for language in ("ko", "en"):
        ko = language == "ko"
        fonts = "Malgun Gothic" if ko else "DejaVu Sans"
        plt.rcParams.update({"font.family": fonts, "font.size": 9, "pdf.fonttype": 42,
                             "axes.spines.top": False, "axes.spines.right": False})
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 4.8), sharex=True,
                                          height_ratios=(1.9, 1), layout="constrained")
        top.scatter(time, observed / 1000, color="#26333a", s=10, alpha=.74, linewidths=0,
                    label="CES 보고값" if ko else "CES reference", zorder=4)
        breaks = np.flatnonzero(np.diff(time) > .015) + 1
        pieces = np.split(np.arange(len(time)), breaks)
        styles = (("TRAIN_mean", "학습 평균" if ko else "Training mean", "#99643c", ":"),
                  ("BES", "BES Attention", "#627587", "--"),
                  ("BES_MC", "BES+Mirnov Attention", "#006fa6", "-"))
        for name, label, color, line in styles:
            for index, rows in enumerate(pieces):
                top.plot(time[rows], estimates[name][rows] / 1000, color=color, ls=line, lw=1.35,
                         label=label if index == 0 else None)
                bottom.plot(time[rows], abs(estimates[name][rows] - observed[rows]) / 1000,
                            color=color, ls=line, lw=1.15)
        title = "1 ms BES·Mirnov 요약과 온도 추정" if ko else "Temperature estimates from 1 ms diagnostic summaries"
        top.set_title(f"KSTAR #{SHOT}  ·  {title}", loc="left", fontsize=10.5, weight="bold")
        top.set_ylabel(r"$T_i$ (keV)")
        top.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
        bottom.set(xlabel="방전 시간 (s)" if ko else "Discharge time (s)",
                   ylabel="절대오차 (keV)" if ko else "Absolute error (keV)",
                   xlim=(time[0] - .025, time[-1] + .025))
        for axis in (top, bottom):
            axis.set_ylim(bottom=0)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dfe7ec", lw=.6)
        destination = FIGURE.with_name(f"shot_{SHOT}_{language}")
        fig.savefig(destination.with_suffix(".png"), dpi=210)
        fig.savefig(destination.with_suffix(".pdf"))
        plt.close(fig)
    report = RUN / "report.json"
    report.write_text(json.dumps({"shot": SHOT, "rows": len(time), "models": summary,
                      "selected_illustration": True, "source_prediction_sha256": source,
                      "figure_sha256": sha(FIGURE.with_suffix(".png"))}, indent=2) + "\n", encoding="utf-8")
    (RUN / "checks.json").write_text(json.dumps({"all_pass": True, "report_sha256": sha(report)}) + "\n",
                                     encoding="utf-8")
    print("Verified B185 #32027 case plotted")


if __name__ == "__main__":
    main()
