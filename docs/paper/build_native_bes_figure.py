"""Plot the verified native-rate BES timing comparison on its saved TEST rows."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/current/b171_bes_attribution"
INTERVALS = ROOT / "data/current/b172_native_bes_intervals"
PHYSICAL = ROOT / "data/current/b174_native_bes_nonnegative"
FIGURE = ROOT / "data/current/figures/b171_bes_attribution/peak_timing"
TIMING_CASE = FIGURE.with_name("timing_case_ko")


def verified_report(folder=RUN):
    report_bytes = (folder / "report.json").read_bytes()
    checks = json.loads((folder / "checks.json").read_bytes())
    if not checks["all_pass"] or checks["report_sha256"] != hashlib.sha256(report_bytes).hexdigest():
        raise ValueError(f"{folder.name} report must pass its check before plotting")
    return json.loads(report_bytes)


def timing_example_shot(report):
    shots = (name for name in report["levels"] if name.startswith("shot_"))

    def reduction(name):
        models = report["levels"][name]["models"]
        best_reference = min(models[key]["rmse_eV"] for key in ("SNAP", "TRAIN_mean"))
        return best_reference - models["TIME_ONLY"]["rmse_eV"]

    return int(max(shots, key=reduction).removeprefix("shot_"))


def plot_timing_case(report, shots, time, values, persistence):
    shot = timing_example_shot(report)
    rows = shots == shot
    elapsed = time[rows] - time[rows][0]
    ces, snapshot, timing = values[rows, :3].T
    segments = np.split(np.arange(len(elapsed)), np.flatnonzero(np.diff(elapsed) > .015) + 1)
    metrics = report["levels"][f"shot_{shot}"]["models"]
    mean, before, after = (metrics[name]["rmse_eV"] for name in ("TRAIN_mean", "SNAP", "TIME_ONLY"))
    with plt.rc_context({"font.family": "Malgun Gothic", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, (trace, error) = plt.subplots(2, 1, figsize=(8.5, 4.1), sharex=True,
                                          height_ratios=(2.1, 1), layout="constrained")
        trace.scatter(elapsed, ces, c="#26333a", s=8, alpha=.72, label="CES 보고값",
                      linewidths=0, zorder=3)
        for i, segment in enumerate(segments):
            for series, label, color, line in (
                (persistence[rows], "학습 평균 기준", "#9b682d", ":"),
                (snapshot, "기존 스냅샷 TCN", "#627586", "--"),
                (timing, "고속 BES 피크 시각 추가", "#006ea8", "-"),
            ):
                trace.plot(elapsed[segment], series[segment], ls=line, color=color, lw=1.25,
                           label=label if i == 0 else None)
                error.plot(elapsed[segment], abs(series[segment] - ces[segment]), ls=line,
                           color=color, lw=1.05)
        trace.set(title=f"KSTAR #{shot}   |   RMSE (eV)   학습 평균 {mean:.0f} · 스냅샷 {before:.0f} · 피크 시각 {after:.0f}",
                  ylabel=r"$T_i$ (keV)")
        trace.title.set_horizontalalignment("left")
        trace.title.set_position((0, 1))
        trace.legend(loc="upper right", frameon=False, ncol=4)
        error.set(ylabel="절대오차 (keV)", xlabel="첫 채점 프레임 이후 시간 (s)",
                  xlim=(elapsed[0] - .015, elapsed[-1] + .015))
        for ax in (trace, error):
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#dde4e9", lw=.65)
            ax.set_axisbelow(True)
        TIMING_CASE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(TIMING_CASE.with_suffix(".png"), dpi=230)
        fig.savefig(TIMING_CASE.with_suffix(".pdf"))
        plt.close(fig)


def main():
    report = verified_report()
    predictions_path = RUN / "test_predictions.npz"
    if hashlib.sha256(predictions_path.read_bytes()).hexdigest() != report["prediction_sha256"]:
        raise ValueError("B171 predictions do not match the verified report")
    with np.load(predictions_path, allow_pickle=False) as predictions:
        _, shots, time, observed, strength, _ = predictions["support"].T
        values = np.column_stack((observed, predictions["SNAP"], predictions["TIME_ONLY"], predictions["PEAK"])) / 1000
        persistence = predictions["TRAIN_mean"] / 1000

    if len(time) != report["rows"]["test"]:
        raise ValueError("Unexpected B171 TEST row count")
    plot_timing_case(report, shots, time, values, persistence)
    peak = np.argmax(strength)
    band = None
    if PHYSICAL.is_dir():
        physical = verified_report(PHYSICAL)
        path = PHYSICAL / "test_predictions.npz"
        if (physical["prediction_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
                or physical["b171_report_sha256"] != hashlib.sha256((RUN / "report.json").read_bytes()).hexdigest()):
            raise ValueError("B174 archive does not match the verified B171/B174 reports")
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["support"][:, 2], time) or not np.array_equal(archive["support"][:, 1], shots):
                raise ValueError("B174 rows do not match the B171 figure")
            for column, name in enumerate(("SNAP", "TIME_ONLY", "PEAK"), start=1):
                values[:, column] = archive[f"{name}_estimate"] / 1000
            band = np.column_stack((archive["PEAK_lower"], archive["PEAK_upper"])) / 1000
        report = physical
    elif INTERVALS.is_dir():
        intervals = verified_report(INTERVALS)
        if intervals["b171_report_sha256"] != hashlib.sha256((RUN / "report.json").read_bytes()).hexdigest():
            raise ValueError("B172 intervals refer to a different B171 report")
        radius = intervals["models"]["TIME_ONLY"]["half_width_eV"] / 1000
        band = np.column_stack((values[:, 2] - radius, values[:, 2] + radius))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 8.2), layout="constrained")

    def trace(ax, indices, panel, title, zoom=False):
        x = time[indices] - start_times[shots[indices[0]]]
        ces, snap, timing, peak_values = values[indices].T
        use_peak = zoom and PHYSICAL.is_dir()
        if zoom and band is not None:
            band_lower, band_upper = band[indices].T
            band_label = "Peak size + timing band (95% target)" if use_peak else "Peak timing band (95% target)"
        breaks = np.flatnonzero(np.diff(x) > 0.015) + 1
        segments = np.split(np.arange(len(x)), breaks)
        ax.scatter(x, ces, color="#252e35", s=11 if zoom else 6, alpha=.72,
                   label="CES reference", zorder=3, linewidths=0)
        for i, segment in enumerate(segments):
            if zoom and band is not None:
                ax.fill_between(x[segment], band_lower[segment], band_upper[segment],
                                color="#926021" if use_peak else "#0069a7", alpha=.15,
                                label=band_label if i == 0 else None)
            ax.plot(x[segment], snap[segment], color="#637484", ls=(0, (4, 2)), lw=1.15,
                    label="10 ms snapshot TCN" if i == 0 else None)
            ax.plot(x[segment], timing[segment], color="#0069a7", lw=1.35,
                    label="+ BES peak timing" if i == 0 else None)
            if use_peak:
                ax.plot(x[segment], peak_values[segment], color="#926021", lw=1.2,
                        label="+ BES peak size and timing" if i == 0 else None)
        lower, upper = 0, 1.08 * values.max()
        if zoom and band is not None:
            lower = min(lower, float(band_lower.min()))
            upper = max(upper, float(band_upper.max()) + .04)
        ax.set(title=f"({panel})  {title}", ylabel=r"$T_i$ (keV)",
               xlim=(x[0] - .015, x[-1] + .015), ylim=(lower, upper))
        ax.title.set_horizontalalignment("left")
        ax.title.set_position((0, 1))
        ax.grid(axis="y", color="#dde3e8", lw=.65)
        ax.set_axisbelow(True)

    shot_ids = np.unique(shots)
    start_times = {shot: time[shots == shot].min() for shot in shot_ids}
    for ax, panel, shot in zip(axes[:-1], "abc", shot_ids, strict=True):
        indices = np.flatnonzero(shots == shot)
        metrics = report["levels"][f"shot_{int(shot)}"]["models"]
        before, after = (metrics[name]["mse_eV2"] ** .5 for name in ("SNAP", "TIME_ONLY"))
        trace(ax, indices, panel, f"KSTAR #{int(shot)}   |   RMSE {before:.0f} → {after:.0f} eV")
    axes[0].legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    zoom = np.flatnonzero((shots == shots[peak]) & (abs(time - time[peak]) <= .251))
    trace(axes[-1], zoom, "d", f"KSTAR #{int(shots[peak])}   |   Strongest shared BES peak in TEST", zoom=True)
    peak_time = time[peak] - start_times[shots[peak]]
    axes[-1].axvline(peak_time, color="#796b60", lw=.8, alpha=.75, zorder=0)
    if band is not None:
        handles, labels = axes[-1].get_legend_handles_labels()
        band_handle = next(handle for handle, label in zip(handles, labels, strict=True) if "band" in label)
        axes[-1].legend(handles=[band_handle], loc="upper right", frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time since first scored frame (s)")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=230)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    plt.close(fig)
    print("B171 figure generated")


if __name__ == "__main__":
    main()
