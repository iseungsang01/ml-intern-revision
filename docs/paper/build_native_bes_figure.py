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
FIGURE = ROOT / "data/current/figures/b171_bes_attribution/peak_timing"


def verified_report(folder=RUN):
    report_bytes = (folder / "report.json").read_bytes()
    checks = json.loads((folder / "checks.json").read_bytes())
    if not checks["all_pass"] or checks["report_sha256"] != hashlib.sha256(report_bytes).hexdigest():
        raise ValueError(f"{folder.name} report must pass its check before plotting")
    return json.loads(report_bytes)


def main():
    report = verified_report()
    predictions_path = RUN / "test_predictions.npz"
    if hashlib.sha256(predictions_path.read_bytes()).hexdigest() != report["prediction_sha256"]:
        raise ValueError("B171 predictions do not match the verified report")
    with np.load(predictions_path, allow_pickle=False) as predictions:
        _, shots, time, observed, strength, _ = predictions["support"].T
        values = np.column_stack((observed, predictions["SNAP"], predictions["TIME_ONLY"])) / 1000

    if len(time) != report["rows"]["test"]:
        raise ValueError("Unexpected B171 TEST row count")
    peak = np.argmax(strength)
    radius = None
    if INTERVALS.is_dir():
        intervals = verified_report(INTERVALS)
        if intervals["b171_report_sha256"] != hashlib.sha256((RUN / "report.json").read_bytes()).hexdigest():
            raise ValueError("B172 intervals refer to a different B171 report")
        radius = intervals["models"]["TIME_ONLY"]["half_width_eV"] / 1000
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 8.2), layout="constrained")

    def trace(ax, indices, panel, title, zoom=False):
        x = time[indices] - start_times[shots[indices[0]]]
        ces, snap, timing = values[indices].T
        breaks = np.flatnonzero(np.diff(x) > 0.015) + 1
        segments = np.split(np.arange(len(x)), breaks)
        ax.scatter(x, ces, color="#252e35", s=11 if zoom else 6, alpha=.72,
                   label="CES reference", zorder=3, linewidths=0)
        for i, segment in enumerate(segments):
            if zoom and radius is not None:
                ax.fill_between(x[segment], timing[segment] - radius, timing[segment] + radius,
                                color="#0069a7", alpha=.15,
                                label="Peak timing band (95% target)" if i == 0 else None)
            ax.plot(x[segment], snap[segment], color="#637484", ls=(0, (4, 2)), lw=1.15,
                    label="10 ms snapshot TCN" if i == 0 else None)
            ax.plot(x[segment], timing[segment], color="#0069a7", lw=1.35,
                    label="+ BES peak timing" if i == 0 else None)
        lower, upper = 0, 1.08 * values.max()
        if zoom and radius is not None:
            lower = min(lower, float((timing - radius).min()) - .04)
            upper = max(upper, float((timing + radius).max()) + .04)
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
    if radius is not None:
        handles, labels = axes[-1].get_legend_handles_labels()
        band = handles[labels.index("Peak timing band (95% target)")]
        axes[-1].legend(handles=[band], loc="upper right", frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time since first scored frame (s)")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=230)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    plt.close(fig)
    print("B171 figure generated")


if __name__ == "__main__":
    main()
