"""Plot the verified fixed relative tolerance on the three native BES TEST shots."""

import hashlib
from pathlib import Path

import matplotlib
import numpy as np

from build_native_bes_figure import PHYSICAL, ROOT, verified_report

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = PHYSICAL.parent / "b177_native_bes_tolerance"
OUT = ROOT / "data/current/figures/b177_native_bes_tolerance"


def main():
    tolerance = verified_report(RUN)
    physical = verified_report(PHYSICAL)
    path = PHYSICAL / "test_predictions.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != physical["prediction_sha256"]:
        raise ValueError("B174 prediction archive hash mismatch")
    arms = ("TRAIN_mean", "PEAK")
    with np.load(path, allow_pickle=False) as data:
        _, shots, time, truth, _, _ = data["support"].T
        estimates = {arm: data[f"{arm}_estimate"] for arm in arms}
    lower_factor, upper_factor = tolerance["band_multipliers"]
    shot_ids = np.unique(shots)
    upper_scale = max(truth.max(), *(p.max() * upper_factor for p in estimates.values())) / 1000 + .08
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(9.1, 7.3), layout="constrained")
    grid = fig.add_gridspec(len(shot_ids) + 1, 2, height_ratios=[.20, *([1] * len(shot_ids))])
    legend_ax = fig.add_subplot(grid[0, :])
    legend_ax.set_axis_off()
    labels = ("학습 평균 기준 (persistence)", "BES 피크 크기·시각 TCN")
    style = (("구간 안 CES", "#25343d", "o", 7), ("하한보다 낮음", "#65418f", "v", 15),
             ("상한보다 높음", "#b33e21", "^", 15))
    for col, (arm, label) in enumerate(zip(arms, labels, strict=True)):
        estimate = estimates[arm]
        lower, upper = lower_factor * estimate, upper_factor * estimate
        all_summary = tolerance["test"][arm]["all"]
        for row, shot in enumerate(shot_ids, start=1):
            ax = fig.add_subplot(grid[row, col])
            indexes = np.flatnonzero(shots == shot)
            elapsed = time - time[indexes[0]]
            edges = np.flatnonzero(np.diff(elapsed[indexes]) > .015) + 1
            color = ("#5e707a", "#00699c")[col]
            for i, block in enumerate(np.split(indexes, edges)):
                ax.plot(elapsed[block], estimate[block] / 1000, lw=1.05, color=color,
                        label="온도 예측" if i == 0 else None)
                ax.fill_between(elapsed[block], lower[block] / 1000, upper[block] / 1000,
                                color=color, alpha=.17, label="예측값의 0.5~2배" if i == 0 else None)
            counts = tolerance["test"][arm][str(int(shot))]
            below, above = truth[indexes] < lower[indexes], truth[indexes] > upper[indexes]
            if (len(indexes), below.sum(), above.sum()) != (counts["rows"], counts["below"], counts["above"]):
                raise ValueError(f"Shot {shot} does not match B177 tolerance counts")
            for mask, (name, ink, mark, size) in zip((~(below | above), below, above), style, strict=True):
                use = indexes[mask]
                ax.scatter(elapsed[use], truth[use] / 1000, s=size, c=ink, marker=mark,
                           alpha=.75, linewidths=0, zorder=3, label=name)
            panel = chr(ord("a") + (row - 1) * 2 + col)
            ax.set(title=f"({panel})  #{int(shot)}  ·  적중률 {counts['coverage']:.1%}",
                   xlim=(-.02, elapsed[indexes[-1]] + .02), ylim=(0, upper_scale))
            ax.title.set_horizontalalignment("left")
            ax.title.set_position((0, 1))
            ax.grid(axis="y", color="#e1e7eb", lw=.6)
            ax.set_axisbelow(True)
            if row == 1:
                ax.annotate(f"{label}  ·  전체 {all_summary['coverage']:.1%}", (.5, 1.32),
                            xycoords="axes fraction", ha="center", weight="bold")
                if col == 0:
                    handles, names = ax.get_legend_handles_labels()
                    legend_ax.legend(handles, names, ncol=5, loc="center", frameon=False, fontsize=8.5)
    fig.supylabel(r"$T_i$ (keV)")
    fig.supxlabel("첫 채점 프레임 이후 시간 (s)")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "factor_two.png", dpi=210)
    fig.savefig(OUT / "factor_two.pdf")
    plt.close(fig)
    print("B177 figure generated")


if __name__ == "__main__":
    main()
