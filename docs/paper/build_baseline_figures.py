"""Plot audited held-out metrics and an explicitly selected display of frozen traces."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = HERE / "evidence"
OUT = ROOT / "data/current/figures/paper_baselines"
GEOMETRY = ROOT / "data/archive/runs/deck_inputs/channel_positions_abcd.json"
BLUE, GRAY, ORANGE = "#1763a6", "#728194", "#b85023"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audited(name, receipt):
    path = EVIDENCE / name
    check = read(EVIDENCE / receipt)
    raw = path.read_bytes()
    assert check["all_pass"] and check["report_sha256"] in {
        sha(path), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}
    return json.loads(raw)


def save(fig, name, lang):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}_{lang}.{extension}", dpi=180,
                    bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def geometry_figure(setup, tr, lang):
    positions = read(GEOMETRY)
    channels = [["BES_" + f"{row:02}{column:02}" for row in (1, 2, 3) for column in (5, 6, 7)],
                [f"ECEI_GT{row:02}03" for row in (11, 12, 13, 14)]]
    assert [len(group) for group in channels] == [setup[name]["channels"] for name in ("BES", "ECEI")]
    ces = setup["radius_m"], setup["target_midplane_Z_m"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True, layout="constrained")
    for ax, panel, group, color in zip(axes, ("(a) BES", "(b) ECEI"), channels, (BLUE, ORANGE), strict=True):
        ax.set(title=panel, xlabel="$R$ (m)", xlim=(2.171, 2.217), ylim=(-.034, .034),
               xticks=[2.18, 2.19, 2.20, 2.21], yticks=[-.03, -.02, -.01, 0, .01, .02, .03])
        ax.grid(color="#e1e7ed", linewidth=.6)
        ax.set_axisbelow(True)
        ax.scatter(*ces, marker="D", s=36, facecolors="white", edgecolors="#292f35", zorder=4)
        if panel == "(a) BES":
            ax.annotate(f"CES {setup['CES_channel']}", ces, xytext=(2.214, .029), ha="right",
                        va="center", fontsize=9, arrowprops={"arrowstyle": "-", "color": "#535b61", "lw": .7})
        else:
            ax.annotate(f"CES {setup['CES_channel']}", ces, xytext=(7, 0), va="center",
                        textcoords="offset points", fontsize=9)
        for channel in group:
            r, z = positions[channel]
            ax.scatter(r, z, s=28, color=color, zorder=3)
            ax.annotate(channel.split("_")[1], (r, z), xytext=(0, 6), ha="center",
                        textcoords="offset points", fontsize=9, color=color)
    axes[0].set_ylabel("$Z$ (m)")
    save(fig, "baseline_geometry", lang)


def trace_data(primary):
    base = ROOT / "data/maintenance/local_162_163/base"
    grid_path = ROOT / "data/maintenance/b159_local_runtime/inputs/.b73/grid.npz"
    files = {base / "TEST_support.npz": primary["support_sha256"],
             base / "TEST_predictions.npz": primary["prediction_sha256"],
             grid_path: primary["protocol"]["grid_sha256"]}
    for path, expected in files.items():
        assert sha(path) == expected, path
    with np.load(base / "TEST_support.npz") as support, np.load(grid_path) as grid:
        row, truth, group, shots = (support[k] for k in ("gi", "truth", "group", "file"))
        assert np.array_equal(grid["fidx"][row], shots)
        assert np.array_equal(grid["ti"][row], truth)
        time = grid["time"][row]
        shot_numbers = grid["shot"]
    with np.load(base / "TEST_predictions.npz") as pred:
        predictions = {k: pred[k] for k in ("TCN_BES", "Snapshot", "TRAIN_mean")}
    assert len(truth) == primary["rows"]
    assert all(v.shape == truth.shape and np.isfinite(v).all() for v in predictions.values())
    diffs = {int(k): 100 * (v["MSE_eV2"]["TCN_BES"] / v["MSE_eV2"]["TRAIN_mean"] - 1)
             for k, v in primary["per_cluster"].items()}
    assert set(diffs) == set(group)
    order = sorted(diffs, key=lambda g: (diffs[g], g))
    examples = []
    for q in (.15, .5):
        rank = round(q * (len(order) - 1))
        for j in sorted(range(len(order)), key=lambda j: (abs(j - rank), j)):
            in_group = group == order[j]
            candidates = []
            for file_index in np.unique(shots[in_group]):
                indices = np.flatnonzero(in_group & (shots == file_index))
                if len(indices) >= 100 and np.max(np.diff(time[indices])) <= .05:
                    candidates.append((indices, file_index))
            if candidates:
                indices, file_index = max(candidates, key=lambda item: (len(item[0]), -item[1]))
                examples.append((shot_numbers[file_index], time[indices], truth[indices],
                                 {k: v[indices] for k, v in predictions.items()}))
                break
        else:
            raise ValueError("No plotted discharge has 100 scored frames and no gap above 50 ms")
    assert len({shot for shot,*_ in examples}) == 2
    return examples, np.array([diffs[g] for g in sorted(diffs)]), truth, predictions


def trace_figure(examples, tr, lang):
    fig = plt.figure(figsize=(6.6, 4.45))
    grid = fig.add_gridspec(2, 1, left=.142, right=.992, top=.895, bottom=.113, hspace=.42)
    errors = tuple({key: np.abs(pred[key] - truth) / 1000 for key in ("TCN_BES", "TRAIN_mean")}
                   for _, _, truth, pred in examples)
    error_max = np.ceil(2 * max(v.max() for pair in errors for v in pair.values())) / 2
    for i, ((shot, time, truth, pred), error) in enumerate(zip(examples, errors)):
        row = grid[i].subgridspec(2, 1, height_ratios=(1.5, 1), hspace=.06)
        ax = fig.add_subplot(row[0])
        lower = fig.add_subplot(row[1], sharex=ax)
        assert np.all(np.diff(time) > 0)
        reference = ax.scatter(time, truth / 1000, color="#1d2227", s=4.5, linewidths=0,
                               alpha=.78, label=tr("CES report", "CES 보고값"), zorder=3)
        persistence = ax.axhline(pred["TRAIN_mean"][0] / 1000, color="#717171", linewidth=.75,
                                 linestyle=(0, (4, 2)), label=tr("TRAIN-mean persistence", "TRAIN 평균 persistence"))
        breaks = np.flatnonzero(np.diff(time) > .016) + 1
        for j, segment in enumerate(np.split(np.arange(len(time)), breaks)):
            x = time[segment]
            single = "." if len(segment) == 1 else None
            line, = ax.plot(x, pred["TCN_BES"][segment] / 1000, color=BLUE, linewidth=.95, marker=single)
            lower.plot(x, error["TRAIN_mean"][segment], color="#717171", lw=.70, ls=(0, (4, 2)), marker=single)
            lower.plot(x, error["TCN_BES"][segment], color=BLUE, lw=.85, marker=single)
            if j == 0:
                estimate = line
                estimate.set_label(tr("BES-only TCN", "BES 단독 TCN"))
        ax.set_title(f"({'ab'[i]})  KSTAR #{shot}", loc="left", pad=4, fontsize=9, fontweight="bold")
        ax.set(ylabel=r"$T_i$ (keV)", ylim=(-.05, 3.12), yticks=[0, 1, 2, 3])
        lower.set(ylabel=tr("Abs. error\n(keV)", "절대오차\n(keV)"), ylim=(-.03, error_max))
        lower.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        margin = .015 * (time[-1] - time[0])
        lower.set_xlim(time[0] - margin, time[-1] + margin)
        lower.xaxis.set_major_locator(MaxNLocator(nbins=7))
        lower.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(labelbottom=False)
        for axis in (ax, lower):
            axis.tick_params(direction="in", width=.65, length=3, labelsize=8)
            axis.tick_params(which="minor", direction="in", width=.45, length=2)
            for spine in axis.spines.values():
                spine.set_linewidth(.65)
    fig.supxlabel(tr("Discharge time (s)", "방전 시간 (s)"), x=.56, y=.02, fontsize=9)
    fig.legend(handles=(reference, estimate, persistence), loc="upper center", bbox_to_anchor=(.55, 1.0),
               ncol=3, frameon=False, handlelength=2.7)
    save(fig, "baseline_traces", lang)


def group_figure(diffs, tr, lang):
    fig, ax = plt.subplots(figsize=(7.1, 2.45), layout="constrained")
    ax.axhline(0, color=GRAY, linewidth=.9)
    ax.bar(np.arange(1, len(diffs) + 1), diffs, color=np.where(diffs < 0, BLUE, ORANGE), width=.7)
    ax.set(xlabel=tr("Run group in chronological order", "시간순 운전 군집"),
           ylabel=tr("MSE change (%)", "MSE 변화율 (%)"),
           title=tr("BES-only TCN relative to TRAIN-mean persistence", "TRAIN 평균 persistence 대비 BES 단독 TCN"))
    ax.grid(axis="y", alpha=.2)
    save(fig, "baseline_groups", lang)


def parity_figure(truth, predictions, tr, lang):
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.75), layout="constrained", sharex=True, sharey=True)
    hi = np.ceil(max(np.max(v) for v in (truth, *predictions.values())) / 500) * .5
    for ax, key, (en, ko) in zip(axes, ("TCN_BES", "Snapshot", "TRAIN_mean"),
                               (("BES-only TCN", "BES 단독 TCN"), ("Snapshot MLP", "순간값 MLP"),
                                ("TRAIN-mean persistence", "TRAIN 평균 persistence"))):
        density = ax.hexbin(truth / 1000, predictions[key] / 1000, mincnt=1, gridsize=35,
                            extent=(0, hi, 0, hi), norm=LogNorm(vmin=1, vmax=len(truth)),
                            cmap="viridis", linewidths=0)
        ax.plot([0, hi], [0, hi], "--", color=GRAY, linewidth=.9)
        ax.set(xlim=(0, hi), ylim=(0, hi), aspect="equal", title=tr(en, ko),
               xlabel=tr("CES report (keV)", "CES 보고값 (keV)"))
    axes[0].set_ylabel(tr("Prediction (keV)", "예측 (keV)"))
    fig.colorbar(density, ax=axes, label=tr("Frames per bin", "격자당 프레임 수"), shrink=.78)
    save(fig, "baseline_parity", lang)


def support_data():
    folder = ROOT / "data/current/b160_support"
    report = read(folder / "report.json")
    check = read(folder / "checks.json")
    assert check["all_pass"] and check["report_sha256"] == sha(folder / "report.json")
    assert report["pack_sha256"] == sha(folder / "features.npz")
    with np.load(folder / "features.npz") as pack:
        truth, point, distance = (pack[k] for k in ("truth", "point", "distance"))
    keep = np.isfinite(truth) & np.isfinite(point) & np.isfinite(distance)
    assert keep.sum() == report["scored_rows"]
    return distance[keep], abs(point[keep] - truth[keep]), report["support_threshold"]


def support_figure(data, tr, lang):
    distance, error, threshold = data
    fig, ax = plt.subplots(figsize=(7.1, 2.9), layout="constrained")
    density = ax.hexbin(distance, error, bins="log", mincnt=1, gridsize=52,
                        cmap="viridis", linewidths=0)
    ax.axvline(threshold, color=ORANGE, linewidth=1.25, linestyle="--",
               label=tr("TRAIN support threshold", "TRAIN 지지집합 기준"))
    ax.legend(frameon=False)
    ax.set(xlabel=tr("Nearest TRAIN distance", "최근접 TRAIN 거리"),
           ylabel=tr("Absolute error (eV)", "절대오차 (eV)"))
    fig.colorbar(density, ax=ax, label=tr("Frames per bin", "격자당 프레임 수"))
    save(fig, "baseline_support", lang)


def change_figure(data, tr, lang):
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.55), layout="constrained")
    lags = sorted(map(int, data))
    for ax, (metric, en, ko, unit) in zip(axes, (
        ("up", "Upward hit", "상승 적중률", "%"), ("down", "Downward hit", "하락 적중률", "%"),
        ("mae", "Change MAE", "변화량 MAE", "eV"),
    )):
        for model, color, label, marker in (
            ("TCN", BLUE, tr("History TCN", "이력 TCN"), "o"),
            ("TCN_current", GRAY, tr("Current-sensor TCN", "현재 센서 TCN"), "s"),
        ):
            ax.plot(lags, [data[str(k)][metric]["models"][model]["value"] for k in lags],
                    color=color, marker=marker, linewidth=1.5, label=label)
        ax.set(xticks=lags, title=tr(en, ko), xlabel=tr("Lag (ms)", "간격 (ms)"), ylabel=unit)
        ax.grid(alpha=.2)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, ncol=2, loc="outside upper center", frameon=False)
    save(fig, "baseline_change", lang)


def interval_figure(data, tr, lang):
    labels = {
        "constant": ("TCN fixed width", "TCN 고정 폭", (8, -10)),
        "conditional": ("Elapsed time + distance", "시간 + 거리", (0, 9)),
        "neighbour_scale": ("TRAIN neighbours", "TRAIN 이웃", (-9, 8)),
        "sensor_cqr": ("Optical CQR", "광학 CQR", (8, -11)),
        "magnetic_cqr": ("CQR + Mirnov", "CQR + Mirnov", (-8, 9)),
        "persistence": ("Persistence fixed width", "Persistence 고정 폭", (8, -6)),
    }
    fig, ax = plt.subplots(figsize=(7.1, 2.7), layout="constrained")
    ax.axhline(100 * data["nominal"], color=GRAY, linestyle="--", linewidth=.9)
    for key, item in {**data["methods"], "persistence": data["persistence"]}.items():
        en, ko, offset = labels[key]
        x, y = item["mean_width_eV"]["point"], 100 * item["coverage"]["point"]
        ax.scatter(x, y, s=30, color=ORANGE if key == "persistence" else BLUE,
                   marker="D" if key == "persistence" else "o")
        ax.annotate(tr(en, ko), (x, y), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", fontsize=8)
    ax.set(xlabel=tr("Mean interval width (eV)", "평균 예측 구간 폭 (eV)"),
           ylabel=tr("Observed coverage (%)", "실제 포함률 (%)"), xlim=(1280, 1910), ylim=(94.35, 98.65))
    ax.grid(alpha=.17)
    save(fig, "baseline_intervals", lang)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    primary = audited("b155_validation.json", "b155_checks.json")
    extended = read(EVIDENCE / "extended_chronological.json")
    setup = read(HERE / "data/acquisition_setup.json")
    examples, diffs, truth, predictions = trace_data(primary)
    support = support_data()
    font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False,
                         "font.size": 8.5, "axes.titlesize": 10})
    for lang in ("en", "ko"):
        plt.rcParams["font.family"] = "Malgun Gothic" if lang == "ko" else "DejaVu Sans"
        def tr(en, ko):
            return ko if lang == "ko" else en
        geometry_figure(setup, tr, lang)
        trace_figure(examples, tr, lang)
        group_figure(diffs, tr, lang)
        parity_figure(truth, predictions, tr, lang)
        support_figure(support, tr, lang)
        change_figure(extended["change"], tr, lang)
        interval_figure(extended["intervals"], tr, lang)
    print("Plotted bilingual diagnostic and results figures from documented inputs")


if __name__ == "__main__":
    main()
