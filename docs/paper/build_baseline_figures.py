"""Plot audited held-out metrics and an explicitly selected display of frozen traces."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = HERE / "evidence"
OUT = ROOT / "data/current/figures/paper_baselines"
BLUE, GRAY, GREEN, ORANGE = "#1763a6", "#728194", "#087a67", "#b85023"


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


def metric_figure(primary, current, claims, tr, lang):
    metrics = {**primary["metrics"], **current["metrics"]}
    specs = [
        ("TCN_BES", "BES-only TCN", "BES 단독 TCN"),
        ("fixed_TCN_Mixer", "Fixed TCN + Mixer", "고정 TCN + Mixer"),
        ("LSTM", "LSTM", "LSTM"),
        ("Mixer", "Mixer", "Mixer"),
        ("TCN", "BES/ECEI history TCN", "BES/ECEI 이력 TCN"),
        ("Snapshot", "Snapshot MLP", "순간값 MLP"),
        ("TRAIN_mean", "TRAIN-mean persistence", "TRAIN 평균 persistence"),
        ("TCN_current", "Current-sensor TCN", "현재 센서 TCN"),
        ("TCN_ECEI", "ECEI-only TCN", "ECEI 단독 TCN"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.05), layout="constrained")
    ax = axes[0]
    for i, (key, en, ko) in enumerate(specs):
        item = metrics[key]
        point = item["RMSE_eV"]
        color = BLUE if key == "TCN_BES" else GRAY
        ax.hlines(i, *item["RMSE_ci95"], color=color, linewidth=1.5)
        ax.scatter(point, i, c=color, s=22, zorder=3)
    ax.set_yticks(range(len(specs)), [tr(en, ko) for _, en, ko in specs])
    ax.invert_yaxis()
    ax.set(xlabel="RMSE (eV)", title=tr("(a) Identical scored frames", "(a) 동일 채점 행의 오차"))
    ax.grid(axis="x", alpha=.23)
    ax = axes[1]
    persistence = claims["cells"]["all"]["contrasts"]
    pairs = [
        (persistence["TCN_BES_vs_TRAIN_mean"], "BES TCN / persistence", "BES TCN / persistence"),
        (current["contrasts"]["TCN_vs_TCN_current"], "History / current TCN", "이력 / 현재값 TCN"),
        (primary["contrasts"]["TCN_vs_Snapshot"], "History TCN / snapshot", "이력 TCN / 순간값 MLP"),
        (primary["contrasts"]["TCN_vs_LSTM"], "History TCN / LSTM", "이력 TCN / LSTM"),
    ]
    ax.axvline(0, color=GRAY, linewidth=.85, linestyle="--")
    for i, (item, en, ko) in enumerate(pairs):
        color = BLUE if item["excludes_zero"] else GRAY
        ax.hlines(i, *item["ci95"], color=color, linewidth=1.6)
        ax.scatter(item["MSE_change_percent"], i, color=color, s=24, zorder=3)
    ax.set_yticks(range(len(pairs)), [tr(en, ko) for _, en, ko in pairs])
    ax.invert_yaxis()
    ax.set(xlabel=tr("Paired MSE change (%)", "대응 MSE 변화율 (%)"),
           title=tr("(b) Candidate / reference", "(b) 후보 / 비교군"))
    ax.grid(axis="x", alpha=.23)
    save(fig, "baseline_metrics", lang)


def trace_data(primary, current):
    base = ROOT / "data/maintenance/local_162_163/base"
    grid_path = ROOT / "data/maintenance/b159_local_runtime/inputs/.b73/grid.npz"
    current_path = ROOT / "data/maintenance/b165_change/predictions.npz"
    files = {base / "TEST_support.npz": primary["support_sha256"],
             base / "TEST_predictions.npz": primary["prediction_sha256"],
             current_path: current["prediction_sha256"],
             grid_path: primary["protocol"]["grid_sha256"]}
    for path, expected in files.items():
        assert sha(path) == expected, path
    with np.load(base / "TEST_support.npz") as support, np.load(grid_path) as grid:
        row, truth, group, shots = (support[k] for k in ("gi", "truth", "group", "file"))
        assert np.array_equal(grid["fidx"][row], shots)
        assert np.array_equal(grid["ti"][row], truth)
        time = grid["time"][row]
    with np.load(base / "TEST_predictions.npz") as pred:
        predictions = {k: pred[k] for k in ("TCN_BES", "Snapshot", "TCN", "TRAIN_mean")}
    with np.load(current_path) as pred:
        predictions["TCN_current"] = pred["TCN_current"]
    assert len(truth) == primary["rows"]
    assert all(v.shape == truth.shape and np.isfinite(v).all() for v in predictions.values())
    diffs = {int(k): 100 * (v["MSE_eV2"]["TCN_BES"] / v["MSE_eV2"]["TRAIN_mean"] - 1)
             for k, v in primary["per_cluster"].items()}
    assert set(diffs) == set(group)
    order = sorted(diffs, key=lambda g: (diffs[g], g))
    examples = []
    for q in (.15, .5, .85):
        g = order[round(q * (len(order) - 1))]
        in_group = group == g
        choices, counts = np.unique(shots[in_group], return_counts=True)
        selected = in_group & (shots == choices[np.argmax(counts)])
        examples.append((time[selected], truth[selected],
                         {k: v[selected] for k, v in predictions.items()}))
    return examples, np.array([diffs[g] for g in sorted(diffs)]), truth, predictions


def trace_figure(examples, tr, lang):
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 5.4), layout="constrained", sharey=True)
    labels = [
        ("(a) Lower group contrast", "(a) 오차 감소가 큰 군집"),
        ("(b) Median group contrast", "(b) 변화율이 중간인 군집"),
        ("(c) Higher group contrast", "(c) 감소가 작거나 오차가 늘어난 군집"),
    ]
    for ax, (time, truth, pred), (en, ko) in zip(axes, examples, labels):
        assert np.all(np.diff(time) > 0)
        time = time - time[0]
        ax.axhline(pred["TRAIN_mean"][0] / 1000, color="#7b6993", linewidth=1.3,
                   linestyle=":", label=tr("TRAIN-mean persistence", "TRAIN 평균 persistence"))
        ax.scatter(time, truth / 1000, color="#232b34", s=6, linewidths=0,
                   alpha=.75, label=tr("CES report", "CES 보고값"), zorder=3)
        for key, color, label, style in (
            ("TCN", GREEN, tr("BES/ECEI history TCN", "BES/ECEI 이력 TCN"), "-."),
            ("TCN_current", ORANGE, tr("Current-sensor TCN", "현재 센서 TCN"), "--"),
            ("TCN_BES", BLUE, tr("BES-only TCN", "BES 단독 TCN"), "-"),
        ):
            values = pred[key] / 1000
            for j, segment in enumerate(np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > .016) + 1)):
                ax.plot(time[segment], values[segment], style, color=color, linewidth=1.25,
                        marker="." if len(segment) == 1 else None, label=label if j == 0 else None)
        ax.set(title=tr(en, ko), ylabel="$T_i$ (keV)")
        ax.set_xlim(left=0)
        ax.grid(alpha=.18)
    axes[-1].set_xlabel(tr("Time since first scored frame (s)", "첫 채점 프레임 이후 시간 (s)"))
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncol=3, frameon=False)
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
    current = audited("b156_current_tcn.json", "b156_checks.json")
    claims = audited("b157_claims.json", "b157_checks.json")
    assert current["support_sha256"] == primary["support_sha256"]
    extended = read(EVIDENCE / "extended_chronological.json")
    examples, diffs, truth, predictions = trace_data(primary, current)
    support = support_data()
    font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False,
                         "font.size": 8.5, "axes.titlesize": 10})
    for lang in ("en", "ko"):
        plt.rcParams["font.family"] = "Malgun Gothic" if lang == "ko" else "DejaVu Sans"
        def tr(en, ko):
            return ko if lang == "ko" else en
        metric_figure(primary, current, claims, tr, lang)
        trace_figure(examples, tr, lang)
        group_figure(diffs, tr, lang)
        parity_figure(truth, predictions, tr, lang)
        support_figure(support, tr, lang)
        change_figure(extended["change"], tr, lang)
        interval_figure(extended["intervals"], tr, lang)
    print("Plotted seven bilingual figures from verified reports and frozen traces")


if __name__ == "__main__":
    main()
