"""Render and summarize the audited 99%-target native BES comparison."""

import hashlib
from pathlib import Path

from build_native_bes_figure import PHYSICAL, ROOT, verified_report

P99 = PHYSICAL.parent / "b175_native_bes_p99"
FIGURE_DIR = ROOT / "data/current/figures/b175_native_bes_p99"


def sources():
    return [Path(__file__), P99 / "report.json", P99 / "checks.json"]


def tokens():
    keys = ("ROWS", "SHOTS", "BASE_TAIL", "SNAP_TAIL", "PEAK_TAIL", "BASE_CHANGE", "PEAK_CHANGE")
    if not P99.is_dir():
        return {"BES_P99_EN": "", "BES_P99_KO": ""}
    audit = verified_report(P99)
    base, snap, peak = (audit["models"][arm] for arm in ("TRAIN_mean", "SNAP", "PEAK"))
    args = [f'{audit["rows"]["test"]:,}', len(base["level_by_shot"]),
            *(f'{row["level"]["p99_eV"]:,.0f}' for row in (base, snap, peak)),
            *(f'{row["change10"]["p99_eV"]:,.0f}' for row in (base, peak))]
    fields = dict(zip(keys, args, strict=True))
    return {
        f"BES_P99_{lang.upper()}": body.format(**fields)
        for lang, body in (("en", EN), ("ko", KO))
    }


EN = """### 3.8. Large errors with native-rate BES peak features

We supplied the per-channel BES maximum and its time within each trailing 10 ms window to a TCN. This exploratory comparison uses {ROWS} scored frames from {SHOTS} reused evaluation discharges with native-rate BES. The empirical 99th percentile of absolute temperature error was {PEAK_TAIL} eV for the peak-feature TCN, {SNAP_TAIL} eV for the snapshot TCN and {BASE_TAIL} eV for the fixed training-mean reference. At 10 ms, the corresponding change-error percentiles were {PEAK_CHANGE} eV for the peak-feature TCN and {BASE_CHANGE} eV for the zero-change reference.
"""

KO = """### 3.8. 고속 BES 피크 정보를 사용한 큰 오차 비교

직전 10 ms 창에서 BES 채널별 최대값과 그 발생 시각을 TCN에 입력했다. 고속 BES가 있는 재사용 평가 방전 {SHOTS}개의 채점 프레임 {ROWS}개를 탐색적으로 비교했다. 온도 절대오차의 99번째 백분위수는 피크 TCN {PEAK_TAIL} eV, 스냅샷 TCN {SNAP_TAIL} eV, 학습 평균 고정 기준 {BASE_TAIL} eV였다. 10 ms 변화량 절대오차의 99번째 백분위수는 피크 TCN {PEAK_CHANGE} eV, 변화량 0 기준 {BASE_CHANGE} eV였다.
"""


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    audit = verified_report(P99)
    archive = PHYSICAL / "test_predictions.npz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != audit["b174_prediction_sha256"]:
        raise ValueError("B175 prediction archive hash mismatch")
    with np.load(archive, allow_pickle=False) as data:
        _, shot_ids, time, truth, _, _ = data["support"].T
        estimates = {name: data[f"{name}_estimate"] for name in ("TRAIN_mean", "PEAK")}
    top = max(truth.max(), *(estimate.max() + audit["models"][name]["val_fitted_intervals"]
              ["asymmetric"]["offsets_eV"][1] for name, estimate in estimates.items())) / 1000 + .08
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "ko"):
        korean = lang == "ko"
        plt.rcParams.update({"font.family": "Malgun Gothic" if korean else "DejaVu Sans",
                             "font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
                             "axes.spines.right": False})
        shots = np.unique(shot_ids)
        fig, axes = plt.subplots(len(shots), 2, figsize=(8.0, 5.0), sharey=True, layout="constrained")
        for col, (arm, estimate) in enumerate(estimates.items()):
            result = audit["models"][arm]["val_fitted_intervals"]["asymmetric"]
            lower, upper = (np.maximum(estimate + q, 0) for q in result["offsets_eV"])
            names = ("학습 평균 기준", "피크 크기·시각 TCN") if korean else ("Training-mean reference", "Peak-size and timing TCN")
            color = ("#667782", "#00669b")[col]
            for row, shot in enumerate(shots):
                ax = axes[row, col]
                ix = np.flatnonzero(shot_ids == shot)
                elapsed = time - time[ix[0]]
                edges = np.flatnonzero(np.diff(elapsed[ix]) > .015) + 1
                for block in np.split(ix, edges):
                    ax.fill_between(elapsed[block], lower[block] / 1000, upper[block] / 1000, color=color, alpha=.19)
                    ax.plot(elapsed[block], estimate[block] / 1000, lw=1.15, color=color)
                ax.scatter(elapsed[ix], truth[ix] / 1000, s=4, color="#252e35", alpha=.64, linewidths=0, zorder=3)
                p = result["test"]["coverage_by_shot"][str(int(shot))]
                panel = chr(ord("a") + row * 2 + col)
                ax.set_title(f"({panel})  #{int(shot)}  ·  {p:.1%}", loc="left", fontsize=8.5)
                ax.set(xlim=(-.02, elapsed[ix[-1]] + .02), ylim=(0, top))
                ax.grid(axis="y", color="#dee4e8", lw=.55)
                ax.set_axisbelow(True)
            axes[0, col].annotate(names[col], (.5, 1.34), xycoords="axes fraction", ha="center", weight="bold")
        fig.supylabel(r"$T_i$ (keV)")
        fig.supxlabel("첫 채점 프레임 이후 시간 (s)" if korean else "Time since first scored frame (s)")
        fig.savefig(FIGURE_DIR / f"intervals_{lang}.pdf")
        fig.savefig(FIGURE_DIR / f"intervals_{lang}.png", dpi=200)
        plt.close(fig)
    print("B175 figures generated")


if __name__ == "__main__":
    main()
