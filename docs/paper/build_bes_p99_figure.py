"""Render and summarize the audited 99%-target native BES comparison."""

import hashlib
from pathlib import Path

from build_native_bes_figure import PHYSICAL, ROOT, verified_report

P99 = PHYSICAL.parent / "b175_native_bes_p99"
FIGURE_DIR = ROOT / "data/current/figures/b175_native_bes_p99"


def sources():
    return [Path(__file__), P99 / "report.json", P99 / "checks.json",
            *(FIGURE_DIR / f"intervals_{lang}.pdf" for lang in ("en", "ko"))]


def tokens():
    keys = ("ROWS", "SHOTS", "BASE_TAIL", "PEAK_TAIL", "BASE_CHANGE", "PEAK_CHANGE",
            "BASE_WIDTH", "PEAK_WIDTH", "BASE_COVERAGE", "PEAK_COVERAGE",
            "BASE_MATCHED", "PEAK_MATCHED")
    if not P99.is_dir():
        return {"BES_P99_EN": "", "BES_P99_KO": ""}
    audit = verified_report(P99)
    base, peak = (audit["models"][arm] for arm in ("TRAIN_mean", "PEAK"))
    observed = [row["val_fitted_intervals"]["asymmetric"]["test"] for row in (base, peak)]
    matched = [row["test_only_matched_intervals"]["asymmetric"] for row in (base, peak)]
    args = [f'{audit["rows"]["test"]:,}', len(base["level_by_shot"]),
            *(f'{row["level"]["p99_eV"]:,.0f}' for row in (base, peak)),
            *(f'{row["change10"]["p99_eV"]:,.0f}' for row in (base, peak)),
            *(f'{row["mean_width_eV"]:,.0f}' for row in observed),
            *(f'{row["coverage"]:.2%}' for row in observed),
            *(f'{row["mean_width_eV"]:,.0f}' for row in matched)]
    fields = dict(zip(keys, args, strict=True))
    for path in sources()[-2:]:
        if not path.is_file():
            raise FileNotFoundError("Render B175 with py docs/paper/build_bes_p99_figure.py")
    return {
        f"BES_P99_{lang.upper()}": body.format(**fields)
        for lang, body in (("en", EN), ("ko", KO))
    }


EN = """### 3.8. Large errors with native-rate BES peak features

We supplied the per-channel BES maximum and its time within each trailing 10 ms window to a TCN. This comparison uses {ROWS} scored frames from {SHOTS} reused evaluation discharges with native-rate BES. The empirical 99th percentile of absolute temperature error was {PEAK_TAIL} eV for the TCN and {BASE_TAIL} eV for the fixed training-mean reference. At 10 ms, the corresponding change-error percentiles were {PEAK_CHANGE} eV for the TCN and {BASE_CHANGE} eV for the zero-change reference.

![Prediction intervals for native-rate BES and the temperature reference](../../data/current/figures/b175_native_bes_p99/intervals_en.pdf)

**Figure 6.** Non-negative prediction intervals fitted on separate calibration discharges with a 99% target. Points are the CES reports at scored frames and curves are point estimates. The peak-feature TCN interval had a mean width of {PEAK_WIDTH} eV and covered {PEAK_COVERAGE} of evaluation frames. The training-mean interval had a mean width of {BASE_WIDTH} eV and covered {BASE_COVERAGE}. Lines break across gaps in scored frames.

At a matched 99% empirical coverage on the evaluation rows, the corresponding asymmetric widths were {PEAK_MATCHED} and {BASE_MATCHED} eV. Those widths are a post hoc comparison. Calibration must be verified on independent discharges before the reduction can support an operating claim.
"""

KO = """### 3.8. 고속 BES 피크 정보를 사용한 큰 오차 비교

직전 10 ms 창에서 BES 채널별 최대값과 그 발생 시각을 TCN에 입력했다. 고속 BES가 있는 재사용 평가 방전 {SHOTS}개의 채점 프레임 {ROWS}개를 비교했다. 온도 절대오차의 99번째 백분위수는 TCN {PEAK_TAIL} eV, 학습 평균 고정 기준 {BASE_TAIL} eV였다. 10 ms 변화량 절대오차의 99번째 백분위수는 TCN {PEAK_CHANGE} eV, 변화량 0 기준 {BASE_CHANGE} eV였다.

![고속 BES TCN과 학습 평균 기준의 예측구간](../../data/current/figures/b175_native_bes_p99/intervals_ko.pdf)

**그림 6.** 별도 보정 방전에서 99% 포함률을 목표로 구한 비음수 예측구간. 점은 채점 프레임의 CES 보고값이고 곡선은 점예측이다. 피크 정보를 쓴 TCN의 평균 구간 폭은 {PEAK_WIDTH} eV, 실제 포함률은 {PEAK_COVERAGE}였다. 학습 평균 기준은 평균 폭 {BASE_WIDTH} eV, 포함률 {BASE_COVERAGE}였다. 채점 프레임 사이에 공백이 있으면 선을 끊어 표시했다.

평가 프레임의 실제 포함률을 99%로 맞춘 사후 비교에서 비대칭 구간 평균 폭은 TCN {PEAK_MATCHED} eV, 학습 평균 기준 {BASE_MATCHED} eV였다. 실제 운용에서 같은 폭 감소를 적용하려면 독립 방전의 보정 검증이 필요하다.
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
