"""Plot the verified outcome-selected rise illustration when a case qualifies."""

import matplotlib
import numpy as np

from build_native_bes_figure import ROOT, verified_report

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = ROOT / "data/current/b184_rise_case"
FIGURE = ROOT / "data/current/figures/b184_rise_case/rise_case_ko"


def main():
    case = verified_report(RUN)["chosen"]
    if case is None:
        print("B184: no waveform meets the registered criteria")
        return
    t = np.asarray(case["time"])
    y = np.asarray(case["truth"]) / 1000
    threshold = case["threshold_eV"] / 1000
    observed_delta = y[3:] - y[:-3]
    predicted = np.asarray(case["prediction"]) / 1000
    titles = {"TRAIN_mean": "학습 평균 기준", "SNAP": "기존 스냅샷 TCN"}
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (trace, change) = plt.subplots(2, 1, figsize=(8.4, 4.5), sharex=True,
                                       height_ratios=(1.5, 1), layout="constrained")
    for (name, ref), color in zip(case["references"].items(),
                                 ("#896437", "#758390", "#785b98"), strict=False):
        ref = np.asarray(ref) / 1000
        trace.plot(t, ref, "--", lw=1.1, color=color, label=titles.get(name, name))
        change.plot(t[3:], ref[3:] - ref[:-3], "--", lw=1, color=color)
    trace.plot(t, y, ".-", lw=.9, ms=4, color="#252e35", label="CES 보고값")
    name = case["model"].split("/", 1)[1].replace("_", " + ", 1)
    trace.plot(t, predicted, lw=1.45, color="#006ea8", label=name)
    change.plot(t[3:], observed_delta, ".-", lw=.9, ms=4, color="#252e35")
    change.plot(t[3:], predicted[3:] - predicted[:-3], lw=1.45, color="#006ea8")
    change.axhline(threshold, lw=1, ls=":", color="#916149", label="급상승 판정 기준")
    trace.legend(loc="best", fontsize=8, frameon=False, ncol=2)
    change.legend(loc="best", fontsize=8, frameon=False)
    trace.set_title(f"KSTAR #{case['shot']}   |   관측 30 ms 상승 쌍 {case['rise_pairs']}개 중 {case['captured']}개 포착",
                    loc="left")
    trace.set(ylabel=r"$T_i$ (keV)")
    change.set(xlabel="방전 시간 (s)", ylabel="30 ms 변화량 (keV)")
    for axis in (trace, change):
        axis.grid(axis="y", color="#dde4e9", lw=.65)
        axis.set_axisbelow(True)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=210)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    plt.close(fig)
    print("B184 rise waveform rendered")


if __name__ == "__main__":
    main()
