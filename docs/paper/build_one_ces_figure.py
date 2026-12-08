"""Plot the verified one-CES replay's temporal and discharge effects."""

import matplotlib
import numpy as np

from build_native_bes_figure import ROOT, verified_report

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = ROOT / "data/current/b186_one_ces_replay"
OUT = ROOT / "data/current/figures/b186_one_ces_replay"


def main():
    report = verified_report(RUN)
    replay = report["replays"][report["primary_anchor"]]
    variants = replay["models"][report["primary"]]["variants"]
    zero = variants["zero"]["levels"]
    anchored = variants[report["primary_variant"]]["levels"]
    bins = [("0–0.1", "elapsed_0_0.1"), ("0.1–0.5", "elapsed_0.1_0.5"),
            ("0.5–1", "elapsed_0.5_1"), ("1–3", "elapsed_1_3"), ("3+", "elapsed_3_inf")]
    shots = [(f"#{name}", f"shot_{name}") for name in replay["anchors"]]
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1), layout="constrained", width_ratios=(1.55, 1))
    for ax, items, axis_title in zip(axes, (bins, shots), ("첫 CES 이후 경과 (s)", "평가 방전"), strict=True):
        where = np.arange(len(items))
        before = [zero[key]["rmse_eV"] for _, key in items]
        after = [anchored[key]["rmse_eV"] for _, key in items]
        ax.bar(where - .19, before, width=.36, color="#7e8b94", label="Zero-CES")
        ax.bar(where + .19, after, width=.36, color="#006e9f", label="One-CES · 0.5 s 감쇠")
        ax.set_xticks(where, [f'{label}\n({zero[key]["rows"]}행)' for label, key in items])
        ax.set(xlabel=axis_title, ylabel="온도 RMSE (eV)",
               ylim=(0, 1.18 * max(before + after)))
        ax.grid(axis="y", color="#e2e8ec", lw=.65)
        ax.set_axisbelow(True)
    axes[0].legend(ncol=2, loc="upper left", frameon=False, fontsize=8.2)
    fig.suptitle("첫 CES 한 점의 효과 · 같은 BES TCN과 같은 채점 행")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "one_ces_elapsed.png", dpi=205)
    fig.savefig(OUT / "one_ces_elapsed.pdf")
    plt.close(fig)
    print("B186 figure generated")


if __name__ == "__main__":
    main()
