"""Manuscript and research-tree use of verified rolling-origin prediction readouts."""

import numpy as np

from build_native_bes_figure import verified_report
from build_native_peak_case import NATIVE, OUT as PEAK_FIGURES, RECEIPT as PEAK_RECEIPT
from build_rolling_case_figure import FIGURE, ROOT, RUN, load, sha

SUMMARY = ROOT / "data/maintenance/b185_status_readout/summary.json"
CACHE = ROOT / "data/maintenance/b185_deploy/input"


def read_results():
    if not SUMMARY.is_file() or not (RUN / "checks.json").is_file():
        return None
    case = verified_report(RUN)
    assert sha(FIGURE.with_suffix(".png")) == case["figure_sha256"]
    readout = load(SUMMARY)
    factorial = [x for x in readout["complete"] if x["config"][2:] == [1, "JOINT"]]
    assert len(factorial) == 24 and all(row["rows"] == readout["persistence"]["rows"] for row in factorial)
    lookup = {tuple(row["config"][:2]): row for row in factorial}
    assert len(lookup) == len(factorial)
    ref = readout["persistence"]
    bes, mirnov = (lookup["Attention", name] for name in ("BES", "BES_MC"))
    for name, score in (("TRAIN_mean", ref), ("BES", bes), ("BES_MC", mirnov)):
        assert np.isclose(case["models"][name]["rmse_eV"], score["shot"][str(case["shot"])]["rmse"], atol=1e-10)
    assert min(factorial, key=lambda row: row["rmse"])["config"] == mirnov["config"]
    path = CACHE / "cache.npz"
    assert sha(path) == load(CACHE / "cache_receipt.json")["cache_sha256"]
    with np.load(path, allow_pickle=False) as data:
        counts = {int(shot): int((np.isfinite(data[shot][:, 2]) &
                                  (data[shot][:, -3:] > 0).all(axis=1)).sum())
                  for shot in data.files}
    tests = sorted(map(int, mirnov["shot"]))
    folds = []
    for test in tests:
        earlier = [n for shot, n in counts.items() if shot < test]
        assert counts[test] == mirnov["shot"][str(test)]["n"]
        folds.append((test, len(earlier), sum(earlier), counts[test]))
    assert sum(x[3] for x in folds) == mirnov["rows"]
    return {"case": case, "ref": ref, "bes": bes, "mirnov": mirnov, "folds": folds, "shots": len(counts),
            "ecei": lookup["Attention", "BES_ECEI"], "all_sensors": lookup["Attention", "BES_ECEI_MC"]}


def peak_case():
    case = load(PEAK_RECEIPT)
    assert sha(NATIVE / "report.json") == case["attribution_report_sha256"]
    for name, digest in case["images"].items():
        assert sha(PEAK_FIGURES / name) == digest
    return case


def sources():
    return [SUMMARY, RUN / "report.json", RUN / "checks.json", CACHE / "cache_receipt.json",
            FIGURE.with_suffix(".pdf"), FIGURE.with_name("shot_32027_en.pdf"), PEAK_RECEIPT,
            *(PEAK_FIGURES / name for name in peak_case()["images"] if name.endswith(".pdf"))]


def tokens(table):
    study = read_results()
    if study is None:
        raise FileNotFoundError("The updated manuscript requires the verified B185 readout and #32027 case")
    cases, ref, bes, model = (study[key] for key in ("case", "ref", "bes", "mirnov"))
    fields = dict(rows=f'{model["rows"]:,}', total=study["shots"], n=len(study["folds"]),
                  a=f'{ref["rmse"]:.1f}', b=f'{bes["rmse"]:.1f}', c=f'{model["rmse"]:.1f}',
                  delta=f'{100 * (1 - (model["rmse"] / ref["rmse"])**2):.1f}',
                  case=cases["shot"], case_rows=cases["rows"],
                  fold_table=table(("Evaluation shot", "Training shots", "Training frames", "Evaluation frames"),
                                   [(f"#{s}", str(n), f"{train:,}", f"{test:,}") for s, n, train, test in study["folds"]]),
                  fold_table_ko=table(("평가 방전", "학습 방전 수", "학습 프레임", "평가 프레임"),
                                      [(f"#{s}", str(n), f"{train:,}", f"{test:,}") for s, n, train, test in study["folds"]]))
    for i, key in enumerate(("TRAIN_mean", "BES", "BES_MC")):
        fields[f"shot_rmse_{i}"] = f'{cases["models"][key]["rmse_eV"]:.1f}'
    for lag in ("10", "30"):
        for tag, record in (("ref", ref), ("bes", bes), ("model", model)):
            metrics = record["changes"][lag]
            fields[f"{tag}{lag}"] = f'{metrics["mae"]:.1f}'
    fields["ecei"] = f'{study["ecei"]["rmse"]:.1f}'
    fields["all_sensors"] = f'{study["all_sensors"]["rmse"]:.1f}'
    case = peak_case()
    for tag, record in (("ref", ref), ("model", model)):
        shot_score = record["shot"][str(case["shot"])]
        fields[f"local_rmse_{tag}"] = f'{shot_score["rmse"]:.1f}'
        fields[f"local_mae_{tag}"] = f'{shot_score["10"]["mae"]:.1f}'
    fields["peak_rows"] = f'{case["attribution_rows"]:,}'
    fields["bes_rate"] = f'{case["rate_hz"] / 1000:.0f}'
    fields.update({key.lower(): f"{value:.1f}" for key, value in case["attribution_rmse_eV"].items()})
    for i, event in enumerate(case["events"], start=1):
        fields.update({f"time{i}": f'{event["query_s"]:.3f}', f"age{i}": f'{event["peak_age_ms"]:.2f}',
                       f"end{i}": f'{100 * event["end_over_peak"]:.0f}',
                       f"actual{i}": f'{event["ces_change_eV"]:.0f}',
                       f"pred{i}": f'{event["attention_change_eV"]:.0f}'})
    return {key: value.format(**fields).strip() for key, value in (
        ("ROLL_ABS_EN", ABS_EN), ("ROLL_ABS_KO", ABS_KO),
        ("ROLL_RESULTS_EN", RESULTS_EN), ("ROLL_RESULTS_KO", RESULTS_KO))}


ABS_EN = """
In the native-rate subset, Attention with 1 ms BES and Mirnov summaries had an RMSE of {c} eV across {rows} scored frames from {n} later discharges, versus {a} eV for the training-mean reference and {b} eV for BES-only Attention. Its 10 ms change MAE was {model10} eV versus {ref10} eV for a zero-change reference.
"""
ABS_KO = """
고속 원자료가 있는 후기 방전 {n}개의 {rows}개 프레임에서 1 ms BES·Mirnov 요약을 쓴 Attention의 RMSE는 {c} eV였다. 학습 평균 기준은 {a} eV, BES 단독 Attention은 {b} eV였다. 10 ms 변화량 MAE는 BES+Mirnov Attention {model10} eV, 변화량 0 기준 {ref10} eV였다.
"""
RESULTS_EN = """
The native-rate subset comprises {total} discharges. We evaluated each of the {n} later discharges using a separate model trained on the preceding discharges. The inputs summarize BES and Mirnov in 1 ms bins within a trailing 10 ms window. BES summaries include peak timing and intensity evolution; Mirnov summaries use the root mean square signal within each bin. All models predict on the 10 ms CES grid. The Attention estimator uses a causal history of sensor windows, with a point MSE and weighted signed-change loss at 10 and 30 ms. Its comparison with BES-only Attention keeps the architecture, training schedule and scored frames common. We average the three seed predictions within each held-out discharge before computing pooled errors.

**Training and evaluation counts for the native-rate subset.**

{fold_table}

The BES+Mirnov Attention achieved an RMSE of {c} eV across all {rows} test frames, compared with {b} eV for BES-only Attention and {a} eV for the fold-specific training mean. The latter comparison corresponds to a {delta}% reduction in pooled MSE. The held-out discharge in figure 2 illustrates this pattern. Its RMSE was {shot_rmse_0} eV for the training mean, {shot_rmse_1} eV with BES and {shot_rmse_2} eV with BES+Mirnov.

![Held-out #32027 estimates and absolute errors](../../data/current/figures/b185_rolling/shot_32027_en.pdf)

**Figure 2.** Held-out discharge #{case} ({case_rows} scored frames). The upper panel compares CES reports and the three point estimates. The lower panel gives absolute errors. This discharge was chosen to illustrate a large observed change in level error.

Under the same Attention setup, BES+ECEI and BES+ECEI+Mirnov gave RMSEs of {ecei} and {all_sensors} eV, respectively. The 10 ms change MAEs were {model10} eV for BES+Mirnov, {bes10} eV for BES and {ref10} eV for zero change. At 30 ms these were {model30}, {bes30} and {ref30} eV.

Discharge #32097 illustrates a failure to track rapid changes (figure 3). Across the discharge, BES+Mirnov Attention had a level RMSE of {local_rmse_model} eV versus {local_rmse_ref} eV for the training mean. Its 10 ms change MAE was {local_mae_model} eV versus {local_mae_ref} eV for predicting zero change. At {time1} s the BES peak preceded the CES grid time by {age1} ms, and {end1}% of the peak excursion remained in the final causal sample. The reported temperature increased by {actual1} eV and Attention estimated an increase of {pred1} eV. At {time2} s the peak preceded the grid point by {age2} ms and the final sample retained {end2}% of the excursion. The CES report increased by {actual2} eV and Attention by {pred2} eV. This local comparison illustrates how a snapshot can miss a transient and how large temperature errors can persist with high-rate inputs. Identifying the transient as an ELM would require independent event timing.

![Temperature, error and native BES at two times in discharge 32097](../../data/current/figures/b185_rolling/shot_32097_native_en.pdf)

**Figure 3.** KSTAR discharge #32097. (a) CES reports, Attention estimates and their absolute errors. (b,c) The {bes_rate} kHz BES signal averaged across nine channels within the preceding 10 ms, relative to the mean of the initial millisecond. The markers identify the peak and final causal sample. The two times were chosen for illustration.

In a separate matched TCN comparison on {peak_rows} frames from three reused evaluation discharges, the snapshot RMSE was {snap} eV. Adding the native BES window mean, peak amplitude, peak time, or both peak descriptors gave {window_mean}, {max_only}, {time_only}, and {peak} eV, respectively. The point estimates motivate retaining peak timing for temperature-level estimation.
"""
RESULTS_KO = """
고속 원자료가 있는 {total}개 방전 중 후기 {n}개를 각각 분리하고, 해당 방전보다 앞선 자료로만 모델을 학습했다. 직전 10 ms 창의 BES와 Mirnov를 1 ms 구간으로 요약했다. BES 요약은 피크 시각과 세기 변화를 사용하고 Mirnov는 각 구간 신호의 제곱평균제곱근을 사용한다. 모든 모델은 CES의 10 ms 격자에서 온도를 출력한다. Attention은 인과 센서 이력을 받고 점오차 MSE와 10·30 ms 부호 있는 변화량 손실로 학습했다. BES 단독 Attention과 비교할 때는 구조·학습 일정·채점 프레임을 일치시켰다. 방전마다 세 seed의 예측을 평균한 뒤 전체 오차를 계산했다.

**고속 원자료 평가의 학습·채점 수.**

{fold_table_ko}

평가 {rows}개 프레임에서 BES+Mirnov Attention의 RMSE는 {c} eV, BES 단독 Attention은 {b} eV, 각 분할의 학습 평균 기준은 {a} eV였다. 학습 평균 대비 전체 MSE가 {delta}% 감소했다. 그림 2의 방전에서 RMSE는 학습 평균 {shot_rmse_0} eV, BES 단독 {shot_rmse_1} eV, BES+Mirnov {shot_rmse_2} eV였다.

![후기 방전 #32027의 온도 예측과 절대오차](../../data/current/figures/b185_rolling/shot_32027_ko.pdf)

**그림 2.** 평가 방전 #{case}의 채점 프레임 {case_rows}개. 위 패널은 CES 보고값과 모델 예측, 아래 패널은 절대오차다. 온도 수준 오차가 크게 줄어든 방전을 사례로 골랐다.

같은 Attention 설정에서 BES+ECEI와 BES+ECEI+Mirnov의 RMSE는 각각 {ecei}, {all_sensors} eV였다. 10 ms 변화량 MAE는 BES+Mirnov {model10} eV, BES 단독 {bes10} eV, 변화량 0 기준 {ref10} eV였다. 30 ms에서는 각각 {model30}, {bes30}, {ref30} eV였다.

#32097은 빠른 온도 변화 추적에 실패한 사례다(그림 3). 방전 전체의 온도 RMSE는 BES+Mirnov Attention {local_rmse_model} eV, 학습 평균 {local_rmse_ref} eV였다. 10 ms 변화량 MAE는 Attention {local_mae_model} eV, 변화량 0 기준 {local_mae_ref} eV였다. {time1}초에는 CES 채점 시각 {age1} ms 전에 BES 피크가 나타났고 마지막 인과 표본에도 피크 상승분의 {end1}%가 남았다. CES 보고값은 {actual1} eV 상승했고 Attention은 {pred1} eV 상승을 추정했다. {time2}초에는 채점보다 {age2} ms 앞서 피크가 나타났고 마지막 표본에는 상승분의 {end2}%가 남았다. CES 보고값과 Attention의 상승은 각각 {actual2}, {pred2} eV였다. 이 사례는 순간 표본에서 과도 신호가 약해질 수 있고, 고속 입력을 사용해도 큰 온도 오차가 남을 수 있음을 보여준다. ELM으로 식별하려면 독립적인 사건 시각 자료가 필요하다.

![방전 32097의 온도와 절대오차, 두 시점의 고속 BES 파형](../../data/current/figures/b185_rolling/shot_32097_native_ko.pdf)

**그림 3.** KSTAR 방전 #32097. (a) CES 보고값과 Attention 예측 및 절대오차. (b,c) 직전 10 ms의 {bes_rate} kHz BES 9채널 평균에서 창의 첫 1 ms 평균을 뺀 파형. 피크와 마지막 인과 표본을 표시했다. 두 시점은 설명용으로 선정했다.

별도의 동일 TCN 대조에서 평가에 재사용된 세 방전의 {peak_rows}개 프레임을 비교했다. 스냅샷 RMSE는 {snap} eV였다. 고속 BES의 창 평균, 피크 크기, 피크 시각, 크기·시각을 각각 추가했을 때 RMSE는 {window_mean}, {max_only}, {time_only}, {peak} eV였다. 이 점추정은 온도 수준 추정에서 피크 시각을 보존할 근거를 제공한다.
"""
