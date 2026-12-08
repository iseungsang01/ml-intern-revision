"""Manuscript and research-tree use of verified rolling-origin prediction readouts."""

import csv
import numpy as np

from build_native_bes_figure import verified_report
from build_native_peak_case import FIXED, LEVEL_RECEIPT, NATIVE, OUT as PEAK_FIGURES, RECEIPT as PEAK_RECEIPT, TCN_RECEIPT, TRAIN_CACHES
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


def peak_case(receipt=PEAK_RECEIPT):
    case = load(receipt)
    assert sha(NATIVE / "report.json") == case["attribution_report_sha256"]
    for name, digest in case["images"].items():
        assert sha(PEAK_FIGURES / name) == digest
    return case


SPLIT = ROOT / "data/current/b170_native_bes/input_receipt.json"
BEAM = ROOT / "data/raw/nbi"


def native_beam_ranges(splits, expected_rows):
    path = CACHE / "cache.npz"
    assert sha(path) == load(CACHE / "cache_receipt.json")["cache_sha256"]
    ranges = {}
    with np.load(path, allow_pickle=False) as data:
        for phase, shots in splits.items():
            values = []
            for shot in shots:
                payload = data[str(shot)]
                time = payload[np.isfinite(payload[:, 2]), 1]
                with (BEAM / f"s{shot}_NBI.csv").open(newline="", encoding="utf8") as stream:
                    beam = np.asarray([(float(row["time"]), float(row["PNB_tot"])) for row in csv.DictReader(stream)
                                       if row["PNB_tot"]])
                assert np.all(np.diff(beam[:, 0]) > 0)
                index = np.searchsorted(beam[:, 0], time - .0005)
                assert np.all(index < len(beam)) and np.all(np.abs(beam[index, 0] - time) < .0005)
                values.extend(beam[index, 1])
            assert len(values) == expected_rows[phase]
            ranges[phase] = f"{min(values):.2f}–{max(values):.2f}"
    return ranges


def fixed_tcn():
    report = verified_report(FIXED)
    attribution = verified_report(NATIVE)
    design = load(SPLIT)
    splits = design["splits"]
    assert [len(splits[k]) for k in ("train", "val", "test")] == [7, 2, 3]
    assert set(report["rows_by_shot"]["train"]) == set(map(str, splits["train"]))
    assert set(report["rows_by_shot"]["test"]) == set(map(str, splits["test"]))
    n = sum(report["rows_by_shot"]["test"].values())
    assert n == attribution["rows"]["test"]
    fixed_predictions = FIXED / "test_predictions.npz"
    timing_predictions = NATIVE / "test_predictions.npz"
    assert sha(fixed_predictions) == report["prediction_sha256"]
    assert sha(timing_predictions) == attribution["prediction_sha256"]
    with np.load(fixed_predictions, allow_pickle=False) as fixed, np.load(timing_predictions, allow_pickle=False) as timing:
        assert np.array_equal(fixed["support"], timing["support"])
    return report, attribution, splits, n


def sources():
    return [FIXED / "report.json", FIXED / "checks.json", NATIVE / "report.json",
            NATIVE / "checks.json", SPLIT, TCN_RECEIPT, LEVEL_RECEIPT, CACHE / "cache_receipt.json",
            *(BEAM / f"s{shot}_NBI.csv" for shots in load(SPLIT)["splits"].values() for shot in shots),
            *(directory / "cache_receipt.json" for directory in TRAIN_CACHES.values()),
            *(PEAK_FIGURES / name for record in (peak_case(TCN_RECEIPT), level_case())
              for name in record["images"] if name.endswith(".pdf"))]


def level_case():
    case = load(LEVEL_RECEIPT)
    for name, digest in case["images"].items():
        assert sha(PEAK_FIGURES / name) == digest
    for name, directory in (("timing", NATIVE), ("fixed", FIXED)):
        assert load(directory / "report.json")["prediction_sha256"] == case["predictions"][name]
    for name, directory in TRAIN_CACHES.items():
        assert load(directory / "cache_receipt.json")["cache_sha256"] == case["training"][name]["cache_sha256"]
    return case


def tokens(table):
    fixed, timing, splits, rows = fixed_tcn()
    names = ("SNAP", "WINDOW_MEAN", "MAX_ONLY", "TIME_ONLY", "PEAK")
    stats = {key.lower(): f'{timing["levels"]["all"]["models"][key]["rmse_eV"]:.1f}' for key in names}
    for label, key in (("bes", "TCN_BES"), ("mirnov", "TCN_BES_MC"),
                       ("ecei", "TCN_BES_ECEI"), ("all_sensors", "TCN_BES_ECEI_MC")):
        stats[label] = f'{fixed["levels"]["all"]["models"][key]["rmse_eV"]:.1f}'
        stats[f"{label}_mae"] = f'{fixed["changes"]["10"]["models"][key]["change_mae_eV"]:.1f}'
    stats["additional_rmse_drop"] = (
        f'{timing["levels"]["all"]["models"]["TIME_ONLY"]["rmse_eV"] - fixed["levels"]["all"]["models"]["TCN_BES"]["rmse_eV"]:.1f}'
    )
    stats.update({key: len(value) for key, value in splits.items()})
    stats["rows"] = f"{rows:,}"
    stats["test_shots"] = ", ".join(f"#{shot}" for shot in splits["test"])
    for shot in splits["test"]:
        ref = timing["levels"][f"shot_{shot}"]["models"]
        rich = fixed["levels"][f"shot_{shot}"]["models"]
        stats[f"shot_{shot}"] = " / ".join(f'{record["rmse_eV"]:.1f}' for record in
            (ref["SNAP"], ref["TIME_ONLY"], rich["TCN_BES"]))
    stats.update({f"beam_{phase}": value for phase, value in native_beam_ranges(splits, timing["rows"]).items()})
    stats["all_shots"] = sum(map(len, splits.values()))
    level = level_case()
    stats["example_rows"] = level["rows"]
    stats.update({f"example_{name.lower()}": f"{value:.1f}" for name, value in level["rmse_eV"].items()})
    stats.update({f"example_mean_{name.lower()}": f"{value:,.1f}" for name, value in level["test_mean_eV"].items()})
    sample, native = (level["training"][key]["mean_eV"] for key in ("snapshot", "native"))
    stats.update(train_mean_snap=f"{sample:.1f}", train_mean_native=f"{native:.1f}",
                 train_mean_delta=f"{native-sample:.1f}")
    example = peak_case(TCN_RECEIPT)
    stats["sample_rate"] = f'{example["rate_hz"] / 1000:.0f}'
    for i, event in enumerate(example["events"], start=1):
        stats.update({f"t{i}": f'{event["query_s"]:.3f}', f"lag{i}": f'{event["peak_age_ms"]:.2f}',
                      f"remain{i}": f'{100 * event["end_over_peak"]:.0f}',
                      f"ces{i}": f'{event["ces_change_eV"]:.0f}'})
        for key, label in (("SNAP", "snap"), ("TIME_ONLY", "time"), ("PEAK", "both")):
            stats[f"{label}{i}"] = f'{event["prediction_change_eV"][key]:.0f}'
    return {key: value.format(**stats).strip() for key, value in (
        ("ROLL_ABS_EN", ABS_EN), ("ROLL_ABS_KO", ABS_KO),
        ("ROLL_RESULTS_EN", RESULTS_EN), ("ROLL_RESULTS_KO", RESULTS_KO),
        ("NATIVE_SETUP_EN", SETUP_EN), ("NATIVE_SETUP_KO", SETUP_KO))}


SETUP_EN = """
The native-rate subset comprises the {all_shots} discharges delivered with complete native BES files for the registered comparison. BES was sampled at 500 kHz or 1 MHz. The chronological split reserved {train} TRAIN, {val} VAL and {test} TEST discharges ({test_shots}). Across the retained labelled times, the recorded total injected NBI power ranged from {beam_train} MW in TRAIN, {beam_val} MW in VAL and {beam_test} MW in TEST. These are recorded injection powers. The aligned archive has no verified per-frame plasma current, toroidal field or confinement-mode labels. Selection by waveform availability and reuse of the three TEST discharges limit the population represented by the high-rate results.
"""
SETUP_KO = """
고속 원자료 하위 집합에는 등록된 비교에 사용할 BES 파일이 제공된 {all_shots}개 방전이 포함된다. BES 원자료 표본화율은 500 kHz 또는 1 MHz였다. 시간순으로 TRAIN {train}개, VAL {val}개, TEST {test}개 방전({test_shots})을 배정했다. 유효 CES 보고가 있는 시각에서 기록된 전체 NBI 주입 전력의 범위는 TRAIN {beam_train} MW, VAL {beam_val} MW, TEST {beam_test} MW였다. 정렬된 자료에는 검증된 프레임별 플라즈마 전류, 토로이달 자기장, 가둠 모드 라벨이 없다. 원파형의 가용성과 세 TEST 방전의 재사용은 고속 결과가 대표하는 모집단을 제한한다.
"""


ABS_EN = """
Adding the within-window BES peak time to the matched TCN changed the test RMSE from {snap} to {time_only} eV. In a follow-up comparison on the same test frames, the TCN with peak times and 1 ms BES envelope summaries reached {bes} eV. Adding Mirnov to that TCN gave {mirnov} eV and reduced the 10 ms change MAE from {bes_mae} to {mirnov_mae} eV.
"""
ABS_KO = """
같은 TCN에 창 내부 BES 피크 시각을 추가하자 TEST RMSE는 {snap}에서 {time_only} eV로 줄었다. 같은 TEST 프레임을 평가한 후속 비교에서 피크 시각과 1 ms BES 파형 요약을 쓴 TCN의 RMSE는 {bes} eV였다. 여기에 Mirnov를 더하면 온도 RMSE는 {mirnov} eV, 10 ms 변화량 MAE는 {bes_mae}에서 {mirnov_mae} eV로 바뀌었다.
"""
RESULTS_EN = """
The fixed chronological split used {train} training discharges, reserved {val} discharges for validation and scored {rows} frames from {test} test discharges ({test_shots}). The input is a 10 ms trailing window of native BES samples ending at the CES grid time. We kept the TCN structure and scored frames fixed while changing the summary supplied from that window. The validation-selected training endpoint was held fixed in the follow-up comparisons.

The snapshot TCN had an RMSE of {snap} eV. Adding the window mean, peak amplitude, peak time, or both peak descriptors gave {window_mean}, {max_only}, {time_only}, and {peak} eV, respectively. The single-feature comparisons show which input carried the larger point improvement.

Figure 2 shows the largest snapshot-to-envelope RMSE reduction among the three test discharges. On #32027, persistence at the training mean gave {example_train_mean} eV. The snapshot and peak-time TCNs gave {example_snap} and {example_time_only} eV. The TCN using 1 ms BES waveform summaries gave {example_tcn_bes} eV.

![Persistence and BES TCN estimates on discharge 32027](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_en.pdf)

**Figure 2.** CES reports and four temperature estimates on the same {example_rows} frames of discharge #32027. The four panels share their time and temperature scales. The 1 ms BES TCN is a follow-up fit, and its snapshot reference reuses the predictions from the peak-time experiment. The panel titles give discharge-level RMSE.

The 1 ms sensor comparison restricted its training frames to times that had complete causal windows for the additional diagnostics. The mean CES temperature was {train_mean_snap} eV across the snapshot training frames and {train_mean_native} eV in this restricted subset, a difference of {train_mean_delta} eV. On #32027, the mean prediction moved from {example_mean_snap} to {example_mean_tcn_bes} eV, reducing the underestimation relative to the mean CES report of {example_mean_ces} eV.

For the other two TEST discharges, the snapshot, peak-time and 1 ms BES models gave {shot_32092} eV on #32092 and {shot_32097} eV on #32097. The final RMSE decreased on two discharges, with the largest decrease on #32027.

Figure 3 illustrates what a single snapshot can miss. At {t1} s in #32097, CES rose by {ces1} eV over 10 ms. The snapshot TCN estimated {snap1} eV of this rise, the peak-time input gave {time1} eV, and the amplitude-and-time input gave {both1} eV. At {t2} s, the BES peak preceded the CES grid point by {lag2} ms and the last causal sample retained only {remain2}% of the peak excursion. CES rose by {ces2} eV, while the snapshot, peak-time and amplitude-and-time models gave rises of {snap2}, {time2} and {both2} eV. The native signal establishes that the snapshot can miss a brief excursion. Event identification as an ELM would require an independent timing reference.

![Matched TCN estimates and native BES waveforms in discharge 32097](../../data/current/figures/b185_rolling/shot_32097_native_tcn_en.pdf)

**Figure 3.** Matched TCN estimates and absolute errors on discharge #32097 (a), with two illustrative windows of the nine-channel mean BES waveform at {sample_rate} kHz (b,c). Each waveform is relative to its initial 1 ms mean. Circles mark the window maximum and final causal sample. Vertical scales differ between panels (b) and (c).

In the follow-up comparison on the same {rows} test frames, the BES-only TCN with peak times and 1 ms envelope summaries reached {bes} eV, a further {additional_rmse_drop} eV below the peak-time TCN. Adding ECEI, Mirnov, or both to the follow-up TCN yielded RMSEs of {ecei}, {mirnov}, and {all_sensors} eV. The 10 ms change MAE was {bes_mae} eV with BES and {mirnov_mae} eV with BES+Mirnov. The three test discharges were reused across these comparisons.
"""
RESULTS_KO = """
고속 원자료를 시간순으로 TRAIN {train}개, VAL {val}개, TEST {test}개 방전으로 분리했다. TEST 방전 {test_shots}에서 {rows}개 프레임을 채점했다. CES 채점 시각에서 끝나는 직전 10 ms의 BES 원신호를 요약해 입력했다. 동일 TCN 구조와 평가 프레임에서 요약 변수만 바꿨다. 후속 대조에서는 VAL로 정한 학습 종료점을 고정해 사용했다.

스냅샷 TCN의 RMSE는 {snap} eV였다. 고속 BES의 창 평균, 피크 크기, 피크 시각, 크기·시각을 추가했을 때 각각 {window_mean}, {max_only}, {time_only}, {peak} eV였다. 변수를 하나씩 추가한 대조에서 가장 큰 점오차 감소는 피크 시각에서 관측됐다.

그림 2의 #32027은 세 TEST 방전 중 스냅샷에서 1 ms BES TCN으로 바꿨을 때 RMSE가 가장 크게 줄었다. 학습 평균 persistence는 {example_train_mean} eV, 스냅샷 TCN은 {example_snap} eV였다. 피크 시각을 추가하면 {example_time_only} eV로 줄었고, 1 ms BES 파형 요약 TCN에서 {example_tcn_bes} eV까지 내려갔다.

![방전 32027의 persistence와 BES TCN 단계별 비교](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_ko.pdf)

**그림 2.** 방전 #32027의 동일한 {example_rows}개 프레임에서 CES 보고값과 네 추정값을 비교했다. 네 패널의 시간과 온도 축을 맞췄다. 1 ms BES TCN은 후속 학습 결과이며, 스냅샷 기준선은 피크 시각 실험에서 저장한 예측을 재사용했다. 제목은 방전별 RMSE를 표시한다.

1 ms 센서 대조의 학습 프레임은 추가 진단의 직전 구간이 온전히 확보된 경우로 제한했다. 학습 프레임의 CES 평균은 스냅샷 TCN에서 {train_mean_snap} eV, 이 조건을 적용한 1 ms BES TCN에서 {train_mean_native} eV로 {train_mean_delta} eV 차이였다. #32027에서는 평균 예측이 {example_mean_snap}에서 {example_mean_tcn_bes} eV로 올라 CES 평균 {example_mean_ces} eV에 대한 저온 편향이 줄었다.

나머지 TEST 방전에서 스냅샷, 피크 시각, 1 ms BES 모델의 RMSE는 #32092에서 {shot_32092} eV, #32097에서 {shot_32097} eV였다. 최종 오차는 두 방전에서 줄었고, 감소 폭은 #32027에서 가장 컸다.

그림 3은 한 시점의 센서 표본에서 빠질 수 있는 정보를 보여준다. #32097의 {t1}초에서 CES는 10 ms 동안 {ces1} eV 상승했다. 스냅샷 TCN은 {snap1} eV, 피크 시각 추가 TCN은 {time1} eV, 크기·시각 추가 TCN은 {both1} eV 상승을 추정했다. {t2}초에는 채점 {lag2} ms 전에 큰 BES 피크가 있었고 마지막 인과 표본에는 피크 상승분의 {remain2}%만 남았다. CES 상승은 {ces2} eV였지만 세 TCN의 추정 상승은 각각 {snap2}, {time2}, {both2} eV였다. 순간 표본으로 놓칠 수 있는 피크 정보를 추가하면 일부 상승은 더 잘 따라갔지만, 큰 상승의 오차는 남았다. ELM 여부를 판별하려면 독립적인 사건 시각이 필요하다.

![방전 32097에서 같은 TCN의 추정과 BES 원파형 비교](../../data/current/figures/b185_rolling/shot_32097_native_tcn_ko.pdf)

**그림 3.** 방전 #32097에서 같은 구조를 쓴 세 TCN의 추정과 절대오차(a), 그리고 두 시점 직전의 {sample_rate} kHz BES 9채널 평균 파형(b,c). 각 원파형에서 창의 초기 1 ms 평균을 뺐다. 원 표시는 피크와 마지막 인과 표본을 가리킨다. 두 확대 패널의 세로 축 범위는 다르다.

같은 TEST {rows}개 프레임에서 후속 비교를 했다. BES 피크 시각과 1 ms 파형 요약을 쓴 TCN의 RMSE는 {bes} eV로, 피크 시각만 쓴 TCN보다 {additional_rmse_drop} eV 작았다. 같은 설정에서 ECEI를 추가하면 {ecei} eV, Mirnov를 추가하면 {mirnov} eV, 두 진단을 모두 추가하면 {all_sensors} eV였다. 10 ms 변화량 MAE는 BES 단독 {bes_mae} eV와 Mirnov 추가 {mirnov_mae} eV였다. 고속 원자료 대조는 같은 세 TEST 방전을 재사용했다.
"""
