"""Manuscript and research-tree use of verified rolling-origin prediction readouts."""

import csv
import numpy as np

from build_native_bes_figure import verified_report
from build_native_peak_case import FIXED, LEVEL_RECEIPT, NATIVE, OUT as PEAK_FIGURES, TRAIN_CACHES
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
            NATIVE / "checks.json", SPLIT, LEVEL_RECEIPT, CACHE / "cache_receipt.json",
            *(BEAM / f"s{shot}_NBI.csv" for shots in load(SPLIT)["splits"].values() for shot in shots),
            *(directory / "cache_receipt.json" for directory in TRAIN_CACHES.values()),
            *(PEAK_FIGURES / name for name in level_case()["images"] if name.endswith(".pdf"))]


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
    stats.update({key: len(value) for key, value in splits.items()})
    stats["rows"] = f"{rows:,}"
    stats["improved_shots"] = sum(
        fixed["levels"][f"shot_{shot}"]["models"]["TCN_BES"]["rmse_eV"]
        < timing["levels"][f"shot_{shot}"]["models"]["SNAP"]["rmse_eV"] for shot in splits["test"])
    stats.update({f"beam_{phase}": value for phase, value in native_beam_ranges(splits, timing["rows"]).items()})
    stats["all_shots"] = sum(map(len, splits.values()))
    stats["native_rows"] = f'{sum(timing["rows"].values()):,}'
    level = level_case()
    stats["example_rows"] = level["rows"]
    stats.update({f"example_{name.lower()}": f"{value:.1f}" for name, value in level["rmse_eV"].items()})
    stats.update({f"example_mean_{name.lower()}": f"{value:,.1f}" for name, value in level["test_mean_eV"].items()})
    sample, native = (level["training"][key]["mean_eV"] for key in ("snapshot", "native"))
    stats.update(train_mean_snap=f"{sample:.1f}", train_mean_native=f"{native:.1f}",
                 train_mean_delta=f"{native-sample:.1f}")
    ablations = (
        ("Snapshot TCN", "스냅샷 TCN", timing, "SNAP"),
        ("+ window mean", "+ 창 평균", timing, "WINDOW_MEAN"),
        ("+ peak amplitude", "+ 피크 크기", timing, "MAX_ONLY"),
        ("+ peak timing", "+ 피크 시각", timing, "TIME_ONLY"),
        ("+ peak amplitude and timing", "+ 피크 크기·시각", timing, "PEAK"),
        ("1 ms BES envelope and peak timing", "1 ms BES 파형 요약·피크 시각", fixed, "TCN_BES"),
        ("+ ECEI", "+ ECEI", fixed, "TCN_BES_ECEI"),
        ("+ Mirnov", "+ Mirnov", fixed, "TCN_BES_MC"),
        ("+ ECEI and Mirnov", "+ ECEI·Mirnov", fixed, "TCN_BES_ECEI_MC"),
    )
    for lang, i, label in (("en", 0, "TCN input"), ("ko", 1, "TCN 입력")):
        stats[f"ablation_{lang}"] = table((label, "RMSE (eV)", "10 ms change MAE (eV)" if i == 0 else "10 ms 변화량 MAE (eV)"),
            [(item[i], f'{report["levels"]["all"]["models"][key]["rmse_eV"]:.1f}',
              f'{report["changes"]["10"]["models"][key]["change_mae_eV"]:.1f}')
             for item in ablations for report, key in [item[2:]]])
    return {key: value.format(**stats).strip() for key, value in (
        ("ROLL_ABS_EN", ABS_EN), ("ROLL_ABS_KO", ABS_KO),
        ("ROLL_RESULTS_EN", RESULTS_EN), ("ROLL_RESULTS_KO", RESULTS_KO),
        ("NATIVE_SETUP_EN", SETUP_EN), ("NATIVE_SETUP_KO", SETUP_KO),
        ("NATIVE_METHOD_EN", METHOD_EN), ("NATIVE_METHOD_KO", METHOD_KO),
        ("NATIVE_N_SHOTS", "{all_shots}"), ("NATIVE_LABELLED_ROWS", "{native_rows}"),
        ("NATIVE_TEST_ROWS", "{rows}"))}


SETUP_EN = """
The high-rate evaluation included discharges with delivered native BES waveforms. Recorded NBI injection power at labelled times ranged from {beam_train} MW in TRAIN, {beam_val} MW in VAL and {beam_test} MW in TEST. The aligned archive has no verified per-frame plasma current, toroidal field or confinement-mode labels.
"""
SETUP_KO = """
고속 평가는 BES 원파형이 확보된 방전을 사용했다. 채점 가능한 시각에 기록된 NBI 주입 전력은 TRAIN {beam_train} MW, VAL {beam_val} MW, TEST {beam_test} MW 범위였다. 정렬된 자료에는 검증된 프레임별 플라즈마 전류, 토로이달 자기장, 가둠 모드 라벨이 없다.
"""

METHOD_EN = """
The native-rate comparison used a fixed chronological split of {train} TRAIN, {val} VAL and {test} TEST discharges. Follow-up comparisons kept the validation-selected training endpoint and reused those TEST discharges. The snapshot predictions were carried forward as a reference. These comparisons are descriptive.

The follow-up fit required complete preceding windows for the additional diagnostics. Its training-frame mean CES temperature was {train_mean_native} eV versus {train_mean_snap} eV for the snapshot fit. The BES summaries use the preceding 10 ms of native samples, ending at the grid time.
"""
METHOD_KO = """
고속 원자료는 시간순으로 TRAIN {train}개, VAL {val}개, TEST {test}개 방전으로 분리했다. 후속 대조에서는 VAL로 정한 학습 종료점을 고정하고 같은 TEST 방전을 재사용했다. 스냅샷 기준선은 앞선 실험의 예측값을 사용했다. 이 비교는 기술적 결과로 해석한다.

후속 모델은 추가 진단의 직전 구간이 온전히 확보된 프레임만 학습에 사용했다. 학습 프레임의 CES 평균은 스냅샷 {train_mean_snap} eV, 후속 모델 {train_mean_native} eV였다. BES는 채점 시각 직전 10 ms의 원파형을 요약했다.
"""

ABS_EN = """
In a smaller waveform subset, BES peak timing added to the same TCN reduced temperature RMSE from {snap} to {time_only} eV, while peak amplitude alone gave {max_only} eV. A follow-up TCN using peak timing and 1 ms BES waveform summaries reached {bes} eV on the same evaluation frames.

Adding Mirnov to that model reduced the 10 ms change MAE from {bes_mae} to {mirnov_mae} eV while raising temperature RMSE to {mirnov} eV.
"""
ABS_KO = """
고속 원파형 하위 집합에서는 같은 TCN에 BES 피크 시각을 추가하자 온도 RMSE가 {snap}에서 {time_only} eV로 줄었다. 피크 크기만 추가한 경우는 {max_only} eV였다. 피크 시각과 1 ms BES 파형 요약을 쓴 후속 TCN은 같은 평가 프레임에서 {bes} eV를 기록했다.

이 모델에 Mirnov를 더하자 10 ms 변화량 MAE는 {bes_mae}에서 {mirnov_mae} eV로 줄었고 온도 RMSE는 {mirnov} eV로 늘었다.
"""

RESULTS_EN = """
Figure 4 illustrates the largest snapshot-to-envelope RMSE decrease. The follow-up fit reduced the underestimation of the mean CES temperature on this discharge.

![Persistence and BES TCN estimates on discharge 32027](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_en.pdf)

**Figure 4.** CES reports and four temperature estimates on the same {example_rows} frames of discharge #32027. The panels share their scales. The titles give discharge-level RMSE.

Table 3 summarizes the native-rate test comparisons. Adding peak timing gave the largest RMSE decrease among the matched single-feature additions. The follow-up BES model had lower RMSE on {improved_shots} of the {test} held-out discharges. Adding Mirnov to this model reduced change MAE and increased level RMSE.

**Table 3.** Input comparisons on the native-rate TEST cohort. The top five rows vary the BES summary in the matched TCN. The remaining rows compare diagnostic inputs in the follow-up model.

{ablation_en}
"""

RESULTS_KO = """
그림 4는 스냅샷에서 고속 파형을 쓰는 모델로 바꿨을 때 RMSE가 가장 크게 줄어든 방전이다. 후속 모델에서 이 방전의 평균 온도를 낮게 추정하는 편향도 줄었다.

![방전 32027의 persistence와 BES TCN 단계별 비교](../../data/current/figures/b185_rolling/shot_32027_tcn_progression_ko.pdf)

**그림 4.** 방전 #32027의 동일한 {example_rows}개 프레임에서 CES 보고값과 네 추정값을 비교했다. 네 패널에 같은 축을 사용했다. 제목은 방전별 RMSE를 표시한다.

표 3은 고속 입력 대조의 결과다. 같은 TCN에 변수를 하나씩 추가했을 때 피크 시각에서 RMSE가 가장 많이 줄었다. 1 ms BES 후속 모델의 RMSE는 평가 방전 {test}개 중 {improved_shots}개에서 감소했다. Mirnov를 추가하면 변화량 MAE는 감소하고 온도 수준 RMSE는 증가했다.

**표 3.** 고속 원자료 TEST의 입력 대조. 앞 다섯 행은 같은 TCN에서 BES 요약을 바꾼 결과다. 이후 행은 후속 모델에서 진단 신호를 추가한 대조다.

{ablation_ko}
"""
