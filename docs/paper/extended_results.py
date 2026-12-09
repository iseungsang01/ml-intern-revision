"""Render verified chronological follow-ups without fitting or scoring."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def latency_record(batch):
    evidence = HERE / 'evidence'
    # Git may convert the server's LF JSON to CRLF on Windows checkout.
    raw = (evidence / f'{batch}_latency.json').read_bytes().replace(b'\r\n', b'\n')
    checks = json.loads((evidence / f'{batch}_latency_checks.json').read_bytes())
    assert checks['all_pass'] and hashlib.sha256(raw).hexdigest() == checks['report_sha256']
    return json.loads(raw)


def native_latency_tokens(table):
    record = latency_record('b190')
    snapshot = latency_record('b191')
    for field in ('gpu', 'checkpoint_count', 'passes', 'rows_per_pass', 'packet_sha256'):
        assert record[field] == snapshot[field]
    combined = record['stages']['combined']
    output = {}
    for korean in (False, True):
        suffix = '_KO' if korean else ''
        gpu = record['gpu'].removeprefix('NVIDIA ')
        output['NATIVE_LATENCY_SUMMARY'+suffix] = (
            f"Elice의 {gpu}에서 1 ms BES TCN의 프레임당 처리 시간은 중앙값 {combined['p50_ms']:.2f} ms, "
            f"p99 {combined['p99_ms']:.2f} ms였다. 파형 요약부터 세 체크포인트의 온도 예측 평균을 반환할 때까지 측정했다(부록 S3)."
            if korean else
            f"On an Elice {gpu}, the 1 ms BES TCN had a median per-frame latency of {combined['p50_ms']:.2f} ms "
            f"and a p99 of {combined['p99_ms']:.2f} ms from waveform summarization to the returned mean of the checkpoint predictions (appendix S3)."
        )
        stages = [('host_features', 'Host features and history', '호스트 특징 및 이력 구성'),
                  ('gpu_prediction', 'GPU inference and return', 'GPU 추론 및 결과 반환'),
                  ('combined', 'Combined', '합산')]
        output['NATIVE_LATENCY_TABLE'+suffix] = table(
            ['모델', '단계', '중앙값 / p95 / p99 (ms)', '최대 (ms)', '10 ms 초과'] if korean else
            ['Model', 'Stage', 'Median / p95 / p99 (ms)', 'Max (ms)', 'Above 10 ms'],
            [[name, ko if korean else en,
              ' / '.join(f"{run['stages'][key][stat]:.2f}" for stat in ('p50_ms', 'p95_ms', 'p99_ms')),
              f"{run['stages'][key]['max_ms']:.2f}", f"{run['stages'][key]['over_10_ms']:,}"]
             for name, run in (('스냅샷 TCN' if korean else 'Snapshot TCN', snapshot), ('1 ms BES TCN', record))
             for key, en, ko in stages])
        output['NATIVE_LATENCY_PROTOCOL'+suffix] = (
            f"실제 BES 파형을 한 프레임씩 재생했다. 채점 프레임 {record['rows_per_pass']:,}개를 {record['passes']}회 재생했고, "
            "BES 파형과 스냅샷이 호스트 메모리에 들어온 시점부터 지연을 측정했다. 센서 취득과 제어계 전송은 측정 범위 밖이다."
            if korean else
            f"We replayed recorded BES waveforms one frame at a time for {record['passes']} passes of {record['rows_per_pass']:,} scored frames. "
            "Timing started with the waveform and snapshot in host memory. Sensor acquisition and control-system transfer were outside the measured scope."
        )
    return output


def contrast(metric, field, scale=1, unit=''):
    lo, hi = (scale*x for x in metric['ci95'])
    assert metric['excludes_zero'] == (hi<0 or lo>0)
    flag = 'yes' if metric['excludes_zero'] else 'no'
    return f'{scale*metric[field]:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}]; {flag}'


def tokens(table):
    data = json.loads((HERE/'evidence/extended_chronological.json').read_bytes())
    auxiliary = data['auxiliary']
    change = data['change']
    uq = data['intervals']
    trust = data['reliability']['results']['nearest_distance_0.50']
    output = native_latency_tokens(table)
    for korean in (False, True):
        suffix = '_KO' if korean else ''
        current = change['100']
        outcomes = [current[k]['models']['TCN']['value'] for k in ('up','down','mae')]
        refs = [current[k]['models']['TCN_current']['value'] for k in ('up','down','mae')]
        if korean:
            output['CHANGE_SUMMARY'+suffix]=(f"100 ms 간격에서 이력 TCN의 상승 적중률은 {outcomes[0]:.1f}% 대 {refs[0]:.1f}%, "
                f"하락 적중률은 {outcomes[1]:.1f}% 대 {refs[1]:.1f}%, 변화량 MAE는 {outcomes[2]:.0f} 대 {refs[2]:.0f} eV였다. "
                "세 대응 차이의 95% 구간은 모두 0을 배제했다. 부록 S4는 세 시간 간격과 persistence 대조를 제시한다.")
        else:
            output['CHANGE_SUMMARY'+suffix]=(f"At 100 ms, the history TCN had upward and downward hit rates of {outcomes[0]:.1f}% and "
                f"{outcomes[1]:.1f}%, compared with {refs[0]:.1f}% and {refs[1]:.1f}% for the current-sensor TCN. "
                f"Change MAE was {outcomes[2]:.0f} versus {refs[2]:.0f} eV. The 95% intervals for all three paired differences excluded zero. "
                "Appendix S4 reports the three lags and the persistence comparison.")
        rows=[]
        for lag, block in change.items():
            for key, en, ko in [('up','Up','상승'),('down','Down','하락'),('mae','Change MAE','변화량 MAE')]:
                item=block[key]
                pair=item['contrasts']['TCN/TCN_current']
                unit=' eV' if key=='mae' else '%'
                rows.append([f"{lag} ms, {ko if korean else en}",f"{item['pairs']:,}",
                   f"{item['models']['TCN']['value']:.2f}{unit} / {item['models']['TCN_current']['value']:.2f}{unit}",
                   contrast(pair,'value',unit=' eV' if key=='mae' else ' pp')])
        output['CHANGE_ROBUST_TABLE'+suffix]=table(
            ['간격·지표','쌍','이력 / 현재값','차이 [95% 구간]'] if korean else ['Lag and metric','Pairs','History / current','Difference [95% interval]'],rows)
        rows=[]
        for lag, metrics in change.items():
            item=metrics['mae']
            rows.append([lag+' ms',f"{item['models']['TCN_BES']['value']:.2f} / {item['models']['TRAIN_mean']['value']:.2f}",
                         contrast(item['contrasts']['TCN_BES/TRAIN_mean'],'value')])
        output['CHANGE_PERSISTENCE_TABLE'+suffix]=table(
            ['간격','변화량 MAE (eV)','차이 (eV) [95% 구간]'] if korean else ['Lag','Change MAE (eV)','Difference (eV) [95% interval]'],rows)
        short_lags=('20','100')
        rates=[change[lag][key]['models']['TCN_BES']['value'] for lag in short_lags for key in ('up','down')]
        effects=[change[lag]['mae']['contrasts']['TCN_BES/TRAIN_mean'] for lag in short_lags]
        assert all(m['excludes_zero'] and m['ci95'][0]>0 for m in effects)
        assert not change['300']['mae']['contrasts']['TCN_BES/TRAIN_mean']['excludes_zero']
        changes=[f"{m['value']:+.1f} [{m['ci95'][0]:+.1f}, {m['ci95'][1]:+.1f}]" for m in effects]
        output['CHANGE_BASELINE_SUMMARY'+suffix] = (
            f"BES 단독 TCN의 상승·하락 적중률은 20·100 ms에서 {min(rates):.1f}–{max(rates):.1f}%였다. "
            f"같은 간격의 변화량 MAE는 변화량을 0으로 두는 persistence보다 각각 {changes[0]} eV, {changes[1]} eV 컸다. "
            "두 95% 구간은 0을 배제했고, 300 ms 구간은 0을 포함했다."
            if korean else
            f"At 20 and 100 ms, the BES-only TCN's directional hit rates ranged from {min(rates):.1f}% to {max(rates):.1f}%. "
            f"Its change MAE exceeded that of zero-change persistence by {changes[0]} and {changes[1]} eV, respectively. "
            "Both 95% intervals excluded zero. The interval at 300 ms included zero."
        )
        pairs=[('NBI_BES_vs_NBI','NBI+BES / NBI'),('NBI_BE_vs_NBI_BES','NBI+BES+ECEI / NBI+BES'),
               ('BE_vs_BES','BES+ECEI / BES'),('BES_MC_vs_BES','BES+Mirnov / BES'),
               ('BE_MC_vs_BE','BES+ECEI+Mirnov / BES+ECEI'),('NBI_vs_BES','NBI / BES')]
        output['AUXILIARY_TABLE'+suffix]=table(
            ['후보 / 기준','MSE 변화율 [95% 구간]'] if korean else ['Candidate / reference','MSE change [95% interval]'],
            [[label,contrast(auxiliary['contrasts'][key],'MSE_change_percent',unit='%')] for key,label in pairs])
        beam_metrics = auxiliary["metrics"]
        beam_comparison = auxiliary["contrasts"]["NBI_BES_vs_NBI"]
        beam_effect = contrast(beam_comparison, "MSE_change_percent", unit="%")
        assert beam_comparison["excludes_zero"] and beam_comparison["ci95"][1] < 0
        reduction = -beam_comparison["MSE_change_percent"]
        output['ABSTRACT_NBI'+suffix] = (
            f'같은 TCN에서 기록된 중성입자 빔 주입(NBI) 정보에 BES를 더하자 NBI 단독 대비 MSE가 {reduction:.2f}% 줄었다.'
            if korean else
            f'Adding BES to the same TCN supplied with recorded neutral beam injection (NBI) inputs '
            f'reduced MSE by {reduction:.2f}% relative to NBI alone.'
        )
        output['NBI_MAIN_TABLE'+suffix] = table(
            ['TCN 입력','온도 RMSE (eV)','NBI 단독 대비 MSE 변화율 [95% 구간]'] if korean
            else ['TCN input','Temperature RMSE (eV)','MSE change versus NBI alone [95% interval]'],
            [(('NBI 단독' if korean else 'NBI only'), f'{beam_metrics["NBI"]["RMSE_eV"]:.1f}', '—'),
             ('NBI + BES', f'{beam_metrics["NBI_BES"]["RMSE_eV"]:.1f}', beam_effect)])
        start = ("NBI는 방전 초반 센서 이력이 짧을 때 가열 상태를 추정하는 단서가 될 수 있다. "
                 "시작 구간의 효과는 전체 프레임 비교로 판별할 수 없다." if korean else
                 "NBI may supply information about heating near the start of a sensor record, when only a short history is available. "
                 "The pooled comparison does not resolve the effect during that interval.")
        output['NBI_START'+suffix] = start
        mae=trust['mae_eV']
        tail=trust['large_error_rate']
        f=100*trust['fraction']
        rows=data['reliability']['rows']
        groups=trust['groups']
        if korean:
            output['TRUST_SUMMARY'+suffix]=(f"후기 평가 하위 집합은 {rows:,}행과 {groups}개 운전 군집이다. TRAIN 거리 기준으로 이 중 {f:.1f}%를 선택했다. "
                f"전체와 선택 행의 MAE는 각각 {mae['all']:.0f} 및 {mae['accepted']:.0f} eV였고, "
                f"400 eV 초과 오차율은 {100*tail['all']:.1f}% 및 {100*tail['accepted']:.1f}%였다. "
                "두 차이의 95% 대응 군집 구간은 0을 배제했다. 선택 행 오차가 작아도 전체 프레임 예측은 그대로다.")
        else:
            output['TRUST_SUMMARY'+suffix]=(f"The later screening subset contained {rows:,} rows in {groups} run groups. The TRAIN-distance cutoff retained {f:.1f}% of those rows. "
                f"MAE was {mae['all']:.0f} eV over all rows and {mae['accepted']:.0f} eV over retained rows. "
                f"The fraction with absolute error above 400 eV was {100*tail['all']:.1f}% and {100*tail['accepted']:.1f}%, respectively. "
                "Both paired cluster intervals excluded zero. The screening rule leaves the point estimator unchanged.")
        output['TRUST_TABLE'+suffix]=table(
            ['지표','선택 행과 전체의 차이 [95% 구간]'] if korean else ['Metric','Selected minus all [95% interval]'],
            [['MAE',contrast({**mae['paired'],'difference':mae['difference']},'difference',unit=' eV')],
             ['400 eV 초과 오차율' if korean else 'Absolute error above 400 eV',
              contrast({**tail['paired'],'difference':tail['difference']},'difference',scale=100,unit=' pp')]])
        labels={'constant':('TCN fixed width','TCN 고정 폭'),'conditional':('Elapsed time and TRAIN distance','시간·TRAIN 거리'),
                'neighbour_scale':('TRAIN neighbours','TRAIN 이웃'),'sensor_cqr':('Optical CQR','광학 CQR'),
                'magnetic_cqr':('CQR with Mirnov','Mirnov 포함 CQR'),'persistence':('Persistence fixed width','Persistence 고정 폭')}
        rows=[]
        for key,m in [('persistence',uq['persistence']),*uq['methods'].items()]:
            rows.append([labels[key][korean],f"{100*m['coverage']['point']:.2f}%",f"{m['mean_width_eV']['point']:,.0f}",
                         f"{m['interval_score']['point']:,.0f}"])
        output['PREDICTION_INTERVAL_TABLE'+suffix]=table(
            ['구간','실제 포함률','평균 폭 (eV)','구간 점수 (eV)'] if korean else ['Interval','Coverage','Mean width (eV)','Interval score (eV)'],rows)
        fixed, neighbour=(uq['methods'][key] for key in ('constant','neighbour_scale'))
        fw,nw=(m['mean_width_eV']['point'] for m in (fixed,neighbour))
        fc,nc=(100*m['coverage']['point'] for m in (fixed,neighbour))
        output['INTERVAL_MAIN_SUMMARY'+suffix] = (
            f"고정 BES 단독 TCN에서 TRAIN 이웃 구간의 평균 폭과 실제 포함률은 {nw:,.0f} eV와 {nc:.2f}%였다. "
            f"고정 폭 구간은 {fw:,.0f} eV와 {fc:.2f}%였다. 같은 포함률에서 폭이 줄어드는지는 확인되지 않았다."
            if korean else
            f"For the frozen BES-only TCN, TRAIN-neighbour intervals had mean width {nw:,.0f} eV and observed coverage {nc:.2f}%. "
            f"The fixed-width intervals gave {fw:,.0f} eV and {fc:.2f}%. An interval-width advantage at matched coverage remains to be established."
        )
        latency=data['gpu_latency']
        output['GPU_LATENCY_SUMMARY'+suffix] = (
            f"로컬 RTX 5060의 {latency['rows']}개 프레임 재생에서 TCN 세 모델과 정확한 TRAIN 이웃 검색을 합친 지연의 "
            f"중앙값은 {latency['median']:.2f} ms, p99는 {latency['p99']:.2f} ms, 관측 최대는 {latency['max']:.2f} ms였다. 센서 취득과 제어계 전송은 측정 범위 밖이다."
            if korean else f"On a local RTX 5060, replay of {latency['rows']} frames yielded a median of {latency['median']:.2f} ms, a p99 of {latency['p99']:.2f} ms and an "
            f"observed maximum of {latency['max']:.2f} ms for the three TCN members and exact TRAIN-neighbour search. "
            "Sensor acquisition and transfer to the control system were outside the measured scope.")
    return output
