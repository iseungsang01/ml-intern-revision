"""Build the compact paper view from audited aggregates; never fit or rescore."""
from pathlib import Path
import hashlib,json,math

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
UNITS=('V1_r2_k0','V2_s1_k0','V3_q3','V4a')
NAMES=dict(zip(UNITS,('V1','V2','V3','V4')))


def digest(raw):return hashlib.sha256(raw).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))


def audited(stem,check):
    p=HERE/'evidence'/f'{stem}.json';raw=p.read_bytes();a=load(HERE/'evidence'/f'{check}.json')
    assert a['all_pass'] and a['report_sha256'] in (digest(raw),digest(raw.replace(b'\r\n',b'\n'))),stem
    return load(p),{'report':p.relative_to(ROOT).as_posix(),'audit':f'docs/paper/evidence/{check}.json','audited_sha256':a['report_sha256'],'checkout_CRLF_normalization_only':digest(raw)!=a['report_sha256']}


def show(v):
    point=v['MSE_change_percent'];lo,hi=v['ci95'];assert v['excludes_zero']==bool(lo>0 or hi<0)
    near=[abs(x) for x in (lo,hi) if 0<abs(x)<.005]
    digits=max(2,int(math.ceil(-math.log10(min(near))))) if near else 2
    return f"{point:+.{digits}f}% [{lo:+.{digits}f}, {hi:+.{digits}f}]; "+('0 배제' if v['excludes_zero'] else '0 포함')


def continued_results(summary):
    """Summarize fixed endpoints; no best-epoch selection or new resampling."""
    if not (HERE/'evidence/b149_neural.json').exists():return []
    a,source=audited('b149_neural','b149_checks');assert tuple(a['designs'])==UNITS
    summary['sources'].append(source);summary['continued_models']={}
    lines=['','## 고정 종점의 장기 추가학습','',
           '같은 무CES 조건의 기존 TCN과 사전 지정한 추가학습 종점을 비교한다. 모든 경로·체크포인트는 원천 보고서에 보존하며 평가 오차로 종점을 고르지 않았다. 아래 RMSE는 eV, 점추정 [95% 군집 구간]이다.','',
           '| 설계 | 기존 TCN | 추가학습 TCN | 느린 센서 보조 TCN | 추가학습 LSTM | 이전 LSTM |',
           '|---|---|---|---|---|---|']
    models=('TCN_extended','neural_continue_e64','neural_slow_branch_e64','lstm_continue_e64','LSTM_B134')
    comparisons=('neural_continue_e64_vs_TCN_extended','neural_slow_branch_e64_vs_neural_current_branch_e64','neural_slow_branch_e64_vs_TCN_extended','lstm_continue_e64_vs_TCN_extended')
    for u in UNITS:
        r=a['results'][u+'|all'];cells=[];metrics={}
        for name in models:
            m=r['metrics'][name];ci=[math.sqrt(v) for v in m['MSE_ci95']];cells.append(f"{m['RMSE_eV']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]");metrics[name]={'RMSE_eV':m['RMSE_eV'],'ci95':ci}
        lines.append('| '+NAMES[u]+' | '+' | '.join(cells)+' |')
        summary['continued_models'][u]={'metrics':metrics,'contrasts':{k:r['contrasts'][k] for k in comparisons}}
    lines+=['','각 칸은 MSE 변화율 점추정 [95% 구간]과 0 배제 여부다. 현재 센서 보조와 느린 센서 보조는 같은 보조망 구조이며, 후자에만 느린 센서 상태를 입력한다. 이 구성요소 대조와 기존 모델 대비 순변화를 구분한다.','',
            '| 설계 | 추가학습 TCN / 기존 TCN | 느린 보조 / 현재 센서 보조 | 느린 보조 / 기존 TCN | 추가학습 LSTM / 기존 TCN |',
            '|---|---|---|---|---|']
    for u in UNITS:lines.append('| '+NAMES[u]+' | '+' | '.join(show(a['results'][u+'|all']['contrasts'][k]) for k in comparisons)+' |')
    lines+=['','- 추가학습 및 느린 센서 보조 효과는 위의 같은 설계·같은 지지집합 대조로 해석한다. 설계별 최소 점추정 모델을 사후 조합한 추정기를 평가한 것은 아니다.',
            '- 이 종점 비교는 학습 부족이나 과적합의 원인을 단독으로 식별하지 않는다. 다른 사전 고정 학습법이나 독립 캠페인 평가가 현재 해석을 바꿀 수 있다.',
            '- 상세한 균형 학습·현재 센서 보조·학습 경과 대조는 [장기 학습 결과](b149_neural.md)와 감사 JSON에 있다.']
    return lines


def system_results(summary):
    if not all((HERE/'evidence'/p).exists() for p in ('b150_mixer.json','b150_checks.json','b151_fusion.json','b151_checks.json')):return []
    mixer,ms=audited('b150_mixer','b150_checks');fusion,fs=audited('b151_fusion','b151_checks')
    assert tuple(mixer['designs'])==tuple(fusion['designs'])==UNITS;summary['sources']+=[ms,fs];summary['audited_systems']={}
    lines=['','## 시간 표현과 모델 조합 대조','','모두 무CES 조건이다. TSMixer는 기존 TCN, 고정 융합은 추가학습 TCN과 비교하므로 두 열의 기준 모델이 다르다. 고정 융합은 TCN/TSMixer 절반씩, 균등평균은 TCN/LSTM/TSMixer 동일 가중치다. 각 칸은 MSE 변화율 점추정 [95% 구간]과 0 배제 여부다.','',
           '| 설계 | TSMixer / 기존 TCN | 고정 융합 / 추가학습 TCN | 학습 게이트 / 균등평균 |','|---|---|---|---|']
    for u in UNITS:
        m=mixer['results'][u+'|all']['contrasts']['Mixer_e128_vs_TCN_extended'];f=fusion['results'][u+'|ZERO|all']['contrasts'];v=f['half_T_M_vs_TCN'];g=f['neural_gate_vs_uniform_available']
        summary['audited_systems'][u]={'Mixer_vs_original_TCN':m,'fixed_fusion_vs_continued_TCN':v,'gate_vs_uniform_fusion':g}
        lines.append('| '+NAMES[u]+' | '+' | '.join(show(x) for x in (m,v,g))+' |')
    lines+=['','- 고정 융합의 일부 대조는 개선 구간을 보이지만 모든 기존 단일 모델을 대체한다는 판정은 아니다. 원천에는 각 단일 전문가 대비 대조를 모두 보존했다.',
            '- 과거 CES가 가용한 ALL_CES 결과는 무CES와 다른 조건이며 주 표에 섞지 않는다.',
            '- 자세한 TSMixer·융합 결과는 [TSMixer](b150_mixer.md), [융합 대조](b151_fusion.md)와 감사 JSON을 따른다.']
    return lines


def uncertainty_results(summary):
    if not all((HERE/'evidence'/p).exists() for p in ('b152_uncertainty.json','b152_checks.json')):return []
    a,source=audited('b152_uncertainty','b152_checks');assert tuple(a['designs'])==UNITS;summary['sources'].append(source);summary['audited_uncertainty']={}
    lines=['','## 평균 고정 불확도 대조','','같은 TCN 평균을 고정하고 분산 head의 Mirnov 입력 유무만 비교한다. 평균 온도 예측의 Mirnov 기여를 판정한 실험은 아니다. NLL 차이는 음수가 작은 손실, 폭 차이는 음수가 좁은 구간이다. 좁은 폭만으로 불확도가 개선됐다고 판정하지 않는다. 포함률은 명목 95%와 비교한다.','',
           '| 설계 | Mirnov 추가 NLL 차이 [95% 구간], 0 배제 | 평균 구간 폭 차이 eV [95% 구간], 0 배제 | Mirnov 포함 모델의 95% 구간 실제 포함률 [95% 군집 구간] |','|---|---|---|---|']
    for u in UNITS:
        m=a['results'][u+'|all']['metrics'];n=m['Mirnov_minus_BE|NLL'];w=m['Mirnov_minus_BE|width95_eV'];c=m['variance_BEMC_calibrated|coverage95'];summary['audited_uncertainty'][u]={'Mirnov_delta_NLL':n,'Mirnov_delta_width_eV':w,'Mirnov_coverage95':c}
        def cell(v):return f"{v['point']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]; "+('0 배제' if v['excludes_zero'] else '0 포함')
        coverage=f"{100*c['point']:.2f}% [{100*c['ci95'][0]:.2f}, {100*c['ci95'][1]:.2f}]"
        lines.append('| '+NAMES[u]+' | '+cell(n)+' | '+cell(w)+' | '+coverage+' |')
    lines+=['','- 명목 포함률을 만족한다고 주장하지 않는다. TRAIN 내부 보정은 backbone까지 독립인 전체 파이프라인 보정이 아니며, 보고값 예측 오차와 물리 계측 불확도를 구분한다.',
            '- 앙상블 분산의 수치 안정성 수정은 재학습 없이 원래 허용오차로 재검증했다. 실패했던 파생 출력과 수정 이력은 보존돼 있다.',
            '- 전체 raw/calibrated 분포·오차 경보·평균 비교는 [불확도 결과](b152_uncertainty.md) 및 감사 JSON에 있다.']
    return lines


def main():
    t,ts=audited('b136_enhance','b136_checks');r,rs=audited('b147_rtstyle','b147_checks')
    assert tuple(t['designs'])==tuple(r['designs'])==UNITS
    e=es=None;epath=HERE/'evidence/b144_epicl.json';apath=HERE/'evidence/b144_checks.json'
    if epath.exists() and apath.exists():
        e,es=audited('b144_epicl','b144_checks');assert tuple(e['designs'])==UNITS
    summary={'scope':'Zero current-shot CES, Ti main; four stored internal validation units; existing retained segments, no temperature feedback','designs':list(UNITS),'sources':[ts,rs]+([es] if es else []),'new_fit_prediction_scoring_or_bootstrap':False,'velocity_same_condition':'NOT RUN','EpICL_status':'AUDITED' if e else 'PENDING AUDIT','results':{},'latency':{}}
    primary_paths=[HERE/'evidence/b155_validation.json',HERE/'evidence/b155_checks.json']
    primary_lines=['# Ti 무CES 추정: 주 평가와 과거 개발 근거','','공통 시간순 주 평가(B155)는 이전 V1–V4 개발 평가와 구분한다.']
    if not any(p.exists() for p in primary_paths):
        summary['primary_status']='PENDING VERIFIED REPORT'
        primary_lines+=['','주 평가의 검증된 성능 보고는 아직 반영되지 않았다. [현재 방법론](METHODS.md)과 [사전등록](../../ces_prediction/experiments/PREREGISTRATION_B155.md)을 따른다.']
    else:
        primary,ps=audited('b155_validation','b155_checks');summary['primary_status']='VERIFIED';summary['sources'].append(ps)
        primary_lines+=['','## 공통 시간순 주 대조','','| 대조 | MSE 변화율 [95% 구간], 0 배제 |','|---|---|']
        for k,v in primary['contrasts'].items():primary_lines.append('| '+k+' | '+show(v)+' |')
    lines=primary_lines+['','## 과거 V1–V4 개발 결과','',
           '현재 방전의 CES 초기값과 후속 측정값을 입력하지 않는 조건이다. CES는 학습·채점용 보고값 F이며 독립 물리 참값이 아니다. 새 학습·채점·재표집 없이 검증된 집계 JSON에서 이 표를 생성했다.','',
           '## 최소 모델 비교','',
           '각 칸: MSE 변화율 점추정 [95% 방전 군집 구간], 0 포함 여부. 변화율 = 100 × (후보 MSE / 대조 MSE − 1). 음수는 후보 오차가 작다는 뜻이다. 열마다 비교 방향을 확인한다.','',
           '| 검증 설계 | TCN / fast-only 부스팅 | RTCAKENN식 앙상블 / TCN | EpICL / TCN |','|---|---|---|---|']
    for unit in UNITS:
        base=t['results'][unit+'|ZERO|all'];rt=r['results'][unit+'|all']
        assert math.isclose(base['metrics']['TCN_extended']['MSE_eV2'],rt['metrics']['TCN_extended']['MSE_eV2'],rel_tol=1e-12)
        tc=base['contrasts']['TCN_extended_vs_fast_HGB'];rc=rt['contrasts']['RTstyle_ensemble10_vs_TCN_extended'];ec=None
        if e:
            ep=e['results'][unit+'|all'];key='b136|ZERO|TCN_extended'
            assert math.isclose(base['metrics']['TCN_extended']['MSE_eV2'],ep['metrics'][key]['MSE_eV2'],rel_tol=1e-12)
            ec=ep['EpICL_contrasts'][key]
        summary['results'][unit]={'TCN_vs_HGB':tc,'RTstyle_vs_TCN':rc,'EpICL_vs_TCN':ec}
        summary['latency'][unit]=r['single_query_CPU_latency'][unit]['B136_TCN']
        lines.append(f"| {NAMES[unit]} | {show(tc)} | {show(rc)} | {show(ec) if ec else 'NOT READ'} |")
    lines+=['','- TCN의 부스팅 대비 변화 점추정은 모든 설계에서 음수지만 일부 구간은 0을 포함한다. 설계 전체를 성공/실패로 이분하지 않는다.',
            '- RTCAKENN식 적용판의 TCN 대비 변화 점추정은 모두 양수지만 모든 구간이 0을 포함한다. 이 적용판으로 교체할 개선 근거가 확인되지 않았다는 뜻이며, 원 RTCAKENN 논문의 정확도나 타당성을 반박하지 않는다.',
            '- EpICL은 사전학습 small 모델·고정 TRAIN 문맥·단일 추정기 설정의 결과다. 원래 방법 전체의 성능 상한은 아니다. 이 표의 감사 상태: '+summary['EpICL_status']+'.',
            '- 같은 센서 계열을 사용하지만 입력 표현·사전학습·학습 예산·앙상블 수가 다르다. 이 비교만으로 시간 기억의 순수 효과를 분리했다고 주장하지 않는다.','',
            '## LSTM과 단순 기준의 확인','',
            '각 칸은 같은 행의 RMSE 점추정 [95% 구간], 단위 eV이다. 구간은 저장된 MSE 구간에 제곱근을 적용한 것이며 새 재표집은 없다. 상대 차이의 판정은 위 표 및 원천 보고서를 따른다. 기존 LSTM 체크포인트도 함께 남겨 특정 모델이 모든 설계에서 최저 오차라고 오해하지 않게 한다.','',
            '| 설계 | TCN | LSTM 추가학습 | 기존 LSTM 체크포인트 | fast-only 부스팅 | TRAIN 평균 |','|---|---:|---:|---:|---:|---:|']
    for unit in UNITS:
        m=t['results'][unit+'|ZERO|all']['metrics'];a=r['results'][unit+'|all']['metrics'];keys=('TCN_extended','LSTM_extended','LSTM_B134','fast_HGB','TRAIN_mean')
        cells=[];summary['results'][unit]['stored_RMSE_eV']={}
        for k in keys:
            assert math.isclose(m[k]['MSE_eV2'],a[k]['MSE_eV2'],rel_tol=1e-12)
            ci=[math.sqrt(v) for v in a[k]['MSE_ci95']]
            summary['results'][unit]['stored_RMSE_eV'][k]={'point':m[k]['RMSE_eV'],'ci95':ci,'interval_transform':'sqrt of audited MSE interval'}
            cells.append(f"{m[k]['RMSE_eV']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]")
        lines.append('| '+NAMES[unit]+' | '+' | '.join(cells)+' |')
    lines+=['','TCN은 현재 대표 후보이며 모든 설계에서 최저 오차인 모델로 확정하지 않는다. 체크포인트/설정 선택의 불확실성과 내부 VAL 재사용을 명시한다.','',
            '## 처리 시간','',
            '서버 CPU 한 스레드의 단일 질의 입력 정규화·포장 및 TCN 실행 시간이다. 센서 획득·전송과 PCS 운용은 포함하지 않는다. 중앙값/p99는 지연 분포이며 정확도 효과의 신뢰구간이 아니다.','',
            '| 설계 | 중앙값 ms | p99 ms |','|---|---:|---:|']
    for unit in UNITS:
        z=summary['latency'][unit];lines.append(f"| {NAMES[unit]} | {z['p50_ms']:.3f} | {z['p99_ms']:.3f} |")
    lines+=continued_results(summary)
    lines+=system_results(summary)
    lines+=uncertainty_results(summary)
    lines+=['','## 현재 주장의 경계','',
            '- 네 설계의 전체 평가 행을 보고한다. 각 그림의 방전 하나로 해당 설계 전체를 판정하지 않는다.',
            '- 기존 연속 구간의 시작부터 CES 없이 재생한 결과다. 큰 시간 공백의 상태 초기화가 있어 방전 전체 무중단 운용의 입증은 아직 아니다.',
            '- 내부 VAL을 반복 사용한 탐색 결과이며, 손대지 않은 새 TEST나 실제 결측 위치의 알려지지 않은 물리 정답에 대한 검증은 아니다.',
            '- Ti가 본문 표적이다. 같은 무CES 조건의 회전 예측은 NOT RUN이다. 과거 이력 입력 조건의 회전 결과를 이 조건의 실패로 옮겨 쓰지 않는다.',
            '- 실패 원인은 아직 분리하지 않았다. CES 산포, 센서 범위 이동, 모델 편향을 근거 없이 하나의 원인으로 확정하지 않는다.','',
            '## 그림과 원천','',
            '- 그림: [네 설계의 예시](../../data/current/figures/tcn_zero_overview.png), [시작 구간 확대](../../data/current/figures/tcn_zero_detail.png). 로컬 ignored 데이터이며 원자료 관측 추적을 공개 저장소에 복사하지 않는다.',
            '- 상세 출처를 확인할 때만 [SOURCES.md](SOURCES.md) 및 [summary.json](summary.json)을 연다. 기본 독서는 이 결과와 [README.md](README.md), [NEXT.md](NEXT.md)로 충분하다.','']
    if summary['primary_status']=='VERIFIED':
        historical=lines.index('## 과거 V1–V4 개발 결과')
        archive_path=ROOT/'archive/legacy_docs/paper/development_results_generated.md'
        archive_path.write_text('# 과거 개발 결과 — 생성된 보관본\n\n'+'\n'.join(lines[historical+1:]),encoding='utf8')
        current=None
        current_paths=[HERE/'evidence/b156_current_tcn.json',HERE/'evidence/b156_checks.json']
        if any(p.exists() for p in current_paths):
            assert all(p.exists() for p in current_paths),'Incomplete B156 import'
            current,cs=audited('b156_current_tcn','b156_checks');summary['sources'].append(cs)
            assert current['support_sha256']==primary['support_sha256']
        from claim_report import render
        (HERE/'CLAIMS.md').write_text(render(primary,current),encoding='utf8')
        from subexperiment_results import render as render_subexperiments
        (HERE/'SUBEXPERIMENTS.md').write_text(render_subexperiments(),encoding='utf8')
        labels={'TCN':'BES/ECEI 이력 TCN','LSTM':'LSTM','Mixer':'Mixer','Snapshot':'순간값 MLP',
                'TCN_BES':'BES-only TCN','TCN_ECEI':'ECEI-only TCN','fixed_TCN_Mixer':'고정 TCN＋Mixer','TRAIN_mean':'개발 평균 상수'}
        lines=['# Ti 무CES 추정: 공통 시간순 결과','',
            '현재 방전 CES 초기값·후속 측정·온도 되먹임 없이 같은 후기 방전에서 비교했다. 검증된 새 결과만 아래에 제시한다.','',
            f"평가 {primary['rows']:,}행·{primary['clusters']}개 운전 군집. 공통 학습 길이 {primary['selection']['common_epoch']} epoch. 신경망은 지정한 모든 seed의 eV 평균.",'',
            '| 모델 | RMSE eV [95% 군집 구간] | MAE eV | 편향 eV |','|---|---|---|---|']
        for key,label in labels.items():
            m=primary['metrics'][key];lo,hi=m['RMSE_ci95']
            lines.append(f"| {label} | {m['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}] | {m['MAE_eV']:.1f} | {m['bias_eV']:+.1f} |")
        conditions,condition_meta=audited('b157_claims','b157_checks')
        fusion,fusion_meta=audited('b158_reference','b158_checks')
        assert conditions['base_report_sha256']==fusion['base_report_sha256']==ps['audited_sha256']
        assert fusion['support_sha256']==primary['support_sha256']
        summary['sources'].extend([condition_meta,fusion_meta])
        if current is not None:
            m=current['metrics']['TCN_current'];lo,hi=m['RMSE_ci95']
            lines.append(f"| 현재 센서 TCN | {m['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}] | {m['MAE_eV']:.1f} | {m['bias_eV']:+.1f} |")
        m=fusion['fusion_TCN_LSTM']['TCN'];lo,hi=m['candidate_RMSE_ci95']
        assert m['rows']==primary['rows'] and m['groups']==primary['clusters']
        lines.append(f"| 고정 TCN＋LSTM | {m['candidate_RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}] | {m['candidate_MAE_eV']:.1f} | {m['candidate_bias_eV']:+.1f} |")
        lines+=['','## 대응 대조','',
            '변화율 = 100 × (후보 MSE / 기준 MSE − 1). 음수는 후보 오차가 작다는 뜻이다. 모든 구간은 고정 모델·관측 군집에 조건부다.','',
            '| 후보 / 기준 | MSE 변화율 [95% 구간], 0 배제 |','|---|---|']
        for key,v in primary['contrasts'].items():
            if 'HGB' not in key:lines.append('| '+' / '.join(labels.get(k,k) for k in key.split('_vs_'))+' | '+show(v)+' |')
        if current is not None:
            lines.append('| BES/ECEI 이력 TCN / 현재 센서 TCN | '+show(current['contrasts']['TCN_vs_TCN_current'])+' |')
        for key,value in fusion['fusion_TCN_LSTM'].items():
            lines.append('| 고정 TCN＋LSTM / '+labels.get(key,key)+' | '+show(value)+' |')
        lines+=['','## 과거 CES를 받는 GP 참조','',
            'GP만 명시한 지연 이전의 과거 CES를 받는다. 무CES 신경망과 입력 조건이 다르며, 각 지연의 적용 가능 행에서 대응 비교한다.','',
            '| GP 지연 ms | 대응 행 | TCN RMSE eV | GP RMSE eV | TCN / GP MSE 변화율 [95% 구간], 0 배제 |','|---|---|---|---|---|']
        for delay,value in fusion['causal_GP_references'].items():
            lines.append(f"| {delay} | {value['rows']:,} | {value['candidate_RMSE_eV']:.1f} | {value['reference_RMSE_eV']:.1f} | {show(value)} |")
        lines+=['','## 주장별 해석과 남은 작업','',
            '- [주장별 근거](CLAIMS.md): 절대 정확도·과거 센서·진단별 정보·시간 표현·고정 결합을 나누어 해석한다.',
            '- 동일 구조 현재 센서 TCN 대조는 '+('검증 완료.' if current is not None else '추가 학습·검증 중이다.'),
            '- 정보 제거 손실을 같은 완성형 TCN 기준으로 비교하고, 초기 구간·센서 변화·입력 분포·평가 시간대별 작동 범위를 탐색 분석한다.',
            '- [과거 V1–V4 개발 결과](../../archive/legacy_docs/paper/development_results_generated.md)는 별도로 보관한다. 새 공통 평가와 합치거나 반복 검증으로 세지 않는다.',
            '- 새 평가도 이전에 연구한 캠페인의 일부다. 독립 캠페인 또는 실제 PCS 운용 검증으로 부르지 않는다.','']
    (HERE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('Generated compact paper results; audited existing aggregates only')


if __name__=='__main__':main()
