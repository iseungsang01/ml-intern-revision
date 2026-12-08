"""Render verified conditional, fusion and GP-reference evidence; no scoring."""
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parent


def load_reports():
    import build_results as B
    base,meta=B.audited('b155_validation','b155_checks')
    current,current_meta=B.audited('b156_current_tcn','b156_checks')
    conditions,_=B.audited('b157_claims','b157_checks')
    reference,_=B.audited('b158_reference','b158_checks')
    assert conditions['base_report_sha256']==reference['base_report_sha256']==meta['audited_sha256']
    assert reference['support_sha256']==base['support_sha256']
    assert conditions['current_report_sha256']==current_meta['audited_sha256']
    assert current['support_sha256']==base['support_sha256']
    return conditions,reference


def effect(v):
    lo,hi=v['ci95'];assert v['excludes_zero']==bool(lo>0 or hi<0)
    return f"{v['MSE_change_percent']:+.2f}% [{lo:+.2f}, {hi:+.2f}]; "+('yes' if v['excludes_zero'] else 'no')


def prose_effect(value):
    return effect(value).partition(';')[0]


def render():
    c,r=load_reports()
    lines=['# TCN 설명을 위한 하위 실험','',
        '모든 수치는 검증된 JSON에서 생성한다. 조건 분석과 GP 사례 선택은 전체 평가 결과를 확인한 뒤 설계한 탐색 분석이다.','',
        '## 1. 시간 이력과 진단별 정보','',
        '완성형 BES/ECEI 이력 TCN을 같은 분모로 두고 정보를 제거한 모델의 MSE 증가율을 비교한다. 양수는 제거 후 오차가 커졌다는 뜻이다. 성분 간 상호작용이 있으므로 아래 효과를 더하지 않는다.','',
        '| 조건 | 행 / 군집 | 과거 센서 제거 | BES 제거 | ECEI 제거 |',
        '|---|---|---|---|---|']
    for name,cell in c['cells'].items():
        values=[effect(cell['component_removal_penalties'][key]) for key in ('past_sensors','BES','ECEI')] if cell['rows'] else ['NO SCORED ROWS']*3
        lines.append('| '+name+f" | {cell['rows']:,} / {cell['groups']} | "+' | '.join(values)+' |')
    lines+=['','각 셀의 yes/no는 95% 구간의 0 배제 여부다. 최소 지지집합을 충족하지 못한 셀은 설명용이며 확정적 조건 효과로 해석하지 않는다.','',
        '전체 행에서 제거 손실의 차이도 같은 군집 표본으로 비교한다. 이는 정보 성분의 독립적 물리 기여량이 아니라 고정된 TCN 학습 절차의 대조다.','',
        '| 제거 손실 차이 | 차이 %p [95% 구간]; 0 배제 |','|---|---|']
    for key,v in c['cells']['all']['paired_penalty_ordering'].items():
        lo,hi=v['ci95'];assert v['excludes_zero']==bool(lo>0 or hi<0)
        lines.append(f"| {key} | {v['penalty_difference_percent']:+.2f} [{lo:+.2f}, {hi:+.2f}]; "+('yes' if v['excludes_zero'] else 'no')+' |')
    lines+=['',
        '## 2. 고정 TCN＋LSTM 결합','',
        '같은 평가 행에서 각 계열의 seed 평균을 절반씩 더한다. 새 가중치·전환 시점은 적합하지 않는다.','',
        '| 기준 모델 | 결합 / 기준 MSE 변화율 [95% 구간]; 0 배제 |','|---|---|']
    for key,v in r['fusion_TCN_LSTM'].items():lines.append('| '+key+' | '+effect(v)+' |')
    lines+=['','## 3. 과거 CES를 받는 GP 참조','',
        'TCN은 현재 방전 CES를 전혀 받지 않는다. GP는 명시한 지연 이전의 실제 CES를 최대 16점 받는다. 따라서 같은 입력의 알고리즘 대결이나 실시간 무CES GP로 해석하지 않는다.','',
        '| GP 지연 ms | 대응 행 / 군집 | TCN RMSE eV | GP RMSE eV | TCN / GP MSE 변화율 [95% 구간]; 0 배제 |',
        '|---|---|---|---|---|']
    for delay,v in r['causal_GP_references'].items():
        lines.append(f"| {delay} | {v['rows']:,} / {v['groups']} | {v['candidate_RMSE_eV']:.1f} | {v['reference_RMSE_eV']:.1f} | {effect(v)} |")
    lines+=['','전체 평가에서는 GP의 RMSE 점추정이 더 작다. 아래 두 사례의 TCN 감소를 전체 집합의 결과로 확대하지 않는다.','']
    for i,v in enumerate(r['selected_examples'],1):
        lines += [f"### 사례 {i}: shot {v['shot']}",'',
            f"GP 지연 {v['selected_delay_ms']} ms, 대응 {v['paired_rows']}행, TCN / GP MSE 변화율 {v['selected_MSE_change_percent']:+.2f}%.",'',
            f"![TCN과 GP 사례 {i}](../../data/current/figures/gp_reference/gp_case_{i}.png)",'']
    lines+=['## 4. 현재 가능한 설명과 다음 식별 대조','',
        '- 과거 센서 제거 대조는 시간 정보의 예측 기여를 확인한다. 보고값의 개별 튐을 매끄럽게 만든다는 관찰만으로 물리적 잡음을 제거했다고 주장하지 않는다.',
        '- BES/ECEI 제거 대조는 같은 학습 절차에서의 조건부 기여다. ECEI의 전체 점추정이 불리하더라도 모든 시간대에서 무의미하다는 결론은 성립하지 않는다.',
        '- NBI 단독 / NBI＋BES가 빔 상태 이후 BES의 추가 정보를 묻는다. BES / BES＋Mirnov 및 BES＋ECEI / 세 진단 결합은 자기 요동의 증분을 묻는다. 이 추가 학습이 완료되기 전에는 빔 블립을 주원인으로 단정하지 않는다.',
        '- GP는 CES 보고값을 직접 조건화하므로 직전 튐의 영향이 후속 추정에 나타날 수 있다. 현재 그림은 그런 거동을 보여주는 예시다. 각 튐이 실제 온도 변화인지 피팅 오차인지는 별도 진단 검증이 필요하다.','']
    return '\n'.join(lines)


def tokens(table):
    c,r=load_reports();fusion=r['fusion_TCN_LSTM'];gp=r['causal_GP_references']
    import build_results as B
    current,_=B.audited('b156_current_tcn','b156_checks')
    primary,_=B.audited('b155_validation','b155_checks')
    temporal=current['contrasts']['TCN_vs_TCN_current']
    early=c['cells']['elapsed_0_0.1']['component_removal_penalties']['BES']
    late=c['cells']['chronological_3']['component_removal_penalties']['past_sensors']
    lo,hi=temporal['cluster_equal_ci95']
    group=f"{temporal['cluster_equal_MSE_change_percent']:+.2f}% [{lo:+.2f}, {hi:+.2f}]"
    interpretation=(
        'The matched history/current-sensor contrast separates temporal availability from architecture. '
        f"Its row-weighted MSE change is {prose_effect(temporal)}, while the group-equal change is {group}. "
        'The different interval conclusions show that the distribution of labelled rows across groups matters. '
        'The following whole-cohort removals quantify the contribution of each information source under the fixed fitting procedure.')
    interpretation_ko=(
        '같은 TCN의 이력/현재 센서 대조는 시간 가용성과 구조 차이를 분리한다. '
        f"행 가중 MSE 변화율은 {prose_effect(temporal)}, 군집 균등 변화율은 {group}다. "
        '구간 판정의 차이는 군집별 라벨 행 수가 해석에 영향을 준다는 뜻이다. '
        '아래 전체 집합 대조는 같은 학습 절차에서 각 정보를 제거했을 때의 오차 변화를 보여준다.')
    def reference_block(ko):
        labels={'TCN':'TCN','LSTM':'LSTM','fixed_TCN_Mixer':'TCN + Mixer','TCN_BES':'BES-only TCN'}
        rows=[[labels[key],effect(value)] for key,value in fusion.items()]
        caption='**표 7.** 고정 TCN＋LSTM 평균의 대응 대조.' if ko else '**Table 7.** Paired contrasts for the fixed TCN/LSTM half-average.'
        return caption+'\n\n'+table(['Reference','Mixture / reference MSE change (%)'],rows)
    conditional=[]
    for key in ('past_sensors','BES','ECEI'):
        rows=[]
        for name,cell in c['cells'].items():
            value=effect(cell['component_removal_penalties'][key]) if cell['rows'] else 'NO SCORED ROWS'
            rows.append([name.replace('_',' '),f"{cell['rows']} / {cell['groups']}",value])
        conditional.append('**'+key.replace('_',' ')+' removal.**\n\n'+table(['Condition','Rows / groups','Removal MSE change (%)'],rows))
    conditional='\n\n'.join(conditional)
    m=primary['metrics']['TCN'];lo,hi=m['RMSE_ci95'];bes=primary['metrics']['TCN_BES']
    abstract=(f"Across {primary['rows']:,} later-cohort rows, the BES/ECEI TCN has RMSE {m['RMSE_eV']:.1f} eV "
        f"[{lo:.1f}, {hi:.1f}], compared with {bes['RMSE_eV']:.1f} eV for the BES-only TCN. "
        f"Adding sensor history within the matched TCN changes row-weighted MSE by {prose_effect(temporal)}. "
        'Paired information removals distinguish usable sensor information from universal architecture or modality claims.')
    abstract_ko=(f"후기 집합 {primary['rows']:,}행에서 BES/ECEI TCN의 RMSE는 {m['RMSE_eV']:.1f} eV "
        f"[{lo:.1f}, {hi:.1f}], BES-only TCN은 {bes['RMSE_eV']:.1f} eV다. "
        f"같은 TCN에 센서 이력을 추가한 행 가중 MSE 변화율은 {prose_effect(temporal)}다. "
        '대응 정보 제거 대조로 실제 활용되는 센서 정보와 구조·진단의 보편적 우열 주장을 구분한다.')
    names={'past_sensors_minus_BES':'History removal - BES removal',
        'past_sensors_minus_ECEI':'History removal - ECEI removal',
        'BES_minus_ECEI':'BES removal - ECEI removal'}
    ordering=[]
    for key,value in c['cells']['all']['paired_penalty_ordering'].items():
        lo,hi=value['ci95'];assert value['excludes_zero']==bool(lo>0 or hi<0)
        flag='yes' if value['excludes_zero'] else 'no'
        ordering.append([names[key],f"{value['penalty_difference_percent']:+.2f} [{lo:+.2f}, {hi:+.2f}]; {flag}"])
    return dict(REFERENCE_RESULTS=reference_block(False),REFERENCE_RESULTS_KO=reference_block(True),
        CONDITIONAL_RESULTS_TABLE=conditional,INTERPRETATION_RESULTS=interpretation,INTERPRETATION_RESULTS_KO=interpretation_ko,
        ABSTRACT_OUTCOME=abstract,ABSTRACT_OUTCOME_KO=abstract_ko,
        COMPONENT_ORDER_TABLE=table(['Paired removal contrast','Penalty difference (percentage points)'],ordering),
        FULL_ABLATION_TABLE=table(['Removed information','Removal MSE change (%)'],[[label,effect(c['cells']['all']['component_removal_penalties'][key])] for key,label in [('past_sensors','Past sensor samples'),('BES','BES'),('ECEI','ECEI')]]))


if __name__=='__main__':
    (HERE/'SUBEXPERIMENTS.md').write_text(render(),encoding='utf8')
    print('Generated audited subexperiment evidence; no new scoring')
