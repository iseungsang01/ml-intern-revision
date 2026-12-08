"""Generate concise claim/evidence statements from verified reports only."""
from pathlib import Path

HERE=Path(__file__).resolve().parent


def render(base,current=None):
    def interval(value):return f"{value[0]:+.2f}, {value[1]:+.2f}"
    def effect(v):
        lo,hi=v['ci95'];assert v['excludes_zero']==bool(lo>0 or hi<0)
        return f"{v['MSE_change_percent']:+.2f}% [{interval(v['ci95'])}]; "+('0 배제' if v['excludes_zero'] else '0 포함')
    def verdict(v):
        lo,hi=v['ci95']
        return '오차 감소 방향의 구간' if hi<0 else '오차 증가 방향의 구간' if lo>0 else '차이 불분명'
    names={'TCN':'BES/ECEI 이력 TCN','LSTM':'LSTM','Mixer':'Mixer','Snapshot':'순간값 MLP',
        'TCN_BES':'BES-only TCN','TCN_ECEI':'ECEI-only TCN','fixed_TCN_Mixer':'고정 TCN＋Mixer','TRAIN_mean':'개발 평균 상수'}
    lines=['# 주장별 근거와 현재 결과','',
        '현재 방전 CES 초기값·후속값·온도 되먹임 없이 추정한다. 아래는 같은 후기 채점 행의 검증된 결과다. 과거 V1–V4와 섞지 않는다.','',
        f"평가: 유한 정제 F {base['rows']:,}행, {base['clusters']}개 운전 군집, 공통 {base['selection']['common_epoch']} epoch, 신경망 계열별 모든 지정 seed 평균.",'',
        '## 1. 절대 정확도: 무엇을 얼마나 추정하는가','',
        '| 모델 | RMSE eV [95% 군집 구간] | MAE eV | 편향 eV |','|---|---|---|---|']
    for key,label in names.items():
        m=base['metrics'][key];lo,hi=m['RMSE_ci95']
        lines.append(f"| {label} | {m['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}] | {m['MAE_eV']:.1f} | {m['bias_eV']:+.1f} |")
    lines+=['','이 표는 CES 보고값에 대한 오차를 정량화한다. 제어에 충분한 정확도나 실제 미관측 프레임의 물리 참값 정확도를 별도로 입증한 것은 아니다.','',
        '## 2. 과거 센서 정보: 같은 TCN에서 무엇을 더 얻는가','',
        '하위 실험: 같은 구조·초기화·학습 자료·업데이트·시계·가용성 정보를 유지하고 과거 BES/ECEI 값만 제거한 TCN과 비교한다.']
    if current is None:lines+=['','추가 대조 학습·검증 진행 중. 현재는 시간 정보의 순수 증분 수치를 확정하지 않는다.']
    else:
        v=current['contrasts']['TCN_vs_TCN_current'];lines+=['','이력 TCN / 현재 센서 TCN: '+effect(v)+' — '+verdict(v)+'.']
    lines+=['','## 3. 진단별 정보: 두 진단이 각각 무엇을 더하는가','',
        '| 하위 실험 | MSE 변화율 [95% 구간] | 현재 해석 |','|---|---|---|']
    for key,label in [('TCN_vs_TCN_BES','BES에 ECEI 추가'),('TCN_vs_TCN_ECEI','ECEI에 BES 추가')]:
        v=base['contrasts'][key];lines.append('| '+label+' | '+effect(v)+' | '+verdict(v)+' |')
    lines+=['','행 가중 주 지표와 함께 군집 균등 지표를 확인한다. 현재 결과만으로 두 진단 결합이 모든 조건에서 필요하다고 서술하지 않는다.','',
        '## 4. 시간 표현: 구조를 바꾸면 얼마나 달라지는가','',
        '| 하위 실험 | MSE 변화율 [95% 구간] | 현재 해석 |','|---|---|---|']
    for key,label in [('TCN_vs_LSTM','TCN / LSTM'),('TCN_vs_Mixer','TCN / Mixer'),('TCN_vs_Snapshot','TCN / 순간값 MLP')]:
        v=base['contrasts'][key];lines.append('| '+label+' | '+effect(v)+' | '+verdict(v)+' |')
    lines+=['','순간값 MLP 비교는 구조와 이력 가용성이 함께 달라지는 시스템 대조다. 같은 TCN의 이력 제거 대조를 대신하지 않는다.','',
        '## 5. 결합: 구성원 각각보다 어떤 추가 효과가 있는가','',
        '| 하위 실험 | MSE 변화율 [95% 구간] | 현재 해석 |','|---|---|---|']
    for key,label in [('fixed_TCN_Mixer_vs_TCN','고정 결합 / TCN'),('fixed_TCN_Mixer_vs_Mixer','고정 결합 / Mixer')]:
        v=base['contrasts'][key];lines.append('| '+label+' | '+effect(v)+' | '+verdict(v)+' |')
    lines+=['','한 구성원 대비 감소만으로 결합이 전체 후보 중 최선이라고 하지 않는다. 현재 BES-only TCN의 RMSE 점추정도 함께 보고한다.','',
        '## 공통 질문: 어디서 얼마나, 무엇이 가장 가치 있는가','',
        '- 같은 완성형 TCN을 기준으로 과거 센서 제거·BES 제거·ECEI 제거에 따른 오차 증가율을 비교한다. 분모가 다른 개선율을 그대로 순위화하거나 더하지 않는다.',
        '- 제거 손실 차이도 같은 군집 재표집으로 직접 비교한다. 그 구간이 0을 포함하면 기여 순위를 확정하지 않는다.',
        '- 초기 경과 시간, 개발 자료로 정한 센서 변화량, 학습 센서 분포 안/밖, 후기 평가의 시간순 군집 구간을 따로 평가한다. 각 조건의 행·군집 수와 대응 변화량을 함께 보고한다.',
        '- 이 조건별 분석은 전체 B155 결과 확인 후 설계한 탐색 분석이다. 유리한 조건을 고르거나 새 모델·전환 규칙을 학습하지 않는다.',
        '- [하위 실험 전체 표와 GP 사례](SUBEXPERIMENTS.md)에 조건별 제거 손실·고정 TCN＋LSTM 결합·과거 CES GP 참조를 함께 보고한다. NBI·Mirnov 추가 대조로 빔 상태와 자기 요동의 기여를 분리한다.','',
        '모든 구간은 고정 예측기와 관측 군집에 조건부다. 새로운 캠페인이나 사전에 고정한 다른 학습·입력 절차는 현재의 불분명하거나 불리한 결과를 바꿀 수 있다.','']
    return '\n'.join(lines)


def main():
    import build_results as B
    base,_=B.audited('b155_validation','b155_checks');current=None
    paths=[HERE/'evidence/b156_current_tcn.json',HERE/'evidence/b156_checks.json']
    if any(p.exists() for p in paths):
        assert all(p.exists() for p in paths),'Incomplete B156 evidence'
        current,_=B.audited('b156_current_tcn','b156_checks')
        assert base['support_sha256']==current['support_sha256']
    (HERE/'CLAIMS.md').write_text(render(base,current),encoding='utf8')
    print('Generated claim/evidence report from audited aggregates')


if __name__=='__main__':main()
