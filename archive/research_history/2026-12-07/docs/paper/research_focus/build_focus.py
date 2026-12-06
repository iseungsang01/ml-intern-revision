"""Present already audited aggregate results; no fitting/scoring/resampling."""
from pathlib import Path
import hashlib,json,math

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
UNITS=('V1_r2_k0','V2_s1_k0','V3_q3','V4a')
LABELS={'V1_r2_k0':'V1','V2_s1_k0':'V2','V3_q3':'V3','V4a':'V4'}


def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))


def audited(stem,check):
    p=ROOT/'docs/paper'/f'{stem}.json';a=read(ROOT/'docs/paper'/f'{check}.json');raw=p.read_bytes()
    assert a['all_pass'] and a['report_sha256'] in (sha(raw),sha(raw.replace(b'\r\n',b'\n')))
    return read(p),{'path':str(p.relative_to(ROOT)).replace('\\','/'),'audit':f'docs/paper/{check}.json','audited_sha256':a['report_sha256'],'checkout_newline_normalization_only':sha(raw)!=a['report_sha256']}


def contrast(v):
    p=v['MSE_change_percent'];lo,hi=v['ci95']
    assert v['excludes_zero']==bool(lo>0 or hi<0)
    return f'{p:+.2f}% [{lo:+.2f}, {hi:+.2f}]; '+('0 배제' if v['excludes_zero'] else '0 포함')


def main():
    b,bs=audited('b136_enhance','b136_checks');r,rs=audited('b147_rtstyle','b147_checks')
    assert tuple(b['designs'])==tuple(r['designs'])==UNITS
    summary={'scope':'Ti main; zero current-shot CES from start; minimal necessary comparisons; velocity supplementary only with matching evaluated evidence, otherwise future work','source_reports':[bs,rs],'designs':list(UNITS),'results':{},'velocity_zero_CES':'NOT RUN in current candidate comparison','EpICL':'PENDING FINAL AUDIT','new_fits':False,'new_scoring_or_resampling':False}
    lines=['# 현재 연구 요약: CES 없이 빠른 센서로 이온 온도 연속 추정','',
           '저자 선택 반영: 현재 방전의 CES 초기값과 후속 측정값을 입력하지 않고, 빠른 센서로 해당 시점의 Ti를 추정한다. 본문은 Ti, 회전은 근거가 있는 보충 결과 또는 향후 과제로 제한한다. 논문 핵심 질문에 필요한 모델·대조·검증만 유지하며, 아래 숫자는 기존 검증된 결과 JSON에서 생성한다.','',
           '## 연구 질문과 남길 모델','',
           '| 질문 | 남길 비교·검증 | 위치 |','|---|---|---|',
           '| CES 없이 Ti를 얼마나 정확하게 추정하는가? | 현재 TCN 후보, fast-only 부스팅, RTCAKENN식 센서 결합 적용판 | 본문 주 표 |',
           '| 다른 모델에서도 결과가 유지되는가? | LSTM 및 이미 실행 중인 EpICL을 압축 비교표로 보고. 동일 시나리오 결과를 선택적으로 숨기지 않음 | 본문 간단 표 또는 보충 전체 표 |',
           '| 어떤 진단이 정보를 제공하는가? | 같은 무CES 학습 조건의 BES만 / ECEI만 / 둘 다 대조 | 최소 추가 검증 후보; 아직 완료 근거 없음 |',
           '| 방전이 바뀌어도 성립하는가? | 네 검증 설계 전체, 방전 군집 구간, 방전별 분포 | 본문 |',
           '| 연속 운용 중 어디에서 어긋나는가? | 시작 직후부터 시간 구간별 오차와 모든 평가 방전의 분포. 예시 그림은 설명용 | 본문 |',
           '| 처리 예산에 들어오는가? | 단일 질의 전처리·모델 지연; 실제 획득·전송은 별도 | 본문 및 한계 |','',
           'TCN은 현재 대표 후보이며, 모든 방전·설계에서 최저 오차인 모델이라는 뜻이 아니다. LSTM 또는 EpICL 결과가 다른 양상을 보이면 그대로 보고한다. RTCAKENN 적용판은 보유 센서와 단일 출력에 맞췄으며 원 논문의 풍부한 진단 입력·공간 출력·학습을 재현하지 않는다. 부스팅과 TCN도 입력 표현 및 학습 이력이 달라 시간 기억만의 순수 효과로 단정할 수 없다.','',
           '## 완료된 핵심 정확도 결과','',
           'MSE 변화율 = 100 × (후보 MSE / 대조 MSE − 1). 음수는 후보의 오차가 작다는 뜻이다. 각 칸은 점추정 [95% 구간]과 0 포함 여부이다. 두 열의 비교 방향이 다르므로 부호를 혼동하지 않는다.','',
           '| 검증 설계 | TCN / fast-only 부스팅 | RTCAKENN식 앙상블 / TCN |','|---|---|---|']
    for unit in UNITS:
        x=b['results'][unit+'|ZERO|all']['contrasts']['TCN_extended_vs_fast_HGB'];y=r['results'][unit+'|all']['contrasts']['RTstyle_ensemble10_vs_TCN_extended']
        assert math.isclose(b['results'][unit+'|ZERO|all']['metrics']['TCN_extended']['MSE_eV2'],r['results'][unit+'|all']['metrics']['TCN_extended']['MSE_eV2'],rel_tol=1e-12)
        summary['results'][unit]={'TCN_vs_fast_HGB':x,'RTstyle_ensemble_vs_TCN':y,'latency_TCN':r['single_query_CPU_latency'][unit]['B136_TCN']}
        lines.append(f'| {LABELS[unit]} | {contrast(x)} | {contrast(y)} |')
    lines+=['','TCN의 부스팅 대비 MSE 변화 점추정은 모든 설계에서 음수이며, 구간이 0을 포함하는 설계도 있다. RTCAKENN식 앙상블의 TCN 대비 변화 점추정은 모든 설계에서 양수지만 모든 구간이 0을 포함한다. 따라서 해당 적용판으로 TCN을 교체할 개선 근거는 확인되지 않았으며, 원 RTCAKENN의 오류나 TCN의 확정적 우월성을 뜻하지 않는다.','',
            '## 측정된 처리 시간','',
            '서버 CPU 한 스레드에서 현재 입력 정규화·포장과 모델을 포함한 단일 질의 지연이다. 중앙값과 p99는 지연 분포 요약이며, 정확도 효과의 95% 군집 구간과 다르다. 센서 획득·전송 및 PCS 적용 시간은 포함하지 않는다.','',
            '| 검증 설계 | TCN 중앙값 ms | TCN p99 ms |','|---|---:|---:|']
    for unit in UNITS:
        x=summary['results'][unit]['latency_TCN'];lines.append(f"| {LABELS[unit]} | {x['p50_ms']:.3f} | {x['p99_ms']:.3f} |")
    ep=ROOT/'docs/paper/b144_epicl.json';ea=ROOT/'docs/paper/b144_checks.json'
    if ep.exists() and ea.exists():
        e,es=audited('b144_epicl','b144_checks');summary['source_reports'].append(es);summary['EpICL']='AUDITED';summary['EpICL_results']={u:e['results'][u+'|all'] for u in UNITS}
    lines+=['','## 평가 범위와 남은 최소 확인','',
            '- 현재 검증은 실제 빠른 센서가 있는 원래 연속 구간을 처음부터 재생한다. 원래 큰 시간 공백에서 상태가 초기화되므로, 이를 방전 전체 무중단 운용으로 쓰지 않는다. 방전 시작~종료 범위와 공백 처리·상태 초기화를 확인하는 연속 운용 점검이 남아 있다.',
            '- CES는 학습·채점용 보고값 F이며 독립 물리 참값이 아니다. 실제 CES 결측 위치의 정확도는 정답이 없어 직접 검증하지 못한다.',
            '- 네 패널의 각 방전 하나로 검증 설계의 성패를 판정하지 않는다. 전체 평가 방전의 오차와 구간을 사용한다.',
            '- 현재 데이터의 내부 VAL을 반복 사용한 탐색 결과다. 새로운 손대지 않은 평가라고 서술하지 않는다.',
            '- 다른 실험 조건에서 수행한 BES/ECEI 대조를 무CES 조건의 진단 기여 증거로 옮겨 쓰지 않는다. 같은 조건의 센서 제거 대조는 별도 사전등록이 필요하다.',
            '- 모델·센서 대조를 제외한 대규모 구조 탐색, 새 GP 이론·PINN 확장은 현재 최소 실험 묶음에서 제외한다. 기존 결과·등록·실패 이력은 보존한다.',
            '- EpICL 상태: '+summary['EpICL']+'. 완료된 독립 감사가 있을 때만 표에 합친다. 이 문서 생성기를 다시 실행하면 검증된 결과를 가져온다.','',
            '## 회전 속도의 배치','',
            'Ti가 본문 표적이다. 현재 무CES 모델 비교에서 회전 속도는 NOT RUN이며, 이 조건에서 실패한 것으로 쓰지 않는다. 과거 CES 이력을 사용한 회전 결과가 있다면 입력 조건과 해당 한계를 명시한 보충 결과로만 보고한다. 재분석 없이 과거 결과를 무CES 성능으로 전용하지 않는다.',
            '',
            '같은 무CES 조건의 회전 결과가 실제로 확보되어 정확도가 제한적이라면, 보충 자료에 전체 평가와 구간을 제시하고 Discussion에서 확장 한계를 논의할 수 있다. 결과가 없는 현재는 Discussion/Future work에서 미검증 확장 과제로 적는 것이 맞다. 회전 부진의 원인을 토크 입력 부재로 확정하려면 그 입력의 추가 대조가 필요하다. 본문 서술을 위해 회전 학습을 자동 추가하지 않는다.','',
            '## 본문에서 제외하고 보관할 결과','',
            '실제 CES 이력이 필요한 GP+fast와 일반 결측 복원, CES 초기값을 준 oracle 운용, 미래 CES를 쓰는 보간, 과거의 물리 제약·잔차 구조 탐색, 실패한 실행·무효화된 배치는 저장소에서 보존한다. 무CES 주 비교표의 동등한 대조군이나 이번 주장의 근거로 사용하지 않는다.','',
            '## 자료 추적용 출처','',
            '- 정확도: `docs/paper/b136_enhance.json` 및 `b136_checks.json`.',
            '- 선행 방식 적용판·동일 행 대조·처리 시간: `docs/paper/b147_rtstyle.json` 및 `b147_checks.json`.',
            '- EpICL 완료 시: `docs/paper/b144_epicl.json` 및 `b144_checks.json`.',
            '- 시나리오 그림: ignored `data/.b146/tcn_zero_overview.png`, `tcn_zero_detail.png`, `manifest.json`.',
            '- 문헌 입력·실시간 조건: `docs/reference/realtime_ion_comparison_20261206.md`.',
            '- JSON 전사·출처 검사는 이 생성기가 수행한다. 새 fit, 예측, 재표집 또는 통계적 모델 선택은 수행하지 않았다. 기존 Claude API 인증 실패로 외부 자문은 확보되지 않았으며 승인으로 간주하지 않는다.','']
    HERE.mkdir(exist_ok=True)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (HERE/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf8')
    print('Generated research focus from audited aggregate reports; no new fits or scoring')


if __name__=='__main__':main()
