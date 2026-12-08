"""Render the author's claim/subexperiment tree; no fits, scoring or resampling."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,html,json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def audited(stem,check):
    path=HERE/'evidence'/stem;raw=path.read_bytes();proof=read(HERE/'evidence'/check)
    assert proof['all_pass'] and proof['report_sha256'] in {
        hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()}
    return json.loads(raw)


def interval(r):
    point=r['MSE_change_percent'];lo,hi=r['ci95']
    assert bool(r['excludes_zero'])==bool(lo>0 or hi<0)
    flag='zero-out' if r['excludes_zero'] else 'zero-in'
    return f'<span class="numeric {flag}">{point:+.2f}% [{lo:+.2f}, {hi:+.2f}]</span>'


def leaf(title,status,body,children=''):
    labels={'done':'완료','partial':'부분 확인','running':'학습 중','queued':'예약','plan':'검토 후보','failed':'개선 미달','optional':'후순위'}
    return f'''<details class="node" open><summary><span class="node-title">{title}</span><span class="badge {status}">{labels[status]}</span></summary><div class="node-body">{body}{('<div class="children">'+children+'</div>') if children else ''}</div></details>'''


def section(anchor,number,title,question,content):
    return f'<section id="{anchor}"><div class="section-head"><span class="section-number">{number}</span><div><h2>{title}</h2><p>{question}</p></div></div><div class="tree">{content}</div></section>'


def result_figure(name, caption):
    path = f'../../data/current/figures/paper_baselines/baseline_{name}_ko.png'
    return (f'<figure class="paper-figure"><a href="{path}">'
            f'<img src="{path}" alt="{html.escape(caption)}" loading="lazy"></a>'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def local_result(folder):
    report = folder/'report.json'
    if not report.exists() or not (folder/'checks.json').exists():
        return None
    checks = read(folder/'checks.json')
    assert checks['all_pass'] and checks['report_sha256'] == hashlib.sha256(report.read_bytes()).hexdigest()
    return read(report)


def table(headings, rows):
    head = ''.join(f'<th scope="col">{v}</th>' for v in headings)
    body = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def change_section(report):
    rows = []
    for ms, metrics in report['results'].items():
        for key, label, unit in [('up','상승','%'),('down','하락','%'),('mae','변화량 MAE',' eV')]:
            item = metrics[key]
            result = item['contrasts']['TCN/TCN_current']
            lo, hi = result['ci95']
            diff_unit = '%p' if key != 'mae' else ' eV'
            rows.append((ms+' ms', label, f"{item['pairs']:,}",
                f"{item['models']['TCN']['value']:.2f}{unit}", f"{item['models']['TCN_current']['value']:.2f}{unit}",
                f"{result['value']:+.2f}{diff_unit} [{lo:+.2f}, {hi:+.2f}]",
                '배제' if result['excludes_zero'] else '포함'))
    contents = table(('간격','지표','측정 쌍','이력 TCN','현재 센서 TCN','차이 [95% 구간]','0'), rows)
    compare_rows = []
    for ms, metrics in report['results'].items():
        m = metrics['mae']
        d = m['contrasts']['TCN_BES/TRAIN_mean']
        lo, hi = d['ci95']
        compare_rows.append((ms+' ms',f"{m['models']['TCN_BES']['value']:.2f}", f"{m['models']['TRAIN_mean']['value']:.2f}",
                             f"{d['value']:+.2f} [{lo:+.2f}, {hi:+.2f}]",'배제' if d['excludes_zero'] else '포함'))
    extra = table(('간격','BES-only TCN','Persistence','MAE 차이 [95% 구간], eV','0'), compare_rows)
    return section('change','03','방전 내 변화 방향과 크기','온도 수준을 맞추는 것과 방전 중 변화를 따라가는 것을 구분한다.',
        leaf('같은 TCN에서 과거 센서 이력의 기여','done',
            '<p>같은 방전의 CES 실측 두 점을 짝지었다. 실측 변화가 ±100 eV 이상인 상승·하락을 따로 집계했다. 변화량 MAE는 모든 쌍에서 계산했다.</p>'
            +contents+'<p>이력이 있는 TCN은 세 간격 모두에서 방향 적중률이 높았고 변화량 MAE가 작았다.</p>')+
        leaf('BES-only TCN과 평탄한 기준의 변화량 오차','partial',extra+
            '<p>Persistence의 예측 변화량은 항상 0 eV다. BES-only TCN은 상승·하락 방향을 약 60% 맞혔지만, 변화량 MAE는 20·100 ms에서 더 컸고 300 ms 차이의 구간은 0을 포함했다.</p>'))


def main():
    primary=audited('b155_validation.json','b155_checks.json')
    current=audited('b156_current_tcn.json','b156_checks.json')
    claims=audited('b157_claims.json','b157_checks.json')
    support=audited('b160_support.json','b160_checks.json')
    changes_path=ROOT/'data/maintenance/b165_change/change_results.json'
    changes=read(changes_path) if changes_path.exists() else None
    uq=local_result(ROOT/'data/current/b163_tcn_first')
    rt=local_result(ROOT/'data/current/b162_rtstyle')
    base=support['contrasts']['TCN_BES_vs_TRAIN_mean']
    history=current['contrasts']['TCN_vs_TCN_current']
    def penalty(cell,key):return interval(claims['cells'][cell]['component_removal_penalties'][key])
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    state_path=ROOT/'data/current/b162_rtstyle/status.json'
    rt_failed=(ROOT/'data/current/b162_rtstyle/failure.json').exists()
    runtime='학습 상태 파일 없음'
    if state_path.exists():
        state=read(state_path)
        if state['phase']=='training':runtime=f"{html.escape(state['fit'])} · {state['epoch']}/{state['epochs']} epoch"
        else:runtime=html.escape(state['phase'])
    if rt_failed and not rt:
        runtime='학습 후 예측 재현 검사 실패'
    a=leaf('1-1. 센서를 쓰지 않는 기준보다 정확한가?','done',
        '<p><b>실험</b> TRAIN 평균을 계속 출력하는 persistence와 BES-only TCN을 같은 평가 행에서 비교한다.</p>'
        f'<div class="result"><span>BES-only TCN / persistence · MSE 변화율</span>{interval(base)}</div>'
        '<p class="interpret">현재 가장 분명하게 확보한 핵심 결과. 음수는 후보 모델의 MSE가 더 작음을 뜻한다.</p>')
    a+=leaf('1-2. 다른 추론 구조와 비교해도 유효한가?','partial',
        '<p>순간값 MLP·LSTM·Mixer를 같은 후기 평가 집합에서 비교했다. 구조별 차이와 고정 결합 효과를 함께 보고하며, TCN의 보편적인 우위를 전제하지 않는다.</p>')
    a+=leaf('1-3. 순간 센서 결합 적용판과 비교하면?','done' if rt else ('failed' if rt_failed else 'plan'),
        '<p><b>새 실험 B162</b> BES-only와 BES+ECEI 각각에서 TCN과 scalar 적용판을 비교한다. 같은 분할·학습 행·seed·종료점·batch·학습률 경로를 사용한다.</p>'
        '<p>원본 RTCAKENN의 평형·공간 프로파일 입력은 재현하지 않는다. 적용판과 TCN의 매개변수 수 차이를 보고하고, 시간 이력의 순수 효과는 별도의 같은-TCN 대조로 판단한다.</p>'
        f'<p class="runtime">저장 시점: {runtime}</p>'+
        ('<p class="interpret">적용판 / 동일 센서 TCN의 MSE 변화율</p>'+''.join(
            f'<div class="result"><span>{label}</span>{interval(rt["contrasts"][key])}</div>'
            for label,key in [('BES','RT_BES_vs_TCN_BES'),('BES+ECEI','RT_BE_vs_TCN')])
         if rt else '<p class="interpret">독립 검사에 통과한 비교 수치가 없다.</p>'))
    b=leaf('2-1. 과거 센서 이력이 추가 정보를 주는가?','partial',
        '<p><b>대조</b> 같은 BES/ECEI TCN에서 과거 센서값만 제거하고 현재값·시계·가용성 정보는 보존한다.</p>'
        f'<div class="result"><span>이력 TCN / 현재 센서 TCN · 전체 MSE 변화율</span>{interval(history)}</div>'
        '<p>전체 행 가중 구간은 0을 포함한다. BES-only 주 모델의 이력 효과로 그대로 옮겨 해석하지 않는다.</p>',
        leaf('2-1-1. 어느 시간대에서 이력의 기여가 나타나는가?','done',
            '<p>같은 완성형 TCN에서 이력을 제거했을 때의 MSE 증가를 고정 시간대별로 평가했다.</p>'
            f'<div class="result"><span>시작 후 0.5–1초 · 이력 제거</span>{penalty("elapsed_0.5_1","past_sensors")}</div>'
            f'<div class="result"><span>시작 후 1–3초 · 이력 제거</span>{penalty("elapsed_1_3","past_sensors")}</div>'
            '<p class="interpret">경과 시간은 보존 센서열 시작 기준이다. 온도 되먹임이나 CES 관측 중단 길이를 뜻하지 않는다. 조건별 결과는 탐색적이다.</p>')+
        leaf('2-1-2. 평균 준위인가, 시간 순서인가?','running',
            '<p>B166 · 현재값을 고정하고 과거 센서값의 순서를 섞는 대조와 과거 평균만 남기는 대조를 같은 TCN과 학습 예산으로 비교한다.</p>'))
    b+=leaf('2-2. BES와 ECEI는 각각 무엇을 제공하는가?','partial',
        '<p>BES 제거·ECEI 제거를 따로 평가했다. 진단 추가가 모든 조건에서 오차를 줄이지는 않았다.</p>',
        leaf('2-2-1. ECEI가 어떤 조건에서 도움이 되거나 방해되는가?','done',
            '<p>완성형 TCN의 ECEI 제거 효과를 센서 활동도별로 분해했다. 음수는 ECEI 제거 후 오차 감소다.</p>'
            f'<div class="result"><span>중간 활동도 · ECEI 제거</span>{penalty("activity_middle","ECEI")}</div>'
            f'<div class="result"><span>높은 활동도 · ECEI 제거</span>{penalty("activity_high","ECEI")}</div>')+
        leaf('2-2-2. ECEI의 빠른 변화와 시간 정렬이 어떤 영향을 주는가?','running',
            '<p>B166 · ECEI의 평활화·현재값 제한·지연을 각각 비교한다. 운전 시기와 ECEI 활동 수준에 따라 차이를 살펴본다.</p>'))
    auxiliary=read(HERE/'evidence/extended_chronological.json')['auxiliary']['contrasts']
    b+=leaf('2-3. 기록된 빔 정보 이후에도 BES가 기여하는가?','done',
        '<p>같은 TCN과 공통 가용성 정보에서 NBI에 BES를 추가했다.</p>'
        f'<div class="result"><span>NBI+BES / NBI</span>{interval(auxiliary["NBI_BES_vs_NBI"])}</div>'
        '<p>빔 상태가 바뀐 직후의 대응 구간은 0을 포함했다.</p>')
    b+=leaf('2-4. Mirnov가 추가 정보를 주는가?','done',
        f'<div class="result"><span>BES+Mirnov / BES</span>{interval(auxiliary["BES_MC_vs_BES"])}</div>'
        f'<div class="result"><span>BES+ECEI+Mirnov / BES+ECEI</span>{interval(auxiliary["BE_MC_vs_BE"])}</div>'
        '<p>BES 단독 기준에서 보인 감소는 군집에 같은 가중을 주면 작아진다.</p>')
    c=leaf('3-1. TRAIN에서 먼 센서 상태라서 틀리는가?','done',
        '<p>TRAIN의 다른 방전에서 센서 이력 요약이 비슷한 사례를 찾아 거리와 오차를 대조했다. 먼 사례뿐 아니라, 가까운 사례에도 큰 오차가 존재한다.</p><p class="interpret">요약 특징의 근접성 진단이며 실제 물리 상태 전체의 OOD 판정은 아니다.</p>')
    c+=leaf('비슷한 센서 상태에 서로 다른 Ti가 대응하는가?','partial' if uq else 'queued',
        '<p><b>B163 이웃 구간</b> 기존 TRAIN 이웃의 온도 산포와 고정 모델 예측값의 차이를 구간 크기에 반영한다. 현재 방전 CES 정답은 추론에 넣지 않는다.</p>'
        '<p>예상: 익숙한 입력이라도 대응 온도가 모호하면 좁은 구간을 강요하지 않는다. 실제 유효성은 보정과 평가를 분리해 검증한다.</p>')
    trust=ROOT/'data/maintenance/b168_trust'
    if (trust/'report.json').exists() and (trust/'run.log').exists():
        trust_bytes=(trust/'report.json').read_bytes()
        assert read(trust/'run.log')['report_sha256']==hashlib.sha256(trust_bytes).hexdigest()
        measurement=json.loads(trust_bytes)['results']['nearest_distance_0.50']['cells']['all']
        mae,tail=measurement['mae_eV'],measurement['large_error_rate']
        c+=leaf('추론할 때 오차가 작은 프레임을 미리 알아볼 수 있는가?','partial',
            f'<p>B168 · 보정 방전에서 정한 TRAIN 거리 기준을 평가 방전에 적용했다. 선택된 행은 전체의 {100*measurement["fraction"]:.1f}%다.</p>'+
            table(('지표','전체 프레임','선택 프레임','차이 [95% 구간]'), [
                (label,f'{scale*m["all"]:.2f}{unit}',f'{scale*m["accepted"]:.2f}{unit}',
                 f'{scale*m["difference"]:+.2f}{diff_unit} [{scale*m["paired"]["ci95"][0]:+.2f}, {scale*m["paired"]["ci95"][1]:+.2f}]')
                for label,m,scale,unit,diff_unit in [('평균절대오차',mae,1,' eV',' eV'),('400 eV 초과 오차율',tail,100,'%','%p')]])+
            '<p>선택 결과다. 실제 운용에서 이 기준으로 전체 예측 오차가 줄어드는지는 전체 프레임을 유지한 결과와 구분한다.</p>')
    c+=leaf('전체 프레임에서 오차를 줄일 수 있는가?','queued',
        '<p>B169 · 같은 BES-only TCN을 같은 예산으로 이어 학습한다. 기본 MSE, 변화량을 더한 손실, 큰 오차 항을 더한 손실을 비교한다. 평가 행은 모두 유지하고 시간대·방전 시기별 오차 기여를 확인한다.</p><p class="interpret">Elice · B166 뒤에 실행.</p>')
    d=leaf('4-1. 기존 학습 분산은 고정 폭보다 유효했는가?','failed',
        '<p><b>B161 완료</b> 같은 TCN 평균 예측에서 학습 분산 구간은 고정 폭보다 넓고 포함률도 낮았다. 초기 개선 목표를 달성하지 못했다.</p><p>평균 예측 정확도와 구간 추정 성능은 별도의 결과다. 이 실패 결과를 보존한다.</p>')
    intervals=read(HERE/'evidence/extended_chronological.json')['intervals']
    labels = dict(constant='TCN 고정 폭', conditional='경과 시간 + TRAIN 거리', neighbour_scale='TRAIN 이웃',
                  sensor_cqr='광학 센서 CQR', magnetic_cqr='Mirnov 추가 CQR', persistence='Persistence 고정 폭')
    uq_table = table(('구간 방식','실제 포함률','평균 폭','구간 점수'), [
        (labels[key], f'{100*m["coverage"]["point"]:.2f}%', f'{m["mean_width_eV"]["point"]:,.0f} eV',
         f'{m["interval_score"]["point"]:,.0f} eV')
        for key,m in {**intervals['methods'],'persistence':intervals['persistence']}.items()])
    d+=leaf('조건에 따라 폭을 조절한 결과','done',
        '<p>동일한 BES 단독 TCN 점예측에서 다섯 가지 구간을 비교하고, 같은 행의 persistence 구간을 함께 표시했다.</p>'
        +uq_table+
        '<p>TRAIN 이웃의 평균 폭이 가장 좁았다. 시간·거리 구간의 포함률과 구간 점수 점추정은 이웃 구간보다 좋았다. '
        '같은 포함률에서 고정 폭보다 좁다는 근거는 아직 없다.</p>')
    latency_path=ROOT/'data/maintenance/b164_latency/report.json'
    if latency_path.exists():
        devices=read(latency_path)['devices']
        d+=leaf('한 프레임을 처리하는 데 걸린 시간','done',
            table(('장치','중앙값','p95','p99','관측 최대'), [
                ('로컬 RTX 5060', *(f'{devices["cuda"]["total_ms"][metric]:.2f} ms'
                                    for metric in ('median','p95','p99','max')))])+
            '<p>GPU p99는 10 ms 이내였고 관측 최대는 10 ms를 넘었다. TCN 세 모델의 예측과 정확한 TRAIN 이웃 검색을 포함한다. 센서 취득과 제어계 전송은 측정 범위 밖이다.</p>')
    e=leaf('MAST에서도 같은 정보 기여가 반복되는가?','partial',
        '<p>B167 · 같은 방전의 BES와 CXRS Ti 시간 중첩을 확인했다. BES 측정 위치를 검증할 수 있는 메타데이터가 확보되면 교차 장치 대조를 진행할 수 있다.</p>')
    evidence_figures = (
        result_figure('metrics','같은 평가 프레임의 모델별 RMSE와 대응 MSE 차이') +
        result_figure('traces','개선이 큰 군집부터 제한적인 군집까지 비교한 실제 방전 파형 3개') +
        result_figure('parity','전체 평가 프레임의 예측 온도와 CES 보고 온도') +
        result_figure('groups','시간순 운전 군집별 persistence 대비 MSE 변화율')
    )
    sections=section('accuracy','01','추정 정확도','고속 센서로 실측 Ti를 얼마나 추정할 수 있는가?',evidence_figures+a)
    sections+=section('information','02','정보의 기여','어떤 정보가, 어느 조건에서 오차를 줄이는가?',b)
    if changes:
        sections+=change_section(changes)
        sections+=result_figure('change','현재값 TCN과 이력 TCN의 방향 적중률 및 변화량 절대오차')
    sections+=section('failure','04','큰 오차의 원인','낯선 입력인가, 익숙하지만 모호한 입력인가?',
                      result_figure('support','최근접 TRAIN 거리와 실제 평가 오차')+c)
    sections+=section('uncertainty','05','조건별 예측 신뢰도','포함률을 유지하면서 구간을 어디서 좁힐 수 있는가?',
                      result_figure('intervals','같은 후기 평가 행에서의 예측 구간 폭과 포함률')+d)
    sections+=section('external','06','다른 장치에서의 재현','KSTAR에서 관찰한 관계가 반복되는가?',e)
    template='''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ti 연구 주장과 검증 트리</title><style>
:root{--ink:#18283c;--muted:#607185;--line:#dce4ec;--blue:#155eac;--bg:#f3f6fa;--green:#126746}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 "Malgun Gothic","Apple SD Gothic Neo",sans-serif}a{color:var(--blue)}.layout{max-width:1440px;margin:auto;display:grid;grid-template-columns:240px minmax(0,1fr);gap:42px;padding:48px 40px}aside{position:sticky;top:32px;align-self:start}.eyebrow{font-size:11px;letter-spacing:.16em;font-weight:800;color:var(--blue)}aside h2{font-size:19px;line-height:1.5;margin:10px 0 22px}nav a{display:block;text-decoration:none;color:var(--muted);font-size:14px;padding:9px 12px;border-left:2px solid var(--line)}nav a:hover{background:#e8eff8;color:var(--blue);border-color:var(--blue)}.aside-note{font-size:12px;color:var(--muted);margin-top:24px}.hero{background:var(--ink);color:white;border-radius:18px;padding:34px 38px}.hero .eyebrow{color:#a9cfff}h1{font-size:30px;line-height:1.45;letter-spacing:-.04em;margin:12px 0}.hero p{color:#d4dfeb;margin:12px 0 0}.meta{font-size:12px;margin-top:18px!important;color:#a8bad0!important}.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:22px 0}button{border:1px solid #c8d5e2;border-radius:7px;padding:8px 13px;background:white;color:var(--ink);font:inherit;font-size:12px;cursor:pointer}button:hover{border-color:var(--blue);color:var(--blue)}.legend{margin-left:auto;font-size:12px;color:var(--muted)}.legend span{margin-left:12px}.zero-out{color:var(--green)}.zero-in{color:#866626}.summary-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0 30px}.summary-card{border:1px solid var(--line);border-radius:11px;padding:17px 19px;background:white}.summary-card b{font-size:14px;display:block}.summary-card p{margin:7px 0 0;font-size:12px;color:var(--muted)}section{scroll-margin-top:24px;margin:38px 0}.section-head{display:flex;align-items:flex-start;gap:16px;margin-bottom:18px}.section-number{font-size:13px;font-weight:800;color:var(--blue);padding:7px 10px;background:#e4edf9;border-radius:7px}.section-head h2{font-size:23px;letter-spacing:-.03em;margin:0}.section-head p{font-size:13px;color:var(--muted);margin:3px 0}.tree{border-left:2px solid #cbd8e5;margin-left:20px;padding-left:23px}.node{position:relative;background:white;border:1px solid var(--line);border-radius:10px;margin:13px 0}.node:before{content:"";position:absolute;left:-25px;top:27px;width:24px;border-top:2px solid #cbd8e5}summary{display:flex;align-items:center;gap:12px;padding:17px 20px;cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}.node-title{font-size:15px;font-weight:700;flex:1}.node-title:before{content:"+";font-size:15px;display:inline-block;width:20px;color:#8395a8}details[open]>summary .node-title:before{content:"−"}.badge{font-size:11px;border-radius:5px;padding:2px 8px;white-space:nowrap;font-weight:700;background:#eef1f5;color:#657488}.badge.done{background:#e3f2ea;color:#21654b}.badge.partial{background:#fff2d7;color:#87651a}.badge.running{background:#e4edfc;color:#275caa}.badge.queued{background:#eee9fb;color:#66509b}.badge.failed{background:#fae9e7;color:#9c5047}.node-body{padding:0 22px 19px 40px;font-size:13px}.node-body p{margin:6px 0 12px}.node-body ol{padding-left:20px}.children{border-left:2px solid #e0e7ef;margin:18px 0 0 3px;padding-left:20px}.children .node{background:#fafbfd}.children .node:before{left:-22px;width:21px}.children summary{padding:13px 15px}.children .node-title{font-size:13px}.children .node-body{padding:0 17px 14px 35px}.result{display:flex;flex-wrap:wrap;gap:5px 20px;justify-content:space-between;background:#f0f5f9;border-radius:6px;padding:10px 13px;margin:9px 0}.result>span:first-child{font-size:12px;color:#53677d}.numeric{font-weight:800;font-variant-numeric:tabular-nums}.interpret{color:var(--muted);font-size:12px}.runtime{background:#edf3fe;border-left:3px solid #4d79bc;padding:9px 12px;font-size:12px}.footer{border-top:1px solid var(--line);padding:22px 0;color:var(--muted);font-size:12px}.footer a{margin-right:14px}.hidden{display:none!important}@media(max-width:950px){.layout{grid-template-columns:1fr;padding:22px;gap:18px}aside{position:static}aside h2,.aside-note{display:none}nav{display:flex;flex-wrap:wrap;margin-top:12px}nav a{border-left:0;padding:6px 10px}.hero{padding:25px}h1{font-size:25px}}@media(max-width:620px){.summary-grid{grid-template-columns:1fr}.layout{padding:12px}.tree{margin-left:7px;padding-left:12px}.node:before{left:-14px;width:13px}summary{padding:13px 12px;gap:4px}.node-title{font-size:13px}.node-body{padding:0 13px 15px 24px}.children{padding-left:12px}.children .node:before{left:-14px;width:13px}.legend{width:100%;margin-left:0}.section-head h2{font-size:20px}}@media print{body{background:white;font-size:11px}.layout{display:block;padding:0}aside,.toolbar{display:none}.hero{background:white;color:var(--ink);border:1px solid var(--line)}.hero p,.hero .meta{color:var(--muted)!important}.summary-grid{margin-bottom:16px}section{margin:24px 0}.node{break-inside:avoid}.footer{font-size:10px}details.hidden{display:block!important}}
</style></head><body><div class="layout"><aside><div class="eyebrow">KSTAR · Ti ESTIMATION</div><h2>주장과 검증을<br>연결하는 연구 트리</h2><nav><a href="#accuracy">01 추정 정확도</a><a href="#information">02 정보의 기여</a><a href="#failure">03 큰 오차의 원인</a><a href="#uncertainty">04 예측 신뢰도</a><a href="#external">05 장치 간 재현</a></nav><p class="aside-note">현재 방전 CES 초기값·후속값·온도 되먹임 없이 추정한다. 분광 측정 온도를 기준으로 검증한다.</p></aside><main><header class="hero"><div class="eyebrow">QUESTION → CONTROL → EVIDENCE</div><h1>센서로 Ti를 추정하고,<br>어디서 왜 신뢰할 수 있는지 밝힌다.</h1><p>현재 방전 CES 없이, 고속 센서로 pedestal-top Ti를 얼마나 정확하고 신뢰성 있게 추정할 수 있는가?</p><p class="meta">저장 시각: {{TIME}} · 정적 스냅샷 / 자동 진행 갱신 없음</p></header><div class="summary-grid"><div class="summary-card"><b>확보한 중심 결과</b><p>BES-only TCN의 persistence 대비 오차 감소. 같은 행에서 평가한 모델·정보 제거 대조.</p></div><div class="summary-card"><b>현재 채우는 근거</b><p>RTCAKENN식 공정 재비교, NBI·Mirnov의 추가 정보, 두 추정기의 조건별 예측 구간.</p></div><div class="summary-card"><b>구분해서 읽기</b><p>관측한 정확도 / 정보의 기여 / 물리적 원인. 세 가지는 같은 주장이 아니다.</p></div></div><div class="toolbar"><button id="expand">모두 펼치기</button><button id="collapse">상위 질문만</button><button id="pending">남은 질문만</button><button id="print">인쇄 / PDF</button><div class="legend"><span class="zero-out">● 95% 구간 0 배제</span><span class="zero-in">● 95% 구간 0 포함</span></div></div>{{SECTIONS}}<footer class="footer"><p>수치는 검증된 결과 JSON에서 생성했다. 변화율 = 100 × (후보 MSE / 기준 MSE − 1). 구간은 고정 예측과 관측 방전 군집에 조건부인 95% 구간이며, 프레임별 예측 구간과 다르다. 조건별 이득 분석은 탐색적이다.</p><p><a href="RESULTS.md">현재 결과</a><a href="CLAIMS.md">주장별 근거</a><a href="SOURCES.md">원천 색인</a><a href="../../ces_prediction/experiments/PREREGISTRATION_B162.md">재비교 등록</a><a href="../../ces_prediction/experiments/PREREGISTRATION_B163.md">불확도 등록</a></p></footer></main></div><script>
const nodes=[...document.querySelectorAll('details.node')];function showAll(){nodes.forEach(n=>n.classList.remove('hidden'))}document.getElementById('expand').onclick=()=>{showAll();nodes.forEach(n=>n.open=true)};document.getElementById('collapse').onclick=()=>{showAll();nodes.forEach(n=>n.open=!n.closest('.children'))};document.getElementById('pending').onclick=()=>{showAll();nodes.forEach(n=>{n.classList.toggle('hidden',!!n.querySelector(':scope > summary > .done'));n.open=true})};document.getElementById('print').onclick=()=>{showAll();nodes.forEach(n=>n.open=true);window.print()};window.addEventListener('beforeprint',()=>nodes.forEach(n=>n.open=true));
</script></body></html>'''
    sidebar = ('<a href="#change">03 방전 내 변화 추적</a>' if changes else '') + (
        '<a href="#failure">04 큰 오차의 원인</a><a href="#uncertainty">05 예측 신뢰도</a><a href="#external">06 장치 간 재현</a>')
    result=template.replace('{{TIME}}',now).replace('{{SECTIONS}}',sections)
    result=result.replace('QUESTION → CONTROL → EVIDENCE','연구 목표')
    result=result.replace('<a href="#failure">03 큰 오차의 원인</a><a href="#uncertainty">04 예측 신뢰도</a><a href="#external">05 장치 간 재현</a>',sidebar)
    result=result.replace('<nav>', '<nav aria-label="목차"><div class="toc-title">목차</div>')
    result=result.replace('</style>', '''
    .toc-title{font-weight:700;margin:0 0 8px 12px}.table-scroll{overflow-x:auto;margin:10px 0}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
    th{background:#edf3f9}td{background:white}
    .paper-figure{margin:14px 0 20px;padding:12px;background:white;border:1px solid var(--line);border-radius:10px}
    .paper-figure img{display:block;width:100%;height:auto}.paper-figure figcaption{margin:8px 4px 0;color:var(--muted)}
    </style>''')
    assert '{{' not in result and result.count('<details ')==result.count('</details>')
    (HERE/'research_tree.html').write_text(result,encoding='utf8')
    print(json.dumps(dict(output='docs/paper/research_tree.html',nodes=result.count('<details '),rows=primary['rows'],source_reports=4,no_new_fitting_or_scoring=True)))


if __name__=='__main__':main()
