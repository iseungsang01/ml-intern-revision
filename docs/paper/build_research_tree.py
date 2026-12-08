"""Render the author's claim/subexperiment tree; no fits, scoring or resampling."""
from pathlib import Path
import hashlib,html,json
from build_native_bes_figure import RUN as NATIVE_BES, verified_report
from build_bes_p99_figure import P99
from build_rolling_case_figure import FIGURE as ROLLING_FIGURE, RUN as ROLLING_RUN, sha as rolling_sha
from rolling_paper_results import TCN_RECEIPT, fixed_tcn, level_case, peak_case, read_results as read_rolling_results

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def audited(stem,check):
    path=HERE/'evidence'/stem;raw=path.read_bytes();proof=read(HERE/'evidence'/check)
    assert proof['all_pass'] and proof['report_sha256'] in {
        hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()}
    return json.loads(raw)


def interval(r):
    point = r['MSE_change_percent'] if 'MSE_change_percent' in r else r['point']
    lo,hi=r['ci95']
    assert bool(r['excludes_zero'])==bool(lo>0 or hi<0)
    flag='zero-out' if r['excludes_zero'] else 'zero-in'
    return f'<span class="numeric {flag}">{point:+.2f}% [{lo:+.2f}, {hi:+.2f}]</span>'


def leaf(title,status,body,children=''):
    labels={'done':'확인','partial':'범위 한정'}
    assert status != 'partial' or '<dl class="scope">' in body, title
    return f'''<details class="node" open><summary><span class="node-title">{title}</span><span class="badge {status}">{labels[status]}</span></summary><div class="node-body">{body}{('<div class="children">'+children+'</div>') if children else ''}</div></details>'''


def scope(confirmed, unresolved):
    return (f'<dl class="scope"><dt>확인한 것</dt><dd>{html.escape(confirmed)}</dd>'
            f'<dt>해석 범위</dt><dd>{html.escape(unresolved)}</dd></dl>')


def section(anchor,number,title,question,content):
    return f'<section id="{anchor}"><div class="section-head"><span class="section-number">{number}</span><div><h2>{title}</h2><p>{question}</p></div></div><div class="tree">{content}</div></section>'


def result_figure(name, caption):
    path = f'../../data/current/figures/paper_baselines/baseline_{name}_ko.png'
    return figure(path, caption)


def figure(path, caption):
    return (f'<figure class="paper-figure"><a href="{path}">'
            f'<img src="{path}" alt="{html.escape(caption)}" loading="lazy"></a>'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def table(headings, rows):
    head = ''.join(f'<th scope="col">{v}</th>' for v in headings)
    body = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def history_change(followups):
    change_at_100 = followups['change']['100']
    change = change_at_100['mae']
    values = change['models']
    contrast = change['contrasts']['TCN/TCN_current']
    lo, hi = contrast['ci95']
    flag = 'zero-out' if contrast['excludes_zero'] else 'zero-in'
    effect = f'<span class="numeric {flag}">{contrast["value"]:+.1f} eV [{lo:+.1f}, {hi:+.1f}]</span>'
    directions = []
    for key, label in (('up', '상승'), ('down', '하락')):
        result = change_at_100[key]['contrasts']['TCN/TCN_current']
        lower, upper = result['ci95']
        directions.append(f'{label} {result["value"]:+.2f}%p [{lower:+.2f}, {upper:+.2f}]')
    return (
        '<p><b>100 ms 변화량</b> 같은 BES/ECEI TCN에 과거 센서 이력을 더하자 '
        f'변화량 MAE가 {values["TCN_current"]["value"]:.1f}에서 '
        f'{values["TCN"]["value"]:.1f} eV로 줄었다.</p>'
        f'<div class="result"><span>이력 추가 후 변화량 MAE 차이 [95% 구간]</span>{effect}</div>'
        f'<p>같은 간격의 방향 적중률 변화 [95% 구간]는 {" · ".join(directions)}였다.</p>'
    )


def main():
    primary=audited('b155_validation.json','b155_checks.json')
    claims=audited('b157_claims.json','b157_checks.json')
    support=audited('b160_support.json','b160_checks.json')
    followups=read(HERE/'evidence/extended_chronological.json')
    setup=read(HERE/'data/acquisition_setup.json')
    base=support['contrasts']['TCN_BES_vs_TRAIN_mean']
    def penalty(cell,key):return interval(claims['cells'][cell]['component_removal_penalties'][key])
    a=leaf('BES 이력으로 한 지점의 이온 온도를 추정할 수 있다','done',
        '<p>BES 단독 TCN과 TRAIN 평균을 계속 출력하는 persistence를 같은 평가 프레임에서 비교했다.</p>'+
        f'<p>RMSE는 학습 평균 기준 {primary["metrics"]["TRAIN_mean"]["RMSE_eV"]:.1f} eV, '
        f'BES 단독 TCN {primary["metrics"]["TCN_BES"]["RMSE_eV"]:.1f} eV였다.</p>'+
        result_figure('traces','채점 공백이 50 ms를 넘지 않는 두 평가 방전. 각 방전의 위 패널은 온도 파형, 아래 패널은 같은 시각의 절대오차다.')+
        f'<div class="result"><span>전체 평가 · BES 단독 TCN / persistence · MSE 변화율</span>{interval(base)}</div>'+
        '<details><summary>시간순 운전 군집별 MSE 변화율</summary>'+
        result_figure('groups','0 아래 막대는 BES 단독 TCN의 오차가 더 작은 군집이다.')+'</details>')
    native_source_count = 0
    native = ''
    if NATIVE_BES.is_dir():
        timing = verified_report(NATIVE_BES)
        native_source_count += 1
        all_models = timing['levels']['all']['models']
        stages = (
            ('학습 평균', 'TRAIN_mean'), ('10 ms 스냅샷 TCN', 'SNAP'),
            ('스냅샷 + 고속 구간 평균', 'WINDOW_MEAN'), ('스냅샷 + 피크 세기', 'MAX_ONLY'),
            ('스냅샷 + 피크 시각', 'TIME_ONLY'), ('스냅샷 + 피크 세기와 시각', 'PEAK'),
        )
        native+=leaf('피크가 발생한 시각은 스냅샷에 없는 정보를 더했다', 'partial',
            '<p>같은 TCN 구조에서 직전 10 ms 고속 BES 창을 요약하는 방법을 바꿨다. '
            f'세 평가 방전의 같은 {timing["rows"]["test"]:,}개 프레임에서 온도 RMSE를 비교했다.</p>'+
            table(('추가한 정보', '온도 RMSE (eV)'), [
                (label, f'{all_models[name]["rmse_eV"]:.1f}') for label, name in stages
            ])+
            scope(f'피크 시각만 추가하면 {all_models["SNAP"]["rmse_eV"]:.1f}에서 '
                  f'{all_models["TIME_ONLY"]["rmse_eV"]:.1f} eV로 줄었다. '
                  f'피크 세기만 추가한 경우는 {all_models["MAX_ONLY"]["rmse_eV"]:.1f} eV였다.',
                  '같은 세 방전을 재사용한 탐색적 점추정이다.'))
    rolling = read_rolling_results()
    if TCN_RECEIPT.is_file():
        rolling_peak = peak_case(TCN_RECEIPT)
        first, missed = rolling_peak["events"]
        shot = str(rolling_peak["shot"])
        chart = f'../../data/current/figures/b185_rolling/shot_{shot}_native_tcn_ko.png'
        native = leaf(f'#{shot} · 고속 피크 입력으로 더 따라간 상승과 놓친 상승', 'partial',
            figure(chart, '온도와 절대오차 아래에 두 채점 시각 직전의 고속 BES 원파형을 표시했다.') +
            table(('CES 채점 시각', '피크 선행 시간', '마지막 표본 / 피크',
                   'CES 상승', '스냅샷 TCN', '피크 시각 TCN', '크기·시각 TCN'), [
                (f'{event["query_s"]:.3f} s', f'{event["peak_age_ms"]:.2f} ms',
                 f'{100*event["end_over_peak"]:.0f}%', f'{event["ces_change_eV"]:.0f} eV',
                 *(f'{event["prediction_change_eV"][key]:.0f} eV' for key in ("SNAP", "TIME_ONLY", "PEAK")))
                for event in (first, missed)
            ]) +
            scope(f'{rolling_peak["rate_hz"] / 1000:.0f} kHz 원파형에서는 마지막 표본보다 훨씬 큰 '
                  '과도 신호가 보인다. 이 관찰이 직전 10 ms 창의 피크 시각·세기를 넣을 동기다.',
                  '두 시점은 파형을 설명하기 위해 골랐다. ELM 식별에는 독립적인 사건 시각이 필요하다.')) + native
    if P99.is_dir():
        report = verified_report(P99)
        native_source_count += 1
        ref, snap, peak = (report['models'][name]['level']['p99_eV'] for name in ('TRAIN_mean', 'SNAP', 'PEAK'))
        native+=('<details class="node"><summary><span class="node-title">보조 결과 · 고속 BES와 큰 온도 오차</span></summary>'
            f'<div class="node-body"><p>고속 BES가 있는 재사용 방전의 {report["rows"]["test"]:,}개 프레임에서 '
            f'온도 절대오차 p99는 학습 평균 기준 {ref:,.1f} eV, 스냅샷 TCN {snap:,.1f} eV, '
            f'피크 크기·시각 TCN {peak:,.1f} eV였다.</p></div></details>')
    rolling_title = ''
    if ROLLING_RUN.is_dir():
        comparison = verified_report(ROLLING_RUN)
        chart = ROLLING_FIGURE.with_suffix('.png')
        assert rolling_sha(chart) == comparison['figure_sha256']
        native_source_count += 1
        rolling_title = f'#{comparison["shot"]} 파형 사례'
        names = (('TRAIN_mean', '학습 평균 기준'), ('BES', 'BES Attention'),
                 ('BES_MC', 'BES+Mirnov Attention'))
        rows = []
        for key, title in names:
            model = comparison['models'][key]
            rows.append((title, f'{model["rmse_eV"]:.1f}'))
        native = leaf(rolling_title + ' · 같은 Attention에서 Mirnov가 더하는 정보', 'partial',
            f'<p>해당 방전보다 앞선 방전으로 학습했다. 같은 {comparison["rows"]}개 CES 프레임에서 '
            '학습 평균, 1 ms BES 요약, 1 ms BES+Mirnov 요약을 비교했다.</p>'+
            figure('../../' + chart.relative_to(ROOT).as_posix(),
                   '위에는 CES 보고값과 세 온도 추정값, 아래에는 프레임별 절대오차를 표시했다.')+
            table(('입력', '온도 RMSE (eV)'), rows)+
            scope('이 방전에서는 같은 Attention에 Mirnov를 더한 뒤 온도 수준의 오차가 줄었다.',
                  '온도 오차가 크게 줄어든 방전의 사례다. 두 모델 모두 가장 큰 CES 급등을 낮게 추정했다.')
        ).replace('<details class="node" open>', '<details class="node">', 1) + native
    if rolling:
        main_model, bes_only, reference = (rolling[key] for key in ('mirnov', 'bes', 'ref'))
        native = leaf('참고 · 다른 분할에서의 Attention 비교', 'partial',
            f'<p>고속 원자료가 있는 {rolling["shots"]}개 방전 중 후기 {len(rolling["folds"])}개를 '
            f'각각 평가했다. 총 {main_model["rows"]:,}개 프레임을 같은 10 ms CES 격자에서 채점했다.</p>'+
            table(('모델', '온도 RMSE (eV)', '10 ms 변화량 MAE (eV)'), [
                (label, f'{data["rmse"]:.1f}', f'{data["changes"]["10"]["mae"]:.1f}')
                for label, data in (('학습 평균', reference), ('BES Attention', bes_only),
                                    ('BES+ECEI Attention', rolling['ecei']),
                                    ('BES+Mirnov Attention', main_model),
                                    ('BES+ECEI+Mirnov Attention', rolling['all_sensors']))
            ]) +
            '<details><summary>방전별 학습과 평가 수</summary>'+
            table(('평가 방전', '학습 방전', '학습 프레임', '평가 프레임'), [
                (f'#{shot}', str(n), f'{train:,}', f'{test:,}') for shot, n, train, test in rolling['folds']
            ])+'</details>'+
            scope('1 ms 센서 요약을 사용한 Attention에 Mirnov를 더했을 때 전체 온도 수준 오차가 작았다.',
                  '고속 원자료가 있는 평가 집합의 결과다. 빠른 변화의 오차는 10 ms 변화량 MAE에 제시했다.')
        ).replace('<details class="node" open>', '<details class="node">', 1) + native
    fixed, timing_result, split, fixed_rows = fixed_tcn()
    native_source_count += 1
    fixed_levels = fixed["levels"]["all"]["models"]
    fixed_changes = fixed["changes"]["10"]["models"]
    example = level_case()
    example_rmse = example["rmse_eV"]
    train = example["training"]
    means = example["test_mean_eV"]
    example_figure = f'../../data/current/figures/b185_rolling/shot_{example["shot"]}_tcn_progression_ko.png'
    success = leaf(f'#{example["shot"]} · 학습 평균에서 고속 BES TCN까지', 'partial',
        figure(example_figure, f'같은 {example["rows"]}개 CES 프레임을 네 패널의 공통 축에서 비교했다.') +
        table(('입력', '온도 RMSE (eV)'), [
            (label, f'{example_rmse[key]:.1f}') for label, key in (
                ('학습 평균 persistence', 'TRAIN_mean'), ('스냅샷 TCN', 'SNAP'),
                ('피크 시각 TCN', 'TIME_ONLY'), ('1 ms BES TCN', 'TCN_BES'))
        ]) + (f'<p>학습 프레임의 CES 평균은 스냅샷 {train["snapshot"]["mean_eV"]:.1f} eV, '
             f'1 ms BES {train["native"]["mean_eV"]:.1f} eV였다. 같은 TEST 방전에서 평균 예측은 '
             f'{means["SNAP"]:.1f} → {means["TCN_BES"]:.1f} eV로 올라 '
             f'CES 평균 {means["CES"]:,.1f} eV에 가까워졌다.</p>') +
        scope('세 TEST 방전 중 스냅샷에서 1 ms BES TCN으로 바꿨을 때 RMSE가 가장 크게 줄었다.',
                   '다른 방전의 개선 폭은 전체 평가에 포함했다.'))
    native = leaf('고정 시간순 분할 · 고속 BES 입력과 센서 추가 TCN', 'partial',
        f'<p>TRAIN {len(split["train"])}개, VAL {len(split["val"])}개, TEST {len(split["test"])}개 방전. '
        f'TEST {fixed_rows:,}개 프레임을 공통 채점했다. 모든 TCN은 BES 피크 시각과 1 ms 파형 요약을 받는다.</p>' +
        table(('입력', '온도 RMSE (eV)', '10 ms 변화량 MAE (eV)'), [
            (label, f'{fixed_levels[key]["rmse_eV"]:.1f}', f'{fixed_changes[key]["change_mae_eV"]:.1f}')
            for label, key in (('BES', 'TCN_BES'), ('BES+Mirnov', 'TCN_BES_MC'),
                               ('BES+ECEI', 'TCN_BES_ECEI'), ('BES+ECEI+Mirnov', 'TCN_BES_ECEI_MC'))
        ]) + scope('고속 BES 단독 TCN의 온도 RMSE가 가장 작았다. Mirnov 추가는 10 ms 변화량 MAE를 낮췄다.',
                   '같은 세 TEST 방전을 사용한 탐색 결과다.')) + success + native
    b=leaf('과거 BES/ECEI 이력은 100 ms 온도 변화 추적에 기여한다','partial',
        history_change(followups)+
        scope('현재값·시계·가용성 정보를 같게 두고 과거 BES/ECEI 센서값의 기여를 확인했다.',
              '이 결과의 범위는 동일한 BES/ECEI 구조에서 100 ms 온도 변화량을 추정하는 경우다.'),
        leaf('시간대별 온도 수준 대조','done',
            '<p>같은 완성형 TCN에서 이력을 제거했을 때의 MSE 증가를 고정 시간대별로 평가했다.</p>'
            f'<div class="result"><span>시작 후 0.5–1초 · 이력 제거</span>{penalty("elapsed_0.5_1","past_sensors")}</div>'
            f'<div class="result"><span>시작 후 1–3초 · 이력 제거</span>{penalty("elapsed_1_3","past_sensors")}</div>'
            '<p class="interpret">경과 시간은 보존 센서열 시작 기준이다. 시간대별 결과는 탐색적이다.</p>'))
    control_path = ROOT/'data/current/b178_readout'
    if control_path.is_dir():
        order = verified_report(control_path)['order_mse_percent']
        native_source_count += 1
        b+=leaf('시간 이력 중에서는 과거 평균 준위만으로도 정보가 남는다','partial',
            table(('이력 입력 대조', '온도 MSE 변화율 [95% 구간]'), [
                ('과거 평균 / 현재값만 사용', interval(order['ORDER_MEAN/TCN_current'])),
                ('과거 평균 / 과거 순서 섞음', interval(order['ORDER_MEAN/ORDER_SHUFFLE'])),
            ])+
            scope('같은 현재값을 유지했을 때, 과거 센서의 평균 준위를 남기면 순간값만 쓸 때보다 오차가 작았다.',
                  '정상 순서 이력과의 차이 [95% 구간]는 '
                  f'{order["ORDER_MEAN/TCN"]["point"]:+.2f}% '
                  f'[{order["ORDER_MEAN/TCN"]["ci95"][0]:+.2f}, {order["ORDER_MEAN/TCN"]["ci95"][1]:+.2f}]였다.'))
    b+=leaf('보조 대조 · ECEI의 추가 정보','partial',
        scope('BES 단독 TCN의 RMSE 점추정이 결합형보다 낮았다. 중간·높은 센서 활동도에서는 ECEI를 제거했을 때 오차가 감소했다.',
              '채널 추가 효과는 평가 조건에 따라 달라졌다.'),
        leaf('센서 활동도별 ECEI 대조','done',
            '<p>완성형 TCN의 ECEI 제거 효과를 센서 활동도별로 분해했다. 음수는 ECEI 제거 후 오차 감소다.</p>'
            f'<div class="result"><span>중간 활동도 · ECEI 제거</span>{penalty("activity_middle","ECEI")}</div>'
            f'<div class="result"><span>높은 활동도 · ECEI 제거</span>{penalty("activity_high","ECEI")}</div>'))
    auxiliary=followups['auxiliary']['contrasts']
    beam=leaf('기록된 NBI 변수에 BES를 더하면 온도 오차가 줄어든다','done',
        '<p>같은 TCN·평가 프레임·공통 가용성 정보를 유지하고 BES 신호값을 추가했다.</p>'
        f'<div class="result"><span>NBI+BES / NBI</span>{interval(auxiliary["NBI_BES_vs_NBI"])}</div>'
        '<p>이 대조는 기록된 가열 입력과 함께 사용할 때 BES가 온도 추정에 제공하는 정보를 정량화한다.</p>')
    b+=leaf('보조 대조 · Mirnov의 추가 정보','done',
        f'<div class="result"><span>BES+Mirnov / BES</span>{interval(auxiliary["BES_MC_vs_BES"])}</div>'
        f'<div class="result"><span>BES+ECEI+Mirnov / BES+ECEI</span>{interval(auxiliary["BE_MC_vs_BE"])}</div>'
        '<p>BES 단독 기준에서 보인 감소는 군집에 같은 가중을 주면 작아진다.</p>')
    sections = ''
    if native:
        sections+=section('native','01','고속 진단과 방전 파형','10 ms 샘플 사이의 BES·Mirnov 정보가 온도 추정을 얼마나 바꾸는가?',native)
    sections+=section('accuracy','02','더 넓은 스냅샷 평가','현재 방전 CES 없이 후기 방전의 국소 온도를 얼마나 정확하게 추정하는가?',a)
    sections+=section('beam','03','BES가 더하는 정보','기록된 빔 가열 정보에 BES를 더하면 온도 추정이 얼마나 달라지는가?',beam)
    sections+=section('information','04','센서 이력과 채널 대조','어떤 입력이 온도 추정과 변화 추적에 기여하는가?',b)
    template='''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ti 연구 주장과 검증 트리</title><style>
:root{--ink:#18283c;--muted:#607185;--line:#dce4ec;--blue:#155eac;--bg:#f3f6fa;--green:#126746}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 "Malgun Gothic","Apple SD Gothic Neo",sans-serif}a{color:var(--blue)}.layout{max-width:1440px;margin:auto;display:grid;grid-template-columns:240px minmax(0,1fr);gap:42px;padding:48px 40px}aside{position:sticky;top:32px;align-self:start}.eyebrow{font-size:11px;letter-spacing:.16em;font-weight:800;color:var(--blue)}aside h2{font-size:19px;line-height:1.5;margin:10px 0 22px}nav a{display:block;text-decoration:none;color:var(--muted);font-size:14px;padding:9px 12px;border-left:2px solid var(--line)}nav a:hover{background:#e8eff8;color:var(--blue);border-color:var(--blue)}.aside-note{font-size:12px;color:var(--muted);margin-top:24px}.hero{background:var(--ink);color:white;border-radius:18px;padding:34px 38px}.hero .eyebrow{color:#a9cfff}h1{font-size:30px;line-height:1.45;letter-spacing:-.04em;margin:12px 0}.hero p{color:#d4dfeb;margin:12px 0 0}.meta{font-size:12px;margin-top:18px!important;color:#a8bad0!important}.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:22px 0}button{border:1px solid #c8d5e2;border-radius:7px;padding:8px 13px;background:white;color:var(--ink);font:inherit;font-size:12px;cursor:pointer}button:hover{border-color:var(--blue);color:var(--blue)}.legend{margin-left:auto;font-size:12px;color:var(--muted)}.legend span{margin-left:12px}.zero-out{color:var(--green)}.zero-in{color:#866626}.summary-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0 30px}.summary-card{border:1px solid var(--line);border-radius:11px;padding:17px 19px;background:white}.summary-card b{font-size:14px;display:block}.summary-card p{margin:7px 0 0;font-size:12px;color:var(--muted)}section{scroll-margin-top:24px;margin:38px 0}.section-head{display:flex;align-items:flex-start;gap:16px;margin-bottom:18px}.section-number{font-size:13px;font-weight:800;color:var(--blue);padding:7px 10px;background:#e4edf9;border-radius:7px}.section-head h2{font-size:23px;letter-spacing:-.03em;margin:0}.section-head p{font-size:13px;color:var(--muted);margin:3px 0}.tree{border-left:2px solid #cbd8e5;margin-left:20px;padding-left:23px}.node{position:relative;background:white;border:1px solid var(--line);border-radius:10px;margin:13px 0}.node:before{content:"";position:absolute;left:-25px;top:27px;width:24px;border-top:2px solid #cbd8e5}summary{display:flex;align-items:center;gap:12px;padding:17px 20px;cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}.node-title{font-size:15px;font-weight:700;flex:1}.node-title:before{content:"+";font-size:15px;display:inline-block;width:20px;color:#8395a8}details[open]>summary .node-title:before{content:"−"}.badge{font-size:11px;border-radius:5px;padding:2px 8px;white-space:nowrap;font-weight:700;background:#eef1f5;color:#657488}.badge.done{background:#e3f2ea;color:#21654b}.badge.partial{background:#fff2d7;color:#87651a}.node-body{padding:0 22px 19px 40px;font-size:13px}.node-body p{margin:6px 0 12px}.node-body ol{padding-left:20px}.children{border-left:2px solid #e0e7ef;margin:18px 0 0 3px;padding-left:20px}.children .node{background:#fafbfd}.children .node:before{left:-22px;width:21px}.children summary{padding:13px 15px}.children .node-title{font-size:13px}.children .node-body{padding:0 17px 14px 35px}.result{display:flex;flex-wrap:wrap;gap:5px 20px;justify-content:space-between;background:#f0f5f9;border-radius:6px;padding:10px 13px;margin:9px 0}.result>span:first-child{font-size:12px;color:#53677d}.numeric{font-weight:800;font-variant-numeric:tabular-nums}.interpret{color:var(--muted);font-size:12px}.runtime{background:#edf3fe;border-left:3px solid #4d79bc;padding:9px 12px;font-size:12px}.footer{border-top:1px solid var(--line);padding:22px 0;color:var(--muted);font-size:12px}.footer a{margin-right:14px}.hidden{display:none!important}@media(max-width:950px){.layout{grid-template-columns:1fr;padding:22px;gap:18px}aside{position:static}aside h2,.aside-note{display:none}nav{display:flex;flex-wrap:wrap;margin-top:12px}nav a{border-left:0;padding:6px 10px}.hero{padding:25px}h1{font-size:25px}}@media(max-width:620px){.summary-grid{grid-template-columns:1fr}.layout{padding:12px}.tree{margin-left:7px;padding-left:12px}.node:before{left:-14px;width:13px}summary{padding:13px 12px;gap:4px}.node-title{font-size:13px}.node-body{padding:0 13px 15px 24px}.children{padding-left:12px}.children .node:before{left:-14px;width:13px}.legend{width:100%;margin-left:0}.section-head h2{font-size:20px}}@media print{body{background:white;font-size:11px}.layout{display:block;padding:0}aside,.toolbar{display:none}.hero{background:white;color:var(--ink);border:1px solid var(--line)}.hero p,.hero .meta{color:var(--muted)!important}.summary-grid{margin-bottom:16px}section{margin:24px 0}.node{break-inside:avoid}.footer{font-size:10px}details.hidden{display:block!important}}
</style></head><body>
<div class="layout">
<aside><div class="eyebrow">KSTAR · Ti</div><h2>PPCF 원고 구성</h2>
<nav aria-label="목차"><div class="toc-title">목차</div>{{NATIVE_NAV}}<a href="#accuracy">02 스냅샷 평가</a><a href="#beam">03 BES가 더하는 정보</a><a href="#information">04 센서 이력과 채널 대조</a></nav>
</aside>
<main><header class="hero">
<div class="eyebrow">KSTAR 페데스탈 진단</div>
<h1>BES와 시간 합성곱으로<br>페데스탈 이온 온도를 추정한다</h1>
<p>현재 방전 CES를 입력으로 쓰지 않고, {{TARGET}}의 보고 온도를 10 ms마다 추정한다.</p>
<p class="meta">{{COHORT}}</p>
</header>
{{LEADS}}
<p class="interpret">학습 평균 기준에서 출발해 진단 입력, 시간 이력, 고속 창 요약을 차례로 대조했다. 각 단계에는 해당 개선을 계산한 기준 모델과 평가 범위를 표시했다.</p>
<div class="toolbar"><button id="expand">모두 펼치기</button><button id="collapse">상위 주장만</button><button id="print">인쇄 / PDF</button><div class="legend"><span class="zero-out">● 95% 구간 0 배제</span><span class="zero-in">● 95% 구간 0 포함</span></div></div>
{{SECTIONS}}
<footer class="footer"><p>MSE 변화율은 100 × (후보 MSE / 기준 MSE − 1)이다. 95% 구간은 방전 군집을 반영한 대응 비교 구간이다.</p>
<p><a href="pdf/v20_full_ko.pdf">한국어 원고</a><a href="pdf/v20_full.pdf">영문 원고</a><a href="https://publishingsupport.iopscience.iop.org/journals/plasma-physics-and-controlled-fusion/">PPCF 저널 범위</a></p></footer>
</main></div><script>
const nodes=[...document.querySelectorAll('details')];
document.getElementById('expand').onclick=()=>{nodes.forEach(n=>n.open=true)};
document.getElementById('collapse').onclick=()=>{nodes.forEach(n=>n.open=n.matches('section > .tree > details.node'))};
document.getElementById('print').onclick=()=>{nodes.forEach(n=>n.open=true);window.print()};
window.addEventListener('beforeprint',()=>nodes.forEach(n=>n.open=true));
</script></body></html>'''
    timing_models = timing_result["levels"]["all"]["models"]
    main_card = (f'<div class="summary-card"><b>고속 BES · 단계별 TCN 온도 RMSE</b>'
                 f'<p>스냅샷 {timing_models["SNAP"]["rmse_eV"]:.1f} → '
                 f'피크 시각 {timing_models["TIME_ONLY"]["rmse_eV"]:.1f} → '
                 f'1 ms 파형 요약 TCN {fixed_levels["TCN_BES"]["rmse_eV"]:.1f} eV. '
                 '<a href="#native">고속 원자료 대조</a></p></div>')
    lead_cards = (
        '<div class="summary-grid">'+main_card+'<div class="summary-card"><b>스냅샷 코호트 · BES TCN</b>'
        '<p>BES 이력 TCN을 학습 평균 기준과 비교했다.</p>'
        f'<p>{interval(base)} MSE 변화</p></div>'
        '<div class="summary-card"><b>BES의 진단 정보</b>'
        '<p>NBI 입력이 같은 대조에서 BES 신호를 추가했다.</p>'
        f'<p>{interval(auxiliary["NBI_BES_vs_NBI"])} MSE 변화</p></div>'
        + '</div>')
    cohort = (f'고속 고정 TEST · {len(split["test"])}개 방전 / {fixed_rows:,} 프레임 · '
              f'스냅샷 평가 · {primary["rows"]:,} 프레임 / {primary["clusters"]}개 운전 군집')
    target = f'CES 채널 {setup["CES_channel"]} (R = {setup["radius_m"]} m)'
    result = (template.replace('{{COHORT}}', cohort).replace('{{LEADS}}', lead_cards)
              .replace('{{TARGET}}', target).replace('{{SECTIONS}}', sections)
              .replace('{{NATIVE_NAV}}', '<a href="#native">01 고속 진단과 방전 파형</a>' if native else ''))
    result=result.replace('</style>', '''
    .toc-title{font-weight:700;margin:0 0 8px 12px}.table-scroll{overflow-x:auto;margin:10px 0}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
    th{background:#edf3f9}td{background:white}
    .paper-figure{margin:14px 0 20px;padding:12px;background:white;border:1px solid var(--line);border-radius:10px}
    .paper-figure img{display:block;width:100%;height:auto}.paper-figure figcaption{margin:8px 4px 0;color:var(--muted)}
    .scope{display:grid;grid-template-columns:max-content 1fr;gap:7px 14px;margin:12px 0}
    .scope dt{font-weight:700}.scope dd{margin:0;color:#3f5267}
    .node-body>details>summary{padding:7px 0;color:var(--blue);font-weight:600}
    </style>''')
    assert '{{' not in result and result.count('<details')==result.count('</details>')
    (HERE/'research_tree.html').write_text(result,encoding='utf8')
    print(json.dumps(dict(output='docs/paper/research_tree.html',nodes=result.count('<details '),rows=primary['rows'],source_reports=3+native_source_count,no_new_fitting_or_scoring=True)))


if __name__=='__main__':main()
