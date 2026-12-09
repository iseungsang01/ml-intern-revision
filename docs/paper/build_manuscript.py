"""Render the current PPCF-style Markdown draft from audited stored results."""
import ast
import hashlib
import json
import math
import re
from pathlib import Path

import build_results as B
from manuscript_updates import integrate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BINS = ('0_100ms', '100_500ms', '500_1000ms', '1000_3000ms', '3000ms_plus')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join('---' for _ in headers) + '|']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def change(record):
    point, (lo, hi) = record['MSE_change_percent'], record['ci95']
    assert record['excludes_zero'] == (lo > 0 or hi < 0)
    near=[abs(v) for v in (lo,hi) if 0<abs(v)<.005]
    digits=max(2,int(math.ceil(-math.log10(min(near))))) if near else 2
    return f'{point:+.{digits}f}% [{lo:+.{digits}f}, {hi:+.{digits}f}]'


def rmse(record):
    lo, hi = map(math.sqrt, record['MSE_ci95'])
    assert lo <= record['RMSE_eV'] <= hi
    return f"{record['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}]"


def bin_label(key):
    numbers = re.findall(r'\d+', key)
    return ('>= ' + numbers[0] if key.endswith('_plus') else '–'.join(numbers)) + ' ms'


def main():
    B.main()
    temporal, _ = B.audited('b136_enhance', 'b136_checks')
    fusion, _ = B.audited('b147_rtstyle', 'b147_checks')
    epicl, _ = B.audited('b144_epicl', 'b144_checks')
    mixer, _ = B.audited('b150_mixer', 'b150_checks')
    corrections, _ = B.audited('b148_targeted', 'b148_checks')
    assert tuple(corrections['designs']) == B.UNITS
    summary = load(HERE / 'summary.json')
    grid = load(HERE / 'data/file_rules.json')['grid']
    setup = load(HERE / 'data/acquisition_setup.json')
    fit_support = load(HERE / 'data/validation_support.json')
    assert fit_support['evaluated_partition'] == 'VAL'
    figure_path = ROOT / 'data/current/figures/manifest.json'
    figures = load(figure_path)
    arch_path = ROOT / 'ces_prediction/experiments/b90_methods/models90.py'
    lstm_path = ROOT / 'ces_prediction/experiments/b116_temporal/models116.py'
    tree = ast.parse(arch_path.read_text(encoding='utf-8'))
    arch = next(ast.literal_eval(n.value)['T'] for n in tree.body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ARCHITECTURES' for t in n.targets))
    lstm_tree = ast.parse(lstm_path.read_text(encoding='utf-8'))
    dimensions = next(ast.literal_eval(n.value) for n in lstm_tree.body
                      if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple)
                      and [t.id for t in n.targets[0].elts] == ['WIDTH', 'HIDDEN'])
    # The interval level is encoded by the source schema's ci95 key.
    ci_key = next(k for k in next(iter(summary['results'].values()))['TCN_vs_HGB'] if re.fullmatch(r'ci\d+', k))
    tokens = {
        'CI_LEVEL': re.search(r'\d+', ci_key).group(),
        'SOURCE_FILES': f"{grid['files']:,}", 'SOURCE_ROWS': f"{grid['rows_in_files']:,}",
        'GRID_ROWS': f"{grid['grid_rows']:,}",
        'TCN_BLOCKS': str(len(arch['dilations'])), 'TCN_WIDTH': str(arch['width']),
        'TCN_KERNEL': str(arch['kernel']), 'TCN_DILATIONS': ', '.join(map(str, arch['dilations'])),
        'TCN_FIELD': str(arch['receptive_field_rows']), 'LSTM_HIDDEN': str(dimensions[1]),
        'INPUT_WIDTH': str(next(n.value.value for n in ast.walk(ast.parse(
            (ROOT/'ces_prediction/experiments/b105_merit/model105.py').read_text(encoding='utf8')))
            if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant)
            and any(isinstance(t,ast.Attribute) and t.attr=='n_in' for t in n.targets))),
        'CADENCE_MS': max(grid['steps_ms'], key=grid['steps_ms'].get),
        'CES_CHANNEL': str(setup['CES_channel']), 'RADIUS_M': str(setup['radius_m']),
        'CAMPAIGN_YEAR': str(setup['campaign_year']),
        'SHOT_RANGE': '--'.join(map(str, setup['campaign_shot_range'])),
        'TARGET_CUT_EV': setup['data_treatment_pins']['CES_TI_SPIKE_CUT_EV'],
        'BES_CHANNELS': str(setup['BES']['channels']),
        'BES_CHANNEL_GROUPS': setup['BES']['channel_groups'],
        'ECEI_CHANNELS': str(setup['ECEI']['channels']),
        'ECEI_CHANNEL_GROUP': setup['ECEI']['channel_group'],
        'ALIGNMENT_CM': '–'.join(map(str, setup['sensor_radial_alignment_cm'])),
        'TARGET_Z_M': str(setup['target_midplane_Z_m']),
        'ACTIVE_INPUT_WIDTH': str(setup['BES']['channels']+setup['ECEI']['channels']+1),
    }
    support_rows = []
    additional = []
    for u in B.UNITS:
        s = fit_support['units'][u]
        r = temporal['results'][u+'|ZERO|all']
        support_rows.append([B.NAMES[u], s['assigned_files']['train'],
                             f"{s['supervised_train_rows_per_epoch']:,}",
                             s['assigned_files']['val'], f"{r['rows']:,}", r['shots'], r['clusters']])
        alt = fusion['results'][u+'|all']
        ep = epicl['results'][u+'|all']
        mx = mixer['results'][u+'|all']
        assert r['rows'] == alt['rows'] == ep['rows'] == mx['rows']
        def marked(v):
            return change(v)+('; yes' if v['excludes_zero'] else '; no')
        additional.append([B.NAMES[u], marked(summary['results'][u]['RTstyle_vs_TCN']),
                           marked(summary['results'][u]['EpICL_vs_TCN']),
                           marked(mx['contrasts']['Mixer_e128_vs_TCN_extended'])])
    tokens['TRAIN_SUPPORT_TABLE'] = table(
        ['Design', 'TRAIN files', 'TRAIN F rows/epoch', 'VAL files', 'Scored VAL rows', 'Scored shots', 'Clusters'], support_rows)
    tokens['ADDITIONAL_MODELS_TABLE'] = table(['Design', 'Scalar fusion / TCN', 'EpICL / TCN', 'Mixer / TCN'], additional)
    for field, key in [('TCN_adaptation_epochs', 'TCN_EPOCHS'), ('LSTM_short_epochs', 'LSTM_SHORT_EPOCHS'),
                       ('LSTM_adaptation_epochs', 'LSTM_EPOCHS')]:
        values = {s[field] for s in fit_support['units'].values()}
        assert len(values) == 1
        tokens[key] = str(values.pop())
    support, errors, alternatives, horizons, latencies, continuation = [], [], [], [], [], []
    tc_exclude, tc_include, ep_exclude, ep_include = [], [], [], []
    tc_sentences, abstract_points = [], []
    for unit in B.UNITS:
        name = B.NAMES[unit]
        source = temporal['results'][unit + '|ZERO|all']
        stored = fusion['results'][unit + '|all']
        values = summary['results'][unit]
        assert source['rows'] == stored['rows']
        support.append([name, f"{source['rows']:,}", source['shots'], source['clusters']])
        effect = source['contrasts']['TCN_extended_vs_B135_TCN_zero_trained']
        assert effect['MSE_change_percent'] < 0, 'Revisit the continuation interpretation'
        continuation.append([name, change(effect), 'excludes zero' if effect['excludes_zero'] else 'includes zero'])
        model_keys = ('TCN_extended', 'LSTM_extended', 'LSTM_B134', 'fast_HGB', 'TRAIN_mean')
        errors.append([name] + [rmse(stored['metrics'][k]) for k in ('TCN_extended', 'LSTM_B134', 'fast_HGB')]
                      + [change(values['TCN_vs_HGB'])+('; excludes zero' if values['TCN_vs_HGB']['excludes_zero'] else '; includes zero')])
        tc, ep = values['TCN_vs_HGB'], values['EpICL_vs_TCN']
        (tc_exclude if tc['excludes_zero'] else tc_include).append(name)
        (ep_exclude if ep['excludes_zero'] else ep_include).append(name)
        tc_sentences.append(f'{name}: {change(tc)}')
        abstract_points.append(change(tc))
        alternatives.append([name] + [change(values[k]) + ('; excludes zero' if values[k]['excludes_zero'] else '; includes zero')
                                      for k in ('RTstyle_vs_TCN', 'EpICL_vs_TCN')])
        cells = []
        for key in BINS:
            record = fusion['results'][unit + '|' + key]
            cells.append(rmse(record['metrics']['TCN_extended']) + f" ({record['rows']:,})"
                         if record['status'] == 'EVALUATED' else 'NOT READ')
        horizons.append([name] + cells)
        latency = summary['latency'][unit]
        latencies.append([name, f"{latency['p50_ms']:.3f}", f"{latency['p99_ms']:.3f}"])
    tokens.update({
        'ABSTRACT_CONTRASTS': ', '.join(abstract_points) + ' (respectively)',
        'ABSTRACT_RMSE': ', '.join(f"{fusion['results'][u+'|all']['metrics']['TCN_extended']['RMSE_eV']:.1f}" for u in B.UNITS) + ' eV',
        'TCN_RESULT_SENTENCE': '; '.join(tc_sentences),
        'TCN_EXCLUDING_DESIGNS': ', '.join(tc_exclude), 'TCN_INCLUDING_DESIGNS': ', '.join(tc_include),
        'EPICL_EXCLUDING_DESIGNS': ', '.join(ep_exclude), 'EPICL_INCLUDING_DESIGNS': ', '.join(ep_include),
        'SUPPORT_TABLE': table(['Design', 'Scored rows', 'Discharges', 'Resampling clusters'], support),
        'RMSE_TABLE': table(['Design', 'TCN', 'LSTM-short', 'Fast-feature boosting', 'TCN / boosting MSE change'], errors),
        'NEURAL_RMSE_TABLE': table(['Design', 'TCN', 'LSTM-short'], [row[:3] for row in errors]),
        'ALTERNATIVE_TABLE': table(['Design', 'RT-style ensemble / TCN', 'EpICL / TCN'], alternatives),
        'HORIZON_TABLE': table(['Design'] + [bin_label(k) for k in BINS], horizons),
        'LATENCY_TABLE': table(['Design', 'Median (ms)', 'p99 (ms)'], latencies),
        'CONTINUATION_TABLE': table(['Design', 'Continued / initial no-CES TCN MSE change', 'Interval'], continuation),
    })
    for key, field in [('LATENCY_MEDIAN_RANGE', 'p50_ms'), ('LATENCY_P99_RANGE', 'p99_ms')]:
        values = [summary['latency'][u][field] for u in B.UNITS]
        tokens[key] = f'{min(values):.3f}–{max(values):.3f}'
    diagnostic = []
    for key in BINS:
        metrics = fusion['results']['V3_q3|' + key]['metrics']
        diagnostic.append([bin_label(key)] + [rmse(metrics[k]) for k in ('TCN_extended', 'LSTM_extended', 'LSTM_B134')])
    tokens['V3_DIAGNOSTIC_TABLE'] = table(['Elapsed time', 'TCN', 'Continued LSTM', 'Earlier LSTM'], diagnostic)
    correction_rows, correction_sentences = [], []
    correction_arms = ('TCN_offset', 'TCN_head', 'TCN_slow', 'TCN_balanced', 'TRAIN_selected')
    for unit in B.UNITS:
        row = corrections['results'][unit + '|all']
        assert row['rows'] == fusion['results'][unit + '|all']['rows']
        assert math.isclose(row['metrics']['TCN_current']['MSE_eV2'],
                            fusion['results'][unit + '|all']['metrics']['TCN_extended']['MSE_eV2'], rel_tol=1e-5)
        values = [row['contrasts'][arm + '_vs_TCN_current'] for arm in correction_arms]
        assert not values[2]['excludes_zero'] and not values[4]['excludes_zero'], 'Revisit correction interpretation'
        correction_rows.append([B.NAMES[unit]] + [change(v) + ('; excludes zero' if v['excludes_zero'] else '; includes zero') for v in values])
        correction_sentences.append(B.NAMES[unit] + ': ' + change(values[2]))
    tokens['CORRECTION_TABLE'] = table(['Design', 'Offset', 'Residual readout', 'Readout + slow state', 'Balanced readout', 'TRAIN-selected'], correction_rows)
    tokens['CORRECTION_RESULT_SENTENCE'] = '; '.join(correction_sentences)
    head = corrections['results']['V3_q3|all']['contrasts']['TCN_head_vs_TCN_current']
    assert head['excludes_zero'] and head['MSE_change_percent'] > 0
    tokens['CORRECTION_V3_HEAD'] = change(head)
    correction_code = ROOT / 'ces_prediction/experiments/b148_targeted/common148.py'
    correction_ast = ast.parse(correction_code.read_text(encoding='utf-8'))
    taus = next(ast.literal_eval(n.value.args[0]) for n in correction_ast.body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TAUS' for t in n.targets))
    tokens['SLOW_TIME_CONSTANTS'] = ', '.join(f'{value:g}' for value in taus)
    for unit in ('V1_r2_k0', 'V2_s1_k0', 'V4a'):
        points = [fusion['results'][unit + '|' + key]['metrics']['TCN_extended']['RMSE_eV'] for key in BINS]
        assert not all(a <= b for a, b in zip(points, points[1:])), 'Revisit time-bin interpretation'
    v3 = fusion['results']['V3_q3|all']['metrics']
    assert v3['LSTM_B134']['RMSE_eV'] < min(v3['LSTM_extended']['RMSE_eV'], v3['TCN_extended']['RMSE_eV'])
    tokens['HORIZON_READING'] = (
        'V1, V2 and V4 do not show a monotone increase in the binned RMSE point estimates. '
        'In V3 the late-time TCN point estimate is larger, while the earlier LSTM retains a smaller late-time point estimate '
        '(the aggregate comparison is also shown in table 2). '
        'Because supports differ between bins and their intervals overlap, these summaries do not by themselves identify accumulated drift or its cause.'
    )
    tokens['CASE_DESCRIPTION'] = '; '.join(
        f"{B.NAMES[c['unit']]}: discharge {c['shot']}, retained duration {c['duration']:.2f} s"
        for c in figures['cases']) + '.'
    tokens['DETAIL_SHOT'] = figures['cases'][0]['shot']
    tokens.update(integrate(B, table, change, rmse))
    from primary155 import tokens as primary_tokens
    tokens.update(primary_tokens(table))
    from current_tcn_results import tokens as current_tokens
    tokens.update(current_tokens(table))
    from subexperiment_results import tokens as subexperiment_tokens
    tokens.update(subexperiment_tokens(table))
    from support160_results import tokens as support_tokens
    tokens.update(support_tokens(table))
    from extended_results import tokens as extended_tokens
    tokens.update(extended_tokens(table))
    import rolling_paper_results as rolling
    tokens.update(rolling.tokens(table))
    labelled_shots = int(tokens["PRIMARY_DEV_SHOTS"]) + int(tokens["PRIMARY_TEST_SHOTS"])
    radius = tokens["RADIUS_M"]
    channel = tokens["CES_CHANNEL"]
    year = tokens["CAMPAIGN_YEAR"]
    t = tokens
    t["TARGET_CUT_KEV"] = f'{float(t["TARGET_CUT_EV"])/1000:.1f}'
    tokens["DATASET_TABLE_EN"] = table(("Item", "KSTAR snapshot cohort", "KSTAR native-rate subset"), (
        ("Discharges and size", f'{year} campaign; {labelled_shots} labelled discharges, {t["PRIMARY_ALL_ROWS"]} labelled frames',
         f'{t["NATIVE_N_SHOTS"]} discharges from the same archive; {t["NATIVE_LABELLED_ROWS"]} labelled frames'),
        ("Target", f'CES ion temperature (keV), channel {channel} at R = {radius} m', "Same CES target"),
        ("Primary inputs", f'{t["BES_CHANNELS"]} BES and {t["ECEI_CHANNELS"]} ECEI channels; {t["CADENCE_MS"]} ms snapshots',
         "Native BES at 500 kHz or 1 MHz, summarized before each CES-grid time"),
        ("Auxiliary controls", "Mirnov and recorded NBI waveforms", "ECEI and Mirnov window summaries"),
        ("Exclusions", f'Unlabelled, instrument-held or above {t["TARGET_CUT_KEV"]} keV CES reports',
         "Same CES criteria; complete causal windows for scored comparisons"),
    ))
    tokens["DATASET_TABLE_KO"] = table(("항목", "KSTAR 스냅샷 코호트", "KSTAR 고속 원자료 하위 집합"), (
        ("방전 및 자료 규모", f'{year}년 캠페인, 유효 표적 {labelled_shots}개 방전·{t["PRIMARY_ALL_ROWS"]}개 프레임',
         f'같은 아카이브의 {t["NATIVE_N_SHOTS"]}개 방전, 유효 표적 {t["NATIVE_LABELLED_ROWS"]}개 프레임'),
        ("표적", f'CES 채널 {channel}의 이온 온도 (keV), R = {radius} m', "같은 CES 표적"),
        ("주 입력", f'BES {t["BES_CHANNELS"]}개·ECEI {t["ECEI_CHANNELS"]}개 채널의 {t["CADENCE_MS"]} ms 스냅샷',
         "500 kHz 또는 1 MHz의 BES 파형에서 CES 격자 시각 이전을 요약"),
        ("보조 대조", "Mirnov 및 기록된 NBI 파형", "ECEI·Mirnov 창 요약"),
        ("제외 기준", f'결측·계측기 유지값·{t["TARGET_CUT_KEV"]} keV 초과 CES 보고값',
         "동일한 CES 기준 적용, 채점에는 완전한 인과 윈도 사용"),
    ))
    tokens.update({key: str(number) for key, number in (
        ('METHOD_FIGURE_OVERVIEW', 2), ('METHOD_FIGURE_SPLIT', 3),
    )})
    template_path = HERE / 'manuscript.template.md'
    template = template_path.read_text(encoding='utf-8')
    required = set(re.findall(r'\{\{([A-Z0-9_]+)\}\}', template))
    assert required <= set(tokens), required - tokens.keys()
    text = re.sub(r'\{\{([A-Z0-9_]+)\}\}', lambda m: tokens[m[1]], template)
    text = renumber_references(template, text, "References")
    assert '{{' not in text
    assert not re.search(r'\b(wins|beats|outperforms|first|novel)\b', text, re.IGNORECASE)
    for name in ('tcn_zero_overview.png', 'tcn_zero_detail.png'):
        assert (figure_path.parent / name).is_file(), name
    output = HERE / 'manuscript.md'
    output.write_text(text, encoding='utf-8')
    supplement_template = HERE / 'supplement.template.md'
    supplement = re.sub(r'\{\{([A-Z0-9_]+)\}\}', lambda m: tokens[m[1]],
                        supplement_template.read_text(encoding='utf-8'))
    assert '{{' not in supplement
    (HERE / 'supplement.md').write_text(supplement, encoding='utf-8')
    sources = [HERE / 'summary.json', HERE / 'data/file_rules.json', HERE / 'data/file_rules.md', HERE / 'data/acquisition_setup.json',
               HERE/'data/validation_support.json', arch_path, lstm_path, correction_code,
               HERE / 'references/nnces_source.json', HERE/'references/revision_sources_20261207.json',
               template_path, supplement_template, HERE / 'manuscript_updates.py',
               Path(__file__), HERE/'build_latex.py', HERE/'build_method_figures.py', HERE/'build_trace_figures.py',
               HERE/'build_primary_figures.py', HERE/'primary155.py', HERE/'current_tcn_results.py', HERE/'subexperiment_results.py', HERE/'support160_results.py', HERE/'data/primary155_protocol.json',
               HERE/'figures/primary_provenance.json', HERE/'extended_results.py', HERE/'build_baseline_figures.py',
               ROOT/'data/archive/runs/deck_inputs/channel_positions_abcd.json',
               *(figure_path.parent/'paper_baselines'/f'baseline_geometry_{lang}.pdf' for lang in ('en', 'ko')),
               *sorted(p for p in (figure_path.parent/'paper_baselines').glob('baseline_*.pdf')
                       if not p.name.startswith(('baseline_metrics_', 'baseline_geometry_'))),
               *sorted((HERE/'figures').glob('*.pdf')), HERE/'figures/provenance.json',
               *sorted((HERE / 'evidence').glob('*.json'))]
    if tokens['ROLL_RESULTS_EN']:
        sources.extend([HERE / 'rolling_paper_results.py', HERE / 'build_native_peak_case.py', *rolling.sources()])
    provenance = {
        'scope': 'Common chronological CES-free primary protocol; V1-V4 retained as historical development evidence',
        'primary_status': tokens['PRIMARY_STATUS'],
        'new_fits_predictions_scoring_or_bootstrap': False,
        'evaluated_corrections_of_V3': 'Audited B148-B152; B153 is not reported as completed evidence',
        'external_Claude_review': 'Unavailable: existing official API 401/no_retry; no new unchanged-credential retry and no approval asserted',
        'sources_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'local_figure_manifest_sha256': hashlib.sha256(figure_path.read_bytes()).hexdigest(),
        'translated_trace_receipt_sha256': hashlib.sha256((figure_path.parent/'manuscript/provenance.json').read_bytes()).hexdigest(),
        'generated_tokens': tokens,
        'manuscript_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'format_guidance': 'https://publishingsupport.iopscience.iop.org/journals/plasma-physics-and-controlled-fusion/',
    }
    (HERE / 'manuscript_provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Generated manuscript.md and provenance; existing audited results only')


def renumber_references(english, text, heading):
    pattern = re.compile(r'\[(\d+(?:,\s*\d+)*)\](?!\()')
    english_body, english_refs = english.split('\n## References\n', 1)
    numbers = dict.fromkeys(n.strip() for m in pattern.finditer(english_body) for n in m[1].split(','))
    mapping = {n: i for i, n in enumerate(numbers, 1)}
    entries = dict(re.findall(r'^\[(\d+)\]\s+(.+)$', english_refs, re.M))
    assert entries.keys() == mapping.keys(), (entries.keys(), mapping.keys())
    body, _ = text.split(f'\n## {heading}\n', 1)
    seen = {n.strip() for m in pattern.finditer(body) for n in m[1].split(',')}
    assert seen == mapping.keys(), (seen - mapping.keys(), mapping.keys() - seen)
    body = pattern.sub(lambda m: '[' + ','.join(map(str, sorted(mapping[n.strip()] for n in m[1].split(',')))) + ']', body)
    ordered = '\n\n'.join(f'[{new}] {entries[old]}' for old, new in mapping.items())
    return f'{body}\n## {heading}\n\n{ordered}\n'


if __name__ == '__main__':
    main()
