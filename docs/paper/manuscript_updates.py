"""Generate diagnostic-information tables from independently audited aggregates."""
import math


def integrate(B, table, change, rmse):
    reports = {}
    for name, check in [('b148_targeted', 'b148_checks'), ('b149_neural', 'b149_checks'),
                        ('b150_mixer', 'b150_checks'), ('b151_fusion', 'b151_checks'),
                        ('b152_uncertainty', 'b152_checks')]:
        reports[name], _ = B.audited(name, check)
    tokens = {}

    def contrasts(report, keys, regime=''):
        rows = []
        for unit in B.UNITS:
            record = reports[report]['results'][unit + '|' + regime + 'all']
            cells = []
            for key in keys:
                v = record['contrasts'][key]
                cells.append(change(v) + ('; yes' if v['excludes_zero'] else '; no'))
            rows.append([B.NAMES[unit], *cells])
        return rows

    tokens['INFORMATION_TABLE'] = table(
        ['Design', 'History / snapshot', 'Both / BES', 'Both / ECEI'],
        contrasts('b148_targeted', ['snapshot_slow_vs_snapshot',
                   'snapshot_slow_vs_BES_slow', 'snapshot_slow_vs_ECEI_slow']))
    tokens['MATCHED_MEMORY_TABLE'] = table(
        ['Design', 'Slow / zero-input branch', 'TCN-long / TCN', 'Mixer / TCN'],
        [[B.NAMES[u], *[
            change(v) + ('; yes' if v['excludes_zero'] else '; no') for v in [
                reports['b149_neural']['results'][u+'|all']['contrasts']['neural_slow_branch_e64_vs_neural_current_branch_e64'],
                reports['b149_neural']['results'][u+'|all']['contrasts']['neural_continue_e64_vs_TCN_extended'],
                reports['b150_mixer']['results'][u+'|all']['contrasts']['Mixer_e128_vs_TCN_extended']]]]
         for u in B.UNITS])
    tokens['FUSION_CHANGE_TABLE'] = table(
        ['Design', 'Half TCN-Mixer / TCN', 'Half / Mixer', 'Gate / uniform'],
        contrasts('b151_fusion', ['half_T_M_vs_TCN', 'half_T_M_vs_Mixer',
                                 'neural_gate_vs_uniform_available'], 'ZERO|'))
    models = ['TCN', 'LSTM', 'Mixer', 'half_T_M', 'uniform_available', 'neural_gate']
    tokens['FUSION_ERROR_TABLE'] = table(
        ['Design', 'TCN', 'LSTM', 'Mixer', 'Half', 'Uniform', 'Gate'],
        [[B.NAMES[u]] + [rmse(reports['b151_fusion']['results'][u+'|ZERO|all']['metrics'][m])
                        for m in models] for u in B.UNITS])

    def estimate(v, factor=1, digits=2, zero=False):
        p, (lo, hi) = v['point']*factor, [x*factor for x in v['ci95']]
        assert v['excludes_zero'] == (lo > 0 or hi < 0)
        return f'{p:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]' + (
            ('; yes' if v['excludes_zero'] else '; no') if zero else '')

    tokens['UNCERTAINTY_TABLE'] = table(
        ['Design', 'Mirnov minus BE NLL', 'BE coverage (%)', 'BE+Mirnov coverage (%)'],
        [[B.NAMES[u], estimate(r['metrics']['Mirnov_minus_BE|NLL'], digits=3, zero=True),
          estimate(r['metrics']['variance_BE_calibrated|coverage95'], 100),
          estimate(r['metrics']['variance_BEMC_calibrated|coverage95'], 100)]
         for u in B.UNITS for r in [reports['b152_uncertainty']['results'][u+'|all']]])
    # The supplement preserves every registered continuation endpoint, without
    # selecting one separately for each evaluation design.
    continuation = []
    for u in B.UNITS:
        r = reports['b149_neural']['results'][u+'|all']
        for route in ('neural_continue', 'neural_balanced', 'neural_current_branch',
                      'neural_slow_branch', 'lstm_continue', 'lstm_balanced'):
            points = sorted((int(k.rsplit('_e', 1)[1]), v)
                            for k, v in r['metrics'].items() if k.startswith(route+'_e'))
            continuation.append([B.NAMES[u], route.replace('neural', 'TCN').replace('_', ' ')]
                                + [rmse(v) for _, v in points])
    tokens['ALL_CONTINUATION_TABLE'] = table(
        ['Design', 'Route']+[f'Epoch {e}' for e,_ in points], continuation)
    tokens['ALL_FUSION_TABLE'] = table(
        ['Design', 'GP+fast', 'Half TCN-Mixer', 'Uniform', 'Neural gate'],
        [[B.NAMES[u]] + [rmse(reports['b151_fusion']['results'][u+'|ALL_CES|all']['metrics'][m])
                        for m in ('GPfast', 'half_T_M', 'uniform_available', 'neural_gate')]
         for u in B.UNITS])
    mixer_epochs = sorted(int(k.split('_e')[1]) for k in
                         reports['b150_mixer']['results'][B.UNITS[0]+'|all']['metrics'] if k.startswith('Mixer_e'))
    fit = B.load(B.HERE/'data/validation_support.json')['units'][B.UNITS[0]]
    long_epochs = sorted(int(k.rsplit('_e', 1)[1]) for k in
                         reports['b149_neural']['results'][B.UNITS[0]+'|all']['metrics']
                         if k.startswith('neural_continue_e'))
    tokens['TRAINING_ROUTE_TABLE'] = table(
        ['Estimator', 'Initialization', 'Temperature-training epochs'],
        [['TCN', 'TRAIN-fitted temporal model', str(fit['TCN_adaptation_epochs'])+' adaptation'],
         ['LSTM-short', 'TRAIN-fitted temporal model', str(fit['LSTM_short_epochs'])+' adaptation'],
         ['LSTM-adapted', 'TRAIN-fitted temporal model', str(fit['LSTM_adaptation_epochs'])+' adaptation'],
         ['TCN-long', 'Representative TCN', ', '.join(map(str, long_epochs))+' additional'],
         ['LSTM-long', 'Adapted LSTM', ', '.join(map(str, long_epochs))+' additional'],
         ['Mixer', 'Random initialization', ', '.join(map(str, mixer_epochs))]])
    tokens['MIXER_ENDPOINT_TABLE'] = table(
        ['Design']+[f'Epoch {e}' for e in mixer_epochs],
        [[B.NAMES[u]]+[rmse(v) for _, v in sorted(
            (int(k.split('_e')[1]), v) for k,v in reports['b150_mixer']['results'][u+'|all']['metrics'].items()
            if k.startswith('Mixer_e'))] for u in B.UNITS])
    tokens['UQ_WIDTH_TABLE'] = table(
        ['Design', 'BE width (eV)', 'BE+Mirnov width (eV)', 'Width difference (eV)', 'Ensemble coverage (%)'],
        [[B.NAMES[u], estimate(r['metrics']['variance_BE_calibrated|width95_eV']),
          estimate(r['metrics']['variance_BEMC_calibrated|width95_eV']),
          estimate(r['metrics']['Mirnov_minus_BE|width95_eV'], zero=True),
          estimate(r['metrics']['ensemble_calibrated|coverage95'], 100)]
         for u in B.UNITS for r in [reports['b152_uncertainty']['results'][u+'|all']]])
    return tokens
