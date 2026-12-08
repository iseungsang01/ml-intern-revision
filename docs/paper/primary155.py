"""Compose the locked primary protocol; performance requires verified reports."""
import ast
import hashlib
import json
import math
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PACKAGE=ROOT/'ces_prediction/experiments/b155_validation'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def protocol():
    m=read(HERE/'data/primary155_protocol.json');c=read(PACKAGE/'config.json')
    assert m['grid_sha256']==c['grid_sha256']
    assert m['chronological_test']['clusters']>=c['minimum_test_clusters']
    for p in [*PACKAGE.glob('*.py'),PACKAGE/'config.json',PACKAGE.parent/'PREREGISTRATION_B155.md']:
        rel=p.relative_to(ROOT).as_posix()
        raw=subprocess.check_output(['git','show',m['scientific_commit']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel
    tree=ast.parse((PACKAGE/'models155.py').read_text(encoding='utf8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TCN')
    stem=next(n for n in ast.walk(cls) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Linear')
    dims={'input':ast.literal_eval(stem.args[0]),'width':ast.literal_eval(stem.args[1])}
    dims['dilations']=next(ast.literal_eval(n.iter) for n in ast.walk(cls) if isinstance(n,ast.comprehension) and isinstance(n.target,ast.Name) and n.target.id=='d')
    residual=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Residual')
    conv=next(n for n in ast.walk(residual) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Conv1d')
    dims['kernel']=ast.literal_eval(conv.args[2])
    return m,c,dims


def tokens(table):
    m,c,d=protocol();dev=m['development'];test=m['chronological_test']
    rows=[]
    for i,s in enumerate(m['inner'],1):
        for key,name in [('train_support','TRAIN'),('val_support','VAL')]:
            v=s[key];rows.append(['Inner '+str(i),name,v['clusters'],v['files'],f"{v['rows']:,}"])
    rows.extend([['Final refit','Development',dev['clusters'],dev['files'],f"{dev['rows']:,}"],
                 ['Locked evaluation','Chronological TEST',test['clusters'],test['files'],f"{test['rows']:,}"]])
    structures={
        'TCN':str(len(d['dilations']))+' residual blocks; width '+str(d['width']),
        'LSTM':'Single recurrent layer; width '+str(m['widths']['LSTM']),
        'Mixer':'Time/feature MLP; width '+str(m['widths']['Mixer']),
        'Snapshot':'Current-row MLP; width '+str(m['widths']['Snapshot']),
        'TCN_BES':'Same TCN; BES input',
        'TCN_ECEI':'Same TCN; ECEI input'}
    names={'TCN_BES':'TCN, BES only','TCN_ECEI':'TCN, ECEI only','Snapshot':'Snapshot MLP',
           'fixed_TCN_Mixer':'TCN + Mixer','TRAIN_mean':'Persistence',
           'HGB_snapshot':'Control 1: BES/ECEI snapshot',
           'HGB_history':'Control 2: BES/ECEI history summary'}
    def pair_name(pair):return ' / '.join(names.get(key,key) for key in pair.split('_vs_'))
    model_rows=[[names.get(arm,arm),structures[arm],f"{m['parameters'][arm]:,}"] for arm in c['neural_arms']]
    out={
        'PRIMARY_SPLIT_TABLE':table(['Stage','Cohort','Run groups','Shots with F','F rows'],rows),
        'PRIMARY_MODEL_TABLE':table(['Estimator','Structure','Parameters'],model_rows),
        'PRIMARY_OPTIMIZATION_TABLE':table(['Setting','Value'],[
            ['Optimizer','AdamW'],['Initial learning rate',str(c['learning_rate'])],
            ['Cosine learning-rate floor',str(c['learning_rate_floor'])],
            ['Weight decay',str(c['weight_decay'])],['Gradient clipping',str(c['gradient_clip'])],
            ['Batch size',str(m['batch_size'])],['Dropout',str(c['dropout'])],
            ['Candidate epochs',', '.join(map(str,c['candidate_epochs']))],
            ['Random seeds',', '.join(map(str,c['seeds']))],
            ['Parameter-count tolerance',f"{100*c['parameter_relative_tolerance']:g}%"],
            ['Context rows',str(c['context_rows'])],['TCN width',str(d['width'])],
            ['TCN kernel size',str(d['kernel'])],['TCN dilations',', '.join(map(str,d['dilations']))]]),
        'PRIMARY_DEV_SHOTS':str(dev['files']),'PRIMARY_TEST_SHOTS':str(test['files']),
        'PRIMARY_DEV_GROUPS':str(dev['clusters']),'PRIMARY_TEST_GROUPS':str(test['clusters']),
        'PRIMARY_DEV_ROWS':f"{dev['rows']:,}",'PRIMARY_TEST_ROWS':f"{test['rows']:,}",
        'PRIMARY_ALL_ROWS':f"{dev['rows']+test['rows']:,}",
        'PRIMARY_DEV_RANGE':'–'.join(str(dev[k]) for k in ('shot_min','shot_max')),
        'PRIMARY_TEST_RANGE':'–'.join(str(test[k]) for k in ('shot_min','shot_max')),
        'PRIMARY_INNER_FOLDS':str(c['inner_folds']),'PRIMARY_SEEDS':str(len(c['seeds'])),
        'PRIMARY_ARMS':str(len(c['neural_arms'])),
        'PRIMARY_FITS':str(len(c['neural_arms'])*(c['inner_folds']+len(c['seeds']))),
        'PRIMARY_CONTEXT':str(c['context_rows']),'PRIMARY_INPUT':str(d['input']),
        'PRIMARY_EPOCHS':', '.join(map(str,c['candidate_epochs'])),
        'PRIMARY_SELECTED_EPOCH':'pending',
        'PRIMARY_BATCH':str(m['batch_size']),'PRIMARY_LR':str(c['learning_rate']),
        'PRIMARY_LR_FLOOR':str(c['learning_rate_floor']),
        'PRIMARY_WEIGHT_DECAY':str(c['weight_decay']),'PRIMARY_CLIP':str(c['gradient_clip']),
        'PRIMARY_BOOTSTRAPS':f"{c['bootstrap_draws']:,}",
        'PRIMARY_PARAMETER_TOLERANCE':f"{100*c['parameter_relative_tolerance']:g}",
        'PRIMARY_HGB_ITERATIONS':str(c['HGB_iterations']),
        'PRIMARY_HGB_RATE':str(c['HGB_learning_rate']),
        'PRIMARY_HGB_LEAVES':str(c['HGB_max_leaf_nodes']),
        'PRIMARY_TCN_WIDTH':str(d['width']),
        'PRIMARY_TCN_BLOCKS':str(len(d['dilations'])),
        'PRIMARY_TCN_KERNEL':str(d['kernel']),
        'PRIMARY_TCN_DILATIONS':', '.join(map(str,d['dilations'])),
        'PRIMARY_CLUSTER_GAP':str(c['cluster_shot_gap']),
        'PRIMARY_TEST_FRACTION':f"{100*c['outer_test_cluster_fraction']:g}",
    }
    report=HERE/'evidence/b155_validation.json';check=HERE/'evidence/b155_checks.json'
    if not report.exists() and not check.exists():
        out.update(PRIMARY_STATUS='Methods revision; primary chronological experiments in progress.',
            PRIMARY_STATUS_KO='방법론 개정본: 공통 시간순 주 실험 진행 중.',
            PRIMARY_RESULTS='Primary chronological results are pending completion of the fixed comparison. No earlier internal-validation score is substituted for this evaluation.',
            PRIMARY_RESULTS_KO='고정된 비교의 공통 시간순 주 결과는 아직 완료되지 않았다. 이전 내부 검증 점수를 이 평가 결과로 대체하지 않는다.',
            PRIMARY_DETAILS='Primary seed-level, group-level and elapsed-time readouts are pending the same completed evaluation.',
            PRIMARY_DETAILS_KO='같은 주 평가의 seed별·군집별·경과 시간별 결과는 완료 후 제시한다.')
        return out
    assert report.is_file() and check.is_file(),'Incomplete primary evidence import'
    import build_results as B
    r,_=B.audited('b155_validation','b155_checks')
    out['PRIMARY_SELECTED_EPOCH']=str(r['selection']['common_epoch'])
    assert r['protocol']['development']==dev and r['protocol']['chronological_test']==test
    assert r['protocol']['grid_sha256']==m['grid_sha256']
    assert r['rows']==test['rows'] and r['clusters']==test['clusters']
    def effect(v):
        lo,hi=v['ci95'];assert v['excludes_zero']==(lo>0 or hi<0)
        digits=2
        while any(0<abs(x)<.5*10**(-digits) for x in (lo,hi)):digits+=1
        return f"{v['MSE_change_percent']:+.{digits}f}% [{lo:+.{digits}f}, {hi:+.{digits}f}]; "+('yes' if v['excludes_zero'] else 'no')
    keys=['TCN','LSTM','Mixer','Snapshot','TCN_BES','TCN_ECEI','fixed_TCN_Mixer','TRAIN_mean']
    metric_rows=[]
    for key in keys:
        v=r['metrics'][key];lo,hi=v['RMSE_ci95']
        metric_rows.append([names.get(key,key),f"{v['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}]",f"{v['MAE_eV']:.1f}",f"{v['bias_eV']:+.1f}"])
    main_pairs=['TCN_vs_Snapshot','TCN_vs_TCN_BES','TCN_vs_TCN_ECEI','TCN_vs_LSTM','TCN_vs_Mixer','fixed_TCN_Mixer_vs_TCN','fixed_TCN_Mixer_vs_Mixer']
    contrasts=table(['Candidate / reference','MSE change (%)'],[[pair_name(p),effect(r['contrasts'][p])] for p in main_pairs])
    metrics=table(['Estimator','RMSE (eV)','MAE (eV)','Bias (eV)'],metric_rows)
    out.update(PRIMARY_STATUS='Completed primary chronological evaluation; conditional intervals.',
        PRIMARY_STATUS_KO='공통 시간순 주 평가 완료: 조건부 구간을 보고함.',
        PRIMARY_RESULTS='**Table 1.** Common chronological TEST accuracy. Neural entries average all prespecified seeds.\n\n'+metrics+'\n\n**Table 2.** Paired primary contrasts. In the contrast tables, bold entries exclude zero. Green indicates an entirely negative interval, orange an entirely positive interval and grey an interval that includes zero.\n\n'+contrasts,
        PRIMARY_RESULTS_KO='**표 1.** 공통 시간순 TEST 정확도. 신경망은 지정한 모든 seed를 평균한다.\n\n'+metrics+'\n\n**표 2.** 대응 주 대조. 대조 표에서 굵은 글씨는 0 배제를 뜻한다. 녹색은 구간 전체가 음수, 주황색은 전체가 양수, 회색은 0 포함이다.\n\n'+contrasts,
        PRIMARY_DETAILS=table(['Contrast','Cluster-equal change (%)','Leave-one-group-out range (%)'],
            [[pair_name(p),f"{v['cluster_equal_MSE_change_percent']:+.2f} [{v['cluster_equal_ci95'][0]:+.2f}, {v['cluster_equal_ci95'][1]:+.2f}]; "+('yes' if v['cluster_equal_excludes_zero'] else 'no'),
              f"[{v['leave_one_cluster_out_range_percent'][0]:+.2f}, {v['leave_one_cluster_out_range_percent'][1]:+.2f}]"] for p,v in r['contrasts'].items() if 'HGB' not in p]))
    out['PRIMARY_DETAILS_KO']=out['PRIMARY_DETAILS']
    return out
