"""Verify private B160 arithmetic, then import an aggregate-only evidence copy."""
from pathlib import Path
import argparse,hashlib,json,copy
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def import_verified(folder):
    source=read(folder/'report.json');check=read(folder/'checks.json')
    assert check['all_pass'] and check['report_sha256']==sha(folder/'report.json')
    assert check['pack_sha256']==source['pack_sha256']==sha(folder/'features.npz')
    base=read(HERE/'evidence/b155_validation.json');assert base['prediction_sha256']==sha(folder/'TEST_predictions.npz')
    data=dict(np.load(folder/'features.npz',allow_pickle=False));pred=dict(np.load(folder/'TEST_predictions.npz',allow_pickle=False))
    finite=np.isfinite(data['truth']);truth=data['truth'][finite];group=data['group'][finite];point=data['point'][finite]
    assert len(truth)==base['rows'] and np.array_equal(point,pred['TCN_BES'])
    groups=np.unique(group);counts=np.array([(group==g).sum() for g in groups]);weights=np.random.default_rng(16020261208).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=20000)
    differences=[]
    for key,value in source['contrasts'].items():
        candidate,reference=key.split('_vs_');a=(pred[candidate]-truth)**2;b=(pred[reference]-truth)**2
        sa=np.array([a[group==g].sum(dtype=np.float64) for g in groups]);sb=np.array([b[group==g].sum(dtype=np.float64) for g in groups])
        assert np.isclose(sa.sum(),a.sum(),rtol=1e-12,atol=1e-6) and np.isclose(sb.sum(),b.sum(),rtol=1e-12,atol=1e-6)
        estimate=float(100*(a.mean()/b.mean()-1));assert np.isclose(estimate,value['MSE_change_percent'],rtol=0,atol=1e-9)
        replicas=100*((weights@sa)/(weights@sb)-1)
        for j in range(10):assert np.isclose(replicas[j],100*(sum(float(w)*float(s) for w,s in zip(weights[j],sa))/sum(float(w)*float(s) for w,s in zip(weights[j],sb))-1),atol=1e-9,rtol=0)
        ci=np.quantile(replicas,[.025,.975]);difference=float(np.max(np.abs(ci-value['ci95'])));assert difference<1e-8;differences.append(difference)
        assert value['excludes_zero']==bool(ci[0]>0 or ci[1]<0)
    far=data['distance']>source['support_threshold'];large=np.abs(data['point']-data['truth'])>source['target_sd']
    masks=dict(all=finite,support_near=finite&~far,support_distant=finite&far,near_small_error=finite&~far&~large,distant_small_error=finite&far&~large,near_large_error=finite&~far&large,distant_large_error=finite&far&large)
    for key,mask in masks.items():
        cell=source['cells'][key];assert int(mask.sum())==cell['rows'] and len(np.unique(data['group'][mask]))==cell['groups']
        if mask.any():assert np.isclose(np.sqrt(np.mean((data['point'][mask]-data['truth'][mask])**2)),cell['RMSE_eV'])
    indices=data['neighbour_dev_position'];neighbours=data['dev_shot'][indices]
    assert np.all(neighbours!=data['shot'][:,None]) and np.all(np.diff(np.sort(neighbours,axis=1),axis=1)!=0)
    for case in source['cases']:
        j=case['outer_position'];ix=indices[j];assert int(data['shot'][j])==case['shot']
        assert data['dev_truth'][ix].tolist()==case['nearest_TRAIN_target_eV'] and data['dev_point'][ix].tolist()==case['nearest_TRAIN_prediction_eV']
    public=copy.deepcopy(source);public['case_count']=len(public.pop('cases'));public.pop('normalization')
    public['private_report_sha256']=sha(folder/'report.json');public['publication_redactions']=['individual case observations','feature normalization arrays']
    path=HERE/'evidence/b160_support.json';path.write_text(json.dumps(public,indent=2,allow_nan=False)+'\n',encoding='utf8')
    audit=dict(all_pass=True,report_sha256=sha(path),private_report_sha256=sha(folder/'report.json'),original_pack_sha256=sha(folder/'features.npz'),
        independent_row_group_arithmetic=True,independent_percentiles_max_abs_difference=max(differences),support_cells_and_neighbours_verified=True,raw_case_observations_not_published=True)
    (HERE/'evidence/b160_checks.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8');print(json.dumps(audit))


def tokens(table):
    import build_results as B
    paths=[HERE/'evidence/b160_support.json',HERE/'evidence/b160_checks.json']
    if not any(p.exists() for p in paths):return dict(PERSISTENCE_RESULTS='',PERSISTENCE_RESULTS_KO='',SUPPORT_RESULTS='',SUPPORT_RESULTS_KO='',PERSISTENCE_SUMMARY='',PERSISTENCE_SUMMARY_KO='',ABSTRACT_PERSISTENCE='',ABSTRACT_PERSISTENCE_KO='')
    assert all(p.exists() for p in paths);r,_=B.audited('b160_support','b160_checks')
    names={'Snapshot':'Snapshot MLP','TCN':'BES/ECEI TCN','TCN_BES':'BES-only TCN','LSTM':'LSTM','Mixer':'Mixer'}
    rows=[]
    for name in ('TCN_BES',):
        value=r['contrasts'][name+'_vs_TRAIN_mean'];lo,hi=value['ci95'];flag='yes' if value['excludes_zero'] else 'no'
        rows.append([names[name],f"{value['MSE_change_percent']:+.2f}% [{lo:+.2f}, {hi:+.2f}]; {flag}"])
    comparison=table(['Estimator / persistence','MSE change (%)'],rows)
    conditions=[]
    for key,label in [('support_near','TRAIN-support near'),('support_distant','TRAIN-support distant')]:
        allrows=r['cells'][key]['rows'];bad=r['cells']['near_large_error' if key=='support_near' else 'distant_large_error']['rows']
        conditions.append([label,f'{bad:,} / {allrows:,}',f'{100*bad/allrows:.1f}%'])
    condition=table(['Input support','Large-error / scored rows','Large-error rate'],conditions)
    text='**Table 5.** Paired contrast against persistence. Bold denotes a 95% interval excluding zero.\n\n'+comparison
    textko='**표 5.** Persistence 대비 대응 대조. 굵은 글씨는 95% 구간의 0 배제를 뜻한다.\n\n'+comparison
    baseline=r['contrasts']['TCN_BES_vs_TRAIN_mean']
    hi=baseline['ci95'][1]
    assert baseline['excludes_zero'] and hi<0
    reduction = -baseline['MSE_change_percent']
    abstract = (
        f'On the larger chronological snapshot cohort, the BES-only TCN reduced temperature MSE by {reduction:.2f}% '
        'relative to predicting the mean training temperature at every frame.'
    )
    abstract_ko = (
        f'시간순으로 분리한 스냅샷 평가에서 BES 단독 TCN의 온도 MSE는 학습 평균을 계속 출력하는 기준보다 {reduction:.2f}% 작았다.'
    )
    summary="The BES-only TCN estimates temperature more accurately than TRAIN-mean persistence."
    summary_ko="BES 단독 TCN이 학습 평균 persistence보다 온도를 더 정확하게 추정했다."
    support=f"**Table 8.** Large residuals within and outside the defined TRAIN support. A large residual exceeds the TRAIN target SD ({r['target_sd']:.1f} eV). These are descriptive error counts, not invalid measurements.\n\n"+condition
    supportko=f"**표 8.** TRAIN 지지집합 안팎의 큰 예측 오차. 큰 오차 기준은 TRAIN 표적 표준편차({r['target_sd']:.1f} eV) 초과다. 비유효 측정 기록 수가 아닌 기술적 예측 오차 집계다.\n\n"+condition
    return dict(PERSISTENCE_RESULTS=text,PERSISTENCE_RESULTS_KO=textko,SUPPORT_RESULTS=support,SUPPORT_RESULTS_KO=supportko,
                PERSISTENCE_SUMMARY=summary,PERSISTENCE_SUMMARY_KO=summary_ko,
                ABSTRACT_PERSISTENCE=abstract,ABSTRACT_PERSISTENCE_KO=abstract_ko)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--import-private',type=Path,required=True);args=p.parse_args();import_verified(args.import_private)
