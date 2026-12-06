"""Independent NumPy correction/statistical audit on saved real-data artifacts."""
import math,zlib
import common148 as C
O=C.O;np=C.np


def independent_fit(x,y,g,alpha,balanced):
    mu=np.sum(x,axis=0)/len(x);sd=np.sqrt(np.sum((x-mu)**2,axis=0)/len(x));sd[sd<1e-8]=1.
    z=(x-mu)/sd
    if balanced:
        unique,count=np.unique(g,return_counts=True);lookup=dict(zip(unique,count));w=np.array([1/lookup[k] for k in g]);w/=w.mean()
    else:w=np.ones(len(g))
    center=np.sum(w[:,None]*z,axis=0)/sum(w);ym=float(np.dot(w,y)/sum(w));v=z-center
    if x.shape[1]:
        gram=(v*np.sqrt(w[:,None])).T@(v*np.sqrt(w[:,None]))/sum(w)
        gram.flat[::len(gram)+1]+=alpha;beta=np.linalg.solve(gram,v.T@(w*(y-ym))/sum(w))
    else:beta=np.empty(0)
    return mu,sd,beta,ym-float(center@beta)


def infer(x,params):
    mu,sd,beta,intercept=params
    return np.einsum('ij,j->i',(x-mu)/sd,beta)+intercept


def audit_fits(unit,receipt):
    folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');assert done['all_pass'] and done['sources']==receipt
    assert O.sha(folder/'TRAIN_features.npz')==done['TRAIN_features_sha256']
    assert O.sha(folder/'input.json')==done['input_sha256'];info=O.load(folder/'input.json')
    for p,h in [(info['backbone']['path'],info['backbone']['sha256'])]:assert O.sha(C.ROOT/p)==h
    a=dict(np.load(folder/'TRAIN_features.npz'));cal=a.pop('calibration');assert np.array_equal(cal,C.calibration(a['groups'],unit))
    fit=~cal;y=(a['y']-info['normalization']['ti_mu'])/info['normalization']['ti_sd'];residual=y-a['base']
    scores={'TCN_current':float(np.mean(residual[cal]**2))};models={}
    for arm,record in done['models'].items():
        x=C.features(a,arm);response=residual if arm.startswith('TCN_') else y;balanced=arm=='TCN_balanced';values=[]
        for alpha in ((0.,) if arm=='TCN_offset' else C.ALPHAS):
            p=independent_fit(x[fit],response[fit],a['groups'][fit],alpha,balanced)
            values.append((float(np.mean((infer(x[cal],p)-response[cal])**2)),alpha))
        loss,alpha=min(values);assert alpha==record['selected_alpha']
        for (value,alpha2),stored in zip(values,record['selection']):
            assert stored['alpha']==alpha2 and np.isclose(value,stored['calibration_MSE'],atol=1e-9,rtol=1e-8)
        path=folder/(arm+'.npz');assert O.sha(path)==record['model_sha256'];m=dict(np.load(path))
        p=independent_fit(x,response,a['groups'],alpha,balanced)
        for left,right in zip(p,(m['mu'],m['sd'],m['beta'],m['intercept'])):assert np.allclose(left,right,atol=1e-8,rtol=1e-7)
        models[arm]=p
        if arm in C.CHOICES:scores[arm]=loss
    chosen=min(C.CHOICES,key=lambda k:(scores[k],C.CHOICES.index(k)));assert chosen==done['TRAIN_selected']
    return info,models,chosen


def audit_statistics(unit,a,pred,results):
    names=list(pred);matrix=np.column_stack([pred[k] for k in names]);checked=0
    for scope,(lo,hi) in C.BINS.items():
        take=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope;record=results[key]
        unique,ids=np.unique(a['groups'][take],return_inverse=True);n=len(unique)
        assert record['rows']==int(take.sum()) and record['clusters']==n
        if take.sum()<30 or n<2:assert record['status']=='NOT READ';continue
        error=matrix[take]-a['y'][take,None];sq=error**2
        sums=np.zeros((n,len(names)));count=np.zeros(n);np.add.at(sums,ids,sq);np.add.at(count,ids,1.)
        raw=np.mean(sq,axis=0);assert np.allclose(raw,sums.sum(0)/sum(count),atol=1e-5,rtol=1e-11)
        rng=np.random.default_rng([148,zlib.crc32(key.encode())]);draw=[]
        for _ in range(40):
            weights=rng.multinomial(n,np.repeat(1/n,n),size=500)
            draw.append(np.einsum('bc,cm->bm',weights,sums)/np.einsum('bc,c->b',weights,count)[:,None])
        draw=np.concatenate(draw)
        for j,name in enumerate(names):
            m=record['metrics'][name]
            assert np.isclose(raw[j],m['MSE_eV2'],rtol=1e-11)
            assert np.isclose(np.sqrt(raw[j]),m['RMSE_eV'],rtol=1e-11)
            assert np.isclose(np.abs(error[:,j]).mean(),m['MAE_eV'],rtol=1e-11)
            assert np.isclose(error[:,j].mean(),m['bias_eV'],rtol=1e-10,atol=1e-8)
            assert np.allclose(np.percentile(draw[:,j],[2.5,97.5]),m['MSE_ci95'],rtol=1e-10,atol=1e-5)
        for pair,v in record['contrasts'].items():
            left,right=pair.split('_vs_');i,j=names.index(left),names.index(right)
            delta=100*(raw[i]/raw[j]-1);ci=np.percentile(100*(draw[:,i]/draw[:,j]-1),[2.5,97.5])
            assert np.isclose(delta,v['MSE_change_percent'],atol=1e-8,rtol=1e-8)
            assert np.allclose(ci,v['ci95'],atol=1e-8,rtol=1e-8)
            assert bool(ci[0]>0 or ci[1]<0)==v['excludes_zero'];checked+=1
    return checked


def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert report['sources']==receipt
    checks={};intervals=0
    for unit in C.UNITS:
        C.status('independent_numpy_audit',unit);info,models,chosen=audit_fits(unit,receipt);artifact=report['artifacts'][unit];folder=C.OUT/unit
        for name,key in [('VAL_features.npz','VAL_features_sha256'),('VAL_predictions.npz','VAL_predictions_sha256')]:assert O.sha(folder/name)==artifact[key]
        a=dict(np.load(folder/'VAL_features.npz'));pred=dict(np.load(folder/'VAL_predictions.npz'));mu=info['normalization']['ti_mu'];sd=info['normalization']['ti_sd']
        for arm,params in models.items():
            expected=infer(C.features(a,arm),params)
            if arm.startswith('TCN_'):expected+=a['base']
            expected=expected*sd+mu;assert np.allclose(expected,pred[arm],atol=1e-5,rtol=1e-7)
        assert np.allclose(pred['TCN_current'],a['base'].astype(np.float64)*sd+mu,atol=1e-8,rtol=1e-12)
        assert np.array_equal(pred['TRAIN_selected'],pred[chosen])
        for rel,h in artifact['reference_receipts'].items():assert O.sha(C.ROOT/rel)==h
        for name in ['TCN_extended','LSTM_extended','LSTM_B134','fast_HGB','TRAIN_mean']:
            assert np.isfinite(pred[name]).all()
        intervals+=audit_statistics(unit,a,pred,report['results'])
        checks[unit]={'all_pass':True,'independent_numpy_solve_and_full_VAL_corrections':True,'TRAIN_selected':chosen,'same_scoring_support':True,'current_shot_CES_inputs':0,'TRAIN_rows':info['TRAIN_rows']}
    assert C.sources()==receipt
    audit={'all_pass':True,'report_sha256':O.sha(C.OUT/'report.json'),'units':checks,'independently_verified_contrasts':intervals,'limits':['Frozen TCN full equations/optimization not independently reimplemented.','Conditional correction calibration reused a backbone learned on all outer TRAIN.']}
    O.save(C.OUT/'checks.json',audit)
    evidence=C.ROOT/'paper/evidence';evidence.mkdir(parents=True,exist_ok=True)
    (evidence/'b148_targeted.json').write_bytes((C.OUT/'report.json').read_bytes());O.save(evidence/'b148_checks.json',audit)
    lines=['# B148 zero-CES targeted corrections','',report['scope'],'','All four designs, fixed supports. Negative MSE change means smaller candidate MSE. Conditional paired cluster intervals; reused internal VAL.','', '| Design | Candidate / reference | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for unit in C.UNITS:
        for pair,v in report['results'][unit+'|all']['contrasts'].items():
            lines.append(f"| {unit} | {pair} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    lines+=['','TRAIN-selected choices, horizon-specific results and CPU latency are retained in JSON. No automatic adoption or new backbone training.']
    (C.ROOT/'paper/b148_targeted.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    O.save(C.OUT/'complete.json',audit);print('B148 VERIFIED_COMPLETE',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
