"""Independent support/hash and two-equation statistical readout of EpICL."""
from pathlib import Path
import sys,zlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE));import export as E
O=E.O;np=O.np;OUT=E.OUT
BINS={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}


def main():
    exported=O.load(OUT/'export.json');assert E.sources()==exported['sources']
    result={};audit={};latency={}
    for unit in O.UNITS:
        folder=OUT/unit;inf=O.load(folder/'inference.json');assert inf['all_pass']
        assert O.sha(folder/'predictions.npz')==inf['prediction_sha256']
        assert O.sha(folder/'query.npz')==inf['query_sha256'] and O.sha(folder/'train.npz')==inf['context_sha256']
        for name in ('score.npz','query.npz','train.npz'):
            p=folder/name;assert O.sha(p)==exported['files'][p.relative_to(ROOT).as_posix()]
        with np.load(folder/'score.npz') as z:s={k:z[k] for k in z.files}
        with np.load(folder/'query.npz') as z:q={k:z[k] for k in z.files}
        with np.load(folder/'predictions.npz') as z:p={k:z[k] for k in z.files}
        assert np.array_equal(p['gi'],q['gi']) and np.isfinite(s['y']).all()
        hgb=O.joblib.load(folder/'HGB_context.joblib')
        assert np.allclose(O.tree_prediction(hgb,q['X'][:128]),p['HGB_context'][:128],rtol=1e-10,atol=1e-8)
        names=['EpICL_small','HGB_context',*exported['units'][unit]['reference_names']]
        pred=np.column_stack([p['mean'],p['HGB_context'],*[s[n] for n in names[2:]]])
        assert np.isfinite(pred).all() and pred.shape[0]==len(s['y'])
        latency[unit]=inf['latency_GPU_seconds'];audited=0
        for scope,(lo,hi) in BINS.items():
            mask=(q['horizon']>=lo)&(q['horizon']<hi);key=unit+'|'+scope
            groups,inv=np.unique(s['cluster'][mask],return_inverse=True);n=len(groups)
            if mask.sum()<30 or n<2:
                result[key]={'status':'NOT READ','rows':int(mask.sum()),'clusters':n};continue
            err=pred[mask]-s['y'][mask,None];squared=err**2;point=squared.mean(0)
            count=np.bincount(inv,minlength=n);sums=np.column_stack([np.bincount(inv,weights=squared[:,i],minlength=n) for i in range(len(names))])
            alternate=np.stack([squared[inv==g].sum(0) for g in range(n)])
            assert np.allclose(sums,alternate,rtol=1e-11,atol=1e-5)
            assert np.allclose(point,sums.sum(0)/count.sum(),rtol=1e-11)
            rng=np.random.default_rng([138,zlib.crc32(key.encode())]);draws=[];other=[]
            for _ in range(40):
                weights=rng.multinomial(n,np.full(n,1/n),size=500)
                draws.append((weights@sums)/(weights@count)[:,None])
                other.append(np.einsum('bg,gm->bm',weights,alternate)/np.einsum('bg,g->b',weights,count)[:,None])
            draws=np.concatenate(draws);other=np.concatenate(other);contrasts={}
            for j,name in enumerate(names[1:],1):
                d=100*(draws[:,0]/draws[:,j]-1);ci=np.quantile(d,[.025,.975])
                alt=np.percentile(100*(other[:,0]/other[:,j]-1),[2.5,97.5]);assert np.allclose(ci,alt,atol=1e-8,rtol=1e-8)
                contrasts[name]={'MSE_change_percent':float(100*(point[0]/point[j]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)};audited+=1
            result[key]={'status':'EVALUATED','rows':int(mask.sum()),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'RMSE_eV':float(np.sqrt(point[j])),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'EpICL_predictive95':{'coverage':float(np.mean((s['y'][mask]>=p['lo'][mask])&(s['y'][mask]<=p['hi'][mask]))),'mean_width_eV':float(np.mean(p['hi'][mask]-p['lo'][mask])),'mean_epistemic_sd_eV':float(np.mean(p['epistemic'][mask])),'mean_aleatoric_sd_eV':float(np.mean(p['aleatoric'][mask]))},'EpICL_contrasts':contrasts}
        audit[unit]={'all_pass':True,'intervals_independently_recomputed':audited,'export':exported['units'][unit]['audits']}
    scope='Exploratory F-only zero current-shot CES; four stored internal VAL units, full original segments and identical real-label supports. Fixed pretrained EpICL small,512 TRAIN context, one estimator; not fine-tuned, not an EpICL family ceiling.'
    report={'batch':'B138','scope':scope,'sources':exported['sources'],'provenance':O.load(OUT/'environment.json'),'designs':list(O.UNITS),'results':result,'single_query_GPU_latency':latency,'GP_fast_real_history':'NOT APPLICABLE to zero-CES equal-information comparison','ordinary_CES_history_and_EpICL_feedback':'NOT RUN','limits':['Original internal VAL reused; no untouched TEST claim.','Conditional cluster intervals omit refitting/context-selection/multiplicity uncertainty.','Foundation pretraining is external and not controlled by this study.','Interval coverage is empirical, not guaranteed calibration.','No causal diagnostic-error decomposition or whole-shot/10ms stability claim.','Independent statistical audit does not independently reproduce the full pretrained neural equations.']}
    path=ROOT/'docs/paper/b138_epicl.json';O.save(path,report)
    O.save(ROOT/'docs/paper/b138_checks.json',{'all_pass':True,'report_sha256':O.sha(path),'units':audit})
    lines=['# B138 EpICL comparison','',scope,'','Negative MSE change means lower error than the named same-support comparator.','', '| Unit / horizon | EpICL versus | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,value in result.items():
        for ref,c in value.get('EpICL_contrasts',{}).items():lines.append(f"| {key} | {ref} | {c['MSE_change_percent']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['excludes_zero']} |")
        if value['status']!='EVALUATED':lines.append('| '+key+' | NOT READ | - | - | - |')
    lines+=['','GP+fast with real CES history is not an equal-information zero-CES comparator. Ordinary history-available EpICL and recursive temperature-feedback EpICL: NOT RUN. Timing excludes feature acquisition.']
    (ROOT/'docs/paper/b138_epicl.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    O.save(OUT/'complete.json',{'all_pass':True,'sources':exported['sources'],'report_sha256':O.sha(path)})


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
