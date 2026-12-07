"""Independent head equations, calibration and discharge-statistics audit."""
import common152 as C
import data152 as D
import run152 as R
import sys
sys.path.insert(0,str(C.S.HERE))
from verify150 import audit_statistics
O=C.O;np=C.np;torch=C.torch

def equivalent(left,right):
    if isinstance(left,dict):
        assert left.keys()==right.keys()
        for k in left:equivalent(left[k],right[k])
    elif isinstance(left,list):assert np.allclose(left,right,atol=1e-5,rtol=2e-5)
    elif isinstance(left,(float,np.floating)):assert np.isclose(left,right,atol=1e-5,rtol=2e-5),(left,right)
    else:assert left==right

def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert report['sources']==receipt;ctx=O.D.Context();checks={}
    for unit in C.UNITS:
        C.status('independent_numpy',unit);folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');info=O.load(folder/'input.json');history=O.load(folder/'history.json');ctx.unit(unit)
        assert done['sources']==receipt and done['all_pass']
        for name,file in [('input','input.json'),('history','history.json'),('identity','TRAIN_identity.npz'),('calibration','calibration.npz')]:assert O.sha(folder/file)==done[name+'_sha256']
        for arm,h in done['models'].items():
            assert O.sha(folder/(arm+'.pt'))==h and len(history[arm])==C.EPOCHS
            assert all(v['rows']==info['TRAIN_fit_rows'] and v['epoch']==j+1 for j,v in enumerate(history[arm]))
        for item in info['Mirnov_files'].values():assert O.sha(C.ROOT/item['path'])==item['sha256']
        train=C.N.build(ctx,'train');identity=dict(np.load(folder/'TRAIN_identity.npz'));eligible=np.flatnonzero(train['eligible']);calmask,held=C.split(train['groups'][eligible],unit)
        assert np.array_equal(identity['gi'],train['gi'][eligible]) and np.array_equal(identity['groups'],train['groups'][eligible]) and np.array_equal(identity['cal'],calmask) and np.array_equal(identity['held_groups'],held)
        art=report['artifacts'][unit]
        for name,file in [('distribution','VAL_distributions.npz'),('support','VAL_support.npz'),('calibrated','calibrated.json'),('mean','VAL_mean_comparison.npz')]:assert O.sha(folder/file)==art[name+'_sha256']
        a=dict(np.load(folder/'VAL_support.npz'));original=C.N.build(ctx,'val')
        for key in ('gi','eligible','groups','horizon'):assert np.array_equal(a[key],original[key])
        assert np.array_equal(a['y'],original['y'],equal_nan=True)
        z=dict(np.load(folder/'VAL_distributions.npz'));mc,files=D.apply(ctx,a,info['Mirnov_stats']);assert np.array_equal(mc,z['features'][:,-4:]);assert files==O.load(folder/'calibrated.json')['Mirnov_files']
        assert np.allclose(z['features'][:,128:142],original['X'],atol=2e-6,rtol=2e-6)
        cal=dict(np.load(folder/'calibration.npz'));cd=R.predict_heads(unit,cal['features'],cal['base'],info,numpy=True);dist=R.predict_heads(unit,z['features'],z['base'],info,numpy=True)
        assert np.isclose(np.mean((cal['y']-cal['base'])**2),info['homoscedastic_variance'],atol=1e-8,rtol=1e-6)
        for arm,record in info['records'].items():
            if record['status']!='FITTED':continue
            m,v=cd[arm+'_raw'];scale=max(float(np.mean((cal['y']-m)**2/v)),1e-12);assert np.isclose(scale,record['calibration_variance_multiplier'],atol=1e-6,rtol=2e-5)
        scale=max(float(np.mean((cal['y']-cd['ensemble_raw'][0])**2/cd['ensemble_raw'][1])),1e-12);stored=O.load(folder/'calibrated.json');assert np.isclose(scale,stored['ensemble_variance_multiplier'],rtol=2e-5)
        dist['ensemble_calibrated']=(dist['ensemble_raw'][0],dist['ensemble_raw'][1]*stored['ensemble_variance_multiplier']);cd['ensemble_calibrated']=(cd['ensemble_raw'][0],cd['ensemble_raw'][1]*stored['ensemble_variance_multiplier'])
        thresholds={k:(np.quantile(np.sqrt(v),[.25,.5,.75])*ctx.stats['ti_sd']).tolist() for k,(m,v) in cd.items()};equivalent(thresholds,stored['thresholds_eV'])
        for j,name in enumerate(z['names']):
            m,v=dist[name];m=m*ctx.stats['ti_sd']+ctx.stats['ti_mu'];v=v*ctx.stats['ti_sd']**2
            assert np.allclose(m,z['mean'][:,j],atol=.02,rtol=1e-5) and np.allclose(v,z['var'][:,j],atol=.1,rtol=2e-5)
        # Recompute every interval from saved full-precision distributions using
        # separate normal PDF/CDF and add.at/einsum accumulation paths.
        saved={str(name):(z['mean'][:,j],z['var'][:,j]) for j,name in enumerate(z['names'])};r,k=R.readouts(unit,a,saved,stored['thresholds_eV'],independent=True)
        equivalent(r,{key:report['results'][key] for key in r});equivalent(k,{key:report['risk_coverage'][key] for key in k})
        pred=dict(np.load(folder/'VAL_mean_comparison.npz'));audit_statistics(unit,a,pred,report['mean_comparison'],seed=152)
        prior=C.P.OUT/unit/'VAL_ZERO.npz';assert O.sha(prior)==art['B151_ZERO_sha256'];old=dict(np.load(prior))
        for name in ('TCN','LSTM','Mixer',*C.P.NAMES):assert np.array_equal(pred['B151_'+name],old[name])
        checks[unit]={'all_pass':True,'full_VAL_head_NumPy_replay':True,'calibration_recalculated':True,'all_bootstrap_intervals_recalculated':True,'actual_CES_inputs':0,'Mirnov_available':any(s['enabled'] for s in info['Mirnov_stats'])}
    assert C.sources()==receipt
    lines=['# B152 conditional uncertainty','',*report['limits'],'','| Design | Model | NLL | 95% coverage | Mean 95% width (eV) |','|---|---|---:|---:|---:|']
    for unit in C.UNITS:
        r=report['results'][unit+'|all']
        if r['status']!='EVALUATED':continue
        for name in ('TCN_homoscedastic','variance_BE_calibrated','variance_BEMC_calibrated','ensemble_calibrated'):
            if name+'|NLL' not in r['metrics']:continue
            m=r['metrics'];fields=[m[name+'|'+key] for key in ('NLL','coverage95','width95_eV')]
            lines.append('| '+unit+' | '+name+' | '+' | '.join(f"{v['point']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]" for v in fields)+' |')
    (C.ROOT/'paper/b152_uncertainty.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');C.finish(C,report,{'all_pass':True,'units':checks},'b152_uncertainty');print('B152 VERIFIED_COMPLETE',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
