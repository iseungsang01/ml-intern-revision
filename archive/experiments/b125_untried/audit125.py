"""Independent NumPy GRU, raw-time filter and paired TRAIN/VAL result audit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import torch
import common125 as C
import data125 as D
from models125 import numpy_forward

def interval(a,b,cluster,seed):
    groups,inv=np.unique(cluster,return_inverse=True);n=len(groups)
    sa=np.bincount(inv,weights=a);sb=np.bincount(inv,weights=b)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(40):
        w=rng.multinomial(n,np.full(n,1/n),size=500);draws.extend((100*((w@sa)/(w@sb)-1)).tolist())
    lo,hi=np.quantile(draws,[.025,.975])
    return {'MSE_change_percent':float(100*(a.mean()/b.mean()-1)),'ci95':[float(lo),float(hi)],
        'excludes_zero':bool(lo>0 or hi<0),'clusters':n,'draws':20000,'fixed_fit_VAL_conditional':True}

def raw_filter_audit(data):
    g=dict(np.load(C.ROOT/'data/.b73/grid.npz',allow_pickle=False));maximum=0.
    for s in data['train']['D10']:
        take=min(32,len(s['gi']));t=g['time'][s['gi'][:take]].astype('float64');p=s['x'][:take,35].astype('float64')*5.
        # Direct causal convolution, independent of recurrence implementation.
        values=[]
        for tau in C.FILTER_SECONDS:
            v=[]
            for j in range(take):
                val=np.exp(-(t[j]-t[0])/tau)*p[0]
                for k in range(j):val+=p[k]*(np.exp(-(t[j]-t[k+1])/tau)-np.exp(-(t[j]-t[k])/tau))
                v.append(val)
            values.append(v)
        expected=np.asarray(values).T/5.;actual=s['x'][:take,36:39]
        maximum=max(maximum,float(np.max(np.abs(expected-actual))))
        assert np.allclose(expected,actual,atol=2e-6,rtol=1e-5)
    return {'actual_TRAIN_segments':len(data['train']['D10']),'max_filter_difference_scaled':maximum,'direct_left_hold_convolution':True}

def main():
    torch.set_num_threads(2);sources=C.sources();reports={};files={}
    for ui,unit in enumerate(C.UNITS):
        data,refs,meta=D.build(unit);checks=raw_filter_audit(data);errors={};models={};clusters=None
        for kind in C.KINDS:
            folder=C.folder(unit,kind);done=C.read(folder/'complete.json');cfg=C.read(folder/'config.json')
            assert done['all_pass'] and done['sources']==cfg['sources']==sources and cfg['data']==meta
            for name,h in done['files'].items():assert C.sha(folder/name)==h
            hist=C.read(folder/'history.json');latest=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
            assert latest['history']==hist and latest['validated'] and latest['next_epoch']==len(hist)+1 and latest['sources']==sources
            assert all(k in latest for k in ('optimizer','scheduler','rng_cpu','rng_cuda','rng_numpy','rng_python'))
            best=int(np.argmin([h['mean_val_mse_eV2'] for h in hist]));assert best+1==done['best_epoch']
            significant,last,low=float('inf'),0,0
            scheduler_best=float('inf');bad=0;expected_lr=.001;eligible=[]
            for i,h in enumerate(hist,1):
                assert h['epoch']==i and np.isclose(np.mean(h['val_mse_by_rule_eV2']),h['mean_val_mse_eV2'])
                assert h['lr_used']==expected_lr
                if h['mean_val_mse_eV2']<scheduler_best*(1-1e-4):scheduler_best=h['mean_val_mse_eV2'];bad=0
                else:bad+=1
                if bad>5:
                    reduced=max(expected_lr*.5,1e-5)
                    if expected_lr-reduced>1e-8:expected_lr=reduced
                    bad=0
                assert np.isclose(h['lr_next'],expected_lr,atol=0,rtol=1e-12)
                if h['mean_val_mse_eV2']<significant*.999:significant,last=h['mean_val_mse_eV2'],i
                low=low+1 if h['lr_used']<=1e-5 else 0
                assert h['last_significant_epoch']==last and h['low_lr_streak']==low
                eligible.append(i>=100 and low>=10 and i-last>=20 and h['stop_check_elapsed_seconds']<7200)
                assert h['stop_check_elapsed_seconds']>=h['elapsed_seconds']
            assert not any(eligible[:-1]),'Did not stop at first registered convergence'
            assert done['converged']==eligible[-1]
            assert (done['stop']=='registered_statistical_stop')==done['converged']
            assert latest['best_epoch']==done['best_epoch'] and latest['best_val_mse']==done['best_val_mse']==hist[best]['mean_val_mse_eV2']
            assert latest['low_lr_streak']==low and latest['last_significant_epoch']==last and latest['significant_best']==significant
            assert done['updates']==hist[-1]['updates'] or done['stop']=='wall_safety_incomplete_epoch'
            assert latest['scheduler']['last_epoch']==len(hist) and latest['scheduler']['num_bad_epochs']==bad
            assert latest['scheduler']['best']==scheduler_best
            assert np.isclose(latest['optimizer']['param_groups'][0]['lr'],expected_lr,atol=0,rtol=1e-12)
            assert np.isclose(latest['scheduler']['_last_lr'][0],expected_lr,atol=0,rtol=1e-12)
            weights={k:v.numpy() for k,v in torch.load(folder/'best.pt',map_location='cpu',weights_only=True).items()}
            saved=dict(np.load(folder/'validation.npz',allow_pickle=False));ee=[];maxdiff=0.
            for rid,rule in enumerate(C.RULES):
                ids=[];pred=[];truth=[];cl=[]
                for b in D.batches(data['val'][rule],batch_size=32):
                    p=numpy_forward(weights,b['x'].numpy(),kind,meta['stats']['ti_mu'],meta['stats']['ti_sd'])*1000.
                    m=b['mask'].numpy();ids.extend(b['row_idx'][m]);pred.extend(p[m]);truth.extend(b['truth_eV'][m]);cl.extend(b['cluster'][m])
                order=np.argsort(ids);ids=np.asarray(ids)[order];p=np.asarray(pred)[order];y=np.asarray(truth)[order];cl=np.asarray(cl)[order]
                keep=saved['rule']==rid
                assert np.array_equal(ids,saved['row_idx'][keep]) and np.array_equal(cl,saved['cluster'][keep])
                assert np.array_equal(y,saved['truth'][keep]) and np.array_equal(saved['gp_fair'][keep],refs[rule]['gp'])
                assert np.array_equal(saved['gp_mixture'][keep],refs[rule]['gp_mixture'])
                assert np.allclose(p,saved['prediction'][keep],atol=.1,rtol=1e-4),(unit,kind,rule,'independent GRU mismatch')
                assert (p>0).all();maxdiff=max(maxdiff,float(np.max(np.abs(p-saved['prediction'][keep]))))
                e=(saved['prediction'][keep].astype('float64')-y)**2;ee.append(e)
                assert np.isclose(e.mean(),hist[best]['val_mse_by_rule_eV2'][rid],atol=.01,rtol=1e-8)
                if 'GP_fair' not in errors and rid==0:clusters=cl
            errors[kind]=np.mean(ee,axis=0)
            if 'GP_fair' not in errors:
                errors['GP_fair']=np.mean([(saved['gp_fair'][saved['rule']==i].astype('float64')-saved['truth'][saved['rule']==i])**2 for i in range(7)],axis=0)
                errors['GP_mixture']=np.mean([(saved['gp_mixture'][saved['rule']==i].astype('float64')-saved['truth'][saved['rule']==i])**2 for i in range(7)],axis=0)
            models[kind]={'epochs':len(hist),'best_epoch':best+1,'converged':done['converged'],
                'parameters':cfg['parameters'],'updates':done['updates'],
                'mean_VAL_MSE_eV2':float(errors[kind].mean()),'mean_VAL_RMSE_eV':float(np.sqrt(errors[kind].mean())),
                'rule_VAL_MSE_eV2':[float(e.mean()) for e in ee],
                'max_independent_numpy_difference_eV':maxdiff,'history':hist}
            files[str(folder.relative_to(C.OUT))+'/complete.json']=C.sha(folder/'complete.json')
            C.event(phase='independent_audit',unit=unit,kind=kind)
        for kind,m in models.items():
            m['versus_direct']=interval(errors[kind],errors['direct'],clusters,20261130+ui)
            m['versus_TRAIN_only_GP_fast']=interval(errors[kind],errors['GP_fair'],clusters,20261130+ui)
            m['versus_TRAIN_only_GP_mixture']=interval(errors[kind],errors['GP_mixture'],clusters,20261130+ui)
        contrasts={}
        for a,b in [(k,'direct') for k in C.KINDS if k!='direct']+[('GP_mixture','GP_fair')]:
            contrasts[a+'_vs_'+b]=interval(errors[a],errors[b],clusters,20261130+ui)
        reports[unit]={'models':models,'contrasts':contrasts,'data':meta,'filter_audit':checks,
            'rows_per_rule':len(clusters),'clusters':len(np.unique(clusters)),'GP_fair_mean_VAL_MSE_eV2':float(errors['GP_fair'].mean()),'GP_mixture_mean_VAL_MSE_eV2':float(errors['GP_mixture'].mean())}
    aggregate={};baseline=float(np.mean([v['models']['direct']['mean_VAL_MSE_eV2'] for v in reports.values()]));gp=float(np.mean([v['GP_fair_mean_VAL_MSE_eV2'] for v in reports.values()]))
    for kind in C.KINDS:
        score=float(np.mean([v['models'][kind]['mean_VAL_MSE_eV2'] for v in reports.values()]));converged=all(v['models'][kind]['converged'] for v in reports.values())
        aggregate[kind]={'mean_unit_rule_VAL_MSE_eV2':score,'RMSE_from_mean_MSE_eV':float(np.sqrt(score)),'MSE_change_percent_vs_direct':100*(score/baseline-1),
            'MSE_change_percent_vs_TRAIN_only_GP_fast':100*(score/gp-1),'all_fits_converged':converged,
            'descriptive_one_percent_help_gate':bool(kind!='direct' and converged and score<=.99*baseline)}
    result={'all_pass':True,'sources':sources,'units':reports,'aggregate_descriptive':aggregate,'fit_receipts':files,
        'new_production_fits':24,'TEST_constructed_or_scored':False,'scope':'Exploratory reused TRAIN/VAL; one seed; conditional fixed-fit intervals omit selection/refit uncertainty.',
        'model_scope':'Causal positive GRU loss/head comparisons and learned latent observers; not physical-state or calibrated-uncertainty identification.',
        'limits':['Four designs equally reported; no aggregate CI, one seed, no TEST.',
            'Robust losses alter the fitted functional and gradient scale; pure MSE validation does not make their objectives identical.',
            'Gaussian variance is a joint-NLL training head, not faithful regression or calibrated physical noise.',
            'Observers use learned pseudo-observations every grid row, not independent repeated CES measurements.',
            'Observer architectures differ from GRU; differences cannot be attributed solely to probabilistic filtering.',
            'Discrete vs continuous observers also differ in process-variance time scaling, not only time discretization.',
            'Same frozen B124 eligible NBI segments and F-only support; not a rerun of the old B90 dual-head protocol.',
            'A new untouched campaign with arrival timestamps and matched refit seeds could overturn a negative result.']}
    C.save(C.OUT/'audit.json',result);C.save(C.ROOT/'docs/paper/b125_untried.json',result)
    lines=['# B125 previously untried causal model and loss comparisons','',result['model_scope'],'',result['scope'],'',
        'Negative relative MSE change means lower error. No TEST evaluation.','',
        '| Model | Equal unit rule VAL MSE | RMSE eV | Change vs direct % | Change vs fair GP fast % | All fits converged |','|---|---:|---:|---:|---:|---|']
    for k,v in aggregate.items():lines.append(f"| {k} | {v['mean_unit_rule_VAL_MSE_eV2']:.6g} | {v['RMSE_from_mean_MSE_eV']:.6g} | {v['MSE_change_percent_vs_direct']:+.3f} | {v['MSE_change_percent_vs_TRAIN_only_GP_fast']:+.3f} | {v['all_fits_converged']} |")
    lines+=['','## Within design paired contrasts','', '| Design | Contrast | MSE change % | Conditional 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for unit,u in reports.items():
        for contrast,v in u['contrasts'].items():lines.append(f"| {unit} | {contrast} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
        for k,v in u['models'].items():
            a=v['versus_TRAIN_only_GP_fast'];lines.append(f"| {unit} | {k} vs fair GP fast | {a['MSE_change_percent']:+.3f} | [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}] | {a['excludes_zero']} |")
            a=v['versus_TRAIN_only_GP_mixture'];lines.append(f"| {unit} | {k} vs shared GP fast | {a['MSE_change_percent']:+.3f} | [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}] | {a['excludes_zero']} |")
    lines+=['',*result['limits']]
    (C.ROOT/'docs/paper/b125_untried.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('B125 independent full VAL NumPy/filter/statistical audit passed')

if __name__=='__main__':main()
