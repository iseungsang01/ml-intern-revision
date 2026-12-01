"""Independent frozen equations plus learned checkpoint/source/support/bootstrap audit."""
import common134 as C
import train134 as T
import data133 as D
import audit133 as A
import report134 as RPT
from run134 import new_models
import numpy as np,torch,inspect
from audit131 import tree_prediction

def main():
    C.env();done=C.load(C.OUT/'complete.json');assert done['all_pass'] and done['sources']==C.sources()
    for rel,h in done['inputs'].items():assert C.sha(C.ROOT/rel)==h
    # Change only the independently coded blend's fixed coefficient; keep original auditor immutable.
    source=inspect.getsource(A.verify_file);old="w=.5 if family=='blend_half' else";assert source.count(old)==1
    code=source.replace(old,"w=ctx.hybrid_alpha if family=='blend_half' else")
    namespace=dict(vars(A));exec(compile(code,'<B134 independent locked blend audit>','exec'),namespace);verify=namespace['verify_file']
    ctx=D.Context();checks={};training_checks={}
    for unit in C.UNITS:
        segments=ctx.unit(unit);original=ctx.models(unit);folder=C.OUT/'fits'/unit;part=C.load(folder/'partition.json')
        assert not set(part['fit_files'])&set(part['calibration_files']) and set(part['fit_files'])|set(part['calibration_files'])==set(ctx.manifest['train'])
        assert not set(part['original_TRAIN'])&set(part['outer_VAL'])
        for family in ('LSTM','TCN'):
            info=C.load(folder/family/'complete.json');history=C.load(folder/family/'history.json')
            assert len(history)==info['epochs'] and 1<=len(history)<=8
            for e in history:assert e['counts']['observed']==e['counts']['aware'] and e['updates']['observed']==e['updates']['aware']
            for p,h in info['files'].items():assert C.sha(folder/family/p)==h
        gp=C.load(folder/'GPfast/complete.json');data={}
        for policy in C.TRAIN_POLICIES:
            path=folder/'GPfast'/(policy+'_TRAIN.npz');assert C.sha(path)==gp[policy]['data_sha256'];z=dict(np.load(path));data[policy]=z
            assert np.isin(ctx.R['fidx'][z['row']],part['fit_files']).all() and np.isfinite(z['X']).all()
            assert np.allclose(z['y'],ctx.R['tg_F'][z['row']]-z['gp'],atol=1e-9)
            for rule in C.SCENARIOS:
                m=z['rule']==rule;assert m.any() and np.allclose(z['weight'][m],len(m)/(len(C.SCENARIOS)*m.sum()),atol=1e-12)
            import joblib
            modelpath=folder/'GPfast'/(policy+'.joblib');assert C.sha(modelpath)==gp[policy]['model_sha256'];model=joblib.load(modelpath)
            assert model.n_iter_==100 and np.allclose(model.predict(z['X'][:128]),tree_prediction(model,z['X'][:128]),atol=1e-8)
        assert np.array_equal(data['observed']['row'],data['aware']['row']) and np.array_equal(data['observed']['rule'],data['aware']['rule'])
        mix=C.load(folder/'mixture.json');assert mix['alpha_LSTM']==C.ALPHAS[int(np.argmin(mix['TRAIN_macro_MSE']))]
        assert set(mix['calibration_files'])<=set(part['calibration_files'])
        ctx.hybrid_alpha=mix['alpha_LSTM'];models={p:new_models(ctx,unit,original,p) for p in C.TRAIN_POLICIES}
        for rec in (v for v in done['files'] if v['unit']==unit):
            ss=C.trim(ctx,segments,rec['scenario']);key='|'.join(rec[k] for k in ('unit','scenario','policy','variant'))
            checks[key]=verify(ctx,ss,models[rec['train_policy']],rec);C.progress('independent_replay',unit=unit,scenario=rec['scenario'],variant=rec['variant'],policy=rec['policy'])
        training_checks[unit]={'paired_neural_counts_and_checkpoints':True,'GP_equal_rows_targets_and_trees':True,'TRAIN_selection_verified':True}
    report=C.load(C.OUT/'readout.json');base=C.load(C.B.OUT/'replay_complete.json');R=ctx.R;sets=ctx.ctx.S;intervals=0
    cache={}
    for key,r in report['results'].items():
        if r['status']!='EVALUATED':continue
        unit,scenario,target,scope=key.split('|')
        if (unit,scenario) not in cache:cache={(unit,scenario):RPT.load_scope(unit,scenario,done,base)}
        arrays,names,_=cache[(unit,scenario)];z=arrays[0];row=z['row'];safe=np.maximum(row,0)
        phase=z['phase'];mask={'all':phase>=0,'blackout':phase==1,'recovery':phase>=5,'return_first':phase==5,'return_later':phase>=6}.get(scope)
        if mask is None:mask=phase==next(k for k,v in C.B.PHASES.items() if v==scope)
        take=np.flatnonzero((row>=0)&sets['common_'+target][safe]&np.isfinite(R['tg_'+target][safe])&mask);rr=row[take]
        assert len(take)==r['rows'] and names==r['names'];groups,inv=np.unique(R['clus'][rr],return_inverse=True);n=len(groups)
        err=np.column_stack([(a['prediction'][take]-R['tg_'+target][rr])**2 for a in arrays]);ss=np.column_stack([np.bincount(inv,weights=err[:,j],minlength=n) for j in range(len(names))]);cnt=np.bincount(inv,minlength=n)
        point=ss.sum(0)/cnt.sum();rng=np.random.default_rng(r['seed']);draws=[]
        for _ in range(40):
            w=rng.multinomial(n,np.repeat(1/n,n),size=500);draws.append(np.einsum('bg,gm->bm',w,ss)/np.einsum('bg,g->b',w,cnt)[:,None])
        draws=np.concatenate(draws);ci=np.quantile(draws,[.025,.975],axis=0)
        for j,name in enumerate(names):
            assert np.isclose(point[j],r['metrics'][name]['MSE_eV2'],rtol=1e-10);assert np.allclose(ci[:,j],r['metrics'][name]['MSE_ci95'],rtol=1e-9,atol=1e-6)
        for pair,v in r['contrasts'].items():
            a,b=pair.split('_vs_');ia,ib=names.index(a),names.index(b);bounds=np.percentile(100*(draws[:,ia]/draws[:,ib]-1),[2.5,97.5])
            assert np.allclose(bounds,v['ci95'],atol=1e-8,rtol=1e-8) and np.isclose(100*(point[ia]/point[ib]-1),v['MSE_change_percent'],atol=1e-8)
            assert bool(bounds[0]>0 or bounds[1]<0)==v['excludes_zero'];intervals+=1
        for name,gate in r['hybrid_screen'].items():
            assert gate['exploratory_followup_support']==all(v['ci95'][1]<0 for pair,v in r['contrasts'].items() if pair.startswith(name+'_vs_'))
    audit={'all_pass':True,'sources':C.sources(),'report_sha256':C.sha(C.OUT/'readout.json'),'training_checks':training_checks,'replay_checks':checks,'independent_intervals':intervals,
        'scope':'Paired training budgets/data/checkpoints/selection receipts; every-grid policy reconstruction and first two length>=150 functional inference segments per replay; full independent support/point/interval audit. No optimizer trajectory reproduction or convergence guarantee. Original fast feature builder reused.'}
    C.save(C.OUT/'audit.json',audit);C.save(C.ROOT/'docs/paper/b134_overnight.json',report);C.save(C.ROOT/'docs/paper/b134_checks.json',audit)
    lines=['# B134 overnight matched exposure learning','',report['scope'],'','| Scope | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in report['results'].items():
        for pair,v in r.get('contrasts',{}).items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['',*report['limits']];(C.ROOT/'docs/paper/b134_overnight.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    C.progress('verified_complete',intervals=intervals)
if __name__=='__main__':main()
