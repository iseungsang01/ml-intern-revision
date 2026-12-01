"""Cluster-OOF residual gates on frozen specialized and mixture TX, F VAL only."""
import gc,json,time
import common131 as C
import gp131 as GP
import numpy as np,joblib
from sklearn.base import clone
def main():
    env=C.env();sources=C.sources();C.OUT.mkdir(exist_ok=True)
    assert not (C.OUT/'started.json').exists(),'No blind scientific rerun'
    C.save(C.OUT/'started.json',{'started':time.time(),'sources':sources,'env':env,'author_GPU_authorized':True})
    ctx=C.SF.Ctx();R=ctx.R;G=C.SF.K.grid_lean(('time','ti','seg','off','fidx'))
    manifests={u:C.manifest(u) for u in C.UNITS};inputs={}
    prov=C.load(C.ROOT/'data/.b105/provenance.json')
    for label,path in [('rows.npz',C.P.ROWS_NPZ),('grid.npz',C.P.GRID_NPZ)]:
        assert C.sha(path)==prov['raw'][label];inputs[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
    inputs['data/.b105/provenance.json']=C.sha(C.ROOT/'data/.b105/provenance.json')
    # The child exits and releases its CUDA context before any CPU OOF fit begins.
    with (C.OUT/'GP.stdout.log').open('xb') as out,(C.OUT/'GP.stderr.log').open('xb') as err:
        child=C.subprocess.Popen([C.sys.executable,'-u',str(C.HERE/'variance131.py')],cwd=C.ROOT,stdout=out,stderr=err)
        C.progress('GP_child_started',child_pid=child.pid)
        assert child.wait()==0,'GP qualification/replay stage failed; stop'
    vr=C.load(C.OUT/'variance_complete.json');assert vr['sources']==sources
    variances=vr['variances'];qual=vr['qualification'];inputs.update(vr['inputs'])
    gc.collect()
    def variance_for(rule,idx):
        with np.load(C.ROOT/variances[rule]['path'],allow_pickle=False) as z:
            p=np.searchsorted(z['U'],idx);assert np.array_equal(z['U'][p],idx)
            return z['variance'][p],z['age'][p],z['dispersion'][p]
    cells=[];receipts={};gates={};fit_count=0
    for unit in C.UNITS:
        m=manifests[unit];train=np.isin(R['fidx'],m['train']);val=np.isin(R['fidx'],m['val'])
        folder=C.OUT/unit;folder.mkdir()
        original=C.ROOT/'data/.b105/trees'/unit;complete=C.load(original/'complete.json')
        assert complete['manifest_hash']==C.digest(m)
        manifest_path=C.ROOT/'data/.b94/confirm'/f'{unit}__1701__TX/manifest.json'
        inputs[manifest_path.relative_to(C.ROOT).as_posix()]=C.sha(manifest_path)
        originals={}
        for r in (*C.RULES,'mixture'):
            p=original/f'{r}__F.joblib';assert C.sha(p)==complete['files'][p.name]
            originals[r]=joblib.load(p);inputs[p.relative_to(C.ROOT).as_posix()]=C.sha(p)
            assert originals[r].max_iter==100 and not originals[r].early_stopping
        fold_parts=[];fold_receipts=[]
        for fold,(fit_files,held_files) in enumerate(C.folded_files(R,m['train'],unit)):
            assert not set(fit_files)&set(held_files)
            assert not (set(R['clus'][np.isin(R['fidx'],fit_files)])&set(R['clus'][np.isin(R['fidx'],held_files)]))
            f8,mb,me=ctx.unit_arrays({'fit':fit_files});pooled=[];parts=[]
            for ri,rule in enumerate(C.RULES):
                XS,gp=ctx.matrices(rule,f8,mb,me);mask=ctx.S['S_F' if rule=='S' else 'common_F']
                fit=np.flatnonzero(np.isin(R['fidx'],fit_files)&mask);held=np.flatnonzero(np.isin(R['fidx'],held_files)&mask)
                assert len(fit)>30 and len(held)>0
                x=XS['TX'][fit];xh=XS['TX'][held];y=R['tg_F'][fit]-gp[fit]
                assert np.isfinite(x).all() and np.isfinite(xh).all() and np.isfinite(y).all()
                model=clone(originals[rule]).fit(x,y);name=f'fold{fold}_{rule}.joblib';joblib.dump(model,folder/name)
                latent,age,dispersion=variance_for(rule,held)
                sample=np.linspace(0,len(held)-1,min(128,len(held)),dtype='int64')
                parts.append({'idx':held,'rule':np.full(len(held),ri),'fold':np.full(len(held),fold),
                    'gp':gp[held],'truth':R['tg_F'][held],'age':age,'variance':latent,'dispersion':dispersion,
                    'specialized':model.predict(xh),'sample':sample,'xh':xh,'name':name})
                np.savez_compressed(folder/f'fold{fold}_{rule}_audit.npz',X=xh[sample],residual=parts[-1]['specialized'][sample],idx=held[sample])
                if fold==0 and ri==0:
                    from audit131 import tree_prediction
                    assert np.allclose(tree_prediction(model,xh[sample]),parts[-1]['specialized'][sample],atol=1e-8,rtol=1e-10),'Independent tree qualifier failed'
                pooled.append((x,y,len(fit)));fit_count+=1
                C.progress('OOF_fit',unit=unit,fold=fold,kind=rule,completed_fits=fit_count,total_fits=96)
            xx=np.concatenate([p[0] for p in pooled]);yy=np.concatenate([p[1] for p in pooled])
            weights=np.concatenate([np.full(n,len(yy)/(7*n)) for _,_,n in pooled])
            pool=clone(originals['mixture']).fit(xx,yy,sample_weight=weights);name=f'fold{fold}_mixture.joblib';joblib.dump(pool,folder/name)
            for part in parts:
                part['mixture']=pool.predict(part.pop('xh'));sample=part.pop('sample');rn=C.RULES[int(part['rule'][0])]
                path=folder/f'fold{fold}_{rn}_audit.npz';old=dict(np.load(path,allow_pickle=False));old['mixture']=part['mixture'][sample]
                np.savez_compressed(path,**old);part.pop('name');fold_parts.append(part)
            fold_receipts.append({'fold':fold,'fit_files':fit_files.tolist(),'held_files':held_files.tolist()})
            fit_count+=1;C.progress('OOF_fit',unit=unit,fold=fold,kind='mixture',completed_fits=fit_count,total_fits=96)
            del pooled,xx,yy,parts,model,pool;gc.collect()
        oof={k:np.concatenate([p[k] for p in fold_parts]) for k in fold_parts[0]};del fold_parts
        order=np.lexsort((oof['idx'],oof['rule']));oof={k:v[order] for k,v in oof.items()}
        for ri,rule in enumerate(C.RULES):
            expected=np.flatnonzero(train&ctx.S['S_F' if rule=='S' else 'common_F'])
            assert np.array_equal(oof['idx'][oof['rule']==ri],expected),'OOF coverage mismatch'
        np.savez_compressed(folder/'OOF.npz',**oof);gates[unit]={}
        for regime in C.REGIMES:gates[unit][regime]=C.gate_fit(oof['age'],oof['variance'],oof['dispersion'],oof[regime],oof['truth']-oof['gp'],oof['rule'])
        C.save(folder/'gates.json',gates[unit]);C.save(folder/'folds.json',fold_receipts)
        f8,mb,me=ctx.unit_arrays({'fit':m['train']})
        for rule in C.RULES:
            XS,gp=ctx.matrices(rule,f8,mb,me);idx=np.flatnonzero(val&ctx.S['S_F' if rule=='S' else 'common_F'])
            xx=XS['TX'][idx];latent,age,dispersion=variance_for(rule,idx);truth=R['tg_F'][idx]
            for regime in C.REGIMES:
                mod=originals[rule if regime=='specialized' else 'mixture'];res=mod.predict(xx)
                reference=original/(f'{rule}__F__val.npz' if regime=='specialized' else f'{rule}__F__val__mixture.npz')
                assert C.sha(reference)==complete['files'][reference.name]
                inputs[reference.relative_to(C.ROOT).as_posix()]=C.sha(reference)
                z=np.load(reference,allow_pickle=False);assert np.array_equal(idx,z['idx'])
                assert np.allclose(gp[idx]+res,z['est'],atol=1e-6,rtol=1e-10),'Frozen TX replay mismatch'
                ws=C.gate_weights(gates[unit][regime],age,latent,dispersion)
                pred=np.column_stack((gp[idx,None]+ws*res[:,None],gp[idx]))
                path=folder/f'{rule}_{regime}_VAL.npz'
                np.savez_compressed(path,idx=idx,truth=truth,cluster=R['clus'][idx],prediction=pred,age=age,variance=latent,dispersion=dispersion,residual=res,weights=ws)
                cells.append({'unit':unit,'rule':rule,'regime':regime,'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),
                    'MSE_eV2':dict(zip(C.ARMS,map(float,((pred-truth[:,None])**2).mean(0))))})
        receipts[unit]={p.name:C.sha(p) for p in folder.iterdir() if p.is_file()}
        C.progress('unit_predictions_complete',unit=unit)
    contrasts={};decisions={}
    for regime in C.REGIMES:
        regimes=[r for r in cells if r['regime']==regime];scopes={'all':regimes,'all_D10':[r for r in regimes if r['rule']=='D10']}
        scopes.update({u:[r for r in regimes if r['unit']==u] for u in C.UNITS});contrasts[regime]={}
        scopes.update({u+'|'+r:[cell for cell in regimes if cell['unit']==u and cell['rule']==r] for u in C.UNITS for r in C.RULES})
        for scope,records in scopes.items():
            data=[dict(np.load(C.ROOT/r['path'],allow_pickle=False)) for r in records];contrasts[regime][scope]={}
            for a,b in C.PAIRS:
                seed=[C.SEED,C.zlib.crc32((regime+'|'+scope+'|'+a+'|'+b).encode())]
                contrasts[regime][scope][a+'_vs_'+b]=C.bootstrap(data,C.ARMS.index(a),C.ARMS.index(b),seed)
            C.progress('bootstrap',regime=regime,scope=scope)
        cs=contrasts[regime];decisions[regime]={
          'MSE_vs_raw':cs['all']['age_variance_vs_raw']['ci95'][1]<0,
          'variance_increment_over_age':cs['all']['age_variance_vs_age']['ci95'][1]<0,
          'variance_increment_over_dispersion':cs['all']['age_variance_vs_age_dispersion']['ci95'][1]<0,
          'D10_one_percent_noninferiority':cs['all_D10']['age_variance_vs_raw']['ci95'][1]<=1}
        decisions[regime]['continue_candidate']=all(decisions[regime].values())
    import sklearn
    result={'batch':'B131','scope':'Exploratory reused VAL; F only; four designs and seven rules equally weighted; no TEST/K10 scoring. Two frozen baseline regimes; TRAIN-only cluster-OOF gates. No Bayesian fusion or calibrated uncertainty claim.',
      'runtime':{'python':C.sys.version,'numpy':np.__version__,'sklearn':sklearn.__version__},
      'sources':sources,'inputs':inputs,'variance_caches':variances,'GPU_qualification':qual,'env':env,'gates':gates,
      'fit_receipts':receipts,'new_HGB_fits':fit_count,'cells':cells,'contrasts':contrasts,'decisions':decisions,
      'limits':['Three-fold models have fewer TRAIN files than full frozen TX; OOF/full-model residual distributions may differ.',
          'Gate fitting and baseline/model selection uncertainty are omitted by fixed-fit conditional intervals; reused VAL is exploratory.',
          'Raw plug-in GP latent variance is an input feature, not observation noise or calibrated physical-temperature uncertainty.',
          'No family/cell selected on VAL and no automatic follow-up; no multiplicity correction.']}
    assert C.sources()==sources;C.save(C.ROOT/'docs/paper/b131_residual_gate.json',result);C.progress('producer_complete',audit='pending')
if __name__=='__main__':main()
