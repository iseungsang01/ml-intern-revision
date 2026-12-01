"""Retrain the residual model with age-risk weighting/normalization; preserve scoring."""
import gc
import common132 as C
import numpy as np,joblib
from sklearn.base import clone
from audit131 import tree_prediction
def main():
    env=C.env();sources=C.sources();C.OUT.mkdir(exist_ok=True)
    assert not (C.OUT/'started.json').exists(),'No blind retry'
    C.save(C.OUT/'started.json',{'started':C.time.time(),'sources':sources,'env':env})
    ctx=C.P.SF.Ctx();R=ctx.R;prov=C.load(C.ROOT/'data/.b105/provenance.json');inputs={}
    for path in [C.P.P.ROWS_NPZ,C.P.P.GRID_NPZ,C.ROOT/'data/.b75/sets.npz',C.ROOT/'data/.b78/sets.npz']:
        h=C.sha(path);key=path.relative_to(C.ROOT).as_posix()
        expected=prov['raw'].get(path.name) if path.name in ('rows.npz','grid.npz') else prov['inputs'][key]
        assert h==expected,'Data-treatment artifact drift';inputs[key]=h
    inputs['data/.b105/provenance.json']=C.sha(C.ROOT/'data/.b105/provenance.json')
    for rule in C.RULES:
        rel=f'data/.b78/inputs/{rule}.npz' if rule=='K10' else f'data/.b75/inputs/{rule}.npz'
        inputs[rel]=C.sha(C.ROOT/rel);assert inputs[rel]==prov['inputs'][rel]
    G=C.P.SF.K.grid_lean(('time','ti','seg','off','fidx','grow'))
    cells=[];profiles={};receipts={};fit_count=0;training=[];k10_qualification={}
    for unit in C.UNITS:
        m=C.P.manifest(unit);train=np.isin(R['fidx'],m['train']);val=np.isin(R['fidx'],m['val'])
        folder=C.OUT/unit;folder.mkdir();original=C.ROOT/'data/.b105/trees'/unit;done=C.load(original/'complete.json')
        manifest=C.ROOT/'data/.b94/confirm'/f'{unit}__1701__TX/manifest.json';inputs[manifest.relative_to(C.ROOT).as_posix()]=C.sha(manifest)
        originals={}
        for rule in (*C.TRAIN_RULES,'mixture'):
            path=original/f'{rule}__F.joblib';assert C.sha(path)==done['files'][path.name]
            originals[rule]=joblib.load(path);inputs[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
        f8,mb,me=ctx.unit_arrays({'fit':m['train']});parts=[];evaluation={};train_k10=None
        for rule in C.RULES:
            xs,gp,mask,I=C.matrices(ctx,rule,f8,mb,me);tr=np.flatnonzero(train&mask);va=np.flatnonzero(val&mask)
            assert len(tr)>=30 and len(va)>=30 and len(np.unique(R['clus'][va]))>=2
            x=xs['TX'][tr];y=R['tg_F'][tr]-gp[tr];xv=xs['TX'][va]
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(xv).all()
            evaluation[rule]={'idx':va,'X':xv,'gp':gp[va],'truth':R['tg_F'][va],'age':I['age'][va],'cluster':R['clus'][va]}
            part={'idx':tr,'X':x,'y':y,'age':I['age'][tr],'rule':rule}
            if rule=='K10':
                train_k10=part;k10_qualification[unit]=C.qualify_k10(R,G,I,tr)
            else:parts.append(part)
        assert tuple(p['rule'] for p in parts)==C.TRAIN_RULES
        p=C.profile(parts);profiles[unit]=p;C.save(folder/'profile.json',p)
        audit_parts={}
        for i,part in enumerate(parts):
            audit_parts[f'idx_{i}']=part['idx'];audit_parts[f'age_{i}']=part['age'];audit_parts[f'y_{i}']=part['y']
        np.savez_compressed(folder/'TRAIN_profile.npz',**audit_parts)
        x=np.concatenate([p0['X'] for p0 in parts]);y=np.concatenate([p0['y'] for p0 in parts]);ages=np.concatenate([p0['age'] for p0 in parts])
        weight=np.concatenate([np.full(len(t['y']),len(y)/(7*len(t['y']))) for t in parts]);factor=C.scales(p,ages)
        assert (factor>0).all() and np.isclose(weight.sum(),len(y))
        models={}
        jobs=[('mixture100',100,'raw'),('specializedK10',100,'K10'),('mixture700',700,'raw'),
              ('weighted100',100,'weighted'),('normalized100',100,'normalized'),('weighted700',700,'weighted'),('normalized700',700,'normalized')]
        for name,budget,kind in jobs:
            base=originals['D10'] if kind=='K10' else originals['mixture'];model=clone(base).set_params(max_iter=budget,early_stopping=False)
            xx=train_k10['X'] if kind=='K10' else x;yy=train_k10['y'] if kind=='K10' else y
            ww=None if kind=='K10' else weight
            if kind=='weighted':ww=weight/factor**2;ww=ww*(len(yy)/ww.sum())
            if kind=='normalized':yy=y/factor
            start=C.time.time();model.fit(xx,yy,sample_weight=ww);assert model.n_iter_==budget
            joblib.dump(model,folder/(name+'.joblib'));models[name]=model;fit_count+=1
            training.append({'unit':unit,'model':name,'rows':len(yy),'trees':budget,'seconds':C.time.time()-start,'K10_training':kind=='K10'})
            real=evaluation['K10' if kind=='K10' else 'D10']['X'][:128]
            assert np.allclose(tree_prediction(model,real),model.predict(real),atol=1e-8,rtol=1e-10),'Independent tree qualification failed'
            if name=='mixture100':
                for rule in C.TRAIN_RULES:
                    path=original/f'{rule}__F__val__mixture.npz';assert C.sha(path)==done['files'][path.name]
                    inputs[path.relative_to(C.ROOT).as_posix()]=C.sha(path);z=np.load(path,allow_pickle=False);e=evaluation[rule]
                    assert np.array_equal(e['idx'],z['idx']) and np.allclose(e['gp']+model.predict(e['X']),z['est'],atol=1e-6,rtol=1e-10),'Raw pooled100 reproduction failed'
            C.progress('fit',unit=unit,model=name,completed_fits=fit_count,total_fits=28)
        common=evaluation[C.RULES[0]]['idx']
        for rule in C.RULES[1:]:common=np.intersect1d(common,evaluation[rule]['idx'])
        for rule,e in evaluation.items():
            idx=e['idx'];scale=C.scales(p,e['age']);pred=[]
            specialist=models['specializedK10'] if rule=='K10' else originals[rule]
            for name in C.ARMS:
                if name=='GP':pred.append(e['gp']);continue
                mod=specialist if name=='specialized100' else models[name];correction=mod.predict(e['X'])
                if name.startswith('normalized'):correction=scale*correction
                pred.append(e['gp']+correction)
            prediction=np.column_stack(pred)
            if rule!='K10':
                path=original/f'{rule}__F__val.npz';assert C.sha(path)==done['files'][path.name]
                inputs[path.relative_to(C.ROOT).as_posix()]=C.sha(path);z=np.load(path,allow_pickle=False)
                assert np.array_equal(idx,z['idx']) and np.allclose(prediction[:,0],z['est'],atol=1e-6,rtol=1e-10)
            path=folder/(rule+'_VAL.npz');matched=np.isin(idx,common)
            np.savez_compressed(path,idx=idx,truth=e['truth'],cluster=e['cluster'],prediction=prediction,age=e['age'],scale=scale,matched=matched)
            cells.append({'unit':unit,'rule':rule,'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),
                'rows':len(idx),'matched_rows':int(matched.sum()),'specialist_trained_on_this_rule':True,
                'shared_models_trained_on_K10':False,'MSE_eV2':dict(zip(C.ARMS,map(float,((prediction-e['truth'][:,None])**2).mean(0))))})
        receipts[unit]={p0.name:C.sha(p0) for p0 in folder.iterdir() if p0.is_file()}
        del x,y,parts,models,evaluation;gc.collect()
    contrasts={};scope_records={};definitions=C.scope_definitions(cells)
    for scope,(ids,matched) in definitions.items():
        data=[]
        for i in ids:
            z=dict(np.load(C.ROOT/cells[i]['path'],allow_pickle=False))
            if matched:z={k:v[z['matched']] for k,v in z.items()}
            data.append(z)
        scope_records[scope]={'cells':ids,'matched':matched,'rows':[len(d['idx']) for d in data]}
        if any(len(d['idx'])<30 or len(np.unique(d['cluster']))<2 for d in data):
            contrasts[scope]={'status':'NOT READ: insufficient common support'};continue
        cs={}
        for a,b in C.PAIRS:
            seed=[132,C.P.zlib.crc32((scope+'|'+a+'|'+b).encode())]
            cs[a+'_vs_'+b]=C.P.bootstrap(data,C.ARMS.index(a),C.ARMS.index(b),seed)
        contrasts[scope]=cs;C.progress('readout',scope=scope)
    decisions={}
    for budget in (100,700):
        name='normalized'+str(budget);base='mixture'+str(budget)
        d={'improves_same_budget_shared':contrasts['all7'][name+'_vs_'+base]['ci95'][1]<0,
           'improves_original_specialists':contrasts['all7'][name+'_vs_specialized100']['ci95'][1]<0,
           'D10_one_percent_noninferiority':contrasts['D10'][name+'_vs_specialized100']['ci95'][1]<=1,
           'K10_transfer_improvement':contrasts['K10'][name+'_vs_'+base]['ci95'][1]<0}
        d['continue_candidate']=all(d.values());decisions[name]=d
    assert C.sources()==sources
    result={'batch':'B132','scope':'Exploratory reused F VAL; original7 and addedK10 distinguished, all four designs equal; no TEST/L5. Shared candidates never train on K10; K10-specialist reference explicitly does.',
       'sources':sources,'inputs':inputs,'env':env,'profiles':profiles,'K10_qualification':k10_qualification,'training':training,'new_fits':fit_count,'fit_receipts':receipts,
       'arms':list(C.ARMS),'cells':cells,'scope_definitions':scope_records,'contrasts':contrasts,'decisions':decisions,
       'limits':['All7 preserves the earlier score definition; all8 changes condition set and is not directly an earlier-score improvement.',
         'Native K10 uses fixed B78 support; matched8 additionally controls scored-row differences. No scenario made easier.',
         '700shared trees match specialists total nominal tree count, not compute or identical function class.',
         'Conditional intervals omit refitting/selection/scale-profile uncertainty; no multiplicity adjustment or untouched confirmation.',
         'TRAIN risk scale is an empirical loss/output preconditioner, not physical noise or a transport law.']}
    C.save(C.ROOT/'docs/paper/b132_scenario_scale.json',result);C.progress('producer_complete',audit='pending')
if __name__=='__main__':main()
