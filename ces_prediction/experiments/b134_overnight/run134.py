"""Matched family adaptation, TRAIN-only closed-loop mixture selection, then full VAL replay."""
import common134 as C
import train134 as T
import data133 as D
import engine133 as E
from run133 import collect
import numpy as np,torch,joblib,inspect,gc,copy
from sklearn.ensemble import HistGradientBoostingRegressor
from audit131 import tree_prediction

def replay_function():
    # One prospectively registered substitution; no frozen file is modified.
    original=inspect.getsource(E.replay);old="if family=='blend_half':w=np.full(len(ids),.5)"
    assert original.count(old)==1
    derived=original.replace(old,"if family=='blend_half':w=np.full(len(ids),ctx.hybrid_alpha)")
    namespace=dict(vars(E));exec(compile(derived,'<B134 parameterized closed-loop blend>','exec'),namespace)
    return namespace['replay'],{'original_sha256':C.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':C.hashlib.sha256(derived.encode()).hexdigest(),'substitution':'fixed half weight -> TRAIN-locked ctx.hybrid_alpha'}

def gp_fit(ctx,unit,segments,models,replay):
    folder=C.OUT/'fits'/unit/'GPfast';folder.mkdir(parents=True)
    original=D.tree_row;records={p:[] for p in C.TRAIN_POLICIES}
    for policy in C.TRAIN_POLICIES:
        def capture(context,gi,history,real,rule,gp,times,j):
            x,age=original(context,gi,history,real,rule,gp,times,j);row=context.lookup[gi]
            if row>=0 and context.ctx.S['common_F'][row] and times[j]-times[0]>=1.-1e-8 and np.isfinite(x).all() and np.isfinite(context.R['tg_F'][row]):
                records[policy].append((int(row),x.copy(),float(gp),C.choose_current))
            return x,age
        D.tree_row=capture
        try:
            for scenario in C.SCENARIOS:
                C.choose_current=scenario;chosen=[s for s in segments if C.choose(s)==scenario]
                for start in range(0,len(chosen),32):
                    batch=C.trim(ctx,chosen[start:start+32])
                    replay(ctx,batch,models,'GPfast',scenario,policy)
                    C.progress('GP_TRAIN_trajectories',unit=unit,policy=policy,scenario=scenario,batch=start//32+1)
        finally:D.tree_row=original
    maps={p:{r[0]:r for r in records[p]} for p in records};common=np.intersect1d(sorted(maps['observed']),sorted(maps['aware']))
    assert len(common)>=100 and np.isin(ctx.R['fidx'][common],C.fit_files).all()
    training={};models_out={}
    for policy in C.TRAIN_POLICIES:
        selected=[maps[policy][int(i)] for i in common];x=np.array([r[1] for r in selected]);gp=np.array([r[2] for r in selected]);rule=np.array([r[3] for r in selected])
        weights=np.zeros(len(common))
        for name in C.SCENARIOS:
            m=rule==name;assert m.sum()>=10,'Insufficient fixed TRAIN scenario';weights[m]=len(common)/(len(C.SCENARIOS)*m.sum())
        y=ctx.R['tg_F'][common]-gp;assert np.isfinite(x).all() and np.isfinite(y).all()
        model=HistGradientBoostingRegressor(random_state=20261116,early_stopping=False,max_iter=100)
        started=C.time.time();model.fit(x,y,sample_weight=weights);assert model.n_iter_==100
        assert np.allclose(model.predict(x[:128]),tree_prediction(model,x[:128]),atol=1e-8,rtol=1e-10)
        path=folder/(policy+'.joblib');joblib.dump(model,path)
        data=folder/(policy+'_TRAIN.npz');np.savez_compressed(data,row=common,X=x,gp=gp,y=y,weight=weights,rule=rule)
        training[policy]={'rows':len(common),'trees':100,'seconds':C.time.time()-started,'model_sha256':C.sha(path),'data_sha256':C.sha(data)};models_out[policy]=model
    C.save(folder/'complete.json',training);return models_out

def new_models(ctx,unit,original,policy):
    models=dict(original)
    models['GPfast']=joblib.load(C.OUT/'fits'/unit/'GPfast'/(policy+'.joblib'))
    for family in ('LSTM','TCN'):
        model=copy.deepcopy(original[family]).cpu();model.load_state_dict(torch.load(C.OUT/'fits'/unit/family/(policy+'.pt'),map_location='cpu',weights_only=True));models[family]=model.eval()
    return models

def aligned_arrays(ctx,segments,pred,scenario):
    z=collect(ctx,segments,pred,[np.zeros(len(s['gi'])) for s in segments],[np.zeros(len(s['gi']),dtype=np.int8) for s in segments],scenario)
    rows=z['row'];safe=np.maximum(rows,0);mask=(rows>=0)&(z['phase']>=0)&ctx.ctx.S['common_F'][safe]&np.isfinite(ctx.R['tg_F'][safe])
    return z['gi'][mask],(z['prediction'][mask]-ctx.R['tg_F'][rows[mask]])**2

def select_alpha(ctx,unit,segments,models,replay):
    segments=C.trim(ctx,sorted([s for s in segments if len(s['gi'])>=150],key=lambda s:(int(s['fidx']),int(s['segment'])))[:16]);assert len(segments)>=2
    scores=[];identities={};counts={}
    for alpha in C.ALPHAS:
        ctx.hybrid_alpha=alpha;means=[]
        for scenario in C.SCENARIOS:
            p,_,_,_=replay(ctx,segments,models,'blend_half',scenario,'aware')
            gi,e=aligned_arrays(ctx,segments,p,scenario);assert len(e)>=10
            if scenario in identities:assert np.array_equal(gi,identities[scenario])
            identities[scenario]=gi;counts[scenario]=len(e);means.append(float(e.mean()))
        scores.append(float(np.mean(means)));C.progress('TRAIN_mixture_selection',unit=unit,alpha=alpha)
    best=int(np.argmin(scores));choice={'alpha_LSTM':C.ALPHAS[best],'grid':list(C.ALPHAS),'TRAIN_macro_MSE':scores,'rows':counts,
        'calibration_files':sorted(set(int(s['fidx']) for s in segments)),'selection':'TRAIN adaptation-holdout only; original frozen pretraining already used these TRAIN files; not full-pipeline OOF',
        'tie':'first minimum, smaller LSTM weight'}
    C.save(C.OUT/'fits'/unit/'mixture.json',choice);return choice

def main():
    C.env();assert not (C.OUT/'started.json').exists(),'No blind fit restart';sources=C.sources()
    C.save(C.OUT/'started.json',{'sources':sources,'started':C.time.time(),'env':C.PINS})
    # Redirect only this process's legacy progress callback; the B133 process/source remains untouched.
    C.B.progress=C.progress;ctx=D.Context();replay,derivation=replay_function();dev,device=T.device();files=[];fits={};choices={};qualification={}
    for unit in C.UNITS:
        val=ctx.unit(unit);original=ctx.models(unit);fit_files,cal_files=C.training_split(ctx);C.fit_files=fit_files
        train=C.trim(ctx,[s for s in ctx.prepared['train']['D10'] if int(s['fidx']) in fit_files])
        calibration=[s for s in ctx.prepared['train']['D10'] if int(s['fidx']) in cal_files]
        assert train and calibration and not set(fit_files)&set(cal_files)
        folder=C.OUT/'fits'/unit;folder.mkdir(parents=True)
        C.save(folder/'partition.json',{'fit_files':fit_files,'calibration_files':cal_files,'original_TRAIN':ctx.manifest['train'],'outer_VAL':ctx.manifest['val']})
        for family in ('LSTM','TCN'):
            qualification[unit+'|'+family]=T.qualify(ctx,original[family],train,dev)
            fits[unit+'|'+family]=T.pair(ctx,unit,family,original[family],train,dev)
        fits[unit+'|GPfast']=gp_fit(ctx,unit,train,original,replay)
        learned={p:new_models(ctx,unit,original,p) for p in C.TRAIN_POLICIES}
        choices[unit]=select_alpha(ctx,unit,calibration,learned['aware'],replay)
        ctx.hybrid_alpha=choices[unit]['alpha_LSTM']
        for scenario in C.SCENARIOS:
            segments=C.trim(ctx,val,scenario)
            for train_policy in C.TRAIN_POLICIES:
                for eval_policy in (('observed',) if scenario=='normal' else C.TRAIN_POLICIES):
                    for family in C.FAMILIES:
                        variant=family+'_trained_'+train_policy;chunks=[];traces=[]
                        for start in range(0,len(segments),32):
                            batch=segments[start:start+32];p,a,c,r=replay(ctx,batch,learned[train_policy],family,scenario,eval_policy,trace=start==0)
                            chunks.append(collect(ctx,batch,p,a,c,scenario));traces+=r['trace']
                        z={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]};assert np.isfinite(z['prediction']).all()
                        path=folder/f'VAL_{scenario}_{eval_policy}_{variant}.npz';np.savez_compressed(path,**z)
                        trace=path.with_suffix('.trace.json');C.save(trace,traces)
                        files.append({'unit':unit,'scenario':scenario,'policy':eval_policy,'family':family,'variant':variant,'train_policy':train_policy,
                            'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),'trace':trace.relative_to(C.ROOT).as_posix(),'trace_sha256':C.sha(trace)})
            policy='observed' if scenario=='normal' else 'aware';chunks=[];traces=[]
            for start in range(0,len(segments),32):
                batch=segments[start:start+32];p,a,c,r=replay(ctx,batch,learned['aware'],'blend_half',scenario,policy,trace=start==0)
                chunks.append(collect(ctx,batch,p,a,c,scenario));traces+=r['trace']
            z={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]};assert np.isfinite(z['prediction']).all()
            path=folder/f'VAL_{scenario}_{policy}_TRAIN_mixture.npz';np.savez_compressed(path,**z);trace=path.with_suffix('.trace.json');C.save(trace,traces)
            files.append({'unit':unit,'scenario':scenario,'policy':policy,'family':'blend_half','variant':'TRAIN_mixture','train_policy':'aware',
                'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),'trace':trace.relative_to(C.ROOT).as_posix(),'trace_sha256':C.sha(trace)})
            C.save(C.OUT/'files_partial.json',files);C.progress('VAL_replays',unit=unit,scenario=scenario,files=len(files))
        del learned,original;gc.collect()
    assert sources==C.sources()
    C.save(C.OUT/'complete.json',{'sources':sources,'inputs':ctx.receipts,'files':files,'fits':fits,'choices':choices,'device':device,'qualification':qualification,'derivation':derivation,'all_pass':True})
    C.progress('fits_and_replays_complete',files=len(files))
if __name__=='__main__':main()
