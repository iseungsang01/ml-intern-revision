"""Registered real-data F-only no-CES learning and continuous operation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import sys,json,time,hashlib,subprocess,copy,zlib,traceback,ctypes
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_overnight'))
import common134 as C
import train134 as T,data133 as D,engine133 as E
import numpy as np,torch,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from audit131 import tree_prediction
OUT=ROOT/'data/.b135';WORK=OUT/'workflow';UNITS=C.UNITS
MODES=('ZERO','PRIOR_LOOP','ORACLE_SINGLE','ORACLE_PREFIX');POLICIES=('ZERO','PRIOR_LOOP')
PINS={**C.PINS,'CES_B135_SCOPE':'F_ONLY_ZERO_CES_FULL_SEGMENT'}
sha=C.sha

def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item()),encoding='utf8')
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)

def binary(p,value):
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));torch.save(value,tmp)
    for i in range(20):
        try:os.replace(tmp,p);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)

def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def progress(phase,**kw):
    z={'phase':phase,'updated':time.time(),'pid':os.getpid(),**kw};save(OUT/'progress.json',z)
    save(WORK/'heartbeat.json',z);print('B135 '+phase+' '+json.dumps(kw,sort_keys=True),flush=True)

def sources():
    paths=[Path(__file__),HERE.parent/'PREREGISTRATION_B135.md'];r=C.sources()
    prior=load(ROOT/'data/.b134/complete.json')
    for rel,h in prior['sources'].items():assert sha(ROOT/rel)==h;r[rel]=h
    for p in paths:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');r[rel]=sha(p)
    return r

def base_models(ctx,unit):
    models=ctx.models(unit);result={f+'_original':models[f] for f in ('LSTM','TCN')}
    done=load(ROOT/'data/.b134/complete.json')
    for f in ('LSTM','TCN'):
        info=done['fits'][unit+'|'+f];p=ROOT/'data/.b134/fits'/unit/f/'aware.pt';assert sha(p)==info['files']['aware.pt']
        m=copy.deepcopy(models[f]);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));result[f+'_B134']=m.eval()
    result['shared_GP']=models['shared'];return result

def labels(ctx,s):
    gi=s['gi'];row=ctx.lookup[gi];y=ctx.G['ti'][gi].astype('float64')
    valid=(row>=0)&np.isfinite(y)&np.isfinite(ctx.f8[gi]).all(1)&np.isfinite(s['x'][:,:13]).all(1)
    return y,valid

def allowed(ctx,s,mode):
    tm=ctx.G['time'][s['gi']];finite=np.isfinite(ctx.G['ti'][s['gi']]);keep=np.zeros(len(tm),bool)
    if mode=='ORACLE_SINGLE' and finite.any():keep[np.flatnonzero(finite)[0]]=True
    if mode=='ORACLE_PREFIX':keep=finite&(tm-tm[0]<1.-1e-8)
    return keep

def inputs(base,j,tm,ti,keep,last,previous,mode,stats):
    x=base[j].copy();x[13:15]=0;x[16:]=0
    if j and keep[j-1]:last=j-1
    if mode=='ZERO':return x,last
    if mode=='PRIOR_LOOP' or last<0:
        x[16]=(previous-stats['ti_mu'])/stats['ti_sd'];x[17]=np.log1p(max(0.,tm[j]-tm[0]));return x,last
    value=ti[last] if last==j-1 else previous
    x[16]=(value-stats['ti_mu'])/stats['ti_sd'];x[17]=np.log1p(max(0.,tm[j]-tm[last]));x[18]=1.;x[22:]=base[last,:13]
    return x,last

def independent_input(base,j,tm,ti,keep,previous,mode,stats):
    # Reconstruct from permitted prefix, independent of the incremental last-source state.
    x=np.zeros(35,np.float32);x[:13]=base[j,:13];x[15]=base[j,15]
    seen=np.flatnonzero(keep[:j]);a=int(seen[-1]) if len(seen) else -1
    if mode!='ZERO':
        value=ti[a] if a==j-1 and a>=0 else previous;x[16]=(value-stats['ti_mu'])/stats['ti_sd']
        x[17]=np.log1p(tm[j]-tm[a if a>=0 else 0])
        if a>=0:x[18]=1.;x[22:]=base[a,:13]
    return x

def replay_nn(ctx,segments,model,mode,independent=False):
    n=len(segments);lengths=[len(s['gi']) for s in segments];state=None;prev=np.full(n,ctx.stats['ti_mu'])
    last=np.full(n,-1);pred=[np.empty(k) for k in lengths]
    times=[ctx.G['time'][s['gi']] for s in segments];values=[ctx.G['ti'][s['gi']] for s in segments];keeps=[allowed(ctx,s,mode) for s in segments]
    model=model.cpu().eval()
    with torch.inference_mode():
        for j in range(max(lengths)):
            xx=np.zeros((n,35),np.float32)
            for i,s in enumerate(segments):
                if j>=lengths[i]:continue
                if independent:xx[i]=independent_input(s['x'],j,times[i],values[i],keeps[i],prev[i],mode,ctx.stats)
                else:xx[i],last[i]=inputs(s['x'],j,times[i],values[i],keeps[i],last[i],prev[i],mode,ctx.stats)
            out,state=model.forward_step(torch.from_numpy(xx),state);out=out.numpy()
            if out.ndim==2:out=out[:,0]
            prev=out.astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu'];assert np.isfinite(prev).all()
            for i in range(n):
                if j<lengths[i]:pred[i][j]=prev[i]
    return pred

def replay_gp(ctx,segments,model,mode,feedback):
    assert mode.startswith('ORACLE');n=len(segments);lengths=[len(s['gi']) for s in segments]
    times=[ctx.G['time'][s['gi']] for s in segments];values=[ctx.G['ti'][s['gi']] for s in segments];keeps=[allowed(ctx,s,mode) for s in segments]
    hs=[[] for _ in segments];reals=[[] for _ in segments];prev=np.full(n,np.nan);result=[np.full(k,np.nan) for k in lengths]
    for j in range(max(lengths)):
        alive=[i for i in range(n) if j<lengths[i]]
        for i in alive:
            s=segments[i]
            if j and keeps[i][j-1]:
                item=(j-1,float(values[i][j-1]),s['x'][j-1,:13].copy(),int(s['gi'][j-1]),False);hs[i].append(item);reals[i].append(item)
            elif j and feedback and reals[i] and np.isfinite(prev[i]):hs[i].append((j-1,float(prev[i]),s['x'][j-1,:13].copy(),int(s['gi'][j-1]),True))
            hs[i]=hs[i][-16:];reals[i]=reals[i][-16:]
        ids=[i for i in alive if hs[i]]
        if not ids:continue
        gp=E.gp_batch([hs[i] for i in ids],np.array([times[i][j] for i in ids]),[times[i] for i in ids])
        xs=np.array([D.tree_row(ctx,int(segments[i]['gi'][j]),hs[i],reals[i],'aware',gp[p],times[i],j)[0] for p,i in enumerate(ids)])
        prediction=gp+model.predict(xs);assert np.isfinite(prediction).all()
        for p,i in enumerate(ids):prev[i]=prediction[p];result[i][j]=prev[i]
    return result

def qualification(ctx,models):
    ss=[{**s,'gi':s['gi'][:170],'x':s['x'][:170]} for s in ctx.prepared['train']['D10'] if len(s['gi'])>=170][:2];assert len(ss)==2
    checks=0
    for mode in MODES:
        for family in ('LSTM_original','TCN_original','shared_GP'):
            if family=='shared_GP' and not mode.startswith('ORACLE'):continue
            fun=(lambda:replay_gp(ctx,ss,models[family],mode,True)) if family=='shared_GP' else (lambda:replay_nn(ctx,ss,models[family],mode))
            first=fun();hidden=np.concatenate([s['gi'][~allowed(ctx,s,mode)] for s in ss]);old=ctx.G['ti'][hidden].copy();finite=np.flatnonzero(np.isfinite(old));changed=old.copy();changed[finite]=old[finite[::-1]]
            ctx.G['ti'][hidden]=changed
            try:second=fun()
            finally:ctx.G['ti'][hidden]=old
            assert all(np.array_equal(a,b,equal_nan=True) for a,b in zip(first,second)),'Hidden-label leakage'
            if family!='shared_GP':
                other=replay_nn(ctx,ss,models[family],mode,True);assert all(np.allclose(a,b,atol=1e-5,rtol=1e-8) for a,b in zip(first,other))
            checks+=1
    from gpw129 import causal_weights
    first=ss[0];gi=first['gi'];obs=np.flatnonzero(np.isfinite(ctx.G['ti'][gi]));assert len(obs)>=17
    subset=obs[:16];q=int(obs[16]);tm=ctx.G['time'][gi];v=ctx.G['ti'][gi[subset]]
    h=[(int(k),float(ctx.G['ti'][gi[k]]),None,int(gi[k]),False) for k in subset]
    scalar=causal_weights(tm[subset],v,tm[q])['pred'];batch=E.gp_batch([h],np.array([tm[q]]),[tm])[0];assert np.isclose(scalar,batch,atol=1e-6,rtol=1e-10)
    assert E.gp_batch([[h[0]]],np.array([tm[q]]),[tm])[0]==h[0][1]
    save(OUT/'qualification.json',{'all_pass':True,'real_TRAIN_cases':checks,'hidden_F_permutation_invariance':True,'independent_input_slots':True,'scalar_and_single_anchor_GP':True,'no_optimizer_steps':True})

def train_fast(ctx,unit):
    folder=OUT/'fits'/unit;folder.mkdir(parents=True,exist_ok=True);xx=[];yy=[];gg=[]
    for s in ctx.prepared['train']['D10']:
        y,m=labels(ctx,s);xx.append(ctx.f8[s['gi'][m]]);yy.append(y[m]);gg.append(s['gi'][m])
    x=np.concatenate(xx);y=np.concatenate(yy);gi=np.concatenate(gg);assert len(y)>=100
    m=HistGradientBoostingRegressor(max_iter=100,early_stopping=False,random_state=135).fit(x,y)
    assert m.n_iter_==100 and np.allclose(m.predict(x[:128]),tree_prediction(m,x[:128]),atol=1e-8)
    joblib.dump(m,folder/'fast.joblib');np.savez_compressed(folder/'fast_TRAIN.npz',gi=gi,X=x,y=y)
    save(folder/'fast_complete.json',{'rows':len(y),'model_sha256':sha(folder/'fast.joblib'),'data_sha256':sha(folder/'fast_TRAIN.npz'),'input':'eight causal fast features only; absolute F'})
    return m

def native(ctx,unit,family,initial,dev):
    folder=OUT/'fits'/unit/family;folder.mkdir(parents=True);models={p:copy.deepcopy(initial).to(dev).train() for p in POLICIES}
    opts={p:torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4) for p,m in models.items()};ss=ctx.prepared['train']['D10'];history=[];updates={p:0 for p in POLICIES};started=time.monotonic();source_receipt=load(OUT/'started.json')['sources']
    save(folder/'device_qualification.json',T.qualify(ctx,initial,ss,dev))
    for epoch in range(8):
        order=np.random.default_rng([135,UNITS.index(unit),epoch]).permutation(len(ss));counts={p:0 for p in POLICIES};losses={p:0. for p in POLICIES}
        for start in range(0,len(order),16):
            batch=[ss[i] for i in order[start:start+16]];lengths=[len(s['gi']) for s in batch];ys=[];masks=[]
            for s in batch:
                y,m=labels(ctx,s);ys.append(y);masks.append(m)
            for policy,model in models.items():
                seed=135+epoch*100000+start+UNITS.index(unit)*1000+(family=='TCN')*100
                torch.manual_seed(seed)
                if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
                state=None;previous=np.full(len(batch),ctx.stats['ti_mu']);total=None;number=0;opts[policy].zero_grad(set_to_none=True)
                for j in range(max(lengths)):
                    x=np.zeros((len(batch),35),np.float32);y=np.zeros(len(batch),np.float32);use=np.zeros(len(batch),bool)
                    for i,s in enumerate(batch):
                        if j>=lengths[i]:continue
                        tm=ctx.G['time'][s['gi']];row=s['x'][j].copy();row[13:15]=0;row[16:]=0
                        if policy=='PRIOR_LOOP':row[16]=(previous[i]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];row[17]=np.log1p(tm[j]-tm[0])
                        x[i]=row;use[i]=masks[i][j]
                        if use[i]:y[i]=(ys[i][j]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']
                    out,state=model.forward_step(torch.from_numpy(x).to(dev),state)
                    if out.ndim==2:out=out[:,0]
                    previous=out.detach().cpu().numpy().astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu'];assert np.isfinite(previous).all()
                    if use.any():
                        valid=torch.from_numpy(use).to(dev);target=torch.from_numpy(y).to(dev);loss=(out[valid]-target[valid]).square().sum();total=loss if total is None else total+loss;number+=int(use.sum())
                    if (j+1)%32==0 or j+1==max(lengths):
                        if number:
                            v=total/number;assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opts[policy].step();updates[policy]+=1;counts[policy]+=number;losses[policy]+=float(total.detach().cpu())
                            assert all(torch.isfinite(p).all() for p in model.parameters())
                        opts[policy].zero_grad(set_to_none=True);state=T.detached(state);total=None;number=0
            assert counts['ZERO']==counts['PRIOR_LOOP'] and updates['ZERO']==updates['PRIOR_LOOP']
            snapshot={'sources':source_receipt,'signature':{'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'device':str(dev)},'epoch':epoch,'next_start':start+len(batch),'models':{p:{k:v.detach().cpu() for k,v in m.state_dict().items()} for p,m in models.items()},'optimizers':{p:o.state_dict() for p,o in opts.items()},'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else None,'history':history,'counts':counts.copy(),'losses':losses.copy(),'updates':updates.copy(),'active_seconds':time.monotonic()-started}
            binary(folder/'batch_resume.pt',snapshot);progress('native_pair',unit=unit,family=family,epoch=epoch+1,batch=start//16+1,batches=int(np.ceil(len(ss)/16)),updates=updates)
        history.append({'epoch':epoch+1,'counts':counts,'updates':updates.copy(),'normalized_sse':losses,'seconds':time.monotonic()-started});save(folder/'history.json',history)
    for p,m in models.items():binary(folder/(p+'.pt'),{k:v.detach().cpu() for k,v in m.state_dict().items()})
    save(folder/'complete.json',{'epochs':8,'device':str(dev),'seconds':time.monotonic()-started,'history':history,'files':{p+'.pt':sha(folder/(p+'.pt')) for p in POLICIES}})
    return {p:m.cpu().eval() for p,m in models.items()}

def store_prediction(ctx,unit,segments,pred,name,mode,records):
    pieces=[]
    for s,p in zip(segments,pred):
        y,valid=labels(ctx,s);gi=s['gi'];tm=ctx.G['time'][gi];keep=allowed(ctx,s,mode);consumed=np.r_[0,np.cumsum(keep[:-1])];h=tm-tm[0]
        if mode=='ORACLE_SINGLE':
            if keep.any():h=tm-tm[np.flatnonzero(keep)[0]];valid&=consumed>0
            else:valid[:]=False
        if mode=='ORACLE_PREFIX':h=h-1.;valid&=(h>=-1e-8)&(consumed>0)
        assert np.isfinite(p[valid]).all(),'Nonfinite eligible prediction'
        if mode in POLICIES:assert not consumed.any()
        pieces.append({'gi':gi,'prediction':p,'eligible':valid,'horizon':h,'real_consumed':consumed})
    arrays={k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]};folder=OUT/'predictions'/unit;folder.mkdir(parents=True,exist_ok=True);path=folder/(mode+'__'+name+'.npz');np.savez_compressed(path,**arrays)
    records.append({'unit':unit,'mode':mode,'model':name,'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'rows':int(arrays['eligible'].sum())});save(OUT/'files_partial.json',records)

def evaluate(ctx,unit,models,fast,records,native_models=None):
    ss=ctx.prepared['val']['D10'];jobs=[]
    if native_models is None:
        for name,m in models.items():
            if name!='shared_GP':jobs.extend((name,mode,m) for mode in MODES)
        for mode in MODES:
            store_prediction(ctx,unit,ss,[fast.predict(ctx.f8[s['gi']]) for s in ss],'fast_HGB',mode,records)
            store_prediction(ctx,unit,ss,[np.full(len(s['gi']),ctx.stats['ti_mu']) for s in ss],'TRAIN_mean',mode,records)
        for mode in MODES[2:]:
            for feedback in (False,True):
                pred=[]
                for start in range(0,len(ss),16):
                    pred+=replay_gp(ctx,ss[start:start+16],models['shared_GP'],mode,feedback);progress('GP_oracle_control',unit=unit,mode=mode,feedback=feedback,batch=start//16+1)
                store_prediction(ctx,unit,ss,pred,'shared_GP_loop' if feedback else 'shared_GP_direct',mode,records)
    else:
        for family,arms in native_models.items():
            jobs.append((family+'_zero_trained','ZERO',arms['ZERO']))
            jobs.extend((family+'_loop_trained',mode,arms['PRIOR_LOOP']) for mode in MODES[1:])
    for name,mode,m in jobs:
        pred=[]
        for start in range(0,len(ss),32):
            pred+=replay_nn(ctx,ss[start:start+32],m,mode);progress('VAL_replay',unit=unit,model=name,mode=mode,batch=start//32+1)
        store_prediction(ctx,unit,ss,pred,name,mode,records)

def readout_and_audit():
    done=load(OUT/'complete.json');assert done['sources']==sources();ctx=D.Context();results={};audits=[];intervals=0
    bins={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}
    for unit in UNITS:
        ctx.unit(unit);models=base_models(ctx,unit);folder=OUT/'fits'/unit
        z=dict(np.load(folder/'fast_TRAIN.npz'));info=load(folder/'fast_complete.json');assert sha(folder/'fast_TRAIN.npz')==info['data_sha256'];assert sha(folder/'fast.joblib')==info['model_sha256']
        assert np.isin(ctx.G['fidx'][z['gi']],ctx.manifest['train']).all() and np.array_equal(z['y'],ctx.G['ti'][z['gi']])
        fast=joblib.load(folder/'fast.joblib');assert np.allclose(fast.predict(z['X'][:128]),tree_prediction(fast,z['X'][:128]),atol=1e-8)
        for family in ('LSTM','TCN'):
            inf=load(folder/family/'complete.json');assert inf['epochs']==8
            for h in inf['history']:assert h['counts']['ZERO']==h['counts']['PRIOR_LOOP'] and h['updates']['ZERO']==h['updates']['PRIOR_LOOP']
            for rel,h in inf['files'].items():assert sha(folder/family/rel)==h
        for mode in MODES:
            items=[v for v in done['files'] if v['unit']==unit and v['mode']==mode];arrays=[]
            if mode=='PRIOR_LOOP':items+= [{**v,'model':v['model']+'_ZERO_reference'} for v in done['files'] if v['unit']==unit and v['mode']=='ZERO' and (v['model'].endswith('_original') or v['model'].endswith('_B134'))]
            for item in items:
                assert sha(ROOT/item['path'])==item['sha256'];a=dict(np.load(ROOT/item['path']))
                if arrays:assert all(np.array_equal(a[k],arrays[0][k]) for k in ('gi','eligible','horizon','real_consumed'))
                if mode in POLICIES:assert not a['real_consumed'].any()
                arrays.append(a)
            names=[v['model'] for v in items];a=arrays[0];gi=a['gi'];row=ctx.lookup[gi];safe=np.maximum(row,0);yy=ctx.G['ti'][gi];pred=np.column_stack([v['prediction'] for v in arrays])
            expected=[]
            for segment in ctx.prepared['val']['D10']:
                g=segment['gi'];tm=ctx.G['time'][g];truth=ctx.G['ti'][g];valid=(ctx.lookup[g]>=0)&np.isfinite(truth)&np.isfinite(ctx.f8[g]).all(1)&np.isfinite(segment['x'][:,:13]).all(1)
                permitted=np.zeros(len(g),bool)
                if mode=='ORACLE_SINGLE' and np.isfinite(truth).any():permitted[np.flatnonzero(np.isfinite(truth))[0]]=True
                if mode=='ORACLE_PREFIX':permitted=np.isfinite(truth)&(tm<tm[0]+1.-1e-8)
                consumed=np.r_[0,np.cumsum(permitted[:-1])];h=tm-tm[0]
                if mode=='ORACLE_SINGLE':
                    if permitted.any():h=tm-tm[np.flatnonzero(permitted)[0]];valid&=consumed>0
                    else:valid[:]=False
                if mode=='ORACLE_PREFIX':h-=1.;valid&=(h>=-1e-8)&(consumed>0)
                expected.append({'gi':g,'eligible':valid,'horizon':h,'real_consumed':consumed})
            assert all(np.allclose(a[k],np.concatenate([v[k] for v in expected]),atol=1e-10,rtol=1e-10) for k in expected[0])
            for scope,(lo,hi) in bins.items():
                take=np.flatnonzero(a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi));key='|'.join((unit,mode,scope));groups,inv=np.unique(ctx.R['clus'][safe[take]],return_inverse=True);n=len(groups)
                if len(take)<30 or n<2:results[key]={'status':'NOT READ','rows':len(take),'clusters':n};continue
                err=pred[take]-yy[take,None];e=err**2;assert np.isfinite(e).all();count=np.bincount(inv,minlength=n);sums=np.column_stack([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]);other=np.zeros_like(sums);np.add.at(other,inv,e);assert np.allclose(sums,other,rtol=1e-12,atol=1e-5)
                point=e.mean(0);assert np.allclose(point,sums.sum(0)/len(take),rtol=1e-10);rng=np.random.default_rng([135,zlib.crc32(key.encode())]);draws=[];alt=[]
                for _ in range(40):
                    w=rng.multinomial(n,np.full(n,1/n),size=500);draws.append((w@sums)/(w@count)[:,None]);alt.append(np.einsum('bg,gm->bm',w,other)/np.einsum('bg,g->b',w,count)[:,None])
                draws=np.concatenate(draws);alt=np.concatenate(alt);bounds=np.quantile(draws,[.025,.975],axis=0);contrasts={}
                for j,name in enumerate(names):
                    for ref in ('fast_HGB','TRAIN_mean','shared_GP_direct',name+'_ZERO_reference'):
                        if ref not in names or name==ref:continue
                        k=names.index(ref);v=100*(draws[:,j]/draws[:,k]-1);ci=np.quantile(v,[.025,.975]);ci2=np.percentile(100*(alt[:,j]/alt[:,k]-1),[2.5,97.5]);assert np.allclose(ci,ci2,atol=1e-8,rtol=1e-8)
                        contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)};intervals+=1
                results[key]={'status':'EVALUATED','rows':len(take),'shots':int(len(np.unique(ctx.G['fidx'][gi[take]]))),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'RMSE_eV':float(np.sqrt(point[j])),'bias_eV':float(err[:,j].mean()),'MSE_ci95':bounds[:,j].tolist()} for j,name in enumerate(names)},'contrasts':contrasts}
        # Independent-slot prefix audit of final weights; full sequence state is always generated from its boundary.
        ss=[{**s,'gi':s['gi'][:170],'x':s['x'][:170]} for s in ctx.prepared['val']['D10'][:2]]
        for family in ('LSTM','TCN'):
            for policy in POLICIES:
                m=copy.deepcopy(models[family+'_B134']);m.load_state_dict(torch.load(folder/family/(policy+'.pt'),map_location='cpu',weights_only=True))
                for mode in ((policy,) if policy=='ZERO' else MODES[1:]):
                    p=replay_nn(ctx,ss,m,mode);q=replay_nn(ctx,ss,m,mode,True);assert all(np.allclose(x,y,atol=1e-5,rtol=1e-8) for x,y in zip(p,q))
        audits.append(unit);progress('audited',unit=unit,intervals=intervals)
    result={'batch':'B135','scope':'F-only reused internal VAL; zero actual current-segment CES, TRAIN-prior recursion and oracle initialization controls; full original continuous segments, not physical missing-label truth or whole-shot continuity.','sources':done['sources'],'results':results,'GP_ZERO':'NOT APPLICABLE: no actual-history conditional GP; TRAIN mean and absolute fast HGB are separate baselines.','L5':'NOT RUN by author direction','designs':list(UNITS),'device':done['device'],'limits':['Fixed8epoch single initialization pilot; not convergence or performance ceiling.','Oracle initial CES is unavailable live and never establishes zero-CES deployment.','Pointwise cluster intervals omit refit/selection/multiplicity uncertainty.','Longer horizons have fewer contributing real labeled rows; no exact safe-time threshold.','No single-query latency or causal physical drift mechanism established.']}
    save(ROOT/'docs/paper/b135_zero_ces.json',result);save(ROOT/'docs/paper/b135_checks.json',{'all_pass':True,'report_sha256':sha(ROOT/'docs/paper/b135_zero_ces.json'),'units':audits,'independent_intervals':intervals,'checks':['source/model/TRAIN-array hashes','TRAIN-only absolute fast tree and independent numeric tree','paired native counts/updates/history','ZERO and PRIOR_LOOP zero actual source counts','identical full common supports','independent final neural input-slot/prefix reproduction','independent all grouped points and bootstrap intervals'],'limits':['TRAIN optimization was not independently rerun.','Neural functional audit covers prefixes, not independent full-network equations.']})
    lines=['# B135 F-only zero-CES and initialization controls','',result['scope'],'','Negative MSE change means smaller error than the named same-condition reference. Oracle initialization is not live zero-CES evidence. L5 NOT RUN. Four stored internal VAL units, not full external folds.','', '| Scope | Candidate / reference | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in results.items():
        for pair,v in r.get('contrasts',{}).items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    (ROOT/'docs/paper/b135_zero_ces.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    assert not (OUT/'started.json').exists(),'Prior scientific attempt exists; inspect, never blind retry'
    OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True);s=sources();prior=load(ROOT/'data/.b134/audit.json');assert prior['all_pass'] and prior['report_sha256']==sha(ROOT/'data/.b134/readout.json')
    save(OUT/'started.json',{'sources':s,'started':time.time(),'env':PINS});save(WORK/'status.json',{'state':'running','pid':os.getpid()});torch.set_num_threads(2);dev,device=T.device();records=[];ctx=D.Context()
    for i,unit in enumerate(UNITS):
        progress('prepare',unit=unit,device=str(dev));ctx.unit(unit);models=base_models(ctx,unit)
        if i==0:qualification(ctx,models)
        fast=train_fast(ctx,unit);progress('fast_fit_complete',unit=unit)
        evaluate(ctx,unit,models,fast,records)
        learned={f:native(ctx,unit,f,models[f+'_B134'],dev) for f in ('LSTM','TCN')}
        evaluate(ctx,unit,models,fast,records,learned)
    assert s==sources();save(OUT/'complete.json',{'sources':s,'files':records,'device':device,'all_pass':True,'completed_fits':20})
    readout_and_audit()
    paths=['docs/paper/b135_zero_ces.json','docs/paper/b135_zero_ces.md','docs/paper/b135_checks.json']
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run(['py','ces_prediction/check_records.py'],cwd=ROOT,check=True);subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Publish independently checked F-only zero-CES experiments'],cwd=ROOT,check=True);subprocess.run(['git','push','origin','HEAD'],cwd=ROOT,check=True)
    save(OUT/'publication.json',{'complete':True,'published':time.time()});save(WORK/'status.json',{'state':'verified_complete','ended':time.time()})

if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(PINS);awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:save(WORK/'status.json',{'state':'failed','error':str(e),'traceback':traceback.format_exc(),'updated':time.time()});raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
