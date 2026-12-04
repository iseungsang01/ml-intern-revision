"""Immutable F-only optimization and cross-fitted fast-residual workers."""
from pathlib import Path
import os,sys,inspect,math,subprocess,time,argparse,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_zero_ces'))
import run135 as O
np=O.np;torch=O.torch;save=O.save;load=O.load;sha=O.sha
OUT=None;BATCH=None;RECEIPT=None

def sources():
    prior=load(ROOT/'data/.b135/complete.json');r=dict(prior['sources'])
    for rel,h in r.items():assert sha(ROOT/rel)==h,'B135 dependency drift: '+rel
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B136.md',HERE.parent/'PREREGISTRATION_B137.md']:
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');r[rel]=sha(p)
    return r

def prerequisite(batch):
    parent=ROOT/'data'/('.b135' if batch=='B136' else '.b136')
    assert load(parent/'publication.json')['complete']
    audit=load(ROOT/('docs/paper/b135_checks.json' if batch=='B136' else 'docs/paper/b136_checks.json'))
    report=ROOT/('docs/paper/b135_zero_ces.json' if batch=='B136' else 'docs/paper/b136_enhance.json')
    assert audit['all_pass'] and audit['report_sha256']==sha(report)

def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def verify_fast(unit):
    folder=ROOT/'data/.b135/fits'/unit;info=load(folder/'fast_complete.json')
    assert sha(folder/'fast.joblib')==info['model_sha256'] and sha(folder/'fast_TRAIN.npz')==info['data_sha256']
    return O.joblib.load(folder/'fast.joblib'),dict(np.load(folder/'fast_TRAIN.npz'))

def oof(ctx,unit,data):
    folder=OUT/'fits'/unit;gi=data['gi'];row=ctx.lookup[gi];assert (row>=0).all() and len(np.unique(gi))==len(gi)
    assert np.isin(ctx.G['fidx'][gi],ctx.manifest['train']).all() and np.array_equal(data['y'],ctx.G['ti'][gi])
    expected=np.concatenate([s['gi'][O.labels(ctx,s)[1]] for s in ctx.prepared['train']['D10']]);assert np.array_equal(gi,expected) and np.array_equal(data['X'],ctx.f8[gi])
    groups=ctx.R['clus'][row];unique=np.unique(groups);assert len(unique)>=3
    order=np.random.default_rng([137,O.UNITS.index(unit)]).permutation(unique);fold_of={int(g):i for i,part in enumerate(np.array_split(order,3)) for g in part}
    fold=np.array([fold_of[int(g)] for g in groups]);prediction=np.full(len(gi),np.nan);receipts=[]
    for f in range(3):
        held=fold==f;fit=~held;assert fit.any() and held.any() and not set(groups[fit])&set(groups[held])
        m=O.HistGradientBoostingRegressor(max_iter=100,early_stopping=False,random_state=135).fit(data['X'][fit],data['y'][fit]);prediction[held]=m.predict(data['X'][held])
        assert np.allclose(m.predict(data['X'][held][:128]),O.tree_prediction(m,data['X'][held][:128]),atol=1e-8)
        p=folder/('oof'+str(f)+'.joblib');O.joblib.dump(m,p);receipts.append({'fold':f,'model_sha256':sha(p),'fit_clusters':unique[~np.isin(unique,groups[held])].tolist(),'held_clusters':np.unique(groups[held]).tolist(),'fit_rows':int(fit.sum()),'held_rows':int(held.sum())})
        O.progress('OOF_fast_fit',unit=unit,fold=f+1)
    assert np.isfinite(prediction).all();np.savez_compressed(folder/'oof.npz',gi=gi,fold=fold,cluster=groups,prediction=prediction)
    save(folder/'oof.json',{'models':receipts,'data_sha256':sha(folder/'oof.npz'),'normalization_pretraining':'Original full TRAIN reused; not whole-pipeline OOF'})
    table=np.full(len(ctx.G['ti']),np.nan);table[gi]=prediction;return table

def bridge(folder,ctx,unit,family,dev,models,opts):
    original=ROOT/'data/.b135/fits'/unit/family;info=load(original/'complete.json');assert info['epochs']==8
    old=torch.load(original/'batch_resume.pt',map_location='cpu',weights_only=False)
    assert old['epoch']==7 and old['next_start']==len(ctx.prepared['train']['D10'])
    assert old['signature']=={'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'device':str(dev)}
    for rel,h in old['sources'].items():assert RECEIPT.get(rel)==h
    for p in O.POLICIES:
        path=original/(p+'.pt');assert sha(path)==info['files'][p+'.pt'];final=torch.load(path,map_location='cpu',weights_only=True);assert equal(final,old['models'][p])
        models[p].load_state_dict(final);opts[p].load_state_dict(old['optimizers'][p])
        assert equal(models[p].state_dict(),final) and equal(opts[p].state_dict(),old['optimizers'][p])
    for h in info['history']:assert h['counts']['ZERO']==h['counts']['PRIOR_LOOP'] and h['updates']['ZERO']==h['updates']['PRIOR_LOOP']
    torch.set_rng_state(old['cpu_rng']);assert torch.equal(torch.get_rng_state(),old['cpu_rng'])
    if dev.type=='cuda':torch.cuda.set_rng_state_all(old['cuda_rng']);assert equal(torch.cuda.get_rng_state_all(),old['cuda_rng'])
    save(folder/'bridge.json',{'source_checkpoint_sha256':sha(original/'batch_resume.pt'),'source_complete_sha256':sha(original/'complete.json'),'exact_parameters_optimizer_rng':True,'first_additional_epoch':9,'saved_active_seconds':old['active_seconds']})
    return info['history'],old['updates'],old['active_seconds']

def trainer_source(batch):
    original=inspect.getsource(O.native);derived=original;replacements={"history.append({'epoch':epoch+1,":"history.append({'epoch':epoch+1,'learning_rate':lr,"}
    if batch=='B136':
        replacements["source_receipt=load(OUT/'started.json')['sources']"]="source_receipt=load(OUT/'started.json')['sources'];history,updates,prior_seconds=bridge(folder,ctx,unit,family,dev,models,opts)"
        replacements['for epoch in range(8):']='for epoch in range(8,24):\n        lr=1e-5+(1e-4-1e-5)*(1+math.cos(math.pi*(epoch-8)/15))/2\n        for opt in opts.values():\n            for group in opt.param_groups:group["lr"]=lr'
        replacements["'epochs':8"]="'epochs':24"
        derived_time=True
    else:
        replacements['for epoch in range(8):']='for epoch in range(16):\n        lr=1e-5+(1e-4-1e-5)*(1+math.cos(math.pi*epoch/15))/2\n        for opt in opts.values():\n            for group in opt.param_groups:group["lr"]=lr'
        replacements["if policy=='PRIOR_LOOP':row[16]=(previous[i]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];row[17]=np.log1p(tm[j]-tm[0])"]='assert policy in POLICIES # both arms have no CES or prediction feedback'
        replacements["(ys[i][j]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']"]="(ys[i][j]-(offset[s['gi'][j]] if policy=='PRIOR_LOOP' else ctx.stats['ti_mu']))/ctx.stats['ti_sd']"
        replacements["'epochs':8"]="'epochs':16";derived_time=False
    for a,b in replacements.items():assert derived.count(a)==1,(a,derived.count(a));derived=derived.replace(a,b)
    if derived_time:derived=derived.replace('time.monotonic()-started','prior_seconds+time.monotonic()-started')
    return original,derived,replacements,derived_time

def train(ctx,unit,family,template,dev,offset):
    original,derived,replacements,derived_time=trainer_source(BATCH)
    namespace=dict(vars(O));namespace.update(OUT=OUT,math=math,bridge=bridge,offset=offset)
    save(OUT/'fits'/unit/(family+'_derivation.json'),{'original_sha256':O.hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':O.hashlib.sha256(derived.encode()).hexdigest(),'replacements':replacements,'accumulated_time_bridge':derived_time})
    exec(compile(derived,'<registered '+BATCH+' native trainer>','exec'),namespace)
    return namespace['native'](ctx,unit,family,template,dev)

def reset_head(model,family):
    layer=model.readout[-1] if family=='LSTM' else model.heads.head_F[-1]
    with torch.no_grad():layer.weight.zero_();layer.bias.zero_()
    assert not torch.count_nonzero(layer.weight) and not torch.count_nonzero(layer.bias)

def parent_model(ctx,unit,family):
    template=ctx.models(unit)[family];folder=ROOT/'data/.b135/fits'/unit/family;info=load(folder/'complete.json');p=folder/'ZERO.pt';assert sha(p)==info['files']['ZERO.pt']
    template.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));return template

def predict(ctx,segments,model,mode,fast=None,independent=False):
    output=O.replay_nn(ctx,segments,model,mode,independent)
    if fast is not None:output=[v+fast.predict(ctx.f8[s['gi']])-ctx.stats['ti_mu'] for s,v in zip(segments,output)]
    return output

def evaluate(ctx,unit,models,fast,records):
    ss=ctx.prepared['val']['D10']
    for family,arms in models.items():
        for policy,m in arms.items():
            if BATCH=='B136':mode=policy;name=family+'_extended';base=None
            else:mode='ZERO';name=family+('_direct_reset' if policy=='ZERO' else '_fast_residual');base=None if policy=='ZERO' else fast
            predictions=[]
            for start in range(0,len(ss),32):predictions+=predict(ctx,ss[start:start+32],m,mode,base);O.progress('VAL_replay',unit=unit,model=name,mode=mode,batch=start//32+1)
            O.store_prediction(ctx,unit,ss,predictions,name,mode,records)

def references(unit):
    result=[];modes=('ZERO','PRIOR_LOOP') if BATCH=='B136' else ('ZERO',)
    for r in load(ROOT/'data/.b135/complete.json')['files']:
        if r['unit']==unit and r['mode'] in modes:result.append({**r,'model':('B135_'+r['model']) if '_trained' in r['model'] else r['model']})
    if BATCH=='B137':
        for r in load(ROOT/'data/.b136/complete.json')['new_files']:
            if r['unit']==unit and r['mode']=='ZERO':result.append({**r,'model':'B136_'+r['model']})
    for r in result:assert sha(ROOT/r['path'])==r['sha256']
    return result

def audit_training(ctx,unit,fast,offset,models):
    folder=OUT/'fits'/unit;expected=sum(int(O.labels(ctx,s)[1].sum()) for s in ctx.prepared['train']['D10'])
    if BATCH=='B137':
        info=load(folder/'oof.json');assert sha(folder/'oof.npz')==info['data_sha256'];a=dict(np.load(folder/'oof.npz'));_,data=verify_fast(unit)
        assert np.array_equal(a['gi'],data['gi']) and np.isin(ctx.G['fidx'][a['gi']],ctx.manifest['train']).all()
        for record in info['models']:
            f=record['fold'];held=a['fold']==f;p=folder/('oof'+str(f)+'.joblib');assert sha(p)==record['model_sha256']
            assert not set(a['cluster'][held])&set(a['cluster'][~held]);m=O.joblib.load(p)
            assert np.allclose(a['prediction'][held],m.predict(data['X'][held]),atol=1e-8)
            assert np.allclose(m.predict(data['X'][held][:128]),O.tree_prediction(m,data['X'][held][:128]),atol=1e-8)
    ss=[{**s,'gi':s['gi'][:170],'x':s['x'][:170]} for s in ctx.prepared['val']['D10'][:2]]
    for family,arms in models.items():
        info=load(folder/family/'complete.json');assert info['epochs']==(24 if BATCH=='B136' else 16) and len(info['history'])==info['epochs']
        for h in info['history']:assert h['counts']['ZERO']==h['counts']['PRIOR_LOOP']==expected and h['updates']['ZERO']==h['updates']['PRIOR_LOOP']
        for rel,h in info['files'].items():assert sha(folder/family/rel)==h
        start=8 if BATCH=='B136' else 0
        for k,h in enumerate(info['history'][start:]):assert np.isclose(h['learning_rate'],1e-5+(1e-4-1e-5)*(1+math.cos(math.pi*k/15))/2,rtol=1e-12)
        if BATCH=='B136':
            proof=load(folder/family/'bridge.json');assert proof['exact_parameters_optimizer_rng'];original=ROOT/'data/.b135/fits'/unit/family
            assert sha(original/'batch_resume.pt')==proof['source_checkpoint_sha256'] and sha(original/'complete.json')==proof['source_complete_sha256']
        for policy,m in arms.items():
            mode=policy if BATCH=='B136' else 'ZERO';base=fast if BATCH=='B137' and policy=='PRIOR_LOOP' else None
            a=predict(ctx,ss,m,mode,base);b=predict(ctx,ss,m,mode,base,True);assert all(np.allclose(x,y,atol=.1,rtol=1e-5) for x,y in zip(a,b))
            hidden=np.concatenate([s['gi'] for s in ss]);old=ctx.G['ti'][hidden].copy();finite=np.flatnonzero(np.isfinite(old));changed=old.copy();changed[finite]=old[finite[::-1]];ctx.G['ti'][hidden]=changed
            try:c=predict(ctx,ss,m,mode,base)
            finally:ctx.G['ti'][hidden]=old
            assert all(np.array_equal(x,y) for x,y in zip(a,c)),'Hidden F entered predictor'
    save(folder/'audit.json',{'all_pass':True,'expected_F_labels_per_epoch':expected,'paired_counts_updates_and_hashes':True,'independent_slots_and_hidden_label_invariance':True,'OOF_cluster_exclusion_and_numeric_trees':BATCH=='B137','independent_neural_tolerance_eV':.1,'independent_neural_rtol':1e-5})

def report(records,new_records):
    G=O.C.B.P.SF.K.grid_lean(('ti','fidx'));R=O.C.B.P.SF.K.rows_lean();lookup=np.full(len(G['ti']),-1,int);lookup[R['gi']]=np.arange(len(R['gi']));results={};intervals=0
    bins={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}
    for unit in O.UNITS:
        for mode in (('ZERO','PRIOR_LOOP') if BATCH=='B136' else ('ZERO',)):
            items=[r for r in records if r['unit']==unit and r['mode']==mode];arrays=[]
            for r in items:
                assert sha(ROOT/r['path'])==r['sha256'];a=dict(np.load(ROOT/r['path']))
                if arrays:assert all(np.array_equal(a[k],arrays[0][k]) for k in ('gi','eligible','horizon','real_consumed'))
                assert not a['real_consumed'].any();arrays.append(a)
            a=arrays[0];gi=a['gi'];names=[r['model'] for r in items];assert len(names)==len(set(names));pred=np.column_stack([v['prediction'] for v in arrays]);new_names={r['model'] for r in new_records if r['unit']==unit and r['mode']==mode}
            for scope,(lo,hi) in bins.items():
                key='|'.join((unit,mode,scope));take=np.flatnonzero(a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi));rr=lookup[gi[take]];assert (rr>=0).all();groups,inv=np.unique(R['clus'][rr],return_inverse=True);n=len(groups)
                if len(take)<30 or n<2:results[key]={'status':'NOT READ','rows':len(take),'clusters':n};continue
                err=pred[take]-G['ti'][gi[take],None];e=err**2;assert np.isfinite(e).all();count=np.bincount(inv,minlength=n);sums=np.column_stack([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]);other=np.zeros_like(sums);np.add.at(other,inv,e);point=e.mean(0)
                assert np.allclose(sums,other,atol=1e-5,rtol=1e-12) and np.allclose(point,sums.sum(0)/len(take),rtol=1e-10)
                rng=np.random.default_rng([int(BATCH[1:]),O.zlib.crc32(key.encode())]);samples=[];independent=[]
                for _ in range(40):
                    w=rng.multinomial(n,np.full(n,1/n),size=500);samples.append((w@sums)/(w@count)[:,None]);independent.append(np.einsum('bg,gm->bm',w,other)/np.einsum('bg,g->b',w,count)[:,None])
                samples=np.concatenate(samples);independent=np.concatenate(independent);contrasts={}
                for name in new_names:
                    family=name.split('_')[0];baseline='B135_'+family+('_zero_trained' if mode=='ZERO' else '_loop_trained')
                    refs=['fast_HGB','TRAIN_mean',baseline]
                    if BATCH=='B137':refs += [family+'_direct_reset','B136_'+family+'_extended']
                    for ref in dict.fromkeys(refs):
                        if ref==name or ref not in names:continue
                        j,k=names.index(name),names.index(ref);bounds=np.quantile(100*(samples[:,j]/samples[:,k]-1),[.025,.975]);check=np.percentile(100*(independent[:,j]/independent[:,k]-1),[2.5,97.5]);assert np.allclose(bounds,check,atol=1e-8,rtol=1e-8)
                        contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':bounds.tolist(),'excludes_zero':bool(bounds[0]>0 or bounds[1]<0)};intervals+=1
                results[key]={'status':'EVALUATED','rows':len(take),'shots':int(len(np.unique(G['fidx'][gi[take]]))),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'RMSE_eV':float(np.sqrt(point[j])),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
            O.progress('statistical_audit',unit=unit,mode=mode,intervals=intervals)
    stem=BATCH.lower();scope='Exploratory F-only zero-current-shot-CES, four stored internal VAL units, full original continuous segments; no new TEST/L5, physical missing-label truth or qualified single-query latency.'
    result={'batch':BATCH,'scope':scope,'sources':RECEIPT,'results':results,'designs':list(O.UNITS),'limits':['Fixed recipe and last checkpoint; no convergence guarantee or VAL-selected best.','Pointwise intervals omit refit/selection/multiplicity uncertainty.','Residual OOF excludes target clusters in tree fitting only; original pretraining/normalization reused all TRAIN.']};save(ROOT/('docs/paper/'+stem+'_enhance.json'),result)
    save(ROOT/('docs/paper/'+stem+'_checks.json'),{'all_pass':True,'report_sha256':sha(ROOT/('docs/paper/'+stem+'_enhance.json')),'independent_intervals':intervals,'limits':['Optimization not independently rerun; neural prefix/slot checks, not independent full-network equations.']})
    lines=['# '+BATCH+' F-only improvement results','',scope,'','Negative MSE change means lower error than the named comparator. All four internal VAL designs reported.','', '| Scope | Pair | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in results.items():
        if r['status']!='EVALUATED':lines.append('| '+key+' | NOT READ | - | - | - |')
        for pair,v in r.get('contrasts',{}).items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    (ROOT/('docs/paper/'+stem+'_enhance.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    global RECEIPT
    prerequisite(BATCH);assert not (OUT/'started.json').exists(),'No blind scientific retry';OUT.mkdir(exist_ok=True);RECEIPT=sources();save(OUT/'started.json',{'sources':RECEIPT,'started':time.time(),'env':dict(O.PINS),'recipe':BATCH,'native_arm_semantics':{'ZERO':'ZERO exogenous' if BATCH=='B136' else 'DIRECT_RESET','PRIOR_LOOP':'PRIOR_LOOP own feedback' if BATCH=='B136' else 'FAST_RESIDUAL without temperature feedback'}});save(OUT/'workflow/status.json',{'state':'running','pid':os.getpid()})
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    if BATCH=='B136':dev=torch.device('cpu');device={'chosen':'cpu','continuation_backend_pinned':True}
    else:dev,device=O.T.device()
    ctx=O.D.Context();records=[];new=[]
    for unit in O.UNITS:
        O.progress('prepare',unit=unit,batch=BATCH,device=str(dev));ctx.unit(unit);folder=OUT/'fits'/unit;folder.mkdir(parents=True);fast,data=verify_fast(unit);offset=oof(ctx,unit,data) if BATCH=='B137' else None;models={}
        records.extend(references(unit))
        for family in ('LSTM','TCN'):
            template=parent_model(ctx,unit,family)
            if BATCH=='B137':
                reset_head(template,family);ss=ctx.prepared['train']['D10'];first=next(s for s in ss if len(s['gi'])>=8);prefix={**first,'gi':first['gi'][:8],'x':first['x'][:8]};trial=O.replay_nn(ctx,[prefix],template,'ZERO')[0];assert np.allclose(trial,ctx.stats['ti_mu'],atol=1e-6)
                anchored=predict(ctx,[prefix],template,'ZERO',fast)[0];assert np.allclose(anchored,fast.predict(ctx.f8[prefix['gi']]),atol=1e-6,rtol=1e-10)
                save(folder/(family+'_initial_reset.json'),{'all_pass':True,'initial_direct_equals_TRAIN_mean':True,'initial_residual_equals_fast_baseline':True})
            models[family]=train(ctx,unit,family,template,dev,offset)
        before=len(new);evaluate(ctx,unit,models,fast,new);records.extend(new[before:]);audit_training(ctx,unit,fast,offset,models);save(OUT/'files_partial.json',records)
    assert RECEIPT==sources();save(OUT/'complete.json',{'sources':RECEIPT,'files':records,'new_files':new,'device':device,'all_pass':True});report(records,new)
    stem=BATCH.lower();paths=['docs/paper/'+stem+'_enhance.json','docs/paper/'+stem+'_enhance.md','docs/paper/'+stem+'_checks.json'];assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run(['py','ces_prediction/check_records.py'],cwd=ROOT,check=True);subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True);assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Publish audited '+BATCH+' F-only improvement results'],cwd=ROOT,check=True);subprocess.run(['git','push','origin','HEAD'],cwd=ROOT,check=True);save(OUT/'publication.json',{'complete':True,'published':time.time()});save(OUT/'workflow/status.json',{'state':'verified_complete','ended':time.time()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',choices=('B136','B137'),required=True);p.add_argument('--validate-code',action='store_true');args=p.parse_args()
    if args.validate_code:
        for batch in ('B136','B137'):
            _,code,_,_=trainer_source(batch);compile(code,'<static '+batch+' trainer check>','exec')
        print('B136/B137 source substitutions and derived compilation PASS; no data, inference or fit executed');sys.exit(0)
    BATCH=args.batch;OUT=ROOT/'data'/('.'+BATCH.lower());O.OUT=OUT;O.WORK=OUT/'workflow'
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);os.environ['CES_ENHANCE_SCOPE']=BATCH;O.PINS={**O.PINS,'CES_ENHANCE_SCOPE':BATCH}
    awake=O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:main()
    except BaseException as e:save(OUT/'workflow/status.json',{'state':'failed','error':str(e),'traceback':traceback.format_exc(),'updated':time.time()});raise
    finally:
        if os.name=='nt' and awake:O.ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
