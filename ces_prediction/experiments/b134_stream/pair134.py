"""Original paired TBPTT with atomic, fully restorable independent-batch boundaries."""
import os,time,copy
import numpy as np,torch
import common134 as C
import train134 as T

def atomic_torch(path,value):
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()));torch.save(value,tmp)
    for i in range(20):
        try:os.replace(tmp,path);return
        except PermissionError:
            if i==19:raise
            time.sleep(.05)

def pair(ctx,unit,family,base,segments,dev,prior_seconds,completed,fast_enabled):
    folder=C.OUT/'fits'/unit/family
    if (folder/'complete.json').exists():
        info=completed(unit,family);C.progress('reused_completed_pair',unit=unit,family=family,epochs=info['epochs']);return info
    folder.mkdir(parents=True,exist_ok=True)
    models={p:copy.deepcopy(base).to(dev).train() for p in C.TRAIN_POLICIES}
    opts={p:torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4) for p,m in models.items()}
    checkpoint=folder/'batch_resume.pt'
    signature={'unit':unit,'family':family,'prepared_sha256':ctx.prepared['artifact_sha256'],'fit_files':sorted(set(int(s['fidx']) for s in segments)),
        'device':str(dev),'TCN_three_tap_linear':bool(fast_enabled and family=='TCN')}
    history=[];updates={p:0 for p in models};epoch0=0;offset0=0;elapsed0=float(prior_seconds)
    carried=None
    if checkpoint.exists():
        old=torch.load(checkpoint,map_location='cpu',weights_only=False);assert old['signature']==signature,'Checkpoint/backend/data contract differs'
        current=C.sources();assert all(current.get(k)==v for k,v in old['sources'].items()),'Saved numerical source drift'
        def equal(a,b):
            if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
            if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return a==b
        for p in models:
            models[p].load_state_dict(old['models'][p]);opts[p].load_state_dict(old['optimizers'][p])
            assert all(torch.equal(v.detach().cpu(),old['models'][p][k]) for k,v in models[p].state_dict().items())
            assert equal(opts[p].state_dict(),old['optimizers'][p]),'Optimizer restore differs'
        torch.set_rng_state(old['cpu_rng'])
        if dev.type=='cuda':torch.cuda.set_rng_state_all(old['cuda_rng'])
        assert torch.equal(torch.get_rng_state(),old['cpu_rng'])
        if dev.type=='cuda':assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),old['cuda_rng']))
        history=old['history'];updates=old['updates'];epoch0=old['epoch'];offset0=old['next_start'];elapsed0=old['active_seconds'];carried=old
        C.save(folder/'batch_restore_proof.json',{'checkpoint_sha256':C.sha(checkpoint),'epoch':epoch0+1,'next_start':offset0,'updates':updates,'exact_saved_model_optimizer_RNG_equality':True})
    else:
        assert not list(folder.glob('*.pt')) and not (folder/'history.json').exists(),'Unclassified partial state'
    started=time.monotonic()
    def snapshot(epoch,next_start,counts,losses,assignment):
        value={'signature':signature,'epoch':epoch,'next_start':next_start,'history':history,'updates':updates.copy(),
            'counts':counts.copy(),'losses':losses.copy(),'assignment':list(assignment),
            'models':{p:{k:v.detach().cpu() for k,v in m.state_dict().items()} for p,m in models.items()},
            'optimizers':{p:o.state_dict() for p,o in opts.items()},'cpu_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else None,'active_seconds':elapsed0+time.monotonic()-started,
            'sources':C.sources() if next_start==0 else source_receipt}
        atomic_torch(checkpoint,value)
    source_receipt=C.sources()
    for epoch in range(epoch0,C.MAX_EPOCHS):
        # Original soft rule: never abort a started epoch. Interrupted compute is disclosed/charged.
        if epoch and elapsed0+time.monotonic()-started>=C.PAIR_SECONDS and not (epoch==epoch0 and offset0):break
        order=np.random.default_rng([134,epoch,C.UNITS.index(unit),C.FAMILIES.index(family)]).permutation(len(segments))
        if carried is not None and epoch==epoch0:
            counts=carried['counts'];losses=carried['losses'];assignment=carried['assignment'];first=offset0
        else:counts={p:0 for p in models};losses={p:0. for p in models};assignment=[];first=0
        C.progress('neural_pair_start',unit=unit,family=family,epoch=epoch+1,next_batch=first//C.BATCH+1,batches=int(np.ceil(len(order)/C.BATCH)))
        for start in range(first,len(order),C.BATCH):
            batch=[segments[i] for i in order[start:start+C.BATCH]];rules=[C.choose(s,epoch) for s in batch]
            assignment.extend((int(s['fidx']),int(s['segment']),r) for s,r in zip(batch,rules))
            x,y,mask,tm,ti,keep,lengths=T.batch_arrays(ctx,batch,rules)
            for policy,model in models.items():
                seed=134+epoch*100000+start+C.UNITS.index(unit)*1000+C.FAMILIES.index(family)*100
                torch.manual_seed(seed)
                if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
                state=None;last=np.full(len(batch),-1,dtype=int);prev=None;total=None;number=0;opt=opts[policy];opt.zero_grad(set_to_none=True)
                for j in range(x.shape[1]):
                    row=T.inputs_for_step(x,tm,ti,keep,lengths,j,last,prev,policy,ctx.stats)
                    out,state=model.forward_step(torch.from_numpy(row).to(dev),state)
                    if out.ndim==2:out=out[:,0]
                    prev=out.detach().cpu().numpy().astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu'];valid=mask[:,j]&(j<lengths)
                    if valid.any():
                        target=torch.from_numpy(y[:,j]).to(dev);use=torch.from_numpy(valid).to(dev);loss=((out[use]-target[use])**2).sum()
                        total=loss if total is None else total+loss;number+=int(valid.sum())
                    if (j+1)%C.CHUNK==0 or j+1==x.shape[1]:
                        if number:
                            value=total/number;assert torch.isfinite(value);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates[policy]+=1
                            assert all(torch.isfinite(p).all() for p in model.parameters())
                            counts[policy]+=number;losses[policy]+=float(total.detach().cpu());total=None;number=0
                        opt.zero_grad(set_to_none=True);state=T.detached(state)
            assert updates['observed']==updates['aware'] and counts['observed']==counts['aware']
            snapshot(epoch,min(start+C.BATCH,len(order)),counts,losses,assignment)
            C.progress('neural_pair',unit=unit,family=family,epoch=epoch+1,batch=start//C.BATCH+1,batches=int(np.ceil(len(order)/C.BATCH)),
                updates=updates,checkpoint='batch_resume.pt',TCN_three_tap_linear=signature['TCN_three_tap_linear'])
        history.append({'epoch':epoch+1,'counts':counts,'normalized_sse':losses,'updates':updates.copy(),
            'assignment_sha256':C.hashlib.sha256(C.json.dumps(assignment).encode()).hexdigest(),'seconds':elapsed0+time.monotonic()-started})
        for p,m in models.items():atomic_torch(folder/(p+'.pt'),{k:v.detach().cpu() for k,v in m.state_dict().items()})
        C.save(folder/'history.json',history);snapshot(epoch+1,0,{p:0 for p in models},{p:0. for p in models},[])
        atomic_torch(folder/'resume_full.pt',torch.load(checkpoint,map_location='cpu',weights_only=False));carried=None;offset0=0
    assert history and all(history[-1]['counts'][p]>0 for p in models)
    info={'epochs':len(history),'updates':updates,'seconds':time.monotonic()-started,'aggregate_active_seconds':elapsed0+time.monotonic()-started,
        'previous_interrupted_active_seconds':elapsed0,'device':str(dev),'selection':'last complete paired epoch; no VAL used',
        'TCN_three_tap_linear':signature['TCN_three_tap_linear'],'files':{name:C.sha(folder/name) for name in ('observed.pt','aware.pt','resume_full.pt','batch_resume.pt')}}
    C.save(folder/'complete.json',info)
    del models,opts
    if dev.type=='cuda':torch.cuda.empty_cache()
    return info
