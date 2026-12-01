"""Paired neural continuation with exact same masks and targets; own feedback detached."""
import common134 as C
# All imported legacy common modules have now set their environment. Select before torch initializes CUDA.
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy,time,subprocess
import numpy as np,torch
import data133 as D

def detached(value):
    if value is None:return None
    if isinstance(value,tuple):return tuple(detached(x) for x in value)
    if isinstance(value,list):return [detached(x) for x in value]
    return value.detach()
def device():
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    task=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
    busy=task.returncode!=0 or any(v.strip().isdigit() and int(v)!=os.getpid() for v in task.stdout.splitlines())
    chosen='cuda' if not busy and torch.cuda.is_available() else 'cpu'
    return torch.device(chosen),{'chosen':chosen,'other_compute_process_present':busy,'nvidia_smi_returncode':task.returncode}

def batch_arrays(ctx,segments,scenarios):
    n=len(segments);lengths=np.array([len(s['gi']) for s in segments]);t=int(lengths.max())
    x=np.zeros((n,t,35),np.float32);y=np.zeros((n,t),np.float32);mask=np.zeros((n,t),bool)
    timegrid=np.zeros((n,t));ti=np.full((n,t),np.nan);keep=np.zeros((n,t),bool)
    for i,(s,rule) in enumerate(zip(segments,scenarios)):
        nn=lengths[i];gi=s['gi'];tm=ctx.G['time'][gi];x[i,:nn]=s['x'];timegrid[i,:nn]=tm
        ti[i,:nn]=ctx.G['ti'][gi];keep[i,:nn]=C.B.available(tm,ctx.frame[gi],rule)
        row=ctx.lookup[gi];good=row>=0;rr=np.maximum(row,0)
        good&=ctx.ctx.S['common_F'][rr]&np.isfinite(ctx.R['tg_F'][rr])&(tm-tm[0]>=1.-1e-8)
        yy=ctx.R['tg_F'][rr];y[i,:nn]=np.where(good,(yy-ctx.stats['ti_mu'])/ctx.stats['ti_sd'],0)
        mask[i,:nn]=good
    return x,y,mask,timegrid,ti,keep,lengths

def inputs_for_step(x,tm,ti,keep,lengths,j,last,previous,policy,stats):
    alive=j<lengths;row=x[:,j].copy();row[:,16:19]=0;row[:,22:]=0
    for i in np.flatnonzero(alive):
        if j and keep[i,j-1] and np.isfinite(ti[i,j-1]):last[i]=j-1
        a=last[i]
        if a<0:continue
        value=ti[i,a]
        if policy=='aware' and j and not (keep[i,j-1] and np.isfinite(ti[i,j-1])) and previous is not None:value=previous[i]
        row[i,16]=(value-stats['ti_mu'])/stats['ti_sd'];row[i,17]=np.log1p(tm[i,j]-tm[i,a]);row[i,18]=1;row[i,22:]=x[i,a,:13]
    return row

def qualify(ctx,base,segments,dev):
    arr=batch_arrays(ctx,segments[:2],['free3000']*min(2,len(segments)));x=arr[0][:,:8]
    cpu=copy.deepcopy(base).cpu().eval();gpu=copy.deepcopy(base).to(dev).eval()
    xx=torch.from_numpy(x);expected=cpu(xx).detach().numpy();actual=gpu(xx.to(dev)).detach().cpu().numpy()
    assert np.allclose(actual,expected,atol=1e-4,rtol=1e-4),'Device forward qualification failed'
    gpu.train();gpu.zero_grad();loss=(gpu(xx.to(dev))**2).mean();loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None)
    return {'actual_TRAIN_segments':len(x),'maximum_normalized_difference':float(np.max(abs(actual-expected))),'finite_backward':True,'device':str(dev)}

def pair(ctx,unit,family,base,segments,dev):
    folder=C.OUT/'fits'/unit/family;folder.mkdir(parents=True);assert not list(folder.glob('*.pt'))
    models={p:copy.deepcopy(base).to(dev).train() for p in C.TRAIN_POLICIES}
    opts={p:torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4) for p,m in models.items()}
    history=[];started=time.monotonic();updates={p:0 for p in models}
    for epoch in range(C.MAX_EPOCHS):
        if epoch and time.monotonic()-started>=C.PAIR_SECONDS:break
        order=np.random.default_rng([134,epoch,C.UNITS.index(unit),C.FAMILIES.index(family)]).permutation(len(segments))
        counts={p:0 for p in models};losses={p:0. for p in models};assignment=[]
        for start in range(0,len(order),C.BATCH):
            batch=[segments[i] for i in order[start:start+C.BATCH]];rules=[C.choose(s,epoch) for s in batch]
            assignment.extend((int(s['fidx']),int(s['segment']),r) for s,r in zip(batch,rules))
            x,y,mask,tm,ti,keep,lengths=batch_arrays(ctx,batch,rules)
            for policy,model in models.items():
                seed=134+epoch*100000+start+C.UNITS.index(unit)*1000+C.FAMILIES.index(family)*100
                torch.manual_seed(seed)
                if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
                state=None;last=np.full(len(batch),-1,dtype=int);prev=None;total=None;number=0
                opt=opts[policy];opt.zero_grad(set_to_none=True)
                for j in range(x.shape[1]):
                    row=inputs_for_step(x,tm,ti,keep,lengths,j,last,prev,policy,ctx.stats)
                    out,state=model.forward_step(torch.from_numpy(row).to(dev),state)
                    if out.ndim==2:out=out[:,0]
                    prev=out.detach().cpu().numpy().astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu']
                    valid=mask[:,j]&(j<lengths)
                    if valid.any():
                        target=torch.from_numpy(y[:,j]).to(dev);use=torch.from_numpy(valid).to(dev)
                        loss=((out[use]-target[use])**2).sum();total=loss if total is None else total+loss;number+=int(valid.sum())
                    if (j+1)%C.CHUNK==0 or j+1==x.shape[1]:
                        if number:
                            value=total/number;assert torch.isfinite(value),'Nonfinite training loss'
                            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates[policy]+=1
                            assert all(torch.isfinite(p).all() for p in model.parameters())
                            counts[policy]+=number;losses[policy]+=float(total.detach().cpu());total=None;number=0
                        opt.zero_grad(set_to_none=True);state=detached(state)
            C.progress('neural_pair',unit=unit,family=family,epoch=epoch+1,batch=start//C.BATCH+1,batches=int(np.ceil(len(order)/C.BATCH)))
        assert counts['observed']==counts['aware'] and updates['observed']==updates['aware'],'Paired exposure budget mismatch'
        history.append({'epoch':epoch+1,'counts':counts,'normalized_sse':losses,'updates':updates.copy(),
            'assignment_sha256':C.hashlib.sha256(C.json.dumps(assignment).encode()).hexdigest(),'seconds':time.monotonic()-started})
        for policy,model in models.items():torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/(policy+'.pt'))
        C.save(folder/'history.json',history)
    assert history and all(history[-1]['counts'][p]>0 for p in models)
    info={'epochs':len(history),'updates':updates,'seconds':time.monotonic()-started,'device':str(dev),
        'selection':'last complete paired epoch; no VAL used','files':{p+'.pt':C.sha(folder/(p+'.pt')) for p in models}}
    C.save(folder/'complete.json',info)
    del models,opts
    if dev.type=='cuda':torch.cuda.empty_cache()
    return info
