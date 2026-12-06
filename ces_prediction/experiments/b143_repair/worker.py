"""Single repaired component; actual OOF targets checked before GPU updates."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import common143 as C
from pathlib import Path
import argparse,types,copy,time,math,traceback
O=C.O;np=C.np;torch=C.torch


def execute(ctx,batch,offset,policy,model,opt,blocked):
    ys=[];masks=[]
    for s in batch:
        y,m=O.labels(ctx,s);ys.append(y);masks.append(m)
    packed=C.K.pack(ctx,batch,ys,masks,'cuda',offset=offset)
    # All supervised rows, independently reconstructed from actual F and OOF values.
    reference=np.zeros(tuple(packed['targets'][policy].shape),np.float32)
    for i,s in enumerate(batch):
        base=offset[s['gi']] if policy=='PRIOR_LOOP' else ctx.stats['ti_mu']
        reference[:len(s['gi']),i]=np.where(masks[i],(ys[i]-base)/ctx.stats['ti_sd'],0)
    assert torch.equal(packed['targets'][policy],torch.from_numpy(reference).cuda())
    state=None;outs=[];grads=[];updates=0;count=0;sse=0.;steps=max(len(s['gi']) for s in batch)
    for begin in range(0,steps,32):
        end=min(begin+32,steps);opt.zero_grad(set_to_none=True)
        if blocked:
            chunk,state=C.ops.chunk_forward(model,packed['x'][begin:end],state);assert torch.isfinite(chunk).all()
        loss=None;n=0
        for j in range(begin,end):
            if blocked:pred=chunk[j-begin]
            else:
                # Independently construct scalar inputs/targets; no packed target is used here.
                x=np.zeros((len(batch),35),np.float32)
                for i,s in enumerate(batch):
                    if j<len(s['gi']):x[i]=s['x'][j];x[i,13:15]=0;x[i,16:]=0
                pred,state=model.forward_step(torch.from_numpy(x).cuda(),state)
                if pred.ndim==2:pred=pred[:,0]
            if not blocked:assert torch.isfinite(pred).all()
            if getattr(execute,'capture',False):outs.append(pred.detach().cpu().clone())
            ids=packed['indices'][j] if blocked else torch.tensor([i for i,s in enumerate(batch) if j<len(s['gi']) and masks[i][j]],dtype=torch.int64,device='cuda')
            if len(ids):
                if blocked:target=packed['targets'][policy][j,ids]
                else:
                    cpu_ids=ids.cpu().tolist();target=torch.tensor([(ys[i][j]-(offset[batch[i]['gi'][j]] if policy=='PRIOR_LOOP' else ctx.stats['ti_mu']))/ctx.stats['ti_sd'] for i in cpu_ids],dtype=torch.float32,device='cuda')
                term=(pred[ids]-target).square().sum();loss=term if loss is None else loss+term;n+=len(ids)
        if n:
            (loss/n).backward()
            if getattr(execute,'capture',False):grads.append({k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None})
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates+=1;count+=n;sse+=float(loss.detach())
            assert torch.isfinite(torch.cat([p.detach().reshape(-1) for p in model.parameters()])).all()
        state=O.T.detached(state)
    return {'outputs':outs,'gradients':grads,'updates':updates,'count':count,'sse':sse}


def qualify(ctx,job,offset,policy,path):
    ss=[]
    for s in ctx.prepared['train']['D10']:
        if len(s['gi'])>=64 and O.labels(ctx,s)[1][:43].any():
            n=64-len(ss)%4*7;ss.append({**s,'gi':s['gi'][:n],'x':s['x'][:n]})
        if len(ss)==16:break
    assert len(ss)==16
    small=copy.copy(ctx);small.prepared={**ctx.prepared,'train':{'D10':ss}}
    runs=[];execute.capture=True
    for blocked in (False,True):
        m=C.model(job,'cuda').train();opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)
        torch.manual_seed(135);torch.cuda.manual_seed_all(135)
        result=execute(small,ss,offset,policy,m,opt,blocked)
        result.update(model={k:p.detach().cpu().clone() for k,p in m.state_dict().items()},optimizer=copy.deepcopy(opt.state_dict()),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all());runs.append(result)
    execute.capture=False;a,b=runs
    C.compare(a['outputs'],b['outputs'],1e-4,1e-4);C.compare(a['gradients'],b['gradients'],2e-4,2e-3);C.compare(a['model'],b['model'],3e-5,1e-4);C.compare(a['optimizer'],b['optimizer'],3e-5,1e-4)
    for k in ('updates','count','cpu_rng','cuda_rng'):C.compare(a[k],b[k],0,0)
    O.save(path,{'all_pass':True,'policy':policy,'actual_OOF_offset_used':policy=='PRIOR_LOOP','scalar_vs_explicit_offset_block':True,'actual_TRAIN_segments':len(ss),'steps':64,'count':a['count'],'updates':a['updates']})


def main(unit,family,policy):
    receipt=C.sources();job,packet_sha=C.packet(unit,family)
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(job['env']);os.environ['CES_REPAIR_SCOPE']='B143'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.45)
    torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    ctx=types.SimpleNamespace(**job['context']);offset=job['offset'];expected=C.targets(ctx,ctx.prepared['train']['D10'],offset,policy)
    folder=C.OUT/'fits'/unit/family;folder.mkdir(parents=True,exist_ok=True);startfile=folder/(policy+'_started.json');assert not startfile.exists(),'No blind scientific retry'
    O.save(startfile,{'sources':receipt,'packet_sha256':packet_sha,'policy':policy,'expected_F_per_epoch':expected,'started':time.time()})
    qualify(ctx,job,offset,policy,folder/(policy+'_qualification.json'))
    model=C.model(job,'cuda').train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    history=[];updates=0;epoch0=0;position=0;carried=None;elapsed=0.
    if policy=='ZERO':
        assert (unit,family)==('V4a','TCN')
        p=C.ROOT/'data/.b137/fits'/unit/family/'batch_resume.pt';old=torch.load(p,map_location='cpu',weights_only=False)
        assert old['sources']==job['sources'] and old['signature']['prepared_sha256']==ctx.prepared['artifact_sha256']
        model.load_state_dict(old['models']['ZERO']);opt.load_state_dict(old['optimizers']['ZERO']);C.compare(model.state_dict(),old['models']['ZERO'],0,0);C.compare(opt.state_dict(),old['optimizers']['ZERO'],0,0)
        history=[{'epoch':h['epoch'],'learning_rate':h['learning_rate'],'count':h['counts']['ZERO'],'updates':h['updates']['ZERO'],'sse':h['normalized_sse']['ZERO'],'seconds':h['seconds']} for h in old['history']]
        updates=old['updates']['ZERO'];epoch0=old['epoch'];position=old['next_start'];carried=old;elapsed=old['active_seconds']
        O.save(folder/'ZERO_resume_lineage.json',{'source_sha256':O.sha(p),'exact_model_optimizer':True,'epoch':epoch0,'next_start':position,'residual_state_not_used':True})
    start=time.monotonic();ss=ctx.prepared['train']['D10']
    for epoch in range(epoch0,16):
        lr=1e-5+(1e-4-1e-5)*(1+math.cos(math.pi*epoch/15))/2
        for g in opt.param_groups:g['lr']=lr
        order=np.random.default_rng([135,O.UNITS.index(unit),epoch]).permutation(len(ss));count=0;sse=0.
        if carried is not None and epoch==epoch0:count=carried['counts']['ZERO'];sse=carried['losses']['ZERO']
        for index in range(position if epoch==epoch0 else 0,len(order),16):
            batch=[ss[i] for i in order[index:index+16]];seed=135+epoch*100000+index+O.UNITS.index(unit)*1000+(family=='TCN')*100
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            z=execute(ctx,batch,offset,policy,model,opt,True);updates+=z['updates'];count+=z['count'];sse+=z['sse']
            snap={'sources':receipt,'policy':policy,'packet_sha256':packet_sha,'epoch':epoch,'next_start':index+len(batch),'model':model.state_dict(),'optimizer':opt.state_dict(),'history':history,'count':count,'sse':sse,'updates':updates,'active_seconds':elapsed+time.monotonic()-start,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            O.binary(folder/(policy+'_resume.pt'),snap);O.save(folder/(policy+'_progress.json'),{'epoch':epoch+1,'batch':index//16+1,'batches':int(np.ceil(len(order)/16)),'updates':updates,'updated':time.time()})
        assert count==expected
        history.append({'epoch':epoch+1,'learning_rate':lr,'count':count,'updates':updates,'sse':sse,'seconds':elapsed+time.monotonic()-start});O.save(folder/(policy+'_history.json'),history)
    O.binary(folder/(policy+'.pt'),{k:v.detach().cpu() for k,v in model.state_dict().items()})
    assert C.sources()==receipt
    O.save(folder/(policy+'_complete.json'),{'all_pass':True,'policy':policy,'epochs':16,'sources':receipt,'packet_sha256':packet_sha,'file_sha256':O.sha(folder/(policy+'.pt')),'history':history})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',required=True);p.add_argument('--family',required=True,choices=('LSTM','TCN'));p.add_argument('--policy',required=True,choices=('ZERO','PRIOR_LOOP'));a=p.parse_args()
    try:main(a.unit,a.family,a.policy)
    except BaseException as e:
        folder=C.OUT/'fits'/a.unit/a.family;folder.mkdir(parents=True,exist_ok=True);O.save(folder/(a.policy+'_failure.json'),{'error':str(e),'traceback':traceback.format_exc()});raise
