"""Discarded real-TRAIN GPU numeric/gradient/update/timing qualification."""
import copy,time,statistics,sys,os,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'b134_stream'))
import fast134 as FAST
import run135 as O
torch=O.torch;np=O.np

def configure(model,config,device,dropout=True):
    torch.backends.cudnn.enabled=config['cudnn'];model=copy.deepcopy(model).to(device).train()
    if config['linear']:FAST.install(model)
    if not dropout:
        for layer in model.modules():
            if isinstance(layer,torch.nn.Dropout):layer.eval()
    return model

def forward(model,x):
    state=None;values=[]
    for j in range(x.shape[1]):
        y,state=model.forward_step(x[:,j],state)
        if y.ndim==2:y=y[:,0]
        values.append(y)
    return torch.stack(values,1)

def probe(base,x,y,mask,config,device,dropout=False):
    model=configure(base,config,device,dropout);xx=x.to(device);yy=y.to(device);mm=mask.to(device)
    torch.manual_seed(135)
    if device=='cuda':torch.cuda.manual_seed_all(135)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);out=forward(model,xx);loss=(out[mm]-yy[mm]).square().mean();assert torch.isfinite(loss);loss.backward()
    grads={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None};assert all(torch.isfinite(v).all() for v in grads.values())
    outputs=out.detach().cpu();opt.step();params={k:p.detach().cpu().clone() for k,p in model.named_parameters()};return outputs,grads,params

def timing(base,x,config):
    model=configure(base,config,'cuda',True);xx=x[:,:8].to('cuda');times=[]
    for k in range(4):
        model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter();forward(model,xx).square().mean().backward();torch.cuda.synchronize()
        if k:times.append(time.perf_counter()-start)
    return statistics.median(times)

def run(ctx,models,path):
    assert torch.cuda.is_available(),'CUDA unavailable; CPU production remains untouched'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    chosen=[]
    for s in ctx.prepared['train']['D10']:
        if len(s['gi'])<170:continue
        y,mask=O.labels(ctx,s)
        if mask[:32].sum()>=2:chosen.append(s)
        if len(chosen)==16:break
    assert len(chosen)>=2
    x=np.stack([s['x'][:32].copy() for s in chosen]);x[:,:,13:15]=0;x[:,:,16:]=0
    y=[];mask=[]
    for s in chosen:
        yy,mm=O.labels(ctx,s);y.append(np.where(mm[:32],(yy[:32]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'],0));mask.append(mm[:32])
    x=torch.from_numpy(x);y=torch.tensor(np.asarray(y),dtype=torch.float32);mask=torch.tensor(np.asarray(mask),dtype=torch.bool)
    selected={};details={}
    for family in ('LSTM','TCN'):
        base=models[family+'_B134'];cpu=probe(base,x,y,mask,{'cudnn':False,'linear':False},'cpu');candidates=[{'cudnn':False,'linear':False},{'cudnn':True,'linear':False}]
        if family=='TCN':candidates.append({'cudnn':False,'linear':True})
        tested=[]
        for config in candidates:
            record={'config':config.copy()}
            try:
                gpu=probe(base,x,y,mask,config,'cuda')
                assert torch.allclose(cpu[0],gpu[0],atol=1e-4,rtol=1e-4),'CPU/GPU output mismatch'
                assert cpu[1].keys()==gpu[1].keys()
                for k in cpu[1]:assert torch.allclose(cpu[1][k],gpu[1][k],atol=2e-4,rtol=2e-3),'CPU/GPU gradient mismatch '+k
                for k in cpu[2]:assert torch.allclose(cpu[2][k],gpu[2][k],atol=3e-5,rtol=1e-4),'CPU/GPU AdamW mismatch '+k
                probe(base,x,y,mask,config,'cuda',True)
                if config['linear']:
                    ss=[{**s,'gi':s['gi'][:170],'x':s['x'][:170]} for s in chosen[:2]]
                    for policy in ('ZERO','PRIOR_LOOP'):
                        a=O.replay_nn(ctx,ss,copy.deepcopy(base),policy);b=O.replay_nn(ctx,ss,FAST.install(copy.deepcopy(base)),policy)
                        assert all(np.allclose(v,w,atol=.1,rtol=1e-4) for v,w in zip(a,b)),'CPU linear functional mismatch'
                record.update(passed=True,median_GPU_8step_forward_backward_seconds=timing(base,x,config),maximum_normalized_difference=float((cpu[0]-gpu[0]).abs().max()),train_mode_finite_backward=True)
            except (AssertionError,RuntimeError) as exc:record.update(passed=False,reason=str(exc))
            tested.append(record);O.save(path,{'all_pass':False,'partial':True,'details':{**details,family:tested}});torch.cuda.empty_cache()
        valid=[v for v in tested if v['passed']];assert valid,'No numerically qualified GPU path for '+family
        best=min(valid,key=lambda v:v['median_GPU_8step_forward_backward_seconds']);selected[family]=best['config'];details[family]=tested
    result={'all_pass':True,'selected':selected,'details':details,'real_TRAIN_prefixes':len(chosen),'GPU':torch.cuda.get_device_name(0),'limits':'Discarded engineering probes; no CPU/GPU future-trajectory identity or single-query latency claim.'}
    O.save(path,result);return result
