"""Actual TRAIN equivalence, gradient/update and speed checks; probes never become production fits."""
import common134 as C
import train134 as T
import data133 as D
import engine133 as E
import fast134 as FAST
from pair134 import pair
import copy,time,statistics
import numpy as np,torch

def numerical(base,x,dev):
    models=[copy.deepcopy(base).to(dev).train(),FAST.install(copy.deepcopy(base).to(dev).train())]
    values=[];grads=[];params=[]
    for model in models:
        torch.manual_seed(134)
        if dev.type=='cuda':torch.cuda.manual_seed_all(134)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);state=None;out=[]
        for j in range(x.shape[1]):
            y,state=model.forward_step(x[:,j].to(dev),state);out.append(y[:,0])
        result=torch.stack(out,1);loss=result.square().mean();loss.backward()
        values.append(result.detach().cpu());grads.append({k:p.grad.detach().cpu().clone() for k,p in model.named_parameters() if p.grad is not None})
        opt.step();params.append({k:p.detach().cpu().clone() for k,p in model.named_parameters()})
    assert torch.allclose(values[0],values[1],atol=1e-4,rtol=1e-4),'Step prediction mismatch'
    assert grads[0].keys()==grads[1].keys()
    for key in grads[0]:assert torch.allclose(grads[0][key],grads[1][key],atol=2e-4,rtol=2e-3),'Gradient mismatch '+key
    for key in params[0]:assert torch.allclose(params[0][key],params[1][key],atol=3e-5,rtol=1e-4),'AdamW update mismatch '+key
    return {'prediction_max_normalized':float((values[0]-values[1]).abs().max()),
        'gradient_max':max(float((grads[0][k]-grads[1][k]).abs().max()) for k in grads[0]),
        'AdamW_parameter_max':max(float((params[0][k]-params[1][k]).abs().max()) for k in params[0])}

def timing(base,x,dev):
    result=[]
    for fast in (False,True):
        model=copy.deepcopy(base).to(dev).train()
        if fast:FAST.install(model)
        times=[]
        for repetition in range(3):
            model.zero_grad(set_to_none=True);state=None;out=[];torch.manual_seed(134)
            if dev.type=='cuda':torch.cuda.manual_seed_all(134);torch.cuda.synchronize()
            start=time.perf_counter()
            for j in range(x.shape[1]):
                y,state=model.forward_step(x[:,j].to(dev),state);out.append(y[:,0])
            torch.stack(out,1).square().mean().backward()
            if dev.type=='cuda':torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
        result.append(statistics.median(times));C.progress('TCN_timing',fast=fast,median_seconds=result[-1])
    return {'native_seconds':result[0],'linear_seconds':result[1],'ratio':result[0]/result[1]}

def main():
    C.env();sources=C.sources();C.B.progress=C.progress;root=C.OUT/'workflow/stream1';assert not (root/'qualification.json').exists()
    ctx=D.Context();ctx.unit(C.UNITS[0]);models=ctx.models(C.UNITS[0]);chosen=[]
    for s in ctx.prepared['train']['D10']:
        if len(s['gi'])<170:continue
        gi=s['gi'][:170];tm=ctx.G['time'][gi];row=ctx.lookup[gi];rr=np.maximum(row,0)
        good=(row>=0)&ctx.ctx.S['common_F'][rr]&(tm-tm[0]>=1.-1e-8)&np.isfinite(ctx.R['tg_F'][rr])
        if good.sum()>=10:chosen.append({**s,'gi':gi,'x':s['x'][:170]})
        if len(chosen)==2:break
    assert len(chosen)==2;dev,device=T.device();x=torch.from_numpy(np.stack([s['x'][:32] for s in chosen]));qualification={};fast=False
    try:
        qualification['equations']=numerical(models['TCN'],x,dev)
        qualification['timing']=timing(models['TCN'],x[:,:8],dev)
        for policy in C.TRAIN_POLICIES:
            native=E.replay(ctx,chosen,models,'TCN','free3000',policy)[0]
            other=dict(models);other['TCN']=FAST.install(copy.deepcopy(models['TCN'])).eval()
            accelerated=E.replay(ctx,chosen,other,'TCN','free3000',policy)[0]
            assert all(np.allclose(a,b,atol=.1,rtol=1e-4) for a,b in zip(native,accelerated)),'CPU recursive replay mismatch'
        fast=qualification['timing']['ratio']>=1.2
    except AssertionError as exc:qualification['not_adopted_reason']=str(exc)
    # Verify identical batch bookkeeping and a complete real-data optimizer smoke against original trainer.
    oldout=C.OUT;epochs=C.MAX_EPOCHS;budget=C.PAIR_SECONDS;smokes={}
    try:
        C.MAX_EPOCHS=1;C.PAIR_SECONDS=1200
        for family in ('LSTM','TCN'):
            C.OUT=root/'smoke_native';native=T.pair(ctx,C.UNITS[0],family,models[family],chosen,dev)
            C.OUT=root/'smoke_checkpointed';base=copy.deepcopy(models[family])
            if fast and family=='TCN':FAST.install(base)
            candidate=pair(ctx,C.UNITS[0],family,base,chosen,dev,0.,None,fast)
            def matches(folder,info):
                if native['updates']!=info['updates'] or native['epochs']!=info['epochs']:return False
                for policy in C.TRAIN_POLICIES:
                    a=torch.load(root/'smoke_native/fits'/C.UNITS[0]/family/(policy+'.pt'),map_location='cpu',weights_only=True)
                    b=torch.load(folder/'fits'/C.UNITS[0]/family/(policy+'.pt'),map_location='cpu',weights_only=True)
                    if not all(torch.allclose(a[k],b[k],atol=3e-5,rtol=1e-4) for k in a):return False
                return True
            if not matches(root/'smoke_checkpointed',candidate):
                assert fast and family=='TCN','Original-arithmetic paired checkpoint smoke mismatch'
                fast=False;qualification['not_adopted_reason']='Complete paired smoke parameter comparison failed; original arithmetic fallback'
                C.OUT=root/'smoke_checkpointed_native_fallback'
                candidate=pair(ctx,C.UNITS[0],family,models[family],chosen,dev,0.,None,False)
                assert matches(C.OUT,candidate),'Original-arithmetic checkpointed smoke mismatch'
            smokes[family]={'matching_updates':native['updates'],'complete_epoch':1}
    finally:C.OUT=oldout;C.MAX_EPOCHS=epochs;C.PAIR_SECONDS=budget
    assert sources==C.sources()
    C.save(root/'qualification.json',{'all_pass':True,'adopt_TCN_linear':fast,'device':device,'qualification':qualification,'smokes':smokes,'sources':sources,
        'limits':'Actual TRAIN arithmetic/gradient/AdamW/CPU closed-loop probes and matching paired smoke; not a bitwise long-training-trajectory or predictive-performance equality guarantee.'})
    C.progress('stream_qualification_passed',TCN_linear=fast)
if __name__=='__main__':main()
