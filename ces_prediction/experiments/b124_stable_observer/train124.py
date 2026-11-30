"""Sufficient-learning, full-prefix GPU fits; no TEST construction."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import random
import time
import numpy as np
import torch
import common124 as C
import data124 as D
from models124 import Model,numpy_forward

MIN_EPOCHS,MAX_EPOCHS,FIT_SECONDS=100,1000,7200

def make(kind,meta,device):
    torch.manual_seed(C.SEED);torch.cuda.manual_seed_all(C.SEED)
    return Model(kind,meta['stats']['ti_mu'],meta['stats']['ti_sd']).to(device)

def qualification(data,meta):
    s=next(s for s in data['train']['D10'] if len(s['gi'])>=64 and s['mask'][:64].any())
    n=64;x=torch.tensor(s['x'][:n][None],device='cuda')
    mask=torch.tensor(s['mask'][:n][None],device='cuda');assert mask.any()
    receipts={}
    for kind in C.KINDS:
        model=make(kind,meta,'cuda');opt=torch.optim.AdamW(model.parameters(),lr=.001)
        # Ensure all recurrent weights affect the independent replay qualification.
        with torch.no_grad():model.readout[-1].weight.add_(.01)
        comp=model.forward_components(x);out=comp['prediction']
        target=torch.tensor(s['truth'][:n][None]/1000.,device='cuda')
        loss=(out[mask]-target[mask]).square().mean()
        # Same real prefix, separate scalar recurrence: verify block-scan gradients.
        M,tau=comp['M'],comp['tau'];states=[comp['U'][:,0]]
        for j in range(1,n):
            a=torch.exp(-torch.expm1(x[:,j,15])/tau[:,j-1])
            states.append(a*states[-1]+(1-a)*M[:,j-1])
        scalar=torch.stack(states,dim=1)
        if kind=='direct':scalar_prediction=M
        elif kind=='stable_instant':scalar_prediction=scalar
        else:scalar_prediction=M+(scalar-M)*(-torch.expm1(-.01/tau))*tau/.01
        scalar_loss=(scalar_prediction[mask]-target[mask]).square().mean()
        parameters=tuple(model.parameters())
        ga=torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=True)
        gb=torch.autograd.grad(scalar_loss,parameters,allow_unused=True,retain_graph=True)
        assert all((a is None and b is None) or (a is not None and b is not None and torch.allclose(a,b,atol=5e-5,rtol=2e-3)) for a,b in zip(ga,gb)),'Block/scalar gradient mismatch'
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step();model.eval()
        with torch.no_grad():
            full=model(x);state=None;seq=[]
            for j in range(n):
                p,state=model.forward_step(x[:,j],state);seq.append(p)
            sequential=torch.stack(seq,dim=1)
            assert torch.allclose(full,sequential,atol=3e-5,rtol=1e-4)
            cut=max(1,n//2);assert torch.allclose(full[:,:cut],model(x[:,:cut]),atol=3e-5,rtol=1e-4)
            assert (full>0).all()
            weights={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
            independent=numpy_forward(weights,x.cpu().numpy(),kind,meta['stats']['ti_mu'],meta['stats']['ti_sd'])
            assert np.allclose(full.cpu().numpy(),independent,atol=3e-5,rtol=1e-4),'Independent GRU/head mismatch'
            comp=model.forward_components(x)
            M,tau,U=comp['M'],comp['tau'],comp['U']
            assert (M>0).all() and (U>0).all() and (tau>=.01).all() and (tau<=1.).all()
            dt=torch.expm1(x[:,1:,15]);a=torch.exp(-dt/tau[:,:-1])
            assert torch.allclose(U[:,1:],a*U[:,:-1]+(1-a)*M[:,:-1],atol=3e-5,rtol=1e-4)
            if kind=='stable_exposure':
                expected=M+(U-M)*(-torch.expm1(-.01/tau))*tau/.01
                assert torch.allclose(full,expected,atol=3e-5,rtol=1e-4)
            checkpoint=model.state_dict();copy=make(kind,meta,'cuda');copy.load_state_dict(checkpoint);copy.eval()
            assert torch.equal(copy(x),full)
        receipts[kind]={'real_prefix_rows':n,'discarded_diagnostic_optimizer_steps':1,
            'finite_backward':True,'stream_prefix_and_reset':True,'independent_numpy_GRU':True,
            'positive_stable_left_hold_transition':True,'exposure_mean_formula':True,
            'independent_block_vs_scalar_gradients':True,
            'max_numpy_difference_keV':float(np.max(np.abs(full.cpu().numpy()-independent)))}
    return {'all_pass':True,'variants':receipts,'scientific_production_checkpoints_created':0}

@torch.no_grad()
def validate(model,data,refs,export=False):
    model.eval();metrics=[];arrays={k:[] for k in ('prediction','truth','rule','row_idx','cluster','gp_fair','gp_mixture')}
    for rid,rule in enumerate(C.RULES):
        ids=[];pred=[];truth=[];clusters=[]
        for b in D.batches(data[rule]):
            m=b['mask'].numpy();p=model(b['x'].cuda()).cpu().numpy()*1000.
            ids.extend(b['row_idx'][m]);pred.extend(p[m]);truth.extend(b['truth_eV'][m]);clusters.extend(b['cluster'][m])
        ids=np.asarray(ids);order=np.argsort(ids);ids=ids[order]
        assert np.array_equal(ids,refs[rule]['row_idx'])
        p=np.asarray(pred)[order];y=np.asarray(truth)[order];cl=np.asarray(clusters)[order]
        metrics.append(float(np.mean((p.astype('float64')-y)**2)))
        if export:
            vals={'prediction':p,'truth':y,'rule':np.full(len(ids),rid),'row_idx':ids,'cluster':cl,'gp_fair':refs[rule]['gp'],'gp_mixture':refs[rule]['gp_mixture']}
            for k,v in vals.items():arrays[k].append(v)
    return metrics,({k:np.concatenate(v) for k,v in arrays.items()} if export else None)

def run(unit,kind,qualify=False):
    C.configure(unit);sources=C.sources();data,refs,meta=D.build(unit)
    C.save(C.OUT/'data'/f'{unit}.json',meta)
    if qualify:
        C.save(C.OUT/'qualification.json',{'sources':sources,**qualification(data,meta)})
        return
    q=C.read(C.OUT/'qualification.json');assert q['all_pass'] and q['sources']==sources
    folder=C.folder(unit,kind);folder.mkdir(parents=True,exist_ok=False)
    C.save(folder/'config.json',{'unit':unit,'kind':kind,'seed':C.SEED,'data':meta,'sources':sources,
        'minimum_epochs':MIN_EPOCHS,'maximum_epochs':MAX_EPOCHS,'fit_seconds':FIT_SECONDS,
        'objective':'masked MSE normalized by TRAIN Ti standard deviation; positive CES report output',
        'scope':'Stable positive state / exposure-average ablation; no transport coefficient identification'})
    random.seed(C.SEED);np.random.seed(C.SEED)
    model=make(kind,meta,'cuda');opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=5,min_lr=1e-5)
    best,significant=float('inf'),float('inf');best_epoch,last,low=0,0,0;history=[];updates=0;converged=False
    start=time.monotonic();reason='epoch_safety_cap';sd=meta['stats']['ti_sd']/1000.
    for epoch in range(1,MAX_EPOCHS+1):
        segments,binding=D.epoch_segments(data['train'],unit,epoch);model.train();total=0.;count=0;interrupted=False
        lr=float(opt.param_groups[0]['lr'])
        for b in D.batches(segments,shuffle_seed=C.SEED*1000+epoch):
            if time.monotonic()-start>=FIT_SECONDS:interrupted=True;break
            mask=b['mask'].cuda()
            if not mask.any():continue
            opt.zero_grad(set_to_none=True);p=model(b['x'].cuda());e=(p[mask]-b['y'].cuda()[mask])/sd
            loss=e.square().mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            n=int(mask.sum());total+=float(e.detach().double().square().sum());count+=n;updates+=1
        if interrupted:reason='wall_safety_incomplete_epoch';break
        vals,_=validate(model,data['val'],refs);score=float(np.mean(vals));sched.step(score)
        if score<best:
            best,best_epoch=score,epoch;C.atomic_pt(folder/'best.pt',model.state_dict())
        if score<significant*.999:significant,last=score,epoch
        low=low+1 if lr<=1e-5 else 0
        h={'epoch':epoch,'updates':updates,'training_normalized_MSE':total/count,'train_count':count,
            'assignment_sha256':binding,'val_mse_by_rule_eV2':vals,'mean_val_mse_eV2':score,
            'lr_used':lr,'lr_next':float(opt.param_groups[0]['lr']),'low_lr_streak':low,
            'last_significant_epoch':last,'best_epoch':best_epoch,'elapsed_seconds':time.monotonic()-start}
        h['stop_check_elapsed_seconds']=time.monotonic()-start
        history.append(h);C.save(folder/'history.json',history)
        C.atomic_pt(folder/'latest.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),
            'history':history,'next_epoch':epoch+1,'validated':True,'sources':sources,
            'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_numpy':np.random.get_state(),
            'rng_python':random.getstate(),'significant_best':significant,'last_significant_epoch':last,
            'low_lr_streak':low,'best_epoch':best_epoch,'best_val_mse':best})
        C.event(unit=unit,kind=kind,phase='epoch_complete',**h)
        if epoch>=MIN_EPOCHS and low>=10 and epoch-last>=20 and h['stop_check_elapsed_seconds']<FIT_SECONDS:
            converged,reason=True,'registered_statistical_stop';break
        if h['stop_check_elapsed_seconds']>=FIT_SECONDS:reason='wall_safety_after_validation';break
    assert history
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda',weights_only=True))
    _,saved=validate(model,data['val'],refs,True);np.savez_compressed(folder/'validation.npz',**saved)
    C.save(folder/'complete.json',{'all_pass':True,'converged':converged,'stop':reason,'epochs':len(history),
        'best_epoch':best_epoch,'best_val_mse':best,'updates':updates,'seconds':time.monotonic()-start,'sources':sources,
        'files':{p.name:C.sha(p) for p in folder.iterdir() if p.is_file()}})
    assert C.sources()==sources

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--unit',required=True,choices=C.UNITS);a.add_argument('--kind',choices=C.KINDS,default='stable_exposure');a.add_argument('--qualify',action='store_true');v=a.parse_args();run(v.unit,v.kind,v.qualify)
