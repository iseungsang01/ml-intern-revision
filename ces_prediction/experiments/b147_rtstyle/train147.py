"""Real-data Elice GPU fits; no outer VAL readout or selection."""
import argparse,time,traceback,math
import common147 as C
from model147 import RTstyle,numpy_forward
O=C.O;np=C.np;torch=C.torch


def status(folder,phase,**kw):
    O.save(folder/'progress.json',{'phase':phase,'updated':time.time(),**kw})


def initial(member,device):
    torch.manual_seed(14700+member);torch.cuda.manual_seed_all(14700+member)
    return RTstyle().to(device)


def prediction(model,x,batch=4096):
    model.eval()
    with torch.inference_mode():return torch.cat([model(x[j:j+batch]) for j in range(0,len(x),batch)])


def fit(folder,x,y,rows,index,member,epochs,cal=None):
    model=initial(member,x.device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    history=[];best=float('inf');chosen=0;waiting=0;stage='select' if cal is not None else 'refit'
    for epoch in range(epochs):
        model.train();total=0.;count=0;updates=0;started=time.monotonic()
        order=np.random.default_rng([147,index,member,epoch,0 if cal is not None else 1]).permutation(rows)
        for ids in C.batches(order):
            idx=torch.as_tensor(ids,device=x.device);opt.zero_grad(set_to_none=True)
            out=model(x[idx]);loss=(out-y[idx]).square().mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(ids);count+=len(ids);updates+=1
        assert count==len(rows) and all(torch.isfinite(p).all() for p in model.parameters())
        h={'epoch':epoch+1,'training_MSE':total/count,'rows':count,'updates':updates,'seconds':time.monotonic()-started}
        if cal is not None:
            ci=torch.as_tensor(cal,device=x.device);value=float((prediction(model,x[ci])-y[ci]).square().mean());assert math.isfinite(value)
            h['calibration_MSE']=value
            if value<best-1e-6:best=value;chosen=epoch+1;waiting=0
            else:waiting+=1
        history.append(h);status(folder,stage,member=member,epoch=epoch+1,max_epochs=epochs,selected_epoch=chosen,seconds=h['seconds'])
        O.save(folder/(f'member{member}_{stage}_history.json'),history)
        O.binary(folder/(f'member{member}_{stage}_checkpoint.pt'),{'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'seed':14700+member,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
        if cal is not None and waiting>=12:break
    return model,history,chosen


def numeric(model,x):
    model.eval();probe=x[:128]
    gpu=prediction(model,probe).cpu().numpy();model=model.cpu().eval();raw=probe.cpu().numpy()
    a=prediction(model,torch.from_numpy(raw)).numpy();b=numpy_forward(model,raw)
    assert np.allclose(gpu,a,atol=1e-4,rtol=1e-4) and np.allclose(a,b,atol=1e-4,rtol=1e-4)
    reverse=prediction(model,torch.from_numpy(raw[::-1].copy())).numpy()[::-1]
    single=prediction(model,torch.from_numpy(raw),batch=1).numpy()
    assert np.allclose(a,reverse,atol=1e-4,rtol=1e-4) and np.allclose(a,single,atol=1e-4,rtol=1e-4)
    # Row-local inference cannot receive target slots or any later row.
    prefix=prediction(model,torch.from_numpy(raw[:32])).numpy()
    shuffled=raw.copy();shuffled[32:]=raw[32:][::-1]
    other=prediction(model,torch.from_numpy(shuffled)).numpy()[:32]
    assert np.allclose(prefix,other,atol=1e-4,rtol=1e-4)
    return {'all_pass':True,'real_TRAIN_rows':len(raw),'numpy_max_normalized_difference':float(np.max(np.abs(a-b))),'CPU_GPU_max_normalized_difference':float(np.max(np.abs(a-gpu))),'batch_order_prefix_invariance':True}


def main(unit,smoke_only=False):
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only'
    C.pins();C.prerequisite();receipt=C.sources();assert receipt==O.load(C.OUT/'started.json')['sources']
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.45);device=torch.device('cuda')
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);status(folder,'preflight')
    ctx=O.D.Context();ctx.unit(unit);a=C.build(ctx,'train');valid=a['eligible'];gi=a['gi'][valid];row=ctx.lookup[gi]
    groups=ctx.R['clus'][row];cal,held=C.split(groups,O.UNITS.index(unit))
    x=torch.from_numpy(a['X'][valid]).to(device);y=torch.from_numpy(((a['y'][valid]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).astype(np.float32)).to(device)
    train_rows=np.flatnonzero(~cal);cal_rows=np.flatnonzero(cal);all_rows=np.arange(len(gi))
    assert len(train_rows)>1024 and len(cal_rows)>10
    O.save(folder/'input.json',{'unit':unit,'prepared_sha256':ctx.prepared['artifact_sha256'],'TRAIN_rows':len(gi),'fit_rows':len(train_rows),'calibration_rows':len(cal_rows),'held_clusters':held.tolist(),'normalization_files':ctx.stats['train_files'],'manifest':ctx.manifest,'outer_cluster_intersection':sorted(set(groups)&set(ctx.R['clus'][np.isin(ctx.R['fidx'],ctx.manifest['val'])])),'sources':receipt})
    np.savez_compressed(folder/'TRAIN_identity.npz',gi=gi,cluster=groups,calibration=cal)
    probe=initial(0,device);probe.train();opt=torch.optim.Adam(probe.parameters(),lr=1e-3)
    out=probe(x[:32]);loss=(out-y[:32]).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True);opt.step()
    smoke=numeric(probe,x);smoke['real_GPU_Adam_step']=True;O.save(folder/'smoke.json',smoke);del probe,opt
    if smoke_only:status(folder,'smoke_complete');return
    records=[]
    for member in range(10):
        selected,h,epoch=fit(folder,x,y,train_rows,O.UNITS.index(unit),member,100,cal_rows)
        assert epoch>0;del selected
        model,refit,_=fit(folder,x,y,all_rows,O.UNITS.index(unit),member,epoch)
        checks=numeric(model,x);path=folder/(f'member{member}.pt');O.binary(path,model.state_dict())
        record={'member':member,'seed':14700+member,'selected_epoch':epoch,'selection_epochs_run':len(h),'refit_epochs':len(refit),'model_sha256':O.sha(path),'checks':checks}
        records.append(record);O.save(folder/'members.json',records);del model;torch.cuda.empty_cache()
    assert C.sources()==receipt
    O.save(folder/'complete.json',{'all_pass':True,'members':records,'TRAIN_identity_sha256':O.sha(folder/'TRAIN_identity.npz'),'input_sha256':O.sha(folder/'input.json'),'sources':receipt})
    status(folder,'fits_complete',members=10)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',required=True,choices=O.UNITS);p.add_argument('--smoke-only',action='store_true');args=p.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):main(args.unit,args.smoke_only)
    except BaseException as exc:
        folder=C.OUT/args.unit;folder.mkdir(exist_ok=True,parents=True);status(folder,'failed',error=str(exc),traceback=traceback.format_exc());raise
