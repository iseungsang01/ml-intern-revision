"""Queued real-data TSMixer adaptation, 128 epochs and fixed readouts."""
import argparse,copy,os,sys,time,math,subprocess,concurrent.futures,traceback
import common150 as C
O=C.O;np=C.np;torch=C.torch


def numeric(model,raw):
    model.eval()
    with torch.inference_mode():
        gpu=model(torch.from_numpy(raw).cuda()).cpu().numpy();cpu=copy.deepcopy(model).cpu().eval()
        serial=np.array([float(cpu(torch.from_numpy(x[None]))[0]) for x in raw]);independent=C.numpy_forward(cpu,raw)
        reverse=cpu(torch.from_numpy(raw[::-1].copy())).numpy()[::-1]
    assert np.allclose(gpu,serial,atol=1e-4,rtol=1e-4) and np.allclose(gpu,independent,atol=1e-4,rtol=1e-4)
    assert np.allclose(serial,reverse,atol=1e-4,rtol=1e-4)
    return {'all_pass':True,'real_TRAIN_windows':len(raw),'CPU_GPU_max_normalized':float(np.max(np.abs(gpu-serial))),'NumPy_max_normalized':float(np.max(np.abs(gpu-independent)))}


def train(unit):
    C.pins();receipt=C.sources();assert receipt==O.load(C.OUT/'started.json')['sources'];assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('preparing',unit)
    ctx=O.D.Context();ctx.unit(unit);a=C.build(ctx,'train');eligible=np.flatnonzero(a['eligible']);assert len(eligible)>256
    x=torch.from_numpy(a['X']).cuda();starts=torch.from_numpy(a['start']).cuda();y=torch.from_numpy(((a['y'][eligible]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).astype(np.float32)).cuda()
    labels=torch.zeros(len(a['gi']),device='cuda');labels[torch.as_tensor(eligible,device='cuda')]=y
    probe_ids=eligible[np.linspace(0,len(eligible)-1,16,dtype=int)];raw=C.windows(a['X'],a['start'],probe_ids)
    packed=C.windows(x,starts,probe_ids).cpu().numpy();assert np.array_equal(raw,packed)
    for j,q in enumerate(probe_ids):
        begin=max(int(a['start'][q]),int(q)-126);real=a['X'][begin:q+1]
        assert np.array_equal(raw[j,-len(real):,:14],real) and (raw[j,-len(real):,14]==1).all()
        assert (raw[j,:127-len(real)]==0).all()
    model=C.Mixer(unit).cuda();proof=numeric(model,raw);probe=copy.deepcopy(model).train();opt=torch.optim.AdamW(probe.parameters(),lr=1e-3,weight_decay=1e-4)
    loss=(probe(torch.from_numpy(raw).cuda())-labels[torch.as_tensor(probe_ids,device='cuda')]).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True);opt.step();del probe,opt
    O.save(folder/'qualification.json',proof);np.savez(folder/'TRAIN_identity.npz',gi=a['gi'][eligible],groups=a['groups'][eligible])
    O.save(folder/'input.json',{'TRAIN_rows':len(eligible),'prepared_sha256':ctx.prepared['artifact_sha256'],'normalization':ctx.stats,'sources':receipt,'identity_sha256':O.sha(folder/'TRAIN_identity.npz')})
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);history=[];checkpoints={};begun=time.monotonic();updates=0
    for epoch in range(C.EPOCHS):
        lr=1e-5+(1e-3-1e-5)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2
        for group in opt.param_groups:group['lr']=lr
        order=np.random.default_rng([150,C.UNITS.index(unit),epoch]).permutation(eligible);count=0;sse=0.;started=time.monotonic();model.train()
        for bi,start in enumerate(range(0,len(order),256)):
            ids=order[start:start+256];torch.manual_seed(150000+C.UNITS.index(unit)*10000+epoch*1000+bi);torch.cuda.manual_seed_all(150000+C.UNITS.index(unit)*10000+epoch*1000+bi)
            batch=C.windows(x,starts,ids);opt.zero_grad(set_to_none=True);out=model(batch);error=(out-labels[torch.as_tensor(ids,device='cuda')]).square();loss=error.mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates+=1;count+=len(ids);sse+=float(error.detach().sum())
            if bi%50==0:C.status('training',unit,epoch=epoch+1,epochs=C.EPOCHS,batch=bi+1,batches=int(np.ceil(len(order)/256)),seconds=time.monotonic()-begun)
        assert count==len(eligible) and all(torch.isfinite(p).all() for p in model.parameters())
        h={'epoch':epoch+1,'rows':count,'updates':updates,'normalized_MSE':sse/count,'lr':lr,'seconds':time.monotonic()-started};history.append(h);O.save(folder/'history.json',history)
        O.binary(folder/'resume.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'sources':receipt})
        if epoch+1 in C.CHECKPOINTS:
            key='Mixer_e'+str(epoch+1);path=folder/(key+'.pt');O.binary(path,{k:v.detach().cpu() for k,v in model.state_dict().items()});checkpoints[key]=O.sha(path)
        C.status('epoch_complete',unit,epoch=epoch+1,epochs=C.EPOCHS,epoch_seconds=h['seconds'],seconds=time.monotonic()-begun)
    O.save(folder/'fits_complete.json',{'all_pass':True,'sources':receipt,'checkpoints':checkpoints,'input_sha256':O.sha(folder/'input.json'),'history_sha256':O.sha(folder/'history.json'),'seconds':time.monotonic()-begun,'peak_GPU_MiB':torch.cuda.max_memory_allocated()/2**20});C.status('fits_complete',unit)


def latency(ctx,unit,model):
    times=[];raw=ctx.G['fast'];mu=np.array(ctx.stats['fast_mu']);sd=np.array(ctx.stats['fast_sd']);count=0;model=model.cpu().eval()
    with torch.inference_mode():
        for s in ctx.prepared['val']['D10']:
            buffer=np.zeros((127,15),np.float32);tm=ctx.G['time'][s['gi']]
            for j,g in enumerate(s['gi']):
                begin=time.perf_counter_ns();f=((raw[g].astype(np.float32)-mu)/sd).astype(np.float32);f=np.where(np.isfinite(f),f,0.)
                buffer[:-1]=buffer[1:];buffer[-1,:13]=f;buffer[-1,13]=np.log1p(0. if j==0 else float(tm[j]-tm[j-1]));buffer[-1,14]=1
                out=model(torch.from_numpy(buffer[None]));elapsed=(time.perf_counter_ns()-begin)/1e6;assert torch.isfinite(out).all()
                if count>=100:times.append(elapsed)
                count+=1
                if count==1100:return {'p50_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'p99_ms':float(np.quantile(times,.99)),'max_ms':max(times),'queries':len(times),'threads':1,'excludes':'acquisition, transport, PCS'}
    raise RuntimeError('Insufficient real timing queries')


def evaluate():
    receipt=C.sources();ctx=O.D.Context();results={};artifacts={};timings={}
    assert all(O.load(C.OUT/u/'fits_complete.json')['all_pass'] for u in C.UNITS);torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        C.status('outer_prediction',unit);ctx.unit(unit);a=C.build(ctx,'val');refs,ref_receipt=C.P.A.C.references(unit,a);pred=dict(refs)
        prior_folder=C.P.OUT/unit;prior_art=O.load(C.P.OUT/'report.json')['artifacts'][unit]
        assert O.sha(prior_folder/'VAL_predictions.npz')==prior_art['prediction_sha256'];old=dict(np.load(prior_folder/'VAL_predictions.npz'));support=dict(np.load(prior_folder/'VAL_support.npz'))
        for k in ('gi','eligible','horizon','groups'):assert np.array_equal(a[k],support[k])
        for arm in C.P.ARMS:pred['B149_'+arm]=old[arm+'_e64']
        x=torch.from_numpy(a['X']).cuda();starts=torch.from_numpy(a['start']).cuda();done=O.load(C.OUT/unit/'fits_complete.json')
        for key,h in done['checkpoints'].items():
            path=C.OUT/unit/(key+'.pt');assert O.sha(path)==h;model=C.Mixer(unit).cuda();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval();values=[]
            with torch.inference_mode():
                for start in range(0,len(a['gi']),512):values.append(model(C.windows(x,starts,np.arange(start,min(len(a['gi']),start+512)))).cpu().numpy())
            pred[key]=np.concatenate(values).astype(np.float64)*ctx.stats['ti_sd']+ctx.stats['ti_mu']
            if key=='Mixer_e128':timings[unit]=latency(ctx,unit,model)
            del model
        folder=C.OUT/unit;np.savez(folder/'VAL_predictions.npz',**pred);np.savez(folder/'VAL_support.npz',**{k:a[k] for k in ('gi','y','eligible','groups','horizon')})
        artifacts[unit]={'prediction_sha256':O.sha(folder/'VAL_predictions.npz'),'support_sha256':O.sha(folder/'VAL_support.npz'),'reference_receipts':ref_receipt,'B149_prediction_sha256':prior_art['prediction_sha256']}
        candidates=['Mixer_e'+str(e) for e in C.CHECKPOINTS];pairs=[(name,ref) for name in candidates for ref in refs]+[(name,'B149_'+arm) for name in candidates for arm in C.P.ARMS]+[('Mixer_e128','Mixer_e16'),('Mixer_e128','Mixer_e64')]
        C.status('paired_readout',unit);results.update(C.summarize(unit,a,pred,pairs))
    O.save(C.OUT/'report.json',{'batch':'B150','scope':'Exploratory zero-CES TSMixer-style adaptation, scratch training128epochs, fixed checkpoints; same original segments','sources':receipt,'designs':list(C.UNITS),'artifacts':artifacts,'results':results,'single_query_CPU_latency':timings,'limits':['Different pretraining/optimization budgets from TCN/LSTM; not a mechanism-isolating comparison.','Internal VAL reused; no untouched TEST or whole-shot/PCS validation.','Conditional bootstrap intervals omit fitting/selection/multiplicity uncertainty.','Not original TSMixer forecasting reproduction; scalar Ti target and only causal sensor covariates.']})


def orchestrate():
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only';C.pins();receipt=C.sources();C.OUT.mkdir(exist_ok=False);C.status('waiting_for_B149')
    O.save(C.OUT/'queue_started.json',{'sources':receipt,'started':time.time(),'source_commit':os.environ['KSTAR_B150_COMMIT']})
    while not (C.P.OUT/'complete.json').exists():
        assert O.load(C.P.OUT/'status.json')['phase']!='failed','B149 failed; no automatic continuation';time.sleep(10)
    assert O.load(C.P.OUT/'complete.json')['all_pass'];O.save(C.OUT/'started.json',{'sources':receipt,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}});C.status('running',workers=2)
    def child(unit):
        folder=C.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:z=subprocess.run([sys.executable,str(__file__),'--unit',unit],cwd=C.ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=8*3600)
        if z.returncode:raise RuntimeError('B150 worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(C.UNITS),2):
            jobs=[pool.submit(child,u) for u in C.UNITS[start:start+2]]
            for job in jobs:job.result()
    evaluate();C.status('independent_verification');subprocess.run([sys.executable,str(C.HERE/'verify150.py')],cwd=C.ROOT,check=True,timeout=4*3600);C.status('verified_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',choices=C.UNITS);a=p.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if a.unit:train(a.unit)
            else:orchestrate()
    except BaseException as e:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',a.unit,error=str(e),traceback=traceback.format_exc());raise
