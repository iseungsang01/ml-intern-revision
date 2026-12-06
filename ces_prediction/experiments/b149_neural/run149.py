"""Queue and GPU training for fixed B149 neural arms."""
import os,sys,time,math,argparse,subprocess,concurrent.futures,traceback,copy
import common149 as C
A=C.A;O=C.O;np=C.np;torch=C.torch


def qualify(ctx,a,models):
    ss=ctx.prepared['train']['D10'];at=0;chosen=None
    for s in ss:
        n=len(s['gi'])
        if n>=170:chosen=(at,n);break
        at+=n
    assert chosen is not None;start,n=chosen;length=min(n,240);x=torch.from_numpy(a['X35'][start:start+length][None]).cuda();slow=torch.from_numpy(a['slow'][start:start+length][None]).cuda()
    records={}
    with torch.inference_mode():
        references={'tcn':models['neural_continue'].eval()(x,slow),'lstm':models['lstm_continue'].eval()(x,slow)}
        for name,m in models.items():
            m.eval();original=m(x,slow);reference=references['lstm' if name in C.LSTM_ARMS else 'tcn'];assert torch.equal(reference,original)
            short=m(x[:,:100],slow[:,:100]);assert torch.allclose(short,original[:,:100],atol=1e-4,rtol=1e-4)
            if name in C.TCN_ARMS:
                begin=160-126;window=m(x[:,begin:192],slow[:,begin:192])
                assert torch.allclose(window[:,126:],original[:,160:192],atol=1e-4,rtol=1e-4)
            else:
                left,state=m.stream(x[:,:128]);right,state=m.stream(x[:,128:],state)
                assert torch.allclose(torch.cat((left,right),1),original,atol=1e-4,rtol=1e-4)
            cpu=copy.deepcopy(m).cpu().eval();state=None;out=[]
            for j in range(length):
                p,state=cpu.step(x[:,j].cpu(),slow[:,j].cpu(),state);out.append(float(p[0]))
            assert np.allclose(np.array(out)*ctx.stats['ti_sd'],original.cpu().numpy()[0]*ctx.stats['ti_sd'],atol=.1,rtol=1e-5)
            records[name]={'rows':length,'initial_source_outputs_equal':True,'context_window_prefix_and_CPU_GPU_pass':True}
    data=C.device_data(a,ctx.stats,'cuda');x,s,y,mask,w=C.batch(data,a['windows'][:16]);probe=copy.deepcopy(models['neural_slow_branch']).train();opt=torch.optim.AdamW(probe.parameters(),lr=1e-5,weight_decay=1e-4)
    p=probe(x,s);loss=(p[mask]-y[mask]).square().mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True);opt.step()
    assert all(torch.isfinite(v).all() for v in probe.parameters());del probe,opt
    probe=copy.deepcopy(models['lstm_continue']).train();opt=torch.optim.AdamW(probe.parameters(),lr=1e-5,weight_decay=1e-4)
    p,_=probe.stream(x);loss=(p[mask]-y[mask]).square().mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True);opt.step();del probe,opt
    return records,data


def save_epoch(folder,models,opts,history,epoch,receipt,checkpoints):
    for name,m in models.items():
        assert all(torch.isfinite(p).all() for p in m.parameters())
        O.binary(folder/(name+'_resume.pt'),{'model':m.state_dict(),'optimizer':opts[name].state_dict(),'epoch':epoch+1,'sources':receipt,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
        if epoch+1 in C.CHECKPOINTS:
            key=name+'_e'+str(epoch+1);p=folder/(key+'.pt');O.binary(p,{k:v.detach().cpu() for k,v in m.state_dict().items()});checkpoints[key]=O.sha(p)


def train_lstm(unit,folder,a,data,models,opts,receipt,checkpoints,started):
    history=[];updates={n:0 for n in models};expected=int(a['eligible'].sum());segments=a['segments'];dev=data['x'].device
    for epoch in range(C.EPOCHS):
        lr=1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2
        for opt in opts.values():
            for group in opt.param_groups:group['lr']=lr
        order=np.random.default_rng([149,C.UNITS.index(unit),epoch,1]).permutation(len(segments));counts={n:0 for n in models};sse={n:0. for n in models};begin=time.monotonic()
        for bi,start in enumerate(range(0,len(order),16)):
            chosen=segments[order[start:start+16]];states={n:None for n in models}
            for offset in range(0,int(chosen[:,1].max()),128):
                width=min(128,int(chosen[:,1].max())-offset);pos=torch.arange(width,device=dev)[None]+offset
                idx=(torch.as_tensor(chosen[:,0],device=dev)[:,None]+pos).clamp_max(len(data['x'])-1)
                real=pos<torch.as_tensor(chosen[:,1],device=dev)[:,None];x=data['x'][idx]*real[...,None];y=data['y'][idx];mask=data['mask'][idx]&real;number=int(mask.sum())
                for name,m in models.items():
                    m.train();opts[name].zero_grad(set_to_none=True);pred,st=m.stream(x,states[name]);states[name]=tuple(v.detach() for v in st)
                    if number:
                        error=(pred[mask]-y[mask]).square()
                        if name=='lstm_balanced':error=error*data['weight'][idx][mask]
                        loss=error.sum()/number;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opts[name].step()
                        counts[name]+=number;updates[name]+=1;sse[name]+=float(error.detach().sum())
            if bi%20==0:C.status('lstm_training',unit,epoch=epoch+1,epochs=C.EPOCHS,batch=bi+1,batches=int(np.ceil(len(segments)/16)),seconds=time.monotonic()-started)
        assert all(v==expected for v in counts.values()) and len(set(updates.values()))==1
        record={'epoch':epoch+1,'lr':lr,'counts':counts,'updates':updates.copy(),'normalized_weighted_sse':sse,'seconds':time.monotonic()-begin};history.append(record)
        O.save(folder/'lstm_history.json',history);save_epoch(folder,models,opts,history,epoch,receipt,checkpoints)
        C.status('lstm_epoch_complete',unit,epoch=epoch+1,epochs=C.EPOCHS,epoch_seconds=record['seconds'],seconds=time.monotonic()-started)
    return history


def train(unit):
    C.pins();receipt=C.sources();assert O.load(C.OUT/'started.json')['sources']==receipt
    assert O.load(A.OUT/'complete.json')['all_pass'];torch.cuda.set_per_process_memory_fraction(.4);assert torch.cuda.is_available()
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('preparing',unit)
    ctx=O.D.Context();ctx.unit(unit);a=C.build(ctx,'train');expected=int(a['eligible'].sum())
    models={name:C.Model(unit,name,'cuda') for name in C.ARMS};proof,data=qualify(ctx,a,models)
    O.save(folder/'qualification.json',proof)
    O.save(folder/'input.json',{'prepared_sha256':ctx.prepared['artifact_sha256'],'TRAIN_rows':expected,'windows':len(a['windows']),'normalization':ctx.stats,'source_backbone':A.load_model(unit,'cpu')[1],'sources':receipt})
    opts={name:torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=1e-4) for name,m in models.items()}
    history=[];updates={name:0 for name in C.TCN_ARMS};started=time.monotonic();checkpoints={}
    for epoch in range(C.EPOCHS):
        lr=1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2
        for opt in opts.values():
            for group in opt.param_groups:group['lr']=lr
        order=np.random.default_rng([149,C.UNITS.index(unit),epoch]).permutation(len(a['windows']))
        counts={n:0 for n in C.TCN_ARMS};sse={n:0. for n in C.TCN_ARMS};epoch_start=time.monotonic()
        for batch_index,start in enumerate(range(0,len(order),16)):
            x,slow,y,mask,w=C.batch(data,a['windows'][order[start:start+16]]);number=int(mask.sum());assert number>0
            for name in C.TCN_ARMS:
                m=models[name]
                seed=149000+C.UNITS.index(unit)*10000+epoch*1000+batch_index;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                m.train();opts[name].zero_grad(set_to_none=True);pred=m(x,slow);error=(pred[mask]-y[mask]).square()
                if name=='neural_balanced':error=error*w[mask]
                loss=error.sum()/number;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opts[name].step()
                counts[name]+=number;updates[name]+=1;sse[name]+=float(error.detach().sum())
            if batch_index%20==0:C.status('neural_training',unit,epoch=epoch+1,epochs=C.EPOCHS,batch=batch_index+1,batches=int(np.ceil(len(order)/16)),seconds=time.monotonic()-started)
        assert all(v==expected for v in counts.values()) and len(set(updates.values()))==1
        record={'epoch':epoch+1,'lr':lr,'counts':counts,'updates':updates.copy(),'normalized_weighted_sse':sse,'seconds':time.monotonic()-epoch_start};history.append(record)
        O.save(folder/'history.json',history)
        save_epoch(folder,{n:models[n] for n in C.TCN_ARMS},opts,history,epoch,receipt,checkpoints)
        C.status('epoch_complete',unit,epoch=epoch+1,epochs=C.EPOCHS,epoch_seconds=record['seconds'],seconds=time.monotonic()-started)
    train_lstm(unit,folder,a,data,{n:models[n] for n in C.LSTM_ARMS},{n:opts[n] for n in C.LSTM_ARMS},receipt,checkpoints,started)
    files={}
    for name,m in models.items():
        path=folder/(name+'.pt');O.binary(path,{k:v.detach().cpu() for k,v in m.state_dict().items()});files[name]=O.sha(path)
    assert C.sources()==receipt
    O.save(folder/'fits_complete.json',{'all_pass':True,'sources':receipt,'models':files,'checkpoints':checkpoints,'history_sha256':O.sha(folder/'history.json'),'lstm_history_sha256':O.sha(folder/'lstm_history.json'),'input_sha256':O.sha(folder/'input.json'),'seconds':time.monotonic()-started,'peak_GPU_MiB':torch.cuda.max_memory_allocated()/2**20})
    C.status('fits_complete',unit,seconds=time.monotonic()-started)


def predict_segments(ctx,a,model,role='val'):
    out=[];at=0;proof=[];device=next(model.parameters()).device;model.eval()
    with torch.inference_mode():
        for s in ctx.prepared[role]['D10']:
            n=len(s['gi']);x=torch.from_numpy(a['X35'][at:at+n][None]).to(device);slow=torch.from_numpy(a['slow'][at:at+n][None]).to(device)
            value=model(x,slow)[0].cpu().numpy();out.append(value)
            if n>=170 and len(proof)<2:
                length=min(n,220);cpu=copy.deepcopy(model).cpu().eval();state=None;other=[]
                for j in range(length):
                    p,state=cpu.step(x[:,j].cpu(),slow[:,j].cpu(),state);other.append(float(p[0]))
                assert np.allclose(np.array(other)*ctx.stats['ti_sd'],value[:length]*ctx.stats['ti_sd'],atol=.1,rtol=1e-5)
                prefix=model(x[:,:100],slow[:,:100])[0].cpu().numpy();assert np.allclose(prefix,value[:100],atol=1e-4,rtol=1e-4)
                proof.append({'rows':length,'CPU_sequential_GPU_vector_max_eV':float(np.max(np.abs(np.array(other)-value[:length]))*ctx.stats['ti_sd'])})
            at+=n
    assert at==len(a['gi']) and len(proof)>=2
    return np.concatenate(out).astype(np.float64)*ctx.stats['ti_sd']+ctx.stats['ti_mu'],proof


def timing(ctx,a,models):
    records=[]
    for s in ctx.prepared['val']['D10']:
        tm=ctx.G['time'][s['gi']];records.extend((int(g),0. if j==0 else float(tm[j]-tm[j-1]),j==0) for j,g in enumerate(s['gi']))
        if len(records)>=1100:break
    assert len(records)>=1100;result={};mu=np.array(ctx.stats['fast_mu']);sd=np.array(ctx.stats['fast_sd'])
    with torch.inference_mode():
        for name,m in models.items():
            model=copy.deepcopy(m).cpu().eval();state=None;ema=None;times=[]
            for j,(g,dt,reset) in enumerate(records[:1100]):
                if reset:state=None;ema=None
                start=time.perf_counter_ns();f=((ctx.G['fast'][g].astype(np.float32)-mu)/sd).astype(np.float32);f=np.where(np.isfinite(f),f,0.)
                x=np.zeros((1,35),np.float32);x[0,:13]=f;x[0,15]=np.log1p(dt)
                slow=np.zeros((1,39),np.float32)
                if name=='neural_slow_branch':
                    if ema is None:ema=np.broadcast_to(f,(3,13)).copy().astype(np.float64)
                    else:
                        decay=np.exp(-dt/A.TAUS)[:,None];ema=decay*ema+(1-decay)*f
                    slow=ema.reshape(1,39).astype(np.float32)
                p,state=model.step(torch.from_numpy(x),torch.from_numpy(slow),state)
                elapsed=(time.perf_counter_ns()-start)/1e6;assert torch.isfinite(p).all()
                if j>=100:times.append(elapsed)
            result[name]={'p50_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'p99_ms':float(np.quantile(times,.99)),'max_ms':max(times),'queries':len(times),'threads':1,'excludes':'acquisition, transport, PCS'}
    return result


def evaluate():
    receipt=C.sources();ctx=O.D.Context();results={};artifacts={};latency={}
    assert all(O.load(C.OUT/u/'fits_complete.json')['all_pass'] for u in C.UNITS)
    torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        C.status('outer_prediction',unit);ctx.unit(unit);a=C.build(ctx,'val');refs,ref_receipt=A.C.references(unit,a);pred=dict(refs);models={};checks={};done=O.load(C.OUT/unit/'fits_complete.json')
        for key,h in done['checkpoints'].items():
            name,epoch=key.rsplit('_e',1);path=C.OUT/unit/(key+'.pt');assert O.sha(path)==h;m=C.Model(unit,name,'cuda');m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
            pred[key],checks[key]=predict_segments(ctx,a,m)
            if int(epoch)==C.EPOCHS:models[name]=m.cpu()
            del m;torch.cuda.empty_cache()
        path=C.OUT/unit/'VAL_predictions.npz';np.savez(path,**pred)
        meta=C.OUT/unit/'VAL_support.npz';np.savez(meta,**{k:a[k] for k in ('gi','y','eligible','groups','horizon')})
        artifacts[unit]={'prediction_sha256':O.sha(path),'support_sha256':O.sha(meta),'reference_receipts':ref_receipt,'prefix_checks':checks}
        C.status('paired_readout',unit);results.update(C.summarize(unit,a,pred));latency[unit]=timing(ctx,a,models)
    report={'batch':'B149','scope':'Exploratory zero-CES long TCN/LSTM continuation and matched causal slow-branch controls; original segments','designs':list(C.UNITS),'sources':receipt,'artifacts':artifacts,'results':results,'single_query_CPU_latency':latency,'limits':['Reused internal VAL; no untouched TEST.','Fixed64epoch trajectories and prespecified8/16/32/64checkpoints; not convergence or architecture-family ceiling.','TCN contextual windows versus stateful LSTM TBPTT differ; only within-family route controls have matched updates.','Intervals conditional on fitted checkpoints; no refit/selection/multiplicity uncertainty.','Original full segments, not demonstrated whole-shot/PCS continuity.','Consistency audits do not independently reimplement the full pretrained neural equations.']}
    O.save(C.OUT/'report.json',report)


def orchestrate():
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only';C.pins();receipt=C.sources();C.OUT.mkdir(exist_ok=False)
    C.status('waiting_for_B148');O.save(C.OUT/'queue_started.json',{'source_commit':os.environ['KSTAR_B149_COMMIT'],'sources':receipt,'started':time.time()})
    while not (A.OUT/'complete.json').exists():
        state=O.load(A.OUT/'status.json');assert state['phase']!='failed','B148 failed; no automatic continuation'
        time.sleep(10)
    assert O.load(A.OUT/'complete.json')['all_pass']
    O.save(C.OUT/'started.json',{'sources':receipt,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}});C.status('running',workers=2)
    def child(unit):
        folder=C.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:z=subprocess.run([sys.executable,str(__file__),'--unit',unit],cwd=C.ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=8*3600)
        if z.returncode:raise RuntimeError('B149 worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(C.UNITS),2):
            jobs=[pool.submit(child,u) for u in C.UNITS[start:start+2]]
            for job in jobs:job.result()
    C.status('all_fits_complete');evaluate();C.status('independent_verification')
    subprocess.run([sys.executable,str(C.HERE/'verify149.py')],cwd=C.ROOT,check=True,timeout=7200);C.status('verified_complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--unit',choices=C.UNITS);args=parser.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.unit:train(args.unit)
            else:orchestrate()
    except BaseException as exc:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',args.unit,error=str(exc),traceback=traceback.format_exc());raise
