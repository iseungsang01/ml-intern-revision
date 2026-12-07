"""Matched real-data continuation; autonomous feedback never consumes CES."""
import argparse,math,time,traceback,copy
import common153 as C
O=C.O;np=C.np;torch=C.torch

def qualify(unit,a,models):
    candidates=[(int(s),int(n)) for s,n in a['segments'] if n>=64];assert candidates;s,n=candidates[0];n=min(n,160);proof={}
    for arm,model in models.items():
        short={**a,'X35':a['X35'][s:s+n],'mc':a['mc'][s:s+n],'gi':a['gi'][s:s+n],'segments':np.array([[0,n]])}
        gpu=C.predict(model,short,arm);cpu=C.predict(copy.deepcopy(model).cpu(),short,arm,device='cpu');prefix={**short,'X35':short['X35'][:32],'mc':short['mc'][:32],'gi':short['gi'][:32],'segments':np.array([[0,32]])}
        small=C.predict(model,prefix,arm)
        assert np.allclose(gpu,cpu,atol=1e-4,rtol=1e-4) and np.allclose(gpu[:32],small,atol=1e-4,rtol=1e-4)
        # Alternate serial step implementation also checks the vectorized path.
        serial=[];state=None;previous=torch.zeros(1)
        with torch.inference_mode():
            m=copy.deepcopy(model).cpu().eval()
            for j in range(n):
                x=C.inputs(torch.from_numpy(short['X35'][j:j+1]),torch.from_numpy(short['mc'][j:j+1]),arm,previous)
                p,state=m.forward_step(x,None if arm=='snapshot_BE' else state);previous=p[:,0];serial.append(float(previous[0]))
        assert np.allclose(serial,gpu,atol=1e-4,rtol=1e-4)
        proof[arm]={'rows':n,'CPU_GPU_serial_vector_prefix':True,'max_normalized_difference':float(np.max(np.abs(gpu-cpu)))}
    return proof

def fit(unit):
    C.pins();receipt=C.sources();assert O.load(C.OUT/'started.json')['sources']==receipt;assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('preparing',unit);ctx=O.D.Context();ctx.unit(unit);a,mcstats,mcfiles=C.build(ctx,'train');available=any(s['enabled'] for s in mcstats)
    arms=[name for name in C.ARMS if name!='history_BEMC' or available];models={name:C.load(unit,name,'cuda')[0] for name in arms};source=C.P.backbone(unit)[1];proof=qualify(unit,a,models)
    data=C.P.N.device_data(a,ctx.stats,'cuda');data['mc']=torch.from_numpy(a['mc']).cuda();expected=int(a['eligible'].sum());opts={name:torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=1e-4) for name,m in models.items()}
    history=[];updates={n:0 for n in arms};checkpoints={};begun=time.monotonic()
    for epoch in range(C.EPOCHS):
        lr=1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2
        for opt in opts.values():
            for group in opt.param_groups:group['lr']=lr
        order=np.random.default_rng([153,C.UNITS.index(unit),epoch]).permutation(len(a['segments']));counts={n:0 for n in arms};sse={n:0. for n in arms};started=time.monotonic()
        for bi,start in enumerate(range(0,len(order),16)):
            selected=a['segments'][order[start:start+16]];length=int(selected[:,1].max());states={n:None for n in arms};previous={n:torch.zeros(len(selected),device='cuda') for n in arms}
            starts=torch.as_tensor(selected[:,0],device='cuda')[:,None];lengths=torch.as_tensor(selected[:,1],device='cuda')[:,None]
            for offset in range(0,length,32):
                pos=torch.arange(offset,min(length,offset+32),device='cuda')[None];idx=(starts+pos).clamp_max(len(a['gi'])-1);real=pos<lengths;mask=data['mask'][idx]&real;number=int(mask.sum())
                for name,m in models.items():
                    seed=153000+C.UNITS.index(unit)*10000+epoch*1000+bi*31+offset;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    m.train();opts[name].zero_grad(set_to_none=True);values=[]
                    for j in range(idx.shape[1]):
                        q=idx[:,j];x=C.inputs(data['x'][q],data['mc'][q],name,previous[name]);pred,state=m.forward_step(x,None if name=='snapshot_BE' else states[name]);states[name]=state;previous[name]=pred[:,0].detach();values.append(pred[:,0])
                    pred=torch.stack(values,1);assert torch.isfinite(pred).all();states[name]=C.detach(states[name])
                    if number:
                        error=(pred[mask]-data['y'][idx][mask]).square();loss=error.mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opts[name].step();updates[name]+=1;counts[name]+=number;sse[name]+=float(error.detach().sum())
            if bi%10==0:C.status('stream_training',unit,epoch=epoch+1,epochs=C.EPOCHS,batch=bi+1,batches=int(np.ceil(len(order)/16)),seconds=time.monotonic()-begun)
        assert all(v==expected for v in counts.values()) and len(set(updates.values()))==1
        record={'epoch':epoch+1,'lr':lr,'counts':counts,'updates':updates.copy(),'normalized_SSE':sse,'seconds':time.monotonic()-started};history.append(record);O.save(folder/'history.json',history)
        for name,m in models.items():
            assert all(torch.isfinite(v).all() for v in m.parameters());O.binary(folder/(name+'_resume.pt'),{'model':m.state_dict(),'optimizer':opts[name].state_dict(),'epoch':epoch+1,'sources':receipt,'history':history,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
            if epoch+1 in C.CHECKPOINTS:
                key=name+'_e'+str(epoch+1);path=folder/(key+'.pt');O.binary(path,{k:v.detach().cpu() for k,v in m.state_dict().items()});checkpoints[key]=O.sha(path)
        C.status('epoch_complete',unit,epoch=epoch+1,epochs=C.EPOCHS,epoch_seconds=record['seconds'],seconds=time.monotonic()-begun)
    np.savez(folder/'TRAIN_identity.npz',gi=a['gi'][a['eligible']],groups=a['groups'][a['eligible']])
    O.save(folder/'input.json',{'sources':receipt,'backbone':source,'TRAIN_rows':expected,'prepared_sha256':ctx.prepared['artifact_sha256'],'normalization':ctx.stats,'Mirnov_stats':mcstats,'Mirnov_files':mcfiles,'arms':arms,'NOT_RUN':{} if available else {'history_BEMC':'No eligible nonconstant TRAIN Mirnov channel'},'qualification':proof})
    O.save(folder/'fits_complete.json',{'all_pass':True,'sources':receipt,'checkpoints':checkpoints,'input_sha256':O.sha(folder/'input.json'),'history_sha256':O.sha(folder/'history.json'),'identity_sha256':O.sha(folder/'TRAIN_identity.npz'),'seconds':time.monotonic()-begun});C.status('fits_complete',unit)

def decomposition(unit,a,pred,independent=False):
    out={};take=a['eligible'];groups=a['groups'][take];unique,ids=np.unique(groups,return_inverse=True);counts=np.bincount(ids)
    for name,p in pred.items():
        e=p[take]-a['y'][take];sums=np.zeros(len(unique));np.add.at(sums,ids,e);bias=sums/counts
        squared=(e-bias[ids])**2;level=bias[ids]**2;total=e**2
        assert np.isclose(total.mean(),level.mean()+squared.mean(),atol=1e-6,rtol=1e-10)
        key=unit+'|'+name;out[key]=C.P.summarize_rows(key,groups,{'MSE_eV2':total,'discharge_bias_squared_eV2':level,'centered_residual_eV2':squared},seed=153,independent=independent)
    return out

def evaluate():
    C.pins();receipt=C.sources();ctx=O.D.Context();results={};artifacts={};parts={};torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        folder=C.OUT/unit;info=O.load(folder/'input.json');done=O.load(folder/'fits_complete.json');ctx.unit(unit);a,_,mcfiles=C.build(ctx,'val',info['Mirnov_stats']);pred={};source_arrays={}
        parent=C.P.P.OUT/unit/'VAL_ZERO.npz';assert O.sha(parent)==O.load(C.P.P.OUT/'report.json')['artifacts'][unit]['ZERO']['sha256'];prior=dict(np.load(parent));assert np.array_equal(prior['gi'],a['gi']) and np.array_equal(prior['eligible'],a['eligible'])
        for name in ('TCN','LSTM','Mixer',*C.P.P.NAMES):pred['B151_'+name]=prior[name]
        for delay in C.DELAYS:
            suffix='_d'+str(round(delay*1000));x,mc,source=C.delayed(a,ctx,delay);source_arrays[suffix]=source
            for key,h in done['checkpoints'].items():
                C.status('outer_prediction',unit,model=key,delay_ms=round(delay*1000));path=folder/(key+'.pt');assert O.sha(path)==h;arm=key.rsplit('_e',1)[0];m=C.load(unit,arm,'cuda')[0];m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                pred[key+suffix]=C.predict(m,a,arm,x,mc)*ctx.stats['ti_sd']+ctx.stats['ti_mu'];del m
        pairs=[]
        for epoch in C.CHECKPOINTS:
            for delay in C.DELAYS:
                suffix='_e'+str(epoch)+'_d'+str(round(delay*1000));ref='history_BE'+suffix
                pairs.extend((name+suffix,ref) for name in info['arms'] if name!='history_BE')
                if delay:pairs.append((ref,'history_BE_e'+str(epoch)+'_d0'))
                else:pairs.extend((ref,'B151_'+name) for name in ('TCN','LSTM','Mixer',*C.P.P.NAMES))
        pairs.extend((name+'_e16_d0',name+'_e8_d0') for name in info['arms'])
        C.status('paired_readout',unit);results.update(C.P.S.summarize(unit,a,pred,pairs,seed=153));parts.update(decomposition(unit,a,pred))
        np.savez(folder/'VAL_predictions.npz',**pred);np.savez(folder/'VAL_support.npz',**{k:a[k] for k in ('gi','y','eligible','groups','horizon')});np.savez(folder/'VAL_sensor_sources.npz',**source_arrays);O.save(folder/'VAL_Mirnov_files.json',mcfiles)
        artifacts[unit]={'prediction_sha256':O.sha(folder/'VAL_predictions.npz'),'support_sha256':O.sha(folder/'VAL_support.npz'),'sensor_sources_sha256':O.sha(folder/'VAL_sensor_sources.npz'),'Mirnov_sha256':O.sha(folder/'VAL_Mirnov_files.json'),'B151_ZERO_sha256':O.sha(parent)}
    O.save(C.OUT/'report.json',{'batch':'B153','sources':receipt,'designs':list(C.UNITS),'artifacts':artifacts,'results':results,'descriptive_decomposition':parts,'limits':['No actual CES at initialization or later; feedback is the previous own normalized prediction, initialized to TRAIN mean.','Original segments, not established whole-shot continuity.','Stream continuation16epochs from one sensor-only pretrained TCN; sensor removal adaptations have unequal pretraining input exposure. Not family ceilings.','TBPTT32 with detached previous-temperature feedback and detached hidden state at chunk boundaries; not full-horizon backpropagation.','Optional Mirnov missingness handled from TRAIN only, flagged; absent/constant channels yield NOT RUN.','Delay stress uses retained causal past sensor samples, TRAIN-mean fill before first delayed source. Delay definitions assume recorded timestamps.','Discharge-bias decomposition uses labels only in descriptive scoring, never in prediction; not physical slow/fast temperature separation.','Reused exploratory VAL; conditional cluster intervals omit refitting/model selection/multiplicity.','No inference-speed benchmark requested; runtime estimate is not measured speed or PCS validation.']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',choices=C.UNITS);args=p.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.unit:fit(args.unit)
            else:C.P.queue(153,C,fit,evaluate,C.P.OUT,36*3600)
    except BaseException as e:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',args.unit,error=str(e),traceback=traceback.format_exc());raise
