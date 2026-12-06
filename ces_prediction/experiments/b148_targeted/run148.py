"""Elice-only orchestration and GPU frozen-feature/ridge experiments."""
import argparse,os,sys,time,traceback,subprocess,json,concurrent.futures
import common148 as C
O=C.O;np=C.np;torch=C.torch


def diagnose(ctx,unit):
    a=C.C.build(ctx,'val');refs,receipt=C.C.references(unit,a);records=[]
    shot=ctx.G['fidx'][a['gi']]
    for model in ('TCN_extended','LSTM_extended','LSTM_B134','fast_HGB'):
        if model not in refs:continue
        for key,(lo,hi) in C.BINS.items():
            mask=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi)
            for f in np.unique(shot[mask]):
                take=mask&(shot==f);err=refs[model][take]-a['y'][take]
                bias=float(err.mean());mse=float((err**2).mean());centered=float(((err-bias)**2).mean())
                assert np.isclose(mse,bias*bias+centered,rtol=1e-12,atol=1e-6)
                clusters=np.unique(ctx.R['clus'][ctx.lookup[a['gi'][take]]]).tolist()
                records.append({'model':model,'bin':key,'anonymous_file_index':int(f),'resampling_clusters':clusters,'rows':int(take.sum()),'RMSE_eV':float(np.sqrt(mse)),'bias_eV':bias,'centered_error_variance_eV2':centered,'bias_squared_fraction':bias*bias/mse if mse else 0.})
    O.save(C.OUT/unit/'diagnosis.json',{'scope':'descriptive per-discharge error identity, not physical decomposition or corrected estimator','records':records,'reference_receipts':receipt})


def fit_unit(unit):
    C.pins();receipt=C.sources();assert receipt==O.load(C.OUT/'started.json')['sources']
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('input_checks',unit)
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4);device=torch.device('cuda')
    ctx=O.D.Context();ctx.unit(unit);diagnose(ctx,unit)
    model,backbone=C.load_model(unit,device);a,proof=C.feature_set(ctx,'train',model,device)
    valid=a['eligible'];a={k:v[valid] for k,v in a.items()};assert np.isfinite(a['y']).all()
    cal=C.calibration(a['groups'],unit);fit=~cal;y=(a['y']-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];target=y-a['base']
    assert not set(ctx.manifest['train'])&set(ctx.manifest['val'])
    np.savez(folder/'TRAIN_features.npz',**a,calibration=cal)
    O.save(folder/'input.json',{'unit':unit,'prepared_sha256':ctx.prepared['artifact_sha256'],'backbone':backbone,'TRAIN_rows':len(y),'inner_fit_rows':int(fit.sum()),'calibration_rows':int(cal.sum()),'normalization':ctx.stats,'manifest':ctx.manifest,'qualification':proof,'sources':receipt})
    records={};cal_scores={'TCN_current':float(np.mean(target[cal]**2))};started=time.monotonic()
    for arm in C.ARMS:
        C.status('fit_readout',unit,arm=arm,elapsed_seconds=time.monotonic()-started)
        x=C.features(a,arm);response=target if arm.startswith('TCN_') else y;balanced=arm=='TCN_balanced';scores=[]
        grid=(0.,) if arm=='TCN_offset' else C.ALPHAS
        for alpha in grid:
            m=C.ridge(x[fit],response[fit],a['groups'][fit],alpha,balanced,device)
            independent=C.ridge(x[fit],response[fit],a['groups'][fit],alpha,balanced,numpy=True)
            assert np.allclose(m['beta'],independent['beta'],atol=1e-8,rtol=1e-7)
            estimate=C.apply(x[cal],m);other=C.apply(x[cal],independent)
            assert np.allclose(estimate,other,atol=1e-8,rtol=1e-7)
            scores.append({'alpha':alpha,'calibration_MSE':float(np.mean((estimate-response[cal])**2))})
        chosen=min(scores,key=lambda z:(z['calibration_MSE'],z['alpha']))
        final=C.ridge(x,response,a['groups'],chosen['alpha'],balanced,device)
        independent=C.ridge(x,response,a['groups'],chosen['alpha'],balanced,numpy=True)
        assert np.allclose(final['beta'],independent['beta'],atol=1e-8,rtol=1e-7)
        path=folder/(arm+'.npz');np.savez(path,**final)
        records[arm]={'features':x.shape[1],'selection':scores,'selected_alpha':chosen['alpha'],'model_sha256':O.sha(path),'CPU_GPU_coefficients_agree':True}
        if arm in C.CHOICES:cal_scores[arm]=chosen['calibration_MSE']
    selected=min(C.CHOICES,key=lambda k:(cal_scores[k],C.CHOICES.index(k)))
    O.save(folder/'fits_complete.json',{'all_pass':True,'models':records,'TRAIN_selected':selected,'calibration_scores':cal_scores,'sources':receipt,'TRAIN_features_sha256':O.sha(folder/'TRAIN_features.npz'),'input_sha256':O.sha(folder/'input.json'),'seconds':time.monotonic()-started,'peak_GPU_MiB':torch.cuda.max_memory_allocated()/2**20})
    C.status('fits_complete',unit,TRAIN_selected=selected,seconds=time.monotonic()-started)


def load_readouts(unit):
    done=O.load(C.OUT/unit/'fits_complete.json');result={}
    for arm,record in done['models'].items():
        path=C.OUT/unit/(arm+'.npz');assert O.sha(path)==record['model_sha256']
        with np.load(path) as z:result[arm]={k:z[k] for k in z.files}
    return done,result


def predict(a,readouts,mu,sd,selected):
    pred={'TCN_current':a['base'].astype(np.float64)*sd+mu}
    for arm,readout in readouts.items():
        value=C.apply(C.features(a,arm),readout)
        if arm.startswith('TCN_'):value=value+a['base']
        pred[arm]=value*sd+mu
    pred['TRAIN_selected']=pred[selected].copy();return pred


def latency(ctx,unit,readouts,selected):
    model,_=C.load_model(unit,'cpu');records=[]
    for s in ctx.prepared['val']['D10']:
        tm=ctx.G['time'][s['gi']]
        records.extend((int(g),0. if j==0 else float(tm[j]-tm[j-1]),j==0) for j,g in enumerate(s['gi']))
        if len(records)>=1100:break
    assert len(records)>=1100
    result={};raw=ctx.G['fast'];mu=np.array(ctx.stats['fast_mu']);sd=np.array(ctx.stats['fast_sd'])
    for name in C.CHOICES:
        state=None;slow=None;times=[]
        with torch.inference_mode():
            for j,(g,dt,reset) in enumerate(records[:1100]):
                if reset:state=None;slow=None
                started=time.perf_counter_ns();fast=((raw[g].astype(np.float32)-mu)/sd).astype(np.float32)
                fast=np.where(np.isfinite(fast),fast,0.);x=np.zeros((1,35),np.float32);x[0,:13]=fast;x[0,15]=np.log1p(dt)
                h=torch.nn.functional.gelu(model.stem(torch.from_numpy(x)));new=[]
                if state is None:state=[None]*len(model.blocks)
                for block,old in zip(model.blocks,state):h,cache=block.step(h,old);new.append(cache)
                state=new;hidden=model.heads.norm(h).numpy();base=model.heads.head_F(torch.from_numpy(hidden)).numpy().reshape(-1)
                if name=='TCN_slow':
                    if slow is None:slow=np.broadcast_to(fast,(3,13)).copy().astype(np.float64)
                    else:
                        decay=np.exp(-dt/C.TAUS)[:,None];slow=decay*slow+(1-decay)*fast
                if name=='TCN_current':value=base[0]
                else:
                    a={'X':np.r_[fast,np.float32(np.log1p(dt))][None],'hidden':hidden,'base':base,'slow':np.zeros((1,39)) if slow is None else slow.reshape(1,39)}
                    value=base[0]+C.apply(C.features(a,name),readouts[name])[0]
                elapsed=(time.perf_counter_ns()-started)/1e6;assert np.isfinite(value)
                if j>=100:times.append(elapsed)
        result[name]={'p50_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'p99_ms':float(np.quantile(times,.99)),'max_ms':max(times),'queries':len(times),'threads':1,'excludes':'acquisition, transport, PCS'}
    result['TRAIN_selected']={**result[selected],'selected_model':selected};return result


def evaluate_all():
    receipt=C.sources();ctx=O.D.Context();results={};artifacts={};timing={};selected={}
    for unit in C.UNITS:assert O.load(C.OUT/unit/'fits_complete.json')['all_pass']
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        C.status('outer_prediction',unit);ctx.unit(unit);done,readouts=load_readouts(unit);selected[unit]=done['TRAIN_selected']
        model,_=C.load_model(unit,'cuda');a,_=C.feature_set(ctx,'val',model,'cuda')
        refs,receipt_refs,delta=C.references(ctx,unit,a)
        pred=predict(a,readouts,ctx.stats['ti_mu'],ctx.stats['ti_sd'],done['TRAIN_selected']);pred.update(refs)
        assert all(np.isfinite(v).all() for v in pred.values())
        path=C.OUT/unit/'VAL_features.npz';np.savez(path,**a)
        pp=C.OUT/unit/'VAL_predictions.npz';np.savez(pp,**pred)
        artifacts[unit]={'VAL_features_sha256':O.sha(path),'VAL_predictions_sha256':O.sha(pp),'reference_receipts':receipt_refs,'unchanged_TCN_max_difference_eV':delta}
        C.status('paired_readout',unit);results.update(C.summarize(unit,a,pred));del model;torch.cuda.empty_cache()
        timing[unit]=latency(ctx,unit,readouts,done['TRAIN_selected']);C.status('readout_complete',unit)
    report={'batch':'B148','scope':'Exploratory zero-current-discharge-CES Ti; original continuous segments; conditional frozen-backbone corrections','designs':list(C.UNITS),'sources':receipt,'TRAIN_selected':selected,'artifacts':artifacts,'results':results,'single_query_CPU_latency':timing,'limits':['Internal VAL reused; no independent TEST.','Backbone/preprocessing used full outer TRAIN including correction calibration clusters.','Temporal/modality ridge controls do not isolate temporal memory in TCN versus LSTM.','No whole-shot or live acquisition/PCS proof.','Intervals conditional on fitted corrections; no refit/selection/multiplicity uncertainty.','Per-shot centering is descriptive, never an inference-time correction.']}
    O.save(C.OUT/'report.json',report)


def orchestrate():
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only'
    C.pins();C.C.prerequisite();receipt=C.sources();C.OUT.mkdir(exist_ok=False)
    O.save(C.OUT/'started.json',{'sources':receipt,'source_commit':os.environ['KSTAR_B148_COMMIT'],'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')},'plan':list(C.ARMS)})
    C.status('running',workers=2)
    def child(unit):
        folder=C.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:
            z=subprocess.run([sys.executable,str(__file__),'--unit',unit],cwd=C.ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
        if z.returncode:raise RuntimeError('Worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(C.UNITS),2):
            jobs=[pool.submit(child,u) for u in C.UNITS[start:start+2]]
            for job in jobs:job.result()
    C.status('all_fits_complete');evaluate_all();C.status('independent_verification')
    subprocess.run([sys.executable,str(C.HERE/'verify148.py')],cwd=C.ROOT,check=True,timeout=7200)
    C.status('verified_complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--unit',choices=C.UNITS);args=parser.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.unit:fit_unit(args.unit)
            else:orchestrate()
    except BaseException as exc:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',args.unit,error=str(exc),traceback=traceback.format_exc());raise
