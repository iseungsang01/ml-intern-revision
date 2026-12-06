"""Elice queue for frozen-expert rule/neural fusion in two CES regimes."""
import argparse,copy,sys,os,time,traceback,concurrent.futures,subprocess
import common151 as C
P=C.P;O=C.O;np=C.np;torch=C.torch


def experts(ctx,unit,role):
    import run149
    a=P.P.build(ctx,role);a['start']=np.repeat(a['segments'][:,0],a['segments'][:,1]);columns=[];hashes={}
    done=O.load(P.P.OUT/unit/'fits_complete.json')
    for arm in ('neural_continue','lstm_continue'):
        path=P.P.OUT/unit/(arm+'.pt');assert O.sha(path)==done['models'][arm];m=P.P.Model(unit,arm,'cuda');m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
        value,_=run149.predict_segments(ctx,a,m,role=role);columns.append(value);hashes[str(path.relative_to(C.ROOT))]=O.sha(path);del m
    path=P.OUT/unit/'Mixer_e128.pt';assert O.sha(path)==O.load(P.OUT/unit/'fits_complete.json')['checkpoints']['Mixer_e128']
    m=P.Mixer(unit).cuda();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval();values=[];x=torch.from_numpy(a['X']).cuda();starts=torch.from_numpy(a['start']).cuda()
    with torch.inference_mode():
        for start in range(0,len(a['gi']),512):values.append(m(P.windows(x,starts,np.arange(start,min(len(a['gi']),start+512)))).cpu().numpy())
    columns.append(np.concatenate(values).astype(np.float64)*ctx.stats['ti_sd']+ctx.stats['ti_mu']);hashes[str(path.relative_to(C.ROOT))]=O.sha(path)
    return a,np.column_stack(columns),hashes


def gp_history(ctx,unit,role,base):
    E=O.E;segments=ctx.prepared[role]['D10'];times=[ctx.G['time'][s['gi']] for s in segments];lengths=[len(t) for t in times]
    histories=[[] for _ in segments];outputs=[np.full(n,np.nan) for n in lengths];meta=[{'has':np.zeros(n,bool),'age':np.zeros(n),'last':np.zeros(n),'count':np.zeros(n,np.int64),'source':np.full(n,-1,np.int64)} for n in lengths]
    tree=ctx.models(unit)['shared']
    for j in range(max(lengths)):
        live=[i for i,n in enumerate(lengths) if j<n]
        for i in live:
            if j:
                gi=segments[i]['gi'][j-1];value=ctx.G['ti'][gi]
                if np.isfinite(value):histories[i].append((j-1,float(value),segments[i]['x'][j-1,:13].copy(),int(gi),False));histories[i]=histories[i][-16:]
        gp=E.gp_batch([histories[i] for i in live],np.array([times[i][j] for i in live]),[times[i] for i in live]);active=[k for k,i in enumerate(live) if histories[i]]
        if active:
            rows=np.array([E.D.tree_row(ctx,int(segments[live[k]]['gi'][j]),histories[live[k]],histories[live[k]],'observed',gp[k],times[live[k]],j)[0] for k in active]);corrected=gp[active]+tree.predict(rows)
            for k,value in zip(active,corrected):
                i=live[k];last=histories[i][-1];assert times[i][last[0]]<times[i][j];outputs[i][j]=value
                for name,v in [('has',True),('age',float(times[i][j]-times[i][last[0]])),('last',last[1]),('count',len(histories[i])),('source',last[3])]:meta[i][name][j]=v
        if j%300==0:C.status('causal_GP_features',unit,role=role,step=j,steps=max(lengths))
    history={k:np.concatenate([m[k] for m in meta]) for k in meta[0]};value=np.concatenate(outputs);assert np.isfinite(value[history['has']]).all();value[~history['has']]=base[~history['has']]
    if role=='val':
        p=C.ROOT/'data/.b105/trees'/unit/'D10__F__val__mixture.npz';old=dict(np.load(p));gi=ctx.R['gi'][old['idx']];allgi=np.concatenate([s['gi'] for s in segments]);order=np.argsort(allgi);pos=np.searchsorted(allgi[order],gi)
        assert np.array_equal(allgi[order[pos]],gi);assert np.allclose(value[order[pos]],old['est'],atol=1e-6,rtol=1e-10),'Original causal GP+fast mismatch'
    return value,history


def fit_gate(unit,x,e,y,has,rows,epochs,cal=None):
    mu=x[rows].mean(0);sd=x[rows].std(0);sd[sd<1e-8]=1.;xx=torch.from_numpy(((x-mu)/sd).astype(np.float32)).cuda();ee=torch.from_numpy(e.astype(np.float32)).cuda();yy=torch.from_numpy(y.astype(np.float32)).cuda();hh=torch.from_numpy(has).cuda()
    m=C.Gate(unit).cuda();opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-4);history=[];best=float('inf');selected=0
    for epoch in range(epochs):
        order=np.random.default_rng([151,C.UNITS.index(unit),epoch,int(cal is None)]).permutation(rows);total=0.;count=0;m.train()
        for start in range(0,len(order),1024):
            ids=torch.as_tensor(order[start:start+1024],device='cuda');opt.zero_grad(set_to_none=True);w=m(xx[ids],hh[ids]);p=(w*ee[ids]).sum(1);loss=(p-yy[ids]).square().mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(ids);count+=len(ids)
        record={'epoch':epoch+1,'rows':count,'MSE':total/count}
        if cal is not None:
            m.eval();ids=torch.as_tensor(cal,device='cuda')
            with torch.inference_mode():value=float((((m(xx[ids],hh[ids])*ee[ids]).sum(1)-yy[ids]).square()).mean())
            record['calibration_MSE']=value
            if value<best-1e-6:best=value;selected=epoch+1
        history.append(record);C.status('gate_selection' if cal is not None else 'gate_refit',unit,epoch=epoch+1,epochs=epochs)
    return m.cpu().eval(),mu,sd,history,selected


def prepare_unit(unit):
    C.pins();receipt=C.sources();assert receipt==O.load(C.OUT/'started.json')['sources'];assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('preparing',unit);ctx=O.D.Context();ctx.unit(unit)
    a,e3,hashes=experts(ctx,unit,'train');gp,history=gp_history(ctx,unit,'train',e3[:,0]);ex=np.c_[e3,gp];data=[]
    for mode in ('ZERO','ALL_CES'):
        x,e,has=C.inputs(a,ex,history,ctx.stats,mode);valid=a['eligible'];data.append((x[valid],e[valid],has[valid]))
    x=np.concatenate([v[0] for v in data]);e=np.concatenate([v[1] for v in data]);has=np.concatenate([v[2] for v in data]);y0=(a['y'][a['eligible']]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];y=np.r_[y0,y0];groups=np.tile(a['groups'][a['eligible']],2)
    perturbed={k:v[::-1].copy() for k,v in history.items()};zero=C.inputs(a,ex,history,ctx.stats,'ZERO')[0];other=C.inputs(a,ex,perturbed,ctx.stats,'ZERO')[0];assert np.array_equal(zero,other)
    selected_groups=np.random.default_rng([151,C.UNITS.index(unit)]).permutation(np.unique(groups));cal=np.isin(groups,selected_groups[:max(1,int(np.ceil(.2*len(selected_groups))))]);fit=np.flatnonzero(~cal);ci=np.flatnonzero(cal)
    assert not set(groups[fit])&set(groups[ci]);rule=C.simplex(e,y,has)
    probe=C.Gate(unit).cuda();idx=np.linspace(0,len(x)-1,32,dtype=int);raw=x[idx].astype(np.float32);hh=has[idx]
    with torch.inference_mode():pg=probe(torch.from_numpy(raw).cuda(),torch.from_numpy(hh).cuda()).cpu().numpy()
    pn=C.gate_numpy(probe,raw,hh);assert np.allclose(pg,pn,atol=1e-4,rtol=1e-4)
    opt=torch.optim.Adam(probe.parameters(),lr=1e-3);w=probe(torch.from_numpy(raw).cuda(),torch.from_numpy(hh).cuda());loss=((w*torch.from_numpy(e[idx].astype(np.float32)).cuda()).sum(1)-torch.from_numpy(y[idx].astype(np.float32)).cuda()).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True);opt.step();del probe,opt
    chosen,_,_,selection,epoch=fit_gate(unit,x,e,y,has,fit,64,ci);assert epoch>0;del chosen
    model,mu,sd,refit,_=fit_gate(unit,x,e,y,has,np.arange(len(y)),epoch)
    path=folder/'gate.pt';O.binary(path,model.state_dict());np.savez(folder/'TRAIN_gate.npz',X=x,experts=e,y=y,has=has,groups=groups,calibration=cal,rule=rule,mu=mu,sd=sd)
    O.save(folder/'fits_complete.json',{'all_pass':True,'sources':receipt,'gate_sha256':O.sha(path),'TRAIN_gate_sha256':O.sha(folder/'TRAIN_gate.npz'),'selected_epoch':epoch,'selection':selection,'refit':refit,'expert_hashes':hashes,'normalization':ctx.stats,'qualification':{'ZERO_history_invariance':True,'CPU_GPU_NumPy_gate':True,'real_TRAIN_gradient':True}});C.status('fits_complete',unit)


def model_set(unit):
    models={};done=O.load(P.P.OUT/unit/'fits_complete.json')
    for arm in ('neural_continue','lstm_continue'):
        p=P.P.OUT/unit/(arm+'.pt');assert O.sha(p)==done['models'][arm];m=P.P.Model(unit,arm,'cpu');m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));models[arm]=m.eval()
    p=P.OUT/unit/'Mixer_e128.pt';m=P.Mixer(unit).eval();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));models['Mixer']=m;return models


def latency(ctx,unit,rule,gate,mu,sd):
    models=model_set(unit);tree=ctx.models(unit)['shared'];result={};stats=ctx.stats
    for mode in ('ZERO','ALL_CES'):
        for method in ('neural_gate','convex_TRAIN'):
            timings=[];counter=0
            with torch.inference_mode():
                for s in ctx.prepared['val']['D10']:
                    tm=ctx.G['time'][s['gi']];state_t=state_l=None;history=[];buffer=np.zeros((127,15),np.float32)
                    for j,g in enumerate(s['gi']):
                        begin=time.perf_counter_ns();fast=((ctx.G['fast'][g].astype(np.float32)-np.array(stats['fast_mu']))/np.array(stats['fast_sd'])).astype(np.float32);fast=np.where(np.isfinite(fast),fast,0.);dt=0. if not j else float(tm[j]-tm[j-1]);x35=np.zeros((1,35),np.float32);x35[0,:13]=fast;x35[0,15]=np.log1p(dt);slow=torch.zeros((1,39))
                        t,state_t=models['neural_continue'].step(torch.from_numpy(x35),slow,state_t);l,state_l=models['lstm_continue'].step(torch.from_numpy(x35),slow,state_l)
                        buffer[:-1]=buffer[1:];buffer[-1]=np.r_[fast,np.float32(np.log1p(dt)),np.float32(1.)];m=models['Mixer'](torch.from_numpy(buffer[None]));values=np.array([[float(t[0]),float(l[0]),float(m[0]),float(t[0])]])*stats['ti_sd']+stats['ti_mu']
                        if mode=='ALL_CES' and j:
                            old=s['gi'][j-1];value=ctx.G['ti'][old]
                            if np.isfinite(value):history.append((j-1,float(value),s['x'][j-1,:13].copy(),int(old),False));history=history[-16:]
                        has=bool(history)
                        if has:
                            gp=O.E.gp_batch([history],np.array([tm[j]]),[tm])[0];row=O.E.D.tree_row(ctx,int(g),history,history,'observed',gp,tm,j)[0];values[0,3]=gp+tree.predict(row[None])[0]
                        hist={'has':np.array([has]),'age':np.array([float(tm[j]-tm[history[-1][0]]) if has else 0.]),'last':np.array([history[-1][1] if has else 0.]),'count':np.array([len(history)])}
                        data={'gi':np.array([g]),'X':np.r_[fast,np.float32(np.log1p(dt))][None]};gx,ge,gh=C.inputs(data,values,hist,stats,mode)
                        if method=='convex_TRAIN':p=float(np.sum(rule[int(gh[0])]*ge[0]))
                        else:w=gate(torch.from_numpy(((gx-mu)/sd).astype(np.float32)),torch.from_numpy(gh)).numpy();p=float(np.sum(w*ge))
                        elapsed=(time.perf_counter_ns()-begin)/1e6;assert np.isfinite(p)
                        if counter>=100:timings.append(elapsed)
                        counter+=1
                        if counter==1100:break
                    if counter==1100:break
            assert len(timings)==1000;result[mode+'|'+method]={'p50_ms':float(np.median(timings)),'p95_ms':float(np.quantile(timings,.95)),'p99_ms':float(np.quantile(timings,.99)),'max_ms':max(timings),'queries':1000,'includes':'normalization, three neural experts, permitted GP+tree, history and fusion','excludes':'diagnostic acquisition, transport, PCS'}
    return result


def evaluate():
    ctx=O.D.Context();results={};artifacts={};timings={};receipt=C.sources()
    assert all(O.load(C.OUT/u/'fits_complete.json')['all_pass'] for u in C.UNITS);torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        ctx.unit(unit);folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');stored=dict(np.load(folder/'TRAIN_gate.npz'));gate=C.Gate(unit).eval();gate.load_state_dict(torch.load(folder/'gate.pt',map_location='cpu',weights_only=True))
        a,e3,hashes=experts(ctx,unit,'val');gp,hist=gp_history(ctx,unit,'val',e3[:,0]);ex=np.c_[e3,gp];unit_art={}
        for mode in ('ZERO','ALL_CES'):
            x,e,has=C.inputs(a,ex,hist,ctx.stats,mode);pred=C.predict(x,e,has,stored['rule'],gate,stored['mu'],stored['sd'])
            pred={k:v*ctx.stats['ti_sd']+ctx.stats['ti_mu'] for k,v in pred.items()};pred.update({'TCN':e3[:,0],'LSTM':e3[:,1],'Mixer':e3[:,2]})
            if mode=='ALL_CES':pred['GPfast']=gp
            support={k:a[k].copy() for k in ('gi','y','eligible','groups','horizon')};startup=int((support['eligible']&~has).sum())
            if mode=='ALL_CES':support['eligible']&=has
            pairs=[(n,r) for n in C.NAMES for r in ('TCN','LSTM','Mixer')+ (('GPfast',) if mode=='ALL_CES' else ())]+[('neural_gate','convex_TRAIN'),('neural_gate','uniform_available')]
            results.update(P.summarize(unit+'|'+mode,support,pred,pairs,seed=151));path=folder/('VAL_'+mode+'.npz');np.savez(path,**support,X=x,experts=e,has=has,history_source=np.where(has,hist['source'],-1),**pred)
            unit_art[mode]={'sha256':O.sha(path),'startup_rows':startup,'primary_support':'all original F eligibility' if mode=='ZERO' else 'original F eligibility AND actual earlier CES'}
        artifacts[unit]=unit_art;timings[unit]=latency(ctx,unit,stored['rule'],gate,stored['mu'],stored['sd']);C.status('readout_complete',unit)
    O.save(C.OUT/'report.json',{'batch':'B151','scope':'Exploratory TCN+simplex rule/neural fusion, ZERO and strictly past ALL_CES separately','designs':list(C.UNITS),'sources':receipt,'results':results,'artifacts':artifacts,'latency':timings,'limits':['Conditional stacking: neural experts pretrained on all outer TRAIN, including gate calibration clusters.','Reused internal VAL, no untouched TEST or uncertainty for refitting/model selection/multiplicity.','ZERO versus ALL_CES primary supports differ at startup; no pooled direct regime effect.','Convex fusion is empirical, not independent Bayesian precision fusion.','Three neural experts plus permitted GP increase inference work; no unmeasured10ms/PCS claim.']})


def orchestrate():
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only';C.pins();receipt=C.sources();C.OUT.mkdir(exist_ok=False);C.status('waiting_for_B150');O.save(C.OUT/'queue_started.json',{'sources':receipt,'source_commit':os.environ['KSTAR_B151_COMMIT'],'started':time.time()})
    while not (P.OUT/'complete.json').exists():
        for predecessor in (P.OUT,P.P.OUT):
            p=predecessor/'status.json'
            if p.exists():assert O.load(p)['phase']!='failed','Predecessor failed; pending fusion cancelled'
        time.sleep(10)
    assert O.load(P.OUT/'complete.json')['all_pass'];O.save(C.OUT/'started.json',{'sources':receipt,'started':time.time(),'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')}});C.status('running',workers=2)
    def child(unit):
        folder=C.OUT/'logs';folder.mkdir(exist_ok=True)
        with (folder/(unit+'.log')).open('wb') as log:z=subprocess.run([sys.executable,str(__file__),'--unit',unit],cwd=C.ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=4*3600)
        if z.returncode:raise RuntimeError('B151 worker failed '+unit)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(C.UNITS),2):
            jobs=[pool.submit(child,u) for u in C.UNITS[start:start+2]]
            for job in jobs:job.result()
    evaluate();C.status('independent_verification');subprocess.run([sys.executable,str(C.HERE/'verify151.py')],cwd=C.ROOT,check=True,timeout=7200);C.status('verified_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',choices=C.UNITS);args=p.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.unit:prepare_unit(args.unit)
            else:orchestrate()
    except BaseException as exc:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',args.unit,error=str(exc),traceback=traceback.format_exc());raise
