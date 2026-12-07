"""Registered uncertainty heads, TRAIN-only calibration, and frozen readout."""
import argparse,sys,time,traceback,math
import common152 as C
import data152 as D
O=C.O;np=C.np;torch=C.torch

def fit(unit):
    C.pins();receipt=C.sources();assert O.load(C.OUT/'started.json')['sources']==receipt
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    folder=C.OUT/unit;folder.mkdir(exist_ok=False);C.status('preparing',unit)
    ctx=O.D.Context();ctx.unit(unit);model,source=C.backbone(unit,'cuda');a,proof=C.A.feature_set(ctx,'train',model,'cuda')
    mc,mcstats,mcfiles=D.fit(ctx,a);ids=np.flatnonzero(a['eligible']);cal,held=C.split(a['groups'][ids],unit);fitids=ids[~cal];calids=ids[cal]
    assert not set(a['groups'][fitids])&set(a['groups'][calids]);available=any(s['enabled'] for s in mcstats)
    y=((a['y']-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).astype(np.float32);base=a['base'];records={};hashes={};history={};begun=time.monotonic()
    for arm in C.ARMS:
        if arm=='variance_BEMC' and not available:records[arm]={'status':'NOT RUN','reason':'No eligible nonconstant TRAIN Mirnov channel'};continue
        x=C.features(a,mc,arm);mu=x[fitids].mean(0);sd=x[fitids].std(0);sd=np.where(sd<1e-8,1.,sd);z=((x-mu)/sd).astype(np.float32)
        xx=torch.from_numpy(z).cuda();yy=torch.from_numpy(y).cuda();bb=torch.from_numpy(base).cuda();net=C.Head(unit,arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
        # Real-data qualification is discarded before scientific fitting.
        probe=fitids[:32];cpu=C.Head(unit,arm);cpu.load_state_dict(net.state_dict());net.eval()
        with torch.inference_mode():
            first=net(xx[probe]).cpu().numpy();assert np.allclose(first,C.head_numpy(cpu,z[probe]),atol=1e-5,rtol=1e-5)
        log=[]
        for epoch in range(C.EPOCHS):
            lr=1e-5+(1e-3-1e-5)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2
            for group in opt.param_groups:group['lr']=lr
            order=np.random.default_rng([152,C.UNITS.index(unit),epoch]).permutation(fitids);loss_sum=0.;count=0;net.train()
            for start in range(0,len(order),4096):
                q=order[start:start+4096];out=net(xx[q]);mean,var=C.distribution(bb[q],out,arm);loss=C.nll(yy[q],mean,var).mean();assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();loss_sum+=float(loss.detach())*len(q);count+=len(q)
            assert count==len(fitids);log.append({'epoch':epoch+1,'rows':count,'NLL_without_constant':loss_sum/count,'lr':lr});C.status('head_training',unit,arm=arm,epoch=epoch+1,epochs=C.EPOCHS)
        net.eval()
        with torch.inference_mode():out=net(xx[calids]).cpu().numpy()
        mean,var=C.distribution(base[calids],out,arm);scale2=max(float(np.mean((y[calids]-mean)**2/var)),1e-12)
        path=folder/(arm+'.pt');O.binary(path,{k:v.detach().cpu() for k,v in net.state_dict().items()});hashes[arm]=O.sha(path)
        records[arm]={'status':'FITTED','mu':mu.tolist(),'sd':sd.tolist(),'calibration_variance_multiplier':scale2,'raw_sigma_thresholds':np.quantile(np.sqrt(var),[.25,.5,.75]).tolist()};history[arm]=log
        del xx,yy,bb,net,opt
    np.savez(folder/'TRAIN_identity.npz',gi=a['gi'][ids],groups=a['groups'][ids],cal=cal,held_groups=held)
    # Calibration support is saved for independent scale/threshold recalculation.
    np.savez(folder/'calibration.npz',features=np.c_[a['hidden'][calids],a['X'][calids],mc[calids]],base=base[calids],y=y[calids],groups=a['groups'][calids])
    info={'sources':receipt,'backbone':source,'normalization':ctx.stats,'prepared_sha256':ctx.prepared['artifact_sha256'],'Mirnov_stats':mcstats,'Mirnov_files':mcfiles,'records':records,'TRAIN_fit_rows':len(fitids),'TRAIN_calibration_rows':len(calids),'prefix_proof':proof,'homoscedastic_variance':max(float(np.mean((y[calids]-base[calids])**2)),1e-12)}
    O.save(folder/'input.json',info);O.save(folder/'history.json',history)
    O.save(folder/'fits_complete.json',{'all_pass':True,'sources':receipt,'models':hashes,'input_sha256':O.sha(folder/'input.json'),'history_sha256':O.sha(folder/'history.json'),'identity_sha256':O.sha(folder/'TRAIN_identity.npz'),'calibration_sha256':O.sha(folder/'calibration.npz'),'seconds':time.monotonic()-begun});C.status('fits_complete',unit)

def predict_heads(unit,feature,base,info,numpy=False):
    distributions={'TCN_homoscedastic':(base.copy(),np.full(len(base),info['homoscedastic_variance']))};calibration={}
    for arm,record in info['records'].items():
        if record['status']!='FITTED':continue
        x=feature.copy()
        if arm!='variance_BEMC':x[:,-4:]=0.
        z=((x-np.array(record['mu']))/np.array(record['sd'])).astype(np.float32);net=C.Head(unit,arm);net.load_state_dict(torch.load(C.OUT/unit/(arm+'.pt'),map_location='cpu',weights_only=True));net.eval()
        if numpy:out=C.head_numpy(net,z)
        else:
            with torch.inference_mode():out=net(torch.from_numpy(z)).numpy()
        mean,var=C.distribution(base,out,arm);distributions[arm+'_raw']=(mean,var);distributions[arm+'_calibrated']=(mean,var*record['calibration_variance_multiplier']);calibration[arm]=(mean,var)
    members=[calibration['joint_'+str(i)] for i in range(5)];means=np.column_stack([p[0] for p in members]);vars=np.column_stack([p[1] for p in members]);m=means.mean(1);v=np.maximum((vars+means**2).mean(1)-m*m,1e-12)
    distributions['ensemble_raw']=(m,v)
    return distributions

def readouts(unit,a,dist,thresholds,independent=False):
    results={};risk={}
    for scope,(lo,hi) in C.A.BINS.items():
        take=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);values={}
        for name,(mean,var) in dist.items():
            for metric,value in C.uq_values(a['y'][take],mean[take],var[take],independent).items():values[name+'|'+metric]=value
        if 'variance_BEMC_calibrated' in dist:
            left=C.uq_values(a['y'][take],*[(v[take]) for v in dist['variance_BEMC_calibrated']],independent)
            right=C.uq_values(a['y'][take],*[(v[take]) for v in dist['variance_BE_calibrated']],independent)
            for metric in ('NLL','CRPS_eV','width95_eV','coverage95'):values['Mirnov_minus_BE|'+metric]=left[metric]-right[metric]
        key=unit+'|'+scope;results[key]=C.summarize_rows(key,a['groups'][take],values,independent=independent)
    for name,(mean,var) in dist.items():
        for j,threshold in enumerate(thresholds[name]):
            take=a['eligible']&(np.sqrt(var)<=threshold);key=unit+'|'+name+'|retained'+str((j+1)*25)
            risk[key]=C.summarize_rows(key,a['groups'][take],{'MSE_eV2':(mean[take]-a['y'][take])**2},independent=independent)
            risk[key]['retained_fraction']=float(take.sum()/a['eligible'].sum());risk[key]['TRAIN_threshold_eV']=float(threshold)
    return results,risk

def evaluate():
    C.pins();receipt=C.sources();ctx=O.D.Context();results={};risk={};artifacts={};mean_results={}
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.4)
    for unit in C.UNITS:
        C.status('outer_prediction',unit);folder=C.OUT/unit;info=O.load(folder/'input.json');ctx.unit(unit);model,_=C.backbone(unit,'cuda');a,_=C.A.feature_set(ctx,'val',model,'cuda');mc,mcfiles=D.apply(ctx,a,info['Mirnov_stats'])
        feature=np.c_[a['hidden'],a['X'],mc].astype(np.float32);dist=predict_heads(unit,feature,a['base'],info);cal=dict(np.load(folder/'calibration.npz'));cd=predict_heads(unit,cal['features'],cal['base'],info)
        ensemble_scale=max(float(np.mean((cal['y']-cd['ensemble_raw'][0])**2/cd['ensemble_raw'][1])),1e-12)
        dist['ensemble_calibrated']=(dist['ensemble_raw'][0],dist['ensemble_raw'][1]*ensemble_scale);cd['ensemble_calibrated']=(cd['ensemble_raw'][0],cd['ensemble_raw'][1]*ensemble_scale)
        thresholds={k:(np.quantile(np.sqrt(v),[.25,.5,.75])*ctx.stats['ti_sd']).tolist() for k,(m,v) in cd.items()}
        for name,(mean,var) in list(dist.items()):dist[name]=(mean.astype(np.float64)*ctx.stats['ti_sd']+ctx.stats['ti_mu'],var.astype(np.float64)*ctx.stats['ti_sd']**2)
        assert np.array_equal(dist['variance_BE_calibrated'][0],dist['TCN_homoscedastic'][0])
        if 'variance_BEMC_calibrated' in dist:assert np.array_equal(dist['variance_BEMC_calibrated'][0],dist['variance_BE_calibrated'][0])
        names=list(dist);np.savez(folder/'VAL_distributions.npz',names=np.array(names),mean=np.column_stack([dist[k][0] for k in names]),var=np.column_stack([dist[k][1] for k in names]),features=feature,base=a['base'])
        np.savez(folder/'VAL_support.npz',**{k:a[k] for k in ('gi','y','eligible','groups','horizon')});O.save(folder/'calibrated.json',{'ensemble_variance_multiplier':ensemble_scale,'thresholds_eV':thresholds,'Mirnov_files':mcfiles})
        r,k=readouts(unit,a,dist,thresholds);results.update(r);risk.update(k)
        # Preserve all fixed latest model comparisons; never select the uncertainty base on VAL.
        pred={'TCN_fixed':dist['TCN_homoscedastic'][0],'joint_ensemble':dist['ensemble_calibrated'][0]}
        prior=C.P.OUT/unit/'VAL_ZERO.npz';prior_art=O.load(C.P.OUT/'report.json')['artifacts'][unit]
        assert O.sha(prior)==prior_art['ZERO']['sha256']
        old=dict(np.load(prior));assert np.array_equal(old['gi'],a['gi']) and np.array_equal(old['eligible'],a['eligible'])
        for key in ('TCN','LSTM','Mixer',*C.P.NAMES):pred['B151_'+key]=old[key]
        assert np.allclose(pred['TCN_fixed'],old['TCN'],atol=.1,rtol=1e-5)
        mean_results.update(C.S.summarize(unit,a,pred,[(k,'TCN_fixed') for k in pred if k!='TCN_fixed'],seed=152))
        np.savez(folder/'VAL_mean_comparison.npz',**pred)
        artifacts[unit]={'distribution_sha256':O.sha(folder/'VAL_distributions.npz'),'support_sha256':O.sha(folder/'VAL_support.npz'),'calibrated_sha256':O.sha(folder/'calibrated.json'),'mean_sha256':O.sha(folder/'VAL_mean_comparison.npz'),'B151_ZERO_sha256':O.sha(prior),'B151_artifact':prior_art}
    O.save(C.OUT/'report.json',{'batch':'B152','sources':receipt,'designs':list(C.UNITS),'artifacts':artifacts,'results':results,'risk_coverage':risk,'mean_comparison':mean_results,'limits':['Exploratory reused VAL; no untouched TEST.','Calibration is conditional: backbone and original sensor normalization used outer TRAIN, including calibration groups. No finite-sample coverage guarantee.','Five independent readout initializations share one fixed TCN; not five independently trained backbones or a physical uncertainty decomposition.','Gaussian moment approximation for ensemble; not exact mixture likelihood.','CES reported-F predictive error, not independently measured true-temperature uncertainty.','Mirnov absence or constancy yields NOT RUN; causal association is not proof of a physical cause.']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',choices=C.UNITS);args=p.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            if args.unit:fit(args.unit)
            else:C.queue(152,C,fit,evaluate,C.P.OUT,8*3600)
    except BaseException as e:
        C.OUT.mkdir(parents=True,exist_ok=True);C.status('failed',args.unit,error=str(e),traceback=traceback.format_exc());raise
