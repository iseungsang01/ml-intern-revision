"""Full independent NumPy replay and paired cluster readout after all fits."""
import time,zlib,platform,subprocess
import common147 as C
from model147 import RTstyle,numpy_forward
O=C.O;np=C.np;torch=C.torch
BINS={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}


def infer(model,x,numpy=False):
    if numpy:return np.concatenate([numpy_forward(model,x[j:j+2048]) for j in range(0,len(x),2048)])
    with torch.inference_mode():return np.concatenate([model(torch.from_numpy(x[j:j+2048])).numpy() for j in range(0,len(x),2048)])


def load_models(unit,receipt):
    folder=C.OUT/unit;done=O.load(folder/'complete.json');assert done['all_pass'] and done['sources']==receipt
    identity=folder/'TRAIN_identity.npz';assert O.sha(identity)==done['TRAIN_identity_sha256'] and O.sha(folder/'input.json')==done['input_sha256']
    models=[]
    for i,v in enumerate(done['members']):
        assert v['member']==i and v['seed']==14700+i and v['selected_epoch']==v['refit_epochs'] and v['checks']['all_pass']
        select=O.load(folder/f'member{i}_select_history.json');refit=O.load(folder/f'member{i}_refit_history.json')
        best=float('inf');chosen=0;waiting=0
        for j,h in enumerate(select):
            assert h['epoch']==j+1
            if h['calibration_MSE']<best-1e-6:best=h['calibration_MSE'];chosen=j+1;waiting=0
            else:waiting+=1
        assert chosen==v['selected_epoch'] and (len(select)==100 or waiting==12)
        assert len(refit)==chosen and all(h['rows']==O.load(folder/'input.json')['TRAIN_rows'] for h in refit)
        path=folder/f'member{i}.pt';assert O.sha(path)==v['model_sha256']
        m=RTstyle().eval();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));models.append(m)
    assert len(models)==10
    return models


def latency(ctx,unit,models):
    records=[]
    for s in ctx.prepared['val']['D10']:
        tm=ctx.G['time'][s['gi']]
        for j,g in enumerate(s['gi']):records.append((g,0. if not j else float(tm[j]-tm[j-1]),j==0))
        if len(records)>=1101:break
    assert len(records)>=1101
    raw=ctx.G['fast'];mu=np.array(ctx.stats['fast_mu']);sd=np.array(ctx.stats['fast_sd'])
    tc=O.D.model105.AnchorTCN().eval();path=C.ROOT/'data/.b136/fits'/unit/'TCN/ZERO.pt'
    info=O.load(path.parent/'complete.json');assert O.sha(path)==info['files']['ZERO.pt'];tc.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    result={}
    for name,chosen in [('RTstyle_single',models[:1]),('RTstyle_ensemble10',models),('B136_TCN',None)]:
        times=[];state=None
        with torch.inference_mode():
            for j,(g,dt,reset) in enumerate(records[:1101]):
                if reset:state=None
                started=time.perf_counter_ns()
                f=((raw[g].astype(np.float32)-mu)/sd).astype(np.float32)
                if chosen is None:
                    x=np.zeros((1,35),np.float32);x[0,:13]=f;x[0,15]=np.log1p(dt)
                    out,state=tc.forward_step(torch.from_numpy(x),state)
                else:
                    x=np.r_[f,np.float32(np.log1p(dt))].astype(np.float32)[None]
                    out=torch.stack([m(torch.from_numpy(x)) for m in chosen]).mean(0)
                elapsed=(time.perf_counter_ns()-started)/1e6
                assert torch.isfinite(out).all()
                if j==0:first=elapsed
                if j>=101:times.append(elapsed)
        assert len(times)==1000
        result[name]={'first_call_ms':first,'p50_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'p99_ms':float(np.quantile(times,.99)),'max_ms':max(times),'queries':1000,'includes':'single-query current-feature normalization/packing and model; excludes acquisition/transport','threads':1}
    return result


def summarize(unit,a,pred,groups):
    results={};names=list(pred);matrix=np.column_stack(list(pred.values()))
    for scope,(lo,hi) in BINS.items():
        mask=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope
        unique,inv=np.unique(groups[mask],return_inverse=True);n=len(unique)
        if mask.sum()<30 or n<2:results[key]={'status':'NOT READ','rows':int(mask.sum()),'clusters':n};continue
        err=matrix[mask]-a['y'][mask,None];e=err**2;point=e.mean(0)
        count=np.bincount(inv,minlength=n);sums=np.column_stack([np.bincount(inv,weights=e[:,i],minlength=n) for i in range(len(names))]);other=np.zeros_like(sums);np.add.at(other,inv,e)
        assert np.allclose(sums,other,rtol=1e-11,atol=1e-4) and np.allclose(point,sums.sum(0)/count.sum(),rtol=1e-11)
        rng=np.random.default_rng([147,zlib.crc32(key.encode())]);draws=[];alt=[]
        for _ in range(40):
            w=rng.multinomial(n,np.full(n,1/n),size=500);draws.append(w@sums/(w@count)[:,None]);alt.append(np.einsum('bg,gm->bm',w,other)/np.einsum('bg,g->b',w,count)[:,None])
        draws=np.concatenate(draws);alt=np.concatenate(alt);contrasts={}
        for name in ('RTstyle_single','RTstyle_ensemble10'):
            j=names.index(name)
            for ref in ('TCN_extended','LSTM_extended','fast_HGB','TRAIN_mean','LSTM_B134','RTstyle_single'):
                if ref not in names or ref==name:continue
                k=names.index(ref);ci=np.quantile(100*(draws[:,j]/draws[:,k]-1),[.025,.975]);ci2=np.percentile(100*(alt[:,j]/alt[:,k]-1),[2.5,97.5]);assert np.allclose(ci,ci2,atol=1e-8,rtol=1e-8)
                contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0),'judgement':'lower' if ci[1]<0 else 'higher' if ci[0]>0 else 'unresolved'}
        results[key]={'status':'EVALUATED','rows':int(mask.sum()),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'MSE_ci95':np.quantile(draws[:,j],[.025,.975]).tolist(),'RMSE_eV':float(np.sqrt(point[j])),'MAE_eV':float(np.abs(err[:,j]).mean()),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
    return results


def main():
    C.pins();receipt=C.sources();assert receipt==O.load(C.OUT/'started.json')['sources'];C.prerequisite()
    assert not (C.OUT/'complete.json').exists(),'No blind repeated scoring'
    # Every model must be complete before outer validation prediction starts.
    for unit in C.UNITS:assert O.load(C.OUT/unit/'complete.json')['all_pass']
    ctx=O.D.Context();results={};checks={};timing={};artifacts={}
    for index,unit in enumerate(C.UNITS):
        ctx.unit(unit);models=load_models(unit,receipt);train=C.build(ctx,'train');m=train['eligible']
        ident=np.load(C.OUT/unit/'TRAIN_identity.npz');groups_train=ctx.R['clus'][ctx.lookup[train['gi'][m]]];cal,held=C.split(groups_train,index)
        assert np.array_equal(ident['gi'],train['gi'][m]) and np.array_equal(ident['cluster'],groups_train) and np.array_equal(ident['calibration'],cal)
        a=C.build(ctx,'val');references,reference_receipts=C.references(unit,a);x=a['X'];allpred=[];differences=[]
        for model in models:
            p=infer(model,x);q=infer(model,x,True);assert np.allclose(p,q,atol=1e-4,rtol=1e-4),'Independent full VAL neural equations'
            differences.append(float(np.max(np.abs(p-q))));allpred.append(p.astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu'])
        ensemble=np.mean(np.stack(allpred),axis=0);independent=np.zeros(len(x))
        for p in allpred:independent+=p/10
        assert np.allclose(ensemble,independent,atol=1e-8,rtol=1e-10)
        pred={'RTstyle_single':allpred[0],'RTstyle_ensemble10':ensemble,**{f'RTstyle_seed{i}':p for i,p in enumerate(allpred[1:],1)},**references}
        gi=a['gi'];groups=np.full(len(gi),-1,np.int64);good=ctx.lookup[gi]>=0;groups[good]=ctx.R['clus'][ctx.lookup[gi[good]]]
        assert np.all(groups[a['eligible']]>=0) and all(np.isfinite(p[a['eligible']]).all() for p in pred.values())
        path=C.OUT/unit/'VAL_predictions.npz';np.savez_compressed(path,gi=gi,eligible=a['eligible'],horizon=a['horizon'],**pred);artifacts[unit]={'predictions_sha256':O.sha(path),'reference_receipts':reference_receipts}
        results.update(summarize(unit,a,pred,groups));timing[unit]=latency(ctx,unit,models)
        checks[unit]={'all_pass':True,'full_VAL_numpy_max_normalized_differences':differences,'all_members_complete_before_readout':True,'same_supports':True,'TRAIN_calibration_cluster_exclusion':True,'real_CES_inputs':0}
    report={'batch':'B147','scope':'Exploratory F-only zero current-shot CES; four original stored internal VAL units/full original continuous segments; no temperature feedback.','method':'RTCAKENN-style scalar adaptation, NOT original RTCAKENN reproduction or DIII-D claim refutation','designs':list(C.UNITS),'sources':receipt,'artifacts':artifacts,'results':results,'single_query_CPU_latency':timing,'environment':{'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,'cpu':subprocess.check_output(['lscpu'],text=True)},'limits':['Original spatial/equilibrium diagnostics and CAKE seven-output supervision unavailable.','Stored TCN has different pretraining/optimization;10member versus1member budget difference disclosed.','Reused internal VAL, no untouched TEST or multiplicity adjustment.','Intervals conditional on fixed fits; no refit/selection uncertainty.','F is a reported measurement, not independent physical temperature truth.','Full-segment evaluation is not guaranteed whole-shot continuity.','CPU feature/model timing excludes actual acquisition and transport; PCS NOT RUN.','Vphi and L5 NOT RUN.']}
    path=C.ROOT/'docs/paper/b147_rtstyle.json';O.save(path,report)
    O.save(C.ROOT/'docs/paper/b147_checks.json',{'all_pass':True,'report_sha256':O.sha(path),'units':checks,'limits':['Optimization not independently rerun; NumPy equations independently replay all VAL predictions.']})
    lines=['# B147 RTCAKENN-style scalar fusion scenario comparison','',report['scope'],'',report['method'],'','Original RT-EFIT/TS/MSE/radial inputs and spatial output unavailable. This is a same-input scalar adaptation. Stored TCN pretraining and10member ensemble budgets differ. Negative changes mean lower MSE than the named comparator; interval excludes0 as indicated.','', '| Unit / horizon | Candidate / reference | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in results.items():
        for pair,v in r.get('contrasts',{}).items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
        if r['status']!='EVALUATED':lines.append('| '+key+' | NOT READ | - | - | - |')
    lines+=['','CPU sequential feature/model timing is in JSON; acquisition/transport and PCS NOT RUN. All individual seeds also reported in JSON, no seed selected.']
    (C.ROOT/'docs/paper/b147_rtstyle.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    assert C.sources()==receipt;O.save(C.OUT/'complete.json',{'all_pass':True,'sources':receipt,'report_sha256':O.sha(path),'units':checks})


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
