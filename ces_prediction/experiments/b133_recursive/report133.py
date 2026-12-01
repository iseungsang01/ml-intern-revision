"""Fixed-support multivariate cluster bootstrap; all families/policies are retained."""
import common133 as C
import numpy as np,zlib

def summarize(pred,y,group,seed):
    groups,inv=np.unique(group,return_inverse=True);n=len(groups)
    e=(pred-y[:,None])**2;sums=np.zeros((n,e.shape[1]));counts=np.bincount(inv,minlength=n)
    np.add.at(sums,inv,e);point=sums.sum(0)/len(y)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(40):
        w=rng.multinomial(n,np.full(n,1/n),size=500)
        draws.append((w@sums)/(w@counts)[:,None])
    samples=np.concatenate(draws)
    return point,samples

def main():
    C.env();receipt=C.load(C.OUT/'replay_complete.json');assert receipt['all_pass'] and receipt['sources']==C.sources()
    R=C.P.SF.K.rows_lean();sets=C.P.SF.K.load_npz(C.ROOT/'data/.b75/sets.npz');results={};files=receipt['files']
    for unit in C.UNITS:
        for scenario in C.SCENARIOS:
            items=[r for r in files if r['unit']==unit and r['scenario']==scenario]
            arrays=[];names=[];base=None
            for f in items:
                assert C.sha(C.ROOT/f['path'])==f['sha256'];z=dict(np.load(C.ROOT/f['path']))
                if base is None:base=z
                else:
                    assert np.array_equal(base['gi'],z['gi']) and np.array_equal(base['phase'],z['phase'])
                names.append(f['family']+'|'+f['policy']);arrays.append(z['prediction'])
            prediction=np.column_stack(arrays);row=base['row'];exists=row>=0;safe=np.maximum(row,0)
            scopes={'all':base['phase']>=0}
            if scenario.startswith('gap'):
                scopes.update(blackout=base['phase']==1,recovery=base['phase']>=5,return_first=base['phase']==5,return_later=base['phase']>=6)
            if scenario=='free3000':
                scopes.update({C.PHASES[i]:base['phase']==i for i in (1,2,3,4)})
            for target in ('F','L5'):
                eligible=exists&sets['common_'+target][safe]&np.isfinite(R['tg_'+target][safe])
                for scope,mask in scopes.items():
                    take=np.flatnonzero(eligible&mask);key='|'.join((unit,scenario,target,scope))
                    if len(take)<30 or len(np.unique(R['clus'][row[take]]))<2:
                        results[key]={'status':'NOT READ: insufficient rows or clusters','rows':len(take)};continue
                    y=R['tg_'+target][row[take]];group=R['clus'][row[take]];seed=[133,zlib.crc32(key.encode())]
                    point,draws=summarize(prediction[take],y,group,seed);bounds=np.quantile(draws,[.025,.975],axis=0)
                    metrics={name:{'MSE_eV2':float(point[j]),'MSE_ci95':bounds[:,j].tolist(),'RMSE_eV':float(np.sqrt(point[j]))} for j,name in enumerate(names)}
                    pairs=[]
                    for name in names:
                        family,policy=name.split('|')
                        for ref in (family+'|observed',family+'|feedback',family+'|purge','GPfast|'+policy,'LSTM|'+policy,'shared|'+policy):
                            if ref in names and ref!=name and (name,ref) not in pairs:pairs.append((name,ref))
                    contrasts={}
                    for name,ref in pairs:
                        a,b=names.index(name),names.index(ref);v=100*(draws[:,a]/draws[:,b]-1);ci=np.quantile(v,[.025,.975])
                        contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[a]/point[b]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
                    results[key]={'status':'EVALUATED','rows':len(take),'clusters':len(np.unique(group)),'names':names,'seed':seed,'metrics':metrics,'contrasts':contrasts}
            C.progress('readout',unit=unit,scenario=scenario)
    result={'batch':'B133','scope':'Exploratory reused VAL; frozen full-prefix recursive operation; F/L5 report-derived targets; no TEST or model updates.',
        'sources':receipt['sources'],'receipt_sha256':C.sha(C.OUT/'replay_complete.json'),'results':results,
        'designs':{u:'EVALUATED; one stored fit per family, not all splits/initializations' for u in C.UNITS},
        'focused_LSTM_designs':{u:'EVALUATED' if u==C.UNITS[0] else 'NOT RUN: no corresponding focused checkpoint' for u in C.UNITS},
        'limits':['Conditional pointwise95% shot-cluster intervals,20000draws; no refit/checkpoint/selection/multiple-testing uncertainty.',
            'Feedback and switching are operational policies, not independent-observation Bayesian updates or formal stability proofs.',
            'Masking actual observed CES does not establish error at physically unobserved beam-off labels.',
            'Hybrid predictions are recursively fed back through their own buffers and neural states; no posthoc stitching of separate trajectories.',
            'Timing is batched CPU compute, not a qualified single-query10ms deployment latency.']}
    C.save(C.OUT/'readout.json',result);C.progress('readout_complete',scopes=len(results))
if __name__=='__main__':main()
