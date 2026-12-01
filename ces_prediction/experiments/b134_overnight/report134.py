"""Locked VAL supports, direct-observation references and matched learning contrasts."""
import common134 as C
import numpy as np,zlib
from report133 import summarize

def scopes(phase,scenario):
    result={'all':phase>=0}
    if scenario.startswith('gap'):result.update(blackout=phase==1,recovery=phase>=5,return_first=phase==5,return_later=phase>=6)
    if scenario=='free3000':result.update({C.B.PHASES[i]:phase==i for i in (1,2,3,4)})
    return result

def load_scope(unit,scenario,complete,baseline):
    new=[v for v in complete['files'] if v['unit']==unit and v['scenario']==scenario]
    old=[v for v in baseline['files'] if v['unit']==unit and v['scenario']==scenario and v['policy']=='observed' and v['family'] not in C.B.HYBRIDS]
    arrays=[];names=[];records=[]
    for rec in new+old:
        path=C.ROOT/rec['path'];assert C.sha(path)==rec['sha256'];z=dict(np.load(path))
        if arrays:assert np.array_equal(arrays[0]['gi'],z['gi']) and np.array_equal(arrays[0]['phase'],z['phase'])
        arrays.append(z);records.append(rec)
        names.append((rec['variant']+'|'+rec['policy']) if 'variant' in rec else 'frozen_'+rec['family']+'|observed')
    return arrays,names,records

def main():
    C.env();complete=C.load(C.OUT/'complete.json');assert complete['all_pass'] and complete['sources']==C.sources()
    base=C.load(C.B.OUT/'replay_complete.json');R=C.B.P.SF.K.rows_lean();sets=C.B.P.SF.K.load_npz(C.ROOT/'data/.b75/sets.npz');results={}
    for unit in C.UNITS:
        for scenario in C.SCENARIOS:
            arrays,names,records=load_scope(unit,scenario,complete,base);z=arrays[0];row=z['row'];rr=np.maximum(row,0)
            pred=np.column_stack([a['prediction'] for a in arrays]);assert np.isfinite(pred).all()
            for target in ('F','L5'):
                for scope,mask in scopes(z['phase'],scenario).items():
                    take=np.flatnonzero((row>=0)&sets['common_'+target][rr]&np.isfinite(R['tg_'+target][rr])&mask)
                    key='|'.join((unit,scenario,target,scope))
                    if len(take)<30 or len(np.unique(R['clus'][row[take]]))<2:
                        results[key]={'status':'NOT READ: insufficient rows or clusters','rows':len(take)};continue
                    y=R['tg_'+target][row[take]];seed=[134,zlib.crc32(key.encode())]
                    point,draws=summarize(pred[take],y,R['clus'][row[take]],seed);ci=np.percentile(draws,[2.5,97.5],axis=0)
                    metrics={name:{'MSE_eV2':float(point[j]),'MSE_ci95':ci[:,j].tolist(),'RMSE_eV':float(np.sqrt(point[j]))} for j,name in enumerate(names)}
                    contrasts={};direct=[name for name in names if name.startswith('frozen_')];gates={}
                    for a,name in enumerate(names):
                        if name.startswith('frozen_'):continue
                        refs=['frozen_GPfast|observed']
                        if name.startswith('TRAIN_mixture'):refs=[v for v in names if not v.startswith('TRAIN_mixture')]
                        else:
                            family,rest=name.split('_trained_');policy=rest.split('|')[1]
                            refs+=['frozen_'+family+'|observed',family+'_trained_observed|'+policy]
                        for ref in dict.fromkeys(refs):
                            if ref==name or ref not in names:continue
                            b=names.index(ref);v=100*(draws[:,a]/draws[:,b]-1);bounds=np.percentile(v,[2.5,97.5])
                            contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[a]/point[b]-1)),'ci95':bounds.tolist(),'excludes_zero':bool(bounds[0]>0 or bounds[1]<0)}
                        if name.startswith('TRAIN_mixture'):
                            gates[name]={'exploratory_followup_support':all(contrasts[name+'_vs_'+ref]['ci95'][1]<0 for ref in refs),'deployment_adopted':False,'single_query_latency_qualified':False}
                    results[key]={'status':'EVALUATED','rows':len(take),'clusters':len(np.unique(R['clus'][row[take]])),'names':names,'seed':seed,'metrics':metrics,'contrasts':contrasts,'hybrid_screen':gates}
            C.progress('readout',unit=unit,scenario=scenario)
    result={'batch':'B134','scope':'Exploratory reused VAL: actual native LSTM/TCN fine-tuning and GP residual-tree refits; matched observed/own-feedback training; TRAIN-only full-trajectory blend selection. No new TEST.',
        'sources':complete['sources'],'complete_sha256':C.sha(C.OUT/'complete.json'),'results':results,'choices':complete['choices'],'fits':complete['fits'],'device':complete['device'],
        'limits':['One stored starting checkpoint and one adaptation seed per family/design; all four designs reported separately.',
            'Paired budget-limited continuation, not guaranteed convergence; fixed last complete epoch without VAL checkpoint selection.',
            'Adaptation-holdout clusters were seen in original pretraining and normalization; TRAIN-only mixture selection is not whole-pipeline OOF.',
            'GP one-pass exposure data use frozen original teacher; final trained GP is evaluated through its own complete trajectory, not claimed distribution-matched fixed point.',
            'Conditional pointwise95% cluster intervals omit selection/refit/multiplicity uncertainty; reused evaluation is not untouched confirmation.',
            'Fixed ordinary/direct baselines remain; no recursive-only fusion adoption or single-query10ms claim.']}
    C.save(C.OUT/'readout.json',result)
if __name__=='__main__':main()
