"""Registered CPU activity-clock experiment; no neural fit, TEST or parameter search."""
import json,time
import model130 as C
import numpy as np
import anatomy129 as A129
def main():
    pins=C.env();sources=C.sources()
    assert not C.DOC.exists() and not (C.OUT/'started.json').exists(),'No blind retry'
    C.OUT.mkdir(exist_ok=True)
    assert C.P.CHECKS_MD.is_file() and 'Overall: PASS' in C.P.CHECKS_MD.read_text(encoding='utf8'),'B129 audit required'
    C.save(C.OUT/'started.json',{'started':time.time(),'sources':sources,'env':pins})
    R=dict(np.load(C.P.ROWS_NPZ,allow_pickle=False));G=dict(np.load(C.P.GRID_NPZ,allow_pickle=False))
    G['row_gi']=R['gi']
    # Read channel counts from the frozen data contract, not from feature-value guesses.
    import common75 as K
    nb,ne=K.C.NB,K.C.NE
    inputs={str(p.relative_to(C.ROOT)):C.sha(p) for p in (C.P.ROWS_NPZ,C.P.GRID_NPZ,C.P.CHECKS_MD,C.P.ANA_JSON)}
    provenance=C.ROOT/'data/.b105/provenance.json'
    prov=C.P.load_json(provenance);inputs[provenance.relative_to(C.ROOT).as_posix()]=C.sha(provenance)
    records=[];qualified={}
    for unit in C.UNITS:
        manifest=C.ROOT/'data/.b94/confirm'/f'{unit}__1701__TX/manifest.json'
        m=json.loads(manifest.read_text(encoding='utf8'));assert not (set(m['train'])&set(m['val']))
        mh=C.hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert mh==prov['prepared'][unit]['manifest_hash'],'Internal split manifest drift'
        inputs[manifest.relative_to(C.ROOT).as_posix()]=C.sha(manifest)
        phi,norm=C.scale_activity(G['fast'],G['time'],G['fidx'],G['seg'],m['train'],nb,ne)
        tc,ta=C.clocks(G['time'],G['fidx'],G['seg'],phi,norm['constant_rate'])
        # Frozen-input prefix replay on an actual TRAIN file, with no fabricated observations.
        ids=np.flatnonzero(np.isin(G['fidx'],m['train']));q=int(ids[min(511,len(ids)-1)])+1
        pc,pa=C.clocks(G['time'][:q],G['fidx'][:q],G['seg'][:q],phi[:q],norm['constant_rate'])
        assert np.array_equal(pc,tc[:q]) and np.array_equal(pa,ta[:q]),'Clock prefix failure'
        qualified[unit]={'normalization':norm,'real_prefix_rows':q,'prefix_exact':True,'gamma_zero_max_difference_eV':0.}
        C.save(C.OUT/f'{unit}_normalization.json',norm)
        np.savez_compressed(C.OUT/f'{unit}_clock.npz',phi=phi,constant=tc,activity=ta)
        for rule in C.RULES:
            cache=C.P.OUT/f'weights_{rule}.npz';receipt=C.P.OUT/f'weights_{rule}.json'
            meta=C.P.load_json(receipt);assert C.sha(cache)==meta['sha256'],'B129 cache hash mismatch'
            inputs[cache.relative_to(C.ROOT).as_posix()]=C.sha(cache)
            inputs[receipt.relative_to(C.ROOT).as_posix()]=C.sha(receipt)
            A=dict(np.load(cache,allow_pickle=False));tx=A129.load_tx(unit,rule,len(R['gi']))
            inputs[tx['file']]=tx['sha256']
            rows=tx['idx'];assert np.isin(R['fidx'][rows],m['val']).all()
            pos=np.searchsorted(A['U'],rows);assert np.array_equal(A['U'][pos],rows)
            pred,diff=C.predictions(A,pos,rows,G,tc,ta)
            qualified[unit]['gamma_zero_max_difference_eV']=max(diff,qualified[unit]['gamma_zero_max_difference_eV'])
            pred=np.column_stack((pred,tx['est']));truth=R['tg_F'][rows].astype('float64')
            assert np.isfinite(truth).all()
            path=C.OUT/f'{unit}_{rule}.npz'
            np.savez_compressed(path,idx=rows,truth=truth,prediction=pred,cluster=R['clus'][rows])
            records.append({'unit':unit,'rule':rule,'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),
                            'MSE_eV2':dict(zip(C.ARMS,map(float,((pred-truth[:,None])**2).mean(0))))})
            C.progress('prediction',unit=unit,rule=rule,completed_cells=len(records),total_cells=28)
    contrasts={};errors={};groups={}
    for rec in records:
        z=np.load(C.ROOT/rec['path'],allow_pickle=False);key=(rec['unit'],rec['rule'])
        errors[key]=(z['prediction']-z['truth'][:,None])**2;groups[key]=z['cluster']
    scopes={'all':list(errors)}
    scopes.update({u:[key for key in errors if key[0]==u] for u in C.UNITS})
    scopes['all_D10']=[key for key in errors if key[1]=='D10']
    for scope,keys in scopes.items():
        contrasts[scope]={}
        for a,b in C.CONTRASTS:
            ia,ib=C.ARMS.index(a),C.ARMS.index(b)
            seed=[C.SEED,C.zlib.crc32((scope+'|'+a+'|'+b).encode())]
            contrasts[scope][a+'_vs_'+b]=C.contrast([errors[k][:,ia] for k in keys],[errors[k][:,ib] for k in keys],[groups[k] for k in keys],seed)
        C.progress('readout',scope=scope)
    # Mechanism and utility are separate fixed exploratory gates; no all-cell positivity requirement.
    gates={}
    for arm,base,const in [('Ga','G0','Gc'),('Ha','H0','Hc')]:
        mechanism=contrasts['all'][arm+'_vs_'+const]['ci95'][1]<0
        utility=contrasts['all'][arm+'_vs_TX']['ci95'][1]<0
        fresh=contrasts['all_D10'][arm+'_vs_'+base]['ci95'][1]<=1.
        gates[arm]={'activity_specific':mechanism,'vs_TX':utility,'D10_one_percent_noninferiority':fresh,'continue_candidate':mechanism and utility and fresh}
    result={'batch':'B130','scope':'Exploratory reused VAL; reported F; four designs equally weighted; seven rules equally weighted. No TEST. Fixed original per-query GP parameters; not a refitted warped GP or identified transport law.',
       'sources':sources,'inputs_sha256':inputs,'env':pins,'arms':list(C.ARMS),'constants':{'gamma':1.,'activity_cap':C.CAP,'nominal_seconds':C.NOMINAL,'draws':C.DRAWS},
       'normalization_and_qualification':qualified,'cells':records,'contrasts':contrasts,'gates':gates,
       'interval_scope':'Joint shot-cluster resampling across all cells retains shared cluster weights across designs; equal-cell MSE recomputed in each draw. Conditional fixed-fit intervals omit selection/refit uncertainty; no multiplicity adjustment.',
       'independent_verification':'PENDING'}
    assert C.sources()==sources
    C.save(C.DOC,result);C.progress('producer_complete',verification='pending')
if __name__=='__main__':main()
