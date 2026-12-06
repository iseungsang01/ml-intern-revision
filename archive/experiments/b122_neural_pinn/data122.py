"""Causal actual-row collocation/endpoint data; no fabricated observations or TEST."""
import zlib
import numpy as np
import pandas as pd
import common122 as C


def build(unit):
    C.B.inputs_guard();z=C.B.prepared(unit)
    g=dict(np.load(C.ROOT/'data/.b73/grid.npz',allow_pickle=False))
    with np.load(C.ROOT/'data/.b73/rows.npz',allow_pickle=False) as stored:
        rows={k:stored[k] for k in ('gi','clus')}
    lookup=np.full(len(g['time']),-1,dtype='int64');lookup[rows['gi']]=np.arange(len(rows['gi']))
    invalid=set(C.read(C.ROOT/'data/.b79/checks/validity.json')['invalid_files'])
    power=np.full(len(g['time']),np.nan);raw_hashes={}
    for fid in z['identity']['manifest']['train']+z['identity']['manifest']['val']:
        if int(g['shot'][fid]) in invalid:continue
        path=C.ROOT/'data/nbi'/f"s{int(g['shot'][fid])}_NBI.csv"
        frame=pd.read_csv(path,usecols=['time','PNB_tot']);at=np.flatnonzero(g['fidx']==fid)
        assert len(frame)==len(at) and np.all(np.abs(frame['time'].to_numpy()-g['time'][at])<=1e-4)
        power[at]=frame['PNB_tot'].to_numpy();raw_hashes[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
    result={}
    ref_hashes={}
    for role in ('train','val'):
        look={r:{(s['fidx'],s['segment']):s for s in z[role][r]} for r in C.RULES}
        references={}
        common=None
        if role=='val':
            for rule in C.RULES:
                path=C.ROOT/'data/.b105/trees'/unit/(rule+'__F__val.npz')
                a=dict(np.load(path,allow_pickle=False));references[rule]=a
                common=set(a['idx'].tolist()) if common is None else common&set(a['idx'].tolist())
                ref_hashes[path.relative_to(C.ROOT).as_posix()]=C.sha(path)
        parts={k:[] for k in ('context','tau','anchor','forcing','truth','rule','segment','row_idx','cluster','gp_fair','gi','source_gi','mid_gi')}
        dropped=0
        for segment_id,s in enumerate(z[role]['D10']):
            fid,seg=s['fidx'],s['segment'];idx=s['gi'];n=len(idx)
            if int(g['shot'][fid]) in invalid:dropped+=1;continue
            labels=s['mask'][:,0]&np.isfinite(g['ti'][idx])
            if role=='val':labels &= np.isin(lookup[idx],list(common))
            fast=s['x'][:,:13]
            available=[]
            for rule in C.RULES:
                original=look[rule][(fid,seg)]
                has=original['x'][:,18]>.5
                age=np.expm1(original['x'][:,17].astype('float64'))
                positions=np.searchsorted(g['time'][idx],g['time'][idx]-age)
                positions=np.clip(positions,0,n-1)
                # Recover anchor using its exact elapsed-time and matching visible value;
                # float32 log-age can shift searchsorted by one, so choose nearest time.
                left=np.maximum(positions-1,0)
                target_time=g['time'][idx]-age
                use_left=np.abs(g['time'][idx[left]]-target_time)<np.abs(g['time'][idx[positions]]-target_time)
                positions=np.where(use_left,left,positions)
                ok=has&(positions<np.arange(n))
                observed=g['ti'][idx[positions]]
                expected=original['x'][:,16]*z['identity']['stats']['ti_sd']+z['identity']['stats']['ti_mu']
                assert np.allclose(observed[ok],expected[ok],rtol=1e-5,atol=.01)
                available.append((positions,ok))
                labels &= ok&(observed>0)
            hit=np.flatnonzero(labels)
            if not len(hit):continue
            # Keep the same actual target rows for all rules and all variants.
            good=np.ones(len(hit),bool)
            for a,ok in available:
                src=a[hit];mid=(src+hit)//2
                good &= np.isfinite(power[idx[hit]])&np.isfinite(power[idx[src]])&np.isfinite(power[idx[mid]])
                good &= (power[idx[hit]]>=0)&(power[idx[src]]>=0)&(power[idx[mid]]>=0)
            hit=hit[good]
            for rid,rule in enumerate(C.RULES):
                src=available[rid][0][hit];mid=(src+hit)//2
                assert (src<hit).all() and (src<=mid).all() and (mid<=hit).all()
                age=g['time'][idx[hit]]-g['time'][idx[src]]
                midage=g['time'][idx[mid]]-g['time'][idx[src]]
                a=g['ti'][idx[src]]/1000.
                p=np.column_stack([power[idx[hit]],power[idx[mid]],power[idx[src]]])/5.
                context=np.column_stack([fast[hit],fast[src],fast[mid],a,np.log1p(age),
                    np.log1p(np.r_[0.,np.diff(g['time'][idx])][hit]),p])
                assert context.shape==(len(hit),45)
                force=np.stack([np.column_stack([fast[at,9:].mean(1),fast[at,:9].mean(1),power[idx[at]]/5.])
                                for at in (hit,mid)],axis=1)
                ri=lookup[idx[hit]];assert (ri>=0).all()
                gp=np.zeros(len(hit))
                if role=='val':
                    ref=references[rule];order=np.argsort(ref['idx']);pos=np.searchsorted(ref['idx'][order],ri)
                    assert np.array_equal(ref['idx'][order[pos]],ri)
                    gp=ref['est'][order[pos]]
                    if gp.ndim==2:gp=gp[:,0]
                values={'context':context,'tau':np.column_stack([age,midage]),'anchor':a[:,None],
                    'forcing':force,'truth':g['ti'][idx[hit]],'rule':np.full(len(hit),rid),
                    'segment':np.full(len(hit),segment_id),'row_idx':ri,'cluster':rows['clus'][ri],'gp_fair':gp,
                    'gi':idx[hit],'source_gi':idx[src],'mid_gi':idx[mid]}
                for k,v in values.items():parts[k].append(v)
        result[role]={k:np.concatenate(v) for k,v in parts.items()}
        assert len(result[role]['truth'])>0
        for k in ('context','tau','anchor','forcing','truth','gp_fair'):assert np.isfinite(result[role][k]).all(),(role,k)
        assert set(result[role]['rule'])==set(range(7))
    slope=C.read(C.ROOT/'docs/paper/b121_feasibility.json')['units'][unit]['abs_dFdt_eV_per_s_normal']['q50_q90_q95_q99'][2]/1000.
    assert slope>0
    return result,{'unit':unit,'slope_bound_keV_per_s':slope,'prepared_sha256':z['artifact_sha256'],
        'raw_nbi_hashes':raw_hashes,'reference_hashes':ref_hashes,
        'manifest':z['identity']['manifest'],'heldout_TEST_constructed':False,
        'common_support':'Same anchored, valid-NBI, all-seven-rule rows per role; not full-campaign support',
        'physics':'Conditional-window trajectory; coordinate derivative holds the observed decision-prefix context fixed.'}


def epoch_indices(data,unit,epoch):
    segments=np.unique(data['segment']);rng=np.random.default_rng([C.SEED,epoch,zlib.crc32(unit.encode())])
    choices=rng.integers(0,7,len(segments));selected=choices[np.searchsorted(segments,data['segment'])]
    take=np.flatnonzero(data['rule']==selected)
    np.random.default_rng([C.SEED,epoch,122]).shuffle(take)
    return take
