"""Independent real-grid CPU replay, cohort and ensemble-statistics audit."""
import argparse
import math
import os
from pathlib import Path
import numpy as np
import torch
import run154 as R


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,(float,np.floating)):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7),(a,b)
    else:assert a==b,(a,b)


def independent_statistics(y,pred,groups,seed):
    names=list(pred);squared=np.stack([(pred[k]-y)**2 for k in names],1)
    unique=np.unique(groups)
    if len(y)<30 or len(unique)<2:return {'status':'NOT READ','rows':len(y),'clusters':len(unique)}
    counts=np.array([np.sum(groups==k) for k in unique])
    sums=np.stack([squared[groups==k].sum(0) for k in unique])
    rng=np.random.default_rng(seed);draw=[]
    for _ in range(200):
        w=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=100)
        draw.append(np.einsum('bc,cm->bm',w,sums)/np.einsum('bc,c->b',w,counts)[:,None])
    draw=np.concatenate(draw);mse=squared.mean(0);metrics={};contrasts={}
    for j,k in enumerate(names):
        err=pred[k]-y
        metrics[k]={'MSE_eV2':float(mse[j]),'MSE_ci95':np.percentile(draw[:,j],[2.5,97.5]).tolist(),
                    'RMSE_eV':float(math.sqrt(mse[j])),'MAE_eV':float(np.mean(np.abs(err))),'bias_eV':float(np.mean(err))}
        if k!='ensemble':
            ci=np.percentile(100*(draw[:,-1]-draw[:,j])/draw[:,j],[2.5,97.5])
            contrasts['ensemble_vs_'+k]={'MSE_change_percent':float(100*(mse[-1]-mse[j])/mse[j]),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
    return {'status':'EVALUATED','rows':len(y),'clusters':len(unique),'metrics':metrics,'contrasts':contrasts}


def main(commit):
    R.C.pins();torch.set_num_threads(1)
    receipt=R.sources(commit);report=R.O.load(R.OUT/'report.json')
    assert report['sources']==receipt
    for n,h in report['artifacts'].items():assert R.sha(R.OUT/n)==h
    cohort=R.O.load(R.OUT/'cohorts.json');m=cohort['manifests']
    universe={x for a in m.values() for r in ('train','val','test') for x in a[r]}
    train={x for a in m.values() for x in a['train']};val={x for a in m.values() for x in a['val']}
    assert cohort['files']=={'H':sorted(universe-train),'S':sorted(universe-train-val)}
    ctx=R.O.D.Context();G=ctx.G;d=dict(np.load(R.OUT/'predictions.npz'))
    chunks=[]
    for fid in cohort['files']['H']:
        rows=np.flatnonzero(G['fidx']==fid)
        chunks.extend(rows[G['seg'][rows]==s] for s in np.unique(G['seg'][rows]))
    gi=np.concatenate(chunks);assert np.array_equal(gi,d['gi'])
    assert np.array_equal(d['truth'],G['ti'][gi],equal_nan=True) and np.array_equal(d['fidx'],G['fidx'][gi])
    eligible=np.isfinite(G['ti'][gi])&(ctx.lookup[gi]>=0)
    bundle=torch.load(R.OUT/'ensemble.pt',map_location='cpu',weights_only=False)
    assert bundle['units']==R.UNITS and bundle['weights']==[.25]*4 and bundle['output_unit']=='eV'
    member_checks={}
    for u in R.UNITS:
        R.state('independent_CPU_replay',unit=u)
        stats,manifest,model,identity=R.stats_and_model(u,'cpu')
        assert identity==report['member_artifacts'][u]==bundle['members'][u]['identity']
        assert stats==bundle['members'][u]['stats']
        assert all(torch.equal(v,bundle['members'][u]['state_dict'][k]) for k,v in model.state_dict().items())
        assert not set(cohort['files']['H'])&set(manifest['train'])
        f8=ctx.ctx.FE.window(manifest['train']);eligible &= np.isfinite(f8[gi]).all(1);del f8
        replay=[]
        with torch.inference_mode():
            for rows in chunks:
                x=np.zeros((len(rows),35),np.float32)
                for col in range(13):
                    raw=G['fast'][rows,col].astype(np.float32).astype(np.float64)
                    z=(raw-stats['fast_mu'][col])/stats['fast_sd'][col]
                    x[:,col]=np.where(np.isfinite(z),z,0.)
                for k in range(1,len(rows)):
                    x[k,15]=np.log1p(G['time'][rows[k]]-G['time'][rows[k-1]])
                p=model(torch.from_numpy(x)[None])[0,:,0].numpy().astype(np.float64)*stats['ti_sd']+stats['ti_mu'];replay.append(p)
        a=np.concatenate(replay)
        difference=np.max(np.abs(a-d[u]))/stats['ti_sd']
        assert np.allclose((a-stats['ti_mu'])/stats['ti_sd'],(d[u]-stats['ti_mu'])/stats['ti_sd'],atol=1e-4,rtol=1e-4),u
        member_checks[u]={'all_pass':True,'max_normalized_CPU_difference':float(difference)}
    assert np.array_equal(eligible,d['eligible'])
    independent_mean=np.zeros(len(gi),np.float64)
    for u in R.UNITS:independent_mean+=d[u]/len(R.UNITS)
    assert np.allclose(independent_mean,d['ensemble'],atol=1e-10,rtol=1e-12)
    assert np.array_equal(d['group'][eligible],ctx.R['clus'][ctx.lookup[gi[eligible]]])
    pred={k:d[k] for k in [*R.UNITS,'ensemble']}
    for name,files in cohort['files'].items():
        mask=eligible&np.isin(G['fidx'][gi],files)
        rebuilt=independent_statistics(d['truth'][mask],{k:v[mask] for k,v in pred.items()},d['group'][mask],[154,ord(name)])
        rebuilt['assigned_discharges']=len(files);rebuilt['scored_discharges']=len(np.unique(G['fidx'][gi][mask]))
        close(rebuilt,report['results'][name])
    assert R.sources(commit)==receipt
    raw=R.sha(R.OUT/'report.json')
    checks={'all_pass':True,'report_sha256':raw,'members':member_checks,'common_cohorts_no_member_TRAIN':True,
            'support_inputs_eV_mean_and_statistics_recomputed':True,'S_excludes_all_member_VAL':True}
    R.save(R.OUT/'checks.json',checks)
    destination=R.ROOT/'docs/paper/evidence';destination.mkdir(parents=True,exist_ok=True)
    (destination/'b154_cross_design.json').write_bytes((R.OUT/'report.json').read_bytes())
    (destination/'b154_checks.json').write_bytes((R.OUT/'checks.json').read_bytes())
    lines=['# Frozen V1-V4 TCN ensemble on common unseen cohorts','',
           'Primary S excludes all member TRAIN and VAL; secondary H excludes all member TRAIN. Cohorts overlap. Exploratory, not a certified untouched historical TEST.','',
           '| Cohort | Reference member | Ensemble MSE change % [95% interval] | Excludes zero |','|---|---|---|---|']
    for name,row in report['results'].items():
        if row['status']!='EVALUATED':lines.append('| '+name+' | NOT READ | NOT READ | NOT READ |');continue
        for k,v in row['contrasts'].items():lines.append(f"| {name} | {k} | {v['MSE_change_percent']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    (R.ROOT/'docs/paper/b154_cross_design.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    R.save(R.OUT/'complete.json',{'all_pass':True,'report_sha256':raw,'checks_sha256':R.sha(R.OUT/'checks.json'),'sources':receipt})
    print('B154 VERIFIED_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);main(p.parse_args().commit)
