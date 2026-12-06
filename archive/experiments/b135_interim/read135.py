"""Registered interim cached-prediction readout; no inference, fits or producer edits."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import sys,json,subprocess,time,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b134_overnight'))
import common134 as C
import numpy as np
OUT=ROOT/'data/.b135/interim'
def run():
    OUT.mkdir(exist_ok=True);assert not (OUT/'started.json').exists(),'No blind readout retry'
    sources={}
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B135_ADDENDUM1.md'):
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');sources[rel]=C.sha(p)
    records=C.load(ROOT/'data/.b135/files_partial.json');C.save(OUT/'started.json',{'started':time.time(),'sources':sources,'snapshot':records})
    G=C.B.P.SF.K.grid_lean(('ti','fidx'));R=C.B.P.SF.K.rows_lean();lookup=np.full(len(G['ti']),-1,dtype=int);lookup[R['gi']]=np.arange(len(R['gi']))
    results={};count_intervals=0
    bins={'all':(-1e-8,np.inf),'0_100ms':(-1e-8,.1),'100_500ms':(.1,.5),'500_1000ms':(.5,1.),'1000_3000ms':(1.,3.),'3000ms_plus':(3.,np.inf)}
    for unit in C.UNITS:
        for mode in ('ZERO','PRIOR_LOOP','ORACLE_SINGLE','ORACLE_PREFIX'):
            items=[r for r in records if r['unit']==unit and r['mode']==mode]
            if not items:
                results[unit+'|'+mode]={'status':'NOT RUN: predictions not yet saved'};continue
            arrays=[]
            for r in items:
                assert C.sha(ROOT/r['path'])==r['sha256'];z=dict(np.load(ROOT/r['path'],allow_pickle=False))
                if arrays:assert all(np.array_equal(z[k],arrays[0][k]) for k in ('gi','eligible','horizon','real_consumed'))
                if mode in ('ZERO','PRIOR_LOOP'):assert not z['real_consumed'].any()
                arrays.append(z)
            a=arrays[0];names=[r['model'] for r in items];pred=np.column_stack([v['prediction'] for v in arrays]);gi=a['gi'];rr=lookup[gi]
            for scope,(lo,hi) in bins.items():
                key='|'.join((unit,mode,scope));take=np.flatnonzero(a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi));assert (rr[take]>=0).all()
                groups,inv=np.unique(R['clus'][rr[take]],return_inverse=True);n=len(groups)
                if len(take)<30 or n<2:results[key]={'status':'NOT READ','rows':len(take),'clusters':n};continue
                err=pred[take]-G['ti'][gi[take],None];e=err**2;assert np.isfinite(e).all();point=e.mean(0);counts=np.bincount(inv,minlength=n)
                sums=np.column_stack([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]);other=np.zeros_like(sums);np.add.at(other,inv,e)
                assert np.allclose(sums,other,rtol=1e-12,atol=1e-5) and np.allclose(point,sums.sum(0)/len(take),rtol=1e-10)
                rng=np.random.default_rng([135,zlib.crc32(key.encode())]);draws=[];independent=[]
                for _ in range(40):
                    w=rng.multinomial(n,np.full(n,1/n),size=500);draws.append((w@sums)/(w@counts)[:,None]);independent.append(np.einsum('bg,gm->bm',w,other)/np.einsum('bg,g->b',w,counts)[:,None])
                draws=np.concatenate(draws);independent=np.concatenate(independent);contrasts={}
                for j,name in enumerate(names):
                    for ref in ('fast_HGB','TRAIN_mean','shared_GP_direct'):
                        if ref not in names or name==ref:continue
                        k=names.index(ref);bounds=np.quantile(100*(draws[:,j]/draws[:,k]-1),[.025,.975]);check=np.percentile(100*(independent[:,j]/independent[:,k]-1),[2.5,97.5]);assert np.allclose(bounds,check,rtol=1e-8,atol=1e-8)
                        contrasts[name+'_vs_'+ref]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':bounds.tolist(),'excludes_zero':bool(bounds[0]>0 or bounds[1]<0)};count_intervals+=1
                results[key]={'status':'INTERIM EVALUATED','rows':len(take),'shots':int(len(np.unique(G['fidx'][gi[take]]))),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'RMSE_eV':float(np.sqrt(point[j])),'bias_eV':float(err[:,j].mean())} for j,name in enumerate(names)},'contrasts':contrasts}
    result={'scope':'Author-requested interim frozen model readout; ongoing native fits unchanged. F only, saved reused internal VAL, full producer audit pending.','sources':sources,'prediction_snapshot':records,'results':results,'intervals':count_intervals,'created':time.time()}
    C.save(ROOT/'docs/paper/b135_interim.json',result);C.save(ROOT/'docs/paper/b135_interim_checks.json',{'interim_statistics_passed':True,'full_B135_audit':'PENDING','intervals':count_intervals,'result_sha256':C.sha(ROOT/'docs/paper/b135_interim.json'),'checks':['artifact hashes and matched rows','zero actual CES counts','independent sums/raw points/bootstrap intervals']})
    lines=['# B135 interim F-only results','',result['scope'],'','Negative MSE change indicates smaller error than named reference. Native training results are NOT RUN until saved/evaluated.','', '| Scope | Pair | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in results.items():
        if r['status'].startswith('NOT'):lines.append('| '+key+' | '+r['status']+' | - | - | - |')
        for pair,v in r.get('contrasts',{}).items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    (ROOT/'docs/paper/b135_interim.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    C.save(OUT/'complete.json',{'interim_statistics_passed':True,'intervals':count_intervals,'ended':time.time()})
    print(json.dumps({'interim_scopes':len(results),'intervals':count_intervals}))
if __name__=='__main__':run()
