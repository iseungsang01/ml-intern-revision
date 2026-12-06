"""Registered shared-observed fixed-reference readout of existing B133 predictions."""
import os,sys,time,subprocess,traceback,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b133_recursive'));sys.path.insert(0,str(HERE.parent/'b133_schema'))
import adapter133
import common133 as C
import numpy as np
OUT=C.OUT/'shared_reference'

def run():
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(C.PINS);OUT.mkdir(exist_ok=True);assert not (OUT/'started.json').exists(),'No blind retry'
    sources=C.sources()
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B133_ADDENDUM4.md'):
        rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');sources[rel]=C.sha(p)
    C.save(OUT/'started.json',{'started':time.time(),'sources':sources,'pid':os.getpid()})
    while not (C.OUT/'publication.json').exists():
        state=C.load(C.OUT/'workflow/status.json')
        if state['state']=='failed':raise RuntimeError('Original B133 failed; no additive readout')
        C.save(OUT/'status.json',{'phase':'waiting_for_original_audit_and_publication','updated':time.time(),'pid':os.getpid()});time.sleep(10)
    publication=C.load(C.OUT/'publication.json');assert publication['complete']
    base=C.load(C.OUT/'readout.json');audit=C.load(C.OUT/'audit.json');receipt=C.load(C.OUT/'replay_complete.json')
    assert audit['all_pass'] and audit['report_sha256']==C.sha(C.OUT/'readout.json')
    assert publication['report_sha256']==C.sha(ROOT/'docs/paper/b133_recursive.json')
    for rel,h in receipt['inputs'].items():assert C.sha(ROOT/rel)==h
    R=C.P.SF.K.rows_lean();sets=C.P.SF.K.load_npz(ROOT/'data/.b75/sets.npz');results={};intervals=0
    for key,record in base['results'].items():
        if record['status']!='EVALUATED':results[key]={'status':record['status']};continue
        unit,scenario,target,scope=key.split('|');items=[v for v in receipt['files'] if v['unit']==unit and v['scenario']==scenario]
        vals=[]
        for v in items:
            assert C.sha(ROOT/v['path'])==v['sha256'];vals.append(dict(np.load(ROOT/v['path'])))
        assert all(np.array_equal(vals[0][k],v[k]) for v in vals[1:] for k in ('gi','row','phase'))
        phase=vals[0]['phase'];row=vals[0]['row'];safe=np.maximum(row,0)
        mask={'all':phase>=0,'blackout':phase==1,'recovery':phase>=5,'return_first':phase==5,'return_later':phase>=6}.get(scope)
        if mask is None:mask=phase==next(k for k,v in C.PHASES.items() if v==scope)
        take=np.flatnonzero(mask&(row>=0)&sets['common_'+target][safe]&np.isfinite(R['tg_'+target][safe]));rr=row[take]
        assert len(take)==record['rows'];groups,inv=np.unique(R['clus'][rr],return_inverse=True);n=len(groups)
        names=[v['family']+'|'+v['policy'] for v in items];assert names==record['names']
        e=np.column_stack([(v['prediction'][take]-R['tg_'+target][rr])**2 for v in vals])
        sums=np.column_stack([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]);count=np.bincount(inv,minlength=n)
        check=np.zeros_like(sums);np.add.at(check,inv,e);assert np.allclose(sums,check,atol=1e-5,rtol=1e-12)
        point=sums.sum(0)/len(take);assert all(np.isclose(point[j],record['metrics'][name]['MSE_eV2'],rtol=1e-10) for j,name in enumerate(names))
        rng=np.random.default_rng([1334,zlib.crc32(key.encode())]);samples=[];independent=[]
        for _ in range(40):
            w=rng.multinomial(n,np.repeat(1/n,n),size=500);samples.append((w@sums)/(w@count)[:,None])
            independent.append(np.einsum('bg,gm->bm',w,check)/np.einsum('bg,g->b',w,count)[:,None])
        samples=np.concatenate(samples);independent=np.concatenate(independent);contrasts={};gates={}
        references=[names.index('shared|observed')]
        for a,name in enumerate(names):
            for b in references:
                if a==b:continue
                assert names[b]=='shared|observed'
                values=100*(samples[:,a]/samples[:,b]-1);bounds=np.percentile(values,[2.5,97.5])
                other=np.quantile(100*(independent[:,a]/independent[:,b]-1),[.025,.975]);assert np.allclose(bounds,other,rtol=1e-8,atol=1e-8)
                p=float(100*(point[a]/point[b]-1));assert np.isclose(p,100*(e[:,a].mean()/e[:,b].mean()-1),atol=1e-8)
                contrasts[name+'_vs_'+names[b]]={'MSE_change_percent':p,'ci95':bounds.tolist(),'excludes_zero':bool(bounds[0]>0 or bounds[1]<0)};intervals+=1
        results[key]={'rows':len(take),'clusters':n,'contrasts':contrasts,'reference':'shared|observed'}
        C.save(OUT/'status.json',{'phase':'paired_direct_references','scope':key,'intervals':intervals,'updated':time.time(),'pid':os.getpid()})
    result={'scope':'Exploratory all saved B133 candidates versus fixed shared|observed, all four designs and original supports; no new fits/predictions/TEST.',
        'sources':sources,'base_audit_sha256':C.sha(C.OUT/'audit.json'),'results':results,'independent_intervals':intervals}
    C.save(ROOT/'docs/paper/b133_shared_reference.json',result)
    lines=['# B133 all candidates relative to shared observed-only GP+fast','',result['scope'],'','No fusion deployment decision; no untouched confirmation or qualified single-query latency.','',
        '| Scope | Candidate | Reference | MSE change % | 95% interval | Excludes zero |','|---|---|---|---:|---|---|']
    for key,r in results.items():
        for pair,v in r.get('contrasts',{}).items():
            a,b=pair.split('_vs_')
            assert b=='shared|observed'
            lines.append(f"| {key} | {a} | {b} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    (ROOT/'docs/paper/b133_shared_reference.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    C.save(ROOT/'docs/paper/b133_shared_checks.json',{'all_pass':True,'intervals':intervals,'result_sha256':C.sha(ROOT/'docs/paper/b133_shared_reference.json'),'scope':'Original audited supports and points, independent aggregations/intervals; original inference audit reused.'})
    C.save(OUT/'status.json',{'state':'verified_complete','updated':time.time(),'intervals':intervals})
if __name__=='__main__':
    try:run()
    except BaseException:
        C.save(OUT/'status.json',{'state':'failed','updated':time.time(),'traceback':traceback.format_exc()});raise
