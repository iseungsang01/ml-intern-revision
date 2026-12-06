"""Frozen latest TCN versus ordinary actual-history GP+fast, no fits."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,copy,time,subprocess,traceback,zlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_zero_ces'));import run135 as O
sys.path.insert(0,str(HERE.parent/'b133_recursive'));import engine133 as E
np=O.np;torch=O.torch;OUT=ROOT/'data/.b145'


def sources():
    result=dict(O.load(ROOT/'data/.b136/complete.json')['sources'])
    old=O.load(ROOT/'data/.b133/replay_complete.json');result.update(old['sources'])
    for rel,h in result.items():assert O.sha(ROOT/rel)==h,rel
    for p in (Path(__file__),HERE.parent/'PREREGISTRATION_B145.md'):
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==head.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def status(phase,**kw):O.save(OUT/'status.json',{'phase':phase,'updated':time.time(),'pid':os.getpid(),**kw})


def inputs(ctx,s):
    gi=s['gi'];tm=ctx.G['time'][gi];values=ctx.G['ti'][gi];history=[];xx=[]
    for j in range(len(gi)):
        if j and np.isfinite(values[j-1]):history.append((j-1,float(values[j-1]),s['x'][j-1,:13].copy(),int(gi[j-1]),False));history=history[-16:]
        row=O.D.nn_row(s['x'][j],history,history,j,tm,'observed',ctx.stats)
        independent=s['x'][j].copy();independent[16:19]=0;independent[22:35]=0
        seen=np.flatnonzero(np.isfinite(values[:j]))
        if len(seen):
            a=int(seen[-1]);assert a<j
            independent[16]=(float(values[a])-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];independent[17]=np.log1p(max(0.,tm[j]-tm[a]));independent[18]=1;independent[22:35]=s['x'][a,:13]
        assert np.array_equal(row,independent),'Observed input slots differ'
        xx.append(row)
    return np.asarray(xx,np.float32)


def vector(ctx,segments,model):
    out=[];model=model.cpu().eval()
    with torch.inference_mode():
        for start in range(0,len(segments),8):
            ss=segments[start:start+8];lengths=[len(s['gi']) for s in ss];x=np.zeros((len(ss),max(lengths),35),np.float32)
            for i,s in enumerate(ss):x[i,:lengths[i]]=inputs(ctx,s)
            p=model(torch.from_numpy(x)).numpy()[...,0].astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu']
            out.extend(p[i,:n].copy() for i,n in enumerate(lengths))
    return np.concatenate(out)


def main():
    assert os.name=='posix' and ROOT==Path('/home/elicer/extra_jobs/kstar_ces/repo')
    OUT.mkdir(exist_ok=True);assert not (OUT/'started.json').exists(),'No blind replay retry';receipt=sources();O.save(OUT/'started.json',{'sources':receipt,'optimization_steps':0})
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);os.environ['CES_B145_SCOPE']='F_ONLY_LATEST_FROZEN_ORDINARY_EVAL'
    torch.set_num_threads(1);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    audit=O.load(ROOT/'data/.b133/audit.json');assert audit['all_pass'] and audit['report_sha256']==O.sha(ROOT/'data/.b133/readout.json')
    proof=O.load(ROOT/'docs/paper/b136_checks.json');assert proof['all_pass'] and proof['report_sha256']==O.sha(ROOT/'docs/paper/b136_enhance.json')
    old=O.load(ROOT/'data/.b133/replay_complete.json');done=O.load(ROOT/'data/.b136/complete.json');ctx=O.D.Context();records=[]
    E.C.progress=lambda phase,**kw:status('prefix_'+phase,**kw)
    for unit in O.UNITS:
        status('inputs_and_replay',unit=unit);ctx.unit(unit);ctx.G['ti']=ctx.G['ti'].copy();ss=ctx.prepared['val']['D10'];models=ctx.models(unit);original=models['TCN'].eval()
        prefix=[{**s,'gi':s['gi'][:170],'x':s['x'][:170]} for s in ctx.prepared['train']['D10'] if len(s['gi'])>=170][:2];assert len(prefix)==2
        a=vector(ctx,prefix,original);b=E.replay(ctx,prefix,models,'TCN','normal','observed')[0]
        assert np.allclose(a,np.concatenate(b),atol=.1,rtol=1e-4)
        s=prefix[0];cut=min(51,len(s['gi'])-1);before=inputs(ctx,s)[:cut+1].copy();idx=s['gi'][cut:];saved=ctx.G['ti'][idx].copy();ctx.G['ti'][idx]=saved[::-1]
        try:assert np.array_equal(before,inputs(ctx,s)[:cut+1])
        finally:ctx.G['ti'][idx]=saved
        refs={}
        for family in ('GPfast','shared','TCN'):
            item=next(v for v in old['files'] if v['unit']==unit and v['scenario']=='normal' and v['policy']=='observed' and v['family']==family)
            assert O.sha(ROOT/item['path'])==item['sha256'];refs[family]=dict(np.load(ROOT/item['path']))
        base=refs['TCN'];gi=np.concatenate([s['gi'] for s in ss]);assert np.array_equal(base['gi'],gi) and np.array_equal(base['row'],ctx.lookup[gi])
        assert all(all(np.array_equal(z[k],base[k]) for k in ('gi','row','phase')) for z in refs.values())
        pred_old=vector(ctx,ss,original);assert np.allclose(pred_old,base['prediction'],atol=.1,rtol=1e-4),'Full original TCN reference mismatch'
        folder=ROOT/'data/.b136/fits'/unit/'TCN';info=O.load(folder/'complete.json');assert info['epochs']==24 and O.sha(folder/'ZERO.pt')==info['files']['ZERO.pt']
        latest=copy.deepcopy(original);latest.load_state_dict(torch.load(folder/'ZERO.pt',map_location='cpu',weights_only=True));prediction=vector(ctx,ss,latest)
        v=next(v for v in done['new_files'] if v['unit']==unit and v['mode']=='ZERO' and v['model']=='TCN_extended');assert O.sha(ROOT/v['path'])==v['sha256'];zero=dict(np.load(ROOT/v['path']));assert np.array_equal(zero['gi'],gi) and not zero['real_consumed'].any()
        R=ctx.R;row=base['row'];safe=np.maximum(row,0);sets=O.C.B.P.SF.K.load_npz(ROOT/'data/.b75/sets.npz');mask=(row>=0)&sets['common_F'][safe]&np.isfinite(R['tg_F'][safe])&(base['phase']>=0)
        values=np.column_stack([prediction,zero['prediction'],*[refs[n]['prediction'] for n in ('TCN','shared','GPfast')]])
        assert np.isfinite(values[mask]).all()
        p=OUT/(unit+'.npz');np.savez_compressed(p,prediction=values[mask],truth=R['tg_F'][row[mask]],cluster=R['clus'][row[mask]],gi=gi[mask]);records.append({'unit':unit,'path':p.relative_to(ROOT).as_posix(),'sha256':O.sha(p),'rows':int(mask.sum()),'source_model_sha256':info['files']['ZERO.pt']})
    # Readout starts only after every input/reference replay check above passes.
    names=['TCN_B136_observed','TCN_B136_ZERO','TCN_original','GPfast_shared','GPfast_specialist'];results={}
    for item in records:
        assert O.sha(ROOT/item['path'])==item['sha256'];z=dict(np.load(ROOT/item['path']));groups,inv=np.unique(z['cluster'],return_inverse=True);n=len(groups);assert n>=2
        err=z['prediction']-z['truth'][:,None];e=err**2;point=e.mean(0);count=np.bincount(inv,minlength=n);sums=np.column_stack([np.bincount(inv,weights=e[:,j],minlength=n) for j in range(len(names))]);alt=np.zeros_like(sums);np.add.at(alt,inv,e);assert np.allclose(sums,alt,atol=1e-5,rtol=1e-11)
        rng=np.random.default_rng([145,zlib.crc32(item['unit'].encode())]);draws=[];check=[]
        for _ in range(40):
            w=rng.multinomial(n,np.full(n,1/n),size=500);draws.append((w@sums)/(w@count)[:,None]);check.append(np.einsum('bg,gm->bm',w,alt)/np.einsum('bg,g->b',w,count)[:,None])
        draws=np.concatenate(draws);check=np.concatenate(check);contrasts={}
        for j in (0,1):
            for k in (1,2,3,4):
                if j==k:continue
                ci=np.quantile(100*(draws[:,j]/draws[:,k]-1),[.025,.975]);ci2=np.percentile(100*(check[:,j]/check[:,k]-1),[2.5,97.5]);assert np.allclose(ci,ci2,atol=1e-8,rtol=1e-8)
                contrasts[names[j]+'_vs_'+names[k]]={'MSE_change_percent':float(100*(point[j]/point[k]-1)),'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
        results[item['unit']]={'rows':len(e),'clusters':n,'metrics':{name:{'MSE_eV2':float(point[j]),'RMSE_eV':float(np.sqrt(point[j]))} for j,name in enumerate(names)},'contrasts':contrasts}
    assert sources()==receipt
    report={'batch':'B145','scope':'Frozen latest B136 TCN on ordinary actual-past-CES normal reconstruction; paired ZERO view; original B133 common F support after1s warmup; reused internal VAL, no fits/TEST.','sources':receipt,'files':records,'results':results,'limits':['B136 fine-tuned with ZERO CES; observed-input reuse is frozen transfer, not retrained ordinary-task optimization.','Pointwise cluster intervals omit refit/selection/multiplicity uncertainty.','Vectorized inference audited against original TCN, not an independent full-network implementation.']}
    p=ROOT/'docs/paper/b145_normal.json';O.save(p,report);O.save(ROOT/'docs/paper/b145_checks.json',{'all_pass':True,'report_sha256':O.sha(p),'optimization_steps':0,'units':list(O.UNITS)})
    lines=['# B145 latest TCN ordinary reconstruction','','Negative MSE change means lower error on identical common rows. All four designs, F only, reused internal VAL.','','| Design | Pair | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for u,res in results.items():
        for pair,v in res['contrasts'].items():lines.append(f"| {u} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    (ROOT/'docs/paper/b145_normal.md').write_text('\n'.join(lines)+'\n',encoding='utf8');O.save(OUT/'complete.json',{'all_pass':True,'files':records,'sources':receipt,'report_sha256':O.sha(p)})
    paths=['docs/paper/b145_normal.json','docs/paper/b145_normal.md','docs/paper/b145_checks.json'];assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip()
    subprocess.run([sys.executable,'ces_prediction/check_records.py'],cwd=ROOT,check=True);subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True);assert set(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines())==set(paths)
    subprocess.run(['git','commit','-m','Persist audited latest TCN ordinary reconstruction comparison'],cwd=ROOT,check=True);O.save(OUT/'publication.json',{'complete':True,'scope':'Private server artifact commit; GitHub synchronization deferred'});status('verified_complete')


if __name__=='__main__':
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):main()
    except BaseException as ex:
        OUT.mkdir(exist_ok=True);status('failed',error=str(ex),traceback=traceback.format_exc());raise
