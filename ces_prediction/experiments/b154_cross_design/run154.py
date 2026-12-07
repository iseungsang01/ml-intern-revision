"""Frozen cross-design TCN ensemble; no fitting or adaptive weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'data/.b154'
sys.path.insert(0, str(HERE.parent/'b147_rtstyle'))
import common147 as C
O, np, torch = C.O, C.np, C.torch
UNITS = C.UNITS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, d):
    O.save(p, d)


def state(phase, **kw):
    save(OUT/'status.json', dict(phase=phase, updated=time.time(), **kw))


def cohorts(manifests):
    universe = set().union(*(set(m[r]) for m in manifests.values() for r in ('train','val','test')))
    train = set().union(*(set(m['train']) for m in manifests.values()))
    val = set().union(*(set(m['val']) for m in manifests.values()))
    return {'H': sorted(universe-train), 'S': sorted(universe-train-val)}


def sources(commit):
    receipt = C.sources()
    for p in [*HERE.glob('*.py'), HERE.parent/'PREREGISTRATION_B154.md']:
        rel = p.relative_to(ROOT).as_posix()
        committed = subprocess.check_output(['git','show',commit+':'+rel], cwd=ROOT)
        assert committed.replace(b'\r\n',b'\n') == p.read_bytes().replace(b'\r\n',b'\n'), rel
        receipt[rel] = sha(p)
    return receipt


def inputs(G, gi, stats):
    x = np.zeros((len(gi),35), np.float32)
    z = (G['fast'][gi].astype(np.float32)-np.asarray(stats['fast_mu']))/np.asarray(stats['fast_sd'])
    x[:,:13] = np.where(np.isfinite(z),z,0.)
    x[1:,15] = np.log1p(np.diff(G['time'][gi])).astype(np.float32)
    assert np.isfinite(x).all() and (x[:,16:]==0).all() and (x[:,13:15]==0).all()
    return x


def segments(G, files):
    result=[]
    for f in sorted(files):
        ids=np.flatnonzero(G['fidx']==f)
        for seg in np.unique(G['seg'][ids]):
            gi=ids[G['seg'][ids]==seg]
            assert len(gi) and (np.diff(G['time'][gi])>=0).all()
            result.append(gi)
    assert result, 'No real grid segments for cohort'
    return result


def stats_and_model(unit, device):
    folder=ROOT/'data/.b94/confirm'/(unit+'__1701__TX')
    stats=O.load(folder/'stats.json')
    prov=O.load(ROOT/'data/.b105/provenance.json')['prepared'][unit]
    import common105
    assert common105.digest(stats)==prov['stats_hash']
    manifest=O.load(folder/'manifest.json')
    assert common105.digest(manifest)==prov['manifest_hash']
    assert set(stats['train_files'])==set(manifest['train'])
    p=ROOT/'data/.b136/fits'/unit/'TCN/ZERO.pt'
    done=O.load(p.parent/'complete.json')
    assert sha(p)==done['files']['ZERO.pt']
    model=O.D.model105.AnchorTCN().eval()
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return stats,manifest,model.to(device),{'checkpoint_sha256':sha(p),'normalization_sha256':sha(folder/'stats.json'),'manifest_sha256':sha(folder/'manifest.json')}


def summarize(y, pred, group, seed):
    names=list(pred);error=np.column_stack([pred[k]-y for k in names]);sq=error**2
    groups,ids=np.unique(group,return_inverse=True)
    if len(y)<30 or len(groups)<2:
        return {'status':'NOT READ','rows':len(y),'clusters':len(groups)}
    counts=np.bincount(ids);sums=np.stack([np.bincount(ids,weights=sq[:,j]) for j in range(len(names))],1)
    rng=np.random.default_rng(seed);weights=rng.multinomial(len(groups),np.repeat(1/len(groups),len(groups)),size=20000)
    draws=weights@sums/(weights@counts)[:,None];point=sq.mean(0)
    assert (point>0).all() and np.isfinite(draws).all()
    contrasts={}
    for j,name in enumerate(names[:-1]):
        value=100*(draws[:,-1]/draws[:,j]-1);ci=np.quantile(value,[.025,.975])
        contrasts['ensemble_vs_'+name]={'MSE_change_percent':float(100*(point[-1]/point[j]-1)),
            'ci95':ci.tolist(),'excludes_zero':bool(ci[0]>0 or ci[1]<0)}
    return {'status':'EVALUATED','rows':len(y),'clusters':len(groups),
        'metrics':{name:{'MSE_eV2':float(point[j]),'MSE_ci95':np.quantile(draws[:,j],[.025,.975]).tolist(),
            'RMSE_eV':float(np.sqrt(point[j])),'MAE_eV':float(abs(error[:,j]).mean()),'bias_eV':float(error[:,j].mean())} for j,name in enumerate(names)},
        'contrasts':contrasts}


def main(commit, preflight=False):
    C.pins();torch.set_num_threads(1)
    os.environ.update(CES_B154_SCOPE='FROZEN_CROSS_DESIGN_TCN',CES_DROP_STUCK_TARGETS='1',CES_TI_SPIKE_CUT_EV='3000',CES_PER_SHOT_NORM='0',CES_SEQ_ZERO_MC='1',CES_SEQ_ZERO_VT_HISTORY='1')
    receipt=sources(commit)
    manifests={u:O.load(ROOT/'data/.b94/confirm'/(u+'__1701__TX')/'manifest.json') for u in UNITS}
    files=cohorts(manifests)
    assert files['H'] and files['S'] and set(files['S']) <= set(files['H'])
    if preflight:
        assert torch.cuda.is_available()
        for u in UNITS:
            _,_,m,_=stats_and_model(u,'cpu');del m
        print('B154 PREFLIGHT PASSED: common cohorts and frozen model sources',flush=True)
        return
    assert not (OUT/'started.json').exists(), 'Existing run; no overwrite'
    OUT.mkdir(exist_ok=True)
    save(OUT/'started.json',{'sources':receipt,'source_commit':commit,'pins':{k:v for k,v in os.environ.items() if k.startswith('CES_')},'started':time.time(),'device':torch.cuda.get_device_name(0)})
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.2)
    state('loading_real_grid');ctx=O.D.Context();G=ctx.G;ss=segments(G,files['H']);gi=np.concatenate(ss)
    common=np.isfinite(G['ti'][gi])&(ctx.lookup[gi]>=0)
    prediction={};bundle={};proof={};artifacts={}
    for u in UNITS:
        state('member_inference',unit=u)
        stats,manifest,model,identity=stats_and_model(u,'cuda')
        assert not set(files['H'])&set(manifest['train'])
        feature=ctx.ctx.FE.window(manifest['train']);common &= np.isfinite(feature[gi]).all(1);del feature
        # Qualify normalization against an original real TRAIN segment.
        prepared=O.D.data116.load_prepared(u);sample=prepared['train']['D10'][0]
        expected=sample['x'].copy();expected[:,13:15]=0.;expected[:,16:]=0.
        assert np.allclose(inputs(G,sample['gi'],stats),expected,atol=2e-6,rtol=2e-6)
        xx=inputs(G,ss[0][:160],stats);tx=torch.from_numpy(xx)
        import copy
        cpu=copy.deepcopy(model).cpu().eval()
        with torch.inference_mode():
            a=model(tx.cuda()[None])[0,:,0].cpu().numpy();b=cpu(tx[None])[0,:,0].numpy()
            short=model(tx[:32].cuda()[None])[0,:,0].cpu().numpy();serial=[];cache=None
            for row in tx:
                value,cache=cpu.forward_step(row[None],cache);serial.append(float(value[0,0]))
        assert np.allclose(a,b,atol=1e-4,rtol=1e-4) and np.allclose(a,serial,atol=1e-4,rtol=1e-4)
        assert np.allclose(short,a[:len(short)],atol=1e-4,rtol=1e-4)
        out=[]
        with torch.inference_mode():
            for j,s in enumerate(ss):
                x=torch.from_numpy(inputs(G,s,stats)).cuda()
                p=model(x[None])[0,:,0].cpu().numpy().astype(np.float64)*stats['ti_sd']+stats['ti_mu'];out.append(p)
                if j%8==0:state('member_inference',unit=u,segment=j+1,segments=len(ss))
        prediction[u]=np.concatenate(out);assert np.isfinite(prediction[u]).all()
        bundle[u]={'stats':stats,'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'identity':identity}
        artifacts[u]=identity;proof[u]={'CPU_GPU_vector_serial_prefix':True,'TRAIN_normalization_reconstruction':True,'max_normalized_difference':float(np.max(abs(a-b)))}
        del model,cpu,prepared
        torch.cuda.empty_cache()
    prediction['ensemble']=np.mean(np.stack([prediction[u] for u in UNITS]),axis=0)
    assert (ctx.lookup[gi[common]]>=0).all()
    group=np.full(len(gi),-1,np.int64);group[common]=ctx.R['clus'][ctx.lookup[gi[common]]]
    np.savez(OUT/'predictions.npz',gi=gi,eligible=common,truth=G['ti'][gi],fidx=G['fidx'][gi],group=group,**prediction)
    torch.save({'members':bundle,'units':UNITS,'weights':[.25]*4,'output_unit':'eV','actual_current_shot_CES':False,'source_receipt':receipt},OUT/'ensemble.pt')
    restored=torch.load(OUT/'ensemble.pt',map_location='cpu',weights_only=False)
    assert restored['units']==UNITS and restored['weights']==[.25]*4
    for u in UNITS:
        assert restored['members'][u]['stats']==bundle[u]['stats']
        assert all(torch.equal(restored['members'][u]['state_dict'][k],v) for k,v in bundle[u]['state_dict'].items())
    results={}
    for name,chosen in files.items():
        mask=common&np.isin(G['fidx'][gi],chosen)
        results[name]=summarize(G['ti'][gi][mask],{k:v[mask] for k,v in prediction.items()},group[mask],[154,ord(name)])
        results[name]['assigned_discharges']=len(chosen)
        results[name]['scored_discharges']=int(len(np.unique(G['fidx'][gi][mask])))
    save(OUT/'cohorts.json',{'files':files,'manifests':manifests})
    report={'batch':'B154','scope':'Exploratory frozen cross-design TCN ensemble on common untrained shots','sources':receipt,
        'source_commit':commit,'members':list(UNITS),'member_artifacts':artifacts,'qualification':proof,'primary_cohort':'S',
        'results':results,'artifacts':{n:sha(OUT/n) for n in ('predictions.npz','ensemble.pt','cohorts.json')},
        'original_validation_designs':{u:'Existing individual-design results preserved; NOT RERUN as ensemble validation' for u in UNITS},
        'limits':['S and H overlap; H may include prior validation exposure. Neither is certified untouched across all historical research.',
                  'Different original TEST sets; no shared four-manifest TEST intersection.',
                  'Pointwise cluster intervals omit refitting, selection and multiplicity uncertainty.',
                  'Original retained segment replay; not whole-shot/live PCS or chronological-generalization proof.',
                  'No actual CES input, no fitted weights, no per-frame calibrated uncertainty.']}
    save(OUT/'report.json',report);state('independent_verification')
    subprocess.run([sys.executable,str(HERE/'verify154.py'),'--commit',commit],cwd=ROOT,check=True,timeout=6*3600)
    state('verified_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);p.add_argument('--preflight',action='store_true');args=p.parse_args()
    try:main(args.commit,args.preflight)
    except Exception as exc:
        if not args.preflight:state('failed',error_type=type(exc).__name__,error=str(exc))
        raise
