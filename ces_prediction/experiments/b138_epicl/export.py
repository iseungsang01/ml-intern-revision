"""Export real TRAIN context and label-free queries after B137 audit."""
from pathlib import Path
import sys, os, subprocess, hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_zero_ces'))
import run135 as O
np=O.np
OUT=ROOT/'data/.b138'


def sources():
    result={}
    for batch in ('b135','b136','b137'):
        done=O.load(ROOT/'data'/('.'+batch)/'complete.json')
        for rel,h in done['sources'].items():
            assert O.sha(ROOT/rel)==h,rel
            if rel in result:assert result[rel]==h
            result[rel]=h
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B138.md']:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes()
        committed=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==committed.replace(b'\r\n',b'\n')
        result[rel]=O.sha(p)
    return result


def selected_context(groups,seed,limit=512):
    rng=np.random.default_rng(seed);keys=rng.permutation(np.unique(groups))
    buckets=[rng.permutation(np.flatnonzero(groups==k)) for k in keys]
    answer=[];j=0
    while len(answer)<min(limit,len(groups)):
        for b in buckets:
            if j<len(b):answer.append(int(b[j]))
            if len(answer)==min(limit,len(groups)):break
        j+=1
    return np.asarray(answer,dtype=np.int64)


def main():
    assert not (OUT/'export.json').exists(),'No blind export replay'
    OUT.mkdir(exist_ok=True)
    for batch,stem in [('b135','b135_zero_ces'),('b136','b136_enhance'),('b137','b137_enhance')]:
        assert O.load(ROOT/'data'/('.'+batch)/'publication.json')['complete']
        audit=O.load(ROOT/('docs/paper/'+batch+'_checks.json'))
        assert audit['all_pass'] and audit['report_sha256']==O.sha(ROOT/('docs/paper/'+stem+'.json'))
    receipt=sources();O.save(OUT/'started.json',{'sources':receipt,'env':O.PINS,'scope':'EpICL small; zero current-shot CES; reused internal VAL'})
    ctx=O.D.Context();files={};units={}
    for index,unit in enumerate(O.UNITS):
        ctx.unit(unit);folder=OUT/unit;folder.mkdir()
        train=ROOT/'data/.b135/fits'/unit;info=O.load(train/'fast_complete.json')
        assert O.sha(train/'fast_TRAIN.npz')==info['data_sha256']
        with np.load(train/'fast_TRAIN.npz') as z:actual={k:z[k] for k in z.files}
        expected=np.concatenate([s['gi'][O.labels(ctx,s)[1]] for s in ctx.prepared['train']['D10']])
        assert np.array_equal(actual['gi'],expected) and len(np.unique(expected))==len(expected)
        assert np.array_equal(actual['X'],ctx.f8[expected]) and np.array_equal(actual['y'],ctx.G['ti'][expected])
        assert np.isin(ctx.G['fidx'][expected],ctx.manifest['train']).all()
        groups=ctx.R['clus'][ctx.lookup[expected]];take=selected_context(groups,[138,index])
        assert len(np.unique(take))==min(512,len(groups))
        np.savez_compressed(folder/'train.npz',X=actual['X'][take],y=actual['y'][take],gi=expected[take],cluster=groups[take])
        references={};meta=None
        for batch in ('b135','b136','b137'):
            done=O.load(ROOT/'data'/('.'+batch)/'complete.json')
            records=done['files'] if batch=='b135' else done['new_files']
            for record in records:
                if record['unit']!=unit or record['mode'] not in ('ZERO','PRIOR_LOOP'):continue
                assert O.sha(ROOT/record['path'])==record['sha256']
                with np.load(ROOT/record['path']) as z:a={k:z[k] for k in z.files}
                if meta is None:meta={k:a[k] for k in ('gi','eligible','horizon','real_consumed')}
                assert all(np.array_equal(a[k],meta[k]) for k in meta)
                references[batch+'|'+record['mode']+'|'+record['model']]=a['prediction']
        assert references and not meta['real_consumed'].any()
        gi=meta['gi'];x=ctx.f8[gi];y=ctx.G['ti'][gi];row=ctx.lookup[gi]
        segments=ctx.prepared['val']['D10']
        independent=np.concatenate([(ctx.lookup[s['gi']]>=0)&np.isfinite(ctx.G['ti'][s['gi']])&np.isfinite(ctx.f8[s['gi']]).all(1)&np.isfinite(s['x'][:,:13]).all(1) for s in segments])
        assert np.array_equal(gi,np.concatenate([s['gi'] for s in segments])) and np.array_equal(independent,meta['eligible'])
        eligible=meta['eligible'];assert np.isfinite(x[eligible]).all()
        assert np.isin(ctx.G['fidx'][gi],ctx.manifest['val']).all()
        assert not set(ctx.manifest['train'])&set(ctx.manifest['val'])
        # Rebuild features from the frozen feature array after changing all held-out labels.
        hidden=np.r_[gi,expected[np.setdiff1d(np.arange(len(expected)),take)]]
        original=ctx.G['ti'][hidden].copy();ctx.G['ti'][hidden]=np.nan
        try:
            assert np.array_equal(x,ctx.f8[gi],equal_nan=True)
            assert np.array_equal(actual['X'][take],ctx.f8[expected[take]])
        finally:ctx.G['ti'][hidden]=original
        qgi=gi[eligible];qx=x[eligible];h=meta['horizon'][eligible]
        np.savez_compressed(folder/'query.npz',X=qx,gi=qgi,horizon=h)
        np.savez_compressed(folder/'score.npz',y=y[eligible],cluster=ctx.R['clus'][row[eligible]],**{k:v[eligible] for k,v in references.items()})
        # The worker gets no VAL targets. Score labels remain in a separate, unopened file.
        units[unit]={'queries':len(qgi),'context_rows':len(take),'reference_names':list(references),'audits':{'disjoint_shots':True,'exact_TRAIN_arrays':True,'independent_support':True,'hidden_labels_not_exported_to_predictor':True}}
        for p in folder.glob('*.npz'):files[p.relative_to(ROOT).as_posix()]=O.sha(p)
    assert sources()==receipt
    O.save(OUT/'export.json',{'sources':receipt,'files':files,'units':units,'all_pass':True})


if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS)
    from threadpoolctl import threadpool_limits
    O.torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
