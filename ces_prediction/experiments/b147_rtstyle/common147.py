"""Immutable source/prerequisite and real-data contract for B147."""
import os,sys,subprocess
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b147'
sys.path.insert(0,str(HERE.parent/'b135_zero_ces'))
import run135 as O
np=O.np;torch=O.torch;UNITS=O.UNITS
PINS={**O.PINS,'CES_B147_SCOPE':'RTSTYLE_ZERO_F'}


def pins():
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(PINS)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False


def sources():
    done=O.load(ROOT/'data/.b136/complete.json');r=dict(done['sources'])
    for rel,h in r.items():assert O.sha(ROOT/rel)==h,rel
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B147.md']:
        rel=p.relative_to(ROOT).as_posix();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert head.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel
        r[rel]=O.sha(p)
    return r


def prerequisite():
    for batch,stem in [('b135','b135_zero_ces'),('b136','b136_enhance'),('b143','b143_enhance')]:
        assert O.load(ROOT/'data'/('.'+batch)/'publication.json')['complete']
        a=O.load(ROOT/('docs/paper/'+batch+'_checks.json'))
        assert a['all_pass'] and a['report_sha256']==O.sha(ROOT/('docs/paper/'+stem+'.json'))


def snapshot(s):return np.concatenate((s['x'][:,:13],s['x'][:,15:16]),1).astype(np.float32)


def build(ctx,role):
    xs=[];ys=[];gs=[];masks=[];hs=[]
    mu=np.array(ctx.stats['fast_mu']);sd=np.array(ctx.stats['fast_sd'])
    for s in ctx.prepared[role]['D10']:
        gi=s['gi'];tm=ctx.G['time'][gi];raw=ctx.G['fast'][gi].astype(np.float32)
        independent=np.column_stack(((raw-mu)/sd,np.log1p(np.r_[0.,np.diff(tm)]))).astype(np.float32)
        x=snapshot(s)
        # Missing fast values in original cache use its frozen TRAIN-mean fill.
        independent[:,:13]=np.where(np.isfinite(independent[:,:13]),independent[:,:13],0.)
        assert np.allclose(x,independent,atol=2e-6,rtol=2e-6),'Raw input reconstruction'
        y,m=O.labels(ctx,s);assert np.isfinite(x).all()
        xs.append(x);ys.append(y);gs.append(gi);masks.append(m);hs.append(tm-tm[0])
    gi=np.concatenate(gs);assert len(np.unique(gi))==len(gi)
    assert np.isin(ctx.G['fidx'][gi],ctx.manifest[role]).all()
    return dict(X=np.concatenate(xs),y=np.concatenate(ys),gi=gi,eligible=np.concatenate(masks),horizon=np.concatenate(hs))


def split(groups,index):
    u=np.unique(groups);assert len(u)>=3
    chosen=np.random.default_rng([147,index]).permutation(u)
    held=chosen[:max(1,int(np.ceil(len(u)*.2)))];cal=np.isin(groups,held)
    assert cal.any() and (~cal).any() and not set(groups[cal])&set(groups[~cal])
    return cal,held


def batches(order,size=1024):
    parts=[order[j:j+size] for j in range(0,len(order),size)]
    if len(parts)>1 and len(parts[-1])==1:parts[-2]=np.r_[parts[-2],parts[-1]];parts.pop()
    assert all(len(p)>1 for p in parts)
    return parts


def references(unit,meta):
    refs={};receipts={}
    for batch,names in [('b136',('TCN_extended','LSTM_extended')),('b135',('fast_HGB','TRAIN_mean','LSTM_B134'))]:
        done=O.load(ROOT/'data'/('.'+batch)/'complete.json')
        for item in done.get('new_files',done['files']):
            if item['unit']!=unit or item['mode']!='ZERO' or item['model'] not in names:continue
            p=ROOT/item['path'];assert O.sha(p)==item['sha256'];receipts[item['path']]=item['sha256']
            with np.load(p) as z:a={k:z[k] for k in z.files}
            for k in ('gi','eligible','horizon'):assert np.array_equal(a[k],meta[k]),k
            assert not a['real_consumed'].any()
            refs[item['model']]=a['prediction']
    assert {'TCN_extended','LSTM_extended','fast_HGB','TRAIN_mean'}<=refs.keys()
    return refs,receipts
