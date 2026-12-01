"""B131 fixed controls and TRAIN-only, bounded residual gates."""
import hashlib,json,os,subprocess,sys,time,zlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b131'
sys.path.insert(0,str(HERE.parent/'b129_gp_anatomy'))
import common129 as P
sys.path.insert(0,str(HERE.parent/'b75_availability'))
import stage_fits as SF
UNITS=P.UNITS;RULES=P.RULES;REG=HERE.parent/'PREREGISTRATION_B131.md'
REGIMES=('specialized','mixture');ARMS=('raw','constant','age','variance','age_dispersion','age_variance','GP')
PAIRS=(('constant','raw'),('age','raw'),('age','constant'),('variance','raw'),('age_variance','raw'),
       ('variance','age'),('age_variance','age'),('age_variance','age_dispersion'),('age_variance','constant'),('raw','GP'))
PINS={'CES_B131_SCOPE':'TRAIN_OOF_F_VAL_GATES','CES_DROP_STUCK_TARGETS':'1',
      'CES_TI_SPIKE_CUT_EV':'3000','CES_PER_SHOT_NORM':'0','CES_B131_DEVICE':'qualified_auto'}
AGE_EDGES=np.array([15.,55.,305.,655.,1005.]);FOLDS=3;RIDGE=.01;SEED=131;DRAWS=20000
save=P.save_json;load=P.load_json;sha=P.sha256
def env():
    assert {k:v for k,v in os.environ.items() if k.startswith('CES_')}==PINS,'Unpinned CES variables'
    return dict(PINS)
def sources():
    deps=['ces_prediction/experiments/b75_availability/'+s for s in ('stage_fits.py','common75.py')]
    deps+=['ces_prediction/experiments/b73_targets/'+s for s in ('stage_trees.py','common.py')]
    deps+=['ces_prediction/baselines_interpolation.py','ces_prediction/experiments/b129_gp_anatomy/common129.py',
           'ces_prediction/experiments/b129_gp_anatomy/gpw129.py']
    result={}
    for p in [*sorted(HERE.glob('*.py')),REG,*[ROOT/r for r in deps]]:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n'),'Uncommitted source: '+rel
        result[rel]=sha(p)
    return result
def progress(phase,**v):
    OUT.mkdir(exist_ok=True);save(OUT/'progress.json',{'phase':phase,'updated':time.time(),**v})
    print('B131 '+phase+' '+json.dumps(v,sort_keys=True),flush=True)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def manifest(unit):
    path=ROOT/'data/.b94/confirm'/f'{unit}__1701__TX/manifest.json';m=load(path)
    assert digest(m)==load(ROOT/'data/.b105/provenance.json')['prepared'][unit]['manifest_hash']
    assert not set(m['train'])&set(m['val']);return m
def folded_files(R,train,unit):
    files=np.array(sorted(train),dtype='int64');clusters=[]
    for fid in files:
        group=np.unique(R['clus'][R['fidx']==fid]);assert len(group)==1
        clusters.append(group[0])
    clusters=np.asarray(clusters);unique=np.unique(clusters);assert len(unique)>=FOLDS*2
    shuffled=np.random.default_rng([SEED,UNITS.index(unit)]).permutation(unique)
    mapping={int(g):i%FOLDS for i,g in enumerate(shuffled)}
    assignment=np.array([mapping[int(g)] for g in clusters])
    return [(files[assignment!=i],files[assignment==i]) for i in range(FOLDS)]
def balanced_weights(rules):
    w=np.empty(len(rules),dtype='float64')
    for r in range(len(RULES)):
        sel=rules==r;assert sel.any();w[sel]=1./(len(RULES)*sel.sum())
    return w
def gate_fit(age,var,dispersion,residual,target,rule):
    assert np.isfinite(np.c_[age,var,residual,target]).all() and (var>=0).all()
    w=balanced_weights(rule);den=float(np.sum(w*residual**2));num=float(np.sum(w*residual*target))
    constant=float(np.clip(num/den,0,1)) if den>1e-20 else 1.
    lv=np.log1p(var/1e6);order=np.argsort(lv,kind='stable');cdf=np.cumsum(w[order]);cdf/=cdf[-1]
    edges=np.interp([.25,.5,.75],cdf,lv[order]);ab=np.searchsorted(AGE_EDGES,age,side='left')
    vb=np.searchsorted(edges,lv,side='left');kappa=RIDGE*den
    ld=np.log1p(dispersion/1e6);di=np.argsort(ld,kind='stable');dc=np.cumsum(w[di]);dc/=dc[-1]
    de=np.interp([.25,.5,.75],dc,ld[di]);db=np.searchsorted(de,ld,side='left')
    result={'constant':constant,'variance_edges':edges.tolist(),'dispersion_edges':de.tolist(),'ridge':kappa,'OOF_weighted_denominator':den,'weights':{},'bin_rows':{}}
    for name,cell,n in [('age',ab,6),('variance',vb,4),('age_dispersion',ab*4+db,24),('age_variance',ab*4+vb,24)]:
        numerator=np.bincount(cell,weights=w*residual*target,minlength=n)+kappa*constant
        denominator=np.bincount(cell,weights=w*residual**2,minlength=n)+kappa
        values=np.full(n,constant);np.divide(numerator,denominator,out=values,where=denominator>1e-20)
        result['weights'][name]=np.clip(values,0,1).tolist()
        result['bin_rows'][name]=np.bincount(cell,minlength=n).astype('int64').tolist()
    return result
def gate_weights(gate,age,var,dispersion):
    ab=np.searchsorted(AGE_EDGES,age,side='left')
    vb=np.searchsorted(gate['variance_edges'],np.log1p(var/1e6),side='left')
    db=np.searchsorted(gate['dispersion_edges'],np.log1p(dispersion/1e6),side='left')
    return np.column_stack((np.ones(len(age)),np.full(len(age),gate['constant']),
        np.array(gate['weights']['age'])[ab],np.array(gate['weights']['variance'])[vb],
        np.array(gate['weights']['age_dispersion'])[ab*4+db],np.array(gate['weights']['age_variance'])[ab*4+vb]))
def bootstrap(cells,a,b,seed):
    clusters=np.unique(np.concatenate([c['cluster'] for c in cells]));sa=np.zeros((len(clusters),len(cells)));sb=sa.copy();nn=sa.copy()
    for j,c in enumerate(cells):
        inv=np.searchsorted(clusters,c['cluster']);e=(c['prediction']-c['truth'][:,None])**2
        sa[:,j]=np.bincount(inv,weights=e[:,a],minlength=len(clusters));sb[:,j]=np.bincount(inv,weights=e[:,b],minlength=len(clusters))
        nn[:,j]=np.bincount(inv,minlength=len(clusters))
    point=100*((sa.sum(0)/nn.sum(0)).mean()/(sb.sum(0)/nn.sum(0)).mean()-1)
    rng=np.random.default_rng(seed);samples=[];rejected=0
    while len(samples)<DRAWS:
        w=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=min(500,DRAWS-len(samples)))
        counts=w@nn;keep=(counts>0).all(1);rejected+=int((~keep).sum());w=w[keep];counts=counts[keep]
        samples.extend((100*((w@sa/counts).mean(1)/(w@sb/counts).mean(1)-1)).tolist())
    lo,hi=np.quantile(samples,[.025,.975])
    return {'MSE_change_percent':float(point),'ci95':[float(lo),float(hi)],'excludes_zero':bool(lo>0 or hi<0),
            'clusters':len(clusters),'draws':DRAWS,'empty_draws_rejected':rejected}
