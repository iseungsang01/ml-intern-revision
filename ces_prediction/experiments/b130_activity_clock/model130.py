"""Fixed activity-clock diagnostic, not a learned transport-time model."""
import ast,hashlib,json,os,subprocess,sys,time,zlib
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
from scipy.linalg import cho_factor,cho_solve
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b129_gp_anatomy'))
import common129 as P
UNITS=P.UNITS;RULES=P.RULES
ARMS=('G0','Gc','Ga','H0','Hc','Ha','TX')
CONTRASTS=(('Ga','G0'),('Ga','Gc'),('Ha','H0'),('Ha','Hc'),('Ga','TX'),('Ha','TX'))
OUT=ROOT/'data/.b130';DOC=ROOT/'docs/paper/b130_activity_clock.json'
REG=HERE.parent/'PREREGISTRATION_B130.md'
PINS={'CES_B130_SCOPE':'F_VAL_FIXED_ACTIVITY_CLOCK','CES_DROP_STUCK_TARGETS':'1',
      'CES_TI_SPIKE_CUT_EV':'3000','CES_PER_SHOT_NORM':'0'}
NOMINAL=.010;CAP=5.;EPS=1e-12;DRAWS=20000;SEED=130
sha=P.sha256;save=P.save_json
def channel_counts():
    # Importing common73 would overwrite the pinned CUDA visibility environment.
    tree=ast.parse((ROOT/'ces_prediction/experiments/b73_targets/common.py').read_text(encoding='utf8'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Tuple):
            if [getattr(v,'id',None) for v in node.targets[0].elts]==['NB','NE']:
                nb,ne=ast.literal_eval(node.value);return int(nb),int(ne)
    raise RuntimeError('Missing frozen channel-count definition')
def sources():
    deps=('ces_prediction/experiments/b129_gp_anatomy/common129.py',
          'ces_prediction/experiments/b129_gp_anatomy/anatomy129.py',
          'ces_prediction/experiments/b129_gp_anatomy/gpw129.py',
          'ces_prediction/experiments/b75_availability/common75.py',
          'ces_prediction/experiments/b73_targets/common.py',
          'ces_prediction/baselines_interpolation.py')
    files=[*sorted(HERE.glob('*.py')),REG,*[ROOT/p for p in deps]]
    result={}
    for p in files:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n'),'Uncommitted source: '+rel
        result[rel]=sha(p)
    return result
def env():
    assert {k:v for k,v in os.environ.items() if k.startswith('CES_')}==PINS,'Unpinned CES environment'
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    return dict(PINS,CUDA_VISIBLE_DEVICES='-1')
def progress(phase,**v):
    OUT.mkdir(exist_ok=True)
    save(OUT/'progress.json',{'phase':phase,'updated':time.time(),**v})
    print('B130 '+phase+' '+json.dumps(v,sort_keys=True),flush=True)
def scale_activity(fast,tm,fid,seg,train,nb,ne):
    """Fit only fast-channel normalization and a positive increment median on TRAIN files."""
    fast=np.asarray(fast,dtype='float64')[:,:nb+ne]
    assert np.isfinite(fast).all()
    fit=np.isin(fid,train);assert fit.any()
    mu=fast[fit].mean(0);sd=fast[fit].std(0);sd=np.where(sd>EPS,sd,1.)
    z=(fast-mu)/sd
    level=np.column_stack((z[:,:nb].mean(1),z[:,nb:nb+ne].mean(1)))
    same=np.r_[False,(fid[1:]==fid[:-1])&(seg[1:]==seg[:-1])]
    dt=np.r_[0.,np.diff(tm)];assert (dt[same]>0).all()
    raw=np.zeros(len(tm));raw[same]=np.abs(np.diff(level,axis=0)[same[1:]]).mean(1)*NOMINAL/dt[same]
    eligible=fit&same&(raw>EPS);assert eligible.any(),'No positive TRAIN activity scale'
    scale=float(np.median(raw[eligible]));phi=np.minimum(raw/scale,CAP)
    rate=float(np.average(phi[fit&same],weights=dt[fit&same]));assert np.isfinite(phi).all() and rate>=0
    return phi,{'mu':mu.tolist(),'sd':sd.tolist(),'positive_TRAIN_increment_median':scale,
                'constant_rate':rate,'TRAIN_files':list(map(int,train)),
                'TRAIN_grid_rows':int(fit.sum()),'TRAIN_intervals':int((fit&same).sum())}
def clocks(tm,fid,seg,phi,rate):
    activity=np.array(tm,dtype='float64',copy=True);constant=activity.copy()
    for j in range(1,len(tm)):
        if fid[j]!=fid[j-1] or seg[j]!=seg[j-1]:continue
        dt=tm[j]-tm[j-1]
        activity[j]=activity[j-1]+dt*(1.+phi[j])
        constant[j]=constant[j-1]+dt*(1.+rate)
    return constant,activity
def weights(t,q,ls,noise):
    d=np.abs(t[:,None]-t[None,:])*np.sqrt(3.)/ls
    ds=np.abs(t-q)*np.sqrt(3.)/ls
    A=(1+d)*np.exp(-d)+(noise+1e-8)*np.eye(len(t))
    return cho_solve(cho_factor(A,lower=True),(1+ds)*np.exp(-ds))
def predictions(A,pos,rows,grid,constant,activity):
    n=len(rows);pred=np.empty((n,len(ARMS)-1));maximum=0.
    for j,(p,r) in enumerate(zip(pos,rows)):
        gp=A['pred_w'][p];h=A['H'][p]
        if not np.isfinite(A['ls'][p]):pred[j,:]=gp;continue
        nb=A['nbr'][p];nb=nb[nb>=0];q=int(grid['row_gi'][r])
        assert len(nb)<=16 and (nb<q).all() and np.all(grid['fidx'][nb]==grid['fidx'][q])
        assert np.all(grid['seg'][nb]==grid['seg'][q])
        y=grid['ti'][nb];mu=float(y.mean());ls=A['ls'][p];noise=A['noise'][p]
        w0=weights(grid['time'][nb],grid['time'][q],ls,noise)
        wc=weights(constant[nb],constant[q],ls,noise)
        wa=weights(activity[nb],activity[q],ls,noise)
        vals=[]
        for prior in (mu,h):
            for w in (w0,wc,wa):vals.append(float(prior+w@(y-prior)))
        pred[j]=vals;maximum=max(maximum,abs(vals[0]-gp))
    assert np.isfinite(pred).all() and maximum<=1e-6,'gamma-zero GP reproduction failed'
    return pred,maximum
def contrast(a,b,groups,seed):
    """Cell-aware equal-cell MSE, resampling the same shot clusters across all cells/designs."""
    unique=np.unique(np.concatenate(groups));nc=len(unique);cells=len(a)
    sa=np.zeros((nc,cells));sb=sa.copy();nn=sa.copy()
    for j,(x,y,g) in enumerate(zip(a,b,groups)):
        inv=np.searchsorted(unique,g)
        sa[:,j]=np.bincount(inv,weights=x,minlength=nc)
        sb[:,j]=np.bincount(inv,weights=y,minlength=nc)
        nn[:,j]=np.bincount(inv,minlength=nc)
    rng=np.random.default_rng(seed);draw=[];rejected=0
    while len(draw)<DRAWS:
        w=rng.multinomial(nc,np.full(nc,1./nc),size=min(500,DRAWS-len(draw)))
        den=w@nn;ok=(den>0).all(1);rejected+=int((~ok).sum());den=den[ok];w=w[ok]
        draw.extend((100*((w@sa/den).mean(1)/(w@sb/den).mean(1)-1)).tolist())
    lo,hi=np.quantile(draw,[.025,.975]);point=100*(np.mean([x.mean() for x in a])/np.mean([x.mean() for x in b])-1)
    return {'MSE_change_percent':float(point),'ci95':[float(lo),float(hi)],
            'excludes_zero':bool(lo>0 or hi<0),'cells':cells,'shot_clusters':nc,'draws':DRAWS,'empty_cell_draws_rejected':rejected}
