"""Matched streamed sensor/history/temperature-feedback controls."""
import os,sys,time,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b153'
sys.path.insert(0,str(HERE.parent/'b152_uncertainty'))
import common152 as P
import data152 as D
O=P.O;np=P.np;torch=P.torch;UNITS=P.UNITS
ARMS=('history_BE','feedback_BE','history_BEMC','BES_only','ECEI_only','snapshot_BE')
EPOCHS=16;CHECKPOINTS=(8,16);DELAYS=(0.,.01,.03,.05)

def pins():P.pins();os.environ['CES_B153_SCOPE']='ZERO_F_SENSOR_FEEDBACK_DELAY'

def sources():
    result=P.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B153.md']:
        rel=p.relative_to(ROOT).as_posix();raw=subprocess.check_output(['git','show',os.environ['KSTAR_B153_COMMIT']+':'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),rel;result[rel]=O.sha(p)
    return result

def status(phase,unit=None,**kw):O.save((OUT/unit if unit else OUT)/'status.json',dict(phase=phase,unit=unit,updated=time.time(),**kw))

def build(ctx,role,stats=None):
    a=P.N.build(ctx,role)
    if stats is None:mc,stats,receipt=D.fit(ctx,a)
    else:mc,receipt=D.apply(ctx,a,stats,role)
    a['mc']=mc;return a,stats,receipt

def load(unit,arm,device='cpu'):
    model,receipt=P.backbone(unit,device)
    # Columns unused in the parent are zero-initialized in every paired arm.
    with torch.no_grad():model.stem.weight[:,[13,14,16,19,20]]=0.
    return model,receipt

def inputs(x,mc,arm,previous):
    x=x.clone();x[:,13:15]=0.;x[:,16:]=0.
    if arm=='history_BEMC':x[:,13:15]=mc[:,:2];x[:,19:21]=mc[:,2:]
    if arm=='BES_only':x[:,9:13]=0.
    if arm=='ECEI_only':x[:,:9]=0.
    if arm=='feedback_BE':x[:,16]=previous
    return x

def detach(state):return None if state is None else tuple(v.detach() for v in state)

def delayed(a,ctx,delay):
    source=np.full(len(a['gi']),-1,np.int64);x=np.zeros_like(a['X35']);mc=np.zeros_like(a['mc'])
    for start,n in a['segments']:
        start,n=int(start),int(n);tm=ctx.G['time'][a['gi'][start:start+n]]
        ids=np.searchsorted(tm,tm-delay+1e-9,side='right')-1;good=ids>=0;rows=start+np.flatnonzero(good);chosen=start+ids[good]
        assert np.all(ctx.G['time'][a['gi'][chosen]]<=ctx.G['time'][a['gi'][rows]]-delay+1.1e-9)
        source[rows]=chosen;x[rows,:13]=a['X35'][chosen,:13];mc[rows]=a['mc'][chosen]
    x[:,15]=a['X35'][:,15]  # query clock does not become the sensor clock
    if delay==0:assert np.array_equal(x,a['X35']) and np.array_equal(mc,a['mc']) and np.array_equal(source,np.arange(len(x)))
    return x,mc,source

def predict(model,a,arm,x=None,mc=None,device='cuda'):
    x=a['X35'] if x is None else x;mc=a['mc'] if mc is None else mc;model=model.to(device).eval();out=np.empty(len(x),np.float64)
    # Parallel independent segments; hidden state is never shared across segments.
    with torch.inference_mode():
        if arm!='feedback_BE':
            for start,n in a['segments']:
                start,n=int(start),int(n);xx=torch.from_numpy(x[start:start+n]).to(device);mm=torch.from_numpy(mc[start:start+n]).to(device)
                xx=inputs(xx,mm,arm,torch.zeros(n,device=device))
                if arm=='snapshot_BE':
                    values=[]
                    for j in range(0,n,512):values.append(model(xx[j:j+512,None])[:,0,0].cpu().numpy())
                    out[start:start+n]=np.concatenate(values)
                else:out[start:start+n]=model(xx[None])[0,:,0].cpu().numpy()
            assert np.isfinite(out).all();return out
        for begin in range(0,len(a['segments']),16):
            segments=a['segments'][begin:begin+16];state=None;previous=torch.zeros(len(segments),device=device)
            for offset in range(int(segments[:,1].max())):
                good=offset<segments[:,1];ids=np.minimum(segments[:,0]+offset,len(x)-1)
                xx=torch.from_numpy(x[ids]).to(device);mm=torch.from_numpy(mc[ids]).to(device);xx=inputs(xx,mm,arm,previous)
                pred,state=model.forward_step(xx,None if arm=='snapshot_BE' else state);pred=pred[:,0];previous=pred.detach()
                assert torch.isfinite(pred).all();out[ids[good]]=pred.cpu().numpy()[good]
    return out
