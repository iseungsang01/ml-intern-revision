"""Discarded CPU numerical qualification on actual TRAIN; not a speed probe."""
import sys,copy
import common152 as C
import data152 as D
sys.path.insert(0,str(C.HERE.parent/'b153_sensor_feedback'))
import common153 as F
O=C.O;np=C.np;torch=C.torch

def main():
    assert C.ROOT.as_posix()=='/home/elicer/extra_jobs/kstar_ces/repo','Elice only';F.pins();receipt=F.sources();ctx=O.D.Context();unit=C.UNITS[0];ctx.unit(unit);a=C.N.build(ctx,'train');mc,stats,files=D.fit(ctx,a)
    choices=[(int(s),int(n)) for s,n in a['segments'] if n>=64 and a['eligible'][s:s+32].any()];assert choices;start,n=choices[0];n=64;x=torch.from_numpy(a['X35'][start:start+n]);mm=torch.from_numpy(mc[start:start+n]);base,source=C.backbone(unit)
    base.eval()
    with torch.no_grad():hidden,p=C.A.feature_rows(base,x[None]);direct=base(x[None])[0,:,0]
    assert torch.allclose(p[0],direct,atol=1e-5,rtol=1e-5)
    feature=np.c_[hidden[0].numpy(),a['X'][start:start+n],mc[start:start+n]].astype(np.float32);mask=a['eligible'][start:start+n];y=torch.from_numpy(((a['y'][start:start+n][mask]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).astype(np.float32));records={}
    for arm in ('variance_BE','variance_BEMC','joint_0'):
        model=C.Head(unit,arm);xx=feature.copy()
        if arm!='variance_BEMC':xx[:,-4:]=0.
        xx=torch.from_numpy(xx);out=model(xx);m,v=C.distribution(p[0].detach(),out,arm);loss=C.nll(y,m[mask],v[mask]).mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);torch.optim.AdamW(model.parameters(),lr=1e-3).step()
        model.eval()
        with torch.no_grad():actual=model(xx).numpy()
        assert np.allclose(actual,C.head_numpy(model,xx.numpy()),atol=1e-5,rtol=1e-5);records[arm]={'finite_real_TRAIN_gradient':True,'NumPy_replay':True}
    for arm in F.ARMS:
        model,_=F.load(unit,arm);model.eval();previous=torch.zeros(1);state=None;values=[]
        with torch.no_grad():
            for j in range(n):
                row=F.inputs(x[j:j+1],mm[j:j+1],arm,previous);out,state=model.forward_step(row,None if arm=='snapshot_BE' else state);previous=out[:,0];values.append(float(previous[0]))
            if arm!='feedback_BE':
                full=F.inputs(x,mm,arm,torch.zeros(n));vector=model(full[:,None])[:,0,0] if arm=='snapshot_BE' else model(full[None])[0,:,0];assert np.allclose(vector.numpy(),values,atol=1e-4,rtol=1e-4)
        # One real-label streamed gradient probe, discarded without checkpoint.
        model.train();previous=torch.zeros(1);state=None;pred=[]
        for j in range(32):
            row=F.inputs(x[j:j+1],mm[j:j+1],arm,previous);out,state=model.forward_step(row,None if arm=='snapshot_BE' else state);previous=out[:,0].detach();pred.append(out[:,0])
        take=mask[:32]
        if take.any():
            target=torch.from_numpy(((a['y'][start:start+32][take]-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).astype(np.float32));loss=(torch.cat(pred)[take]-target).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);torch.optim.AdamW(model.parameters(),lr=1e-5).step();assert all(torch.isfinite(p).all() for p in model.parameters())
        else:raise RuntimeError('Qualification prefix has no actual eligible labels')
        records[arm]={'real_TRAIN_stream_32step_gradient':True,'CPU_serial_vector':arm!='feedback_BE','actual_CES_inputs':0}
    value={'all_pass':True,'unit':unit,'sources':receipt,'backbone':source,'TRAIN_prepared_sha256':ctx.prepared['artifact_sha256'],'Mirnov_stats':stats,'Mirnov_files':files,'checks':records,'limits':['CPU only preflight; GPU qualification remains gated at worker start.','Probe fits discarded; no timing benchmark or production checkpoint.']}
    O.save(C.ROOT/'data/maintenance/b152_b153_preflight.json',value);print('REAL_TRAIN_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
