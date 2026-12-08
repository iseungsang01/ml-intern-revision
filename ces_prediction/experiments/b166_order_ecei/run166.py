"""Matched KSTAR input-window controls using the frozen B155 fitter."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import sys
import traceback
import types
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ARMS = ('ORDER_SHUFFLE', 'ORDER_MEAN', 'ECEI_SMOOTH', 'ECEI_CURRENT', 'ECEI_DELAY')


def transform(x, length, ids, arm):
    z = x.clone()
    p = torch.arange(x.shape[1], device=x.device).expand(len(x), -1)
    end = length[:, None] - 1
    past = p < end
    if arm == 'ORDER_SHUFFLE':
        # Query-specific pseudorandom ordering, with no access outside the window.
        key = (p + 1) + (ids[:, None] + 1) * 131
        key = ((key ^ (key >> 16)) * 73244475) & 0xFFFFFFFF
        key = ((key ^ (key >> 16)) * 73244475) & 0xFFFFFFFF
        key = torch.where(past, key ^ (key >> 16), 2**32 + p)
        index = key.argsort(dim=1, stable=True)
        z[..., :13] = x[..., :13].gather(1, index[..., None].expand(-1, -1, 13))
    elif arm == 'ORDER_MEAN':
        mean = (x[..., :13] * past[..., None]).sum(1) / end.clamp_min(1)
        z[..., :13] = torch.where(past[..., None], mean[:, None], x[..., :13])
    elif arm == 'ECEI_CURRENT':
        z[..., 9:13] = x[..., 9:13] * (~past)[..., None]
    elif arm == 'ECEI_DELAY':
        index = (p-5).clamp_min(0)
        z[..., 9:13] = x[..., 9:13].gather(1, index[..., None].expand(-1,-1,4))
        z[..., 9:13] *= ((p>=5) & (p<=end))[..., None]
    elif arm == 'ECEI_SMOOTH':
        values = x[..., 9:13]
        prefix = torch.cat((torch.zeros_like(values[:, :1]), values.cumsum(1)), dim=1)
        index = (p-4).clamp_min(0)
        prior = prefix.gather(1, index[..., None].expand(-1,-1,4))
        z[..., 9:13] = (prefix[:,1:] - prior) / (p+1-index)[..., None] * (p<=end)[..., None]
    else:
        raise ValueError(arm)
    return z


def run(args):
    sys.path.insert(0, str(args.package))
    import data155 as D
    import models155 as M
    import run155 as R
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'b165_change'))
    from read165 import pairs
    manifest = R.load(args.manifest)
    for rel, digest in manifest['sha256'].items():
        assert D.sha(args.manifest.parent/rel) == digest, rel
    baseline = R.load(args.base/'report.json')
    checks = R.load(args.base/'checks.json')
    assert checks['all_pass'] and checks['report_sha256'] == D.sha(args.base/'report.json')
    for rel, digest in R.load(args.base/'started.json')['sources'].items():
        assert D.sha(args.package.parents[2]/rel) == digest, rel
    cfg = R.load(args.package/'config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):
            del os.environ[key]
    os.environ.update(cfg['pins'])
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(cfg['GPU_memory_fraction'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    a = D.Archive(args.data_root,cfg)
    assert R.plan(a,cfg) == R.load(args.base/'split.json')
    stats = a.stats(a.dev_groups)
    batch = R.load(args.base/'qualification.json')['batch_size']
    epochs = R.load(args.base/'selection.json')['common_epoch']
    widths = M.dimensions(cfg['dropout'])
    base_cache = D.Cache(a, stats, a.dev_groups, 'cpu')
    q = a.dev_q[np.linspace(0,len(a.dev_q)-1,batch,dtype=int)]
    x, length = base_cache.windows(q)
    p = torch.arange(x.shape[1])[None,:]
    for arm in ARMS:
        z = transform(x,length,torch.as_tensor(q),arm)
        assert torch.isfinite(z).all() and torch.equal(z[...,13:],x[...,13:])
        assert torch.count_nonzero(z[p>=length[:,None]]) == 0
        if arm.startswith('ORDER'):
            assert torch.equal(z[torch.arange(len(q)),length-1],x[torch.arange(len(q)),length-1])
        else:
            assert torch.equal(x[...,:9],z[...,:9])
        if arm == 'ORDER_SHUFFLE':
            for row,n in enumerate(length.tolist()):
                assert np.array_equal(np.sort(z[row,:n-1,:13].numpy(),axis=0), np.sort(x[row,:n-1,:13].numpy(),axis=0))
        R.precision(False)
        model=M.create('TCN',cfg['seeds'][0],cfg,widths).eval()
        with torch.inference_mode():
            cpu=model(z,length)
        model=model.cuda()
        zg=transform(x.cuda(),length.cuda(),torch.as_tensor(q,device='cuda'),arm)
        assert torch.allclose(z.cuda(),zg,atol=1e-5,rtol=1e-5)
        with torch.inference_mode():
            assert torch.allclose(model(zg,length.cuda()).cpu(),cpu,atol=1e-4,rtol=1e-4)
        model.train()
        target=torch.tensor((a.y[q]-stats['target_mu'])/stats['target_sd'],device='cuda',dtype=torch.float32)
        loss=(model(zg,length.cuda())-target).square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        del model, loss, zg
    R.save(args.out/'qualification.json',dict(all_pass=True,rows=len(q),epochs=epochs,manifest=manifest))
    pred = {}
    for arm in ARMS:
        class InterventionCache(D.Cache):
            def windows(self, ids):
                window, steps = super().windows(ids)
                return transform(window,steps,torch.as_tensor(ids,device=window.device),arm),steps
        fit = types.FunctionType(R.fit.__code__, {**R.__dict__,'D':types.SimpleNamespace(**{**D.__dict__,'Cache':InterventionCache})})
        values = []
        for seed in cfg['seeds']:
            folder = args.out/'final'/f'{arm}_s{seed}'
            model_arm = 'TCN'
            outcome = fit(a,a.dev_groups,np.array([],np.int64),model_arm,seed,epochs,cfg,widths,folder,args.out,batch)
            ref = R.load(args.base/'final'/f'TCN_s{seed}'/'complete.json')
            assert all(outcome[key] == ref[key] for key in ('seed','epochs','updates','rows_per_epoch'))
            model = M.create(model_arm,seed,cfg,widths).cuda()
            assert D.sha(folder/'model.pt') == outcome['weights_sha256']
            model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
            cache = InterventionCache(a,stats,a.dev_groups,'cuda')
            values.append(R.predict(model,cache,a.test_q,model_arm,stats,batch))
            del model,cache
        pred[arm] = np.mean(values,axis=0)
        for seed,value in zip(cfg['seeds'],values):
            pred[f'{arm}_s{seed}'] = value
    for name,key in [('TEST_predictions.npz','prediction_sha256'),('TEST_support.npz','support_sha256')]:
        assert D.sha(args.base/name)==baseline[key]
    with np.load(args.base/'TEST_predictions.npz') as b:
        pred.update({k:b[k] for k in ('TCN','TCN_BES')})
    cpath=args.current/'predictions.npz'
    current=R.load(args.current/'report.json')
    cchecks=R.load(args.current/'checks.json')
    assert cchecks['all_pass'] and cchecks['report_sha256']==D.sha(args.current/'report.json')
    assert current['support_sha256']==baseline['support_sha256'] and current['prediction_sha256']==D.sha(cpath)
    with np.load(cpath) as c:
        pred['TCN_current']=c['TCN_current']
    t=a.t[a.test_q]
    group,truth=a.group[a.test_q],a.y[a.test_q]
    with np.load(args.base/'TEST_support.npz') as support:
        assert np.array_equal(support['gi'], a.gi[a.test_q]) and np.array_equal(support['truth'], truth)
        assert np.array_equal(support['group'], group) and np.array_equal(support['file'], a.file[a.test_q])
    activity = np.full(len(a.y),np.nan)
    ecei = (a.fast[:,9:13]-np.array(stats['sensor_mu'][9:13]))/np.array(stats['sensor_sd'][9:13])
    same = a.file[1:] == a.file[:-1]
    activity[1:] = np.where(same,np.mean(abs(np.diff(ecei,axis=0)),axis=1),np.nan)
    cuts = np.nanquantile(activity[a.dev_q],[1/3,2/3])
    cells={'all':np.ones(len(t),bool)}
    for n,subset in enumerate(np.array_split(np.unique(group),3)):
        cells[f'chronology_{n}']=np.isin(group,subset)
    activity=activity[a.test_q]
    for j in range(3):
        cells[f'ecei_activity_{j}']=np.isfinite(activity)&(np.digitize(activity,cuts)==j)
    contrasts={}
    for name,mask in cells.items():
        unique,idx=np.unique(group[mask],return_inverse=True)
        if len(unique)<2:
            contrasts[name]=dict(rows=int(mask.sum()),groups=len(unique),status='insufficient')
            continue
        w=np.random.default_rng(166).multinomial(len(unique), np.full(len(unique),1/len(unique)),2000)
        row={}
        for arm in ARMS:
            for ref in (('TCN','TCN_current') if arm.startswith('ORDER') else ('TCN','TCN_BES')):
                x=(truth[mask]-pred[arm][mask])**2
                y=(truth[mask]-pred[ref][mask])**2
                ratio=100*((w@np.bincount(idx,weights=x))/(w@np.bincount(idx,weights=y))-1)
                lo,hi=np.quantile(ratio,[.025,.975])
                row[f'{arm}/{ref}']=dict(mse_change_pct=float(100*(x.mean()/y.mean()-1)),ci95=[float(lo),float(hi)],excludes_zero=bool(lo>0 or hi<0))
        contrasts[name]=dict(rows=int(mask.sum()),groups=len(unique),comparisons=row)
    change={}
    for ms in (20,100,300):
        i,j=pairs(t,a.file[a.test_q],ms/1000)
        observed=truth[j]-truth[i]
        up,down=observed>=100,observed<=-100
        change[str(ms)]={'pairs':len(i),'up_pairs':int(up.sum()),'down_pairs':int(down.sum()),'models':{}}
        for name in (*ARMS,'TCN','TCN_BES','TCN_current'):
            d=pred[name][j]-pred[name][i]
            change[str(ms)]['models'][name]=dict(mae_eV=float(abs(d-observed).mean()),
                up_pct=float(100*np.mean(d[up]>0)),down_pct=float(100*np.mean(d[down]<0)))
    np.savez_compressed(args.out/'predictions.npz',**pred)
    R.save(args.out/'report.json',dict(batch='B166',contrasts=contrasts,change=change,
        predictions_sha256=D.sha(args.out/'predictions.npz'),activity_cuts=cuts.tolist(),manifest=manifest,
        legacy_designs={f'V{i}':'NOT RUN' for i in range(1,5)}))
    R.status(args.out,'complete',report_sha256=D.sha(args.out/'report.json'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('manifest','package','base','current','data-root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        with threadpool_limits(limits=1):
            run(args)
    except BaseException:
        (args.out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
