"""Fine-tune frozen BES-only TCN copies with matched optimization budgets."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ARMS=('point','point_change','point_change_tail')


def components(pred, old_pred, target, old_target, paired, threshold):
    residual=pred-target
    point=residual.square().mean()
    delta=((residual-(old_pred-old_target)).square()*paired).sum()/paired.sum().clamp_min(1)
    tail=torch.relu(residual.abs()-threshold).square().mean()
    return point,delta,tail


def compare(mask, group, original, candidate):
    groups,inverse=np.unique(group[mask],return_inverse=True)
    if len(groups)<2:
        return dict(rows=int(mask.sum()),groups=len(groups),status='insufficient')
    count=np.bincount(inverse)
    w=np.random.default_rng(169).multinomial(len(groups),np.full(len(groups),1/len(groups)),5000)
    before,after=original[mask],candidate[mask]
    diff=after-before
    draws=(w@np.bincount(inverse,weights=diff))/(w@count)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(rows=int(mask.sum()),groups=len(groups),baseline=float(before.mean()),candidate=float(after.mean()),
                difference=float(diff.mean()),difference_sum=float(diff.sum()),ci95=[float(lo),float(hi)],
                excludes_zero=bool(lo>0 or hi<0))


def run(args):
    sys.path.insert(0,str(args.package))
    import data155 as D
    import models155 as M
    import run155 as R
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'b165_change'))
    from read165 import pairs
    manifest=R.load(args.manifest)
    for rel,expected in manifest['sha256'].items():
        assert D.sha(args.manifest.parent/rel)==expected
    base=args.base
    report=R.load(base/'report.json')
    audit=R.load(base/'checks.json')
    assert audit['all_pass'] and audit['report_sha256']==D.sha(base/'report.json')
    for rel,h in R.load(base/'started.json')['sources'].items():
        assert D.sha(args.package.parents[2]/rel)==h,rel
    assert report['prediction_sha256']==D.sha(base/'TEST_predictions.npz')
    assert report['support_sha256']==D.sha(base/'TEST_support.npz')
    config=R.load(args.package/'config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):
            del os.environ[key]
    os.environ.update(config['pins'])
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(config['GPU_memory_fraction'])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    a=D.Archive(args.data_root,config)
    assert R.plan(a,config)==R.load(base/'split.json')
    stats=a.stats(a.dev_groups)
    train,test=a.dev_q,a.test_q
    target_sd=stats['target_sd']
    with np.load(base/'TEST_support.npz') as s:
        assert np.array_equal(s['gi'],a.gi[test]) and np.array_equal(s['truth'],a.y[test])
        assert np.array_equal(s['group'],a.group[test]) and np.array_equal(s['file'],a.file[test])
    with np.load(base/'TEST_predictions.npz') as data:
        original=data['TCN_BES']
        baseline_seed={seed:data[f'TCN_BES_s{seed}'] for seed in config['seeds']}
    def matched(rows):
        l,r=pairs(a.t[rows],a.file[rows],.1)
        assert np.array_equal(a.file[rows[l]],a.file[rows[r]])
        assert np.max(abs(a.t[rows[r]]-a.t[rows[l]]-.1))<=.00500000001
        return l,r
    l,r=matched(train)
    assert not np.intersect1d(train,test).size
    earlier=train.copy()
    earlier[r]=train[l]
    paired=np.zeros(len(train),bool)
    paired[r]=True
    cache=D.Cache(a,stats,a.dev_groups,'cuda')
    y=cache.y
    def initial(seed):
        key=f'TCN_BES_s{seed}'
        folder=base/'final'/key
        assert D.sha(folder/'model.pt')==R.load(folder/'complete.json')['weights_sha256']
        model=M.create('TCN_BES',seed,config,{}).cuda()
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
        return model
    def predictions(model,pos):
        current=torch.as_tensor(train[pos],device='cuda')
        previous=torch.as_tensor(earlier[pos],device='cuda')
        window,steps=cache.windows(torch.cat((current,previous)))
        pred=model(M.mask_modality(window,'TCN_BES'),steps)
        return (pred[:len(pos)],pred[len(pos):],y[current],y[previous],
                torch.as_tensor(paired[pos],device='cuda'))
    def forward(model,pos):
        return components(*predictions(model,pos),400/target_sd)
    proof={}
    for seed in config['seeds']:
        model=initial(seed)
        sample=np.arange(0,len(test),max(len(test)//64,1))[:64]
        replay=R.predict(model,cache,test[sample],'TCN_BES',stats,64)
        assert np.allclose(replay,baseline_seed[seed][sample],atol=.1,rtol=1e-5)
        model.train()
        R.precision(True)
        raw=predictions(model,np.flatnonzero(paired)[:64])
        terms=components(*raw,400/target_sd)
        new,old,target,previous,eligible=(item.detach().cpu().numpy() for item in raw)
        residual=new-target
        expected=[np.mean(residual**2),np.mean((residual[eligible]-(old-previous)[eligible])**2),
                  np.mean(np.maximum(np.abs(residual)-400/target_sd,0)**2)]
        assert np.allclose([float(term.detach()) for term in terms],expected,atol=1e-6,rtol=1e-5)
        assert all(torch.isfinite(term) and term>=0 for term in terms)
        sum(terms).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        proof[str(seed)]=dict(replay_error_eV=float(np.max(abs(replay-baseline_seed[seed][sample]))),
                              initial_losses=[float(term.detach()) for term in terms])
        del model,terms,raw
    R.save(args.out/'qualification.json',dict(all_pass=True,proof=proof,train_rows=len(train),train_pairs=len(l)))
    preds={'original':original}
    for arm in ARMS:
        arms=[]
        for seed in config['seeds']:
            folder=args.out/'final'/f'{arm}_s{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            model=initial(seed)
            opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=0)
            for epoch in range(4):
                model.train()
                R.precision(True)
                torch.manual_seed(seed+epoch)
                order=np.random.default_rng(seed+epoch).permutation(len(train))
                for start in range(0,len(order),64):
                    opt.zero_grad(set_to_none=True)
                    p,d,t=forward(model,order[start:start+64])
                    loss=p+(d if arm!='point' else 0)+(t if arm=='point_change_tail' else 0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    opt.step()
                    if start%(64*200)==0:
                        R.status(args.out,'training',arm=arm,seed=seed,epoch=epoch+1,epochs=4,rows_done=start)
                torch.save(model.state_dict(),folder/f'epoch_{epoch+1}.pt')
            path=folder/'epoch_4.pt'
            R.save(folder/'complete.json',dict(weights_sha256=D.sha(path),seed=seed,epochs=4,rows_per_epoch=len(train)))
            arms.append(R.predict(model,cache,test,'TCN_BES',stats,128))
            del model,opt
        preds[arm]=np.mean(arms,axis=0)
    np.savez_compressed(args.out/'predictions.npz',**preds)
    f,j=matched(test)
    truth=a.y[test]
    delta=truth[j]-truth[f]
    groups=a.group[test]
    bins=np.digitize(a.horizon[test],[.5,3.])
    cells={'all':np.ones(len(test),bool)}
    for i in range(3):
        cells[f'elapsed_{i}']=bins==i
    for i,subset in enumerate(np.array_split(np.unique(groups),3)):
        cells[f'chronology_{i}']=np.isin(groups,subset)
    result={}
    for arm in ARMS:
        for ref in (('original',) if arm=='point' else ('original','point')):
            u,v=preds[ref],preds[arm]
            e,b=abs(truth-u),abs(truth-v)
            du,dv=u[j]-u[f],v[j]-v[f]
            result[arm+'/'+ref]={}
            for cell,mask in cells.items():
                hits=mask[j]
                result[arm+'/'+ref][cell]=dict(
                    mae=compare(mask,groups,e,b),mse=compare(mask,groups,e**2,b**2),
                    tail=compare(mask,groups,(e>400).astype(float),(b>400).astype(float)),
                    change_mae=compare(hits,groups[j],abs(delta-du),abs(delta-dv)),
                    up=compare(hits&(delta>=100),groups[j],(du>0).astype(float),(dv>0).astype(float)),
                    down=compare(hits&(delta<=-100),groups[j],(du<0).astype(float),(dv<0).astype(float)))
    R.save(args.out/'report.json',dict(batch='B169',comparisons=result,rows=len(test),pairs=len(j),manifest=manifest,
        prediction_sha256=D.sha(args.out/'predictions.npz'),legacy_designs={f'V{i}':'NOT RUN' for i in range(1,5)}))
    R.status(args.out,'complete',report_sha256=D.sha(args.out/'report.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('manifest','base','data-root','package','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        with threadpool_limits(limits=1):
            run(args)
    except BaseException:
        (args.out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
