"""Elice B217: paired temporal and spatial experts under nominal and shuffled layouts."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
import numpy as np
import torch
from torch import nn
import b216 as base

OUT = Path("gpu217")
ARMS = ("grid","shuffle","temporal","uniform","radial","vertical")


class Branch(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.input = nn.Linear(width,32)
        self.temporal = nn.Sequential(nn.ConstantPad1d((4,0),0),nn.Conv1d(32,32,5),nn.GELU(),
                                      nn.ConstantPad1d((8,0),0),nn.Conv1d(32,32,5,dilation=2),nn.GELU())
        self.head = nn.Linear(32,1)

    def forward(self,x):
        h = self.temporal(self.input(x).transpose(1,2))
        h = .5*(h[:,:,-1]+h.mean(2))
        return h,self.head(h)


class Experts(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        self.arm = arm
        use = [0]
        if arm not in ('temporal','vertical'):
            use.append(1)
        if arm not in ('temporal','radial'):
            use.append(2)
        self.use = use
        self.blocks = nn.ModuleList([Branch([64,56,48][i]) for i in use])
        if arm not in ('temporal','uniform'):
            self.gate = nn.Sequential(nn.Linear(len(use)*32,32),nn.GELU(),nn.Linear(32,len(use)))
        p = base.grids()[seed-15500 if arm=='shuffle' else 0].reshape(4,8)
        for name,a,b in [('r',p[:,1:],p[:,:-1]),('z',p[1:],p[:-1])]:
            self.register_buffer(name,torch.tensor(np.stack([a.flatten(),b.flatten()]),dtype=torch.long))

    def forward(self,x):
        pieces = [x.flatten(2)]
        for i in self.use[1:]:
            a,b = (self.r if i==1 else self.z).unbind(0)
            pieces.append((x.index_select(2,a)-x.index_select(2,b)).flatten(2))
        h,v = zip(*(block(a) for block,a in zip(self.blocks,pieces)))
        values = torch.cat(v,1)
        if hasattr(self,'gate'):
            w = self.gate(torch.cat(h,1)).softmax(1)
        else:
            w = torch.full_like(values,1/len(h))
        return (values*w).sum(1),w


def fit(arm,seed,x,y,v,check):
    torch.manual_seed(seed)
    model = Experts(arm,seed).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=not check)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
    for epoch in range(1 if check else 32):
        for j in torch.randperm(len(x),device=x.device).split(256):
            loss = nn.functional.smooth_l1_loss(model(x[j])[0],y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if check:
                break
        sched.step()
    model.eval()
    with torch.no_grad():
        p,w = [torch.cat(t).cpu().numpy().astype(float) for t in zip(*(model(b) for b in v.split(512)))]
    assert np.isfinite(p).all() and np.allclose(w.sum(1),1)
    return model,p,w


def assess(bank,te):
    counts = np.array([len(r[1]) for r in te.values()])
    starts = np.cumsum(np.r_[0,counts])[:-1]
    actual = np.concatenate([r[1] for r in te.values()])
    ix = np.random.default_rng(217).integers(len(te),size=(2000,len(te)))
    results = {}
    for key in ('MAE','RMSE'):
        curves = {}
        for n,p in bank.items():
            err = np.mean(p,0)-actual
            if key=='MAE':
                a = np.add.reduceat(abs(err),starts)/counts
                curves[n] = np.r_[a.mean(),a[ix].mean(1)]
            else:
                a = np.add.reduceat(err**2,starts)
                curves[n] = np.sqrt(np.r_[a.sum()/len(err),a[ix].sum(1)/counts[ix].sum(1)])
        results[key] = {n:base.interval(a) for n,a in curves.items()}
        for n in ARMS[1:]:
            results[key]['grid_minus_'+n] = base.interval(curves['grid']-curves[n])
    dif = abs(np.asarray(bank['grid'])-actual)-abs(np.asarray(bank['shuffle'])-actual)
    results['seed_MAE_delta'] = (np.add.reduceat(dif,starts,axis=1)/counts).mean(1).tolist()
    return results


def main(check):
    torch.set_num_threads(1)
    assert sha256(Path(base.__file__).read_bytes()).hexdigest()=='c0a7754caf21725affd6ce6dc2a505d765c1dba05168e16c86be24959b2181a5'
    shots,cache = base.read()
    if not check:
        OUT.mkdir()
    def tensor(a):
        return torch.tensor(a,device='cpu' if check else 'cuda',dtype=torch.float32)
    for tag,tr,te,missing in base.designs(shots,cache):
        if check:
            tr = dict(list(tr.items())[:16])
            te = tr
        x,v,stats = base.scaled(tr,te)
        y = np.concatenate([r[1] for r in tr.values()])
        mu,sd = y.mean(),y.std()
        assert sd>0
        x,y,v = tensor(x),tensor((y-mu)/sd),tensor(v)
        print(tag,len(x),len(v),flush=True)
        report = dict(train=list(tr),test=list(te),excluded=missing,normalization=stats,
                      mean=mu,sd=sd,hashes={},gate={},code=sha256(Path(__file__).read_bytes()).hexdigest())
        bank = {n:[] for n in ARMS}
        for seed in ([15501] if check else range(15501,15506)):
            for arm in ARMS:
                start = time.monotonic()
                model,p,w = fit(arm,seed,x,y,v,check)
                bank[arm].append(p*sd+mu)
                if not check:
                    path = OUT/f'{tag}_{arm}_{seed}.pt'
                    torch.save(model.state_dict(),path)
                    report['hashes'][path.name] = sha256(path.read_bytes()).hexdigest()
                    report['gate'][path.name] = w.mean(0).tolist()
                    np.save(path.with_suffix('.npy'),bank[arm][-1])
                    print('done',path.name,round(time.monotonic()-start,2),flush=True)
        report['metrics'] = assess(bank,te)
        if check:
            print('checks passed')
            return
        (OUT/(tag+'.json')).write_text(json.dumps(report,allow_nan=False))
    print('all complete')


if __name__=='__main__':
    main('--check' in sys.argv)
