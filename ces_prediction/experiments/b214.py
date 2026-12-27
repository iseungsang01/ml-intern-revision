"""Causal MAST dynamics, Elice only. Native labels never enter the feature path."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import b208
from b213 import CARBON, moments, w1

ROOT = Path('gpu214')
ARMS = ('current','means','full','gru','joint','dynamic')
LAGS = np.arange(-39,1)
SEEDS = range(15501,15506)


def rows(s,clean):
    with np.load(f'features212/{s}.npz') as f, np.load(f'spectra211/{s}.npz') as a:
        assert np.array_equal(f['t'],a['time']) and np.array_equal(a['pixels'],np.arange(60))
        spec = np.maximum(a['ss_spectra'],0)
        y = f['profile']
        if clean:
            y[~f['clean']] = np.nan
        ok = f['supported'] & np.isfinite(y[:,4]) & np.isfinite(spec).all(1) & (spec.sum(1)>0)
        if not ok.any():
            return None
        j = f['j'][ok]
        x = f['x'][j[:,None]+LAGS].reshape(-1,40,128)
        t = f['t'][ok]
        assert np.all(f['bins'][j]<=t) and np.isfinite(x).all()
        m = spec[ok]
        return x,np.column_stack([np.log(y[ok]),f['velocity'][ok]]),m/m.sum(1,keepdims=True),t


def pairs(t,ms):
    goal = t+ms*.001
    a = np.searchsorted(t,goal).clip(0,len(t)-1)
    b = np.maximum(a-1,0)
    end = np.where(abs(t[b]-goal)<abs(t[a]-goal),b,a)
    i = np.flatnonzero((abs(t[end]-goal)<=(.00025 if ms==5 else .002)) & (t[end]>t))
    return i,end[i]


def prepare(tr,te,device):
    x,y,m = [np.concatenate([r[i] for r in tr.values()]) for i in range(3)]
    mu,sd = x.mean((0,1)),x.std((0,1))
    assert (sd>0).all()
    center,scale = np.zeros(8),np.ones(8)
    active = []
    for k in range(8):
        z = y[np.isfinite(y[:,k]),k]
        active.append(bool(len(z)>1 and z.std()>0))
        if active[-1]:
            center[k],scale[k] = z.mean(),z.std()
    assert active[4]
    prev = np.arange(len(x))
    offset = 0
    for _,_,_,t in tr.values():
        idx = np.flatnonzero(abs(np.diff(t)-.005)<=.00025)+offset+1
        prev[idx] = idx-1
        offset += len(t)
    use = prev!=np.arange(len(x))
    diff = abs(np.exp(y[use,4])-np.exp(y[prev[use],4]))
    assert len(diff)>0
    stats = dict(mu=mu.tolist(),sd=sd.tolist(),center=center.tolist(),scale=scale.tolist(),
                 active=active,rapid=float(np.quantile(diff,.9)))
    def tensor(z):
        return torch.tensor(z,dtype=torch.float32,device=device)
    val = np.concatenate([r[0] for r in te.values()])
    target = (y-center)/scale
    target[:,~np.array(active)] = np.nan
    return (tensor((x-mu)/sd),tensor(target),tensor(m),torch.tensor(prev,device=device),
            tensor((val-mu)/sd)),stats


class Net(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.project = nn.Linear(32 if arm=='means' else 128,48)
        if arm=='gru':
            self.gru = nn.GRU(48,48,batch_first=True)
        elif arm=='current':
            self.frame = nn.Linear(48,48)
        else:
            self.blocks = nn.ModuleList([nn.Sequential(nn.ConstantPad1d((2*d,0),0),
                            nn.Conv1d(48,48,3,dilation=d),nn.GELU()) for d in (1,2,4,8,16)])
        self.head = nn.Linear(48,68 if arm in ('joint','dynamic') else 8)

    def forward(self,x):
        if self.arm=='current':
            return self.head(F.gelu(self.frame(F.gelu(self.project(x[:,-1])))))
        h = self.project(x[:,:,::4] if self.arm=='means' else x)
        if self.arm=='gru':
            return self.head(self.gru(h)[0][:,-1])
        h = h.transpose(1,2)
        for block in self.blocks:
            h = h+block(h)
        return self.head(h[:,:,-1])


@torch.no_grad()
def predict(model,x,stats):
    model.eval()
    z = torch.cat([model(chunk) for chunk in x.split(512)])
    raw = z[:,:8].cpu().numpy().astype(float)*stats['scale']+stats['center']
    raw[:,~np.array(stats['active'])] = np.nan
    raw[:,:7] = np.exp(raw[:,:7])
    assert np.isfinite(raw[:,stats['active']]).all()
    if z.shape[1]>8:
        mass = z[:,8:].softmax(1).cpu().numpy().astype(float)
        assert np.isfinite(mass).all()
        raw = np.column_stack([raw,mass])
    return raw


def fit(arm,seed,data,stats,check):
    x,y,m,prev,v = data
    torch.manual_seed(seed)
    net = Net(arm).to(x.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001,fused=not check)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
    for epoch in range(1 if check else 32):
        for j in torch.randperm(len(y),device=x.device).split(128):
            pred = net(x[j])
            valid = torch.isfinite(y[j])
            loss = (F.smooth_l1_loss(pred[:,:8],y[j].nan_to_num(),reduction='none')*valid).sum()/valid.sum()
            if arm in ('joint','dynamic'):
                loss = loss+F.cross_entropy(pred[:,8:],m[j])
            if arm=='dynamic':
                k = prev[j]
                term = F.smooth_l1_loss(pred[:,4]-net(x[k])[:,4],y[j,4]-y[k,4],reduction='none')
                loss = loss+.5*term.sum()/(j!=k).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if check:
                break
        sch.step()
    return net,predict(net,v,stats)


def metrics(row,p,stats):
    _,y,m,t = row
    temp = np.exp(y[:,:7])
    out = {}
    for k in range(7):
        mask = np.isfinite(temp[:,k]) & np.isfinite(p[:,k])
        if mask.any():
            out[f'MAE_R{110+5*k}'] = abs(temp[mask,k]-p[mask,k]).mean()
    out['RMSE_R130'] = np.sqrt(np.mean((temp[:,4]-p[:,4])**2))
    for ms in (5,20,100):
        i,j = pairs(t,ms)
        a,b = temp[j,4]-temp[i,4],p[j,4]-p[i,4]
        if len(i):
            out[f'change{ms}'] = abs(a-b).mean()
        nz = a!=0
        if nz.any():
            out[f'direction{ms}'] = (np.sign(a[nz])==np.sign(b[nz])).mean()
        fast = abs(a)>stats['rapid']
        if ms==5 and fast.any():
            out['rapid5'] = abs(a[fast]-b[fast]).mean()
    ok = np.isfinite(y[:,7]) & np.isfinite(p[:,7])
    if ok.any():
        dv = y[ok,7]-p[ok,7]
        out['velocity'] = abs(dv).mean()
        out['carbon_W2'] = np.hypot(dv,np.sqrt(CARBON*temp[ok,4])-np.sqrt(CARBON*p[ok,4])).mean()
    if p.shape[1]==68:
        mu,sd = moments(m)
        a,b = moments(p[:,8:])
        out.update(pixel_W1=w1(m,p[:,8:]).mean(),centroid=abs(a-mu).mean(),width=abs(b-sd).mean())
    return out


def summarize(te,bank,stats):
    edges = np.cumsum([0]+[len(r[3]) for r in te.values()])
    allrows = {n:[metrics(r,p[a:b],stats) for r,a,b in zip(te.values(),edges,edges[1:])]
               for n,p in bank.items()}
    output = {}
    for key in sorted(set().union(*(set(d) for rr in allrows.values() for d in rr))):
        ref = 'joint' if key in ('pixel_W1','centroid','width') else 'full'
        take = [i for i,r in enumerate(allrows[ref]) if key in r]
        out = output[key] = dict(shots=len(take),reference=ref)
        if len(take)<10:
            continue
        rng = np.random.default_rng(214)
        ix = rng.integers(len(take),size=(2000,len(take)))
        def interval(x):
            l,h = np.quantile(x[ix].mean(1),[.025,.975])
            return [x.mean(),l,h,bool(l>0 or h<0)]
        control = np.asarray([allrows[ref][i][key] for i in take])
        for n,rr in allrows.items():
            if ref=='joint' and n not in ('joint','dynamic'):
                continue
            vals = np.asarray([rr[i][key] for i in take])
            out[n] = dict(value=interval(vals),delta=interval(vals-control))
    return output


def dense(models,te,stats,folder,check):
    for s,r in te.items():
        with np.load(f'features212/{s}.npz') as f:
            ends = np.flatnonzero(np.convolve(f['valid'].astype(int),np.ones(40,int),'valid')==40)+39
            x = f['x'][ends[:,None]+LAGS].reshape(-1,40,128)
            times = f['bins'][ends]
        assert len(times)>0
        z = torch.tensor((x-stats['mu'])/stats['sd'],device=next(models[0].parameters()).device,
                         dtype=torch.float32)
        p = np.mean([predict(net,z,stats) for net in models],axis=0)
        if check:
            assert p.shape==(len(times),68)
            return
        np.savez_compressed(folder/f'trace_{s}.npz',sensor_end=times,observed_time=r[3],
                            Ti=p[:,:7],velocity=p[:,7],spectrum=p[:,8:])


def main(check):
    torch.set_num_threads(1)
    shots,h = b208.b207.cohort()
    assert h==b208.DIGEST and torch.__version__=='2.6.0+cu124'
    if not check:
        ROOT.mkdir()
    inputs = sha256()
    available = []
    for s in shots:
        paths = [Path(f'{p}/{s}.npz') for p in ('features212','spectra211')]
        if all(p.exists() for p in paths):
            available.append(s)
            for f in paths:
                inputs.update(f.name.encode()+sha256(f.read_bytes()).digest())
        if check and len(available)==12:
            break
    for clean in (True,False):
        selected = {s:r for s in available if (r:=rows(s,clean)) is not None}
        jobs = b208.splits(shots,clean)
        if check:
            train = list(next(jobs)[1])
            ids = [s for s in train if s in selected][:10]
            assert len(ids)>=6
            jobs = [('check',ids,ids)]
        for tag,a,b in jobs:
            tr,te = [{s:selected[s] for s in group if s in selected} for group in (a,b)]
            assert check or (len(te)>=10 and not set(tr)&set(te))
            run = ('clean_' if clean else 'native_')+tag
            folder = ROOT/run
            if not check:
                folder.mkdir()
            data,stats = prepare(tr,te,'cpu' if check else 'cuda')
            report = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),inputs=inputs.hexdigest(),
                          train=list(tr),test=list(te),excluded=sorted((set(a)|set(b))-set(selected)),
                          stats=stats,weights={})
            bank = {}
            for arm in ARMS:
                preds,models = [],[]
                for seed in ([15501] if check else SEEDS):
                    start = time.monotonic()
                    model,p = fit(arm,seed,data,stats,check)
                    preds.append(p)
                    if arm=='dynamic':
                        models.append(model)
                    if not check:
                        path = folder/f'{arm}_{seed}.pt'
                        torch.save(dict(state=model.state_dict(),stats=stats),path)
                        report['weights'][path.name] = sha256(path.read_bytes()).hexdigest()
                        print('done',run,path.name,round(time.monotonic()-start,2))
                bank[arm] = np.mean(preds,axis=0)
                if arm=='dynamic':
                    dense(models,te,stats,folder,check)
            report['metrics'] = summarize(te,bank,stats)
            if not check:
                np.savez_compressed(folder/'paired.npz',**bank)
                (folder/'report.json').write_text(json.dumps(report,allow_nan=False))
            print('checked',run,len(te),len(data[-1]),stats['active'])
    print('checks passed' if check else 'all complete')


if __name__=='__main__':
    main('--check' in sys.argv)
