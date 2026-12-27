"""B208. Run from mast198 with env/bin/python -u b208.py [--check]."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import b207

OUT = Path("gpu208")
DIGEST = "32971ee1c4c3f11b301cb070c2c2b69b6673b4ee949c3d8834e4d9f4bc921dc0"
ARMS = ("TCN","current","LSTM","Mixer","MLP","last2","last4","huber","l1")
SEEDS = range(15501,15511)


class Model(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(32,1))
        if name in ("TCN","current"):
            layers = []
            for i,d in enumerate([1,2,1]):
                layers.extend([nn.ConstantPad1d((2*d,0),0),
                               nn.Conv1d(32,32,3,dilation=d),nn.ReLU()])
            self.net = nn.Sequential(*layers)
        elif name=="LSTM":
            self.net = nn.LSTM(32,32,batch_first=True)
        elif name=="Mixer":
            self.net = nn.Linear(32,32)
            self.time = nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,8))
            self.channel = nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,32))
        elif name=="MLP":
            self.net = nn.Sequential(nn.Linear(32,64),nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(64,1))
        else:
            raise ValueError(name)

    def forward(self,x):
        if self.name=="current":
            x = x[:,-1:].expand_as(x)
        if self.name in ("TCN","current"):
            h = self.net(x.transpose(1,2))[:,:,-1]
        elif self.name=="Mixer":
            h = self.net(x)
            h = h + self.time(h.transpose(1,2)).transpose(1,2)
            h = (h + self.channel(h)).mean(1)
        elif self.name=="LSTM":
            h = self.net(x)[0][:,-1]
        else:
            h = self.net(x[:,-1])
        return self.head(h).flatten()


def splits(shots,clean):
    data = {}
    for s,(c,x,y,t,m) in shots.items():
        if clean:
            x,y,t = x[m],y[m],t[m]
        if len(y):
            data[s] = (x,y,t)
    a,b = [[s for s in sorted(data) if shots[s][0]==c] for c in ("M8","M9")]
    assert (len(a),len(b))==((432,455) if clean else (435,455))
    i,j = int(.8*len(a)),int(.8*len(b))
    for tag,tr,te in [("forward",a,b),("M8",a[:i],a[i:]),
                      ("M9",b[:j],b[j:]),("pool",a+b[:j],b[j:])]:
        assert not set(tr)&set(te) and max(tr)<min(te) and len(te)>=10
        yield tag, {s:data[s] for s in tr}, {s:data[s] for s in te}


def prepare(train,test):
    x,y = [np.concatenate([r[i] for r in train.values()]) for i in (0,1)]
    v = np.concatenate([r[0] for r in test.values()])
    mu,sd = x.mean((0,1)),x.std((0,1))
    assert np.all(sd>0) and y.std()>0
    stats = dict(mu=mu.tolist(),sd=sd.tolist(),center=float(y.mean()),scale=float(y.std()))
    tensors = [torch.tensor(a,dtype=torch.float32,device="cuda")
               for a in ((x-mu)/sd,(y-y.mean())/y.std(),(v-mu)/sd)]
    return tensors,stats


def view(x,name):
    if name.startswith("last"):
        k = int(name[-1])
        return torch.cat((x[:,-k:-k+1].expand(-1,8-k,-1),x[:,-k:]),dim=1)
    return x


def fit(name,seed,data,stats,check=False):
    x,y,v = data
    torch.manual_seed(seed)
    model = Model(name if name in ARMS[:5] else "TCN").cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001,fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
    criterion = {"huber":nn.SmoothL1Loss(),"l1":nn.L1Loss()}.get(name,nn.MSELoss())
    inp = view(x,name)
    for epoch in range(1 if check else 32):
        for j in torch.randperm(len(y),device="cuda").split(128):
            loss = criterion(model(inp[j]),y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if check:
                break
        sch.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(t) for t in view(x[:128] if check else v,name).split(1024)])
        pred = pred.cpu().numpy().astype(float)*stats["scale"]+stats["center"]
    assert np.isfinite(pred).all()
    return model,pred


def measures(y,t,p):
    err = p-y
    out = dict(RMSE=(err@err,len(y)),MAE=(abs(err).mean(),1))
    for ms in (20,100):
        goal = t+ms/1000
        j = np.searchsorted(t,goal).clip(0,len(t)-1)
        earlier = np.maximum(0,j-1)
        j = np.where(abs(t[earlier]-goal)<abs(t[j]-goal),earlier,j)
        keep = (abs(t[j]-goal)<=.002)&(t[j]>t)
        a,b = (y[j]-y)[keep],(p[j]-p)[keep]
        if len(a):
            out[f"change{ms}"] = (abs(a-b).mean(),1)
        nz = a!=0
        if nz.any():
            out[f"direction{ms}"] = ((np.sign(a[nz])==np.sign(b[nz])).mean(),1)
    return out


def summary(test,preds,baseline=None):
    starts = np.cumsum([0]+[len(r[1]) for r in test.values()])
    def collect(p):
        return [measures(y,t,p[l:h]) for (_,y,t),l,h in zip(test.values(),starts,starts[1:])]
    items = {n:collect(p) for n,p in preds.items()}
    ref = {n:collect(p) for n,p in baseline.items()} if baseline is not None else None
    results = {n:{} for n in preds}
    rng = np.random.default_rng(208)
    for key in ("RMSE","MAE","change20","direction20","change100","direction100"):
        keep = [i for i,r in enumerate(items["TCN"]) if key in r]
        assert len(keep)>=2
        ix = rng.integers(len(keep),size=(2000,len(keep)))
        def compute(rows):
            num,den = np.array([rows[i][key] for i in keep]).T
            z = np.r_[num.sum()/den.sum(),num[ix].sum(1)/den[ix].sum(1)]
            return np.sqrt(z) if key=="RMSE" else z
        def interval(z):
            lo,hi = np.quantile(z[1:],[.025,.975])
            return [z[0],lo,hi,bool(lo>0 or hi<0)]
        control = compute(items["TCN"])
        for n,r in items.items():
            v = compute(r)
            result = dict(shots=len(keep),estimate=interval(v),vs_TCN=interval(v-control))
            if ref is not None:
                result["vs_target"] = interval(v-compute(ref[n]))
            results[n][key] = result
    return results


def main(check):
    assert sys.version_info[:3]==(3,10,12) and torch.__version__=="2.6.0+cu124"
    assert np.__version__=="1.26.4" and pd.__version__=="2.2.3"
    print("GPU",torch.cuda.get_device_name())
    shots,h = b207.cohort()
    assert h==DIGEST
    if not check:
        OUT.mkdir()
    source = {p.name:sha256(p.read_bytes()).hexdigest() for p in map(Path,(__file__,b207.__file__))}
    for clean in (True,False):
        baseline = None
        for tag,tr,te in splits(shots,clean):
            run = ("clean_" if clean else "native_")+tag
            data,stats = prepare(tr,te)
            print(run,len(tr),len(te),len(data[1]),len(data[2]))
            if check:
                if tag=="forward":
                    for arm in ARMS:
                        fit(arm,15501,data,stats,True)
                    y = np.concatenate([r[1] for r in tr.values()])
                    tr_pred = np.full(len(y),stats["center"])
                    summary(tr,{"TCN":tr_pred},{"TCN":tr_pred})
                continue
            folder = OUT/run
            folder.mkdir()
            report = dict(sources=source,digest=h,train=list(tr),test=list(te),stats=stats,
                          weights={},rows=len(data[2]))
            bank = {n:[] for n in ARMS}
            for seed in SEEDS:
                for name in ARMS:
                    start = time.monotonic()
                    model,p = fit(name,seed,data,stats)
                    bank[name].append(p)
                    path = folder/f"{name}_{seed}.pt"
                    torch.save(dict(state=model.state_dict(),stats=stats),path)
                    report["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
                    np.save(path.with_suffix(".npy"),p)
                    print("done",run,path.name,round(time.monotonic()-start,2))
            preds = {n:np.mean(a,axis=0) for n,a in bank.items()}
            preds["ensemble"] = (preds["TCN"]+preds["Mixer"])/2
            starts = np.cumsum([0]+[len(r[1]) for r in te.values()])[:-1]
            preds["persistence"] = np.roll(preds["current"],1)
            preds["persistence"][starts] = stats["center"]
            if tag=="pool":
                assert list(te)==target_ids
            report["metrics"] = summary(te,preds,baseline if tag=="pool" else None)
            if tag=="M9":
                baseline,target_ids = preds,list(te)
            (folder/"report.json").write_text(json.dumps(report,allow_nan=False))
            print("scored",run)
    print("checks passed" if check else "all complete")


if __name__=="__main__":
    main(sys.argv[1:]==["--check"])
