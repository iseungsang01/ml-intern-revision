"""B206 sensitivity. Run in mast198 after B202."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd


def sample(t, v, q):
    valid = np.isfinite(t) & np.isfinite(v)
    t, v = t[valid].astype(float), v[valid].astype(float)
    if not len(t) or not np.all(np.diff(t) > 0):
        raise InvalidClock
    j = np.searchsorted(t, q, side="right") - 1
    return np.where((j >= 0) & (q-t[j] <= .002), v[j], np.nan)


def rows(a, b, da):
    if not {"anb_time", "anb_ss_sum_power"} <= set(a.files):
        return "missing_power"
    if not {"ane_time", "ane_density"} <= set(b.files):
        return "missing_density"
    r = a["act_majorradius"].astype(float)
    if not np.isfinite(r).any() or np.nanmin(abs(r-1.30)) > .02:
        return "radius"
    k = np.nanargmin(abs(r-1.30))
    t = a["act_time"].astype(float)
    y = a["act_ss_temperature"][:, k].astype(float)
    e = a["act_ss_temperature_error"][:, k]
    good = np.isfinite(t) & np.isfinite(y) & (y > 0) & (e > 0) & (e <= .5*y)
    t, y = t[good], y[good]
    if not np.all(np.diff(t) > 0):
        return "clock"
    block = np.cumsum(np.diff(t,prepend=-np.inf)>=.5)
    keep = np.flatnonzero(y<=3000.)
    dup = (np.diff(y[keep])==0) & (np.diff(block[keep])==0)
    keep = np.delete(keep,np.flatnonzero(dup)+1)
    t,y = t[keep],y[keep]
    q = t[:, None] - np.arange(7,-1,-1)*.005
    x = np.column_stack((sample(a["anb_time"], a["anb_ss_sum_power"], q),
                         sample(b["ane_time"], b["ane_density"], q),
                         sample(da['time'], da['dalpha'], q), y))
    x = x[np.isfinite(x).all(1)]
    return x if len(x) >= 5 else "few_complete"



class InvalidClock(Exception):
    pass

import torch
from torch import nn

OUT = Path("gpu206")


class Model(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(32,1))
        if name in ("TCN","current"):
            layers = []
            for i,d in enumerate([1,2,1]):
                layers.extend([nn.ConstantPad1d((2*d,0),0),
                               nn.Conv1d(32 if i else 3,32,3,dilation=d),nn.ReLU()])
            self.net = nn.Sequential(*layers)
        elif name=="LSTM":
            self.net = nn.LSTM(3,32,batch_first=True)
        elif name=="Mixer":
            self.net = nn.Linear(3,32)
            self.time = nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,8))
            self.channel = nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,32))
        elif name=="MLP":
            self.net = nn.Sequential(nn.Linear(3,64),nn.ReLU())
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


def score(tag, train, test, rng, extra):
    assert not extra and train and len(test)>=2 and not set(train)&set(test)
    d,v = (np.vstack(list(g.values())) for g in (train,test))
    mu,sd = d.mean(0),d.std(0)
    assert (sd>0).all()
    x,z = [torch.tensor((a-mu)/sd,device="cuda",dtype=torch.float32) for a in (d,v)]
    inputs,valid = [a[:,:24].reshape(-1,3,8).transpose(1,2).contiguous() for a in (x,z)]
    pred = {}
    out = dict(train=len(train),test=len(test),rows=len(v),models={},weights={},params={})
    for name in ("TCN","current","LSTM","Mixer","MLP"):
        pp = []
        for seed in (15501,15502,15503):
            torch.manual_seed(seed)
            model = Model(name).cuda()
            out["params"][name] = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001,fused=True)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
            for epoch in range(32):
                for j in torch.randperm(len(d),device="cuda").split(128):
                    loss = (model(inputs[j])-x[j,-1]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
                schedule.step()
            model.eval()
            with torch.no_grad():
                y = torch.cat([model(a) for a in valid.split(1024)]).cpu().numpy().astype(float)
            assert np.isfinite(y).all()
            pp.append(y*sd[-1]+mu[-1])
            path = OUT/f"{tag}_{name}_{seed}.pt"
            torch.save(dict(state=model.state_dict(),mu=mu.tolist(),sd=sd.tolist()),path)
            out["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
            print("done",path.name,len(d),flush=True)
        pred[name] = np.mean(pp,0)
    pred["ensemble"] = (pred["TCN"]+pred["Mixer"])/2
    start = np.cumsum([0]+[len(a) for a in test.values()])
    counts = np.diff(start)
    ix = rng.integers(len(test),size=(2000,len(test)))
    for key in ("RMSE","MAE"):
        for name,y in pred.items():
            err = abs(y-v[:,-1])
            if key=="RMSE":
                sums = np.add.reduceat(err**2,start[:-1])
                reps = np.sqrt(sums[ix].sum(1)/counts[ix].sum(1))
                point = np.sqrt(sums.sum()/counts.sum())
            else:
                means = np.add.reduceat(err,start[:-1])/counts
                reps,point = means[ix].mean(1),means.mean()
            if name=="TCN":
                ref,base = point,reps
            for k,a,b in [(key,point,reps),(key+"_vs_TCN",point-ref,reps-base)]:
                lo,hi = np.quantile(b,[.025,.975])
                out["models"].setdefault(name,{})[k] = [a,lo,hi,bool(lo>0 or hi<0)]
    (OUT/(tag+".json")).write_text(json.dumps(out,allow_nan=False))
    return out


def main(root, output):
    meta = root/"meta/l1_shots.parquet"
    campaigns = pd.read_parquet(meta, columns=["shot_id","campaign"]).set_index("shot_id").campaign
    if not campaigns.index.is_unique:
        raise ValueError("duplicate shot")
    digest = sha256(meta.read_bytes())
    groups = {k:{} for k in ("M6","M7","M8","M9")}
    excluded = Counter()
    for p in sorted((root/"act").glob("*.npz"), key=lambda f:int(f.stem)):
        shot = int(p.stem)
        c = campaigns.get(shot)
        if c not in groups:
            excluded["other_campaign"] += 1
            continue
        other = root/"extra"/p.name
        if not other.exists():
            excluded[c+"/missing_extra"] += 1
            continue
        da = root/"dalpha"/p.name
        if not da.exists():
            excluded[c+"/missing_dalpha"] += 1
            continue
        for f in (p, other, da):
            digest.update(f.name.encode()+sha256(f.read_bytes()).digest())
        with np.load(p) as a, np.load(other) as b:
            try:
                with np.load(da) as signals:
                    data = rows(a,b,signals)
            except InvalidClock:
                data = "sensor_clock"
        if isinstance(data,str):
            excluded[c+"/"+data] += 1
        else:
            groups[c][shot] = data
    print({k:len(v) for k,v in groups.items()}, dict(excluded), flush=True)
    rng = np.random.default_rng(198)
    results = {}
    earlier = {}
    for c, test in groups.items():
        cut = int(.8*len(test))
        pairs = list(test.items())
        target, held = dict(pairs[:cut]),dict(pairs[cut:])
        others = {s:x for k,g in groups.items() if k!=c for s,x in g.items()}
        jobs = [("within_"+c,target,held,None),("held_"+c,others,test,None)]
        if earlier:
            if c!="M9":
                jobs.append(("forward_"+c,earlier,test,None))
        for tag, tr, te, extra in jobs:
            results[tag] = score(tag,tr,te,rng,extra)
        earlier.update(test)
    report = dict(inputs=digest.hexdigest(), excluded=excluded, results=results,
                  source=sha256(Path(__file__).read_text().encode()).hexdigest(),
                  numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__)
    with output.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(),flush=True)
    for attempt in range(8640):
        report = Path("gpu202/report.json")
        if report.exists() and report.stat().st_size:
            import time
            time.sleep(2)
            assert len(json.loads(report.read_bytes())["results"])==10
            break
        import time
        time.sleep(10)
    else:
        raise TimeoutError("B202 incomplete")
    OUT.mkdir()
    main(Path("mast"),OUT/"report.json")
