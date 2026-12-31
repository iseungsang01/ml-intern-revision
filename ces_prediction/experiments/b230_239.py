from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import b225_228 as old
import b218 as b
import efm225 as ef

ROOT = Path("accuracy230")
FLUX = Path("flux235")
KEYS = ("time","rpsi90_out","rpsi95_out","rpsi100_out")


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def fetch():
    ids = set()
    for p in Path("gpu226").glob("*/report.json"):
        d = json.loads(p.read_bytes())
        ids.update(d["train"]+d["test"])
    assert ids
    ef.ROOT,ef.KEYS = FLUX,KEYS
    ef.acquire(sorted(ids),FLUX)
    print("flux complete",flush=True)


if __name__=="__main__" and sys.argv[1]=="fetch":
    fetch()
    sys.exit(0)

def write(path,obj):
    with path.open("x") as f:
        f.write(json.dumps(obj,allow_nan=False))


def summarize(counts,values,mask=None):
    start = np.cumsum(np.r_[0,counts])[:-1]
    if mask is None:
        mask = np.ones(sum(counts),bool)
    n = np.add.reduceat(mask.astype(int),start)
    return {k:b.interval(np.add.reduceat(v*mask,start)[n>0]/n[n>0]) for k,v in values.items()}


def metrics(y,p):
    assert np.isfinite(p).all() and (y>0).all()
    e = abs(y-p)
    return dict(mae=e,mape=100*e/y,within10=100*(e<=.1*y),within20=100*(e<=.2*y),
                within50=100*(e<=50),over200=100*(e>200))


def audit():
    cache = {}
    hashes = {int(l.split()[1]):l.split()[-1] for l in Path("run212.log").read_text().splitlines()
              if l.startswith("done ")}
    results = {}
    for f in sorted(Path("gpu226").glob("*/report.json")):
        tag = f.parent.name
        r = json.loads(f.read_bytes())
        p = f.parent/"electron.npz"
        assert digest(p)==r["hashes"][p.name]
        with np.load(p) as data:
            pred = data["predictions"].mean(0)
            t,counts = data["t"],data["counts"]
        assert sum(counts)==len(t) and len(counts)==len(r["test"])
        rows = []
        start = 0
        for s,n in zip(r["test"],counts):
            if s not in cache:
                src = Path(f"features212/{s}.npz")
                act = Path(f"mast/act/{s}.npz")
                assert digest(src)==hashes[s]
                with np.load(src) as d,np.load(act) as a:
                    assert str(d["act_hash"])==digest(act)
                    q = a["act_time"].astype(float)
                    k = np.nanargmin(abs(a["act_majorradius"].astype(float)-1.30))
                    y = a["act_ss_temperature"][:,k].astype(float)
                    e = a["act_ss_temperature_error"][:,k].astype(float)
                    cache[s] = q,y,e
            q,y,e = cache[s]
            u = t[start:start+n]
            j = np.flatnonzero(np.isin(q,u))
            assert np.array_equal(q[j],u)
            rows.append(np.column_stack([y[j],e[j]]))
            start += n
        y,e = np.concatenate(rows).T
        assert ((e>0)&(e<=.5*y)).all()
        vals = metrics(y,pred)
        vals.update(reported=e,inside=100*(vals["mae"]<=e))
        allrows = summarize(counts,vals)
        assert np.allclose(allrows["mae"]["value"],r["arms"]["electron"]["mae"]["overall"]["value"])
        bands = np.digitize(y,[200,500,1000])
        per = np.split(np.column_stack(list(vals.values())),np.cumsum(counts)[:-1])
        results[tag] = dict(source=digest(f),overall=allrows,fields=list(vals),
                            shots={s:v.mean(0).tolist() for s,v in zip(r["test"],per)},
                            bands=[summarize(counts,vals,bands==k) for k in range(4)])
        print("audit",tag,flush=True)
    assert len(results)==8
    write(ROOT/"audit.json",dict(source=digest(Path(__file__)),results=results))
    print("audit complete")


if __name__=="__main__" and sys.argv[1]=="audit":
    audit()
    sys.exit(0)

class Net(nn.Module):
    def __init__(self,arm,width):
        super().__init__()
        self.arm = arm
        def tower():
            return nn.Sequential(nn.Conv1d(64,64,3,padding=1),nn.GELU(),
                                 nn.Conv1d(64,64,3,padding=2,dilation=2),nn.GELU(),
                                 nn.Conv1d(64,48,3,padding=4,dilation=4),nn.GELU(),
                                 nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.encoder = tower()
        if arm=="dual":
            self.recent = tower()
        self.ctx = nn.Sequential(nn.Linear(width,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
        n = 144 if arm=="dual" else 96
        self.mix = arm in ("gate","uniform")
        if self.mix:
            self.heads = nn.ModuleList(nn.Sequential(nn.Linear(n,48),nn.GELU(),nn.Linear(48,1))
                                       for _ in range(4))
            self.router = nn.Linear(48,4)
        else:
            self.out = nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.Linear(64,7 if arm=="profile" else 1))

    def forward(self,x,u):
        x = x.flatten(2).transpose(1,2)
        c = self.ctx(u)
        z = [self.encoder(x[:,:,-5:] if self.arm=="short" else x),c]
        if self.arm=="dual":
            z.append(self.recent(x[:,:,-5:]))
        h = torch.cat(z,1)
        if self.mix:
            v = torch.cat([head(h) for head in self.heads],1)
            w = self.router(c).softmax(1) if self.arm=="gate" else torch.full_like(v,.25)
            return (w*v).sum(1,keepdim=True)
        return self.out(h)


def flux_select(group,hashes):
    out,features = {},[]
    for s,r in group.items():
        p = FLUX/f"{s}.npz"
        if not p.exists():
            hashes[str(p)] = "missing"
            continue
        hashes[str(p)] = digest(p)
        assert hashes[str(p)]==p.with_suffix(".sha").read_text()
        with np.load(p) as d:
            a = np.column_stack([d[k] for k in KEYS[1:]]).astype(float)
            a[~(np.diff(a,axis=1)>0).all(1)] = np.nan
            try:
                z,ok = old.past(d["time"].astype(float),a,r[2],.020)
            except ValueError:
                hashes[str(p)+":status"] = "invalid"
                continue
        if ok.any():
            out[s] = tuple(v[ok] for v in r)
            z = z[ok]
            features.append(np.column_stack([1.30-z,(1.30-z[:,1])/(z[:,2]-z[:,0])]))
    if not out:
        raise RuntimeError("no ordered flux surfaces")
    return out,np.concatenate(features)


def profiles(group,clean):
    labels = []
    for s,(_,y,t) in group.items():
        with np.load(f"features212/{s}.npz") as d:
            j = np.searchsorted(d["t"],t)
            assert np.array_equal(d["t"][j],t)
            a = d["profile"][j].copy()
            if clean:
                a[~d["clean"][j]] = np.nan
            assert np.array_equal(a[:,4],y)
            labels.append(a)
    return np.concatenate(labels)


def train(arm,x,u,y,v,a,labels,offset,seed,check):
    torch.manual_seed(seed)
    model = Net(arm,u.shape[1]).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=not check)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=1e-5)
    mu,sd = float(np.mean(np.log(y)-offset)),float(np.std(np.log(y)-offset))
    assert sd>0
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32,device=x.device)
    tgt = tensor((np.log(y)-offset-mu)/sd)
    raw = tensor(y)
    median = float(np.median(y))
    if arm=="profile":
        mask = np.isfinite(labels)
        mask[:,4] = False
        assert mask.any()
        target = tensor((np.log(np.where(mask,labels,1))-mu)/sd)
        valid = tensor(mask)
    for _ in range(1 if check else 32):
        for j in torch.randperm(len(y),device=x.device).split(256):
            o = model(x[j],u[j])
            p = o[:,4 if arm=="profile" else 0]
            loss = F.smooth_l1_loss(p,tgt[j])
            if arm=="mixed":
                e = (torch.exp(p*sd+mu)-raw[j]).abs()
                loss = .5*(e/median+e/raw[j].clamp_min(50)).mean()
            if arm=="profile":
                loss = loss+.5*(F.smooth_l1_loss(o,target[j],reduction="none")*valid[j]).sum()/valid[j].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if check:
                break
        sch.step()
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(xx,uu) for xx,uu in zip(v.split(512),a.split(512))])
    z = out[:,4 if arm=="profile" else 0].double().cpu().numpy()*sd+mu
    assert np.isfinite(z).all()
    return model,z,mu,sd


def design(mode,check,tag,tr,te,excluded,aux,source):
    folder = ROOT/mode/tag
    if not check:
        folder.mkdir(parents=True)
    hashes = {p.name:digest(p) for p in [Path(__file__),Path("b225_228.py"),Path("b218.py"),
              Path("b216.py"),Path("efm225.py"),*Path(".").glob("PREREGISTRATION_B23?.md")]}
    ref = json.loads((b.ROOT/(tag+".json")).read_bytes())
    assert source==ref["digest"] and list(tr)==ref["train"] and list(te)==ref["test"]
    audit_log = {}
    if check:
        sample = dict(list(tr.items())[:48])
        tr,te = dict(list(sample.items())[:32]),dict(list(sample.items())[32:])
    tr,_ = old.select(tr,226,audit_log)
    te,_ = old.select(te,226,audit_log)
    prior = json.loads((Path("gpu226")/tag/"report.json").read_bytes())
    if not check:
        assert list(tr)==prior["train"] and list(te)==prior["test"]
    for s in set(tr)|set(te):
        f = ef.AYC/f"{s}.npz"
        assert digest(f)==prior["hashes"][str(f)]
    cal = {}
    if mode=="flux":
        tr,h = flux_select(tr,hashes)
        te,j = flux_select(te,hashes)
    if mode=="cal":
        split = int(len(tr)*.8)
        seq = sorted(tr.items())
        tr,cal = dict(seq[:split]),dict(seq[split:])
    ev = {**cal,**te}
    assert not set(tr)&set(ev) and (check or len(te)>=10)
    _,z = old.select(tr,226,{})
    _,w = old.select(ev,226,{})
    z,w = z[:,4:],w[:,4:]
    if mode=="flux":
        z,w = np.column_stack([z,h]),np.column_stack([w,j])
    lo,m,hi = np.quantile(z,[.25,.5,.75],axis=0)
    sd = np.where(hi>lo,hi-lo,z.std(0))
    u,a,_,cfg = b.context(tr,ev,aux)
    def add(c,f):
        return np.column_stack([c,np.tanh((f-m)/(3*np.where(sd>0,sd,1)))])
    x,v,stats = b.b216.scaled(tr,ev)
    def tensor(t):
        return torch.as_tensor(t,dtype=torch.float32,device="cpu" if check else "cuda")
    x,u,v,a = map(tensor,(x,add(u,z),v,add(a,w)))
    y,truth = [np.concatenate([r[1] for r in g.values()]).astype(float) for g in (tr,ev)]
    labels = profiles(tr,tag.startswith("clean")) if mode=="main" else None
    counts = [len(r[1]) for r in te.values()]
    n = len(truth)-sum(counts)
    t = np.log(z[:,0])
    q = np.log(w[:,0])
    coef = np.polyfit(t,np.log(y),1)
    report = dict(train=list(tr),test=list(te),cal=list(cal),counts=counts,excluded=excluded,
                  audit=audit_log,hashes=hashes,source=source,bes=stats,ctx=cfg,median=m.tolist(),
                  scale=sd.tolist(),trend=coef.tolist(),arms={},transform={})
    arms = dict(main="direct trend residual ratio mixed profile gate uniform short dual",
                cal="direct residual",flux="direct surface")[mode].split()
    bank = {}
    def score(name,p):
        vals = metrics(truth[n:],p[n:])
        report["arms"][name] = dict(absolute=summarize(counts,vals),
            delta=summarize(counts,{k:v-baseline[k] for k,v in vals.items()}))
    for arm in arms:
        if arm=="trend":
            score(arm,np.exp(np.polyval(coef,q)))
            continue
        off,adj = (np.polyval(coef,t),np.polyval(coef,q)) if arm=="residual" else (
            (t,q) if arm=="ratio" else (0.,0.))
        width = 12 if arm=="surface" else 8
        assert u.shape[1]>=width
        pp = []
        for seed in range(15501,15502 if check else 15506):
            model,p,center,scale = train(arm,x,u[:,:width],y,v,a[:,:width],labels,off,seed,check)
            report["transform"][arm] = [center,scale]
            with np.errstate(over="raise",invalid="raise"):
                pp.append(np.exp(p+adj))
            if not check:
                f = folder/f"{arm}_{seed}.pt"
                torch.save(model.state_dict(),f)
                hashes[f.name] = digest(f)
            print("done",mode,tag,arm,seed,flush=True)
        bank[arm] = np.array(pp)
        point = bank[arm].mean(0)
        if arm=="direct":
            baseline = metrics(truth[n:],point[n:])
        score(arm,point)
    if mode=="cal":
        assert n>0
        d,r = bank["direct"],bank["residual"]
        pooled = np.vstack([d,r])
        score("pooled",pooled.mean(0))
        wd,wr = [1/(k.var(0)+2500) for k in (d,r)]
        blend = (wd*d.mean(0)+wr*r.mean(0))/(wd+wr)
        bias = np.median(truth[:n]-blend[:n])
        corrected = blend+bias
        spread = pooled.std(0)+50
        error = abs(truth-corrected)
        quantile = np.quantile(error[:n]/spread[:n],.9)
        half = spread[n:]*quantile
        score("corrected",corrected)
        report.update(bias=bias,quantile=quantile,interval=summarize(counts,
                      dict(coverage=100*(error[n:]<=half),width=2*half)))
        bank["corrected"] = corrected
    json.dumps(report,allow_nan=False)
    if not check:
        f = folder/"predictions.npz"
        np.savez_compressed(f,**bank,t=np.concatenate([r[2] for r in ev.values()]),cal_rows=n)
        hashes[f.name] = digest(f)
        write(folder/"report.json",report)


if __name__=="__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1]
    check = mode=="check"
    shots,cache,aux,reasons,source = b.load()
    for name in (["main","cal","flux"] if check else [mode]):
        for tag,tr,te,excluded in b.b216.designs(shots,cache):
            design(name,check,tag,tr,te,[excluded,reasons],aux,source)
            if check:
                break
    print("checks passed" if check else "all complete")
