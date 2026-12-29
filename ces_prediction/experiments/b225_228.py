"""B225-B228. Elice only."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import b219
import b218 as b
import efm225 as ef

ARMS = {225:["base","axis","shape","geom"],
        226:["base","Te","ne","electron"],
        227:["all","uniform","noG","noE","noPND","noSpatial","context"],
        228:["fine","coarse","beamFine","beam","change"]}


class Model(b219.Model):
    def __init__(self,arm,seed):
        super().__init__("combined",seed)
        self.arm = arm
        self.direct = nn.ModuleList([nn.Sequential(nn.Linear(k,32),nn.GELU(),nn.Linear(32,1))
                                     for k in (6,4,2)])
        self.router = nn.Sequential(nn.Linear(20,32),nn.GELU(),nn.Linear(32,8))
        joint = arm in ARMS[227]
        power = arm in ("beam","beamFine")
        pnd = arm!="noPND" and (arm not in ARMS[228] or power)
        geo = (joint and arm!="noG") or arm in ("axis","shape","geom")
        ele = (joint and arm!="noE") or arm in ("Te","ne","electron")
        active = [arm!="beam"]*3+[arm not in ("noSpatial","beam")]*2+[pnd,geo,ele]
        cols = [pnd and (not power or i%3==0) for i in range(6)]
        cols += [geo and arm!="shape"]*2+[geo and arm!="axis"]*2
        cols += [ele and arm!="ne",ele and arm!="Te"]
        self.register_buffer("active",torch.tensor(active))
        self.register_buffer("cols",torch.tensor(cols))

    def forward(self,x,u):
        if self.arm=="coarse":
            x = x.reshape(len(x),4,10,32,2).mean(2).repeat_interleave(10,1)
        if self.arm=="change":
            x = x.clone()
            x[:,1:,:,0] += x[:,:,:,0].diff(dim=1)
        b = len(x)
        m = x[:,:,:,0]
        slow = m.reshape(b,8,5,32).mean(2).repeat_interleave(5,1)
        g = m.index_select(2,self.order).reshape(b,40,4,8)
        r = F.pad(g[:,:,:,1:]-g[:,:,:,:-1],(1,0))
        z = F.pad(g[:,:,1:]-g[:,:,:-1],(0,0,1,0))
        inp = torch.cat([m,slow,x[:,:,:,1],r.flatten(2),z.flatten(2)],2)
        h = self.encoder(inp.transpose(1,2).contiguous())
        h = (.5*(h[:,:,-1]+h.mean(2))).view(b,5,32)
        h = (h*self.keep[None,:,None]).flatten(1)
        values = self.scalar(h.unsqueeze(-1)).squeeze(-1)
        u = u*self.cols
        extra = [layer(z) for layer,z in zip(self.direct,u.split([6,4,2],1))]
        values = torch.cat([values]+extra,1)*self.active
        gate = torch.zeros_like(values) if self.arm=="context" else values
        logits = self.router(torch.cat([gate,u],1))
        if self.arm=="uniform":
            logits = torch.zeros_like(logits)
        w = logits.masked_fill(~self.active,-torch.inf).softmax(1)
        return (values*w).sum(1),w


def fit(arm,seed,data,check):
    x,u,y,v,a = data
    torch.manual_seed(seed)
    model = Model(arm,seed).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=not check)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
    for epoch in range(1 if check else 32):
        for j in torch.randperm(len(y),device=x.device).split(256):
            pred,w = model(x[j],u[j])
            loss = F.smooth_l1_loss(pred,y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if check:
                break
        sch.step()
    model.eval()
    with torch.no_grad():
        out = [model(xx,uu) for xx,uu in zip(v.split(512),a.split(512))]
        p,w = [torch.cat(t).cpu().numpy().astype(float) for t in zip(*out)]
    assert np.isfinite(p).all() and np.allclose(w.sum(1),1) and (w>=0).all()
    return model,p,w


def past(t,z,q,age):
    valid = np.isfinite(t)&np.isfinite(z).all(1)
    t,z = t[valid],z[valid]
    if not len(t) or not (np.diff(t)>0).all():
        raise ValueError("invalid clock or no valid values")
    j = np.searchsorted(t,q,side="right")-1
    return z[j],(j>=0)&(q-t[j]<=age)


def select(group,batch,audit):
    out,features = {},[]
    for s,r in group.items():
        t = r[2]
        z = np.zeros((len(t),6))
        ok = np.ones(len(t),bool)
        try:
            if batch in (225,227):
                path = ef.ROOT/f"{s}.npz"
                with np.load(path) as d:
                    a = np.column_stack([d[k] for k in ef.KEYS[1:]]).astype(float)
                    a[(a[:,2:]<=0).any(1)] = np.nan
                    z[:,:4],valid = past(d["time"].astype(float),a,t,.020)
                    ok &= valid
            if batch in (226,227):
                with np.load(ef.AYC/f"{s}.npz") as d:
                    dist = abs(d["radius"].astype(float)-1.30)
                    dist[~np.isfinite(dist)] = np.inf
                    idx = np.arange(len(dist)),dist.argmin(1)
                    a = np.column_stack([d[key][idx] for key in ("te","ne")]).astype(float)
                    a[(dist[idx]>.05)|(a<=0).any(1)] = np.nan
                    z[:,4:],valid = past(d["time"].astype(float),a,t,.030)
                    ok &= valid
        except (FileNotFoundError,KeyError,ValueError,IndexError) as e:
            audit[str(s)] = repr(e)
            continue
        audit[str(s)] = int((~ok).sum())
        if ok.any():
            out[s] = tuple(item[ok] for item in r)
            features.append(z[ok])
    if not out:
        raise RuntimeError("no eligible shots")
    return out,np.concatenate(features)


def run(batch,check,tag,tr,te,excluded,digest):
    ref = json.loads((b.ROOT/(tag+".json")).read_bytes())
    assert list(tr)==ref["train"] and list(te)==ref["test"] and digest==ref["digest"]
    folder = Path(f"gpu{batch}")/tag
    if check:
        tr = dict(list(tr.items())[:32])
        te = tr
    else:
        folder.mkdir(parents=True)
    audit = {}
    tr,h = select(tr,batch,audit)
    te,j = select(te,batch,audit)
    if not check:
        (folder/"audit.json").write_text(json.dumps(audit))
        assert len(te)>=10 and not set(tr)&set(te)
    print("support",batch,tag,len(tr),len(te),len(h),len(j),flush=True)
    x,v,stats = b.b216.scaled(tr,te)
    u,a,high,cfg = b.context(tr,te,aux)
    lo,m,hi = np.quantile(h,[.25,.5,.75],axis=0)
    scale = np.where(hi>lo,hi-lo,h.std(0))
    def add(w,z):
        return np.column_stack([w,np.tanh((z-m)/(3*np.where(scale>0,scale,1)))])
    y,truth = [np.concatenate([r[1] for r in g.values()]).astype(float) for g in (tr,te)]
    mu,sd = y.mean(),y.std()
    assert sd>0
    data = tuple(torch.as_tensor(z,dtype=torch.float32,device="cpu" if check else "cuda")
                 for z in (x,add(u,h),(y-mu)/sd,v,add(a,j)))
    files = ["b225_228.py","efm225.py","b219.py","b218.py","b216.py","b208.py","b207.py","b200.py",
             f"PREREGISTRATION_B{batch}.md"]
    if batch in (226,227):
        files.append(f"PREREGISTRATION_B{batch}_A1.md")
    hashes = {f:sha256(Path(f).read_bytes()).hexdigest() for f in files}
    for root in {225:[ef.ROOT],226:[ef.AYC],227:[ef.ROOT,ef.AYC],228:[]}[batch]:
        for s in set(tr)|set(te):
            path = root/f"{s}.npz"
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
            assert hashes[str(path)]==path.with_suffix(".sha").read_text()
    report = dict(hashes=hashes,train=list(tr),test=list(te),excluded=excluded,digest=digest,
                  center=mu,sd=sd,stats=stats,aux=cfg,median=m.tolist(),scale=scale.tolist(),arms={})
    for arm in ARMS[batch]:
        pp,ww = [],[]
        for seed in range(15501,15502 if check else 15506):
            model,p,w = fit(arm,seed,data,check)
            pp.append(p*sd+mu)
            ww.append(w)
            if not check:
                f = folder/f"{arm}_{seed}.pt"
                torch.save(model.state_dict(),f)
                hashes[f.name] = sha256(f.read_bytes()).hexdigest()
            print("done",batch,tag,arm,seed,flush=True)
        err = abs(np.mean(pp,0)-truth)
        if arm==ARMS[batch][0]:
            baseline = err
        report["arms"][arm] = dict(mae=b.by_state(err,te,high),delta=b.by_state(err-baseline,te,high),
                                   gate=np.mean(ww,axis=(0,1)).tolist())
        if not check:
            f = folder/(arm+".npz")
            np.savez_compressed(f,predictions=pp,gates=ww,t=np.concatenate([r[2] for r in te.values()]),
                                counts=[len(r[1]) for r in te.values()])
            hashes[f.name] = sha256(f.read_bytes()).hexdigest()
        text = json.dumps(report,allow_nan=False)
        if not check:
            (folder/"report.json").write_text(text)


if __name__=="__main__":
    torch.set_num_threads(1)
    check = sys.argv[1]=="check"
    shots,cache,aux,reasons,digest = b.load()
    if not check and int(sys.argv[1]) in (225,227):
        ef.acquire(sorted(shots))
    if not check and int(sys.argv[1]) in (226,227):
        ef.acquire(sorted(shots),ef.AYC)
    for batch in (ARMS if check else [int(sys.argv[1])]):
        for tag,tr,te,excluded in b.b216.designs(shots,cache):
            run(batch,check,tag,tr,te,[excluded,reasons],digest)
            if check:
                break
    print("checks passed" if check else "all complete")
