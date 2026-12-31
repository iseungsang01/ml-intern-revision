"""Elice B240-B255. Shared paired direct reference."""
from pathlib import Path
import sys
import json
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from b230_239 import Net, b, ef, old, digest, write, summarize, metrics

ROOT = Path("accuracy240")


def precision(group):
    out = []
    for s,(_,y,t) in group.items():
        path = Path(f"mast/act/{s}.npz")
        with np.load(path) as a:
            k = np.nanargmin(abs(a["act_majorradius"].astype(float)-1.30))
            i = np.flatnonzero(np.isin(a["act_time"].astype(float),t))
            assert np.array_equal(a["act_time"][i].astype(float),t)
            assert np.array_equal(a["act_ss_temperature"][i,k].astype(float),y)
            e = a["act_ss_temperature_error"][i,k].astype(float)
            assert ((e>0)&(e<=.5*y)).all()
            out.append(1/(1+(e/y/.2)**2))
    return np.concatenate(out)


class Model(Net):
    def __init__(self,k):
        super().__init__("direct",36 if k in (253,255) else 8)
        self.k = k
        if k in (248,249,255):
            self.out[-1] = nn.Linear(64,3 if k==249 else 4)
        if k==254:
            self.encoder[0] = nn.Conv1d(128,64,3,padding=1)
        if k in (253,255):
            self.register_buffer("pairs",torch.triu_indices(8,8,1))

    def forward(self,x,u):
        n = len(x)
        if self.k in (253,255):
            i,j = self.pairs
            u = torch.cat((u,u[:,i]*u[:,j]),1)
        if self.k==254:
            g = x.reshape(n,40,4,8,2)
            dx = F.pad(g.diff(dim=3),(0,0,1,0)).reshape_as(x)
            x = torch.cat((x,dx),2)
        if self.training:
            if self.k==250:
                mask = torch.rand(n,4,device=x.device)>.15
                u = u*mask[:,[0,1,2,0,1,2,3,3]]
            if self.k==251:
                x = x*(torch.rand(n,1,32,1,device=x.device)>.15)
            if self.k==252:
                dt = torch.arange(40,device=x.device)[None]-torch.randint(36,(n,1),device=x.device)
                x = x*((dt<0)|(dt>=5))[:,:,None,None]
        return super().forward(x,u)


def fit(k,seed,x,u,v,a,y,weights,check):
    torch.manual_seed(seed)
    model = Model(k).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=not check)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=1e-5)
    mu,sd = np.log(y).mean(),np.log(y).std()
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32,device=x.device)
    w = weights.get(k,np.ones_like(y))
    weight = tensor(w/w.mean())
    raw = tensor(y)
    tgt = tensor((np.log(y)-mu)/sd)
    levels = tensor([200,500,1000])
    tau = tensor([.1,.9])
    for _ in range(1 if check else 32):
        for j in torch.randperm(len(y),device=x.device).split(256):
            o = model(x[j],u[j])
            p = o[:,0]
            loss = F.smooth_l1_loss(p,tgt[j],reduction="none")
            if k in (242,243,247):
                e = (torch.exp(p*sd+mu)-raw[j]).abs()
                if k==247:
                    loss = loss+.25*F.softplus((e-200)/100)
                else:
                    loss = loss+.125*sum(torch.sigmoid((e/raw[j]-lim)/.02) for lim in (.1,.2))
            if k in (248,255):
                cls = (raw[j,None]>levels).float()
                loss = loss+.2*F.binary_cross_entropy_with_logits(o[:,1:],cls,reduction="none").mean(1)
            if k==249:
                diff = tgt[j,None]-o[:,1:]
                loss = loss+.2*torch.maximum(tau*diff,(tau-1)*diff).mean(1)
            if k==245:
                loss = .5*(loss.mean()+loss.topk((len(j)+3)//4).values.mean())
            else:
                loss = (weight[j]*loss).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if check:
                break
        sch.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(xx,uu)[:,0] for xx,uu in zip(v.split(512),a.split(512))])
    with np.errstate(over="raise",invalid="raise"):
        return model,np.exp(pred.double().cpu().numpy()*sd+mu)

def design(check,tag,tr,te,excluded,aux,source):
    folder = ROOT/tag
    if not check:
        folder.mkdir(parents=True)
    hashes = {p.name:digest(p) for p in [Path(__file__),Path("b230_239.py"),Path("b225_228.py"),Path("b218.py"),
              Path("b216.py"),Path("efm225.py"),*Path(".").glob("PREREGISTRATION_B2[45]?.md")]}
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
    ev = te
    assert not set(tr)&set(ev) and (check or len(te)>=10)
    _,z = old.select(tr,226,{})
    _,w = old.select(ev,226,{})
    z,w = z[:,4:],w[:,4:]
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
    ids = np.digitize(y,[200,500,1000])
    balance = np.sqrt(len(y)/(4*np.bincount(ids)[ids])).clip(.5,4.)
    prec = precision(tr)
    equal = np.concatenate([np.full(len(r[1]),1/len(r[1])) for r in tr.values()])
    weights = {240:balance,241:prec,243:balance*prec,244:equal,
               246:np.sqrt(y/np.median(y)).clip(.5,3.),255:balance}
    counts = [len(r[1]) for r in te.values()]
    report = dict(train=list(tr),test=list(te),counts=counts,excluded=excluded,
                  audit=audit_log,hashes=hashes,source=source,bes=stats,ctx=cfg,median=m.tolist(),
                  scale=sd.tolist(),target=[np.log(y).mean(),np.log(y).std()],arms={})
    bands = np.digitize(truth,[200,500,1000])
    def stats_by_band(values):
        return dict(overall=summarize(counts,values),
                    bands=[summarize(counts,values,bands==i) for i in range(4)])
    for k in [0,*range(240,256)]:
        pp = []
        name = "direct" if k==0 else f"B{k}"
        for seed in range(15501,15502 if check else 15506):
            model,p = fit(k,seed,x,u,v,a,y,weights,check)
            pp.append(p)
            if not check:
                f = folder/f"{name}_{seed}.pt"
                torch.save(model.state_dict(),f)
                hashes[f.name] = digest(f)
            print("done",tag,name,seed,flush=True)
        vals = metrics(truth,np.mean(pp,0))
        if k==0:
            baseline = vals
        delta = {key:value-baseline[key] for key,value in vals.items()}
        report["arms"][name] = dict(absolute=stats_by_band(vals),delta=stats_by_band(delta))
        if not check:
            f = folder/(name+".npz")
            np.savez_compressed(f,predictions=pp,t=np.concatenate([r[2] for r in te.values()]))
            hashes[f.name] = digest(f)
    json.dumps(report,allow_nan=False)
    if not check:
        write(folder/"report.json",report)


if __name__=="__main__":
    torch.set_num_threads(1)
    check = sys.argv[1]=="check"
    shots,cache,aux,reasons,source = b.load()
    for tag,tr,te,excluded in b.b216.designs(shots,cache):
        design(check,tag,tr,te,[excluded,reasons],aux,source)
        if check:
            break
    print("checks passed" if check else "all complete")
