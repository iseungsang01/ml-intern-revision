"""Joint diagnostic and resolution hypotheses. Elice only."""
from pathlib import Path
from hashlib import sha256
import time
import json
import sys
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import b218 as base

OUT = Path("gpu219")
EXPERTS = ("fine","coarse","fluct","radial","height")
ARMS = ("combined","bes","uniform","state","top2","top1","residual","both",
        "noP","noN","noD","shuffle")+tuple("drop_"+k for k in EXPERTS)


class Model(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        self.arm = arm
        self.register_buffer("order",torch.tensor(base.b216.grids()[seed-15500 if arm=="shuffle" else 0]))
        self.register_buffer("aux_mask",torch.tensor([arm!="no"+c for c in "PNDPND"]))
        self.register_buffer("keep",torch.tensor([arm!="drop_"+k for k in EXPERTS]))
        # Groups have no shared parameters or cross-branch paths before routing.
        layers = [nn.Conv1d(160,160,1,groups=5)]
        for d in (1,4,16):
            layers.extend([nn.ConstantPad1d((2*d,0),0),nn.Conv1d(160,160,3,dilation=d,groups=5),nn.GELU()])
        self.encoder = nn.Sequential(*layers)
        self.scalar = nn.Conv1d(160,5,1,groups=5)
        self.router = nn.Sequential(nn.Linear(166,32),nn.GELU(),nn.Linear(32,5))
        self.direct = nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,x,u):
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
        state = u*self.aux_mask
        if self.arm in ("bes","residual"):
            state = torch.zeros_like(u)
        features = torch.zeros_like(h) if self.arm=="state" else h
        scores = self.router(torch.cat([features,state],1)).masked_fill(~self.keep,-torch.inf)
        w = scores.softmax(1)
        if self.arm=="uniform":
            w = torch.full_like(w,.2)
        if self.arm=="top2":
            vals,idx = scores.topk(2,dim=1)
            w = torch.zeros_like(scores).scatter(1,idx,vals.softmax(1))
        if self.arm=="top1":
            hard = torch.zeros_like(w).scatter(1,w.argmax(1,keepdim=True),1.)
            w = hard+(w-w.detach())
        y = (values*w).sum(1)
        if self.arm in ("residual","both"):
            y = y+self.direct(u).flatten()
        return y,w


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
    if arm in ("top1","top2"):
        assert ((w>0).sum(1)<=int(arm[-1])).all()
    if arm.startswith("drop_"):
        assert (w[:,EXPERTS.index(arm[5:])]==0).all()
    return model,p,w


def score(te,high,bank):
    counts = np.array([len(r[1]) for r in te.values()])
    start = np.cumsum(np.r_[0,counts])[:-1]
    ix = np.random.default_rng(218).integers(len(te),size=(2000,len(te)))
    truth = np.concatenate([r[1] for r in te.values()])
    errors = {n:abs(p-truth) for n,p in bank.items()}
    curves = {}
    output = {}
    for n,e in errors.items():
        a = np.add.reduceat(e**2,start)
        curves[n] = np.sqrt(np.r_[a.sum()/len(e),a[ix].sum(1)/counts[ix].sum(1)])
        output[n] = dict(MAE=base.interval(np.add.reduceat(e,start)/counts),
                         RMSE=base.b216.interval(curves[n]))
    pairs = [(n,"combined") for n in bank if n!="combined"]
    pairs.extend([("combined","bes"),("residual","bes"),("top2","top1")])
    for i,j in pairs:
        output[i+"-"+j] = dict(RMSE=base.b216.interval(curves[i]-curves[j]),
                                MAE=base.by_state(errors[i]-errors[j],te,high))
    return output


def gate_stats(w,te,high):
    avg = w.mean(0)
    return dict(share=avg.mean(0).tolist(),
                entropy=float(-(w*np.log(np.maximum(w,1e-30))).sum(2).mean()),
                dominance=float((w.max(2)>.9).mean()),
                state={k:base.by_state(avg[:,i],te,high) for i,k in enumerate(EXPERTS)})


def main(check):
    torch.set_num_threads(1)
    if not check:
        assert Path("check219.log").read_text().strip().endswith("checks passed")
        print("waiting for B217",flush=True)
        while not Path("run217.log").read_text().strip().endswith("all complete"):
            if not Path("/proc/3733").exists():
                raise RuntimeError("B217 interrupted")
            time.sleep(30)
        assert len(list(Path("gpu217").glob("*.json")))==8
        OUT.mkdir()
        print(torch.cuda.get_device_name(),flush=True)
    shots,cache,aux,reasons,digest = base.load()
    def tensor(x):
        return torch.tensor(x,dtype=torch.float32,device="cpu" if check else "cuda")
    for tag,tr,te,excluded in base.b216.designs(shots,cache):
        if check:
            tr = dict(list(tr.items())[:12])
            te = tr
        else:
            ref = json.loads((base.ROOT/(tag+".json")).read_bytes())
            assert list(tr)==ref["train"] and list(te)==ref["test"] and digest==ref["digest"]
        x,v,stats = base.b216.scaled(tr,te)
        u,a,high,cfg = base.context(tr,te,aux)
        y = np.concatenate([r[1] for r in tr.values()])
        mu,sd = y.mean(),y.std()
        assert sd>0
        data = tuple(tensor(z) for z in (x,u,(y-mu)/sd,v,a))
        report = dict(train=list(tr),test=list(te),excluded=excluded,stats=stats,aux=cfg,
                      center=mu,scale=sd,weights={},gates={},code=sha256(Path(__file__).read_bytes()).hexdigest(),
                      digest=digest)
        bank = {}
        folder = OUT/tag
        if not check:
            folder.mkdir()
        for arm in ARMS:
            pp,ww = [],[]
            for seed in ([15501] if check else range(15501,15506)):
                start = time.monotonic()
                model,p,w = fit(arm,seed,data,check)
                pp.append(p*sd+mu)
                ww.append(w)
                if not check:
                    f = folder/f"{arm}_{seed}.pt"
                    torch.save(model.state_dict(),f)
                    report["weights"][f.name] = sha256(f.read_bytes()).hexdigest()
                    print("done",tag,f.name,round(time.monotonic()-start,2),flush=True)
            bank[arm] = np.mean(pp,0)
            report["gates"][arm] = gate_stats(np.asarray(ww),te,high)
            if not check:
                np.savez_compressed(folder/(arm+".npz"),predictions=pp,weights=ww)
        report["metrics"] = score(te,high,bank)
        text = json.dumps(report,allow_nan=False)
        if check:
            print("checks passed")
            return
        (folder/"report.json").write_text(text)
    print("all complete")


if __name__=="__main__":
    main(sys.argv[1:]==["--check"])
