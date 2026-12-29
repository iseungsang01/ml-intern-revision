"""Prospective B222-B224. Run from Elice mast198."""
import sys
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import b219 as net
from b219 import base as b

LAGS = [0,1,2,3,4,5,10,20,21,22,23,24,25,30,40,50,70,100,120]
ARMS = {222: ["combined","noD","Dgate","Dalone","donor"],
        223: ["combined","noD","avg"]+[str(d) for d in (1,5,10,20,50,100)],
        224: ["combined","log","asinh"]}


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()


def restrict(group, lag):
    result, removed = {}, {}
    for s,(_,_,t) in group.items():
        with np.load(f"mast/dalpha/{s}.npz") as f:
            z = b.sample(f["time"], f["dalpha"], t[:,None]-np.array(LAGS)/1000.)
        ok = np.isfinite(z).all(1)
        removed[str(s)] = int((~ok).sum())
        if ok.any():
            result[s] = tuple(a[ok] for a in group[s])
            lag[s] = t[ok],z[ok]
    return result, removed


def inputs(arm,tr,te,aux,lag):
    if arm.isdigit() or arm=="avg":
        changed = {}
        for g in (tr,te):
            for s in g:
                t,z = lag[s]
                a = b.join({s:g[s]},aux).copy()
                for i,start in enumerate((0,20)):
                    offsets = range(5) if arm=="avg" else [int(arm)]
                    a[:,2+3*i] = z[:,[LAGS.index(start+d) for d in offsets]].mean(1)
                changed[s] = t,a
        aux = changed
    u,a,_,cfg = b.context(tr,te,aux)
    rng = np.random.default_rng(222)
    donors = u[:,2::3].copy()
    for w in (u,a):
        if arm in ("Dgate","Dalone"):
            w[:,[0,1,3,4]] = 0
        if arm=="donor":
            w[:,2::3] = donors[rng.integers(len(u),size=len(w))]
    return u,a,cfg


def run(batch,check,tag,tr,te,aux,digest,excluded):
    ref = json.loads((b.ROOT/(tag+".json")).read_bytes())
    assert digest==ref["digest"] and list(tr)==ref["train"] and list(te)==ref["test"]
    if check:
        tr = dict(list(tr.items())[:24])
        te = tr
    folder = Path(f"gpu{batch}")/tag
    if not check:
        folder.mkdir(parents=True)
    lag,removed = {},[]
    if batch==223:
        tr,r = restrict(tr,lag)
        te,q = restrict(te,lag)
        removed = [r,q]
    assert tr and (check or len(te)>=10)
    x,v,stats = b.b216.scaled(tr,te)
    high = b.context(tr,te,aux)[2]
    train,test = b.join(tr,aux),b.join(te,aux)
    outside = ((test<train.min(0))|(test>train.max(0))).any(1)
    y,truth = [np.concatenate([r[1] for r in g.values()]).astype(float) for g in (tr,te)]
    sources = [Path(p) for p in ("b222_224.py","b219.py","b218.py","b216.py","b208.py","b200.py",
                                 f"PREREGISTRATION_B{batch}.md")]
    report = dict(train=list(tr),test=list(te),digest=digest,excluded=excluded,removed=removed,
                  stats=stats,hashes={p.name:hashed(p) for p in sources},arms={})
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32,device="cpu" if check else "cuda")
    x,v = tensor(x),tensor(v)
    for arm in ARMS[batch]:
        u,a,cfg = inputs(arm,tr,te,aux,lag)
        target = np.log(y) if arm=="log" else np.arcsinh(y/100) if arm=="asinh" else y
        mu,sd = target.mean(),target.std()
        assert sd>0
        blank = arm=="Dalone"
        mode = "both" if blank else "noD" if arm=="noD" else "combined"
        data = (torch.zeros_like(x) if blank else x,tensor(u),tensor((target-mu)/sd),
                torch.zeros_like(v) if blank else v,tensor(a))
        pp = []
        for seed in range(15501,15502 if check else 15506):
            model,p,_ = net.fit(mode,seed,data,check)
            if not check:
                f = folder/f"{arm}_{seed}.pt"
                torch.save(model.state_dict(),f)
                report["hashes"][f.name] = hashed(f)
            with np.errstate(over="raise",invalid="raise"):
                z = p*sd+mu
                pred = np.exp(z) if arm=="log" else 100*np.sinh(z) if arm=="asinh" else z
            assert np.isfinite(pred).all()
            pp.append(pred)
            print("done",batch,tag,arm,seed,flush=True)
        if not check:
            f = folder/(arm+".npz")
            np.savez_compressed(f,predictions=pp,t=np.concatenate([r[2] for r in te.values()]),
                                counts=[len(r[1]) for r in te.values()],outside=outside)
            report["hashes"][f.name] = hashed(f)
        avg = np.mean(pp,0)
        err = abs(avg-truth)
        if arm=="combined":
            baseline = err
        row = dict(center=mu,sd=sd,aux=cfg,negative=int((avg<0).sum()),
                   mae=b.by_state(err,te,high),delta=b.by_state(err-baseline,te,high))
        if batch==224:
            masks = np.repeat(outside[:,None],6,axis=1)
            for name,val in (("ood_mae",err),("ood_delta",err-baseline)):
                row[name] = b.by_state(val,te,masks)["P"]  # high = outside
        report["arms"][arm] = row
        text = json.dumps(report,allow_nan=False)
        if not check:
            (folder/"report.json").write_text(text)


if __name__=="__main__":
    torch.set_num_threads(1)
    check = sys.argv[1]=="check"
    shots,cache,aux,reasons,digest = b.load()
    for batch in (ARMS if check else [int(sys.argv[1])]):
        for tag,tr,te,excluded in b.b216.designs(shots,cache):
            run(batch,check,tag,tr,te,aux,digest,[excluded,reasons])
            if check:
                break
    print("checks passed" if check else "all complete")
