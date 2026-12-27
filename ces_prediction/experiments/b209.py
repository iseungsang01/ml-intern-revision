"""Matched-update campaign study. Execute in Elice mast198."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import time
import numpy as np
import torch
from torch import nn
import b208 as base

OUT = Path("gpu209")
STRATEGIES = ("target","mix25","mix50","pretrain")
MODELS = ("TCN","current","LSTM")


def load():
    assert sha256(Path(base.__file__).read_bytes()).hexdigest()=="92163a43475da0b49ce8444c10bf9905a1d2a15b223aeade9af8b075c3f8cada"
    shots,h = base.b207.cohort()
    assert h==base.DIGEST
    return shots


def arrays(source,target,test,device):
    def join(g):
        return [np.concatenate([r[i] for r in g.values()]) for i in (0,1)]
    x,y = join(target)
    mu,sd = x.mean((0,1)),x.std((0,1))
    assert (sd>0).all() and y.std()>0
    center,scale = y.mean(),y.std()
    def tensor(a):
        return torch.tensor(a,dtype=torch.float32,device=device)
    def convert(a,b):
        return tensor((a-mu)/sd),tensor((b-center)/scale)
    stats = dict(mu=mu.tolist(),sd=sd.tolist(),center=center,scale=scale)
    return convert(*join(source)),convert(x,y),tensor((join(test)[0]-mu)/sd),stats


def run(name,policy,seed,inputs,check):
    (a,b),(x,y),v,stats = inputs
    torch.manual_seed(seed)
    model = base.Model(name).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001,fused=not check)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,31,eta_min=.00001)
    gen = torch.Generator(device=x.device).manual_seed(seed+209)
    for epoch in ([0,16] if check else range(32)):
        n = dict(target=0,mix25=32,mix50=64,pretrain=128 if epoch<16 else 0)[policy]
        shape = (1 if check else 128,128)
        src = torch.randint(len(a),shape,device=x.device,generator=gen)
        tgt = torch.randint(len(x),shape,device=x.device,generator=gen)
        for i,j in zip(src,tgt):
            features = torch.cat([a[i[:n]],x[j[n:]]])
            labels = torch.cat([b[i[:n]],y[j[n:]]])
            loss = (model(features)-labels).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(z) for z in v.split(1024)]).cpu().numpy().astype(float)
    p = p*stats["scale"]+stats["center"]
    assert np.isfinite(p).all()
    return model,p


def main(check):
    torch.set_num_threads(1)
    shots = load()
    if not check:
        OUT.mkdir()
    for clean in (True,False):
        folds = {tag:(tr,te) for tag,tr,te in base.splits(shots,clean)}
        source = folds["forward"][0]
        target,test = folds["M9"]
        assert len(target)==364 and len(test)==91
        assert not set(source)&(set(target)|set(test))
        for n in (364,150,50,10):
            tr = dict(list(target.items())[:n])
            tag = ("clean" if clean else "native")+str(n)
            data = arrays(source,tr,tr if check else test,"cpu" if check else "cuda")
            if check:
                for name in MODELS:
                    for policy in STRATEGIES:
                        run(name,policy,15501,data,True)
                print("checked",tag)
                continue
            folder = OUT/tag
            folder.mkdir()
            report = dict(source=list(source),target=list(tr),test=list(test),stats=data[-1],
                          code=sha256(Path(__file__).read_bytes()).hexdigest(),weights={},metrics={})
            baseline = None
            for policy in STRATEGIES:
                preds = {}
                for name in MODELS:
                    pp = []
                    for seed in base.SEEDS:
                        start = time.monotonic()
                        model,p = run(name,policy,seed,data,False)
                        path = folder/f"{policy}_{name}_{seed}.pt"
                        torch.save(dict(state=model.state_dict(),stats=data[-1]),path)
                        report["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
                        np.save(path.with_suffix(".npy"),p)
                        pp.append(p)
                        print("done",tag,path.name,round(time.monotonic()-start,2))
                    preds[name] = np.mean(pp,axis=0)
                report["metrics"][policy] = base.summary(test,preds,baseline)
                if policy=="target":
                    baseline = preds
            (folder/"report.json").write_text(json.dumps(report,allow_nan=False))
    print("checks passed" if check else "all complete")


if __name__=="__main__":
    main(sys.argv[1:]==["--check"])
