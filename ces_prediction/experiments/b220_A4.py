"""Elice GPU replay on the exact B218 held-out rows."""
from pathlib import Path
from hashlib import sha256
import json
import time
import numpy as np
import torch
import b217
@torch.no_grad()
def verify(path,arm,seed,x,ref,p):
    net = b217.Experts(arm,seed)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.eval().cuda()
    z = torch.cat([net(batch)[0] for batch in x.split(512)]).cpu().numpy().astype(float)
    np.testing.assert_allclose(z*ref["sd"]+ref["mean"],p,rtol=1e-4,atol=.05)
    return net

import b218 as base

ROOT = Path("replay220_A4")
EXPERTS = ("temporal","radial","vertical")


def wait_for(p,log,pid):
    while not p.exists():
        if not Path(f"/proc/{pid}").exists() and not p.exists():
            raise RuntimeError(f"missing {p}, inspect {log}")
        time.sleep(20)
    time.sleep(1)
    return json.loads(p.read_bytes())


@torch.no_grad()
def replay(model,x):
    result = []
    for batch in x.split(512):
        parts = [batch.flatten(2)]
        for indices in (model.r,model.z):
            a,b = indices.unbind(0)
            parts.append((batch.index_select(2,a)-batch.index_select(2,b)).flatten(2))
        h,p = zip(*[net(a) for net,a in zip(model.blocks,parts)])
        logits = model.gate(torch.cat(h,1))
        v = torch.cat(p,1)
        w = logits.softmax(1)
        result.append(torch.cat([w,v,logits],1))
    a = torch.cat(result).cpu()
    weights,values,logits = a.split(3,1)
    pred = dict(grid=(weights*values).sum(1).numpy(),equal=values.mean(1).numpy())
    for i,name in enumerate(EXPERTS):
        keep = [k for k in range(3) if k!=i]
        pred["only_"+name] = values[:,i].numpy()
        pred["without_"+name] = (logits[:,keep].softmax(1)*values[:,keep]).sum(1).numpy()
    return weights.double().numpy(),{k:v.astype(float) for k,v in pred.items()}


def analyze(tag,tr,te,aux,digest):
    ref = wait_for(b217.OUT/(tag+".json"),"run217.log",3733)
    report = wait_for(base.ROOT/(tag+".json"),"run218.log",3974)
    assert list(te)==report["test"] and list(tr)==report["train"] and report["digest"]==digest
    _,_,high,config = base.context(tr,te,aux)
    assert np.array_equal(config["threshold"],report["aux"]["threshold"])
    truth = np.concatenate([r[1] for r in te.values()])
    samples,gate = {},[]
    original = np.load(b217.OUT/f"{tag}_grid_15501.npy")
    # Rebuild the full B217 shot positions from its verified split membership.
    shots,cache = FULL
    for key,train,test,_ in base.b216.designs(shots,cache):
        if key==tag:
            break
    assert list(test)==ref["test"] and len(original)==sum(len(r[1]) for r in test.values())
    assert list(train)==ref["train"]
    _,v,params = base.b216.scaled(train,test)
    assert params==ref["normalization"]
    x = torch.tensor(v,dtype=torch.float32,device="cuda")
    indices = []
    start = 0
    for s,(_,_,t) in test.items():
        if s in te:
            j = np.searchsorted(t,te[s][2])
            assert np.array_equal(t[j],te[s][2])
            indices.extend(start+j)
        start += len(t)
    assert len(indices)==len(truth)
    for seed in range(15501,15506):
        path = b217.OUT/f"{tag}_grid_{seed}.pt"
        assert sha256(path.read_bytes()).hexdigest()==ref["hashes"][path.name]
        model = b217.Experts("grid",seed)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        w,preds = replay(model.eval().cuda(),x)
        gate.append(w[indices])
        for name,p in preds.items():
            samples.setdefault(name,[]).append(p[indices]*ref["sd"]+ref["mean"])
        for arm in b217.ARMS:
            f = b217.OUT/f"{tag}_{arm}_{seed}.pt"
            assert sha256(f.read_bytes()).hexdigest()==ref["hashes"][f.name]
            full = np.load(f.with_suffix(".npy"))
            verify(f,arm,seed,x,ref,full)
            p = full[indices]
            if arm=="grid":
                np.testing.assert_allclose(samples["grid"][-1],p,rtol=1e-4,atol=.05)
                samples["grid"][-1] = p
            else:
                samples.setdefault(arm,[]).append(p)
    avg = np.mean(gate,0)
    err = {n:abs(np.mean(v,0)-truth) for n,v in samples.items()}
    out = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),shots=len(te),rows=len(truth),
               state=config,share={n:base.by_state(avg[:,i],te,high) for i,n in enumerate(EXPERTS)},
               delta_vs_grid={n:base.by_state(e-err["grid"],te,high) for n,e in err.items() if n!="grid"})
    np.savez_compressed(ROOT/(tag+".npz"),gate=gate,**samples)
    (ROOT/(tag+".json")).write_text(json.dumps(out,allow_nan=False))
    print(tag,"verified",len(truth),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    ROOT.mkdir()
    shots,cache,aux,_,digest = base.load()
    FULL = base.b216.read()
    for tag,tr,te,_ in base.b216.designs(shots,cache):
        analyze(tag,tr,te,aux,digest)
    print("complete")
