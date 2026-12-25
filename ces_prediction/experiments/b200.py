"""B200 Elice only. Run in mast198 after B199."""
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
    q = t[:, None] - [0, .020, .100]
    x = np.column_stack((sample(a["anb_time"], a["anb_ss_sum_power"], q),
                         sample(b["ane_time"], b["ane_density"], q),
                         sample(da['time'], da['dalpha'], q), y))
    x = x[np.isfinite(x).all(1)]
    return x if len(x) >= 5 else "few_complete"



class InvalidClock(Exception):
    pass

import torch
from torch import nn

OUT = Path("gpu200")
FULL = list(range(9))
MASKS = {name:[i for i in FULL if "PND"[i//3] in name]
         for name in ("P","N","D","PN","PD","ND","PND")}
MASKS.update(current=[0,3,6], short=[0,1,3,4,6,7], long=[0,2,3,5,6,8],
             huber=FULL, l1=FULL)


def fit(d, v, cols, name, tag, budget, pooled):
    mu, sd = d.mean(0), d.std(0)
    if np.any(sd == 0):
        raise ValueError("constant column")
    x, z = [torch.tensor((a-mu)/sd, device="cuda", dtype=torch.float32) for a in (d,v)]
    mask = x.new_zeros(9)
    mask[cols] = 1
    inputs = x[:,:9]*mask
    preds, hashes = [], {}
    criterion = {"huber":nn.SmoothL1Loss(), "l1":nn.L1Loss()}.get(name, nn.MSELoss())
    for seed in (199,200,201):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(9,64),nn.ReLU(),nn.Linear(64,64),
                              nn.ReLU(),nn.Linear(64,1)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
        for epoch in range(32):
            order = (torch.randint(len(x),(budget,),device="cuda") if pooled
                     else torch.randperm(len(x),device="cuda"))
            for j in order.split(1024):
                loss = criterion(model(inputs[j]).flatten(), x[j,9])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = model(z[:,:9]*mask).flatten().cpu().numpy().astype(float)*sd[9]+mu[9]
        if not np.isfinite(pred).all():
            raise ValueError(tag)
        preds.append(pred)
        path = OUT/f"{tag}_{name}_{seed}.pt"
        torch.save(dict(state=model.state_dict(),mu=mu.tolist(),sd=sd.tolist(),cols=cols),path)
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        print("done", path.name, budget, flush=True)
    return abs(np.mean(preds,0)-v[:,9]), hashes


def score(tag, train, test, rng, past=None):
    if not train or len(test)<2 or (set(train)|set(past or {})) & set(test):
        raise ValueError("split")
    d, v = (np.vstack(list(data.values())) for data in (train,test))
    start = np.cumsum([0]+[len(x) for x in test.values()])
    ix = rng.integers(len(test),size=(2000,len(test)))
    out = dict(train=len(train), extra=len(past or {}), test=len(test), rows=len(v),
               budget=len(d), models={}, weights={})
    errors = {}
    masks = MASKS if past is None else dict(target=FULL, pooled=FULL)
    for name, cols in masks.items():
        data = np.vstack([d,*past.values()]) if name=="pooled" else d
        err, h = fit(data,v,cols,name,tag,len(d),name=="pooled")
        out["weights"].update(h)
        errors[name] = np.add.reduceat(err,start[:-1])/np.diff(start)
    for name, err in errors.items():
        stats = {}
        contrasts = {"MAE":err}
        for ref in (["current","PND"] if past is None else ["target"]):
            contrasts["vs_"+ref] = err-errors[ref]
        for key, delta in contrasts.items():
            lo, hi = np.quantile(delta[ix].mean(1),[.025,.975])
            stats[key] = [delta.mean(),lo,hi,bool(lo>0 or hi<0)]
        out["models"][name] = stats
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
            if cut<=50:
                raise ValueError("target size")
            for size in (10,50,cut):
                jobs.append((f"pool_{c}_{size}",dict(pairs[:size]),held,earlier))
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
    OUT.mkdir()
    main(Path("mast"),OUT/"report.json")
