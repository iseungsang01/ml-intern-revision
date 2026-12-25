"""Elice B199. Inherit B198 real-data reader and campaign splits."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from torch import nn
import b198

OUT = Path("gpu199")
FOLDS = ["within_M6","held_M6"] + [
    mode+"_"+c for c in ("M7","M8","M9") for mode in ("within","held","forward")]
folds = iter(FOLDS)


def score(train, test, rng):
    fold = next(folds)
    if not train or len(test)<2 or set(train)&set(test):
        raise ValueError("invalid split")
    d, v = (np.vstack(list(data.values())) for data in (train,test))
    mu, sd = d.mean(0), d.std(0)
    if np.any(sd == 0):
        raise ValueError("constant column")
    x, z = [torch.tensor((a-mu)/sd, device="cuda", dtype=torch.float32) for a in (d,v)]
    start = np.cumsum([0]+[len(xi) for xi in test.values()])
    ix = rng.integers(len(test),size=(2000,len(test)))
    out = dict(train=len(train), test=len(test), rows=len(v), models={}, weights={},
               source=sha256(Path(__file__).read_bytes()).hexdigest(), torch=torch.__version__)
    errors = {}
    for name, cols in zip(["power","power_history","both","both_history"],
                          [[0],[0,1,2],[0,3],list(range(6))]):
        mask = x.new_zeros(6)
        mask[cols] = 1
        inputs = x[:,:6]*mask
        preds = []
        for seed in (199,200,201):
            tag = f"{fold}_{name}_{seed}"
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(6,64),nn.ReLU(),nn.Linear(64,64),
                                  nn.ReLU(),nn.Linear(64,1)).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
            for epoch in range(32):
                for j in torch.randperm(len(x),device="cuda").split(1024):
                    loss = (model(inputs[j]).flatten()-x[j,6]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                pred = model(z[:,:6]*mask).flatten().cpu().numpy().astype(float)*sd[6]+mu[6]
            if not np.isfinite(pred).all():
                raise ValueError(tag)
            preds.append(pred)
            path = OUT/(tag+".pt")
            torch.save(dict(state=model.state_dict(), mu=mu.tolist(), sd=sd.tolist(), cols=cols),path)
            out["weights"][tag] = sha256(path.read_bytes()).hexdigest()
            print("done",tag,flush=True)
        err = abs(np.mean(preds,0)-v[:,6])
        errors[name] = np.add.reduceat(err,start[:-1])/np.diff(start)
    for name, err in errors.items():
        stats = {}
        for key, delta in zip(["MAE","vs_power","vs_both"],
                              [err,err-errors["power"],err-errors["both"]]):
            lo, hi = np.quantile(delta[ix].mean(1),[.025,.975])
            stats[key] = [delta.mean(),lo,hi,bool(lo>0 or hi<0)]
        out["models"][name] = stats
    (OUT/(fold+".json")).write_text(json.dumps(out,allow_nan=False))
    return out


if __name__ == "__main__":
    print(torch.cuda.get_device_name(),flush=True)
    OUT.mkdir()
    b198.score = score
    b198.main(Path("mast"),OUT/"b199.json")
