"""Elice B210, post-training channel loss replay."""
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
import torch
import b209
import b208 as base

OUT = Path("gpu210")
MASKS = [()] + [tuple(range(i,i+n)) for n in (1,4,8) for i in range(0,32,n)]


def evaluate(folder,report,name,x,check):
    estimates = np.zeros((len(MASKS),len(x)),dtype=float)
    for seed in ([15501] if check else base.SEEDS):
        path = folder/f"{name}_{seed}.pt"
        if not check:
            assert sha256(path.read_bytes()).hexdigest()==report["weights"][path.name]
        model = base.Model(name).to(x.device)
        ck = torch.load(path,map_location=x.device,weights_only=True)
        model.load_state_dict(ck["state"])
        model.eval()
        stats = ck["stats"]
        with torch.no_grad():
            for i,cols in enumerate(MASKS):
                masked = x.clone()
                if cols:
                    masked[:,:,list(cols)] = 0
                pred = torch.cat([model(a) for a in masked.split(1024)]).cpu().numpy().astype(float)
                pred = pred*stats["scale"]+stats["center"]
                assert np.isfinite(pred).all()
                if not i and not check:
                    np.testing.assert_allclose(pred,np.load(path.with_suffix(".npy")),rtol=1e-5,atol=.001)
                estimates[i] += pred
        print("replayed",path)
    return estimates/(1 if check else len(base.SEEDS))


def scores(test,pred):
    y = np.concatenate([r[1] for r in test.values()])
    start = np.cumsum([0]+[len(r[1]) for r in test.values()])
    counts = np.diff(start)
    ix = np.random.default_rng(210).integers(len(test),size=(2000,len(test)))
    curves = []
    for p in pred:
        err = abs(p-y)
        mse = np.add.reduceat(err**2,start[:-1])
        mae = np.add.reduceat(err,start[:-1])/counts
        curves.append([np.sqrt(np.r_[mse.sum()/len(y),mse[ix].sum(1)/counts[ix].sum(1)]),
                       np.r_[mae.mean(),mae[ix].mean(1)]])
    curves = np.array(curves)
    def interval(v):
        l,h = np.quantile(v[1:],[.025,.975])
        return [v[0],l,h,bool(l>0 or h<0)]
    def entry(curve):
        return {key:dict(value=interval(curve[i]),delta=interval(curve[i]-curves[0,i]))
                for i,key in enumerate(("RMSE","MAE"))}
    output = {"masks":[dict(channels=[j+1 for j in cols],metrics=entry(row))
                       for cols,row in zip(MASKS,curves)]}
    for size in (1,4,8):
        output[str(size)] = entry(curves[[len(m)==size for m in MASKS]].mean(0))
    return output


def main(check):
    torch.set_num_threads(1)
    shots = b209.load()
    if not check:
        OUT.mkdir()
    for clean in (True,False):
        for tag,tr,te in base.splits(shots,clean):
            run = ("clean_" if clean else "native_")+tag
            folder = base.OUT/run
            if check:
                te = dict(list(tr.items())[:4])
                ref = None
            else:
                ref = json.loads((folder/"report.json").read_bytes())
                assert list(te)==ref["test"] and list(tr)==ref["train"]
            stats = torch.load(folder/"TCN_15501.pt",map_location="cpu",weights_only=True)["stats"]
            v = np.concatenate([r[0] for r in te.values()])
            x = torch.tensor((v-stats["mu"])/stats["sd"],device="cpu" if check else "cuda",
                             dtype=torch.float32)
            result = dict(code=sha256(Path(__file__).read_bytes()).hexdigest(),shots=len(te))
            for name in ("TCN","current"):
                predictions = evaluate(folder,ref,name,x,check)
                result[name] = scores(te,predictions)
                assert len(result[name]["masks"])==45
                if not check:
                    for metric in ("RMSE","MAE"):
                        np.testing.assert_allclose(result[name]["masks"][0]["metrics"][metric]["value"][0],
                                                   ref["metrics"][name][metric]["estimate"][0],rtol=1e-5)
            if check:
                print("checks passed")
                return
            (OUT/(run+".json")).write_text(json.dumps(result,allow_nan=False))
    print("all complete")


if __name__=="__main__":
    main(sys.argv[1:]==["--check"])
