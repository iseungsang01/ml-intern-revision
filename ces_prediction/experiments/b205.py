"""Audit B200 input ranges without fitting."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import b200

BASE = Path("gpu200")
OUTPUT = Path("audit205.json")


def inspect(tag,train,test,rng,past=None):
    if past is None:
        return {}
    d,v = (np.vstack(list(g.values())) for g in (train,test))
    out = {}
    for k,x in [("target",d),("pooled",np.vstack([d,*past.values()]))]:
        path = BASE/f"{tag}_{k}_199.pt"
        ck = torch.load(path,map_location="cpu",weights_only=True)
        mu,sd = np.asarray(ck["mu"]),np.asarray(ck["sd"])
        np.testing.assert_allclose(x.mean(0),mu)
        np.testing.assert_allclose(x.std(0),sd)
        z = abs((v-mu)/sd)[:,:9]
        out[k] = dict(max_z=z.max(0).tolist(),frac_gt10=(z>10).mean(0).tolist(),
                      train_range=[x[:,-1].min(),x[:,-1].max()],test_max=v[:,-1].max())
        print(tag,k,int(z.argmax()%9),round(float(z.max()),2),float(v[:,-1].max()))
    return out


if __name__=="__main__":
    ref = json.loads((BASE/"report.json").read_bytes())
    assert sha256(Path(b200.__file__).read_text().encode()).hexdigest()==ref["source"]
    b200.score = inspect
    b200.main(Path("mast"),OUTPUT)
    assert json.loads(OUTPUT.read_bytes())["inputs"]==ref["inputs"]
    print("verified")
