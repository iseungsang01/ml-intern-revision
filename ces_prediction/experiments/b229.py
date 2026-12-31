"""Frozen B226 accuracy audit on Elice."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from b218 import interval


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def run():
    log = Path("run212.log")
    hashes = {int(l.split()[1]):l.split()[-1] for l in log.read_text().splitlines()
              if l.startswith("done ")}
    out = {}
    cache = {}
    for f in sorted(Path("gpu226").glob("*/report.json")):
        tag = f.parent.name
        r = json.loads(f.read_bytes())
        p = f.parent/"electron.npz"
        assert digest(p)==r["hashes"][p.name]
        with np.load(p) as data:
            pred = data["predictions"]
            t = data["t"]
            counts = data["counts"]
        assert pred.shape==(5,len(t)) and sum(counts)==len(t)
        assert len(counts)==len(r["test"]) and not set(r["train"])&set(r["test"])
        rows = []
        start = 0
        for s,n in zip(r["test"],counts):
            if s not in cache:
                src = Path(f"features212/{s}.npz")
                assert digest(src)==hashes[s]
                with np.load(src) as d:
                    cache[s] = d["t"],d["profile"][:,4],d["clean"][:,4],d["supported"]
            ts,y,clean,keep = cache[s]
            sl = slice(start,start+n)
            j = np.searchsorted(ts,t[sl])
            assert n and np.all(np.diff(ts)>0) and np.array_equal(ts[j],t[sl])
            assert keep[j].all() and (not tag.startswith("clean") or clean[j].all())
            assert (y[j]>0).all()
            e = abs(pred[:,sl].mean(0)-y[j])
            a = e/y[j]
            rows.append([e.mean(),100*a.mean(),100*(a<=.1).mean(),100*(a<=.2).mean(),
                         100*(e<=50).mean(),100*(e>200).mean()])
            start += n
        metrics = {k:interval(v) for k,v in zip(
            ["mae","mape","within10","within20","within50eV","over200eV"],np.array(rows).T)}
        assert np.allclose(metrics["mae"]["value"],r["arms"]["electron"]["mae"]["overall"]["value"])
        out[tag] = dict(metrics=metrics,report=digest(f),rows=len(t))
        print(tag,*[tuple(round(x,1) for x in z["value"][:3]) for z in metrics.values()])
    assert len(out)==8
    with open("accuracy229.json","x") as dest:
        json.dump(dict(results=out,source=digest(Path(__file__)),log=digest(log)),dest,allow_nan=False)


if __name__=="__main__":
    run()
