"""B198. Run on Elice with the unpacked mast directory and a fresh JSON path."""
import sys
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
        return np.full(q.shape, np.nan)
    j = np.searchsorted(t, q, side="right") - 1
    return np.where((j >= 0) & (q-t[j] <= .002), v[j], np.nan)


def rows(a, b):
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
                         sample(b["ane_time"], b["ane_density"], q), y))
    x = x[np.isfinite(x).all(1)]
    return x if len(x) >= 5 else "few_complete"


def score(train, test, rng):
    if not train or len(test) < 2 or set(train).intersection(test):
        raise ValueError("insufficient or overlapping shots")
    d = np.vstack(list(train.values()))
    v = np.vstack(list(test.values()))
    start = np.cumsum([0]+[len(x) for x in test.values()])
    out = dict(train=len(train), test=len(test), rows=len(v), models={})
    weights, errors = [], []
    for cols in ([0], [0,1,2], [0,3], list(range(6))):
        x = d[:, cols]
        mu, sd = x.mean(0), x.std(0)
        if np.any(sd == 0):
            raise ValueError("constant feature")
        z = (x-mu)/sd
        intercept = d[:, -1].mean()
        w = np.linalg.solve(z.T@z + np.eye(len(cols)), z.T@(d[:, -1]-intercept))
        weights.append([mu.tolist(), sd.tolist(), w.tolist(), intercept])
        err = abs((v[:, cols]-mu)/sd@w + intercept - v[:, -1])
        errors.append(np.add.reduceat(err, start[:-1])/np.diff(start))
    out["model_hash"] = sha256(json.dumps(weights).encode()).hexdigest()
    ix = rng.integers(len(test), size=(2000, len(test)))
    for name, err in zip(["power", "power_history", "both", "both_history"], errors):
        stats = {}
        for key, delta in zip(["MAE", "vs_power", "vs_both"], [err, err-errors[0], err-errors[2]]):
            lo, hi = np.quantile(delta[ix].mean(1), [.025,.975])
            stats[key] = [delta.mean(), lo, hi, bool(lo > 0 or hi < 0)]
        out["models"][name] = stats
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
        for f in (p, other):
            digest.update(f.name.encode()+sha256(f.read_bytes()).digest())
        with np.load(p) as a, np.load(other) as b:
            data = rows(a,b)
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
        results["within_"+c] = score(dict(pairs[:cut]),dict(pairs[cut:]),rng)
        others = {s:x for k,g in groups.items() if k!=c for s,x in g.items()}
        results["held_"+c] = score(others,test,rng)
        if earlier:
            results["forward_"+c] = score(earlier,test,rng)
        earlier.update(test)
    report = dict(inputs=digest.hexdigest(), excluded=excluded, results=results,
                  source=sha256(Path(__file__).read_text().encode()).hexdigest(),
                  numpy=np.__version__, pandas=pd.__version__, python=sys.version)
    with output.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
