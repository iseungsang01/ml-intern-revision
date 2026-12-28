"""B218: fixed operating-state contrasts on common MAST rows, Elice only."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import numpy as np
import b216
from b200 import sample, InvalidClock

ROOT = Path("state218")
STATE = ("P","N","D","abs_dP","abs_dN","abs_dD")


def load():
    shots,cache = b216.read()
    digest = sha256()
    reasons = {}
    aux = {}
    for s,(x,y,t,m) in list(cache.items()):
        files = [Path(f"mast/{g}/{s}.npz") for g in ("act","extra","dalpha")]
        missing = [p.parent.name for p in files if not p.exists()]
        if missing:
            reasons[s] = "missing_"+"_".join(missing)
            del cache[s]
            continue
        for f in files:
            digest.update(f.as_posix().encode()+sha256(f.read_bytes()).digest())
        q = t[:,None]-[0.,.020]
        try:
            with np.load(files[0]) as a,np.load(files[1]) as n,np.load(files[2]) as d:
                p = sample(a["anb_time"],a["anb_ss_sum_power"],q)
                density = sample(n["ane_time"],n["ane_density"],q)
                da = sample(d["time"],d["dalpha"],q)
        except (KeyError,InvalidClock) as e:
            reasons[s] = repr(e)
            del cache[s]
            continue
        z = np.stack((p,density,da),axis=2).reshape(len(q),6)
        ok = np.isfinite(z).all(1)
        if not ok.all():
            reasons[s] = f"missing_rows_{int((~ok).sum())}"
        aux[s] = t[ok],z[ok]
        cache[s] = x[ok],y[ok],t[ok],m[ok]
    print("auxiliary",len(aux),len(reasons),flush=True)
    return shots,cache,aux,reasons,digest.hexdigest()


def join(group,aux):
    rows = []
    for s,(_,_,t) in group.items():
        a,b = aux[s]
        j = np.searchsorted(a,t)
        assert np.array_equal(a[j],t)
        rows.append(b[j])
    return np.concatenate(rows)


def context(tr,te,aux):
    a,b = join(tr,aux),join(te,aux)
    q,m,h = np.quantile(a,[.25,.5,.75],axis=0)
    sd = np.where(h>q,h-q,a.std(0))
    def scale(z):
        return np.where(sd>0,np.tanh((z-m)/(3*np.where(sd>0,sd,1))),0)
    def states(z):
        return np.column_stack([z[:,:3],abs(z[:,:3]-z[:,3:])])
    cutoff = np.median(states(a),axis=0)
    return scale(a),scale(b),states(b)>cutoff,dict(center=m.tolist(),scale=sd.tolist(),threshold=cutoff.tolist())


def interval(x):
    n = len(x)
    if n<10:
        return dict(shots=n)
    ix = np.random.default_rng(218).integers(n,size=(2000,n))
    lo,hi = np.quantile(x[ix].mean(1),[.025,.975])
    return dict(shots=n,value=[x.mean(),lo,hi,bool(lo>0 or hi<0)])


def by_state(delta,te,high):
    sizes = np.array([len(r[1]) for r in te.values()])
    ix = np.cumsum(np.r_[0,sizes])[:-1]
    assert len(delta)==sum(sizes) and np.isfinite(delta).all()
    out = dict(overall=interval(np.add.reduceat(delta,ix)/sizes))
    for k,name in enumerate(STATE):
        means = []
        for mask in (~high[:,k],high[:,k]):
            counts = np.add.reduceat(mask.astype(int),ix)
            means.append(np.add.reduceat(delta*mask,ix)/np.maximum(counts,1))
            means[-1][counts==0] = np.nan
        low,upper = means
        diff = upper-low
        out[name] = dict(high_rows=int(high[:,k].sum()),low=interval(low[np.isfinite(low)]),
                         high=interval(upper[np.isfinite(upper)]),interaction=interval(diff[np.isfinite(diff)]))
    return out


def ridge(x,v,y):
    x = x.astype(float)
    m,sd = x.mean(0),x.std(0)
    sd[sd==0] = 1
    x -= m
    x /= sd
    a = x.T@x
    a.flat[::len(a)+1] += len(x)*.01
    w = np.linalg.solve(a,x.T@(y-y.mean()))
    return y.mean()+((v-m)/sd)@w


def run(tag,tr,te,excluded,aux,digest):
    x,v,stats = b216.scaled(tr,te)
    a,b,high,cfg = context(tr,te,aux)
    y,t = (np.concatenate([r[1] for r in g.values()]) for g in (tr,te))
    bank = {}
    pairs = []
    def inp(z,u,sel):
        return np.column_stack([z[:,4::5].reshape(len(z),-1),u[:,sel]])
    for mask in range(8):
        sel = [i for i in range(6) if mask & (1<<(i%3))]
        name = "B"+"".join(c for i,c in enumerate("PND") if mask&(1<<i))
        bank[name] = ridge(inp(x,a,sel),inp(v,b,sel),y)
        for c in name[1:]:
            pairs.append((name,name.replace(c,"")))
    bank["PND"] = ridge(a,b,y)
    def detail(z,k):
        if isinstance(k,int):
            return z.reshape(len(z),40//k,k,64).mean(2)
        return {"latest":z[:,-1],"short":z[:,-5:],"mean":z[:,4::5,:,0],"rms":z[:,4::5,:,1]}[k]
    for k in (40,10,5,1,"latest","short","mean","rms"):
        bank[str(k)] = ridge(detail(x,k).reshape(len(x),-1),detail(v,k).reshape(len(v),-1),y)
    pairs += [("1","5"),("5","10"),("10","40"),("1","short"),("B","latest"),
              ("B","mean"),("B","rms"),("BPND","PND"),("BPND","B")]
    out = dict(train=list(tr),test=list(te),rows=len(t),excluded=excluded,aux=cfg,
               bes=stats,digest=digest,source=sha256(Path(__file__).read_bytes()).hexdigest())
    err = {n:abs(p-t) for n,p in bank.items()}
    out["MAE"] = {n:by_state(e,te,high)["overall"] for n,e in err.items()}
    out["contrasts"] = {f"{i}-{j}":by_state(err[i]-err[j],te,high) for i,j in pairs}
    np.savez_compressed(ROOT/(tag+".npz"),**bank)
    (ROOT/(tag+".json")).write_text(json.dumps(out,allow_nan=False))
    print("done",tag,len(tr),len(te),len(t),flush=True)


if __name__=="__main__":
    ROOT.mkdir()
    shots,cache,aux,reasons,digest = load()
    (ROOT/"excluded.json").write_text(json.dumps(reasons))
    for args in b216.designs(shots,cache):
        run(*args,aux,digest)
    print("all complete")
