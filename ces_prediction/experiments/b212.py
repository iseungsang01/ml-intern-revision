"""B212. Offline Elice cache only."""
from pathlib import Path
import json
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import b201
import b207
import b208

ROOT = Path("features212")
RADII = np.arange(110,141,5)/100


def local(key):
    return (b201.ROOT/key).read_bytes()


def features(s,pool):
    d = sha256()
    for name in ("bes_channel","time_bes",b201.V):
        a,_ = b201.read_array(s,name,pool,d,True)
        if name=="time_bes":
            t = a
    assert d.hexdigest()==json.loads((b201.ROOT/f"{s}.ok").read_bytes())["digest"]
    assert np.allclose(np.diff(t),5e-7,rtol=1e-6,atol=1e-12)
    n = len(t)//2000
    v = a[:,:n*2000].reshape(32,n,2000)
    bins = t[1999:n*2000:2000]
    x = np.full((n,32,4),np.nan)
    for k,z in enumerate(v):
        m = np.isfinite(z).all(1)
        w = z[m]
        x[m,k,0] = w.mean(1)
        x[m,k,1] = w.std(1)
        for col,lag in ((2,1),(3,20)):
            x[m,k,col] = np.sqrt(np.mean((w[:,lag:]-w[:,:-lag])**2,axis=1))
    valid = np.isfinite(x).all((1,2))
    return bins,x,valid


def profile(s,t):
    path = Path("mast/act")/f"{s}.npz"
    if not path.exists():
        path = Path("recover204")/f"{s}.npz"
    with np.load(path) as a:
        q = a["act_time"].astype(float)
        r = a["act_majorradius"].astype(float)
        ix = np.flatnonzero(np.isin(q,t))
        assert np.array_equal(q[ix],t)
        y = np.full((len(ix),7),np.nan)
        clean = np.zeros_like(y,dtype=bool)
        radii = np.full(7,np.nan)
        vel = np.full(len(ix),np.nan)
        used = set()
        for j,rad in enumerate(RADII):
            k = int(np.nanargmin(abs(r-rad)))
            if abs(r[k]-rad)>.02:
                continue
            assert k not in used
            used.add(k)
            radii[j] = r[k]
            val = a["act_ss_temperature"][:,k].astype(float)
            err = a["act_ss_temperature_error"][:,k]
            g = np.flatnonzero(np.isfinite(q)&np.isfinite(val)&(val>0)&(err>0)&(err<=.5*val))
            ok = np.isin(ix,g)
            y[ok,j] = val[ix[ok]]
            block = np.cumsum(np.diff(q[g],prepend=-np.inf)>=.5)
            h = np.flatnonzero(val[g]<=3000)
            dup = (np.diff(val[g[h]])==0)&(np.diff(block[h])==0)
            clean[:,j] = np.isin(ix,g[np.delete(h,np.flatnonzero(dup)+1)])
            if j==4 and "act_ss_velocity" in a.files and "act_ss_velocity_error" in a.files:
                u = a["act_ss_velocity"][ix,k]
                e = a["act_ss_velocity_error"][ix,k]
                good = np.isfinite(u)&np.isfinite(e)&(e>0)
                vel[good] = u[good]
        return y,clean,radii,vel,sha256(path.read_bytes()).hexdigest()


def one(s,row,pool):
    dst = ROOT/f"{s}.npz"
    if dst.exists():
        return
    c,_,y,t,m = row
    bins,x,valid = features(s,pool)
    prof,clean,radii,vel,h = profile(s,t)
    assert np.array_equal(prof[:,4],y) and np.array_equal(clean[:,4],m)
    j = np.searchsorted(bins,t,side="right")-1
    supported = np.zeros(len(t),bool)
    for i,k in enumerate(j):
        supported[i] = k>=39 and 0<=t[i]-bins[k]<=.001001 and valid[k-39:k+1].all()
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp,bins=bins,x=x,valid=valid,t=t,j=j,supported=supported,profile=prof,
             clean=clean,radii=radii,velocity=vel,act_hash=h)
    tmp.replace(dst)
    print("done",s,int(supported.sum()),len(t),int(np.isfinite(vel).sum()),sha256(dst.read_bytes()).hexdigest())


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    b201.fetch = local
    shots,h = b207.cohort()
    assert h==b208.DIGEST
    ids = sorted(shots)
    with ThreadPoolExecutor(2) as pool:
        for s in [30471,ids[0]]+[k for k in ids if k not in (30471,ids[0])]:
            try:
                one(s,shots[s],pool)
            except Exception as exc:
                print("failed",s,repr(exc))
    print("complete",len(list(ROOT.glob("*.npz"))))
