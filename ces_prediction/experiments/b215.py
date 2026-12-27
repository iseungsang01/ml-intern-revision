"""B215 pixel diagnostics and velocity proxy sensitivity, not velocity tomography."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
import numpy as np
import b213 as b


def shape(p):
    mu,sd = b.moments(p)
    z = (b.PIX-mu[:,None])/sd[:,None]
    return (z**3*p).sum(1),((abs(z)>=2)*p).sum(1)


def contrast(ids,error):
    groups = np.unique(ids)
    out = dict(shots=len(groups))
    if len(groups)>=10:
        e = np.array([error[ids==s].mean() for s in groups])
        rng = np.random.default_rng(215)
        l,h = np.quantile(rng.choice(e,(2000,len(e))).mean(1),[.025,.975])
        out["difference"] = [e.mean(),l,h,bool(l>0 or h<0)]
    return out


def main(pilot):
    base = Path("pilot213" if pilot else "kinetic213")
    out = Path("pilot215" if pilot else "proxy215")
    report = json.loads((base/"report.json").read_bytes())
    assert report["code"]==sha256(Path(b.__file__).read_bytes()).hexdigest()
    shots,h = b.b208.b207.cohort()
    assert h==b.b208.DIGEST
    digest = sha256()
    for s in shots:
        if str(s) in report["missing"] and report["missing"][str(s)]=="archive unavailable":
            continue
        for name in ("spectra211","features212"):
            f = Path(name)/f"{s}.npz"
            digest.update(f.name.encode()+sha256(f.read_bytes()).digest())
        if pilot and s==report["results"]["check"]["test"][-1]:
            break
    assert digest.hexdigest()==report["inputs"]
    out.mkdir()
    summary = dict(digest=report["inputs"],source=sha256(Path(__file__).read_bytes()).hexdigest(),
                   interpretation="Assumed carbon thermal width, both signs, not calibrated velocity distributions",
                   results={})
    for tag,r in report["results"].items():
        with np.load(base/(tag+".npz")) as archive:
            ids = archive["shot"]
            mass = archive["history_shape"]
            ti = archive["history_Ti"]
            u = archive["history_velocity"]
        rows = [b.rows(s,shots[s]) for s in r["test"]]
        obs = np.concatenate([row[4] for row in rows])
        times = []
        for s in r["test"]:
            with np.load(f"features212/{s}.npz") as d,np.load(f"spectra211/{s}.npz") as a:
                spec = a["ss_spectra"]
                valid = d["supported"] & np.isfinite(spec).all(1) & (np.maximum(spec,0).sum(1)>0)
                times.append(d["t"][valid])
        assert np.array_equal(ids,np.repeat(r["test"],[len(t) for t in times]))
        assert len(ids)==len(obs)==r["rows"]
        mu,sd = b.moments(mass)
        assert (sd>0).all()
        standardized = (b.PIX-mu[:,None])/sd[:,None]
        thermal = np.sqrt(b.CARBON*ti)
        shift = thermal[:,None]*standardized
        np.testing.assert_allclose((shift*mass).sum(1),0,atol=1e-5)
        np.testing.assert_allclose(np.sqrt((shift**2*mass).sum(1)),thermal)
        np.savez_compressed(out/(tag+".npz"),shot=ids,time=np.concatenate(times),pixel_mass=mass,
                            gaussian_mean_ms=u,gaussian_sd_ms=thermal,
                            positive_axis_ms=u[:,None]+shift,negative_axis_ms=u[:,None]-shift)
        g = np.exp(-.5*standardized**2)
        g /= g.sum(1,keepdims=True)
        keep = (b.moments(obs)[1]>0)&(b.moments(g)[1]>0)
        m,o,a = mass[keep],obs[keep],g[keep]
        result = dict(excluded=int((~keep).sum()),rows=int(keep.sum()))
        result["W1"] = contrast(ids[keep],b.w1(m,o)-b.w1(a,o))
        for k,x,y,z in zip(("skew","tail"),shape(m),shape(o),shape(a)):
            result[k] = contrast(ids[keep],abs(x-y)-abs(z-y))
        summary["results"][tag] = result
        print(tag,result)
    (out/"report.json").write_text(json.dumps(summary,allow_nan=False))
    print("complete")


if __name__=="__main__":
    if "--wait" in sys.argv:
        while not Path("kinetic213/report.json").exists():
            if not Path("/proc/3291").exists():
                raise RuntimeError("queue exited before B213 report")
            if Path("queue_kinetic.log").exists() and "exit 213" in Path("queue_kinetic.log").read_text():
                if not Path("kinetic213/report.json").exists():
                    raise RuntimeError("B213 report missing")
            time.sleep(30)
        time.sleep(2)
    main("--pilot" in sys.argv)
