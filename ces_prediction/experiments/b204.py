"""Single-worker recovery after ingestion and alignment jobs exit."""
import json
import time
from pathlib import Path
from hashlib import sha256
from itertools import product
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numcodecs
import b203 as w
import b201 as b

OUT = Path("recover204")


def recover(shot):
    url = f"https://s3.echo.stfc.ac.uk/mast/level1/shots/{shot}.zarr/"
    def get(key):
        for i in range(4):
            try:
                response = w.requests.get(url+key,timeout=(12,45))
                response.raise_for_status()
                return response.content
            except w.requests.RequestException as exc:
                print("retry",shot,key,i,repr(exc))
                if i==3 or getattr(exc.response,"status_code",None)==404:
                    raise
                time.sleep(2**i)
    raw = get(".zmetadata")
    print("meta",shot,sha256(raw).hexdigest())
    meta = json.loads(raw)["metadata"]
    arrays = {}
    for key in ("time","majorradius","ss_temperature","ss_temperature_error"):
        name = "act/"+key+"/"
        za = meta[name+".zarray"]
        shape,ch = za["shape"],za["chunks"]
        x = np.empty(shape,dtype=za["dtype"])
        for idx in product(*(range((n+c-1)//c) for n,c in zip(shape,ch))):
            buf = get(name+za.get("dimension_separator",".").join(map(str,idx)))
            if za["compressor"]:
                buf = numcodecs.get_codec(za["compressor"]).decode(buf)
            for f in reversed(za.get("filters") or []):
                buf = numcodecs.get_codec(f).decode(buf)
            a = np.frombuffer(buf,dtype=x.dtype).reshape(ch,order=za["order"])
            sl = tuple(slice(i*c,min((i+1)*c,n)) for i,c,n in zip(idx,ch,shape))
            x[sl] = a[tuple(slice(k.stop-k.start) for k in sl)]
        arrays["act_"+key] = x
    np.savez_compressed(OUT/f"{shot}.npz",**arrays)


def align(shot,t,v):
    path = OUT/f"{shot}.npz"
    with np.load(path) as a:
        r = a["act_majorradius"].astype(float)
        k = int(np.nanargmin(abs(r-1.30)))
        if abs(r[k]-1.30)>.02:
            raise ValueError("radius")
        q = a["act_time"].astype(float)
        y = a["act_ss_temperature"][:,k].astype(float)
        e = a["act_ss_temperature_error"][:,k]
        keep = np.isfinite(q)&np.isfinite(y)&(y>0)&(e>0)&(e<=.5*y)
        q,y = q[keep],y[keep]
    if not np.all(np.diff(q)>0):
        raise ValueError("label clock")
    grid = q[:,None]-np.arange(7,-1,-1)*.005
    j = np.searchsorted(t,grid,side="right")-1
    x = v[:,j].transpose(1,2,0)
    ok = ((j>=0)&(grid-t[j]<=.002)).all(1)&np.isfinite(x).all((1,2))
    if not ok.any():
        raise ValueError("no valid overlap")
    assert np.all(t[j[ok]]<=grid[ok])
    tmp = OUT/f"{shot}.tmp.npz"
    np.savez_compressed(tmp,bes=x[ok],target=y[ok],time=q[ok],sensor_time=t[j[ok]])
    tmp.replace(OUT/f"{shot}.windows.npz")
    return dict(rows=int(ok.sum()),act_hash=sha256(path.read_bytes()).hexdigest(),radius=float(r[k]))



def main():
    OUT.mkdir(exist_ok=True)
    b.fetch = w.fetch
    w.STREAM = True
    meta = b.pd.read_parquet("mast/meta/l1_shots.parquet",columns=["shot_id","campaign"])
    camps = meta.set_index("shot_id").campaign.to_dict()
    counts = Counter()
    inventory = max(b.ROOT.glob("inventory-*.jsonl"),key=lambda p:p.stat().st_mtime)
    rows = [json.loads(s) for s in inventory.read_text().splitlines()]
    assert len(rows)==4274
    for row in rows:
        shot = row["shot"]
        c = str(camps.get(shot,"unknown"))
        if "size" not in row:
            counts[c+("/missing" if "missing" in row else "/transport")] += 1
            continue
        f = w.OUT/f"{shot}.json"
        info = json.loads(f.read_bytes()) if f.exists() else {}
        counts[c+("/stored" if (b.ROOT/f"{shot}.ok").exists() else "/not_stored")] += 1
        if not Path(f"mast/act/{shot}.npz").exists():
            try:
                recover(shot)
                if "FileNotFoundError" not in info.get("error","") or "digest" not in info:
                    raise ValueError("not isolated ACT loss")
                d = sha256()
                with ThreadPoolExecutor(1) as pool:
                    ids,_ = b.read_array(shot,"bes_channel",pool,d,True)
                    t,_ = b.read_array(shot,"time_bes",pool,d,True)
                    v,_ = b.read_array(shot,b.V,pool,d,True)
                assert d.hexdigest()==info["digest"]
                info = align(shot,t,v)
                info["same_order"] = ids.tolist()==json.loads((w.OUT/"channels.json").read_bytes())
                (OUT/f"{shot}.json").write_text(json.dumps(info))
            except Exception as exc:
                print("failed",shot,repr(exc))
        if info.get("same_order") and info.get("rows",0)>0:
            counts[c+"/eligible"] += 1
            counts[c+"/rows"] += info["rows"]
        else:
            counts[c+"/excluded"] += 1
    (OUT/"counts.json").write_text(json.dumps(counts,indent=2))
    print(counts,"M9 candidate held-out only, geometry pending")


if __name__=="__main__":
    import sys
    for pid in sys.argv[1:]:
        while Path("/proc/"+str(int(pid))).exists():
            time.sleep(30)
    main()
