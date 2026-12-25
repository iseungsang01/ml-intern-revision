"""Watch one B201 ingestion. Never write into the source store."""
import json
import time
import sys
import shutil
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import b201 as b

OUT = Path("windows203")
STREAM = False


def fetch(key):
    path = b.ROOT/key
    if path.exists():
        return path.read_bytes()
    if not STREAM:
        raise FileNotFoundError(key)
    if not hasattr(b.LOCAL,"http"):
        b.LOCAL.http = requests.Session()
    for i in range(4):
        try:
            r = b.LOCAL.http.get(b.BASE+key,timeout=(12,45))
            if r.status_code==404:
                raise FileNotFoundError(key)
            r.raise_for_status()
            if not r.content:
                raise ValueError(key)
            return r.content
        except (requests.RequestException,ValueError) as exc:
            print("retry",key,i,repr(exc))
            if i==3:
                raise
            time.sleep(2**i)


def align(shot,t,v):
    path = Path("mast/act")/f"{shot}.npz"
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
    tmp.replace(OUT/f"{shot}.npz")
    return dict(rows=int(ok.sum()),act_hash=sha256(path.read_bytes()).hexdigest(),radius=float(r[k]))


def process(row,pool):
    shot = row["shot"]
    marker = b.ROOT/f"{shot}.ok"
    d = sha256()
    info = dict(shot=shot,stored=marker.exists())
    try:
        ids,_ = b.read_array(shot,"bes_channel",pool,d,True)
        t,_ = b.read_array(shot,"time_bes",pool,d,True)
        v,_ = b.read_array(shot,b.V,pool,d,True)
        info["digest"] = d.hexdigest()
        if marker.exists():
            assert info["digest"]==json.loads(marker.read_bytes())["digest"]
        assert len(ids)==len(set(ids))==32 and v.shape==(32,len(t))
        assert np.isfinite(t).all() and np.all(np.diff(t)>0)
        assert row["units"]=="V"
        assert json.loads(fetch(b.prefix(shot)+"time_bes/zarr.json"))["attributes"]["units"]=="s"
        info.update(align(shot,t,v))
        ref = OUT/"channels.json"
        if not ref.exists():
            ref.write_text(json.dumps(ids.tolist()))
        info["same_order"] = ids.tolist()==json.loads(ref.read_bytes())
    except Exception as exc:
        info["error"] = repr(exc)
    (OUT/f"{shot}.json").write_text(json.dumps(info))
    print(info)


def run(pid):
    global STREAM
    b.fetch = fetch
    OUT.mkdir(exist_ok=True)
    log = Path("b201.log")
    while "logical " not in log.read_text():
        if not Path(f"/proc/{pid}").exists():
            raise RuntimeError("B201 inventory interrupted")
        time.sleep(10)
    inventory = max(b.ROOT.glob("inventory-*.jsonl"),key=lambda p:p.stat().st_mtime)
    rows = [json.loads(line) for line in inventory.read_text().splitlines()]
    assert len(rows)==4274 and len({r["shot"] for r in rows})==len(rows)
    print("inventory",sha256(inventory.read_bytes()).hexdigest(),"geometry pending")
    with ThreadPoolExecutor(6) as pool:
        for row in rows:
            shot = row["shot"]
            if "size" not in row or (OUT/f"{shot}.json").exists():
                continue
            while not (b.ROOT/f"{shot}.ok").exists():
                state = log.read_text()
                if "storage limit" in state:
                    STREAM = True
                    break
                if f"failed {shot} " in state:
                    break
                if not Path(f"/proc/{pid}").exists():
                    raise RuntimeError("ingestion interrupted")
                time.sleep(5)
            if shutil.disk_usage(OUT).free < 4*2**30:
                raise RuntimeError("insufficient disk")
            process(row,pool)


if __name__=="__main__":
    run(int(sys.argv[1]))
