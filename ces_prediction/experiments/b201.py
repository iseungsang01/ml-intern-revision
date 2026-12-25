"""Elice: python -u b201.py. Restart to retry incomplete shots."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import shutil
import threading
import time

import numpy as np
import pandas as pd
import requests
from numcodecs import Zstd, VLenUTF8

ROOT = Path("bes201")
BASE = "https://s3.echo.stfc.ac.uk/mast/level2/shots/"
V = "filter_spectrometer_bes_voltage"
LOCAL = threading.local()


def fetch(key):
    path = ROOT/key
    if path.exists():
        return path.read_bytes()
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
    for attempt in range(4):
        try:
            r = LOCAL.http.get(BASE+key, timeout=(12,45))
            if r.status_code == 404:
                raise FileNotFoundError(key)
            r.raise_for_status()
            raw = r.content
            if not raw:
                raise ValueError("empty")
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(raw)
            tmp.replace(path)
            return raw
        except (requests.RequestException, ValueError) as exc:
            print("retry",key,attempt,str(exc)[:150])
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prefix(shot):
    return f"{shot}.zarr/spectrometer_visible/"


def probe(shot):
    try:
        raw = fetch(prefix(shot)+V+"/zarr.json")
        m = json.loads(raw)
        return dict(shot=shot,shape=m["shape"],units=m["attributes"]["units"],
                    size=int(np.prod(m["shape"]))*8,sha=sha256(raw).hexdigest())
    except FileNotFoundError:
        return dict(shot=shot,missing=True)
    except Exception as exc:
        return dict(shot=shot,error=repr(exc))


def read_array(shot, name, pool, digest, save_values=False):
    pre = prefix(shot)+name+"/"
    raw = fetch(pre+"zarr.json")
    digest.update(raw)
    m = json.loads(raw)
    shape = tuple(m["shape"])
    chunk = m["chunk_grid"]["configuration"]["chunk_shape"]
    assert m["codecs"][-1]["name"]=="zstd"
    string = name=="bes_channel"
    if not string:
        assert m["data_type"]=="float64" and m["codecs"][0]["configuration"]["endian"]=="little"
    values = np.empty(shape,dtype=object if string else "<f8") if save_values else None
    indices = list(product(*(range((n+c-1)//c) for n,c in zip(shape,chunk))))
    keys = [pre+"c/"+"/".join(map(str,i)) for i in indices]
    total = len(raw)
    for i, block in zip(indices,pool.map(fetch,keys)):
        total += len(block)
        digest.update(block)
        buf = Zstd().decode(block)
        a = VLenUTF8().decode(buf) if string else np.frombuffer(buf,dtype="<f8")
        size = tuple(min(c,n-j*c) for j,c,n in zip(i,chunk,shape))
        a = a.reshape(chunk if a.size==np.prod(chunk) else size)
        if save_values:
            values[tuple(slice(j*c,j*c+l) for j,c,l in zip(i,chunk,size))] = a[tuple(slice(l) for l in size)]
    return values,total


def download(row,pool):
    shot = row["shot"]
    done = ROOT/f"{shot}.ok"
    if done.exists():
        return
    if shutil.disk_usage(ROOT).free < 16*2**30 + row["size"]:
        raise SystemExit("storage limit")
    digest = sha256()
    try:
        ids,b = read_array(shot,"bes_channel",pool,digest,True)
        t,c = read_array(shot,"time_bes",pool,digest,True)
        assert row["units"]=="V" and row["shape"]==[len(ids),len(t)]
        assert len(set(ids))==len(ids) and np.isfinite(t).all() and np.all(np.diff(t)>0)
        _,d = read_array(shot,V,pool,digest)
        row = dict(row, stored=b+c+d, channels=ids.tolist(), digest=digest.hexdigest())
        tmp = done.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(done)
        print("complete",shot,b+c+d)
    except Exception as exc:
        print("failed",shot,repr(exc))


def main():
    ROOT.mkdir(exist_ok=True)
    meta = Path("mast/meta/l2_sources.parquet")
    d = pd.read_parquet(meta,columns=["name","shot_id"])
    shots = sorted(set(d[d.name=="spectrometer_visible"].shot_id)&
                   set(d[d.name=="charge_exchange"].shot_id),reverse=True)
    print("inputs",len(shots),sha256(meta.read_bytes()).hexdigest(),sha256(Path(__file__).read_bytes()).hexdigest())
    rows = []
    with ThreadPoolExecutor(6) as pool:
        with (ROOT/f"inventory-{time.time_ns()}.jsonl").open("x") as log:
            for i,row in enumerate(pool.map(probe,shots),1):
                print(json.dumps(row),file=log,flush=True)
                if "size" in row:
                    rows.append(row)
                if i%100==0:
                    print("inventory",i,len(rows))
        print("logical",len(rows),sum(r["size"] for r in rows))
        for row in rows:
            download(row,pool)


if __name__=="__main__":
    main()
