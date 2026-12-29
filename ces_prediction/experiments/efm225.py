"""EFM acquisition for B225 and B227."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json
import time
import requests
import numcodecs
import numpy as np

ROOT = Path("efm225")
KEYS = ("time","magnetic_axis_r","magnetic_axis_z","minor_radius","elongation")


AYC = Path("ayc226")


def fetch(s,root=ROOT):
    group = "efm" if root==ROOT else "ayc"
    path = root/f"{s}.npz"
    if path.exists():
        assert sha256(path.read_bytes()).hexdigest()==path.with_suffix(".sha").read_text()
        return
    hashes = {}
    with requests.Session() as client:
        def get(k):
            for i in range(4):
                try:
                    r = client.get(f"https://s3.echo.stfc.ac.uk/mast/level1/shots/{s}.zarr/{k}",timeout=(8,25))
                    r.raise_for_status()
                    hashes[k] = sha256(r.content).hexdigest()
                    return r.content
                except requests.RequestException as error:
                    if getattr(error.response,"status_code",0)==404 or i==3:
                        raise
                    time.sleep(2**i)
        try:
            meta = json.loads(get(".zmetadata"))["metadata"]
            data = {}
            for k in (KEYS if root==ROOT else ("time","radius","te","ne")):
                prefix = group+"/"+k+"/"
                spec = meta[prefix+".zarray"]
                if group=="ayc":
                    dims = ["time"] if k=="time" else ["time","radial_index"]
                    assert meta[prefix+".zattrs"]["_ARRAY_DIMENSIONS"]==dims
                    assert not spec["filters"] and spec["order"]=="C"
                    shape,chunks = map(tuple,(spec["shape"],spec["chunks"]))
                    data[k] = np.empty(shape,dtype=spec["dtype"])
                    for index in np.ndindex(*[(n+c-1)//c for n,c in zip(shape,chunks)]):
                        raw = get(prefix+".".join(map(str,index)))
                        if spec["compressor"]:
                            raw = numcodecs.get_codec(spec["compressor"]).decode(raw)
                        chunk = np.frombuffer(raw,dtype=spec["dtype"]).reshape(chunks)
                        region = tuple(slice(i*c,(i+1)*c) for i,c in zip(index,chunks))
                        data[k][region] = chunk[tuple(slice(n) for n in data[k][region].shape)]
                    continue
                if len(spec["shape"])!=1 or spec["filters"] or meta[prefix+".zattrs"]["_ARRAY_DIMENSIONS"]!=["time"]:
                    raise ValueError("unsupported EFM format")
                n,step = spec["shape"][0],spec["chunks"][0]
                arrays = []
                for j in range((n+step-1)//step):
                    raw = get(prefix+str(j))
                    if spec["compressor"]:
                        raw = numcodecs.get_codec(spec["compressor"]).decode(raw)
                    arrays.append(np.frombuffer(raw,dtype=spec["dtype"]))
                data[k] = np.concatenate(arrays)[:n]
                assert len(data[k])==n
            assert meta[group+"/time/.zattrs"]["units"].lower()=="s"
            np.savez(path,**data,hashes=json.dumps(hashes))
            path.with_suffix(".sha").write_text(sha256(path.read_bytes()).hexdigest())
        except (KeyError,ValueError,requests.HTTPError) as e:
            if isinstance(e,requests.HTTPError) and e.response.status_code!=404:
                raise
            print("unavailable",s,repr(e),flush=True)


def acquire(shots,root=ROOT):
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(lambda s:fetch(s,root),shots)):
            if i%25==0:
                print(root,i+1,flush=True)
