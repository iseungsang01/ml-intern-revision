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


def fetch(s):
    path = ROOT/f"{s}.npz"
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
            for k in KEYS:
                prefix = "efm/"+k+"/"
                spec = meta[prefix+".zarray"]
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
            assert meta["efm/time/.zattrs"]["units"].lower()=="s"
            np.savez(path,**data,hashes=json.dumps(hashes))
            path.with_suffix(".sha").write_text(sha256(path.read_bytes()).hexdigest())
        except (KeyError,ValueError,requests.HTTPError) as e:
            if isinstance(e,requests.HTTPError) and e.response.status_code!=404:
                raise
            print("unavailable",s,repr(e),flush=True)


def acquire(shots):
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(fetch,shots)):
            if i%25==0:
                print("EFM",i+1,flush=True)
