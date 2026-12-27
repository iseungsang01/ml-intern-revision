"""Download ACT spectral measurements on Elice for the fixed B207 cohort."""
import json
import shutil
import time
import itertools
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import requests
import numcodecs
import numpy as np
import b207
import b208

ROOT = Path('spectra211')
NAMES = ('ss_spectra','ss_bgspec','ss_cxspec','ss_fits')


def shot(s):
    dst = ROOT/f'{s}.npz'
    if dst.exists():
        return
    if shutil.disk_usage(ROOT).free < 16*2**30:
        raise SystemExit('storage limit')
    url = f'https://s3.echo.stfc.ac.uk/mast/level1/shots/{s}.zarr/'
    hashes = {}
    with requests.Session() as client:
        def get(key):
            for i in range(4):
                try:
                    r = client.get(url+key,timeout=(10,40))
                    r.raise_for_status()
                    hashes[key] = sha256(r.content).hexdigest()
                    return r.content
                except requests.RequestException as e:
                    print('retry',s,key,i,str(e)[:100])
                    if getattr(e.response,'status_code',0)==404 or i==3:
                        raise
                    time.sleep(2**i)
        try:
            meta = json.loads(get('.zmetadata'))['metadata']
            audit = sorted(k for k in meta if any(a in k.lower() for a in
                           ('fida','wavelength','dispersion','instrument_function','line_spread')))
            print('metadata',s,audit[:20])
            def read(name,k=None):
                pre = 'act/'+name+'/'
                a = meta[pre+'.zarray']
                sh,ch = a['shape'],a['chunks']
                if k is not None:
                    assert meta[pre+'.zattrs']['_ARRAY_DIMENSIONS']==['time','majorradius','pixels']
                    assert sh==[len(t),len(rad),60]
                select = [range((n+c-1)//c) for n,c in zip(sh,ch)]
                if k is not None:
                    select[1] = [k//ch[1]]
                data = np.empty(sh,dtype=a['dtype'])
                for idx in itertools.product(*select):
                    buf = get(pre+a.get('dimension_separator','.').join(map(str,idx)))
                    if a['compressor']:
                        buf = numcodecs.get_codec(a['compressor']).decode(buf)
                    for f in reversed(a.get('filters') or []):
                        buf = numcodecs.get_codec(f).decode(buf)
                    val = np.frombuffer(buf,dtype=data.dtype).reshape(ch,order=a['order'])
                    sl = tuple(slice(j*c,min(n,(j+1)*c)) for n,c,j in zip(sh,ch,idx))
                    data[sl] = val[tuple(slice(b.stop-b.start) for b in sl)]
                return data if k is None else data[ix,k,:].astype(float)
            t,rad,pix = [read(n) for n in ('time','majorradius','pixels')]
            assert len(pix)==60 and np.isfinite(pix).all() and len(set(pix))==60
            act = Path('mast/act')/f'{s}.npz'
            if not act.exists():
                act = Path('recover204')/f'{s}.npz'
            with np.load(act) as z:
                assert np.array_equal(z['act_time'],t,equal_nan=True)
                assert np.array_equal(z['act_majorradius'],rad,equal_nan=True)
            k = int(np.nanargmin(abs(rad.astype(float)-1.30)))
            assert abs(float(rad[k])-1.30)<=.02
            ix = np.flatnonzero(np.isin(t.astype(float),SHOTS[s][3]))
            assert np.array_equal(t[ix].astype(float),SHOTS[s][3])
            arrays = {n:read(n,k) for n in NAMES}
            total,bg,active,fit = arrays.values()
            obs = total-bg
            good = np.isfinite(obs).all(1)&(obs.sum(1)>0)
            tmp = ROOT/f'{s}.tmp.npz'
            np.savez_compressed(tmp,time=t[ix],pixels=pix,radius=rad[k],**arrays)
            tmp.replace(dst)
            print('done',s,len(ix),int(good.sum()),'pop',np.median((obs>0).sum(1)),
                  'active_gap',np.nanmedian(abs(obs-active)),'fit_gap',np.nanmedian(abs(obs-fit)))
        except Exception as e:
            print('failed',s,repr(e))
        finally:
            (ROOT/f'{s}-{time.time_ns()}.json').write_text(json.dumps(hashes))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    SHOTS,h = b207.cohort()
    assert h==b208.DIGEST
    groups = [[s for s,r in SHOTS.items() if r[0]==c] for c in ('M8','M9')]
    order = [30471]+[s for pair in itertools.zip_longest(*groups) for s in pair if s and s!=30471]
    assert len(set(order))==len(order)==890
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(shot,order))
    print('complete',len(list(ROOT.glob('*.npz'))))
