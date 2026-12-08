"""Audit the public FAIR MAST shot stores before planning a matched training cohort."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

URL = 'https://s3.echo.stfc.ac.uk/mast/level2/shots/'
SIGNALS = ('spectrometer_visible/filter_spectrometer_bes_voltage','spectrometer_visible/time_bes',
           'charge_exchange/t_i','charge_exchange/time','charge_exchange/major_radius')


def read_json(address):
    with urlopen(address,timeout=12) as response:
        data = response.read()
    return json.loads(data),hashlib.sha256(data).hexdigest()


def inspect(shot, verify_values):
    root = f'{URL}{shot}.zarr/'
    result = dict(shot=shot,arrays={},errors={})
    for name in SIGNALS:
        try:
            meta,digest=read_json(root+name+'/zarr.json')
            attrs=meta.get('attributes',{})
            result['arrays'][name]=dict(shape=meta['shape'],dimensions=meta.get('dimension_names'),
                units=attrs.get('units'),sha256=digest)
        except (OSError,ValueError,KeyError) as exc:
            result['errors'][name]=str(exc)
    if result['errors'] or not verify_values:
        return result
    try:
        import zarr
        store=zarr.storage.FsspecStore.from_url(root.rstrip('/'))
        group=zarr.open_group(store=store,mode='r',use_consolidated=False)
        bes,bes_t,ti,ti_t,radius=(group[name] for name in SIGNALS)
        t=np.asarray(ti_t[:],dtype=np.float64)
        r=np.asarray(radius[:],dtype=np.float64)
        assert t.ndim==r.ndim==1 and np.all(np.diff(t)>0) and np.isfinite(r).any()
        k=int(np.nanargmin(abs(r-1.30)))
        result['radius_m']=float(r[k])
        if abs(r[k]-1.30)>.02:
            result['quality_gate']='target_radius_unavailable'
            return result
        dims=result['arrays'][SIGNALS[2]]['dimensions']
        assert sorted(dims)==['major_radius','time']
        y=np.asarray(ti[:,k] if dims[0]=='time' else ti[k,:],dtype=np.float64)
        assert len(y)==len(t) and result['arrays'][SIGNALS[2]]['units']=='eV'
        tb=np.asarray(bes_t[:],dtype=np.float64)
        assert tb.ndim==1 and np.all(np.diff(tb)>0)
        channels=result['arrays'][SIGNALS[0]]['dimensions']
        assert sorted(channels)==['bes_channel','time_bes']
        selected=np.flatnonzero(np.isfinite(y)&(t>=tb[0])&(t<=tb[-1]))
        if len(selected):
            queries=selected[np.unique(np.linspace(0,len(selected)-1,min(len(selected),24),dtype=int))]
            ix=np.searchsorted(tb,t[queries],side='right')-1
            assert (ix>=0).all() and (tb[ix]<=t[queries]).all()
            v=np.asarray(bes.oindex[:,ix] if channels[0]=='bes_channel' else bes.oindex[ix,:].T)
            result['finite_sampled_bes_queries']=int(np.isfinite(v).any(0).sum())
            result['sampled_queries']=len(ix)
            result['bes_channels']=v.shape[0]
        result['finite_ti_with_bes_time_support']=len(selected)
        result['bes_geometry_arrays']=[k for k in group['spectrometer_visible'].array_keys()
            if ('geometry' in k or 'radius' in k) and 'bes' in k]
        result['quality_gate']='stored_alignment_inspected'
    except Exception as exc:
        result['errors']['values']=f'{type(exc).__name__}: {exc}'
    return result


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(temp,path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shots',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cohort=json.loads(args.shots.read_bytes())
    shots=cohort['shots']
    assert len(shots)==len(set(shots)) and len(shots) in (64,65)
    with ThreadPoolExecutor(max_workers=6) as pool:
        metadata=list(pool.map(lambda shot:inspect(shot,False),shots))
    save(args.out/'metadata.json',dict(cohort=cohort,shots=metadata))
    inspected=[]
    for row in metadata:
        if not row['errors']:
            inspected.append(inspect(row['shot'],True))
            save(args.out/'value_progress.json',inspected)
    usable=[row for row in inspected if row.get('finite_sampled_bes_queries',0)>0 and row.get('bes_geometry_arrays')]
    save(args.out/'report.json',dict(cohort=cohort,metadata_complete=sum(not x['errors'] for x in metadata),
        all_metadata_requests_failed=all(x['errors'] for x in metadata),
        inspected=inspected,geometry_and_data_count=len(usable),
        status='awaiting_causal_provenance' if len(usable)>=30 else 'insufficient_validated_cohort',
        training_started=False))


if __name__=='__main__':
    main()
