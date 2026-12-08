"""Read the fixed FAIR MAST Zarr v3 numeric format with the local stdlib."""
from compression import zstd
from functools import lru_cache
from itertools import product
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import preflight167 as original


class PublishedArray:
    def __init__(self, url):
        self.url = url
        meta, self.meta_hash = original.read_json(url+'/zarr.json')
        assert meta['zarr_format']==3 and meta['data_type']=='float64'
        assert meta['chunk_grid']['name']=='regular'
        assert meta['chunk_key_encoding']=={'name':'default','configuration':{'separator':'/'}}
        assert meta['codecs'][0]=={'name':'bytes','configuration':{'endian':'little'}}
        assert len(meta['codecs'])==2 and meta['codecs'][1]['name']=='zstd'
        assert meta['fill_value']=='NaN'
        self.shape=tuple(meta['shape'])
        self.size=tuple(meta['chunk_grid']['configuration']['chunk_shape'])
        self.dims=meta['dimension_names']
        self.units=meta.get('attributes',{}).get('units')
        self.chunk=lru_cache(maxsize=8)(self.chunk)

    def chunk(self, key):
        address=self.url+'/c/'+'/'.join(map(str,key))
        with urlopen(address,timeout=15) as response:
            raw=zstd.decompress(response.read())
        values=np.frombuffer(raw,dtype='<f8')
        end_shape=tuple(min(size,length-index*size) for index,size,length in zip(key,self.size,self.shape))
        if values.size==np.prod(self.size):
            return values.reshape(self.size)
        assert values.size==np.prod(end_shape)
        return values.reshape(end_shape)

    def read(self):
        values=np.empty(self.shape,dtype=np.float64)
        chunks=[range((n+s-1)//s) for n,s in zip(self.shape,self.size)]
        for key in product(*chunks):
            block=self.chunk(key)
            ranges=tuple(slice(k*s,min((k+1)*s,n)) for k,s,n in zip(key,self.size,self.shape))
            used=tuple(slice(0,x.stop-x.start) for x in ranges)
            values[ranges]=block[used]
        return values

    def at(self, index):
        key,residue=zip(*(divmod(int(i),n) for i,n in zip(index,self.size)))
        return self.chunk(key)[residue]


def inspect(shot, verify_values):
    if not verify_values:
        return probe_metadata(shot, False)
    result=dict(shot=shot,errors={})
    root=f'{original.URL}{shot}.zarr/'
    try:
        bes,bes_time,ti,ti_time,radius=(PublishedArray(root+name) for name in original.SIGNALS)
        assert bes.dims==['bes_channel','time_bes'] and bes.shape[0]>=2
        assert radius.units=='m' and ti.units=='eV' and ti_time.units==bes_time.units=='s'
        r=radius.read()
        k=int(np.nanargmin(abs(r-1.30)))
        result['radius_m']=float(r[k])
        if abs(r[k]-1.30)>.02:
            result['quality_gate']='target_radius_unavailable'
            return result
        tx=ti_time.read()
        assert sorted(ti.dims)==['major_radius','time']
        values=ti.read()
        y=values[k,:] if ti.dims[0]=='major_radius' else values[:,k]
        tb=bes_time.read()
        assert len(tb)==bes.shape[1] and len(tx)==len(y)
        assert np.all(np.diff(tx)>0) and np.all(np.diff(tb)>0)
        selected=np.flatnonzero(np.isfinite(y)&(tx>=tb[0])&(tx<=tb[-1]))
        result['finite_ti_with_bes_time_support']=len(selected)
        if len(selected):
            q=selected[np.unique(np.linspace(0,len(selected)-1,min(len(selected),24),dtype=int))]
            ix=np.searchsorted(tb,tx[q],side='right')-1
            assert np.all(tb[ix]<=tx[q])
            v=np.array([[bes.at((channel,i)) for i in ix] for channel in range(2)])
            result['finite_sampled_bes_queries']=int(np.isfinite(v).any(0).sum())
            result['sampled_queries']=len(q)
        result['probe_channels']=[0,1]
        meta,digest=original.read_json(root+'spectrometer_visible/zarr.json')
        consolidated=meta.get('consolidated_metadata') or {}
        result['bes_geometry_arrays']=[k for k in consolidated.get('metadata',{})
                                      if 'bes' in k and ('geometry' in k or 'radius' in k)]
        result['visible_group_sha256']=digest
        result['array_metadata_sha256']=[item.meta_hash for item in (bes,bes_time,ti,ti_time,radius)]
        result['quality_gate']='stored_alignment_inspected'
    except (OSError,ValueError,AssertionError,KeyError,TypeError,HTTPError,zstd.ZstdError) as exc:
        result['errors']['values']=f'{type(exc).__name__}: {exc}'
    return result


if __name__=='__main__':
    probe_metadata=original.inspect
    save_original=original.save
    def save(path,value):
        if path.name=='report.json':
            example=value['cohort']['documentation_probe_only']
            usable=[row for row in value['inspected'] if row['shot']!=example
                    and row.get('finite_sampled_bes_queries',0)>0 and row.get('bes_geometry_arrays')]
            value['geometry_and_data_count']=len(usable)
            value['status']='awaiting_causal_provenance' if len(usable)>=30 else 'insufficient_validated_cohort'
        save_original(path,value)
    original.save=save
    original.inspect=inspect
    original.main()
