"""Exact row-aligned raw auxiliary sensors with TRAIN-only normalization."""
import csv
from pathlib import Path
import numpy as np
import torch
import data155 as base

MC=('MC1T03','MC1T16')
POWERS=('NB1B_P','NB1C_P','NB2A_P','NB2B_P','NB2C_P')


def csv_values(path,columns,power=False):
    rows=[];times=[]
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);assert all(k in reader.fieldnames for k in ('time',*columns)),str(path)
        for row in reader:
            times.append(float(row['time']));values=[]
            for key in columns:
                text=row[key].strip();values.append(float(text) if text else (0. if power and key in POWERS else np.nan))
            rows.append(values)
    values=np.asarray(rows,np.float64);assert not np.isinf(values).any(),str(path)
    return np.asarray(times),values


class Archive(base.Archive):
    def __init__(self,data_root,nbi_root,config):
        super().__init__(data_root,config)
        path=next(p for p in [data_root/'.b73/grid.npz',data_root/'current/runs/b73/grid.npz'] if p.exists())
        with np.load(path,allow_pickle=False) as z:names=z['names'];grow=z['grow'][self.gi];offset=z['off']
        self.aux=np.full((len(self.gi),8),np.nan);self.raw_sources={}
        for fid in np.unique(self.file):
            raw=data_root/str(names[fid]);nbi=nbi_root/f's{int(self.shots[fid])}_NBI.csv'
            assert raw.is_file() and nbi.is_file(),'Missing actual CSV'
            t1,mc=csv_values(raw,MC);t2,nb=csv_values(nbi,(*POWERS,'NB1B_V'),power=True)
            assert len(t1)==len(t2)==offset[fid+1]-offset[fid]
            use=self.file==fid;indices=grow[use].astype(np.int64)
            assert np.allclose(t1[indices],self.t[use],atol=1e-6,rtol=0)
            assert np.allclose(t2[indices],self.t[use],atol=1e-6,rtol=0)
            power=nb[:,:5];power[(power<-.1)|(power>5)]=np.nan
            off=np.isfinite(power[:,0])&(power[:,0]<=.1);nb[off,5]=0
            nb[~np.isfinite(power[:,0]),5]=np.nan
            self.aux[use]=np.c_[mc[indices],nb[indices]]
            self.raw_sources[str(int(self.shots[fid]))]=dict(CES_sha256=base.sha(raw),NBI_sha256=base.sha(nbi))
        self.aux_valid=np.isfinite(self.aux)
        self.on=(self.aux[:,2:7]>.1)&self.aux_valid[:,2:7]

    def stats(self,groups):
        result=super().stats(groups);use=np.isin(self.group,groups);v=self.aux[use]
        mean=np.nanmean(v,axis=0);sd=np.nanstd(v,axis=0)
        assert np.isfinite(mean).all() and np.isfinite(sd).all()
        for j in range(2):
            good=use&self.aux_valid[:,j]
            assert good.sum()>=100 and len(np.unique(self.file[good]))>=2 and sd[j]>1e-8,'Mirnov unavailable'
        result.update(aux_mu=mean.tolist(),aux_sd=np.maximum(sd,1e-6).tolist())
        return result


class Cache(base.Cache):
    def __init__(self,a,stats,train_groups,device):
        super().__init__(a,stats,train_groups,device)
        values=(a.aux-np.array(stats['aux_mu']))/np.array(stats['aux_sd']);values=np.where(a.aux_valid,values,0.)
        extra=np.c_[values[:,:2],a.aux_valid[:,:2],values[:,2:],a.aux_valid[:,2:],a.on].astype(np.float32)
        assert extra.shape[1]==21 and np.isfinite(extra).all()
        self.extra=torch.from_numpy(extra).to(device)

    def windows(self,q):
        x,l=super().windows(q);q=torch.as_tensor(q,device=self.device,dtype=torch.long)
        start=torch.maximum(self.start[q],q-126);pos=torch.arange(127,device=self.device)[None]
        valid=pos<l[:,None];idx=(start[:,None]+pos).clamp_max(len(self.x)-1)
        return torch.cat((x,self.extra[idx]*valid[...,None]),dim=-1),l
