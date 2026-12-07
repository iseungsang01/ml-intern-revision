"""A new split/statistics pipeline from hash-qualified cleaned real snapshots."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups_of_shots(shots,gap):
    order=np.argsort(shots);groups=np.empty(len(shots),np.int64)
    groups[order]=np.r_[0,np.cumsum(np.diff(shots[order])>gap)]
    return groups


def split_groups(groups,counts,folds,seed):
    """Balance metadata row counts while keeping complete run groups intact."""
    rng=np.random.default_rng(seed);order=rng.permutation(len(groups))
    order=sorted(order,key=lambda j:-counts[j]);load=np.zeros(folds,np.int64);sizes=np.zeros(folds,np.int64);assignment={}
    cap=int(np.ceil(len(groups)/folds))
    for j in order:
        available=np.flatnonzero(sizes<cap);k=int(available[np.argmin(load[available])])
        assignment[int(groups[j])]=k;load[k]+=counts[j];sizes[k]+=1
    return assignment


class Archive:
    def __init__(self,data_root,config):
        candidates=[data_root/'.b73/grid.npz',data_root/'current/runs/b73/grid.npz']
        path=next((p for p in candidates if p.is_file()),None)
        if path is None:raise FileNotFoundError('Cleaned real grid is absent')
        assert sha(path)==config['grid_sha256'],'Real-grid identity mismatch'
        with np.load(path,allow_pickle=False) as z:
            g={k:z[k] for k in ('shot','fidx','grow','time','ti','fast','off')}
        assert g['fast'].shape==(len(g['time']),13)
        boundaries=np.r_[g['off'][:-1],g['off'][1:]-1]
        assert np.isnan(g['ti'][boundaries]).all()
        assert np.all(g['time'][g['off'][:-1]]==0.) and np.all(g['time'][g['off'][1:]-1]==30.)
        keep=np.ones(len(g['time']),bool);keep[boundaries]=False
        self.gi=np.flatnonzero(keep);self.file=g['fidx'][keep];self.t=g['time'][keep]
        self.y=g['ti'][keep].copy();self.fast=g['fast'][keep].copy()
        assert not np.isinf(self.fast).any(),'Infinite sensor value; no silent replacement'
        self.eligible=np.isfinite(self.y)
        assert self.eligible.any() and np.max(self.y[self.eligible])<=float(config['pins']['CES_TI_SPIKE_CUT_EV'])
        self.file_group=groups_of_shots(g['shot'],config['cluster_shot_gap'])
        self.group=self.file_group[self.file];self.shots=g['shot']
        begin=np.r_[True,self.file[1:]!=self.file[:-1]]
        self.start=np.maximum.accumulate(np.where(begin,np.arange(len(self.file)),0))
        self.dt=np.r_[0.,np.diff(self.t)];self.dt[begin]=0
        assert (self.dt>=0).all() and (self.dt[~begin]>0).all()
        self.horizon=self.t-self.t[self.start]
        groups,counts=np.unique(self.group[self.eligible],return_counts=True)
        ntest=int(np.ceil(len(groups)*config['outer_test_cluster_fraction']))
        assert ntest>=config['minimum_test_clusters']
        self.test_groups=groups[-ntest:];self.dev_groups=groups[:-ntest]
        self.test_q=self.queries(self.test_groups);self.dev_q=self.queries(self.dev_groups)
        assert max(self.shots[np.unique(self.file[self.dev_q])])<min(self.shots[np.unique(self.file[self.test_q])])
        c=np.array([int((self.group[self.dev_q]==k).sum()) for k in self.dev_groups])
        self.inner=split_groups(self.dev_groups,c,config['inner_folds'],config['split_seed'])
        self.grid_sha256=sha(path)

    def queries(self,groups):return np.flatnonzero(self.eligible&np.isin(self.group,groups))

    def stats(self,groups):
        all_rows=np.isin(self.group,groups);q=self.queries(groups)
        assert len(q)>0
        mu=np.nanmean(self.fast[all_rows].astype(np.float64),axis=0)
        sd=np.nanstd(self.fast[all_rows].astype(np.float64),axis=0)
        assert np.isfinite(mu).all() and np.isfinite(sd).all()
        sd=np.maximum(sd,1e-6)
        ym=float(self.y[q].mean());ys=float(self.y[q].std());assert ys>0
        return dict(sensor_mu=mu.tolist(),sensor_sd=sd.tolist(),target_mu=ym,target_sd=ys,
                    train_groups=list(map(int,groups)),train_rows=len(q))

    def support(self,groups):
        q=self.queries(groups);files=np.unique(self.file[q])
        return dict(clusters=len(groups),files=len(files),rows=len(q),
            shot_min=int(self.shots[files].min()),shot_max=int(self.shots[files].max()))


class Cache:
    def __init__(self,a,stats,train_groups,device):
        fast=(a.fast-np.array(stats['sensor_mu']))/np.array(stats['sensor_sd'])
        fast=np.where(np.isnan(fast),0.,fast)
        assert np.isfinite(fast).all()
        x=np.c_[fast,np.log1p(a.dt)].astype(np.float32)
        self.x=torch.from_numpy(x).to(device)
        # Only fitting labels are exposed to the gradient path.
        self.y=torch.zeros(len(x),device=device)
        q=a.queries(train_groups)
        self.y[torch.as_tensor(q,device=device)]=torch.as_tensor(
            (a.y[q]-stats['target_mu'])/stats['target_sd'],dtype=torch.float32,device=device)
        self.start=torch.from_numpy(a.start).to(device);self.device=device

    def windows(self,q):
        q=torch.as_tensor(q,device=self.device,dtype=torch.long)
        start=torch.maximum(self.start[q],q-126);length=q-start+1
        pos=torch.arange(127,device=self.device)[None]
        valid=pos<length[:,None];idx=(start[:,None]+pos).clamp_max(len(self.x)-1)
        x=self.x[idx]*valid[...,None]
        return torch.cat((x,valid[...,None].to(x.dtype)),dim=-1),length


def tree_features(cache,queries,device='cpu'):
    chunks=[]
    for start in range(0,len(queries),512):
        with torch.no_grad():
            x,l=cache.windows(queries[start:start+512]);v=x[...,-1:];z=x[...,:14]
            current=z[torch.arange(len(z),device=z.device),l-1]
            mean=(z*v).sum(1)/l[:,None];var=((z-mean[:,None])**2*v).sum(1)/l[:,None]
            difference=current-z[:,0]
            chunks.append(torch.cat((current,mean,var.sqrt(),difference),1).cpu().numpy())
    return np.concatenate(chunks)
