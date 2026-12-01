"""Batched float64 exact local GP mean and uncalibrated latent variance."""
import os,time,subprocess
import common131 as C
import numpy as np
LS=(.005,.01,.02,.04,.08);NOISE=(1e-4,1e-3,1e-2,1e-1);GRID=[(l,n) for l in LS for n in NOISE]
def neighbors(R,G,U,rule):
    import common75 as K
    out=np.full((len(U),16),-1,dtype='int64');counts=np.zeros(len(U),dtype='int64')
    for fid in np.unique(R['fidx'][U]):
        p=np.flatnonzero(R['fidx'][U]==fid);r=R['grow'][U[p]].astype('int64');a,b=G['off'][fid:fid+2]
        tm=G['time'][a:b];ti=G['ti'][a:b];seg=G['seg'][a:b];obs=np.flatnonzero(np.isfinite(ti))
        lim,_=K.limit_stamps(tm,seg,r,rule);end=np.searchsorted(tm[obs],lim+K.TOL,side='right')
        first=np.maximum.accumulate(np.where(np.r_[True,seg[1:]!=seg[:-1]],np.arange(len(tm)),0))
        start=np.searchsorted(obs,first[r],side='left');n=np.minimum(np.maximum(end-start,0),16);counts[p]=n
        for j in range(16):
            keep=n>j;out[p[keep],j]=a+obs[end[keep]-1-j]
    assert (counts>0).all(),'No visible GP history on eligible rows'
    q=R['gi'][U]
    for j in range(16):
        m=out[:,j]>=0;nb=out[m,j]
        assert (nb<q[m]).all() and np.array_equal(G['fidx'][nb],G['fidx'][q[m]]) and np.array_equal(G['seg'][nb],G['seg'][q[m]])
    return out,counts
def solve_batch(t,v,q,device):
    mu=v.mean(1);sd=v.std(1);n=v.shape[1]
    assert (sd>0).all() and n>=2
    y=(v-mu[:,None])/sd[:,None];d=np.abs(t[:,:,None]-t[:,None,:]);ds=np.abs(t-q[:,None])
    mats=[];stars=[]
    for ls,noise in GRID:
        x=(np.sqrt(3.)/ls)*d;xs=(np.sqrt(3.)/ls)*ds
        mats.append((1+x)*np.exp(-x)+(noise+1e-8)*np.eye(n));stars.append((1+xs)*np.exp(-xs))
    A=np.stack(mats,axis=1);ks=np.stack(stars,axis=1);ys=np.broadcast_to(y[:,None,:,None],(len(y),20,n,1)).copy()
    if device=='cuda':
        import torch
        at=torch.from_numpy(A).to('cuda');yt=torch.from_numpy(ys).to('cuda');kt=torch.from_numpy(ks).to('cuda')
        L=torch.linalg.cholesky(at);alpha=torch.cholesky_solve(yt,L)[...,0]
        lml=-.5*(yt[...,0]*alpha).sum(-1)-torch.log(torch.diagonal(L,dim1=-2,dim2=-1)).sum(-1)-.5*n*np.log(2*np.pi)
        choice=lml.argmax(1);ix=torch.arange(len(y),device='cuda');k=kt[ix,choice];selL=L[ix,choice]
        w=torch.cholesky_solve(k[...,None],selL)[...,0]
        normalized=(k*alpha[ix,choice]).sum(1);unit=1-(k*w).sum(1)
        normalized=normalized.cpu().numpy();unit=unit.cpu().numpy();choice=choice.cpu().numpy()
    else:
        L=np.linalg.cholesky(A);alpha=np.linalg.solve(np.swapaxes(L,-1,-2),np.linalg.solve(L,ys))[...,0]
        lml=-.5*(ys[...,0]*alpha).sum(-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)-.5*n*np.log(2*np.pi)
        choice=np.argmax(lml,axis=1);ix=np.arange(len(y));k=ks[ix,choice];sel=L[ix,choice]
        w=np.linalg.solve(np.swapaxes(sel,-1,-2),np.linalg.solve(sel,k[...,None]))[...,0]
        normalized=(k*alpha[ix,choice]).sum(1);unit=1-(k*w).sum(1)
    assert unit.min()>=-1e-8 and unit.max()<=1+1e-8 and np.isfinite(normalized).all()
    return mu+sd*normalized,np.maximum(unit,0)*sd**2,choice
def qualify(t,v,q):
    # Source modules hide CUDA on import; enable only the author-authorized device before importing torch.
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch
    cpu=solve_batch(t,v,q,'cpu');result={'cpu_rows':len(t),'dtype':'float64','GPU_available':torch.cuda.is_available(),'selected':'cpu',
        'torch_version':torch.__version__,'CUDA_runtime':torch.version.cuda}
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
    other=[int(x.strip()) for x in apps.stdout.splitlines() if x.strip().isdigit() and int(x.strip())!=os.getpid()]
    result['other_compute_pids']=other
    result['resource_query_returncode']=apps.returncode
    if not torch.cuda.is_available() or other or apps.returncode!=0:return result
    result['device_name']=torch.cuda.get_device_name(0)
    gpu=solve_batch(t,v,q,'cuda');torch.cuda.synchronize()
    assert np.array_equal(cpu[2],gpu[2]),'GPU qualification parameter-selection mismatch'
    assert np.allclose(cpu[0],gpu[0],atol=1e-6,rtol=1e-10),'GPU qualification mean mismatch'
    assert np.allclose(cpu[1],gpu[1],atol=1e-6,rtol=1e-8),'GPU qualification variance mismatch'
    times={}
    for dev in ('cpu','cuda'):
        values=[]
        for _ in range(3):
            start=time.perf_counter();solve_batch(t,v,q,dev)
            if dev=='cuda':torch.cuda.synchronize()
            values.append(time.perf_counter()-start)
        times[dev]=float(np.median(values))
    ratio=times['cpu']/times['cuda'];result.update(times_seconds=times,speedup=ratio,numerical_checks=True,
        max_mean_difference_eV=float(np.max(np.abs(cpu[0]-gpu[0]))),max_variance_difference_eV2=float(np.max(np.abs(cpu[1]-gpu[1]))))
    result['selected']='cuda' if ratio>=1.05 else 'cpu';return result
def build(R,G,U,rule,device=None):
    I=C.SF.K.load_inputs(rule);nb,n=neighbors(R,G,U,rule);pred=np.empty(len(U));var=np.zeros(len(U));dispersion=np.zeros(len(U));choice=np.full(len(U),-1,dtype='int64')
    qualification=None;done=0;reported=0
    for size in np.unique(n):
        positions=np.flatnonzero(n==size)
        for start in range(0,len(positions),512):
            p=positions[start:start+512];nn=nb[p,:size];t=G['time'][nn];v=G['ti'][nn];q=G['time'][R['gi'][U[p]]]
            active=(v.std(1)>0)&(size>=2);pred[p]=v.mean(1)
            dispersion[p]=v.var(1)
            if active.any():
                if device is None and size==16:
                    qualification=qualify(t[active],v[active],q[active]);device=qualification['selected']
                pp,vv,cc=solve_batch(t[active],v[active],q[active],device or 'cpu')
                pred[p[active]]=pp;var[p[active]]=vv;choice[p[active]]=cc
            done+=len(p)
            if done-reported>=8192:
                C.progress('GP_variance',rule=rule,done=done,total=len(U),device=device or 'cpu');reported=done
    expected=I['G'][U];assert np.isfinite(expected).all()
    maximum=float(np.max(np.abs(pred-expected)));assert maximum<=1e-6,('Original GP replay failed',rule,maximum)
    C.OUT.mkdir(exist_ok=True);path=C.OUT/f'variance_{rule}.npz'
    np.savez_compressed(path,U=U,nbr=nb,count=n,prediction=pred,variance=var,dispersion=dispersion,choice=choice,age=I['age'][U])
    return {'path':path.relative_to(C.ROOT).as_posix(),'sha256':C.sha(path),'max_mean_difference_eV':maximum,
            'qualification':qualification,'device':device or 'cpu','rows':len(U)}
