"""Frozen neural average and exact local GP reference; no model fitting."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,ast,bisect,hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def gp_function(path):
    tree=ast.parse(Path(path).read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('LS','NOISE','GRID') for t in n.targets):nodes.append(n)
        if isinstance(n,ast.FunctionDef) and n.name=='solve_batch':nodes.append(n)
    assert len(nodes)==4
    scope={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope['solve_batch'],scope['GRID']


def scalar_gp(t,v,q,grid):
    mean=v.mean();scale=v.std()
    if len(v)<2 or scale==0:return float(mean)
    y=(v-mean)/scale;best=None
    for ls,noise in grid:
        d=np.sqrt(3)*np.abs(t[:,None]-t[None,:])/ls
        mat=(1+d)*np.exp(-d)+(noise+1e-8)*np.eye(len(v))
        chol=np.linalg.cholesky(mat);alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,y))
        score=-.5*y@alpha-np.log(np.diag(chol)).sum()-.5*len(v)*np.log(2*np.pi)
        distance=np.sqrt(3)*np.abs(t-q)/ls;k=(1+distance)*np.exp(-distance)
        if best is None or score>best[0]:best=(score,float(mean+scale*k@alpha))
    return best[1]


def gp_reference(a,q,delay,solve,grid,out):
    neighbors=np.full((len(q),16),-1,np.int64);count=np.zeros(len(q),np.int64)
    for fid in np.unique(a.file[q]):
        positions=np.flatnonzero(a.file[q]==fid);sources=np.flatnonzero((a.file==fid)&np.isfinite(a.y));times=a.t[sources]
        limits=np.minimum(a.t[q[positions]]-delay+.003,a.t[q[positions]]-1e-9)
        ends=np.searchsorted(times,limits,side='right');count[positions]=np.minimum(ends,16)
        for j in range(16):
            keep=ends>j;neighbors[positions[keep],j]=sources[ends[keep]-1-j]
        for p in positions[::max(1,len(positions)//10)]:
            stop=bisect.bisect_right(times.tolist(),min(a.t[q[p]]-delay+.003,a.t[q[p]]-1e-9))
            assert neighbors[p,:count[p]].tolist()==sources[max(0,stop-16):stop][::-1].tolist()
    pred=np.full(len(q),np.nan);checks=[]
    for size in np.unique(count):
        if size==0:continue
        ids=np.flatnonzero(count==size)
        for offset in range(0,len(ids),256):
            ix=ids[offset:offset+256];src=neighbors[ix,:size];t=a.t[src];v=a.y[src];query=a.t[q[ix]]
            assert (src<q[ix,None]).all() and (a.file[src]==a.file[q[ix,None]]).all()
            assert (t<=query[:,None]-delay+.003+1e-12).all()
            pred[ix]=v.mean(1);active=(size>=2)&(v.std(1)>0)
            if np.any(active):pred[ix[active]]=solve(t[active],v[active],query[active],'cpu')[0]
        for i in ids[np.linspace(0,len(ids)-1,min(3,len(ids)),dtype=int)]:
            src=neighbors[i,:size];expected=scalar_gp(a.t[src],a.y[src],a.t[q[i]],grid)
            assert np.isclose(pred[i],expected,atol=1e-6,rtol=1e-9)
            checks.append(float(abs(pred[i]-expected)))
    assert np.isfinite(pred[count>0]).all()
    np.savez(out/('GP_'+str(int(delay*1000))+'.npz'),prediction=pred,count=count,neighbors=neighbors)
    return pred,dict(applicable_rows=int((count>0).sum()),excluded_startup_rows=int((count==0).sum()),
        scalar_replay_max_eV=max(checks),strictly_past_sources=True)


def comparison(y,group,left,right,seed):
    use=np.isfinite(left)&np.isfinite(right);y=y[use];g=group[use]
    assert use.any();groups,inv=np.unique(g,return_inverse=True);n=np.bincount(inv)
    error=np.column_stack((left[use]-y,right[use]-y));sse=np.zeros((len(groups),2));np.add.at(sse,inv,error**2)
    other=np.column_stack([np.bincount(inv,weights=error[:,j]**2) for j in range(2)])
    assert np.allclose(sse,other,rtol=1e-12,atol=1e-5)
    w=np.random.default_rng(seed).multinomial(len(groups),np.full(len(groups),1/len(groups)),20000)
    draw=w@sse/(w@n)[:,None];point=sse.sum(0)/n.sum();lo,hi=np.quantile(100*(draw[:,0]/draw[:,1]-1),[.025,.975])
    removed=sse.sum(0)[None,:]-sse;loco=100*(removed[:,0]/removed[:,1]-1)
    return dict(rows=len(y),groups=len(groups),MSE_change_percent=float(100*(point[0]/point[1]-1)),ci95=[float(lo),float(hi)],
        excludes_zero=bool(hi<0 or lo>0),candidate_RMSE_eV=float(np.sqrt(point[0])),reference_RMSE_eV=float(np.sqrt(point[1])),
        candidate_RMSE_ci95=list(map(float,np.sqrt(np.quantile(draw[:,0],[.025,.975])))),
        reference_RMSE_ci95=list(map(float,np.sqrt(np.quantile(draw[:,1],[.025,.975])))),
        candidate_MAE_eV=float(np.abs(error[:,0]).mean()),candidate_bias_eV=float(error[:,0].mean()),
        group_equal_MSE_change_percent=float(100*(np.mean(sse[:,0]/n)/np.mean(sse[:,1]/n)-1)),
        leave_one_group_out_range_percent=[float(loco.min()),float(loco.max())])


def run(args):
    m=load(args.source_root/'reference_manifest.json');assert m['commit']==args.commit
    for rel,h in m['sha256'].items():assert sha(args.source_root/rel)==h
    checks=load(args.base/'checks.json');base=load(args.base/'report.json')
    assert checks['all_pass'] and checks['report_sha256']==sha(args.base/'report.json')
    for rel,h in load(args.base/'started.json')['sources'].items():assert sha(args.frozen_package.parents[2]/rel)==h
    assert sha(args.base/'TEST_predictions.npz')==base['prediction_sha256']
    assert sha(args.base/'TEST_support.npz')==base['support_sha256']
    sys.path.insert(0,str(args.frozen_package));import data155 as D
    from threadpoolctl import threadpool_limits
    cfg=load(args.frozen_package/'config.json')
    for key in list(os.environ):
        if key.startswith('CES_'):del os.environ[key]
    os.environ.update(cfg['pins']);args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        a=D.Archive(args.data_root,cfg);q=a.test_q
        with np.load(args.base/'TEST_support.npz') as z:s={k:z[k] for k in z.files}
        assert np.array_equal(s['gi'],a.gi[q]) and np.array_equal(s['truth'],a.y[q])
        with np.load(args.base/'TEST_predictions.npz') as z:pred={k:z[k].copy() for k in z.files}
        mix=(pred['TCN']+pred['LSTM'])/2
        assert np.array_equal(mix,(np.mean([pred['TCN_s'+str(v)] for v in cfg['seeds']],axis=0)+np.mean([pred['LSTM_s'+str(v)] for v in cfg['seeds']],axis=0))/2)
        fusion={key:comparison(a.y[q],a.group[q],mix,pred[key],[158,number]) for number,key in enumerate(('TCN','LSTM','fixed_TCN_Mixer','TCN_BES'))}
        solve,grid=gp_function(args.source_root/'ces_prediction/experiments/b131_residual_gate/gp131.py');gp={};proof={};stats={}
        for delay in (.010,.650):
            key=str(int(delay*1000));save(args.out/'status.json',dict(phase='causal_GP',delay_ms=int(delay*1000),updated_utc=time.time()))
            gp[key],proof[key]=gp_reference(a,q,delay,solve,grid,args.out)
            stats[key]=comparison(a.y[q],a.group[q],pred['TCN'],gp[key],[158,int(delay*1000)])
        selected=[];used_shots=set();used_groups=set()
        for distinct in (True,False):
            for delay in ('10','650'):
                candidates=[]
                for fid in np.unique(a.file[q]):
                    use=(a.file[q]==fid)&np.isfinite(gp[delay]);ids=np.flatnonzero(use)
                    if len(ids)<100 or a.t[q[ids[-1]]]-a.t[q[ids[0]]]<2:continue
                    e1=float(np.mean((pred['TCN'][use]-a.y[q[use]])**2));e2=float(np.mean((gp[delay][use]-a.y[q[use]])**2))
                    if e1<e2:candidates.append((1-e1/e2,int(a.shots[fid]),int(fid),e1,e2,len(ids)))
                for skill,shot,fid,e1,e2,n in sorted(candidates,key=lambda v:(-v[0],v[1])):
                    group=int(a.file_group[fid])
                    if shot in used_shots or (distinct and group in used_groups):continue
                    use=a.file[q]==fid
                    path=args.out/('case_'+str(len(selected)+1)+'.npz')
                    np.savez(path,time=a.t[q[use]],truth=a.y[q[use]],TCN=pred['TCN'][use],GP10=gp['10'][use],GP650=gp['650'][use])
                    selected.append(dict(shot=shot,group=group,selected_delay_ms=int(delay),paired_rows=n,TCN_MSE_eV2=e1,GP_MSE_eV2=e2,
                        selected_MSE_change_percent=float(100*(e1/e2-1)),array=path.name,array_sha256=sha(path)))
                    used_shots.add(shot);used_groups.add(group)
                    if len(selected)==2:break
                if len(selected)==2:break
            if len(selected)==2:break
        report=dict(batch='B158',source_manifest=m,base_report_sha256=sha(args.base/'report.json'),
            support_sha256=base['support_sha256'],fusion_TCN_LSTM=fusion,causal_GP_references=stats,
            selected_examples=selected,GP_condition='Past processed CES supplied at stated delay; neural estimators receive no current-shot CES',
            selection_scope='Outcome-selected illustrative shots; aggregate comparisons remain primary',
            legacy_V1_V4={k:'Not rerun or pooled' for k in ('V1','V2','V3','V4')})
        save(args.out/'report.json',report);save(args.out/'checks.json',dict(all_pass=True,report_sha256=sha(args.out/'report.json'),
            equal_weight_seed_means=True,identical_support=True,GP=proof,independent_group_sums=True))
        from plot158 import plot
        plot(args.out,report)
        save(args.out/'status.json',dict(phase='verified_complete',updated_utc=time.time(),report_sha256=sha(args.out/'report.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-root','base','frozen-package','data-root','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True);args=p.parse_args()
    try:run(args)
    except BaseException:
        save(args.out/'failure.json',dict(time=time.time(),traceback=traceback.format_exc()));save(args.out/'status.json',dict(phase='FAILED'));raise
