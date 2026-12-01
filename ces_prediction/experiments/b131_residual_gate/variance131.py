"""Isolated GPU-qualified GP work; exits before CPU-only OOF tree fitting."""
import common131 as C
import gp131 as GP
import numpy as np
def main():
    C.env();assert C.load(C.OUT/'started.json')['sources']==C.sources()
    assert not (C.OUT/'variance_started.json').exists(),'No blind GP stage retry'
    C.save(C.OUT/'variance_started.json',{'sources':C.sources(),'started':C.time.time()})
    ctx=C.SF.Ctx();R=ctx.R;G=C.SF.K.grid_lean(('time','ti','seg','off','fidx'))
    manifests={u:C.manifest(u) for u in C.UNITS}
    relevant=np.isin(R['fidx'],np.unique(np.concatenate([m['train']+m['val'] for m in manifests.values()])))
    subsets={r:np.flatnonzero(relevant&ctx.S['S_F' if r=='S' else 'common_F']) for r in C.RULES}
    uq=subsets['D10'];nb,count=GP.neighbors(R,G,uq,'D10')
    pos=np.flatnonzero((count==16)&np.isin(R['fidx'][uq],manifests[C.UNITS[0]]['train']))[:512]
    vv=G['ti'][nb[pos]];pos=pos[vv.std(1)>0];assert len(pos)>=32
    cpu_mean,_,_=GP.solve_batch(G['time'][nb[pos]],G['ti'][nb[pos]],G['time'][R['gi'][uq[pos]]],'cpu')
    assert np.allclose(cpu_mean,C.SF.K.load_inputs('D10')['G'][uq[pos]],atol=1e-6,rtol=0),'Scalar baseline qualification failed'
    qual=GP.qualify(G['time'][nb[pos]],G['ti'][nb[pos]],G['time'][R['gi'][uq[pos]]])
    C.save(C.OUT/'GPU_qualification.json',qual);C.progress('backend_qualified',**qual)
    records={};inputs={}
    for rule in C.RULES:
        records[rule]=GP.build(R,G,subsets[rule],rule,qual['selected'])
        inputs[f'data/.b75/inputs/{rule}.npz']=C.sha(C.ROOT/f'data/.b75/inputs/{rule}.npz')
        C.progress('variance_complete',rule=rule,device=qual['selected'],rows=records[rule]['rows'])
    C.save(C.OUT/'variance_complete.json',{'sources':C.sources(),'variances':records,'qualification':qual,'inputs':inputs})
if __name__=='__main__':main()
