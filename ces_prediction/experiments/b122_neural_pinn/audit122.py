"""CPU analytic neural replay, common-row statistics and conditional VAL intervals."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import torch
import common122 as C
import data122 as D
from models122 import numpy_curve


def interval(ea,eb,cluster,seed):
    groups,inv=np.unique(cluster,return_inverse=True)
    counts=np.bincount(inv);sa=np.bincount(inv,weights=ea);sb=np.bincount(inv,weights=eb)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(40):
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=500)
        draws.extend((100*((w@sa)/(w@sb)-1)).tolist())
    lo,hi=np.quantile(draws,[.025,.975])
    return {'MSE_change_percent':float(100*(ea.mean()/eb.mean()-1)),
        'ci95':[float(lo),float(hi)],'excludes_zero':bool(hi<0 or lo>0),
        'clusters':len(groups),'draws':20000,'fixed_fit_VAL_conditional':True}


def main():
    torch.set_num_threads(2);sources=C.sources();reports={};all_files={}
    for ui,unit in enumerate(C.UNITS):
        data,meta=D.build(unit);v=data['val'];by_kind={};errors={};truth=None;clusters=None
        assert (v['source_gi']<v['gi']).all() and (v['mid_gi']<=v['gi']).all()
        for kind in C.KINDS:
            folder=C.folder(unit,kind);done=C.read(folder/'complete.json');cfg=C.read(folder/'config.json')
            assert done['all_pass'] and done['sources']==cfg['sources']==sources
            assert cfg['data']==meta
            for name,h in done['files'].items():assert C.sha(folder/name)==h
            hist=C.read(folder/'history.json');latest=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
            assert latest['history']==hist and latest['validated'] and latest['next_epoch']==len(hist)+1
            assert latest['sources']==sources and all(k in latest for k in ('optimizer','scheduler','rng_cpu','rng_cuda','rng_numpy','rng_python'))
            best=int(np.argmin([h['mean_val_mse_eV2'] for h in hist]))
            assert done['best_epoch']==best+1 and done['best_val_mse']==hist[best]['mean_val_mse_eV2']
            significant,last,low=float('inf'),0,0
            for i,h in enumerate(hist,1):
                assert h['epoch']==i and np.isclose(np.mean(h['val_mse_by_rule_eV2']),h['mean_val_mse_eV2'])
                if h['mean_val_mse_eV2']<significant*.999:significant,last=h['mean_val_mse_eV2'],i
                low=low+1 if h['lr_used']<=1e-5 else 0
                assert h['low_lr_streak']==low and h['last_significant_epoch']==last
            expected=len(hist)>=100 and low>=10 and len(hist)-last>=20
            assert done['converged']==(expected and done['stop']=='registered_statistical_stop')
            weights={k:x.numpy() for k,x in torch.load(folder/'best.pt',map_location='cpu',weights_only=True).items()}
            saved=dict(np.load(folder/'validation.npz',allow_pickle=False))
            for name in ('truth','rule','row_idx','cluster','gp_fair','gi','source_gi','mid_gi'):
                assert np.array_equal(saved[name],v[name]),(unit,kind,name)
            prediction=[];maximum=0.;residual_sums=0.;rate_active=0;colloc_count=0
            for start in range(0,len(v['truth']),8192):
                sl=slice(start,start+8192)
                p,d=numpy_curve(weights,v['context'][sl],v['tau'][sl,0:1],v['anchor'][sl],kind in ('positive','combined'))
                p=p[:,0]*1000.;prediction.extend(p.tolist())
                maximum=max(maximum,float(np.max(np.abs(p-saved['prediction'][sl]))))
                assert np.allclose(p,saved['prediction'][sl],atol=.05,rtol=1e-4),(unit,kind,'independent forward')
                for j in (0,1):
                    value,der=numpy_curve(weights,v['context'][sl],v['tau'][sl,j:j+1],v['anchor'][sl],kind in ('positive','combined'))
                    force=v['forcing'][sl,j]
                    q=weights['force'][0]+weights['force'][1]*force[:,0]+weights['force'][2]*force[:,1]
                    if kind in ('heating','combined'):q=q+np.logaddexp(0,weights['raw_heating'])*force[:,2]
                    residual=der[:,0]+(np.logaddexp(0,weights['raw_decay'])+.001)*value[:,0]-q
                    residual_sums+=float(np.sum(residual**2));rate_active+=int((np.abs(der)>meta['slope_bound_keV_per_s']).sum());colloc_count+=len(q)
            prediction=np.asarray(prediction);err=(saved['prediction'].astype('float64')-v['truth'])**2
            rule_errors=np.stack([err[v['rule']==r] for r in range(7)])
            for r in range(7):
                take=v['rule']==r
                assert np.array_equal(v['row_idx'][take],v['row_idx'][v['rule']==0])
                assert np.isclose(rule_errors[r].mean(),hist[best]['val_mse_by_rule_eV2'][r],rtol=1e-8,atol=.01)
            errors[kind]=rule_errors.mean(0)
            if truth is None:
                truth=v['truth'][v['rule']==0];clusters=v['cluster'][v['rule']==0]
                errors['GP_fair']=np.stack([((v['gp_fair'][v['rule']==r]-v['truth'][v['rule']==r])**2) for r in range(7)]).mean(0)
            by_kind[kind]={'converged':done['converged'],'epochs':done['epochs'],'best_epoch':done['best_epoch'],
                'mean_VAL_MSE_eV2':float(errors[kind].mean()),'rule_VAL_MSE_eV2':rule_errors.mean(1).tolist(),
                'max_independent_forward_difference_eV':maximum,'VAL_ODE_residual_mean_squared':residual_sums/colloc_count,
                'VAL_rate_penalty_active_fraction':rate_active/colloc_count,'nonpositive_predictions':int((prediction<=0).sum()),
                'history':hist,'kind':kind}
            all_files[folder.relative_to(C.OUT).as_posix()+'/complete.json']=C.sha(folder/'complete.json')
        for kind,s in by_kind.items():
            s['versus_control']=interval(errors[kind],errors['control'],clusters,20261129+ui)
            s['versus_TRAIN_only_GP_fast']=interval(errors[kind],errors['GP_fair'],clusters,20261129+ui)
        reports[unit]={'models':by_kind,'GP_fair_mean_VAL_MSE_eV2':float(errors['GP_fair'].mean()),
            'rows_per_rule':len(truth),'clusters':len(np.unique(clusters)),'data':meta}
        C.event(phase='audit_unit_complete',unit=unit)
    aggregate={}
    control=np.mean([u['models']['control']['mean_VAL_MSE_eV2'] for u in reports.values()])
    gp=np.mean([u['GP_fair_mean_VAL_MSE_eV2'] for u in reports.values()])
    for kind in C.KINDS:
        score=float(np.mean([u['models'][kind]['mean_VAL_MSE_eV2'] for u in reports.values()]))
        converged=all(u['models'][kind]['converged'] for u in reports.values())
        aggregate[kind]={'mean_unit_rule_VAL_MSE_eV2':score,'MSE_change_percent_vs_control':100*(score/control-1),
            'MSE_change_percent_vs_TRAIN_only_GP_fast':100*(score/gp-1),'all_fits_converged':converged,
            'R1_constraint_help_gate':bool(kind!='control' and converged and score<=.99*control),
            'R2_GP_comparison_gate':bool(kind!='control' and converged and score<=.99*gp)}
    result={'all_pass':True,'sources':sources,'units':reports,'aggregate_descriptive':aggregate,
        'fit_receipts':all_files,'new_fits':24,'TEST_accessed':False,
        'scope':'Exploratory reused TRAIN/VAL, one seed per unit, fixed-fit pointwise conditional intervals; no TEST or physics identification.',
        'geometry':'Relative channel topology known; metric geometry/Te/ne/diffusivity not identified. No unobserved field treated as data.',
        'sign':'MSE_change_percent<0 means smaller candidate error.',
        'limits':['VAL reused for checkpoint selection; intervals omit selection/refit uncertainty.',
            'GP reference is B105 internal-TRAIN specialized GP+fast on identical VAL rows, not incumbent outer-fit or TEST.',
            'Invalid NBI files excluded; common anchored support differs from full campaign.',
            'Conditional trajectory derivative holds the observed decision-prefix context fixed; reduced energy hypothesis, not a full transport PDE.']}
    C.save(C.OUT/'audit.json',result);C.save(C.ROOT/'docs/paper/b122_pinn.json',result)
    lines=['# B122 neural PINN TRAIN/VAL pilot','',result['scope'],'',
        'Negative percentage means lower MSE. R1/R2 are predeclared descriptive gates, not independent TEST findings.','',
        '| Model | Equal-unit/rule VAL MSE | Change vs no-physics NN (%) | Change vs TRAIN-only GP+fast (%) | All fits converged |',
        '|---|---:|---:|---:|---|']
    for kind,s in aggregate.items():lines.append(f"| {kind} | {s['mean_unit_rule_VAL_MSE_eV2']:.6g} | {s['MSE_change_percent_vs_control']:+.3f} | {s['MSE_change_percent_vs_TRAIN_only_GP_fast']:+.3f} | {s['all_fits_converged']} |")
    lines+=['','## Per-unit conditional intervals','',
        '| Unit | Kind | MSE change vs NN [95% cluster] (%) | MSE change vs TRAIN-only GP+fast [95% cluster] (%) |','|---|---|---|---|']
    for unit,u in reports.items():
        for kind,s in u['models'].items():
            a,b=s['versus_control'],s['versus_TRAIN_only_GP_fast']
            fmt=lambda t:f"{t['MSE_change_percent']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]"
            lines.append(f'| {unit} | {kind} | {fmt(a)} | {fmt(b)} |')
    lines+=['',*result['limits'],'','No physical geometry, transport coefficient, calibrated electron temperature or causal NBI heating identification is established.']
    (C.ROOT/'docs/paper/b122_pinn.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vals=np.array([[reports[u]['models'][k]['versus_control']['MSE_change_percent'] for k in C.KINDS] for u in C.UNITS])
    lim=max(1,float(np.abs(vals).max()));fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    im=ax.imshow(vals,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(6),C.KINDS);ax.set_yticks(range(4),C.UNITS);ax.set_title('Neural constraints vs same NN: VAL MSE change (%); negative is smaller')
    for i in range(4):
        for j in range(6):ax.text(j,i,f'{vals[i,j]:+.1f}',ha='center',va='center')
    fig.colorbar(im,ax=ax);fig.savefig(C.ROOT/'docs/paper/b122_constraints.png',dpi=150);plt.close(fig)
    print('B122 independent analytic neural replay and TRAIN/VAL statistical audit passed')


if __name__=='__main__':main()
