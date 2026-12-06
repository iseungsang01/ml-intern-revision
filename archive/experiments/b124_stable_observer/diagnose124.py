"""Registered stored-fit diagnosis: no new neural inference, fit or TEST scoring."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import common124 as C
from data124 import mixture_reference

def interval(a,b,cluster,seed):
    groups,inv=np.unique(cluster,return_inverse=True);n=len(groups)
    sa=np.bincount(inv,weights=a);sb=np.bincount(inv,weights=b);rng=np.random.default_rng(seed);draws=[]
    for _ in range(40):
        w=rng.multinomial(n,np.full(n,1/n),size=500);draws.extend((100*((w@sa)/(w@sb)-1)).tolist())
    lo,hi=np.quantile(draws,[.025,.975])
    return {'MSE_change_percent':float(100*(a.mean()/b.mean()-1)),'ci95':[float(lo),float(hi)],'excludes_zero':bool(lo>0 or hi<0)}

def main():
    sources=C.sources();parent=C.read(C.ROOT/'docs/paper/b123_causal_physics.json');units={}
    for ui,unit in enumerate(C.UNITS):
        entries={};errors={}
        for kind,model in parent['units'][unit]['models'].items():
            folder=C.ROOT/'data/.b123/fits'/unit/kind;done=C.read(folder/'complete.json')
            key=str(folder.relative_to(C.ROOT/'data/.b123'))+'/complete.json'
            assert C.sha(folder/'complete.json')==parent['fit_receipts'][key]
            assert C.sha(folder/'history.json')==done['files']['history.json']
            h=C.read(folder/'history.json');assert h==model['history']
            best=model['best_epoch']-1;assert best==int(np.argmin([v['mean_val_mse_eV2'] for v in h]))
            entries[kind]={'epochs':len(h),'best_epoch':best+1,'final_learning_rate':h[-1]['lr_used'],
                'updates':h[-1]['updates'],'low_lr_epochs':sum(v['lr_used']<=1e-5 for v in h),
                'train_online_normalized_MSE_best_epoch':h[best]['training_normalized_MSE'],
                'train_online_normalized_MSE_final':h[-1]['training_normalized_MSE'],
                'VAL_best_eV2':h[best]['mean_val_mse_eV2'],'VAL_final_eV2':h[-1]['mean_val_mse_eV2'],
                'VAL_final_change_percent_from_best':100*(h[-1]['mean_val_mse_eV2']/h[best]['mean_val_mse_eV2']-1),
                'epoch_median_seconds':float(np.median(np.diff([0.]+[v['elapsed_seconds'] for v in h])))}
            if kind not in ('raw_soft','filtered_soft'):continue
            assert C.sha(folder/'validation.npz')==done['files']['validation.npz']
            v=dict(np.load(folder/'validation.npz',allow_pickle=False));byrule=[];mix=[];special=[]
            for rid,rule in enumerate(C.RULES):
                keep=v['rule']==rid;ids=v['row_idx'][keep];truth=v['truth'][keep]
                gp,hash_=mixture_reference(unit,rule,ids)
                byrule.append((v['prediction'][keep].astype('float64')-truth)**2)
                mix.append((gp.astype('float64')-truth)**2);special.append((v['gp_fair'][keep].astype('float64')-truth)**2)
            errors[kind]=np.mean(byrule,axis=0);errors['GP_shared']=np.mean(mix,axis=0);errors['GP_specialized']=np.mean(special,axis=0)
            clusters=v['cluster'][v['rule']==0]
        comparisons={}
        for a,b in [('raw_soft','GP_shared'),('filtered_soft','GP_shared'),('GP_shared','GP_specialized')]:
            comparisons[a+'_vs_'+b]=interval(errors[a],errors[b],clusters,20261130+ui)
        units[unit]={'models':entries,'paired_frozen_prediction_comparisons':comparisons,
            'mean_rule_VAL_MSE_eV2':{k:float(e.mean()) for k,e in errors.items()}}
    result={'all_pass':True,'sources':sources,'units':units,'new_fits':0,'new_predictions':0,'TEST_constructed_or_scored':False,
        'scope':'Post-B123 exploratory diagnosis; hypotheses informed by already inspected stored histories, shared-GP readout preregistered before calculation.',
        'cautions':['Online TRAIN losses change rule assignments and weights during the epoch; they are not fixed-TRAIN reevaluations.',
            'Late VAL deterioration is consistent with generalization failure, not proof of a unique cause or a globally optimal optimizer.',
            'Shared vs specialized GP are both reported; neither replaces the paper reference after seeing results.']}
    C.save(C.OUT/'diagnostics.json',result);C.save(C.ROOT/'docs/paper/b124_diagnostics.json',result)
    lines=['# Stored neural training and GP comparison diagnosis','',result['scope'],'',
        '| Design | Model | Best / stop epoch | Final LR | VAL final vs selected best % |','|---|---|---:|---:|---:|']
    for u,a in units.items():
        for k,v in a['models'].items():lines.append(f"| {u} | {k} | {v['best_epoch']} / {v['epochs']} | {v['final_learning_rate']:.1g} | {v['VAL_final_change_percent_from_best']:+.3f} |")
    lines+=['','## Shared and specialized GP on identical rows','', '| Design | Comparison | MSE change % | Conditional 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for u,a in units.items():
        for k,v in a['paired_frozen_prediction_comparisons'].items():lines.append(f"| {u} | {k} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    lines+=['',*result['cautions']]
    (C.ROOT/'docs/paper/b124_diagnostics.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,(u,a) in zip(axes.flat,parent['units'].items()):
        for k in ('raw_soft','filtered_soft'):
            h=a['models'][k]['history'];base=min(v['mean_val_mse_eV2'] for v in h)
            ax.plot([v['epoch'] for v in h],[100*(v['mean_val_mse_eV2']/base-1) for v in h],label=k)
        ax.set_title(u);ax.set_xlabel('Epoch');ax.set_ylabel('VAL MSE above own best (%)');ax.legend();ax.grid(alpha=.2)
    fig.savefig(C.ROOT/'docs/paper/b124_training_diagnosis.png',dpi=150);plt.close(fig)
    assert sources==C.sources()
    print('Frozen-history and identical-row shared-GP diagnosis complete; zero fits')

if __name__=='__main__':main()
