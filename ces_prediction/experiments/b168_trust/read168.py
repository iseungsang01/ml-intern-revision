"""Read exact frozen zero-CES predictions and evaluate deployable reliability indicators."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def describe(x):
    x=x[np.isfinite(x)]
    if len(x)<4750:
        return None
    lo,hi=np.quantile(x,[.025,.975])
    return dict(ci95=[float(lo),float(hi)],excludes_zero=bool(lo>0 or hi<0))


def score(error, group, cell, selected):
    cell_error, chosen=error[cell],selected[cell]
    groups,inv=np.unique(group[cell],return_inverse=True)
    if len(groups)<2 or not chosen.any():
        return dict(rows=len(cell_error),groups=len(groups),accepted=int(chosen.sum()),status='insufficient')
    g=np.random.default_rng(168).multinomial(len(groups),np.full(len(groups),1/len(groups)),5000)
    count=np.bincount(inv,minlength=len(groups))
    accepted=np.bincount(inv,weights=chosen,minlength=len(groups))
    coverage=g@accepted
    base_count=g@count
    out=dict(rows=len(cell_error),groups=len(groups),accepted=int(chosen.sum()),accepted_groups=int(np.count_nonzero(accepted)),
             fraction=float(chosen.mean()),fraction_bootstrap=describe(coverage/base_count))
    for label,values in [('mae_eV',cell_error),('large_error_rate',cell_error>400)]:
        full=g@np.bincount(inv,weights=values,minlength=len(groups))/base_count
        numerator=g@np.bincount(inv,weights=values*chosen,minlength=len(groups))
        kept=np.divide(numerator,coverage,out=np.full(len(g),np.nan),where=coverage>0)
        value=float(values[chosen].mean())
        out[label]=dict(accepted=value,all=float(values.mean()),difference=value-float(values.mean()),
                        paired=describe(kept-full))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    report=args.pack/'report.json'
    audit=read(args.pack/'checks.json')
    assert audit['all_pass'] and audit['report_sha256']==sha(report)
    source=read(report)
    binary=args.pack/'features.npz'
    assert source['pack_sha256']==audit['pack_sha256']==sha(binary)
    with np.load(binary,allow_pickle=False) as z:
        data={key:z[key] for key in z.files}
    y=data['truth']; group=data['group']; point=data['point']
    finite=np.isfinite(y)
    cal=finite&np.isin(group,source['partitions']['calibration'])
    ev=finite&np.isin(group,source['partitions']['evaluation'])
    assert cal.any() and ev.any() and not (cal&ev).any()
    assert len(np.unique(group[ev]))==18
    error=np.abs(y[ev]-point[ev])
    assert np.isfinite(error).all()
    neighbours=data['dev_truth'][data['neighbour_dev_position']]
    indicators=dict(ensemble_sd_eV=np.std(data['seed_prediction'],axis=1),nearest_distance=data['distance'],
        neighbour_sd_eV=np.std(neighbours,axis=1),neighbour_disagreement_eV=np.sqrt(np.mean((neighbours-point[:,None])**2,axis=1)))
    elapsed=np.empty(len(y))
    for shot in np.unique(data['shot']):
        rows=data['shot']==shot
        elapsed[rows]=data['time'][rows]-data['time'][rows].min()
    band=np.digitize(elapsed[ev],[.5,3])
    distant=data['distance'][ev]>source['support_threshold']
    cells={'all':np.ones(ev.sum(),bool), 'near':~distant, 'distant':distant}
    for j,label in enumerate(('early','middle','late')):
        cells[label]=band==j
        for condition,mask in [('near',~distant),('distant',distant)]:
            cells[f'{label}_{condition}']=(band==j)&mask
    results={}
    for name,indicator in indicators.items():
        assert np.isfinite(indicator[cal|ev]).all()
        for fraction in (.25,.50,.75,1.):
            cutoff=None if fraction==1. else float(np.quantile(indicator[cal],fraction,method='higher'))
            selected=np.ones(ev.sum(),bool) if cutoff is None else indicator[ev]<=cutoff
            results[f'{name}_{fraction:.2f}']=dict(calibration_cutoff=cutoff,cells={
                k:score(error,group[ev],m,selected) for k,m in cells.items() if k=='all' or fraction in (.5,1.)})
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(batch='B168',pack_sha256=sha(binary),reader_sha256=sha(Path(__file__)),
                calibration_rows=int(cal.sum()),evaluation_rows=int(ev.sum()),results=results,
                legacy_designs={f'V{i}':'NOT RUN' for i in range(1,5)})
    (args.out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',report_sha256=sha(args.out/'report.json'))),flush=True)


if __name__=='__main__':
    main()
