"""Registered real TRAIN diagnostics for subsequent neural PINN constraints."""
import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b105_merit'))
import common105 as B
OUT=ROOT/'data/.b121'
UNITS=B.UNITS
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)


def sources():
    result=B.guard()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B121.md']:
        rel=p.relative_to(ROOT).as_posix()
        raw=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT,creationflags=FLAGS)
        digest=B.sha(p)
        assert hashlib.sha256(raw).hexdigest()==digest
        result[rel]=digest
    return result


def quantiles(x):
    x=np.asarray(x,dtype='float64')
    assert np.isfinite(x).all()
    return {'n':len(x),'q50_q90_q95_q99':np.quantile(x,[.5,.9,.95,.99]).tolist() if len(x) else None}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'diagnostics.json').exists(),'No automatic diagnostic overwrite'
    pins=sources()
    os.environ.update(B.env(UNITS[0]))
    B.inputs_guard()
    grid_path=ROOT/'data/.b73/grid.npz'
    beam_path=ROOT/'data/.b79/beam_cols.npz'
    validity_path=ROOT/'data/.b79/checks/validity.json'
    g=dict(np.load(grid_path,allow_pickle=False))
    beam=dict(np.load(beam_path,allow_pickle=False))
    invalid=set(B.load(validity_path)['invalid_files'])
    header_path=ROOT/'data'/str(g['names'][0])
    assert header_path.is_file(),'Original shot header missing'
    columns=list(pd.read_csv(header_path,nrows=0).columns)
    bes=[c for c in columns if c.startswith('BES_')]
    ecei=[c for c in columns if c.startswith('ECEI_')]
    assert len(bes)==9 and len(ecei)==4
    import re
    topology={}
    for name in bes+ecei:
        match=re.search(r'(\d{2})(\d{2})$',name)
        assert match,name
        topology[name]=[int(match[1]),int(match[2])]
    results={}
    for unit in UNITS:
        prepared=B.prepared(unit)
        manifest=prepared['identity']['manifest']
        ids=np.concatenate([s['gi'] for s in prepared['train']['D10']])
        assert len(np.unique(ids))==len(ids)
        assert np.isin(g['fidx'][ids],manifest['train']).all()
        assert not set(manifest['train'])&set(manifest['val']+manifest['test'])
        mask=np.isfinite(g['ti'][ids]);values=g['ti'][ids][mask]
        assert len(values) and (values<=3000).all()
        normal=[];gap=[];pairs=0
        for s in prepared['train']['D10']:
            idx=s['gi'];t=g['time'][idx];y=g['ti'][idx]
            ok=np.isfinite(y[:-1])&np.isfinite(y[1:])&(np.diff(t)>0)&(np.diff(t)<.5)
            d=np.abs(np.diff(y)[ok]/np.diff(t)[ok]);step=np.diff(t)[ok]
            normal.extend(d[step<=.015]);gap.extend(d[step>.015]);pairs+=int(ok.sum())
        x=np.concatenate([s['x'][:,:13] for s in prepared['train']['D10']]).astype('float64')
        modes={}
        for label,a in (('BES',x[:,:9]),('ECEI',x[:,9:])):
            cov=np.cov(a,rowvar=False);e=np.linalg.eigvalsh(cov)[::-1]
            modes[label]={'eigenvalues':e.tolist(),'first_mode_variance_fraction':float(e[0]/e.sum())}
        valid_ids=ids[~np.isin(g['shot'][g['fidx'][ids]],list(invalid))]
        assert len(valid_ids)
        assert np.all(np.abs(beam['t'][valid_ids]-g['time'][valid_ids])<=1e-4)
        p=beam['P'][valid_ids];finite_rows=np.isfinite(p).all(1)
        total=np.where(np.isfinite(p),p,0).sum(1)
        a=valid_ids[:-1];b=valid_ids[1:]
        dt=g['time'][b]-g['time'][a]
        adjacent=(g['fidx'][a]==g['fidx'][b])&(g['seg'][a]==g['seg'][b])&(dt>0)&(dt<=.015)&finite_rows[:-1]&finite_rows[1:]
        delta=np.diff(total)[adjacent]
        both=adjacent&np.isfinite(g['ti'][a])&np.isfinite(g['ti'][b])
        dp=np.diff(total)[both]/dt[both]
        dy=(g['ti'][b[both]]-g['ti'][a[both]])/dt[both]
        corr=float(np.corrcoef(dp,dy)[0,1]) if len(dp)>2 and np.std(dp)>0 and np.std(dy)>0 else None
        results[unit]={'train_files':len(manifest['train']),'segments':len(prepared['train']['D10']),
            'rows':len(ids),'observed_F':len(values),'F_min_eV':float(values.min()),
            'F_nonpositive_count':int((values<=0).sum()),'observed_consecutive_pairs':pairs,
            'abs_dFdt_eV_per_s_normal':quantiles(normal),'abs_dFdt_eV_per_s_gap':quantiles(gap),
            'fast_covariance_modes':modes,'prepared_sha256':prepared['artifact_sha256'],
            'NBI':{'invalid_file_rows_excluded':len(ids)-len(valid_ids),'rows':len(valid_ids),
                'missing_source_power_entries':int((~np.isfinite(p)).sum()),
                'negative_finite_source_entries':int((p[np.isfinite(p)]<0).sum()),
                'finite_all_sources_rows':int(finite_rows.sum()),
                'adjacent_normal_finite_pairs':len(delta),
                'fraction_abs_dP_below_0p01_MW':float(np.mean(np.abs(delta)<.01)) if len(delta) else None,
                'simultaneous_rate_correlation':corr,'rate_pair_count':len(dp)}}
    meta_paths=[grid_path,beam_path,validity_path,header_path,
        ROOT/'data/literature/INDEX_geometry.md',ROOT/'data/literature/code_fluctana_kstarecei_kstarbes.txt']
    report={'sources':pins,'data_hashes':{p.relative_to(ROOT).as_posix():B.sha(p) for p in meta_paths},
        'scope':'TRAIN-only descriptive feasibility; no predictive fits, VAL or TEST readout',
        'env':{k:v for k,v in os.environ.items() if k.startswith('CES_')},'units':results,
        'geometry':{'channel_index_topology':topology,
            'BES_grid_shape':[len(set(topology[c][0] for c in bes)),len(set(topology[c][1] for c in bes))],
            'ECEI_grid_shape':[len(set(topology[c][0] for c in ecei)),len(set(topology[c][1] for c in ecei))],
            'physical_metric_coordinates_identified':False,
            'required_metadata':['per-shot TF current','ECEI LO frequency/mode/focus/zoom','BES RPOS/VPOS','equilibrium','diagnostic calibration'],
            'gauge':'r_prime=a*r+b; chi_prime=a*a*chi leaves diffusion operator unchanged; unknown sensor gains add calibration ambiguity'},
        'primary_sources':['https://arxiv.org/abs/2009.05005',
            'https://doi.org/10.1016/j.jcp.2018.10.045',
            'https://www1.psfc.mit.edu/TTF2015/presentations/Callen_poster_TTF-2015.pdf'],
        'interpretation':'Covariance modes and dP/dt associations do not identify geometry, density, Te or causal heating.'}
    assert sources()==pins
    B.save(OUT/'diagnostics.json',report)
    print(json.dumps({'TRAIN_only_diagnostics_complete':True,'units':len(results)}))


if __name__=='__main__':main()
