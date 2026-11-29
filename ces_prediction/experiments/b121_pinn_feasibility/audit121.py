"""Independent raw-grid TRAIN counts/derivative checks before diagnostic publication."""
import json
import shutil
from pathlib import Path
import numpy as np
import analyze121 as P


def main():
    r=P.B.load(P.OUT/'diagnostics.json')
    assert r['sources']==P.sources()
    for rel,h in r['data_hashes'].items():assert P.B.sha(P.ROOT/rel)==h
    g=dict(np.load(P.ROOT/'data/.b73/grid.npz',allow_pickle=False))
    for unit,record in r['units'].items():
        z=P.B.prepared(unit);files=z['identity']['manifest']['train']
        selected=np.isin(g['fidx'],files)
        raw_ids=[];normal=[];gap=[]
        for fid in files:
            for seg in np.unique(g['seg'][g['fidx']==fid]):
                at=np.flatnonzero((g['fidx']==fid)&(g['seg']==seg))
                # Reproduce the existing context grid, including unlabeled sentinels.
                # They never count as observed F and no large gap enters a derivative.
                if len(at)<1:continue
                raw_ids.extend(at.tolist())
                for a,b in zip(at[:-1],at[1:]):
                    dt=g['time'][b]-g['time'][a]
                    if 0<dt<.5 and np.isfinite(g['ti'][[a,b]]).all():
                        (normal if dt<=.015 else gap).append(abs((g['ti'][b]-g['ti'][a])/dt))
        assert len(raw_ids)==record['rows'],(unit,len(raw_ids),record['rows'])
        assert int(np.isfinite(g['ti'][raw_ids]).sum())==record['observed_F']
        for key,x in (('abs_dFdt_eV_per_s_normal',normal),('abs_dFdt_eV_per_s_gap',gap)):
            expected=record[key];assert len(x)==expected['n']
            if x:assert np.allclose(np.quantile(x,[.5,.9,.95,.99]),expected['q50_q90_q95_q99'],rtol=1e-12)
    audit={'all_pass':True,'units':list(r['units']),'TRAIN_only':True,'new_fits':0,
           'diagnostics_sha256':P.B.sha(P.OUT/'diagnostics.json'),'sources':P.sources()}
    P.B.save(P.OUT/'audit.json',audit)
    r['independent_audit']=audit
    P.B.save(P.ROOT/'docs/paper/b121_feasibility.json',r)
    lines=['# B121: TRAIN data and geometry audit for neural PINNs','',
        'Registered TRAIN-only diagnostics; no predictive fit, VAL selection or TEST readout. All four units listed; none primary.','',
        '| Unit | TRAIN context rows | Observed F | Nonpositive F | Normal-step absolute dF/dt median / q99 (eV/s) | NBI normal pairs | Small-dP fraction |','|---|---:|---:|---:|---|---:|---:|']
    for unit,s in r['units'].items():
        q=s['abs_dFdt_eV_per_s_normal']['q50_q90_q95_q99'];n=s['NBI']
        lines.append(f"| {unit} | {s['rows']} | {s['observed_F']} | {s['F_nonpositive_count']} | {q[0]:.6g} / {q[3]:.6g} | {n['adjacent_normal_finite_pairs']} | {n['fraction_abs_dP_below_0p01_MW']:.6f} |")
    lines+=['','Relative channel topology: '+json.dumps(r['geometry']['channel_index_topology'])+'.',
        'Channel indices supply a neighborhood prior. They do not identify physical coordinates, calibrated Te/ne, radial transport or heat-exchange coefficients.',
        'Unknown metric scale admits r -> a*r+b, chi -> a^2*chi; covariance/PCA does not remove this ambiguity. Per-shot TF/LO/optics/BES coordinates/equilibrium/calibration would change this assessment.','',
        'Derivative statistics mix real change and CES report noise. A slope penalty is a tested regularizer, not an established physical bound. Injected NBI power is not local ion heating; simultaneous correlations are descriptive.','',
        'Next neural pilot must directly train a neural trajectory predictor with autodifferentiated equation residuals, a matched no-physics network, individual constraints and a fixed combination. A low-order fitted ODE alone is not that test.','',
        'Sources: https://arxiv.org/abs/2009.05005 ; https://doi.org/10.1016/j.jcp.2018.10.045 ; local geometry index and source excerpts. Full generated values/source hashes are in b121_feasibility.json.']
    (P.ROOT/'docs/paper/b121_feasibility.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('B121 independent raw TRAIN count/derivative audit passed')


if __name__=='__main__':main()
