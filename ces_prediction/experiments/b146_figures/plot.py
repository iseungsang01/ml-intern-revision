"""Plot actual saved Zero-CES TCN trajectories without rerunning models."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,argparse,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'data/.b146'
load=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
UNITS=('V1_r2_k0','V2_s1_k0','V3_q3','V4a')


def draw(ax,case,limit=None):
    t=case['elapsed'];use=np.ones(len(t),bool) if limit is None else t<=limit
    ax.plot(t[use],case['fast'][use],color='#b97728',lw=1.3,ls='--',alpha=.8,label='빠른 센서만 사용한 부스팅')
    ax.plot(t[use],case['prediction'][use],color='#1766bc',lw=1.8,label='TCN 추정 (CES 입력·온도 되먹임 없음)')
    dots=case['eligible']&use
    ax.scatter(t[dots],case['truth'][dots],s=9,c='#252525',alpha=.65,zorder=5,label='실제 CES (사후 채점용)')
    ax.set_ylabel('이온 온도 (keV)');ax.set_xlabel('해당 연속 구간 시작 후 시간 (s)');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(0,float(t[use][-1]));ax.margins(y=.12)


def main(font):
    OUT.mkdir(exist_ok=True);assert not (OUT/'manifest.json').exists(),'Keep previous figure attempt; do not overwrite'
    font_manager.fontManager.addfont(font);plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'svg.fonttype':'path'})
    audit=load(ROOT/'docs/paper/b136_checks.json');assert audit['all_pass'] and audit['report_sha256']==sha(ROOT/'docs/paper/b136_enhance.json')
    done=load(ROOT/'data/.b136/complete.json');base=load(ROOT/'data/.b135/complete.json');prov=load(ROOT/'data/.b105/provenance.json');grid=ROOT/'data/.b73/grid.npz';assert sha(grid)==prov['raw']['grid.npz']
    rowpath=ROOT/'data/.b73/rows.npz';assert sha(rowpath)==prov['raw']['rows.npz']
    with np.load(grid,allow_pickle=False) as z:G={k:z[k] for k in ('names','time','ti','fidx','seg')}
    with np.load(rowpath,allow_pickle=False) as z:R={k:z[k] for k in ('gi','clus')}
    lookup=np.full(len(G['time']),-1,np.int64);lookup[R['gi']]=np.arange(len(R['gi']))
    cases=[];statistics={};receipts={rowpath.relative_to(ROOT).as_posix():sha(rowpath),grid.relative_to(ROOT).as_posix():sha(grid),'docs/paper/b136_enhance.json':sha(ROOT/'docs/paper/b136_enhance.json')}
    for unit in UNITS:
        item=next(v for v in done['new_files'] if v['unit']==unit and v['mode']=='ZERO' and v['model']=='TCN_extended')
        fast=next(v for v in base['files'] if v['unit']==unit and v['mode']=='ZERO' and v['model']=='fast_HGB')
        arrays=[]
        for v in (item,fast):
            p=ROOT/v['path'];assert sha(p)==v['sha256'];receipts[v['path']]=v['sha256']
            with np.load(p) as z:arrays.append({k:z[k] for k in z.files})
        a,b=arrays;assert all(np.array_equal(a[k],b[k]) for k in ('gi','eligible','horizon','real_consumed')) and not a['real_consumed'].any()
        take=a['eligible'];rr=lookup[a['gi'][take]];assert (rr>=0).all();y=G['ti'][a['gi'][take]].astype('float64');p=a['prediction'][take].astype('float64')
        groups,inv=np.unique(R['clus'][rr],return_inverse=True);mom=np.column_stack([np.ones(len(y)),y,p,y*y,p*p,y*p,(y-p)**2,np.abs(y-p),np.abs(y)])
        sums=np.column_stack([np.bincount(inv,weights=mom[:,j],minlength=len(groups)) for j in range(mom.shape[1])]);alt=np.zeros_like(sums);np.add.at(alt,inv,mom);assert np.allclose(sums,alt,rtol=1e-11,atol=1e-5)
        def metrics(v):
            n=v[...,0];r=(v[...,5]-v[...,1]*v[...,2]/n)/np.sqrt(np.maximum(1e-30,(v[...,3]-v[...,1]**2/n)*(v[...,4]-v[...,2]**2/n)))
            return np.stack([np.sqrt(v[...,6]/n),v[...,7]/n,r,np.sqrt(v[...,6]/n)/(v[...,8]/n)],axis=-1)
        point=metrics(mom.sum(0));assert np.isclose(point[0],load(ROOT/'docs/paper/b136_enhance.json')['results'][unit+'|ZERO|all']['metrics']['TCN_extended']['RMSE_eV'],rtol=1e-10)
        rng=np.random.default_rng([146,UNITS.index(unit)]);w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=20000);draws=metrics(w@sums);bounds=np.quantile(draws,[.025,.975],axis=0)
        statistics[unit]={'rows':len(y),'clusters':len(groups),'metrics':{name:{'point':float(point[j]),'ci95':bounds[:,j].tolist(),'excludes_zero':bool(bounds[0,j]>0 or bounds[1,j]<0)} for j,name in enumerate(('RMSE_eV','MAE_eV','Pearson_R','RMSE_over_mean_abs_F'))},'bootstrap':'Conditional shot-cluster20000; reused internal VAL; no refitting/multiplicity uncertainty'}
        gi=a['gi'];bound=np.r_[True,(G['fidx'][gi[1:]]!=G['fidx'][gi[:-1]])|(G['seg'][gi[1:]]!=G['seg'][gi[:-1]])|(a['horizon'][1:]<a['horizon'][:-1])]
        starts=np.flatnonzero(bound);ends=np.r_[starts[1:],len(gi)];candidates=[]
        for first,last in zip(starts,ends):
            ix=np.arange(first,last);duration=float(G['time'][gi[last-1]]-G['time'][gi[first]])
            if a['eligible'][ix].sum()>=30 and duration>0:candidates.append((duration,-int(gi[first]),ix))
        assert candidates;duration,_,ix=max(candidates,key=lambda v:(v[0],v[1]));rows=gi[ix];fid=int(G['fidx'][rows[0]]);name=str(G['names'][fid]);shot=re.search(r'(\d+)',Path(name).name).group(1)
        assert np.isfinite(a['prediction'][ix]).all() and np.isfinite(G['ti'][rows[a['eligible'][ix]]]).all()
        cases.append({'unit':unit,'shot':shot,'file':name,'first_gi':int(rows[0]),'last_gi':int(rows[-1]),'start_seconds':float(G['time'][rows[0]]),'duration':duration,'eligible_count':int(a['eligible'][ix].sum()),'elapsed':G['time'][rows]-G['time'][rows[0]],'eligible':a['eligible'][ix],'truth':G['ti'][rows]/1000,'prediction':a['prediction'][ix]/1000,'fast':b['prediction'][ix]/1000})
    fig,axes=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for ax,c in zip(axes.flat,cases):
        draw(ax,c);ax.set_title(f"{c['unit'].split('_')[0]} · 방전 {c['shot']} · 원래 시각 {c['start_seconds']:.2f}–{c['start_seconds']+c['duration']:.2f} s",loc='left',fontsize=12)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=10)
    fig.suptitle('처음부터 CES 입력 0개: TCN의 연속 추정\n검은 점은 사후 비교용 측정값이며 모델 입력으로 사용하지 않았습니다',fontsize=15)
    fig.savefig(OUT/'tcn_zero_overview.png',dpi=160);fig.savefig(OUT/'tcn_zero_overview.svg');plt.close(fig)
    c=cases[0];fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained');draw(axes[0],c);draw(axes[1],c,min(1.,c['duration']));axes[0].set_title('선택한 연속 구간 전체');axes[1].set_title('시작 구간 확대: 초기 CES 값도 제공하지 않음');axes[0].legend(frameon=False,fontsize=10,ncol=3)
    fig.suptitle(f"TCN Zero-CES 시나리오 · V1 · 방전 {c['shot']}",fontsize=15);fig.savefig(OUT/'tcn_zero_detail.png',dpi=160);fig.savefig(OUT/'tcn_zero_detail.svg');plt.close(fig)
    meta={'source':'Audited B136 ZERO TCN_extended; saved predictions only, no fits/inference','selection':'Longest original continuous VAL segment with at least30 eligible F points per design; ties by first global row, no error-based selection','cases':[{k:v for k,v in c.items() if k not in ('elapsed','eligible','truth','prediction','fast')} for c in cases],'all_eligible_statistics':statistics,'source_files':receipts,'limits':['Descriptive examples, not model ranking or physical truth at missing CES frames.','Original retained sampling grid and segment resets; not full-shot continuity.','Dashed comparator is fast-only HGB, not GP+fast.','Causal-input offline replay, not PCS deployment or qualified full-pipeline real-time latency.','Do not rank against other-device/all-CER-input profile metrics or equate relative RMSE with histogram HWHM.'],'files':{p.name:sha(p) for p in OUT.glob('tcn_zero_*')}}
    (OUT/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8');print('Saved audited TCN scenario PNG/SVG figures and selection manifest')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--font',required=True);a=p.parse_args();main(a.font)
