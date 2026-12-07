"""Align optional Mirnov to original CSV rows; never open held-out TEST files."""
import csv
import common152 as C
np=C.np;O=C.O
COLS=('MC1T03','MC1T16')

def raw(ctx,role,gi):
    with np.load(C.ROOT/'data/.b73/grid.npz',allow_pickle=False) as z:names=z['names'].copy()
    out=np.full((len(gi),2),np.nan,np.float64);receipts={};fidx=ctx.G['fidx'][gi];grow=ctx.G['grow'][gi]
    assert np.isin(fidx,ctx.manifest[role]).all()
    for file_id in np.unique(fidx):
        path=C.ROOT/'data'/str(names[file_id]);assert path.is_file(),'Missing raw CSV '+str(path)
        rows=[];times=[]
        with path.open(encoding='utf-8-sig',newline='') as handle:
            reader=csv.DictReader(handle);assert 'time' in reader.fieldnames
            present=[c in reader.fieldnames for c in COLS]
            for row in reader:
                times.append(float(row['time']));values=[]
                for c,has in zip(COLS,present):
                    value=row[c].strip() if has else ''
                    values.append(float(value) if value else np.nan)
                rows.append(values)
        use=fidx==file_id;indices=grow[use].astype(np.int64);assert (indices>=0).all() and (indices<len(rows)).all()
        assert np.allclose(np.asarray(times)[indices],ctx.G['time'][gi[use]],atol=1e-6,rtol=0.),'Raw row/time mismatch'
        out[use]=np.asarray(rows)[indices]
        receipts[str(file_id)]={'path':path.relative_to(C.ROOT).as_posix(),'sha256':O.sha(path),'headers':present,'rows':len(rows)}
    return out,receipts

def fit(ctx,a):
    x,receipts=raw(ctx,'train',a['gi']);stats=[]
    for j,c in enumerate(COLS):
        good=np.isfinite(x[:,j]);count=int(good.sum());files=len(np.unique(ctx.G['fidx'][a['gi'][good]]))
        mu=float(x[good,j].mean()) if count else 0.;sd=float(x[good,j].std()) if count else 0.
        enabled=bool(count>=100 and files>=2 and sd>1e-8)
        stats.append({'channel':c,'count':count,'files':files,'mean':mu,'sd':sd,'enabled':enabled})
    return transform(x,stats),stats,receipts

def transform(x,stats):
    out=np.zeros((len(x),4),np.float32)
    for j,s in enumerate(stats):
        if s['enabled']:
            good=np.isfinite(x[:,j]);out[good,j]=(x[good,j]-s['mean'])/s['sd'];out[:,j+2]=good
    assert np.isfinite(out).all();return out

def apply(ctx,a,stats,role='val'):
    x,receipt=raw(ctx,role,a['gi']);return transform(x,stats),receipt
