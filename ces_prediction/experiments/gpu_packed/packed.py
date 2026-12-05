"""Same ordered batches and TBPTT math; amortize preparation and device transfers."""
import numpy as np
import torch

_CHECKED_PACKING = set()


def pack(ctx, batch, ys, masks, dev, offset=None):
    lengths = [len(s['gi']) for s in batch]
    steps, size = max(lengths), len(batch)
    x = np.zeros((steps, size, 35), np.float32)
    alive = np.zeros((steps, size), bool)
    age = np.zeros((steps, size), np.float32)
    valid = np.zeros((steps, size), bool)
    targets = {p: np.zeros((steps, size), np.float32) for p in ('ZERO', 'PRIOR_LOOP')}
    for i, s in enumerate(batch):
        n = lengths[i]
        x[:n, i] = s['x']
        x[:n, i, 13:15] = 0
        x[:n, i, 16:] = 0
        alive[:n, i] = True
        tm = ctx.G['time'][s['gi']]
        age[:n, i] = np.log1p(tm - tm[0])
        valid[:n, i] = masks[i]
        for p in targets:
            anchor = offset[s['gi']] if offset is not None and p == 'PRIOR_LOOP' else ctx.stats['ti_mu']
            values = (ys[i] - anchor) / ctx.stats['ti_sd']
            assert np.isfinite(values[masks[i]]).all(), 'Missing eligible TRAIN offset/target'
            targets[p][:n, i] = np.where(masks[i], values, 0)
    key = (ctx.prepared['artifact_sha256'], offset is not None)
    if key not in _CHECKED_PACKING:
        # Independent scalar reconstruction, including the real OOF lookup in B137.
        reference = {p: np.zeros_like(v) for p, v in targets.items()}
        reference_x = np.zeros_like(x)
        for j in range(steps):
            for i, s in enumerate(batch):
                if j >= lengths[i]:
                    continue
                row = s['x'][j].copy();row[13:15] = 0;row[16:] = 0
                reference_x[j, i] = row
                for p in reference:
                    if masks[i][j]:
                        anchor = offset[s['gi'][j]] if offset is not None and p == 'PRIOR_LOOP' else ctx.stats['ti_mu']
                        reference[p][j, i] = (ys[i][j] - anchor) / ctx.stats['ti_sd']
        assert np.array_equal(reference_x, x)
        assert all(np.array_equal(reference[p], targets[p]) for p in targets)
        _CHECKED_PACKING.add(key)
    return {
        'x': torch.from_numpy(x).to(dev),
        'alive': torch.from_numpy(alive).to(dev),
        'age': torch.from_numpy(age).to(dev),
        'indices': [torch.from_numpy(np.flatnonzero(v)).to(dev) for v in valid],
        'counts': valid.sum(1),
        'targets': {p: torch.from_numpy(v).to(dev) for p, v in targets.items()},
    }


def transform(code):
    """Literal guarded derivation of each already-registered native trainer."""
    start = code.index('                state=None;previous=np.full')
    end = code.index('                    if (j+1)%32==0', start)
    old = code[start:end]
    feedback = "if policy=='PRIOR_LOOP':row[16]=" in old
    preamble = "            packed=pack(ctx,batch,ys,masks,dev,offset=locals().get('offset'))\n"
    marker = '            for policy,model in models.items():'
    assert code.count(marker) == 1
    code = code.replace(marker, preamble + marker)
    new = '''                state=None;previous=torch.full((len(batch),),float(ctx.stats['ti_mu']),dtype=torch.float64,device=dev);total=None;number=0;finite_outputs=[];opts[policy].zero_grad(set_to_none=True)
                for j in range(max(lengths)):
                    x=packed['x'][j]
'''
    if feedback:
        new += '''                    if policy=='PRIOR_LOOP':
                        x=x.clone()
                        x[:,16]=torch.where(packed['alive'][j],((previous-ctx.stats['ti_mu'])/ctx.stats['ti_sd']).to(torch.float32),0.)
                        x[:,17]=packed['age'][j]
'''
    new += '''                    out,state=model.forward_step(x,state)
                    if out.ndim==2:out=out[:,0]
                    previous=out.detach().to(torch.float64)*ctx.stats['ti_sd']+ctx.stats['ti_mu'];finite_outputs.append(previous)
                    if packed['counts'][j]:
                        indices=packed['indices'][j];loss=(out[indices]-packed['targets'][policy][j,indices]).square().sum();total=loss if total is None else total+loss;number+=int(packed['counts'][j])
'''
    assert old in code
    code = code.replace(old, new)
    marker = '                    if (j+1)%32==0 or j+1==max(lengths):'
    assert code.count(marker) == 1
    code = code.replace(marker, marker + "\n                        assert torch.isfinite(torch.stack(finite_outputs)).all();finite_outputs=[]")
    marker = 'assert all(torch.isfinite(p).all() for p in model.parameters())'
    assert code.count(marker) == 1
    code = code.replace(marker, 'assert torch.isfinite(torch.cat([p.detach().reshape(-1) for p in model.parameters()])).all()')
    compile(code, '<packed native trainer>', 'exec')
    return code
