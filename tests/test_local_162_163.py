"""Meaningful boundary checks for the new adapter and interval calibration."""
import importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def test_rt_adapter_uses_current_row_and_matches_independent_equations():
    m=module('models162_test','ces_prediction/experiments/b162_rtstyle/models162.py')
    x=torch.linspace(-2,2,6*7*15).reshape(6,7,15);length=torch.tensor([1,2,3,4,6,7]);rows=torch.arange(6)
    for arm in ('RT_BE','RT_BES'):
        model=m.create(arm,15501,{},{}).eval()
        # Exercise nontrivial running statistics, not only identity BN defaults.
        for layer in model.modules():
            if isinstance(layer,torch.nn.BatchNorm1d):layer.running_mean.fill_(.3);layer.running_var.fill_(1.7)
        with torch.no_grad():expected=model(x,length)
        np.testing.assert_allclose(expected.numpy(),m.numpy_forward(model,x[rows,length-1].numpy()),atol=1e-5,rtol=1e-5)
        changed=x.clone()
        for i,n in enumerate(length):changed[i,:n-1]+=1000;changed[i,n:]-=1000
        with torch.no_grad():assert torch.equal(expected,model(changed,length))
        if arm=='RT_BES':
            changed=x.clone();changed[:,:,9:13]+=1000
            with torch.no_grad():assert torch.equal(expected,model(changed,length))


def test_conditional_calibration_never_uses_evaluation_targets():
    m=module('interval163_test','ces_prediction/experiments/b163_intervals/run163.py')
    residual=np.linspace(-10,10,650);cells=np.r_[np.zeros(300,int),np.ones(350,int)];groups=np.arange(650)%5;cal=np.arange(650)<600
    radius,meta=m.conditional_radius(residual,cells,groups,cal)
    changed=residual.copy();changed[~cal]=1e9
    alt,other=m.conditional_radius(changed,cells,groups,cal)
    assert np.array_equal(radius,alt) and meta==other
    assert meta['2']['global_fallback'] and not meta['0']['global_fallback']
    assert m.quantile95(np.arange(20))==19


def test_quantiles_order_and_pinball_gradients():
    m=module('interval163_quantile_test','ces_prediction/experiments/b163_intervals/run163.py')
    torch.manual_seed(123);net=m.Quantiles();x=torch.linspace(-3,3,32*94).reshape(32,94);target=torch.linspace(-2,2,32)
    bounds=net(x);assert torch.all(bounds[:,1]>bounds[:,0])
    loss=m.pinball(bounds,target);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_interval_execution_repair_preserves_nn_module_binding():
    import ast
    adapter=module('interval163_repair_test','ces_prediction/experiments/b163_intervals/run163_a1.py')
    source=(ROOT/'ces_prediction/experiments/b163_intervals/run163.py').read_text(encoding='utf8')
    tree=ast.parse(adapter.repaired_source(source));run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    assert not any(isinstance(n,ast.Name) and n.id=='nn' and isinstance(n.ctx,ast.Store) for n in ast.walk(run))
