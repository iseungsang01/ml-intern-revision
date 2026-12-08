"""Source/protocol checks without fabricated diagnostic observations."""
import ast,importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def test_gp_kernel_is_loaded_from_frozen_source():
    p=ROOT/'ces_prediction/experiments/b158_reference/run158.py'
    spec=importlib.util.spec_from_file_location('reference_test',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    fn,grid=m.gp_function(ROOT/'ces_prediction/experiments/b131_residual_gate/gp131.py')
    assert fn.__name__=='solve_batch' and len(grid)==20
    source=p.read_text();assert "a.t[q[positions]]-1e-9" in source
    assert "for delay in (.010,.650)" in source and 'if e1<e2:' in source
    attrs={n.func.attr for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not attrs&{'fit','backward','step','cuda'}
