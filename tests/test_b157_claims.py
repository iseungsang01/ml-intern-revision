"""Protocol checks only; statistical runtime checks use actual saved predictions."""
import ast
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def test_claim_readout_is_nonfitting_and_keeps_one_component_reference():
    p=ROOT/'ces_prediction/experiments/b157_claims/readout157.py'
    source=p.read_text();tree=ast.parse(source)
    attrs={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not attrs&{'fit','backward','cuda','step'}
    assert "contrast(model,'TCN')" in source
    assert "100*(bootstrap[:,j]-bootstrap[:,k])/bootstrap[:,base]" in source
    assert 'np.add.at' in source and 'np.bincount' in source
    assert "activity[train]" in source and "level[train]" in source
