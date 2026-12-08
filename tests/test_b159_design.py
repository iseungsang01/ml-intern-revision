"""Parameter/protocol checks only, with no fabricated sensor observations."""
import ast,importlib.util,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'ces_prediction/experiments/b159_information'


def test_all_signal_arms_have_identical_initial_weights():
    import torch
    old=list(sys.path)
    try:
        sys.path.insert(0,str(ROOT/'ces_prediction/experiments/b155_validation'))
        spec=importlib.util.spec_from_file_location('information_model_test',HERE/'models159.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        cfg=json.loads((ROOT/'ces_prediction/experiments/b155_validation/config.json').read_text())
        for seed in cfg['seeds']:
            model=m.create('BE',seed,cfg,{});reference=m.base.create('TCN',seed,cfg,{})
            assert torch.equal(model.stem.weight[:,:15],reference.stem.weight)
            assert torch.count_nonzero(model.stem.weight[:,15:])==0
            for arm in m.ARMS:
                candidate=m.create(arm,seed,cfg,{})
                assert all(torch.equal(v,model.state_dict()[key]) for key,v in candidate.state_dict().items())
    finally:sys.path[:]=old


def test_registered_inputs_are_not_selected_by_test_error():
    source=(HERE/'data159.py').read_text();run=(HERE/'run159.py').read_text()
    assert 'super().stats(groups)' in source and 'self.aux[use]' in source
    assert "a.dev_groups,np.array([],np.int64)" in run
    assert "args.base/'selection.json'" in run and "types.FunctionType" in run
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='eval' for n in ast.walk(ast.parse(source)))
