"""Check frozen model inheritance and qualification safeguards, without fake data."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'ces_prediction/experiments/b155_validation'
HERE=ROOT/'ces_prediction/experiments/b156_current_tcn'


def test_current_sensor_tcn_has_identical_initial_parameters():
    import torch
    old=list(sys.path)
    try:
        sys.path.insert(0,str(BASE))
        spec=importlib.util.spec_from_file_location('current_tcn_test',HERE/'models156.py')
        current=importlib.util.module_from_spec(spec);spec.loader.exec_module(current)
        c=json.loads((BASE/'config.json').read_text())
        for seed in c['seeds']:
            a=current.create('TCN_current',seed,c,{})
            b=current.base.create('TCN',seed,c,{})
            assert current.count(a)==current.base.count(b)
            assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    finally:sys.path[:]=old


def test_new_control_does_not_change_endpoint_or_active_sources():
    run=(HERE/'run156.py').read_text();verify=(HERE/'verify156.py').read_text()
    assert "args.base/'selection.json'" in run and 'types.FunctionType' in run
    assert 'verified_complete' in run and 'waiting_verified_B155' in run
    assert "not set(info['train_groups'])&set(a.test_groups)" in verify
    assert "x[row,:n-1,:13]=0" in verify
    assert "v['learning_rate']" in verify and "old['updates']" in verify
