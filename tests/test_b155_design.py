"""Registration metadata checks; no synthetic plasma observations or fitting."""
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'ces_prediction/experiments/b155_validation'


def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_whole_run_groups_never_split():
    import numpy as np
    D=module('data155')
    # These integers are metadata, not simulated sensor observations.
    shots=np.array([101,102,105,120,121,140])
    groups=D.groups_of_shots(shots,3)
    assert groups.tolist()==[0,0,0,1,1,2]
    assignment=D.split_groups(np.array([0,1,2]),np.array([3,2,1]),3,155)
    assert set(assignment)=={0,1,2} and len(set(assignment.values()))==3


def test_neural_parameter_budget_and_no_checkpoint_initialization():
    M=module('models155');c=json.loads((HERE/'config.json').read_text())
    widths=M.dimensions(c['dropout']);counts={}
    for arm in c['neural_arms']:
        counts[arm]=M.count(M.create(arm,c['seeds'][0],c,widths))
    assert all(abs(n/counts['TCN']-1)<=c['parameter_relative_tolerance'] for n in counts.values())
    assert counts['TCN']==counts['TCN_BES']==counts['TCN_ECEI']
    assert 'torch.load' not in (HERE/'models155.py').read_text()


def test_protocol_has_one_common_epoch_and_no_legacy_model_imports():
    c=json.loads((HERE/'config.json').read_text())
    assert c['candidate_epochs']==[32,64,128] and len(c['seeds'])==3
    source=(HERE/'run155.py').read_text()
    assert 'outer_TEST_labels_used=False' in source
    assert 'for seed in config[\'seeds\']' in source
    assert 'backbone' not in source and 'common153' not in source
