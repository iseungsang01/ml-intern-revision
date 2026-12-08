"""Structural checks only: no fabricated sensor observations or fitting."""
import importlib.util
import inspect
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def module():
    path=ROOT/'ces_prediction/experiments/b155_neural_readout/finish.py'
    spec=importlib.util.spec_from_file_location('neural_readout_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_exact_frozen_audit_transformation():
    m=module();source=(ROOT/'ces_prediction/experiments/b155_validation/verify155.py').read_text()
    changed=m.neural_audit_source(source)
    assert changed.count('pairs=[]  # Tree fits NOT RUN')==1
    assert changed.replace('    pairs=[]  # Tree fits NOT RUN under B155 addendum 1',
        "    pairs=[(n,'HGB_history') for n in config['neural_arms']+['fixed_TCN_Mixer','HGB_snapshot']]")==source
    with pytest.raises(AssertionError):m.neural_audit_source('unexpected source')


def test_recovery_never_invokes_training():
    source=inspect.getsource(module().run)
    assert 'R.fit(' not in source and '.backward(' not in source and 'optimizer' not in source
    assert "seal['final_weights']" in source and "'failure_history/original_tree_seed_failure.json'" in source


def test_reserved_file_metadata_key_roundtrip(tmp_path):
    import numpy as np
    path=ROOT/'ces_prediction/experiments/b155_neural_readout/support_complete.py'
    spec=importlib.util.spec_from_file_location('support_serialization_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    metadata={'file':np.arange(3,dtype=np.int64),'group':np.arange(3,dtype=np.int64)}
    m.write_support(tmp_path/'metadata.npz',metadata)
    with np.load(tmp_path/'metadata.npz') as z:
        assert set(z.files)==set(metadata)
        assert all(np.array_equal(z[k],v) for k,v in metadata.items())
