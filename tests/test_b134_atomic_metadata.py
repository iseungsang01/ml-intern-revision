"""Operational filesystem metadata tests; no simulated scientific observations."""
import importlib.util,json
from pathlib import Path
import pytest
P=Path(__file__).resolve().parents[1]/'ces_prediction/experiments/b134_recovery/atomic134.py'
spec=importlib.util.spec_from_file_location('b134_atomic_test',P);M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
def test_same_write_is_retried_until_atomic_publication(tmp_path):
    calls=[];path=tmp_path/'status.json';value={'state':'running'}
    def writer(p,v):
        calls.append(v)
        if len(calls)<3:raise PermissionError('operational file lock')
        p.write_text(json.dumps(v))
    assert M.store(path,value,writer,attempts=3,pause=0)
    assert calls==[value]*3 and json.loads(path.read_text())==value
def test_metadata_failure_is_journaled_without_scientific_success(tmp_path):
    def writer(p,v):raise PermissionError('operational file lock')
    assert M.store(tmp_path/'progress.json',{'phase':'waiting'},writer,attempts=2,pause=0) is False
    journals=list(tmp_path.glob('progress.json.journal.*.jsonl'));assert len(journals)==1
    assert json.loads(journals[0].read_text())['canonical_write_failed'] is True
def test_result_and_checkpoint_failure_remains_fatal(tmp_path):
    def writer(p,v):raise PermissionError('operational file lock')
    with pytest.raises(PermissionError):M.store(tmp_path/'audit.json',{'all_pass':True},writer,attempts=2,pause=0)
