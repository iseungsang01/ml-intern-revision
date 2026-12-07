"""The paper must not substitute historical scores or accept partial evidence."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def composition(monkeypatch,tmp_path):
    path=ROOT/'docs/paper/primary155.py'
    spec=importlib.util.spec_from_file_location('primary155_reporting_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    metadata=json.loads((ROOT/'docs/paper/data/primary155_protocol.json').read_text())
    config=json.loads((ROOT/'ces_prediction/experiments/b155_validation/config.json').read_text())
    # Structural dimensions only; no synthesized observations or fitted values.
    _,_,dimensions=m.protocol()
    monkeypatch.setattr(m,'protocol',lambda:(metadata,config,dimensions))
    monkeypatch.setattr(m,'HERE',tmp_path)
    return m


def test_absent_primary_report_remains_pending(monkeypatch,tmp_path):
    m=composition(monkeypatch,tmp_path)
    values=m.tokens(lambda headers,rows:'table')
    assert 'in progress' in values['PRIMARY_STATUS']
    assert 'pending' in values['PRIMARY_RESULTS']
    assert 'RMSE' not in values['PRIMARY_RESULTS']


def test_one_primary_file_is_a_hard_failure(monkeypatch,tmp_path):
    m=composition(monkeypatch,tmp_path);folder=tmp_path/'evidence';folder.mkdir()
    (folder/'b155_validation.json').write_text('{}')
    with pytest.raises(AssertionError,match='Incomplete primary evidence import'):
        m.tokens(lambda headers,rows:'table')


def test_current_sensor_control_requires_complete_audited_evidence(monkeypatch,tmp_path):
    path=ROOT/'docs/paper/current_tcn_results.py'
    spec=importlib.util.spec_from_file_location('current_tcn_reporting_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,'HERE',tmp_path)
    assert 'pending' in m.tokens(lambda headers,rows:'table')['CURRENT_TCN_RESULTS']
    folder=tmp_path/'evidence';folder.mkdir()
    (folder/'b156_current_tcn.json').write_text('{}')
    with pytest.raises(AssertionError,match='Incomplete B156 evidence import'):
        m.tokens(lambda headers,rows:'table')
