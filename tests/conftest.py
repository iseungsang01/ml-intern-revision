"""Use the relocated real CSV directory for existing dataset integration tests."""
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
raw=ROOT/'data/raw/ces'
had_docs=(ROOT/'docs').exists()
had_data={p.name for p in (ROOT/'data').iterdir()}
if raw.is_dir():
    os.environ.setdefault('CES_DATA_DIR',str(raw))


def pytest_sessionfinish(session,exitstatus):
    """Archive only empty directories created by legacy test imports this run."""
    candidates=[];docs=ROOT/'docs'
    if not had_docs and docs.is_dir():candidates.append(docs)
    candidates.extend(p for p in (ROOT/'data').iterdir() if p.name not in had_data and p.name.startswith('.') and p.is_dir())
    for source in candidates:
        if source.is_symlink() or source.is_junction():continue
        if any(p.is_file() or p.is_symlink() or p.is_junction() for p in source.rglob('*')):continue
        target=ROOT/'data/maintenance/test_generated_empty_dirs'/str(time.time_ns())/source.name
        assert source.resolve().is_relative_to(ROOT.resolve()) and target.resolve().is_relative_to(ROOT.resolve())
        target.parent.mkdir(parents=True,exist_ok=True);source.rename(target)
