"""Unchanged EpICL estimator on a fresh repaired-producer attempt."""
from pathlib import Path
import importlib.util,argparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('frozen_epicl_worker',HERE.parent/'b138_epicl/worker.py');W=importlib.util.module_from_spec(spec);spec.loader.exec_module(W)
W.OUT=ROOT/'data/.b144'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',required=True);p.add_argument('--weights',required=True);a=p.parse_args();W.main(a.unit,a.weights)
