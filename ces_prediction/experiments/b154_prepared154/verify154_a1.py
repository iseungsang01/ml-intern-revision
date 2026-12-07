"""Original independent verifier with the A1 qualified normalization source."""
import argparse
from pathlib import Path
import sys
import run154_a1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);a=p.parse_args()
    run154_a1.install(a.commit)
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'b154_cross_design'))
    import verify154
    verify154.main(a.commit)
