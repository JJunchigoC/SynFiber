"""Train a new v1 run from its original configuration; archived runs remain intact."""
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.trainer import run
TAGS=[f'{m}_s{s}' for m in ('bcfxnet','resunet','cfxnet') for s in (42,43,44)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',required=True,choices=TAGS)
    p.add_argument('--synth',default='data/synth_train')
    p.add_argument('--out',required=True,help='new directory under runs/')
    a=p.parse_args()
    run(str(ROOT/'configs'/f'{a.only}.json'),synth=str(ROOT/a.synth),out=str(ROOT/a.out))
if __name__=='__main__':main()
