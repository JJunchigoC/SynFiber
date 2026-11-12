"""Evaluate the v1 checkpoint or classical baseline into a NEW result directory."""
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.evaluate import evaluate_split
TAGS=[f'{m}_s{s}' for m in ('bcfxnet','resunet','cfxnet') for s in (42,43,44)]+['classical']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',required=True,choices=TAGS)
    p.add_argument('--data',default='data/synth_train')
    p.add_argument('--out',required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    checkpoint=None if a.only=='classical' else ROOT/'runs'/a.only/'best.pt'
    evaluate_split(checkpoint,data=str(ROOT/a.data),out=str(ROOT/a.out),limit=a.limit,device=a.device)
if __name__=='__main__':main()
