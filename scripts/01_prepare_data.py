"""Generate the restored v1 corpus; use --test-only for the 512 test canvases."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.synthgen import generate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-only',action='store_true')
    p.add_argument('--out',default='data/synth_train')
    a=p.parse_args();out=(ROOT/a.out).resolve()
    if not out.is_relative_to(ROOT/'data') or out==ROOT/'data':p.error('output must be under data/')
    if out.exists() and any(out.iterdir()):p.error('output is not empty; select a new --out directory')
    cfg=json.loads((ROOT/'configs/synthetic.json').read_text())
    if a.test_only:cfg['counts']=[0,0,512]
    generate(real=str(ROOT/'data/real'),out=str(out),**cfg)
if __name__=='__main__':main()
