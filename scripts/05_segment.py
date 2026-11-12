"""Segment and trace one photograph using the PDF's configuration-S pipeline."""
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.artifacts import fresh_directory
from cottoncross.common import save_json,write_image
from cottoncross.image_io import load_input
from cottoncross.pairing_model import load_pairnet
from cottoncross.tracing import trace,json_ready
from cottoncross.predict import load_model,predict,classical,postprocess,overlay
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--checkpoint',default='runs/bcfxnet_s42/best.pt')
    p.add_argument('--classical',action='store_true')
    p.add_argument('--device',default='auto')
    p.add_argument('--roi',choices=['auto','manifest','none'],default='auto')
    p.add_argument('--tracing',choices=['auto','basic','reconstructed','pairnet'],default='auto')
    p.add_argument('--pair-checkpoint',help='Matching PairNet checkpoint; inferred from BCFX seed when omitted')
    a=p.parse_args();gray,metadata=load_input(ROOT/a.input,a.roi)
    if a.classical:bundle,_=classical(gray)
    else:
        model,device=load_model(ROOT/a.checkpoint,a.device);bundle=predict(gray,model,device)
    method=a.tracing
    if method=='auto':method='pairnet' if not a.classical and model.arch=='bcfxnet' else 'basic'
    if method=='pairnet':
        if a.classical or model.arch!='bcfxnet':p.error('PairNet was trained for BCFX-Net configuration S')
        seed=int(model.config['seed'])
        checkpoint=ROOT/a.pair_checkpoint if a.pair_checkpoint else ROOT/f'runs/pairing_bcfxnet_s{seed}/best.pt'
        pairnet,pair_config=load_pairnet(checkpoint,device)
        if pair_config.get('seed')!=seed:p.error('PairNet and segmentation checkpoint seeds must match')
        _,skeleton,graph=trace(gray,bundle,pairnet,device,seed=seed)
    elif method=='reconstructed':
        if a.classical:p.error('Reconstruction requires learned crossing maps')
        _,skeleton,graph=trace(gray,bundle,seed=int(model.config['seed']))
    else:
        _,skeleton,graph=postprocess(bundle,gray)
        graph['pipeline']='basic'
    out=fresh_directory(ROOT/a.out)
    write_image(out/'mask.png',(bundle['mask']>.5).astype('uint8')*255)
    write_image(out/'centerline.png',(skeleton>0).astype('uint8')*255)
    write_image(out/'overlay.png',overlay(gray,skeleton,graph))
    save_json(out/'tracks.json',json_ready(graph))
    save_json(out/'metadata.json',dict(metadata,configuration='S',tracing=method,
                                      checkpoint=None if a.classical else str(ROOT/a.checkpoint)))
    print(out)
if __name__=='__main__':main()
