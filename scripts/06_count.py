"""Count photographs using configuration C and the PDF's three-seed FiberCount model."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.artifacts import fresh_directory
from cottoncross.common import save_json, write_image
from cottoncross.image_io import load_input
from cottoncross.config_c.inference import load_model
from cottoncross.counting.api import (SEEDS, analyse, calibration_for_image, load_ensemble,
                                      measure_image, serial_evidence)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='Photograph or directory of photographs')
    p.add_argument('--out',required=True,help='New directory under outputs/')
    p.add_argument('--backbone',choices=['bcfxnet','resunet','cfxnet'],default='bcfxnet')
    p.add_argument('--checkpoints',default='runs/config_c')
    p.add_argument('--calibration',default='auto',help='auto: held-out batch fit for study photos, deployment fit for new photos')
    p.add_argument('--roi',choices=['auto','manifest','none'],default='auto')
    p.add_argument('--device',default='auto')
    p.add_argument('--tau',type=float,help='Optional operator-selected review threshold; the PDF fixes none')
    a=p.parse_args()
    if a.tau is not None and not 0 <= a.tau <= 1:p.error('--tau must be in [0,1]')
    src=ROOT/a.input
    types={'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}
    paths=[src] if src.is_file() else sorted(q for q in src.rglob('*') if q.suffix.lower() in types)
    if not paths:p.error('No input photographs found')
    checkpoints=[ROOT/a.checkpoints/f'{a.backbone}_s{s}/best.pt' for s in SEEDS]
    for ck in checkpoints:
        if not ck.is_file():p.error(f'Missing configuration-C checkpoint: {ck}')
    out=fresh_directory(ROOT/a.out)
    networks=[load_model(ck,a.device) for ck in checkpoints]
    for (model,_),seed in zip(networks,SEEDS):
        if model.config['seed'] != seed or model.config['arch'] != a.backbone:
            raise ValueError('Checkpoint seed/backbone does not match the requested ensemble')
    records=[]
    for i,path in enumerate(paths):
        gray,metadata=load_input(path,a.roi)
        calibration=(calibration_for_image(ROOT/'results/counting/models'/a.backbone,metadata)
                     if a.calibration=='auto' else ROOT/a.calibration)
        models,payload=load_ensemble(calibration,a.backbone)
        measured=measure_image(gray,networks)
        result=analyse(measured,models,a.tau)
        result.update(metadata,input=str(path),backbone=a.backbone,configuration='C',
                      calibration=str(calibration),calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
                      used_for_calibration=bool(metadata['registered'] and metadata['id'] in payload.get('train_ids',[])),
                      seeds=list(SEEDS), evidence=[serial_evidence(e) for e in measured])
        records.append(result)
        overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        overlay[measured[0]['skeleton']]=(255,200,20)
        write_image(out/f'{i:04d}_{path.stem}_counted_centerline.png',overlay)
        print(path.name,'count=',result['count'],'confidence=',result['confidence'],flush=True)
    save_json(out/'predictions.json',records)
    with (out/'counts.csv').open('w',newline='',encoding='utf-8') as stream:
        keys=['id','input','count','confidence','review','status','used_for_calibration']
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader();writer.writerows(records)


if __name__=='__main__':main()
