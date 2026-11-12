"""Recompute the selected PDF's archived segmentation, tracing and counting tables.

Default execution only writes results/summary/selected_pdf_report.json.
Use --supplementary to additionally rebuild the existing metric/ablation supplements.
The authoritative root PDF is never edited or rebuilt by this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODELS={'bcfxnet':'BCFX-Net (ours)','resunet':'ResUNet','cfxnet':'CFX-Net','classical':'Classical'}
METRICS={'dice':'Dice','cldice':'clDice','centerline_f1_2px':'Centerline F1'}

def collect():
    historical=json.loads((ROOT/'results/summary/historical_reference.json').read_text())
    output=[];hashes={};ids=None
    for model,label in MODELS.items():
        tags=[model] if model=='classical' else [f'{model}_s{s}' for s in (42,43,44)]
        old=next(r for r in historical if r['architecture']==model);values=[]
        for tag in tags:
            path=ROOT/'results'/tag/'segmentation/per_image.json'
            records=json.loads(path.read_text());assert len(records)==512,tag
            current=[r['id'] for r in records]
            if ids is None:ids=current
            assert current==ids,tag
            values.append([np.mean([r[k] for r in records]) for k in METRICS])
            hashes[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        a=np.asarray(values);mean=a.mean(0);sd=a.std(0,ddof=1) if len(a)>1 else None
        for j,key in enumerate(('dice','cldice','centerline_f1')):
            assert abs(mean[j]-old[key]['mean'])<1e-12,(model,key)
            if sd is not None:assert abs(sd[j]-old[key]['sd'])<1e-12,(model,key,'sd')
        output.append(dict(model=model,label=label,seeds=len(tags),parameters=old['parameters'],
            mean=mean.tolist(),sd=None if sd is None else sd.tolist(),per_seed=a.tolist()))
    return output,hashes

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplementary', action='store_true')
    args = parser.parse_args()
    rows, hashes = collect()
    counting = {}
    for model in ('bcfxnet', 'resunet', 'cfxnet'):
        path = ROOT / 'results/counting' / (model + '.json')
        d = json.loads(path.read_text(encoding='utf-8'))
        y = np.asarray(d['truth'])
        posterior = np.asarray(d['seed_posteriors']).mean(1)
        if not np.allclose(posterior, d['mixture_posterior']):
            raise ValueError('Stored posterior differs from the three-seed mean')
        z = posterior.argmax(1) + 1
        counting[model] = dict(n=len(y), correct=int(sum(z == y)),
                              accuracy=float(np.mean(z == y)), mae=float(np.mean(abs(z-y))),
                              under=int(sum(z < y)), over=int(sum(z > y)))
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    tracing = {}
    for experiment in ('junction_graph', 'junction_pairing'):
        path = ROOT / 'results/paper_cea' / experiment / 'test/summary.json'
        tracing[experiment] = json.loads(path.read_text(encoding='utf-8'))
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = ROOT / 'results/summary/selected_pdf_report.json'
    out.write_text(json.dumps(dict(segmentation=rows, counting=counting,
                                   tracing=tracing, input_sha256=hashes), indent=2)+'\n', encoding='utf-8')
    if args.supplementary:
        from tools.metric_supplement import build as metrics
        from tools.module_ablation_report import build as ablation
        metrics()
        ablation()
    print(out)
    print('Count accuracy:', {k: v['correct'] for k,v in counting.items()}, '/ 64')


if __name__ == '__main__':
    main()
