"""Evaluate six publication metrics with the retained v1 scoring pipeline."""
import argparse
from pathlib import Path
import numpy as np
from .artifacts import fresh_directory
from .common import load_json, read_image, save_json
from .metrics import overlap_scores, cldice, centerline_f1, binary_confusion
from .predict import classical, load_model, postprocess, predict

METRICS = ('dice', 'iou', 'precision', 'recall', 'cldice', 'centerline_f1_2px')


def evaluate_split(checkpoint, data='data/synth_train', split='test',
                   out='results/eval', limit=None, device='auto'):
    root = Path(data)
    rows = [r for r in load_json(root/'manifest.json') if r['split'] == split]
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        rows = rows[:limit]
    if not rows:
        raise ValueError(f'no images in split {split}')
    model, dev = load_model(checkpoint, device) if checkpoint else (None, None)
    output = fresh_directory(out)
    records = []
    for row in rows:
        gray = read_image(root/row['image'], True)
        with np.load(root/row['target']) as target:
            mask = target['mask'] > 0
            instances = target['instances']
            center = np.max(instances, axis=0) > 0 if len(instances) else np.zeros_like(mask)
        bundle = (predict(gray, model, dev, tile=min(384, row['size']),
                          stride=min(288, row['size'])) if model is not None
                  else classical(gray)[0])
        _, skeleton, _ = postprocess(bundle, gray)
        pred = bundle['mask'] > 0.5
        records.append(dict(id=row['id'], **overlap_scores(pred, mask),
                            pixel_confusion=binary_confusion(pred, mask).tolist(),
                            cldice=cldice(pred, mask),
                            centerline_f1_2px=centerline_f1(skeleton, center, 2)))
    summary = dict(n_images=len(records), split=split,
                   pixel_confusion_sum=np.sum([r['pixel_confusion'] for r in records],
                                              axis=0, dtype=np.int64).tolist(),
                   pixel_confusion_order=dict(rows='reference', columns='prediction',
                                              classes=['background', 'fiber']),
                   mean={key:float(np.mean([r[key] for r in records])) for key in METRICS},
                   checkpoint=str(checkpoint) if checkpoint else None,
                   protocol='v1: mask > 0.5 for Dice/clDice; joint center/mask threshold and historical skeleton for F1, tolerance 2 px')
    save_json(output/'per_image.json', records)
    save_json(output/'metrics.json', summary)
    print(summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--checkpoint')
    mode.add_argument('--baseline', action='store_true')
    parser.add_argument('--data', default='data/synth_train')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    evaluate_split(args.checkpoint, args.data, args.split, args.out, args.limit, args.device)
