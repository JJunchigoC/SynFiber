"""Recompute all 192 photo/backbone count posteriors from evidence and held-out fits.

This is a numerical audit, not a rerun of image inference or model fitting.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cottoncross.artifacts import fresh_directory
from cottoncross.common import load_json, save_json
from cottoncross.counting.api import SEEDS, analyse, load_ensemble


def verify(root=ROOT):
    root = Path(root)
    scores, hashes = {}, {}
    def read(path):
        path = root/path
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        return load_json(path)
    scope = read('configs/count_scope.json')
    corrections = scope['reference_corrections']
    for backbone in ('bcfxnet','resunet','cfxnet'):
        archived = read(f'results/counting/{backbone}.json')
        evidence = [{r['id']:r for r in read(f'results/counting/evidence/{backbone}_s{s}.json')
                     if r['set'] == 'real'} for s in SEEDS]
        folds = {}
        for group in sorted(set(archived['groups'])):
            path = f'results/counting/models/{backbone}/nested_{group}.json'
            read(path)
            folds[group] = load_ensemble(root/path, backbone)
        results, errors = [], []
        for i, (photo, group, truth) in enumerate(zip(archived['ids'], archived['groups'], archived['truth'])):
            models, payload = folds[group]
            if photo in payload['train_ids']:
                raise AssertionError('Calibration leakage: '+photo)
            measurements = [e[photo] for e in evidence]
            expected_truth = lambda e: corrections.get(photo, {}).get('new', e['truth'])
            if any(expected_truth(e) != truth or e['group'] != group for e in measurements):
                raise AssertionError('Evidence identity mismatch: '+photo)
            result = analyse(measurements, models)
            error = float(np.max(np.abs(np.asarray(result['seed_posteriors'])-archived['seed_posteriors'][i])))
            np.testing.assert_allclose(result['seed_posteriors'], archived['seed_posteriors'][i], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(result['posterior'], archived['mixture_posterior'][i], atol=1e-12, rtol=1e-12)
            results.append(result['count']); errors.append(error)
        y, pred = np.asarray(archived['truth']), np.asarray(results)
        scores[backbone] = dict(n=len(y), correct=int((y==pred).sum()), accuracy=float((y==pred).mean()),
                                mae=float(np.abs(y-pred).mean()), maximum_posterior_error=max(errors),
                                heldout_disjoint=True)
    return dict(scope='saved evidence + held-out calibration; no image inference or refitting',
                reference_revision='configs/count_scope.json; raw evidence labels are preserved',
                scores=scores, sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='Optional new report directory')
    args = parser.parse_args()
    report = verify()
    for name, score in report['scores'].items(): print(name, score)
    if args.out: save_json(fresh_directory(ROOT/args.out)/'verification.json', report)


if __name__ == '__main__': main()
