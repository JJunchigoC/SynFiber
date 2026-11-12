"""Fit the PDF's count model to new photo-level reference counts (no pixel labels).

Input evidence is predictions.json from 06_count.py. CSV columns: id,count,group.
An optional held-out group is excluded before fitting all three seed models.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cottoncross.artifacts import fresh_directory
from cottoncross.common import load_json, save_json
from cottoncross.counting.api import SEEDS, CLASSES, analyse, validate_evidence
from cottoncross.counting.geocount import CountModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', required=True, help='predictions.json from 06_count.py')
    p.add_argument('--labels', required=True, help='CSV with id,count,group')
    p.add_argument('--out', required=True, help='New output directory')
    p.add_argument('--holdout-group', help='Group excluded from calibration and evaluated afterwards')
    a = p.parse_args()
    records = load_json(ROOT/a.evidence)
    with (ROOT/a.labels).open(encoding='utf-8-sig', newline='') as stream:
        labels = list(csv.DictReader(stream))
    if not records or not labels: p.error('Evidence and labels must be nonempty')
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records) or len({r['id'] for r in labels}) != len(labels):
        p.error('Photo IDs must be unique')
    backbones = {r['backbone'] for r in records}
    if len(backbones) != 1 or any(r.get('configuration') != 'C' for r in records):
        p.error('Use one configuration-C backbone for the entire calibration')
    rows = []
    for label in labels:
        if label['id'] not in by_id: p.error('Missing evidence for '+label['id'])
        n = float(label['count'])
        if not np.isfinite(n) or not 1 <= n <= 15 or int(n) != n:
            p.error('Reference counts must be integers in 1..15')
        record = by_id[label['id']]
        ev = record['evidence']
        if len(ev) != 3: p.error('Each photo needs three seed measurements')
        validate_evidence(ev)
        if any(e['length'] <= 0 for e in ev): p.error('No retained centerline: '+label['id'])
        rows.append(dict(id=label['id'], count=int(n), group=label['group'], evidence=ev))
    train = [r for r in rows if a.holdout_group is None or r['group'] != a.holdout_group]
    test = [r for r in rows if a.holdout_group is not None and r['group'] == a.holdout_group]
    if len(train) < 3: p.error('Need at least three calibration photographs')
    if a.holdout_group is not None and not test: p.error('Held-out group has no photographs')
    out = fresh_directory(ROOT/a.out)
    models = []
    for j, seed in enumerate(SEEDS):
        print('Fitting seed', seed, 'on', len(train), 'photographs', flush=True)
        models.append(CountModel().fit([dict(r['evidence'][j], ends=r['evidence'][j].get('ends', 0))
                                        for r in train], [r['count'] for r in train]))
    payload = dict(type='geocount-ensemble', backbone=next(iter(backbones)), seeds=list(SEEDS),
                   classes=CLASSES.tolist(), models=[m.to_json() for m in models],
                   train_ids=[r['id'] for r in train], train_counts=[r['count'] for r in train],
                   protocol='held-out group' if test else 'deployment fit; no test score',
                   heldout_group=a.holdout_group, temperature=1.0,
                   fit_diagnostics=[m.fit_diagnostics for m in models],
                   sources={str(x):hashlib.sha256((ROOT/x).read_bytes()).hexdigest()
                            for x in (a.evidence,a.labels)})
    save_json(out/'calibration.json', payload)
    if test:
        results = [dict(id=r['id'], truth=r['count'], **analyse(r['evidence'], models)) for r in test]
        save_json(out/'heldout_predictions.json', results)
        print('Held-out accuracy:', np.mean([r['count'] == r['truth'] for r in results]))
    print(out/'calibration.json')


if __name__ == '__main__': main()
