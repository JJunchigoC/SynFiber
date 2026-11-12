"""Learned junction pairing (cottoncross/pairing_model.py): data, training and evaluation.

BCFX-Net checkpoints (Table 2, seeds 42-44) stay frozen.  For each seed, the junctions that
the adopted junction-aware construction builds on that seed's predictions are recorded on
the regenerated corpus (data/ablation_v1), with same-fiber labels from the instance maps.
One pairing network per seed is trained on the 4,096 training canvases; the epoch is chosen
by validation loss and the unmatched-port cost by validation trajectory F1; the 512 test
canvases are scored once.  Junction construction is identical in every variant, so only
the pairing decision differs.

    python -X utf8 scripts/tools/pairing_train.py extract
    python -X utf8 scripts/tools/pairing_train.py train
    python -X utf8 scripts/tools/pairing_train.py select
    python -X utf8 scripts/tools/pairing_train.py test
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts/tools'))
from junction_graph_eval import ADOPTED, COSTS, DATA, binarise, graph_record, load_truth  # noqa: E402
from cottoncross import junction_graph  # noqa: E402
from cottoncross.artifacts import fresh_directory
from cottoncross.parallel import worker_pool
from cottoncross.pairing_features import (canvas_stack, instance_lookup, junction_inputs,  # noqa: E402
                                          pair_labels)

CACHE = ROOT/'outputs/pairing_cache_bounded'
RUNS = ROOT/'runs'
PAIR_RUNS = ROOT/'runs/pairing_retrained'
OUT = ROOT/'results/recomputed_junction_pairing'
SEEDS = (42, 43, 44)
UNMATCHED_GRID = (0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0)
# The implementation's default embedding weights (linking.COSTS), untuned: a no-training reference.
EMBEDDING_COSTS = dict(COSTS, embedding=1.2, overlap=0.35)
KEEP = ('mask', 'center', 'joint', 'moments', 'overlap', 'embed')
TRAIN = dict(width=32, epochs=40, batch=512, lr=2e-3, weight_decay=1e-4, warmup=300)


def rows_for(split, limit=None):
    from cottoncross.common import load_json
    return [r for r in load_json(DATA/'manifest.json') if r['split'] == split][:limit]


def predictions(seed, rows):
    """Yield (row, gray, compact bundle) with the frozen BCFX-Net checkpoint of `seed`."""
    from cottoncross.common import read_image
    from cottoncross.predict import load_model, predict
    model, device = load_model(RUNS/f'bcfxnet_s{seed}'/'best.pt')
    for row in rows:
        gray = read_image(DATA/row['image'], True)
        bundle = predict(gray, model, device, tile=min(384, row['size']), stride=min(288, row['size']))
        yield row, gray, {k: bundle[k].astype(np.float16) for k in KEEP}


# ----------------------------------------------------------------------------- extraction
class Recorder:
    """analyze hook that stores every junction's inputs and labels and keeps geometric pairing."""

    def __init__(self, bundle, gray, binary, lookup):
        self.stack, self.binary, self.lookup, self.examples = canvas_stack(bundle, gray), binary, lookup, []
        self.unmatched = 0.9

    def __call__(self, plist, centre, region, segments):
        if 2 <= len(plist) <= 12:
            ex = junction_inputs(self.stack, self.binary, plist, centre, region, segments)
            ex['labels'] = pair_labels(plist, self.lookup)
            if (ex['labels'] >= 0).any():
                self.examples.append(ex)
        return None


def extract_canvas(task):
    row, gray, arrays = task
    bundle = {k: v.astype(np.float32) for k, v in arrays.items()}
    binary = binarise(bundle).astype(np.uint8)
    lookup = instance_lookup(load_truth(row)['instance_id'])
    recorder = Recorder(bundle, gray, binary, lookup)
    junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS, pair_scorer=recorder)
    return row['id'], recorder.examples


def extract(seed, split, workers, limit=None):
    target = CACHE/f'bcfxnet_s{seed}'/f'{split}.npz'
    if target.exists():
        raise FileExistsError(f'Choose a new --cache; existing cache: {target}')
    rows = rows_for(split, limit)
    crops, arms, regions, counts, scalars, pairs, offsets, canvases = [], [], [], [], [], [], [], []
    n_arms = 0
    with worker_pool(workers) as pool:
        futures = [pool.submit(extract_canvas, task) for task in predictions(seed, rows)]
        for f in futures:
            cid, examples = f.result()
            for ex in examples:
                j = len(crops)
                offsets.append(n_arms)
                n_arms += len(ex['arms'])
                crops.append(ex['crop']); arms.append(ex['arms']); regions.append(ex['region'])
                counts.append(ex['arms'].sum(0).astype(np.uint8)); canvases.append(cid)
                n = len(ex['arms'])
                for a in range(n):
                    for b in range(a + 1, n):
                        if ex['labels'][a, b] >= 0:
                            pairs.append((j, a, b, int(ex['labels'][a, b]), len(scalars)))
                            scalars.append(np.stack([ex['scalars'][a, b], ex['scalars'][b, a]]))
    folder = CACHE/f'bcfxnet_s{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder/f'{split}.npz', crops=np.stack(crops), arms=np.concatenate(arms), regions=np.stack(regions),
             counts=np.stack(counts), offsets=np.array(offsets), pairs=np.array(pairs, np.int64),
             scalars=np.stack(scalars).astype(np.float32), canvases=np.array(canvases))
    labels = np.array([p[3] for p in pairs])
    print(f'bcfxnet_s{seed} {split}: {len(rows)} canvases, {len(crops)} junctions, {len(pairs)} labelled pairs, '
          f'{labels.mean():.3f} positive', flush=True)


# ----------------------------------------------------------------------------- training
def load_cache(seed, split, device):
    import torch
    z = np.load(CACHE/f'bcfxnet_s{seed}'/f'{split}.npz')
    t = lambda k, dtype=None: torch.from_numpy(z[k] if dtype is None else z[k].astype(dtype)).to(device)
    return dict(crops=t('crops'), arms=t('arms', np.uint8), regions=t('regions', np.uint8), counts=t('counts'),
                offsets=t('offsets'), pairs=t('pairs'), scalars=t('scalars'))


def batches(data, order, size, swap_rng=None):
    import torch
    from cottoncross.pairing_model import assemble
    for k in range(0, len(order), size):
        idx = order[k:k+size]
        p = data['pairs'][idx]
        j, a, b, y, s = p[:, 0], p[:, 1], p[:, 2], p[:, 3].float(), p[:, 4]
        swap = (torch.rand(len(idx), device=p.device) < .5) if swap_rng else torch.zeros(len(idx), dtype=torch.bool,
                                                                                         device=p.device)
        a2, b2 = torch.where(swap, b, a), torch.where(swap, a, b)
        x = assemble(data['crops'], data['arms'], data['counts'], data['regions'], j, a2, b2, data['offsets'])
        sc = data['scalars'][s, swap.long()]
        if swap_rng:
            x = augment(x)
        yield x, sc, y


# Context channel order (pairing_features.canvas_stack): 4-7 are cos2t, sin2t, cos4t, sin4t.
COS2, SIN2, SIN4 = 4, 5, 7


def augment(x):
    """Random 90-degree rotation and flip of a batch, with orientation moments transformed.

    A quarter turn shifts every fiber direction t by 90 degrees (cos2t, sin2t change sign);
    a mirror maps t to -t (sin2t, sin4t change sign).  Embeddings and scalars are invariant.
    """
    import torch
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if k % 2:
        x[:, COS2] = -x[:, COS2]
        x[:, SIN2] = -x[:, SIN2]
    if bool(torch.rand(1) < .5):
        x = x.flip(3)
        x[:, SIN2] = -x[:, SIN2]
        x[:, SIN4] = -x[:, SIN4]
    return x


def evaluate_loss(model, data):
    import torch
    import torch.nn.functional as F
    model.eval()
    losses, correct, n = [], 0, 0
    order = torch.arange(len(data['pairs']), device=data['pairs'].device)
    with torch.no_grad():
        for x, s, y in batches(data, order, 2048):
            logit = (model(x, s))
            losses.append(F.binary_cross_entropy_with_logits(logit, y, reduction='sum').item())
            correct += int(((logit > 0).float() == y).sum())
            n += len(y)
    return sum(losses)/n, correct/n


def train(seed):
    folder = fresh_directory(PAIR_RUNS/f'pairing_bcfxnet_s{seed}')
    import torch
    import torch.nn.functional as F
    from cottoncross.pairing_model import PairNet
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr, va = load_cache(seed, 'train', device), load_cache(seed, 'val', device)
    model = PairNet(width=TRAIN['width']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['lr'], weight_decay=TRAIN['weight_decay'])
    steps = TRAIN['epochs'] * math.ceil(len(tr['pairs']) / TRAIN['batch'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k+1)/TRAIN['warmup'])
                                              * 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    log, best = [], None
    gen = torch.Generator(device=device).manual_seed(seed)
    began = time.time()
    for epoch in range(TRAIN['epochs']):
        model.train()
        order = torch.randperm(len(tr['pairs']), device=device, generator=gen)
        total, n = 0.0, 0
        for x, s, y in batches(tr, order, TRAIN['batch'], swap_rng=True):
            loss = F.binary_cross_entropy_with_logits(model(x, s), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(y); n += len(y)
        val_loss, val_acc = evaluate_loss(model, va)
        log.append(dict(epoch=epoch+1, train_loss=total/n, val_loss=val_loss, val_accuracy=val_acc,
                        seconds=round(time.time()-began, 1)))
        print(f'  s{seed} epoch {epoch+1:2d} train {total/n:.4f} val {val_loss:.4f} acc {val_acc:.4f}', flush=True)
        if best is None or val_loss < best['val_loss']:
            best = log[-1]
            torch.save(dict(model=model.state_dict(), config=dict(model=dict(width=TRAIN['width']), train=TRAIN,
                                                                  seed=seed, selected=best)), folder/'best.pt')
    (folder/'training_log.json').write_text(json.dumps(dict(log=log, selected=best, train_pairs=len(tr['pairs']),
                                                            val_pairs=len(va['pairs'])), indent=1), encoding='utf-8')
    print(f'bcfxnet_s{seed}: selected epoch {best["epoch"]} (val loss {best["val_loss"]:.4f}, '
          f'pair accuracy {best["val_accuracy"]:.4f})', flush=True)


# ----------------------------------------------------------------------------- evaluation
def geometric_canvas(task):
    tag, row, gray, arrays = task
    bundle = {k: v.astype(np.float32) for k, v in arrays.items()}
    binary = binarise(bundle).astype(np.uint8)
    truth = load_truth(row)
    out = {}
    for name, method, costs in (('adopted', 'angle_joint', COSTS), ('adopted+embedding', 'cfx', EMBEDDING_COSTS)):
        began = time.perf_counter()
        sk, graph = junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, method=method, costs=costs,
                                           margin_threshold=0.0)
        out[name] = graph_record(sk, graph, truth, 1000*(time.perf_counter()-began))
    return tag, row['id'], row['case'], out


def evaluate(split, unmatched_values, workers, limit=None, seeds=SEEDS):
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    from cottoncross.pairing_model import PairScorer, load_pairnet
    rows = rows_for(split, limit)
    records = {}
    with worker_pool(workers) as pool:
        futures = []
        for seed in seeds:
            tag = f'bcfxnet_s{seed}'
            pairnet, _ = load_pairnet(PAIR_RUNS/f'pairing_{tag}'/'best.pt', device)
            for row, gray, arrays in predictions(seed, rows):
                futures.append(pool.submit(geometric_canvas, (tag, row, gray, arrays)))
                bundle = {k: v.astype(np.float32) for k, v in arrays.items()}
                binary = binarise(bundle).astype(np.uint8)
                truth = load_truth(row)
                rec = records.setdefault((tag, row['id']), dict(tag=tag, id=row['id'], case=row['case'],
                                                               fibers=int(sum(m.sum() >= 8 for m in truth['instances'])),
                                                               variants={}))
                for u in unmatched_values:
                    began = time.perf_counter()
                    scorer = PairScorer(pairnet, device, bundle, gray, binary, u)
                    sk, graph = junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS,
                                                       pair_scorer=scorer)
                    rec['variants'][f'adopted+learned(u={u})'] = graph_record(sk, graph, truth,
                                                                              1000*(time.perf_counter()-began))
            print(f'{tag}: {split} scored ({len(rows)} canvases)', flush=True)
        for f in futures:
            tag, cid, case, out = f.result()
            records[(tag, cid)]['variants'].update(out)
    return list(records.values())


def pooled(records, name):
    v = [r['variants'][name] for r in records]
    s = lambda k: sum(x[k] for x in v)
    itp, ifp, ifn = s('inst_tp'), s('inst_fp'), s('inst_fn')
    tp, fp, fn = s('graph_tp'), s('graph_fp'), s('graph_fn')
    return dict(pair_accuracy=s('pairs_correct')/max(s('pairs'), 1), correct_pairs=s('pairs_correct'),
                committed_pairs=s('pairs'), trajectory_f1=2*itp/max(2*itp+ifp+ifn, 1),
                trajectory_recall=itp/max(itp+ifn, 1), trajectory_precision=itp/max(itp+ifp, 1),
                traces_per_fiber=s('traces')/max(sum(r['fibers'] for r in records), 1),
                crossing_recall=tp/max(tp+fn, 1), crossing_precision=tp/max(tp+fp, 1),
                untraced_skeleton=s('untraced')/max(s('skeleton'), 1),
                ms_per_image=float(np.mean([x['ms'] for x in v])))


def summarise(records):
    by_tag = defaultdict(list)
    for r in records:
        by_tag[r['tag']].append(r)
    tags = sorted(by_tag)
    names = list(records[0]['variants'])
    out = {}
    for name in names:
        seeds = [pooled(by_tag[t], name) for t in tags]
        out[name] = {k: dict(per_seed=[s[k] for s in seeds], mean=float(np.mean([s[k] for s in seeds])),
                             sd=float(np.std([s[k] for s in seeds], ddof=1)) if len(seeds)>1 else None) for k in seeds[0]}
    return dict(seeds=tags, variants=out)


def by_case(records, names):
    by_tag = defaultdict(list)
    for r in records:
        by_tag[r['tag']].append(r)
    cases = sorted({r['case'] for r in records} - {'empty'})
    return {c: {n: {k: float(np.mean([pooled([r for r in by_tag[t] if r['case'] == c], n)[k] for t in by_tag]))
                    for k in ('pair_accuracy', 'trajectory_f1')} for n in names} for c in cases}


def image_level(records, a, b):
    f1 = lambda v: 2*v['inst_tp']/max(2*v['inst_tp']+v['inst_fp']+v['inst_fn'], 1)
    by_id = defaultdict(list)
    for r in records:
        by_id[r['id']].append(f1(r['variants'][b]) - f1(r['variants'][a]))
    gain = np.array([np.mean(v) for v in by_id.values()])
    return dict(improved=int((gain > 1e-9).sum()), worse=int((gain < -1e-9).sum()),
                unchanged=int((np.abs(gain) <= 1e-9).sum()), n=len(gain))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    present = [s for s in SEEDS if (PAIR_RUNS/f'pairing_bcfxnet_s{s}'/'best.pt').exists()]
    return dict(checkpoints={f'pairing_bcfxnet_s{s}': sha(PAIR_RUNS/f'pairing_bcfxnet_s{s}'/'best.pt') for s in present},
                label_lookup='bounded-v1; opposite image borders do not wrap',
                segmentation={f'bcfxnet_s{s}': sha(RUNS/f'bcfxnet_s{s}'/'best.pt') for s in SEEDS},
                sources={p: sha(ROOT/p) for p in ('cottoncross/pairing_features.py', 'cottoncross/pairing_model.py', 'cottoncross/labels.py',
                                                  'cottoncross/junction_graph.py', 'scripts/tools/pairing_train.py')},
                manifest_sha256=sha(DATA/'manifest.json'), train=TRAIN, embedding_reference_costs=EMBEDDING_COSTS)


def show(summary):
    print(f'{"variant":24s} {"pairAcc":>8s} {"correct/committed":>18s} {"trajF1":>7s} {"tR":>6s} {"tP":>6s} {"tr/fib":>6s}')
    for name, v in summary['variants'].items():
        m = lambda k: v[k]['mean']
        print(f'{name:24s} {m("pair_accuracy"):8.4f} {m("correct_pairs"):8.0f}/{m("committed_pairs"):<8.0f} '
              f'{m("trajectory_f1"):7.4f} {m("trajectory_recall"):6.3f} {m("trajectory_precision"):6.3f} '
              f'{m("traces_per_fiber"):6.2f}')


def main():
    global CACHE, PAIR_RUNS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['extract', 'train', 'select', 'test'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--workers', type=int, default=4, help='0 disables multiprocessing')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--cache', default=str(CACHE))
    parser.add_argument('--pair-runs', default=str(PAIR_RUNS))
    parser.add_argument('--out', default=str(OUT))
    args = parser.parse_args()
    CACHE, PAIR_RUNS, OUT = (ROOT/args.cache, ROOT/args.pair_runs, ROOT/args.out)
    if args.workers < 0: parser.error('--workers must be nonnegative')
    if args.stage in ('select', 'test'):
        fresh_directory(OUT/('val' if args.stage == 'select' else 'test'))
    if args.stage == 'extract':
        for seed in args.seeds:
            for split in ('train', 'val'):
                extract(seed, split, args.workers, args.limit)
    elif args.stage == 'train':
        for seed in args.seeds:
            train(seed)
    elif args.stage == 'select':
        records = evaluate('val', UNMATCHED_GRID, args.workers, args.limit, args.seeds)
        summary = summarise(records)
        learned = [n for n in summary['variants'] if n.startswith('adopted+learned')]
        best = max(learned, key=lambda n: (summary['variants'][n]['trajectory_f1']['mean'],
                                           summary['variants'][n]['pair_accuracy']['mean']))
        u = float(best.split('u=')[1].rstrip(')'))
        (OUT/'val').mkdir(parents=True, exist_ok=True)
        (OUT/'val'/'summary.json').write_text(json.dumps(dict(summary=summary, selected_unmatched=u,
                                                              seeds=args.seeds, rule='largest mean validation trajectory F1, '
                                                                   'then pair accuracy', provenance=provenance()),
                                                         indent=1), encoding='utf-8')
        (OUT/'val'/'per_image.json').write_text(json.dumps(records), encoding='utf-8')
        show(summary)
        print('selected unmatched cost', u)
    else:
        u = json.loads((OUT/'val'/'summary.json').read_text(encoding='utf-8'))['selected_unmatched']
        records = evaluate('test', (u,), args.workers, args.limit, args.seeds)
        summary = summarise(records)
        learned = f'adopted+learned(u={u})'
        result = dict(summary=summary, selected_unmatched=u, by_case=by_case(records, ['adopted', learned]),
                      image_level=dict(learned_vs_adopted=image_level(records, 'adopted', learned),
                                       embedding_vs_adopted=image_level(records, 'adopted', 'adopted+embedding')),
                      provenance=provenance())
        (OUT/'test').mkdir(parents=True, exist_ok=True)
        (OUT/'test'/'summary.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
        (OUT/'test'/'per_image.json').write_text(json.dumps(records), encoding='utf-8')
        show(summary)
        print(json.dumps(result['image_level']))


if __name__ == '__main__':
    main()
