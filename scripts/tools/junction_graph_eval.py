"""Retained vs junction-aware crossing post-processing (cottoncross/junction_graph.py).

The nine Table-2 checkpoints (BCFX-Net, ResUNet and CFX-Net; seeds 42-44) each predict
the canvases of the regenerated corpus (data/ablation_v1) once, and every post-processing
variant scores that same prediction.  The original rendered benchmark is not retained.
BCFX-Net runs the cumulative ladder of steps.  ResUNet and CFX-Net run the retained and
the full pipeline, because a post-processing change has to be applied to every front end.
No parameter is tuned on these canvases.  Graph metrics are the archived ones
(cottoncross/graph_metrics.py).

    python -X utf8 scripts/tools/junction_graph_eval.py --split val --models bcfxnet --seeds 42
    python -X utf8 scripts/tools/junction_graph_eval.py --split test
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cottoncross import junction_graph, linking  # noqa: E402
from cottoncross.parallel import worker_pool
from cottoncross.graph_metrics import betti0_error, instance_scores, pair_accuracy, point_counts  # noqa: E402
from cottoncross.metrics import centerline_f1, overlap_scores  # noqa: E402

DATA = ROOT/'data/ablation_v1'
OUT = ROOT/'results/recomputed_junction_graph'
# Linker settings of the archived benchmark (configs/linker.json of source tree 16439b10).
COSTS = dict(angle=1.0, embedding=0.6, intensity=0.25, support=0.2, overlap=0.0, moments=0.1,
             unmatched=0.9)
THRESHOLDS = dict(center=0.40, mask=0.45)  # predict.DEFAULT_THRESHOLDS
ADOPTED = junction_graph.ADOPTED
REJECTED = tuple(s for s in junction_graph.STEPS if s not in ADOPTED)
# Adopted steps cumulatively; each step not adopted is added on top of the adopted set.
LADDER = ([('retained', None)] + [(f'+{s}', ADOPTED[:k+1]) for k, s in enumerate(ADOPTED)]
          + [(f'adopted+{s}', ADOPTED + (s,)) for s in REJECTED])
FULL = [('retained', None), ('+shared', ADOPTED)]
MODELS = ('bcfxnet', 'resunet', 'cfxnet')
KEEP = ('mask', 'center', 'joint', 'moments', 'overlap')


def binarise(bundle, min_size=10):
    """predict.binarise without importing torch into every worker (checked equal in main)."""
    binary = (bundle['center'] > THRESHOLDS['center']) & (bundle['mask'] > THRESHOLDS['mask'])
    labels, _ = ndi.label(binary, structure=np.ones((3, 3)))
    keep = np.bincount(labels.ravel()) >= min_size
    keep[0] = False
    return keep[labels]


def load_truth(row):
    with np.load(DATA/row['target']) as z:
        instances = z['instances'].copy()
        return dict(instances=instances, points=z['points'].reshape(-1, 2).copy(),
                    center=(np.max(instances, axis=0) if len(instances) else np.zeros_like(z['mask'])) > 0,
                    instance_id=z['instance_id'].copy(), mask=z['mask'] > 0)


def graph_record(sk, graph, truth, ms):
    """Graph metrics with bounded instance lookup and explicit unscored-pair counts."""
    traced = np.zeros(sk.shape, bool)
    for f in graph['fibers']:
        q = np.rint(np.asarray(f['points_xy'], float)).astype(int)
        traced[q[:, 1].clip(0, sk.shape[0]-1), q[:, 0].clip(0, sk.shape[1]-1)] = True
    untraced = int(((sk > 0) & ~ndi.binary_dilation(traced, iterations=2)).sum())
    graph_points = point_counts([j['xy'] for j in graph['joints'] if j['degree'] >= 4], truth['points'], 6)
    pairing = pair_accuracy(graph, truth['instance_id'])
    inst = instance_scores(graph['fibers'], truth['instances'])
    return dict(
        centerline_f1=centerline_f1(sk, truth['center'], 2), betti0=betti0_error(sk, truth['center'])[0],
        graph_tp=graph_points['tp'], graph_fp=graph_points['fp'], graph_fn=graph_points['fn'],
        pairs_correct=pairing['correct_pairs'], pairs=pairing['committed_pairs'],
        accepted_pairs=pairing['accepted_pairs'], unscored_pairs=pairing['unscored_pairs'],
        inst_tp=inst['tp'], inst_fp=inst['fp'], inst_fn=inst['fn'], traces=len(graph['fibers']),
        merged=graph.get('merged_stems', 0), peaks=graph.get('peak_junctions', 0), ms=ms,
        discarded=graph['rejected_branched_components'], untraced=untraced, skeleton=int((sk > 0).sum()))


def score(task):
    tag, row, arrays, gray, variants = task
    bundle = {k: v.astype(np.float32) for k, v in arrays.items()}
    binary = binarise(bundle).astype(np.uint8)
    truth = load_truth(row)
    record = dict(tag=tag, id=row['id'], case=row['case'], fibers=int(sum(m.sum() >= 8 for m in truth['instances'])),
                  crossings=int(len(truth['points'])), dice=overlap_scores(bundle['mask'] > 0.5, truth['mask'])['dice'],
                  variants={})
    for name, steps in variants:
        began = time.perf_counter()
        if steps is None:
            sk, graph = linking.analyze(binary, gray, bundle, method='angle_joint', costs=COSTS,
                                        margin_threshold=0.0, angle_limit=40.0)
        else:
            sk, graph = junction_graph.analyze(binary, gray, bundle, steps=steps, costs=COSTS)
        record['variants'][name] = graph_record(sk, graph, truth, 1000*(time.perf_counter()-began))
    return record


def pooled(records, name):
    v = [r['variants'][name] for r in records]
    s = lambda k: sum(x[k] for x in v)
    tp, fp, fn = s('graph_tp'), s('graph_fp'), s('graph_fn')
    itp, ifp, ifn = s('inst_tp'), s('inst_fp'), s('inst_fn')
    return dict(
        centerline_f1=float(np.mean([x['centerline_f1'] for x in v])),
        crossing_recall=tp/max(tp+fn, 1), crossing_precision=tp/max(tp+fp, 1),
        crossing_f1=2*tp/max(2*tp+fp+fn, 1),
        pair_accuracy=s('pairs_correct')/max(s('pairs'), 1), committed_pairs=s('pairs'),
        correct_pairs=s('pairs_correct'),
        trajectory_f1=2*itp/max(2*itp+ifp+ifn, 1), trajectory_recall=itp/max(itp+ifn, 1),
        trajectory_precision=itp/max(itp+ifp, 1),
        betti0_error=float(np.mean([x['betti0'] for x in v])),
        traces_per_fiber=s('traces')/max(sum(r['fibers'] for r in records), 1),
        merged_stems=s('merged'), peak_junctions=s('peaks'),
        canvases_discarding=sum(x['discarded'] > 0 for x in v), discarded_components=s('discarded'),
        untraced_skeleton=s('untraced')/max(s('skeleton'), 1),
        ms_per_image=float(np.mean([x['ms'] for x in v])))


def summarise(records):
    by_tag = defaultdict(list)
    for r in records:
        by_tag[r['tag']].append(r)
    summary = {}
    for model in MODELS:
        tags = sorted(t for t in by_tag if t.startswith(model))
        if not tags:
            continue
        names = list(by_tag[tags[0]][0]['variants'])
        entry = dict(seeds=tags, dice=[float(np.mean([r['dice'] for r in by_tag[t]])) for t in tags],
                     variants={}, by_case={})
        for name in names:
            seeds = [pooled(by_tag[t], name) for t in tags]
            entry['variants'][name] = {k: dict(per_seed=[s[k] for s in seeds], mean=float(np.mean([s[k] for s in seeds])),
                                               sd=float(np.std([s[k] for s in seeds], ddof=1)) if len(seeds) > 1 else None)
                                       for k in seeds[0]}
        adopted = f'+{ADOPTED[-1]}'  # the full adopted pipeline (not the last ladder entry)
        for case in sorted({r['case'] for r in records}):
            entry['by_case'][case] = {}
            for name in ('retained', adopted):
                seeds = [pooled([r for r in by_tag[t] if r['case'] == case], name) for t in tags]
                entry['by_case'][case][name] = {k: float(np.mean([s[k] for s in seeds]))
                                                for k in ('crossing_recall', 'crossing_precision',
                                                          'pair_accuracy', 'trajectory_f1')}
            entry['by_case'][case]['n_canvases'] = sum(r['case'] == case for r in by_tag[tags[0]])
        # Image-level trajectory F1, retained vs full, averaged over seeds.
        first, last = 'retained', adopted
        f1 = lambda v: 2*v['inst_tp']/max(2*v['inst_tp']+v['inst_fp']+v['inst_fn'], 1)
        ids = [r['id'] for r in by_tag[tags[0]]]
        gain = np.mean([[f1(r['variants'][last]) - f1(r['variants'][first]) for r in by_tag[t]] for t in tags], axis=0)
        entry['image_level_trajectory_f1'] = dict(improved=int((gain > 1e-9).sum()), worse=int((gain < -1e-9).sum()),
                                                  unchanged=int((np.abs(gain) <= 1e-9).sum()), n=len(ids))
        summary[model] = entry
    return summary


MISS_REASONS = ('centerline gap, no branch point', 'three-port junction', 'four-port junction 6-12 px away',
                'junction with two or fewer ports', 'no skeleton within 6 px', 'other')


def missed_reasons(task):
    """Why each reference crossing lacks a four-port junction within 6 px (retained and adopted)."""
    from cottoncross.topology import branch_count
    tag, row, arrays, gray, _ = task
    bundle = {k: v.astype(np.float32) for k, v in arrays.items()}
    binary = binarise(bundle).astype(np.uint8)
    with np.load(DATA/row['target']) as z:
        points = z['points'].reshape(-1, 2).copy()
        complete = z['points_complete'].reshape(-1).astype(bool).copy()
    peaks = junction_graph._peaks(bundle['joint'])
    out = {}
    for name, steps in FULL:
        if steps is None:
            sk, graph = linking.analyze(binary, gray, bundle, method='angle_joint', costs=COSTS,
                                        margin_threshold=0.0, angle_limit=40.0)
        else:
            sk, graph = junction_graph.analyze(binary, gray, bundle, steps=steps, costs=COSTS)
        branches = branch_count(sk) >= 3
        counts = {k: 0 for k in MISS_REASONS}
        counts.update(total=len(points), with_peak=0, clipped=0)
        for (x, y), whole in zip(points, complete):
            near = [(float(np.hypot(j['xy'][0]-x, j['xy'][1]-y)), j['degree']) for j in graph['joints']]
            near = [n for n in near if n[0] <= 12]
            if any(d <= 6 and deg >= 4 for d, deg in near):
                continue
            yi, xi = int(round(y)), int(round(x))
            window = (slice(max(0, yi-6), yi+7), slice(max(0, xi-6), xi+7))
            if not sk[window].any():
                reason = 'no skeleton within 6 px'
            elif any(deg >= 4 for _, deg in near):
                reason = 'four-port junction 6-12 px away'
            elif any(deg == 3 for _, deg in near):
                reason = 'three-port junction'
            elif near:
                reason = 'junction with two or fewer ports'
            elif not branches[window].any():
                reason = 'centerline gap, no branch point'
            else:
                reason = 'other'
            counts[reason] += 1
            counts['with_peak'] += any(np.hypot(p[1]-x, p[0]-y) <= 6 for p in peaks)
            counts['clipped'] += not whole
        out[name] = counts
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4, help='0 disables multiprocessing')
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--resummarise', action='store_true',
                        help='rebuild summary.json from the saved per_image.json without inference')
    parser.add_argument('--diagnose', action='store_true',
                        help='record why reference crossings are missed (BCFX-Net, retained and adopted)')
    args = parser.parse_args()
    from cottoncross.artifacts import fresh_directory
    if args.workers < 0: parser.error('--workers must be nonnegative')
    if not args.resummarise:
        fresh_directory(ROOT/args.out/args.split)
    if args.diagnose:
        import torch  # noqa: F401
        from cottoncross.common import load_json, read_image
        from cottoncross.predict import load_model, predict
        rows = [r for r in load_json(DATA/'manifest.json') if r['split'] == args.split][:args.limit]
        totals = {name: defaultdict(int) for name, _ in FULL}
        with worker_pool(args.workers) as pool:
            futures = []
            for seed in args.seeds:
                model, device = load_model(ROOT/'runs'/f'bcfxnet_s{seed}'/'best.pt')
                for row in rows:
                    gray = read_image(DATA/row['image'], True)
                    bundle = predict(gray, model, device, tile=384, stride=288)
                    arrays = {k: bundle[k].astype(np.float16) for k in KEEP}
                    futures.append(pool.submit(missed_reasons, (f'bcfxnet_s{seed}', row, arrays, gray, None)))
            for f in futures:
                for name, counts in f.result().items():
                    for k, v in counts.items():
                        totals[name][k] += v
        folder = Path(args.out)/args.split
        folder.mkdir(parents=True, exist_ok=True)
        report = dict(split=args.split, model='bcfxnet', seeds=args.seeds, reasons=list(MISS_REASONS),
                      pooled_over_seeds={n: dict(t) for n, t in totals.items()})
        (folder/'missed_crossings.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
        print(json.dumps(report['pooled_over_seeds'], indent=1))
        return
    if args.resummarise:
        folder = Path(args.out)/args.split
        saved = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        records = json.loads((folder/'per_image.json').read_text(encoding='utf-8'))
        saved['models'] = summarise(records)
        target = folder/'summary_recomputed.json'
        if target.exists(): raise FileExistsError(target)
        target.write_text(json.dumps(saved, indent=1), encoding='utf-8')
        print('resummarised', folder)
        return

    import torch  # noqa: F401  (only the main process runs the networks)
    from cottoncross.common import load_json, read_image
    from cottoncross.predict import binarise as retained_binarise, load_model, predict

    rows = [r for r in load_json(DATA/'manifest.json') if r['split'] == args.split][:args.limit]
    out = Path(args.out)/args.split
    out.mkdir(parents=True, exist_ok=True)
    records, futures, checked = [], [], False
    began = time.time()
    with worker_pool(args.workers) as pool:
        for model_name in args.models:
            for seed in args.seeds:
                tag = f'{model_name}_s{seed}'
                model, device = load_model(ROOT/'runs'/tag/'best.pt')
                variants = LADDER if model_name == 'bcfxnet' else FULL
                for row in rows:
                    gray = read_image(DATA/row['image'], True)
                    bundle = predict(gray, model, device, tile=min(384, row['size']),
                                     stride=min(288, row['size']))
                    if not checked:
                        assert np.array_equal(retained_binarise(bundle), binarise(bundle))
                        checked = True
                    arrays = {k: bundle[k].astype(np.float16) for k in KEEP}
                    futures.append(pool.submit(score, (tag, row, arrays, gray, variants)))
                print(f'{tag}: predicted {len(rows)} canvases ({time.time()-began:.0f} s)', flush=True)
                del model
        for f in futures:
            records.append(f.result())
    summary = summarise(records)
    provenance = dict(
        split=args.split, canvases=len(rows), data=str(DATA.relative_to(ROOT)),
        label_lookup='bounded-v1; opposite image borders do not wrap',
        manifest_sha256=sha(DATA/'manifest.json'), checkpoints={
            f'{m}_s{s}': sha(ROOT/'runs'/f'{m}_s{s}'/'best.pt') for m in args.models for s in args.seeds},
        sources={p: sha(ROOT/p) for p in ('cottoncross/junction_graph.py', 'cottoncross/linking.py',
                                          'cottoncross/topology.py', 'cottoncross/graph_metrics.py', 'cottoncross/labels.py',
                                          'scripts/tools/junction_graph_eval.py')},
        costs=COSTS, thresholds=THRESHOLDS, adopted=list(ADOPTED), not_adopted=list(REJECTED),
        ladder=[[n, list(s) if s else None] for n, s in LADDER],
        protocol='Each checkpoint predicts every canvas once; all variants score the same prediction. '
                 'Graph metrics as archived: degree>=4 junctions vs reference crossings within 6 px, '
                 'committed-pair accuracy by majority instance within 2 px, one-to-one trajectory F1 at '
                 'centerline F1>=0.5 (2 px). No parameter tuned on these canvases.',
        seconds=round(time.time()-began, 1))
    (out/'per_image.json').write_text(json.dumps(records), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(dict(provenance=provenance, models=summary), indent=1),
                                    encoding='utf-8')
    for model_name, entry in summary.items():
        print(f'\n{model_name}  Dice {np.mean(entry["dice"]):.4f}')
        print(f'{"variant":12s} {"clF1":>7s} {"xRec":>7s} {"xPrec":>7s} {"pairAcc":>8s} {"trajF1":>7s} {"betti0":>7s} {"tr/fib":>7s} {"ms":>5s}')
        for name, v in entry['variants'].items():
            m = lambda k: v[k]['mean']
            print(f'{name:12s} {m("centerline_f1"):7.4f} {m("crossing_recall"):7.3f} {m("crossing_precision"):7.3f} '
                  f'{m("pair_accuracy"):8.4f} {m("trajectory_f1"):7.4f} {m("betti0_error"):7.2f} '
                  f'{m("traces_per_fiber"):7.2f} {m("ms_per_image"):5.0f}')


if __name__ == '__main__':
    main()
