"""Junction-aware skeleton graph: the improved crossing post-processing.

The retained graph (linking.extract_graph) thins a thresholded centerline with
Zhang-Suen and defines junctions by the 3x3 crossing number.  On the archived benchmark
the crossing heatmap located 83% of reference crossings but the thinned graph had a
four-arm junction at only 48%.  Each step below addresses one measured failure and can
be switched on separately, so its effect can be measured rather than asserted:

``clean``    fill enclosed holes of at most 40 px before thinning.  Texture and twist
             leave holes that thin into small loops, each adding two false junctions.
``guohall``  Guo-Hall thinning (skimage.morphology.thin) instead of Zhang-Suen, which
             erases 2-px-thick diagonal lines and breaks exactly diagonal crossings.
``spurs``    prune end branches shorter than max(6 px, twice the local half-width)
             instead of a fixed 6 px, because boundary bumps scale with band width.
``stems``    thinning splits a crossing at angle phi into two three-branch vertices about
             w / sin(phi / 2) apart.  Two three-port junctions joined by a stem shorter than
             1.2 w / sin(7.5 deg) are merged when the merged junction pairs all four ports
             and its continuations intersect, i.e. when it is a crossing.
``peaks``    on network output the commonest failure is a gap: the occluded fiber's
             centerline stops short of the other fiber, leaving no junction or a three-port
             one.  Around each crossing-heatmap peak the junction region grows (10, 13, 16,
             20, 26 px) until it holds exactly four ports that form a crossing.  Port
             tangents at gap ends are noisy, so such junctions allow a 60 deg turn instead
             of 40 deg, as the earlier validated tracer did for crossings.
``locate``   a crossing junction is placed at the strongest heatmap peak inside it rather
             than at the mean of its branch pixels.
``shared``   stems predicted as shared strands (multiplicity >= 2) may be merged up to
             150 px, and every trace through a merged junction follows the stem path
             instead of a straight bridge, so both fibers keep the strand.
``tangent``  port direction fitted 6-34 px from the junction, beyond the zone that
             thinning distorts, instead of over the first 12 px.

Port costs, exact matching and the unmatched option are the retained ones from
linking.py.  With every step off, `analyze` reproduces linking.analyze.  On the
validation split `guohall`, `spurs` and `tangent` did not help network output (the band
is 3-4 px wide and crimped fibers bend within 34 px); ADOPTED lists the steps kept.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import thin

from . import linking
from .topology import branch_count, match_ports, ordered_component, zhang_suen
from .topology import prune_spurs as retained_prune

STEPS = ("clean", "guohall", "spurs", "stems", "peaks", "locate", "shared", "tangent")
ADOPTED = ("clean", "stems", "peaks", "locate", "shared")
HOLE_AREA = 40
STEM_FACTOR, STEM_MIN_ANGLE, STEM_CAP, SHARED_CAP = 1.2, 15.0, 80, 150
PEAK_RADII = (10, 13, 16, 20, 26)
PEAK_ANGLE = 60.0
EIGHT = np.ones((3, 3))


# ----------------------------------------------------------------------------- skeleton
def fill_small_holes(mask, area=HOLE_AREA):
    background, n = ndi.label(~mask)
    if not n:
        return mask
    sizes = np.bincount(background.ravel())
    border = np.unique(np.concatenate([background[0], background[-1],
                                       background[:, 0], background[:, -1]]))
    small = sizes <= area
    small[0] = False
    small[border] = False
    return mask | small[background]


def prune_spurs(sk, halfwidth=None, base=6, reach=24):
    """End-to-junction twigs up to `base` px, or twice the local half-width if given."""
    sk = sk.copy()
    for _ in range(2):
        counts = branch_count(sk)
        remove = []
        for y, x in np.argwhere(counts == 1):
            path, seen = [(int(y), int(x))], {(int(y), int(x))}
            for _ in range(reach + 1):
                y, x = path[-1]
                if len(path) > 1 and counts[y, x] >= 3:
                    limit = base if halfwidth is None else max(base, 2.0 * halfwidth[y, x])
                    if len(path) - 1 <= limit:
                        remove.extend(path[:-1])
                    break
                nexts = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        q = (y + dy, x + dx)
                        if (q in seen or not (0 <= q[0] < sk.shape[0] and 0 <= q[1] < sk.shape[1])
                                or not sk[q]):
                            continue
                        if dy and dx and (sk[y + dy, x] or sk[y, x + dx]):
                            continue
                        nexts.append(q)
                if len(nexts) != 1:
                    break
                path.append(nexts[0])
                seen.add(nexts[0])
        if not remove:
            break
        for p in remove:
            sk[p] = 0
    return sk


def _peaks(joint):
    return np.argwhere((joint == ndi.maximum_filter(joint, size=13)) & (joint > 0.5))


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _graph(sk, expanded, candidates, min_length, keep_plain):
    labels, _ = ndi.label(expanded, structure=EIGHT)
    cut = sk.copy()
    cut[expanded] = 0
    seg_labels, _ = ndi.label(cut, structure=EIGHT)
    sizes = np.bincount(seg_labels.ravel())
    segments, rejected = [], 0
    for i, box in enumerate(ndi.find_objects(seg_labels), 1):
        if box is None or sizes[i] < min_length:
            continue
        coords = np.argwhere(seg_labels[box] == i) + np.array([box[0].start, box[1].start])
        path, closed = ordered_component(coords)
        if path is None:
            rejected += 1
            continue
        segments.append(dict(id=len(segments), points_yx=path, closed=closed))
    centres = {}
    for j, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        region = labels[box] == j
        pts = np.argwhere(region & candidates[box])
        if not len(pts):
            if not keep_plain:
                continue
            pts = np.argwhere(region)
        centres[j] = pts.mean(axis=0) + np.array([box[0].start, box[1].start])
    return labels, segments, centres, rejected


def _ports(segments, labels, centres, gray, embed, fitted):
    ports = linking.collect_ports(segments, labels, centres, gray, embed)
    if not fitted:
        return ports
    by_segment = {s['id']: s['points_yx'] for s in segments}
    for plist in ports.values():
        for p in plist:
            path = by_segment[p['segment']]
            path = path if p['end'] == 0 else path[::-1]
            if len(path) < 14:
                continue
            arm = path[6:min(35, len(path))].astype(float)
            centred = arm - arm.mean(axis=0)
            v = np.linalg.svd(centred, full_matrices=False)[2][0]
            if v @ (arm[-1] - arm[0]) < 0:
                v = -v
            p['direction_yx'] = (v / max(np.linalg.norm(v), 1e-6)).tolist()
    return ports


def _cross(p, q, r, s):
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return orient(p, q, r) * orient(p, q, s) < 0 and orient(r, s, p) * orient(r, s, q) < 0


def _is_crossing(plist, centre, binary, moments, costs, unmatched, ports=None, angle=40.0):
    """A junction that pairs every port with continuations that intersect each other."""
    if len(plist) < 4 or len(plist) % 2 or len(plist) > 12 or (ports and len(plist) != ports):
        return False
    cost, _ = linking.pair_costs(plist, centre, binary, None, moments, 'angle_joint', angle, costs)
    solution = match_ports(cost, unmatched, 0.0)
    if solution['unmatched'] or not solution['pairs']:
        return False
    chords = [(np.array(plist[a]['point_yx'], float), np.array(plist[b]['point_yx'], float))
              for a, b in solution['pairs']]
    return all(any(_cross(*c, *d) for d in chords if d is not c) for c in chords)


# ----------------------------------------------------------------------------- analysis
def analyze(binary, gray=None, prediction=None, steps=(), method='angle_joint', radius=4,
            min_length=8, costs=None, margin_threshold=0.0, angle_limit=40.0, seed=42,
            pair_scorer=None):
    """`pair_scorer(plist, centre, region, segments)` may return a same-fiber probability
    matrix for a junction (pairing_model.PairScorer); matching then uses -log p as the pair
    cost and `pair_scorer.unmatched` per unmatched port.  Returning None keeps the
    geometric cost, so a recorder can observe junctions without changing the result."""
    steps = set(steps)
    unknown = steps - set(STEPS)
    if unknown:
        raise ValueError(f'unknown steps {sorted(unknown)}')
    tuned = linking.load_params()
    costs = costs or tuned['costs']
    unmatched = float(costs.get('unmatched', tuned['unmatched']))
    pred = prediction or {}
    joint, moments, embed = pred.get('joint'), pred.get('moments'), pred.get('embed')
    overlap = pred.get('overlap')
    overlap2 = overlap[2] if overlap is not None else None

    mask = binary > 0
    if 'clean' in steps:
        mask = fill_small_holes(mask)
    thinned = thin(mask).astype(np.uint8) if 'guohall' in steps else zhang_suen(mask)
    halfwidth = ndi.distance_transform_edt(mask) if ('spurs' in steps or 'stems' in steps) else None
    sk = prune_spurs(thinned, halfwidth) if 'spurs' in steps else retained_prune(thinned, 6)
    work = mask.astype(np.uint8) if 'clean' in steps else binary

    candidates = branch_count(sk) >= 3
    expanded = ndi.binary_dilation(candidates, iterations=radius)
    if joint is not None and candidates.any():
        distance = ndi.distance_transform_edt(~candidates)
        for cy, cx in _peaks(joint):
            if distance[cy, cx] <= 10:
                expanded |= _disk(sk.shape, cy, cx, 10)
    plain = bool(steps & {'peaks'})
    labels, segments, centres, rejected = _graph(sk, expanded, candidates, min_length, plain)
    stems = {}           # junction label -> absorbed stem paths, rebuilt after each merge
    absorbed = []        # stem paths in image coordinates
    merges = peaks_added = 0
    grown = []           # heatmap peaks whose junction was grown into a crossing

    def ports_of(j, labels_, segments_, centres_):
        return _ports(segments_, labels_, {j: centres_[j]}, gray, embed, 'tangent' in steps)[j]

    if 'stems' in steps:
        changed = True
        while changed:
            changed = False
            for seg in sorted(segments, key=lambda s: len(s['points_yx'])):
                path = seg['points_yx']
                if seg['closed']:
                    continue
                width = 2.0 * float(np.median(halfwidth[path[:, 0], path[:, 1]]))
                limit = min(STEM_FACTOR * width / math.sin(math.radians(STEM_MIN_ANGLE / 2)), STEM_CAP)
                if ('shared' in steps and overlap2 is not None
                        and float(overlap2[path[:, 0], path[:, 1]].mean()) > 0.5):
                    limit = SHARED_CAP
                if len(path) >= limit:
                    continue
                ends = []
                for y, x in (path[0], path[-1]):
                    near = labels[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                    ends.append({int(v) for v in np.unique(near[near > 0]) if int(v) in centres})
                if not ends[0] or not ends[1] or ends[0] & ends[1]:
                    continue
                current = _ports(segments, labels, centres, gray, embed, 'tangent' in steps)
                if any(len(current[min(e)]) != 3 for e in ends):
                    continue
                stem = np.zeros_like(expanded)
                stem[path[:, 0], path[:, 1]] = True
                trial = expanded | ndi.binary_dilation(stem, iterations=radius)
                t_labels, t_segments, t_centres, t_rejected = _graph(sk, trial, candidates,
                                                                     min_length, True)
                j = int(t_labels[path[len(path) // 2][0], path[len(path) // 2][1]])
                if j not in t_centres:
                    continue
                plist = ports_of(j, t_labels, t_segments, t_centres)
                if _is_crossing(plist, t_centres[j], work, moments, costs, unmatched, ports=4):
                    expanded, labels, segments, centres, rejected = (trial, t_labels, t_segments,
                                                                     t_centres, t_rejected)
                    absorbed.append(path)
                    merges += 1
                    changed = True
                    break

    if 'peaks' in steps and joint is not None:
        for cy, cx in _peaks(joint):
            j0 = int(labels[cy, cx])
            if j0 in centres and len(_ports(segments, labels, {j0: centres[j0]}, gray, embed,
                                            'tangent' in steps)[j0]) >= 4:
                continue  # already a crossing-sized junction
            for r in PEAK_RADII:
                trial = expanded | _disk(sk.shape, cy, cx, r)
                t_labels, t_segments, t_centres, t_rejected = _graph(sk, trial, candidates,
                                                                     min_length, True)
                j = int(t_labels[cy, cx])
                if j not in t_centres:
                    continue
                plist = ports_of(j, t_labels, t_segments, t_centres)
                if _is_crossing(plist, t_centres[j], work, moments, costs, unmatched, ports=4,
                                angle=PEAK_ANGLE):
                    expanded, labels, segments, centres, rejected = (trial, t_labels, t_segments,
                                                                     t_centres, t_rejected)
                    grown.append((cy, cx))
                    peaks_added += 1
                    break

    if 'locate' in steps and joint is not None:
        for j in centres:
            region = labels == j
            inside = region & (joint == ndi.maximum_filter(joint, size=13)) & (joint > 0.5)
            if inside.any():
                ys, xs = np.nonzero(inside)
                k = int(np.argmax(joint[ys, xs]))
                centres[j] = np.array([ys[k], xs[k]], dtype=float)

    for path in absorbed:
        j = int(labels[path[len(path) // 2][0], path[len(path) // 2][1]])
        stems.setdefault(j, []).append(path.astype(float))

    ports = _ports(segments, labels, centres, gray, embed, 'tangent' in steps)
    wide = {int(labels[cy, cx]) for cy, cx in grown}
    rng = np.random.default_rng(seed)
    links, joints = {}, []
    for j, centre in centres.items():
        plist = ports[j]
        prob = pair_scorer(plist, centre, labels == j, segments) if pair_scorer is not None else None
        if prob is not None:
            cost = -np.log(np.clip(prob, 1e-4, 1.0))
            cost[prob <= 0] = np.inf
            solution = linking.solve(cost, 'angle_joint', rng, unmatched=pair_scorer.unmatched,
                                     margin_threshold=0.0)
        else:
            cost, detail = linking.pair_costs(plist, centre, work, overlap2, moments, method,
                                              PEAK_ANGLE if j in wide else angle_limit, costs)
            solution = linking.solve(cost, method, rng, unmatched=unmatched,
                                     margin_threshold=margin_threshold)
        accepted = [] if solution['ambiguous'] else solution['pairs']
        for a, b in accepted:
            ka = (plist[a]['segment'], plist[a]['end'])
            kb = (plist[b]['segment'], plist[b]['end'])
            links[ka] = (kb, j)
            links[kb] = (ka, j)
        joints.append(dict(
            id=int(j), xy=[float(centre[1]), float(centre[0])], degree=len(plist),
            ports=[{k: v for k, v in p.items() if k != 'embedding'} for p in plist],
            solution={k: v for k, v in solution.items() if k != 'pairs'} | {'pairs': solution['pairs']},
            accepted_pairs=accepted, stems=len(stems.get(j, []))))

    def bridge(start, end, j):
        start, end = np.asarray(start, float), np.asarray(end, float)
        options = [np.linspace(start, end, max(2, int(np.linalg.norm(end - start)) + 1))]
        if 'shared' in steps:
            for s in stems.get(j, []):
                for path in (s, s[::-1]):
                    head = np.linspace(start, path[0], max(2, int(np.linalg.norm(path[0] - start)) + 1))
                    tail = np.linspace(path[-1], end, max(2, int(np.linalg.norm(end - path[-1])) + 1))
                    options.append(np.concatenate([head, path, tail]))
            options = options[1:] or options
        lengths = [np.linalg.norm(np.diff(o, axis=0), axis=1).sum() for o in options]
        return options[int(np.argmin(lengths))]

    fibers, visited = [], set()
    order = sorted(range(len(segments)), key=lambda i: ((i, 0) in links and (i, 1) in links, i))
    for sid in order:
        if sid in visited:
            continue
        entry = 0 if (sid, 0) not in links else 1 if (sid, 1) not in links else 0
        current, path, sids, via = sid, [], [], None
        closed = segments[sid]['closed']
        while current not in visited:
            visited.add(current)
            sids.append(current)
            points = segments[current]['points_yx']
            if entry == 1:
                points = points[::-1]
            if path:
                path.extend(bridge(path[-1], points[0], via)[1:-1].tolist())
            path.extend(points.tolist())
            nxt = links.get((current, 1 - entry))
            if nxt is None:
                break
            (current, entry), via = nxt
            if current in visited:
                closed = True
                break
        arr = np.array(path, dtype=float)
        fibers.append(dict(id=len(fibers), segment_ids=sids, points_xy=arr[:, ::-1].tolist(),
                           length_pixels=linking.polyline_length(arr, closed), closed=closed))

    return sk, dict(joints=joints, fibers=fibers, segment_count=len(segments),
                    rejected_branched_components=rejected,
                    crossing_candidates=sum(j['degree'] >= 4 for j in joints),
                    unresolved_joints=sum(bool(j['solution']['ambiguous']) for j in joints),
                    merged_stems=merges, peak_junctions=peaks_added, steps=sorted(steps),
                    method=method, seed=seed)
