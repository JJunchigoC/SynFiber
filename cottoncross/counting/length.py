"""Graph-free centerline length for counting under the equal-staple prior.

The earlier count read length from linked graph trajectories.  Any skeleton component
that still branched after the junction cut was rejected by the tracer, and its length
vanished from the count: on the standard benchmark, images the old rule undercounted
had 99.8% of their true centerline inside the supported evidence, but only 59% of it
in the counted trajectories.  Counting needs how MUCH centerline there is, not which
fiber each pixel belongs to, so the length here is measured on the skeleton directly:

1. the counted centerline is supported evidence with centerline probability > 0.3
   (thin network centerline; the wide low-threshold halo produces spurs), plus
   image-ridge stretches that BRIDGE two confident pieces (anchored at both ends).
   Real fibers fade below the network's confidence for part of their length; a ridge
   anchored at both ends is that fiber continuing, while a ridge anchored at one end
   only is typically debris touching a fiber and is not counted;
2. minimal 8-connected thinning and spur pruning, then removal of TERMINAL branches
   (junction to free end) shorter than 0.10 staple: interference touching a fiber
   joins its skeleton as exactly such a branch, and was the largest source of
   overcounting under dense debris (chosen on a separate stress-validation set);
3. Kulpa's digital-curve estimator, 0.948 per axial and 1.343 per diagonal link
   (within +-5% for straight lines at any angle, unbiased on curves);
4. components are joined across short collinear gaps (the gap is counted as fiber),
   and joined chains shorter than a debris fraction of a staple are rejected.

Branches, crossings and unresolved junctions no longer delete length.  All constants
were fixed on the validation split of the counting benchmark.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import thin

from .skeleton import branch_count, prune_spurs

AXIAL, DIAGONAL = 0.948, 1.343
# Chains at least this long are read one by one for the review cross-check.
CENTER_THRESHOLD = 0.30
SPUR_PIXELS = 10
GAP_PIXELS = 45
GAP_ANGLE_DEG = 40.0
END_SPAN = 12
ANCHOR_PIXELS = 3
TERMINAL_FRACTION = 0.10


def thin_skeleton(binary, spur=SPUR_PIXELS):
    return prune_spurs(thin(binary > 0).astype(np.uint8), spur)


def _links(sk):
    s = sk.astype(bool)
    h = s[:, :-1] & s[:, 1:]
    v = s[:-1, :] & s[1:, :]
    d1 = s[:-1, :-1] & s[1:, 1:]
    d2 = s[:-1, 1:] & s[1:, :-1]
    # A diagonal link is redundant when an axial two-step path already joins the pair.
    d1 &= ~(s[:-1, 1:] | s[1:, :-1])
    d2 &= ~(s[:-1, :-1] | s[1:, 1:])
    return h, v, d1, d2


def component_lengths(sk, labels, n):
    """Kulpa length of every labelled skeleton component; index 0 is background."""
    h, v, d1, d2 = _links(sk)
    lengths = np.zeros(n + 1)
    np.add.at(lengths, labels[:, :-1][h], AXIAL)
    np.add.at(lengths, labels[:-1, :][v], AXIAL)
    np.add.at(lengths, labels[:-1, :-1][d1], DIAGONAL)
    np.add.at(lengths, labels[:-1, 1:][d2], DIAGONAL)
    return lengths


def prune_terminal(sk, max_length):
    """Drop branches that run from a junction to a free end and are shorter than max."""
    sk = sk > 0
    if max_length <= 0 or not sk.any():
        return sk
    degree = branch_count(sk.astype(np.uint8))
    junction = cv2.dilate(((degree >= 3) & sk).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    arms = sk & ~junction
    labels, n = ndi.label(arms, structure=np.ones((3, 3)))
    if n == 0:
        return sk
    lengths = component_lengths(arms, labels, n)
    free_end = np.bincount(labels[(degree == 1) & arms], minlength=n + 1) > 0
    near = cv2.dilate(junction.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    attached = np.bincount(labels[near & arms], minlength=n + 1) > 0
    drop = free_end & attached & (lengths < max_length)
    drop[0] = False
    return sk & ~drop[labels]


def _endpoints(sk, labels, span=END_SPAN):
    """(component, yx, outward unit direction) for every free skeleton end."""
    ys, xs = np.nonzero(branch_count(sk) == 1)
    pixels = np.argwhere(sk > 0)
    if not len(ys) or not len(pixels):
        return []
    tree = cKDTree(pixels)
    out = []
    for y, x in zip(ys, xs):
        label = labels[y, x]
        near = pixels[tree.query_ball_point([y, x], span)]
        near = near[labels[near[:, 0], near[:, 1]] == label]
        v = np.array([y, x], float) - near.mean(0)
        norm = float(np.linalg.norm(v))
        if norm >= 2:
            out.append((int(label), np.array([y, x], float), v / norm))
    return out


def measure(evidence, staple, debris_fraction, gap=GAP_PIXELS, angle=GAP_ANGLE_DEG,
            spur=SPUR_PIXELS, terminal=TERMINAL_FRACTION):
    """Chains of skeleton components, their lengths, and the equal-staple count."""
    full = thin_skeleton(evidence, spur) > 0
    sk = prune_terminal(full, terminal * staple).astype(np.uint8)
    pruned = full & (sk == 0)
    labels, n = ndi.label(sk, structure=np.ones((3, 3)))
    empty = dict(fibers=0, total=0.0, ratio=0.0, chains=[], removed_length=0.0,
                 removed=0, skeleton=sk, labels=labels, kept_labels=np.zeros(0, int),
                 pruned=pruned, joins=[])
    if n == 0:
        return empty
    lengths = component_lengths(sk, labels, n)
    ends = _endpoints(sk, labels)
    candidates = []
    if len(ends) >= 2:
        tree = cKDTree(np.array([e[1] for e in ends]))
        cos_limit = math.cos(math.radians(angle))
        for a, b in tree.query_pairs(gap):
            la, pa, da = ends[a]
            lb, pb, db = ends[b]
            if la == lb:
                continue
            step = pb - pa
            d = float(np.linalg.norm(step))
            if d < 1e-6:
                continue
            u = step / d
            ca, cb = float(da @ u), float(-(db @ u))
            if ca >= cos_limit and cb >= cos_limit:
                candidates.append((d * (3.0 - ca - cb), d, a, b))
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    used, bridged, joins = set(), np.zeros(n + 1), []
    for _, d, a, b in sorted(candidates):
        if a in used or b in used:
            continue
        ra, rb = find(ends[a][0]), find(ends[b][0])
        if ra == rb:
            continue
        used.update((a, b))
        joins.append((ends[a][1], ends[b][1]))
        parent[ra] = rb
        bridged[rb] += bridged[ra] + d
        bridged[ra] = 0.0
    roots = np.array([find(i) for i in range(n + 1)])
    chain_len = np.bincount(roots[1:], weights=lengths[1:], minlength=n + 1) + bridged
    members = np.unique(roots[1:])
    keep_root = np.zeros(n + 1, bool)
    keep_root[members] = chain_len[members] >= debris_fraction * staple
    kept = chain_len[members][keep_root[members]]
    removed = chain_len[members][~keep_root[members]]
    total = float(kept.sum())
    fibers = max(1, int(math.floor(total / staple + 0.5))) if total > 0 else 0
    kept_labels = np.nonzero(keep_root[roots])[0]
    kept_labels = kept_labels[kept_labels > 0]
    return dict(fibers=fibers, total=total, ratio=total / staple,
                chains=sorted(kept.tolist(), reverse=True),
                removed_length=float(removed.sum()), removed=int(len(removed)),
                skeleton=sk, labels=labels, kept_labels=kept_labels, roots=roots,
                pruned=pruned, joins=joins)


def counted_centerline(bundle, support, ridge=None, bridges=True):
    """Supported network centerline plus ridge stretches anchored at both ends."""
    confident = support & (bundle["center"] > CENTER_THRESHOLD)
    if ridge is None or not bridges:
        return confident
    sk = thin_skeleton(confident | (support & ridge)) > 0
    zone = cv2.dilate(confident.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    on_confident = sk & zone
    ridge_only = sk & ~zone
    labels, n = ndi.label(ridge_only, structure=np.ones((3, 3)))
    if n == 0:
        return confident | on_confident
    size = 2 * ANCHOR_PIXELS + 1
    near = cv2.dilate(on_confident.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    contacts, m = ndi.label(near & ridge_only, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    if m:
        owner = ndi.maximum(labels, contacts, index=np.arange(1, m + 1)).astype(int)
        keep = np.bincount(owner, minlength=n + 1) >= 2
        keep[0] = False
    return confident | on_confident | keep[labels]


