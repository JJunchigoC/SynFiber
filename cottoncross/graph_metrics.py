"""Graph-level metrics restored from source tree 16439b10, which produced the archived records.

Copied verbatim so that the retained and the junction-aware post-processing are scored
exactly as the archived benchmark was: one-to-one crossing points within a gate,
Betti-0 error, one-to-one trajectory F1 and committed-pair accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def betti0_error(pred, truth):
    """Absolute difference in the number of connected components (Betti-0)."""
    lp, np_ = ndi.label(np.asarray(pred) > 0, structure=np.ones((3, 3)))
    lt, nt = ndi.label(np.asarray(truth) > 0, structure=np.ones((3, 3)))
    return abs(int(np_) - int(nt)), int(np_), int(nt)


def point_counts(pred, truth, tolerance=6):
    p = np.asarray(pred, dtype=float).reshape(-1, 2)
    t = np.asarray(truth, dtype=float).reshape(-1, 2)
    n, m = len(p), len(t)
    if not n or not m:
        return dict(tp=0, fp=n, fn=m, distance_sum=0.0)
    distance = cdist(p, t)
    # Dummy rows/columns turn this into maximum-cardinality matching under a gate.
    cost = np.ones((n + m, n + m), float)
    cost[n:, m:] = 0.0
    cost[:n, :m] = np.where(distance <= tolerance,
                            distance / (tolerance + 1) / max(n, m), 1e6)
    a, b = linear_sum_assignment(cost)
    tp, dsum = 0, 0.0
    for i, j in zip(a, b):
        if i < n and j < m and distance[i, j] <= tolerance:
            tp += 1
            dsum += float(distance[i, j])
    return dict(tp=int(tp), fp=n - int(tp), fn=m - int(tp), distance_sum=dsum)


def point_scores(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else float(fn == 0),
                recall=tp / (tp + fn) if tp + fn else float(fp == 0),
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
                mean_distance=counts.get("distance_sum", 0.0) / tp if tp else float("nan"))


def rasterise(fiber, shape):
    import cv2

    mask = np.zeros(shape, np.uint8)
    pts = np.rint(np.asarray(fiber["points_xy"], dtype=float)).astype(np.int32)
    if len(pts) >= 2:
        cv2.polylines(mask, [pts], bool(fiber.get("closed", False)), 1, 1)
    elif len(pts) == 1:
        mask[np.clip(pts[0, 1], 0, shape[0] - 1), np.clip(pts[0, 0], 0, shape[1] - 1)] = 1
    return mask > 0


def instance_scores(fibers, instances, tolerance=2, minimum_f1=0.5):
    """One-to-one trajectory matching on tolerance-aware centerline F1.

    A diagnostic 2D trajectory score.  Fragments cost precision, merges cost recall.
    """
    truth = [m > 0 for m in instances if m.sum() >= 8]
    n, m = len(fibers), len(truth)
    if not n or not m:
        return dict(tp=0, fp=n, fn=m, matched_f1_sum=0.0, mean_matched_f1=0.0,
                    predicted=n, true=m)
    shape = truth[0].shape
    pred = [rasterise(f, shape) for f in fibers]
    dist_t = [ndi.distance_transform_edt(~t) for t in truth]
    dist_p = [ndi.distance_transform_edt(~p) if p.any() else None for p in pred]
    scores = np.zeros((n, m))
    for i, p in enumerate(pred):
        if not p.any():
            continue
        for j, t in enumerate(truth):
            precision = float((dist_t[j][p] <= tolerance).mean())
            recall = float((dist_p[i][t] <= tolerance).mean())
            scores[i, j] = 2 * precision * recall / max(precision + recall, 1e-8)
    a, b = linear_sum_assignment(-scores)
    matched = scores[a, b]
    tp = int((matched >= minimum_f1).sum())
    return dict(tp=tp, fp=n - tp, fn=m - tp, matched_f1_sum=float(matched.sum()),
                mean_matched_f1=float(matched[matched >= minimum_f1].mean()) if tp else 0.0,
                predicted=n, true=m)


def pair_accuracy(graph, instance_id, tolerance=2, *, legacy_wrap=False):
    """Are the pairs the linker committed to actually the same fiber?

    Each port is assigned the ground-truth instance that occupies most of the skeleton
    pixels it was sampled on (looked up in a small neighbourhood, since the predicted
    skeleton does not sit exactly on the true centerline).  A committed pair is correct
    when both of its ports carry the same instance.

    Reported together with the abstention rate, this is what shows whether the rejection
    rule buys anything: abstaining should raise accuracy on what remains.
    """
    height, width = instance_id.shape
    from .labels import instance_lookup
    lookup = instance_lookup(instance_id, tolerance, legacy_wrap=legacy_wrap)

    def port_instance(port):
        pts = np.asarray(port.get("instance_pixels") or [port["point_yx"]], dtype=int)
        if not len(pts):
            return 0
        ys = np.clip(pts[:, 0], 0, height - 1)
        xs = np.clip(pts[:, 1], 0, width - 1)
        values = lookup[ys, xs]
        values = values[values > 0]
        if not len(values):
            return 0
        counts = np.bincount(values)
        return int(np.argmax(counts))

    correct = total = 0
    joints = graph["joints"]
    for joint in joints:
        ports = joint["ports"]
        for a, b in joint["accepted_pairs"]:
            ia, ib = port_instance(ports[a]), port_instance(ports[b])
            if ia == 0 or ib == 0:
                continue
            total += 1
            correct += int(ia == ib)
    abstained = sum(bool(j["solution"]["ambiguous"]) for j in joints)
    accepted = sum(len(j['accepted_pairs']) for j in joints)
    return dict(correct_pairs=correct, committed_pairs=total,
                accepted_pairs=accepted, unscored_pairs=accepted-total,
                pair_accuracy=correct / total if total else float("nan"),
                abstention_rate=abstained / len(joints) if joints else 0.0,
                joints=len(joints))
