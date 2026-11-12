"""Foreground overlap, clDice and distance-tolerant centerline F1."""
import numpy as np
from scipy import ndimage as ndi
from .topology import zhang_suen

def binary_confusion(pred, truth):
    """Integer pixel counts; rows=reference, columns=prediction, class order BG/FG."""
    p = np.asarray(pred).astype(bool)
    t = np.asarray(truth).astype(bool)
    if p.shape != t.shape:
        raise ValueError("prediction and reference must have identical shapes")
    return np.bincount(2 * t.ravel().astype(np.uint8) + p.ravel(),
                       minlength=4).reshape(2, 2).astype(np.int64)


def overlap_scores(pred, truth):
    p = np.asarray(pred).astype(bool)
    t = np.asarray(truth).astype(bool)
    i = int((p & t).sum())
    ps, ts = int(p.sum()), int(t.sum())
    union = ps + ts - i
    return dict(dice=(2 * i) / (ps + ts) if ps + ts else 1.0,
                iou=i / union if union else 1.0,
                precision=i / ps if ps else float(ts == 0),
                recall=i / ts if ts else float(ps == 0))


def cldice(pred, truth):
    p, t = np.asarray(pred) > 0, np.asarray(truth) > 0
    sp, st = zhang_suen(p), zhang_suen(t)
    if not sp.any() and not st.any():
        return 1.0
    precision = float((sp * t).sum()) / max(int(sp.sum()), 1)
    recall = float((st * p).sum()) / max(int(st.sum()), 1)
    return 2 * precision * recall / max(precision + recall, 1e-8)


def centerline_f1(pred, truth, tolerance=2):
    p, t = np.asarray(pred) > 0, np.asarray(truth) > 0
    if not p.any() or not t.any():
        return float(not p.any() and not t.any())
    precision = float((ndi.distance_transform_edt(~t)[p] <= tolerance).mean())
    recall = float((ndi.distance_transform_edt(~p)[t] <= tolerance).mean())
    return 2 * precision * recall / max(precision + recall, 1e-8)
