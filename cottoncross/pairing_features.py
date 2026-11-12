"""Inputs of the learned junction-pairing network (numpy only, so CPU workers stay light).

For one junction and one candidate pair of ports (a, b) the network sees a 64 x 64 crop
centred on the junction:

* 17 context channels: image, occupancy, centerline, crossing heatmap, four orientation
  moments, shared-strand probability and the 8-D instance embedding of the segmentation
  network;
* 4 mask channels: the arm of port a, the arm of port b, the arms of all other ports and the
  junction region;

plus six scalars: turn angle, intensity difference, foreground support of the straight
bridge, embedding dissimilarity, port distance and number of ports.  The target is whether
both ports lie on the same reference fiber; the synthetic instance map supplies it.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from . import linking
from .labels import instance_lookup

CROP = 64
HALF = CROP // 2
ARM = 40
CONTEXT = 17
SCALARS = 6


def canvas_stack(bundle, gray):
    """All context channels of one canvas, float16, (17, H, W)."""
    embed = bundle.get('embed')
    if embed is None:
        embed = np.zeros((8,) + bundle['mask'].shape, np.float32)
    layers = [np.asarray(gray, np.float32)[None] / 255.0, bundle['mask'][None], bundle['center'][None],
              bundle['joint'][None], bundle['moments'], bundle['overlap'][2:3], embed]
    return np.concatenate(layers, axis=0).astype(np.float16)


def _window(cy, cx, shape):
    y0, x0 = cy - HALF, cx - HALF
    ys, xs = slice(max(0, y0), min(shape[0], y0 + CROP)), slice(max(0, x0), min(shape[1], x0 + CROP))
    return y0, x0, ys, xs


def _crop(array, cy, cx):
    """Zero-padded crop of the last two axes."""
    shape = array.shape[-2:]
    y0, x0, ys, xs = _window(cy, cx, shape)
    out = np.zeros(array.shape[:-2] + (CROP, CROP), array.dtype)
    out[..., ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = array[..., ys, xs]
    return out


def _arm(path, cy, cx):
    mask = np.zeros((CROP, CROP), bool)
    pts = np.asarray(path[:ARM]) - np.array([cy - HALF, cx - HALF])
    keep = (pts[:, 0] >= 0) & (pts[:, 0] < CROP) & (pts[:, 1] >= 0) & (pts[:, 1] < CROP)
    mask[pts[keep, 0], pts[keep, 1]] = True
    return ndi.binary_dilation(mask, iterations=1)


def junction_inputs(stack, binary, plist, centre, region, segments):
    """Crop, per-port arm masks, region mask and pairwise scalars of one junction."""
    cy, cx = (int(round(v)) for v in centre)
    by_id = {s['id']: s['points_yx'] for s in segments}
    arms = []
    for p in plist:
        path = by_id[p['segment']]
        arms.append(_arm(path if p['end'] == 0 else path[::-1], cy, cx))
    n = len(plist)
    scalars = np.zeros((n, n, SCALARS), np.float32)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            pa, pb = plist[a], plist[b]
            va, vb = np.array(pa['direction_yx']), np.array(pb['direction_yx'])
            turn = abs(180 - math.degrees(math.acos(float(np.clip(va @ vb, -1, 1))))) / 180.0
            support, _ = linking._bridge(binary, None, np.array(pa['point_yx']), np.array(pb['point_yx']))
            ea, eb = pa.get('embedding'), pb.get('embedding')
            embed = float(1.0 - np.dot(ea, eb)) / 2.0 if ea is not None and eb is not None else 0.5
            distance = float(np.linalg.norm(np.subtract(pa['point_yx'], pb['point_yx']))) / CROP
            scalars[a, b] = (turn, abs(pa['intensity'] - pb['intensity']), support, embed, distance, n / 12.0)
    return dict(crop=_crop(stack, cy, cx), arms=np.stack(arms) if arms else np.zeros((0, CROP, CROP), bool),
                region=_crop(region, cy, cx), scalars=scalars)


def port_instance(port, lookup):
    pts = np.asarray(port.get('instance_pixels') or [port['point_yx']], dtype=int)
    if not len(pts):
        return 0
    values = lookup[np.clip(pts[:, 0], 0, lookup.shape[0] - 1), np.clip(pts[:, 1], 0, lookup.shape[1] - 1)]
    values = values[values > 0]
    return int(np.bincount(values).argmax()) if len(values) else 0


def pair_labels(plist, lookup):
    """1 same fiber, 0 different fibers, -1 unknown (a port off every fiber, or one segment)."""
    ids = [port_instance(p, lookup) for p in plist]
    n = len(plist)
    labels = np.full((n, n), -1, np.int8)
    for a in range(n):
        for b in range(n):
            if a != b and ids[a] and ids[b] and plist[a]['segment'] != plist[b]['segment']:
                labels[a, b] = int(ids[a] == ids[b])
    return labels


def pair_input(example, a, b):
    """21-channel image input and 6 scalars for the ordered pair (a, b)."""
    arms = example['arms']
    others = np.zeros((CROP, CROP), bool)
    for k in range(len(arms)):
        if k not in (a, b):
            others |= arms[k]
    masks = np.stack([arms[a], arms[b], others, example['region']]).astype(np.float16)
    return np.concatenate([example['crop'], masks], axis=0), example['scalars'][a, b]
