"""Count evidence read from one network output (stage 1 of SELF-Count).

From the prediction bundle of any backbone this module extracts, in image pixels:

* the counted centerline: supported network centerline plus image-ridge bridges that are
  anchored at both ends, thinned, joined across short collinear gaps, with chains shorter
  than a debris cut removed (cottoncross/counting/length.py);
* `length`   its Kulpa length L;
* `mlength`  the multiplicity-weighted length L_m = sum over skeleton pixels of the pixel's
             length share times the number of fibers sharing the strand there (the
             multiplicity head): an entangled strand of two fibers counts twice;
* `ends`     true fiber ends E: peaks of the fiber-end head on the counted centerline;
* `border`   B, the places where the counted centerline leaves the image (a fiber cut by
             the border shows one end fewer and part of its length);
* `rulers`   lengths of "ruler" fibers: isolated chains with no junction and two free ends,
             away from the border and not shared.  Such a chain is one fiber, usually a whole
             one, so its length measures the length of one fiber in THIS image - the
             self-calibration used by cottoncross/counting/geocount.py.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .length import AXIAL, DIAGONAL, _links, counted_centerline, measure
from .skeleton import branch_count, zhang_suen

END_THRESHOLD = 0.30      # fiber-end peak probability
END_RADIUS = 9            # non-maximum suppression window (px)
END_REACH = 8             # a peak counts if it lies within this distance of the centerline
RULER_MIN = 300.0         # shorter isolated chains are not used as rulers (px)
BORDER_BAND = 8


def supported_bundle(bundle, minimum=30, gray=None):
    """Hysteresis keeps weak stretches attached to confident, extended structure.

    Image ridges supply continuation proposals, never foreground seeds: this recovers dim
    real fibers despite the synthetic-to-real probability shift.
    """
    from .background import ridge_response
    weak = (bundle["mask"] > .08) & (bundle["center"] > .06)
    strong = (bundle["mask"] > .65) & (bundle["center"] > .50)
    ridge = None
    if gray is not None:
        response = ridge_response(gray)
        ridge = response > .30 * max(float(np.quantile(response, .995)), 1e-5)
        weak |= ridge
    weak = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    labels, _ = ndi.label(weak, structure=np.ones((3, 3)))
    sk = zhang_suen(weak)
    lengths = np.bincount(labels.ravel(), weights=sk.ravel())
    seeds = np.bincount(labels.ravel(), weights=strong.ravel())
    keep = (lengths >= minimum) & (seeds >= 12)
    keep[0] = False
    return keep[labels], ridge


def close_small_loops(binary, radius=2, hole_area=40):
    """Thicken by `radius` and fill holes below `hole_area` px^2 before thinning.

    Texture and twist leave pin-holes in real fiber evidence; thinned, each becomes a tiny
    loop with two false junctions and extra length.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    band = cv2.dilate(binary.astype(np.uint8), k) > 0
    holes = ndi.binary_fill_holes(band) & ~band
    lab, n = ndi.label(holes)
    if n:
        small = np.bincount(lab.ravel()) < hole_area
        small[0] = False
        band |= small[lab]
    return band


def pixel_lengths(sk):
    """Kulpa length carried by every skeleton pixel (half of each incident link)."""
    h, v, d1, d2 = _links(sk)
    out = np.zeros(sk.shape, np.float64)
    for link, weight, (dy, dx) in ((h, AXIAL, (0, 1)), (v, AXIAL, (1, 0)),
                                   (d1, DIAGONAL, (1, 1)), (d2, DIAGONAL, (1, -1))):
        ys, xs = np.nonzero(link)
        if dx < 0:
            xs = xs + 1
        np.add.at(out, (ys, xs), weight / 2)
        np.add.at(out, (ys + dy, xs + dx), weight / 2)
    return out


def end_peaks(heat, threshold=END_THRESHOLD, radius=END_RADIUS):
    """(y, x, probability) of local maxima of the fiber-end heatmap."""
    if heat is None:
        return np.zeros((0, 3))
    peak = (heat >= threshold) & (heat >= ndi.maximum_filter(heat, size=radius))
    ys, xs = np.nonzero(peak)
    return np.stack([ys, xs, heat[ys, xs]], 1) if len(ys) else np.zeros((0, 3))


def strand_multiplicity(bundle):
    """Fibers sharing the strand per pixel from the {1, 2, >=3} softmax (None if absent).

    A hard decision: a pixel counts as shared only when P(>= 2 fibers) > 0.5, so an
    uncertain head never inflates the length of single fibers.
    """
    m = bundle.get("multiplicity")
    if m is None:
        return None
    shared = (m[1] + m[2]) > 0.5
    return 1.0 + shared + (shared & (m[2] > m[1]))


def extract(gray, bundle, min_chain=180.0):
    """All count evidence of one image; see the module docstring.

    `min_chain` (px) is the debris cut: joined chains shorter than it are interference.
    """
    support, ridge = supported_bundle(bundle, gray=gray)
    counted = close_small_loops(counted_centerline(bundle, support, ridge))
    # The chain rule divides by one fiber length only to report a ratio; the debris cut is
    # passed in pixels (staple = 1, fraction = min_chain).
    m = measure(counted, 1.0, min_chain, terminal=0.0)
    sk = (m["skeleton"] > 0) & np.isin(m["labels"], m["kept_labels"])
    removed = ((m["skeleton"] > 0) & ~sk) | m["pruned"]
    ell = pixel_lengths(sk)
    mult = strand_multiplicity(bundle)
    mean_m = np.where(sk, mult, 1.0) if mult is not None else np.ones(sk.shape)
    length = float(ell[sk].sum())
    mlength = float((ell * np.clip(mean_m, 1.0, 3.0))[sk].sum())

    peaks = end_peaks(bundle.get("endpoint"))
    dist = ndi.distance_transform_edt(~sk) if sk.any() else np.full(sk.shape, np.inf)
    if len(peaks):
        near = dist[peaks[:, 0].astype(int), peaks[:, 1].astype(int)] <= END_REACH
        peaks = peaks[near]
    h, w = sk.shape
    band = np.zeros_like(sk)
    band[:BORDER_BAND], band[-BORDER_BAND:] = True, True
    band[:, :BORDER_BAND], band[:, -BORDER_BAND:] = True, True
    border = int(ndi.label(sk & band, structure=np.ones((3, 3)))[1])

    rulers = _rulers(m, sk, band, mean_m, ell)
    degree = branch_count(sk.astype(np.uint8))
    return dict(length=length, mlength=mlength, ends=int(len(peaks)),
                ends_soft=float(peaks[:, 2].sum()) if len(peaks) else 0.0,
                border=border, rulers=rulers,
                chains=len(m["chains"]), junctions=int(ndi.label((degree >= 3) & sk)[1]),
                free_ends=int(((degree == 1) & sk).sum()),
                shared_length=float((ell * (mean_m >= 1.5))[sk].sum()),
                removed_length=float(m["removed_length"]),
                # arrays for drawing and tracing (not serialised)
                skeleton=sk, removed=removed, labels=np.where(sk, m["labels"], 0),
                multiplicity=mean_m, end_points=peaks, joins=_kept_joins(m, sk))


def _kept_joins(m, sk):
    return [(a, b) for a, b in m["joins"] if sk[int(a[0]), int(a[1])] and sk[int(b[0]), int(b[1])]]


def _rulers(m, sk, band, mean_m, ell):
    """Lengths of isolated chains: no junction, two free ends, unshared, off the border.

    Such a chain is one fiber - usually a whole one, sometimes a shorter one; the count
    model's ruler likelihood allows both (cottoncross/counting/geocount.py).
    """
    if not sk.any():
        return []
    chain = np.where(sk, m["roots"][m["labels"]], 0)
    degree = branch_count(sk.astype(np.uint8))
    joined = {tuple(np.round(p).astype(int)) for pair in m["joins"] for p in pair}
    out = []
    for c in np.unique(chain[chain > 0]):
        on = chain == c
        if (on & band).any() or ((degree >= 3) & on).any() or float(mean_m[on].mean()) > 1.25:
            continue
        ends = [tuple(p) for p in np.argwhere((degree == 1) & on) if tuple(p) not in joined]
        if len(ends) != 2:
            continue
        gaps = sum(float(np.hypot(*(np.asarray(a) - np.asarray(b))))
                   for a, b in m["joins"] if on[int(a[0]), int(a[1])])
        length = float(ell[on].sum()) + gaps
        if length >= RULER_MIN:
            out.append(length)
    return out
