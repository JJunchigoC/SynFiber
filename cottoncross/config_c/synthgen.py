"""Label-first synthetic generation of cotton-fiber images.

Geometry (and therefore every label) is sampled FIRST and the image is rendered from it,
so each image/label pair is exact by construction.  The generator reproduces the three
appearances that break counting on the real photographs:

* **Crimp.**  Cotton fibers are convoluted; the tangent angle of the worm-like chain
  carries a sinusoidal crimp term, so arc length stays exact while the fiber waves.
* **Faint, dashed fibers.**  Brightness varies along the arc length with occasional deep
  drop-outs, and a share of the fibers is rendered at very low contrast.
* **Entanglement.**  A partner fiber can wind around a host fiber for a stretch (two or
  three fibers twisted into one visible strand) and then leave it.  Where fibers share a
  strand the centerline MULTIPLICITY label is 2 or 3.

Emitted labels: occupancy mask, centerline, crossing heatmap, 4 orientation moments,
centerline multiplicity (fibers sharing the strand), endpoint heatmap, instance ids and
per-instance centerlines.  The substrate is a real training-split tile with its thin
bright structures removed, so grain and illumination statistics are real.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from ..common import load_json, read_image, save_json, write_image

CASES = ["random", "cross", "acute", "orthogonal", "parallel", "near_miss", "multi",
         "entangle", "empty"]
CASE_P = [0.20, 0.13, 0.10, 0.07, 0.05, 0.06, 0.13, 0.22, 0.04]
SHARE_RADIUS = 4.0       # px: fibers closer than this share one visible strand
SHARE_ANGLE_DEG = 30.0   # ... and only if they run in the same direction
SHORT_P = 0.25           # share of extra fibers drawn at 20-80% of the cut length
END_SIGMA = 3.0


# --------------------------------------------------------------------------- geometry
def crimp_params(rng, strength=None):
    """Tangent oscillation (amplitude in rad, wavelength in px); zero for straight fibers."""
    if strength is None:
        strength = rng.random()
    if strength < 0.25:
        return 0.0, 40.0
    return float(rng.uniform(0.15, 0.85)), float(rng.uniform(18.0, 70.0))


def worm_chain(rng, start_xy, theta0, arc_length, persistence, step=2.0, kink_rate=0.0015,
               crimp=(0.0, 40.0)):
    """Worm-like chain of fixed arc length with optional crimp.

    The tangent performs a correlated random walk (persistence length) plus a sinusoidal
    crimp whose amplitude drifts slowly; every step has the same length, so the arc
    length is exact whatever the shape.
    """
    n = max(8, int(round(arc_length / step)))
    sigma = np.sqrt(step / max(persistence, 1e-3))
    dtheta = rng.normal(0.0, sigma, n)
    kinks = rng.random(n) < kink_rate * step
    dtheta[kinks] += rng.normal(0.0, 0.7, int(kinks.sum())) * rng.choice([-1.0, 1.0], int(kinks.sum()))
    theta = theta0 + np.cumsum(dtheta)
    amp, wave = crimp
    if amp > 0:
        s = np.arange(n) * step
        drift = 0.6 + 0.4 * np.sin(2 * np.pi * s / rng.uniform(150, 500) + rng.uniform(0, 6.3))
        theta = theta + amp * drift * np.sin(2 * np.pi * s / wave + rng.uniform(0, 6.3))
    pts = np.stack([np.concatenate([[0.0], np.cumsum(np.cos(theta) * step)]),
                    np.concatenate([[0.0], np.cumsum(np.sin(theta) * step)])], axis=1)
    return (pts + np.asarray(start_xy, dtype=float)).astype(np.float32)


def chain_through(rng, point_xy, theta, arc_length, persistence, before=0.5, step=2.0,
                  crimp=(0.0, 40.0)):
    """A fixed-length chain through `point_xy` with tangent `theta`."""
    back = worm_chain(rng, point_xy, theta + np.pi, arc_length * before, persistence, step,
                      crimp=crimp)
    fwd = worm_chain(rng, point_xy, theta, arc_length * (1.0 - before), persistence, step,
                     crimp=crimp)
    return np.concatenate([back[::-1][:-1], fwd], axis=0).astype(np.float32)


def arc(curve):
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())


def resample(curve, step=2.0):
    """Resample a polyline at a constant arc-length step."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1] + 1e-6, step)
    return np.stack([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])], 1).astype(np.float32)


def entangled_partner(rng, host, arc_length, persistence, share=(0.2, 0.6), crimp=(0.0, 40.0),
                      step=2.0):
    """A fiber that runs with `host` for a stretch, then leaves it.

    Inside the shared stretch the partner keeps a slowly varying side offset from the host
    centerline, as entangled cotton fibers do on the plates: a loose two-strand rope whose
    separation drifts between 0 and up to 8 px and changes side where the fibers cross
    (smooth noise, correlation length 40-240 px); a merged strand (offset below 1.5 px,
    one thick bright line); or, now and then, a tight twist on top (14-60 px period).
    Outside it, free worm-like tails complete the partner to exactly `arc_length`.
    """
    host = resample(host, step)
    n = len(host)
    k = int(np.clip(rng.uniform(*share) * arc_length / step, 20, n - 4))
    i0 = int(rng.integers(0, max(1, n - k)))
    seg = host[i0:i0 + k]
    tang = np.gradient(seg, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
    normal = np.stack([-tang[:, 1], tang[:, 0]], 1)
    s = np.arange(len(seg)) * step
    drift = gaussian_filter(rng.normal(0, 1, len(s)), rng.uniform(20, 120) / step, mode="nearest")
    drift /= max(float(np.abs(drift).max()), 1e-6)
    amp = rng.uniform(0.3, 1.5) if rng.random() < 0.3 else rng.uniform(2.0, 8.0)
    offset = amp * drift
    if rng.random() < 0.3:
        offset = offset + rng.uniform(0.5, 2.0) * np.sin(2 * np.pi * s / rng.uniform(14, 60)
                                                         + rng.uniform(0, 6.3))
    shared = seg + normal * offset[:, None]
    remaining = max(arc_length - arc(shared), 4 * step)
    before = float(rng.uniform(0.0, 1.0)) * remaining
    after = remaining - before

    def tail(p, d, length):
        theta = float(np.arctan2(d[1], d[0])) + rng.normal(0, 0.35)
        return worm_chain(rng, p, theta, max(length, step), persistence, step, crimp=crimp)

    head = tail(shared[0], shared[0] - shared[min(6, len(shared) - 1)], before)[::-1]
    end = tail(shared[-1], shared[-1] - shared[max(-7, -len(shared))], after)
    return np.concatenate([head[:-1], shared, end[1:]], 0).astype(np.float32)


def segment_intersections(a, b):
    """All proper intersections between two polylines, with arc-length positions."""
    p = a[:-1, None, :]
    r = np.diff(a, axis=0)[:, None, :]
    q = b[None, :-1, :]
    s = np.diff(b, axis=0)[None, :, :]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    den = cross(r, s)
    valid = np.abs(den) > 1e-9
    safe = np.where(valid, den, 1.0)
    t = cross(q - p, s) / safe
    u = cross(q - p, r) / safe
    good = valid & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
    return [(a[i] + t[i, j] * (a[i + 1] - a[i]), int(i), int(j)) for i, j in np.argwhere(good)]


def _arc_inside(curve, index, size, margin=0):
    inside = ((curve[:, 0] >= margin) & (curve[:, 0] < size - margin)
              & (curve[:, 1] >= margin) & (curve[:, 1] < size - margin))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    back = 0.0
    for k in range(index, 0, -1):
        if not (inside[k] and inside[k - 1]):
            break
        back += seg[k - 1]
    fwd = 0.0
    for k in range(index, len(seg)):
        if not (inside[k] and inside[k + 1]):
            break
        fwd += seg[k]
    return back, fwd


def crossing_records(curves, size, arm_pixels, margin, twins=()):
    """Pairwise crossings, tagged complete when all four arms stay inside the canvas.

    Pairs listed in `twins` are entangled; their repeated braid crossings are part of
    one strand, not fiber crossings, and are skipped.
    """
    records = []
    twins = {tuple(sorted(t)) for t in twins}
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            if (i, j) in twins:
                continue
            for pt, ia, ib in segment_intersections(curves[i], curves[j]):
                x, y = float(pt[0]), float(pt[1])
                if not (0 <= x < size and 0 <= y < size):
                    continue
                if any(abs(x - r["xy"][0]) < 4 and abs(y - r["xy"][1]) < 4 for r in records):
                    continue
                ba, fa = _arc_inside(curves[i], ia, size)
                bb, fb = _arc_inside(curves[j], ib, size)
                interior = margin <= x < size - margin and margin <= y < size - margin
                complete = bool(interior and min(ba, fa, bb, fb) >= arm_pixels)
                records.append(dict(xy=[x, y], fibers=[i, j], complete=complete))
    return records


def make_geometry(rng, size, case, staple, arm_pixels, margin, max_tries=40):
    """Curves for one training canvas; returns (curves, crossing records, twin pairs)."""
    if case == "empty":
        return [], [], []
    persistence = float(rng.uniform(900.0, 2500.0) if case == "near_miss"
                        else rng.uniform(60.0, 400.0))
    crimp = crimp_params(rng)
    curves, records, twins = [], [], []
    for _ in range(max_tries):
        centre = rng.uniform(margin + 8, size - margin - 8, 2)
        theta_a = rng.uniform(0, np.pi)
        delta = dict(cross=(0.60, 1.20), acute=(0.14, 0.45), orthogonal=(1.40, 1.74),
                     parallel=(0.02, 0.10), near_miss=(0.5, 1.3)).get(case, (0.25, 1.50))
        theta_b = theta_a + rng.uniform(*delta) * rng.choice([-1.0, 1.0])
        curves = [chain_through(rng, centre, theta_a, staple, persistence,
                                float(rng.uniform(0.25, 0.75)), crimp=crimp)]
        twins = []
        if case == "entangle":
            # One braided strand of two (sometimes three) fibers plus an optional crosser.
            curves.append(entangled_partner(rng, curves[0], staple, persistence, crimp=crimp))
            twins.append((0, 1))
            if rng.random() < 0.3:
                curves.append(entangled_partner(rng, curves[0], staple, persistence, crimp=crimp))
                twins += [(0, 2), (1, 2)]
            if rng.random() < 0.6:
                curves.append(chain_through(rng, centre, theta_b, staple, persistence,
                                            float(rng.uniform(0.25, 0.75)), crimp=crimp))
        else:
            curves.append(chain_through(rng, centre, theta_b, staple, persistence,
                                        float(rng.uniform(0.25, 0.75)), crimp=crimp))
            if case == "near_miss":
                offset = np.array([-np.sin(theta_b), np.cos(theta_b)]) * rng.uniform(6.0, 14.0)
                curves[1] = curves[1] + offset
        extra = {"multi": int(rng.integers(2, 5)), "random": int(rng.integers(0, 3)),
                 "entangle": int(rng.integers(0, 2))}.get(case, 0)
        for _ in range(extra):
            start = rng.uniform(-0.2, 1.2, 2) * size
            # Some real fibers are shorter than the cut length (broken, curled out of focus).
            length = staple * (rng.uniform(0.2, 0.8) if rng.random() < SHORT_P else 1.0)
            curves.append(worm_chain(rng, start, rng.uniform(0, 2 * np.pi), length, persistence,
                                     crimp=crimp))
        records = crossing_records(curves, size, arm_pixels, margin, twins)
        if case == "entangle":
            return curves, records, twins
        if case == "near_miss":
            if not any(r["complete"] for r in records):
                return curves, records, twins
            continue
        if any(r["complete"] for r in records):
            return curves, records, twins
    return curves, records, twins


# --------------------------------------------------------------------------- rendering
def suppress_fibers(tile):
    """Remove the real fibers from a tile and keep its grain and illumination.

    Only pixels near a detected ridge are replaced (inpainting), so the substrate grain
    everywhere else is the real one, pixel for pixel.
    """
    from ..counting.background import fiber_mask
    ridge = fiber_mask(tile, quantile=0.99, min_size=20)
    white = cv2.morphologyEx(tile, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bright = white > np.quantile(white, 0.995)
    hole = cv2.dilate((ridge | bright).astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.inpaint(tile, hole, 6, cv2.INPAINT_TELEA)


def _brightness_profile(rng, n):
    """Brightness along the arc: slow variation, convolution beats and deep drop-outs."""
    s = np.arange(n, dtype=np.float32)
    slow = gaussian_filter(rng.normal(0, 1, n), rng.uniform(15, 60))
    slow = slow / max(float(np.abs(slow).max()), 1e-6)
    beat = 0.9 + 0.1 * np.sin(2 * np.pi * s / rng.uniform(6, 20) + rng.uniform(0, 6.3))
    profile = (0.75 + 0.25 * slow) * beat
    if rng.random() < 0.6:
        # Dashed appearance: stretches where the ribbon turns edge-on and nearly vanishes.
        gate = gaussian_filter(rng.normal(0, 1, n), rng.uniform(3, 10))
        gate = gate / max(float(gate.std()), 1e-6)
        dropout = np.clip((gate - rng.uniform(0.3, 1.2)) * 1.5, 0, 1)
        profile = profile * (1 - rng.uniform(0.5, 0.95) * dropout)
    return np.clip(profile, 0.03, 1.2).astype(np.float32)


def _draw_fiber(curve, size, width, profile):
    """Per-segment rasterisation so the brightness can vary along the arc length."""
    pts = np.rint(curve).astype(np.int32)
    img = np.zeros((size, size), np.float32)
    w = max(1, int(round(width)))
    for j in range(len(pts) - 1):
        cv2.line(img, tuple(pts[j]), tuple(pts[j + 1]), float(profile[j]), w, cv2.LINE_AA)
    return img


def fiber_gain(rng):
    """Contrast of one fiber; a quarter are faint, as on the grainy parts of the plates."""
    return float(rng.uniform(0.06, 0.18) if rng.random() < 0.3 else rng.uniform(0.18, 0.6))


def render(rng, curves, size, carrier=None, width_range=(1.0, 3.4), distractors=(), fades=0):
    """Render fibers over a background; returns the image and the exact label parts."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    if carrier is None:
        seed = rng.normal(0, 1, (10, 10)).astype(np.float32)
        base = cv2.resize(seed, (size, size), interpolation=cv2.INTER_CUBIC)
        bg = base * rng.uniform(0.01, 0.05) + rng.uniform(0.20, 0.62)
        bg = bg + gaussian_filter(rng.normal(0, rng.uniform(0.004, 0.030), (size, size)), 0.8)
    else:
        bg = carrier.astype(np.float32) / 255.0
    bg = bg + rng.uniform(-0.06, 0.06) * xx / size + rng.uniform(-0.06, 0.06) * yy / size
    radial = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size * size)
    bg = bg - rng.uniform(0.0, 0.12) * radial

    mask = np.zeros((size, size), np.uint8)
    center = np.zeros((size, size), np.uint8)
    moments = np.zeros((4, size, size), np.float32)
    support = np.zeros((size, size), np.float32)
    instance_id = np.zeros((size, size), np.uint8)
    instances = [np.zeros((size, size), np.uint8) for _ in curves]
    near_cos = np.zeros((len(curves), size, size), np.float32)   # local cos 2t, within radius
    near_sin = np.zeros((len(curves), size, size), np.float32)
    near = np.zeros((len(curves), size, size), bool)
    signal = np.zeros((size, size), np.float32)
    second = np.zeros((size, size), np.float32)
    blur = float(rng.uniform(0.4, 1.1))
    r_share = int(round(SHARE_RADIUS))
    for rank, ci in enumerate(rng.permutation(len(curves))):
        curve = curves[ci]
        pts = np.rint(curve).astype(np.int32)
        width = float(rng.uniform(*width_range))
        sk = np.zeros((size, size), np.uint8)
        cv2.polylines(sk, [pts], False, 1, 1, cv2.LINE_8)
        instances[ci] = sk
        center |= sk
        instance_id[sk > 0] = ci + 1
        tube = np.zeros((size, size), np.uint8)
        cv2.polylines(tube, [pts], False, 1, max(1, int(round(width))), cv2.LINE_8)
        mask |= tube

        profile = _brightness_profile(rng, len(pts))
        radiance = gaussian_filter(_draw_fiber(curve, size, width, profile), blur)
        radiance *= fiber_gain(rng)
        radiance += rng.uniform(0.0, 0.03) * gaussian_filter(tube.astype(np.float32), 4.0)
        # Overlapping fibers scatter more light than one: the strand gets brighter.
        second = np.maximum(second, np.minimum(signal, radiance))
        signal = np.maximum(signal, radiance)

        local = np.zeros((4, size, size), np.float32)
        hit = np.zeros((size, size), np.uint8)
        c2 = np.zeros((size, size), np.float32)
        s2 = np.zeros((size, size), np.float32)
        wide = np.zeros((size, size), np.uint8)
        for j in range(len(pts) - 1):
            d = curve[j + 1] - curve[j]
            theta = float(np.arctan2(d[1], d[0]))
            a, b = tuple(pts[j]), tuple(pts[j + 1])
            cv2.line(hit, a, b, 1, 5)
            for k, val in enumerate((np.cos(2 * theta), np.sin(2 * theta),
                                     np.cos(4 * theta), np.sin(4 * theta))):
                cv2.line(local[k], a, b, float(val), 5)
            cv2.line(c2, a, b, float(np.cos(2 * theta)), 2 * r_share + 1)
            cv2.line(s2, a, b, float(np.sin(2 * theta)), 2 * r_share + 1)
            cv2.line(wide, a, b, 1, 2 * r_share + 1)
        moments += local
        support += hit
        near[ci], near_cos[ci], near_sin[ci] = wide > 0, c2, s2
    moments /= np.maximum(support, 1.0)[None]
    signal = signal + 0.45 * second

    if fades and len(curves):
        keep = np.ones((size, size), np.float32)
        for _ in range(int(fades)):
            c = curves[int(rng.integers(len(curves)))]
            k = int(rng.integers(0, len(c)))
            span = int(rng.integers(4, 14))
            seg = np.rint(c[max(0, k - span):k + span]).astype(np.int32)
            m = np.zeros((size, size), np.uint8)
            cv2.polylines(m, [seg], False, 1, 9, cv2.LINE_8)
            m = gaussian_filter(m.astype(np.float32), 2.0)
            keep = np.minimum(keep, 1.0 - m * (1.0 - float(rng.uniform(0.05, 0.4))))
        signal = signal * keep
    for curve in distractors:
        pts = np.rint(curve).astype(np.int32)
        tube = np.zeros((size, size), np.uint8)
        cv2.polylines(tube, [pts], False, 1, max(1, int(round(rng.uniform(1.0, 4.0)))),
                      cv2.LINE_8)
        signal = np.maximum(signal, float(rng.uniform(0.08, 0.50))
                            * gaussian_filter(tube.astype(np.float32), blur))

    for _ in range(int(rng.integers(0, 26))):   # dust motes: in the image, never in a label
        px, py = rng.integers(0, size, 2)
        bg = bg + rng.uniform(0.02, 0.14) * np.exp(
            -((xx - px) ** 2 + (yy - py) ** 2) / rng.uniform(1.0, 6.0))
    noise = rng.normal(0, rng.uniform(0.002, 0.016), (size, size))
    grain = gaussian_filter(rng.normal(0, rng.uniform(0.004, 0.014), (size, size)), 0.7)
    image = np.clip(bg + signal + noise + grain, 0, 1)
    if rng.random() < 0.45:
        image = gaussian_filter(image, rng.uniform(0.3, 0.9))
    return (image * 255).astype(np.uint8), dict(
        mask=mask, center=center, moments=moments, support=support, instance_id=instance_id,
        instances=instances, multiplicity=multiplicity(center, near, near_cos, near_sin))


def multiplicity(center, near, near_cos, near_sin):
    """Fibers sharing the visible strand at every centerline pixel (0 off the centerline).

    A fiber shares the strand at p if its centerline passes within SHARE_RADIUS of p AND
    runs within SHARE_ANGLE_DEG of the strand direction there.  A transverse crossing is
    therefore multiplicity 1 on both arms, while two twisted fibers are 2 all along the
    braid and an acute overlap is 2 where the two skeletons merge.
    """
    out = np.zeros(center.shape, np.uint8)
    if not len(near):
        return out
    ys, xs = np.nonzero(center)
    covering = near[:, ys, xs]                                   # (k, n)
    c, s = near_cos[:, ys, xs], near_sin[:, ys, xs]
    limit = np.cos(np.radians(2 * SHARE_ANGLE_DEG))
    best = np.zeros(len(ys), np.int32)
    for i in range(len(near)):
        agree = covering & covering[i] & ((c * c[i] + s * s[i]) >= limit)
        best = np.maximum(best, agree.sum(0))
    out[ys, xs] = np.clip(best, 1, 3)
    return out


def endpoint_points(curves, size, border=2):
    """Free fiber ends that lie inside the canvas."""
    out = []
    for c in curves:
        for p in (c[0], c[-1]):
            if border <= p[0] < size - border and border <= p[1] < size - border:
                out.append([float(p[0]), float(p[1])])
    return np.array(out, np.float32).reshape(-1, 2)


def gaussian_points(points, size, sigma):
    heat = np.zeros((size, size), np.float32)
    r = int(3 * sigma)
    for x, y in points:
        x0, x1 = max(0, int(x) - r), min(size, int(x) + r + 1)
        y0, y1 = max(0, int(y) - r), min(size, int(y) + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1],
                                        np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)))
    return heat


def build_targets(parts, records, curves, size):
    center_soft = np.clip(gaussian_filter(parts["center"].astype(np.float32), 0.8) * 2.2, 0, 1)
    inst = parts["instances"]
    ends = endpoint_points(curves, size)
    return dict(
        mask=parts["mask"],
        center=(center_soft * 255).astype(np.uint8),
        joint=(gaussian_points([r["xy"] for r in records], size, 3.2) * 255).astype(np.uint8),
        endpoint=(gaussian_points(ends, size, END_SIGMA) * 255).astype(np.uint8),
        moments=(np.clip(parts["moments"], -1, 1) * 127).astype(np.int8),
        orientation_valid=(parts["support"] > 0).astype(np.uint8),
        multiplicity=parts["multiplicity"],
        instance_id=parts["instance_id"],
        instances=(np.stack(inst) if inst else np.zeros((0, size, size), np.uint8)),
        points=np.array([r["xy"] for r in records], np.float32).reshape(-1, 2),
        points_complete=np.array([r["complete"] for r in records], np.uint8).reshape(-1),
        endpoints=ends,
    )


def interference_sample(rng, size, n_fibers):
    """Unlabelled short debris (16-200 px) and faded stretches for one canvas."""
    area = size * size / 100_000.0
    n = int(rng.integers(0, int(3 * area) + 2))
    curves = [worm_chain(rng, rng.uniform(0, 1, 2) * size, rng.uniform(0, 2 * np.pi),
                         float(rng.uniform(16.0, 200.0)), float(rng.uniform(15.0, 250.0)))
              for _ in range(n)]
    return curves, int(rng.integers(0, 2 * n_fibers + 1))


# --------------------------------------------------------------------------- carriers
def carrier_library(real_root, size, limit=192):
    from ..image_io import load_tile
    root = Path(real_root)
    rows = [r for r in load_json(root / "tiles.json") if r["split"] == "train"]
    if not rows:
        raise ValueError("no training-split tiles available as background carriers")
    rows.sort(key=lambda r: -r["signal_score"])
    pick = np.linspace(0, len(rows) - 1, min(limit, len(rows))).astype(int)
    out = []
    for i in pick:
        tile = suppress_fibers(load_tile(rows[i], root))
        if tile.shape[0] < size or tile.shape[1] < size:
            tile = cv2.resize(tile, (max(size, tile.shape[1]), max(size, tile.shape[0])))
        out.append(tile)
    return out


def carrier_crop(rng, library, size):
    tile = library[int(rng.integers(len(library)))]
    h, w = tile.shape
    y = int(rng.integers(0, max(h - size, 0) + 1))
    x = int(rng.integers(0, max(w - size, 0) + 1))
    crop = np.rot90(tile[y:y + size, x:x + size], int(rng.integers(4)))
    if rng.random() < 0.5:
        crop = np.fliplr(crop)
    return np.ascontiguousarray(crop).astype(np.float32)


# --------------------------------------------------------------------------- driver
_LIBRARY = []


def _init_worker(library):
    _LIBRARY[:] = library


def _canvas(args):
    """One training canvas (run in a worker process)."""
    out, split, i, sample_seed, canvas, staple, arm_pixels, margin = args
    library = _LIBRARY
    rng = np.random.default_rng(sample_seed)
    case = str(rng.choice(CASES, p=CASE_P))
    curves, records, twins = make_geometry(rng, canvas, case, staple, arm_pixels, margin)
    carrier = carrier_crop(rng, library, canvas).astype(np.uint8) if rng.random() < 0.9 else None
    distractors, fades = interference_sample(rng, canvas, len(curves))
    image, parts = render(rng, curves, canvas, carrier, distractors=distractors, fades=fades,
                          width_range=(1.0, 3.4))
    targets = build_targets(parts, records, curves, canvas)
    stem = f"{split}/{i:05d}"
    write_image(Path(out) / f"{stem}.png", image)
    np.savez_compressed(Path(out) / f"{stem}.npz", **targets)
    return dict(id=stem, split=split, image=f"{stem}.png", target=f"{stem}.npz",
                seed=sample_seed, case=case, size=canvas, crossings=len(records),
                complete_crossings=int(sum(r["complete"] for r in records)),
                fibers=len(curves), entangled_pairs=len(twins),
                shared_pixels=int((parts["multiplicity"] >= 2).sum()))


SPLITS = (("train", 0), ("val", 1_000_000), ("test", 9_000_000))


def generate(real="data/real", out="data/config_c", size=384, counts=(6144, 256, 512),
             staple=710.0, arm_pixels=56.0, margin_ratio=0.22, seed=1000, workers=24):
    """Generate into a new directory; workers=0 runs serially (including on Windows)."""
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Select a new output directory; existing data are never overwritten')
    if workers < 0 or len(counts) != 3 or any(n < 0 for n in counts):
        raise ValueError('workers and the three split counts must be nonnegative')
    rows = []
    done = {r["split"] for r in rows}
    library = carrier_library(real, size)
    jobs = []
    for (split, offset), n in zip(SPLITS, counts):
        if split in done or n <= 0:
            continue
        (out / split).mkdir(parents=True, exist_ok=True)
        jobs += [(str(out), split, i, seed + offset + i, size, staple, arm_pixels,
                  int(size * margin_ratio)) for i in range(n)]
    if workers == 0:
        _init_worker(library)
        rows += list(map(_canvas,jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(library,)) as pool:
            rows += list(pool.map(_canvas, jobs, chunksize=16))
    save_json(out / "manifest.json", rows)
    print(f"synthetic corpus: {len(rows)} canvases -> {out}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--real", default="data/real")
    p.add_argument("--out", default="data/config_c")
    p.add_argument("--counts", type=int, nargs=3, default=[6144, 256, 512])
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    generate(a.real, a.out, counts=tuple(a.counts), workers=a.workers)
