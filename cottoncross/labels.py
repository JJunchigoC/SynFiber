"""Instance-label neighbourhoods used by pairing training and evaluation."""
import numpy as np


def instance_lookup(instance_id, tolerance=2, *, legacy_wrap=False):
    """First positive label in the historical scan order, without crossing image edges.

    ``legacy_wrap`` reproduces the old toroidal np.roll lookup for auditing archived
    experiments only. New training and evaluation use bounded neighbourhoods.
    """
    if instance_id.ndim != 2 or tolerance < 0 or int(tolerance) != tolerance:
        raise ValueError('Expected a 2D label map and nonnegative integer tolerance')
    tolerance = int(tolerance)
    lookup = np.zeros_like(instance_id)
    h, w = instance_id.shape
    for dy in range(-tolerance, tolerance + 1):
        for dx in range(-tolerance, tolerance + 1):
            shifted = np.roll(instance_id, (dy, dx), axis=(0, 1))
            if not legacy_wrap:
                if dy > 0: shifted[:min(dy, h)] = 0
                if dy < 0: shifted[max(0, h + dy):] = 0
                if dx > 0: shifted[:, :min(dx, w)] = 0
                if dx < 0: shifted[:, max(0, w + dx):] = 0
            lookup = np.where(lookup > 0, lookup, shifted)
    return lookup
