"""Datasets and augmentation.

Synthetic pairs carry exact labels and go through `background.normalise`, the same
input convention used for real photographs at inference.  Optional hard negatives
(`debris`) paste unlabelled fiber-like fragments and record where they are.

Geometric augmentation is label-consistent: a rotation or flip also transforms the
orientation moments, because those channels describe a direction, not an intensity.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..counting.background import normalise
from ..common import load_json, read_image
from .losses import TARGET_CHANNELS
from .synthgen import worm_chain


def photometric(x, rng, strong=False):
    """Intensity-only jitter, applied before background normalisation."""
    x = x.astype(np.float32) / 255.0
    x = np.clip(x * rng.uniform(0.82, 1.20) + rng.uniform(-0.05, 0.05), 0, 1)
    if strong:
        x = x ** rng.uniform(0.7, 1.45)
        x = x + rng.normal(0, rng.uniform(0, 0.022), x.shape)
        if rng.random() < 0.35:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.9))
        if rng.random() < 0.25:
            # A slow shading ramp, the residual the flat-field step never removes exactly.
            yy, xx = np.mgrid[:x.shape[0], :x.shape[1]].astype(np.float32)
            x = x + rng.uniform(-0.08, 0.08) * xx / x.shape[1] + rng.uniform(-0.08, 0.08) * yy / x.shape[0]
    return np.clip(x, 0, 1).astype(np.float32) * 255.0


def paste_debris(image, rng, density=(1.0, 10.0)):
    """Returns the augmented image and the mask of the pasted fragments."""
    return _paste_debris(image, rng, density)


def _paste_debris(image, rng, density):
    """Synthetic hard negatives: extra UNLABELLED fiber-like fragments on the crop.

    The rendered corpus holds 0-3 distractors per 100k px^2; real plates can be far
    dirtier, and a fragment touching a fiber is where length-based counting fails.
    Fragments here use the fiber appearance model (16-200 px arc, 1-4 px wide) and are
    drawn anywhere, including across fibers, while every label stays unchanged, so the
    background-rejection branch is trained on dense, fiber-adjacent interference.
    """
    h, w = image.shape
    x = image.astype(np.float32)
    n = int(rng.uniform(*density) * h * w / 100_000)
    signal = np.zeros((h, w), np.float32)
    for _ in range(n):
        c = worm_chain(rng, rng.uniform(0, 1, 2) * [w, h], rng.uniform(0, 2 * np.pi),
                       float(rng.uniform(16.0, 200.0)), float(rng.uniform(15.0, 250.0)))
        tube = np.zeros((h, w), np.uint8)
        cv2.polylines(tube, [np.rint(c).astype(np.int32)], False, 1,
                      int(rng.integers(1, 5)), cv2.LINE_8)
        blur = cv2.GaussianBlur(tube.astype(np.float32), (0, 0), float(rng.uniform(0.5, 1.4)))
        signal = np.maximum(signal, float(rng.uniform(0.10, 0.45)) * 255.0 * blur)
    return np.clip(x + signal, 0, 255), signal > 12.0


def geometric(image, target, rng):
    """Random dihedral transform applied jointly to image and every label channel."""
    k = int(rng.integers(4))
    image = np.rot90(image, k)
    target = np.rot90(target, k, axes=(-2, -1)).copy()
    # theta -> theta - k*pi/2:  cos2/sin2 flip sign each quarter turn, 4th order is fixed.
    target[3:5] *= (-1.0) ** k
    if rng.random() < 0.5:
        image = np.fliplr(image)
        target = np.flip(target, axis=-1).copy()
        target[[4, 6]] *= -1.0          # theta -> pi - theta
    return np.ascontiguousarray(image), np.ascontiguousarray(target)


def pack_target(npz, size):
    """Stack the stored labels into the (11, H, W) float tensor the losses expect.

    Multiplicity is stored on the 1-px centerline; it is spread over a 5x5 neighbourhood
    so the head is trained wherever a predicted skeleton may run.
    """
    out = np.zeros((TARGET_CHANNELS, size, size), np.float32)
    out[0] = npz["mask"].astype(np.float32)
    out[1] = npz["center"].astype(np.float32) / 255.0
    out[2] = npz["joint"].astype(np.float32) / 255.0
    out[3:7] = npz["moments"].astype(np.float32) / 127.0
    out[7] = npz["orientation_valid"].astype(np.float32)
    out[8] = cv2.dilate(npz["multiplicity"], np.ones((5, 5), np.uint8)).astype(np.float32)
    out[9] = npz["instance_id"].astype(np.float32)
    out[10] = npz["endpoint"].astype(np.float32) / 255.0
    return out


class SynthDataset(Dataset):
    """Synthetic canvases with label-consistent augmentation.

    With `debris` > 0, that share of training canvases receives pasted, unlabelled
    fiber-like fragments (hard negatives); where they were pasted is returned as the
    last target channel for interference-supervised rejection.
    """

    def __init__(self, root, split="train", augment=True, seed=42, mode="bgn", debris=0.0):
        self.root = Path(root)
        self.rows = [r for r in load_json(self.root / "manifest.json") if r["split"] == split]
        if not self.rows:
            raise ValueError(f"synthetic split {split!r} is empty at {root}")
        self.augment = augment
        self.seed = seed
        self.mode = mode
        self.debris = float(debris)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        # Training never repeats the same jitter; validation stays deterministic.
        sample_seed = (int(np.random.randint(0, 2 ** 31 - 1)) if self.augment
                       else (self.seed * 1_000_003 + r["seed"] * 7 + i) % (2 ** 63))
        rng = np.random.default_rng(sample_seed)
        image = read_image(self.root / r["image"], True)
        with np.load(self.root / r["target"]) as z:
            target = pack_target(z, r["size"])
        interference = np.zeros((1,) + target.shape[1:], np.float32)
        if self.augment:
            image, target = geometric(image, target, rng)
            if self.debris > 0 and rng.random() < self.debris:
                image, pasted = paste_debris(image, rng)
                interference[0] = pasted & (target[0] < 0.5)
            image = photometric(image, rng, strong=True)
        target = np.concatenate([target, interference], 0)
        return torch.from_numpy(normalise(image, self.mode)), torch.from_numpy(target)
